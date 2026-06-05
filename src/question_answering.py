# Imports
# ==========================================
import time
import string
import collections
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import chromadb
from chromadb.utils import embedding_functions
# ==========================================


# ==========================================
# 1. Βοηθητικές Συναρτήσεις Αξιολόγησης
# ==========================================
# Οι παρακάτω συναρτήσεις είναι οι επίσημες συναρτήσεις αξιολόγησης του dataset SQuAD.
# Εξασφαλίζουν ότι η σύγκριση μεταξύ των δικών μας απαντήσεων και των σωστών θα είναι δίκαιη.

def normalize_answer(s):
    """
    Κανονικοποιεί τις απαντήσεις (αφαιρεί άρθρα, σημεία στίξης και τα μετατρέπει όλα σε πεζά).
    Π.χ. το "The Apple." θα γίνει "apple", ώστε να το συγκρίνουμε σωστά.
    """

    def remove_articles(text):
        return ' '.join([word for word in text.split() if word not in ('a', 'an', 'the')])

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1(a_gold, a_pred):
    """
    Υπολογίζει το F1-Score: Μετράει την "επικάλυψη λέξεων" μεταξύ της πραγματικής (gold)
    και της δικής μας απάντησης (pred). Επιβραβεύει το μοντέλο ακόμα και αν βρήκε μισή φράση.
    """
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())

    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0

    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def compute_exact_match(a_gold, a_pred):
    """Επιστρέφει 1 αν η απάντησή μας ταυτίζεται ΑΠΟΛΥΤΑ (γράμμα προς γράμμα) με την πραγματική, αλλιώς 0."""
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def parse_answers(ans_str):
    """
    Διορθώνει ένα πρόβλημα του αρχείου CSV: μετατρέπει το κείμενο
    (που περιέχει δομές Numpy arrays) σε κανονικές λίστες Python.
    """
    try:
        parsed = eval(ans_str, {"array": np.array, "int32": np.int32, "object": object})
        return list(parsed['text'])
    except Exception:
        return []


# ==========================================
# 2. Φόρτωση & Προετοιμασία Δεδομένων
# ==========================================
print("Φόρτωση του τοπικού αρχείου validation.csv...")
# Σε περίπτωση που θέλουμε να χρησιμοποιήσουμε το train.csv
# απλά αλλάζουμε το αρχείο στην κάτω γραμμή του κώδικα
df = pd.read_csv("validation.csv")

# Εξάγουμε τις πρώτες 150 μοναδικές παραγράφους (πληρούμε το ελάχιστο όριο των 100)
unique_contexts = df['context'].dropna().unique()[:150]
# Δημιουργούμε μοναδικά IDs (πχ "doc_0", "doc_1") για την κάθε παράγραφο
context_ids = [f"doc_{i}" for i in range(len(unique_contexts))]

# Φιλτράρουμε το DataFrame ώστε να κρατήσουμε ΜΟΝΟ ερωτήσεις που αφορούν τις 150 παραγράφους μας
qa_data = df[df['context'].isin(unique_contexts)].copy()

# Επιλέγουμε 30 τυχαίες ερωτήσεις για τη φάση της αξιολόγησης (με random_state=42 για σταθερότητα)
eval_queries = qa_data.sample(30, random_state=42)

# Εφαρμόζουμε τον καθαρισμό απαντήσεων (που φτιάξαμε παραπάνω) σε κάθε γραμμή
eval_queries['clean_answers'] = eval_queries['answers'].apply(parse_answers)

print(f"Φορτώθηκαν {len(unique_contexts)} παράγραφοι και 30 ερωτήσεις για αξιολόγηση.\n")

# ==========================================
# 3. Vector Database (Αναπαραστάσεις & Αποθήκευση)
# ==========================================
print("Δημιουργία Αναπαραστάσεων (Embeddings) και αποθήκευση στο ChromaDB...")
client = chromadb.Client()

# Το μοντέλο 'all-MiniLM-L6-v2' μετατρέπει το κείμενο σε πυκνά διανύσματα
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# Διαγραφή τυχόν προηγούμενης εκτέλεσης της συλλογής για να μη μαζεύονται διπλότυπα
try:
    client.delete_collection("squad_corpus")
except Exception:
    pass

# Δημιουργία της Vector Database (ChromaDB)
collection = client.create_collection(name="squad_corpus", embedding_function=emb_fn)

# Το ChromaDB υπολογίζει τα embeddings αυτόματα εδώ και αποθηκεύει τα έγγραφα
collection.add(
    documents=unique_contexts.tolist(),
    ids=context_ids
)
print("Η βάση δεδομένων είναι έτοιμη!\n")

# ==========================================
# 4. Φόρτωση Μοντέλου Question Answering (DistilBERT)
# ==========================================
print("Φόρτωση προεκπαιδευμένου μοντέλου QA (DistilBERT)...")
model_name = "distilbert-base-cased-distilled-squad"

# Ο Tokenizer σπάει το κείμενο σε λέξεις (tokens) και τις μετατρέπει στους αριθμούς που "βλέπει" το δίκτυο
tokenizer = AutoTokenizer.from_pretrained(model_name)
# Το μοντέλο αναλαμβάνει να κάνει τα μαθηματικά (PyTorch) για να βρει την απάντηση
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

# ==========================================
# 5. Ανάκτηση (RAG), Εξαγωγή Απάντησης & Αξιολόγηση
# ==========================================
print("\n    Έναρξη Αξιολόγησης σε 30 Ερωτήματα   ")
k = 3  # Το σύστημά μας θα φέρνει πάντα τις Top-3 πιο σχετικές παραγράφους

# Μεταβλητές για τον τελικό μέσο όρο των μετρικών
total_f1 = 0
total_em = 0
relevant_retrievals = 0

start_time = time.time()  # Έναρξη χρονομέτρησης

for idx, row in eval_queries.iterrows():
    question = row['question']
    gold_context = row['context']
    gold_answers = row['clean_answers']

    # ΒΗΜΑ 1: ΑΝΑΚΤΗΣΗ (RETRIEVAL)
    # Το ChromaDB υπολογίζει το L2 distance και φέρνει τα k έγγραφα που μοιάζουν πιο πολύ στην ερώτηση
    results = collection.query(query_texts=[question], n_results=k)
    retrieved_contexts = results['documents'][0]

    # Αξιολόγηση Συνάφειας: Αν η "χρυσή" παράγραφος είναι μέσα στις 3 που φέραμε, δώσε 1 πόντο
    if gold_context in retrieved_contexts:
        relevant_retrievals += 1

    # ΒΗΜΑ 2: ΕΞΑΓΩΓΗ ΑΠΑΝΤΗΣΗΣ (Χειροκίνητο PyTorch)
    # Ενώνουμε τις k σχετικές παραγράφους σε ένα ενιαίο μεγάλο κείμενο
    combined_context = " ".join(retrieved_contexts)

    try:
        # 1. Προετοιμασία εισόδου: Βάζουμε την ερώτηση και το κείμενο δίπλα-δίπλα,
        #    κόβοντας το κείμενο αν ξεπερνάει τα 512 tokens (που είναι το όριο του BERT).
        inputs = tokenizer(question, combined_context, return_tensors="pt", truncation=True, max_length=512)

        # 2. Το μοντέλο "διαβάζει" το κείμενο (to no_grad επιταχύνει τη διαδικασία αφού δεν κάνουμε εκπαίδευση)
        with torch.no_grad():
            outputs = model(**inputs)

        # 3. Το μοντέλο επιστρέφει "logits" (πιθανότητες) για κάθε λέξη:
        #    argmax βρίσκει το σημείο με την υψηλότερη πιθανότητα για την έναρξη (start) και τη λήξη (end) της απάντησης
        answer_start = torch.argmax(outputs.start_logits)
        answer_end = torch.argmax(outputs.end_logits) + 1

        # 4. Αποκωδικοποίηση των επιλεγμένων αριθμών (tokens) πίσω σε αναγνώσιμο κείμενο
        pred_text = tokenizer.decode(inputs["input_ids"][0][answer_start:answer_end], skip_special_tokens=True)
    except Exception as e:
        pred_text = ""

    # ΒΗΜΑ 3: ΥΠΟΛΟΓΙΣΜΟΣ ΜΕΤΡΙΚΩΝ ΓΙΑ ΑΥΤΗ ΤΗΝ ΕΡΩΤΗΣΗ
    if gold_answers and pred_text:
        # Κάθε ερώτηση στο SQuAD μπορεί να έχει 2-3 σωστές παραλλαγές της απάντησης.
        # Εμείς υπολογίζουμε το σκορ για καθεμία και κρατάμε το max (τη βέλτιστη επίδοση).
        f1_scores = [compute_f1(ans, pred_text) for ans in gold_answers]
        em_scores = [compute_exact_match(ans, pred_text) for ans in gold_answers]

        total_f1 += max(f1_scores)
        total_em += max(em_scores)

# Λήξη χρονομέτρησης και υπολογισμός συνολικού χρόνου
end_time = time.time()
elapsed_time = end_time - start_time

# ==========================================
# 6. Εκτύπωση Συγκεντρωτικών Αποτελεσμάτων
# ==========================================
num_queries = len(eval_queries)
print("\n" + "=======================================")
print(" ΑΠΟΤΕΛΕΣΜΑΤΑ ΑΞΙΟΛΟΓΗΣΗΣ (RAG System) ")
print("=======================================")
print(f"Χρόνος για {num_queries} ερωτήματα: {elapsed_time:.2f} δευτερόλεπτα")
print(f"Μέσος χρόνος ανά ερώτημα: {(elapsed_time / num_queries):.2f} δευτερόλεπτα")
print("----------------------------------")
print(f"Συνάφεια Ανακτήσεων (Recall@{k}): {(relevant_retrievals / num_queries) * 100:.1f}%")
print(f"  (Ποσοστό ερωτήσεων όπου η σωστή πηγή βρέθηκε στα Top-{k} της βάσης)")
print("----------------------------------")
print(f"Ορθότητα - Exact Match (EM): {(total_em / num_queries) * 100:.1f}%")
print(f"Ορθότητα - F1-Score:         {(total_f1 / num_queries) * 100:.1f}%")
print("----------------------------------")