# Imports
# ==========================================
import os
import tarfile
import random
import nltk
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer
# ==========================================


# ==========================================
# 1. Custom Dataset Loader (Bypassing HF datasets)
# ==========================================
def extract_and_parse_stories(tgz_path, max_articles=250):
    """
    Εξάγει άρθρα .story με Πιθανοθεωρητική Τυχαία Επιλογή (Random Sampling).
    Διαβάζει σειριακά για ταχύτητα, αλλά "κρατάει" μόνο 1 στα 100 αρχεία
    μέχρι να συμπληρώσει τον στόχο του.
    """
    print(f"Τυχαία δειγματοληψία αρχείων από: {tgz_path}...")
    articles_data = []

    if not os.path.exists(tgz_path):
        print(f"Σφάλμα: Το αρχείο {tgz_path} δεν βρέθηκε.")
        return articles_data

    # Ορίζουμε ένα seed για να βγάζει τα ίδια τυχαία άρθρα κάθε φορά που τρέχεις τον κώδικα
    # Σε περίπτωση που θέλουμε το seed να είναι σταθερό πχ 42
    # random.seed(42)

    with tarfile.open(tgz_path, "r:gz") as tar:
        for member in tar:
            if len(articles_data) >= max_articles:
                break

            # Βασικός έλεγχος ότι είναι σωστό αρχείο
            if member.isfile() and member.name.endswith(".story") and not member.name.split('/')[-1].startswith('._'):

                # Έχει μόνο 1% πιθανότητα να το επιλέξει!
                # Αλλιώς προχωράει στο επόμενο, διασφαλίζοντας τεράστια διασπορά.
                if random.random() > 0.01:
                    continue

                f = tar.extractfile(member)
                if f is not None:
                    content = f.read().decode('utf-8', errors='ignore')
                    parts = content.split('\n@highlight\n')

                    if len(parts) >= 2:
                        article = parts[0].strip()
                        highlights = " ".join(part.strip() for part in parts[1:])

                        articles_data.append({
                            'article': article,
                            'highlights': highlights
                        })

    print(f"    Επιτυχής τυχαία εξαγωγή {len(articles_data)} άρθρων από {tgz_path}.")
    return articles_data

# ==========================================
# Συναρτήσεις για την Εξαγωγική Περίληψη (TextRank)
# ==========================================
def extractive_summarization(text, num_sentences=3):
    sentences = nltk.sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        X = vectorizer.fit_transform(sentences)
    except ValueError:
        return text

    sim_matrix = cosine_similarity(X)
    nx_graph = nx.from_numpy_array(sim_matrix)

    try:
        scores = nx.pagerank(nx_graph)
    except nx.PowerIterationFailedConvergence:
        scores = {i: 1 for i in range(len(sentences))}

    ranked_sentences = sorted(((scores[i], s, i) for i, s in enumerate(sentences)), reverse=True)
    top_sentences = sorted(ranked_sentences[:num_sentences], key=lambda x: x[2])

    summary = " ".join([s[1] for s in top_sentences])
    return summary


# ==========================================
# Κυρίως Εκτέλεση (Main)
# ==========================================
def main():
    print(" Ξεκινάει το IR Pipeline ")

    # 1. Φόρτωση από τα τοπικά .tgz αρχεία
    # Θα πάρουμε 250 από το CNN και 250 από το DailyMail για να έχουμε συνολικά 500

    # Αν τα αρχεία είναι στον ίδιο φάκελο με το 2nd_subject_1st_choice.py, άφησε το ως έχει.
    cnn_path = "cnn_stories.tgz"
    dm_path = "dailymail_stories.tgz"

    cnn_data = extract_and_parse_stories(cnn_path, max_articles=250)
    dm_data = extract_and_parse_stories(dm_path, max_articles=250)

    # Ενοποίηση των δεδομένων
    train_subset = cnn_data + dm_data

    if not train_subset:
        print("Δεν βρέθηκαν δεδομένα. Σταματάει η εκτέλεση.")
        return

    print(f"Φορτώθηκαν συνολικά {len(train_subset)} άρθρα επιτυχώς.\n")

    # Κατέβασμα των απαραίτητων μοντέλων του NLTK για τον τεμαχισμό προτάσεων
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')

    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')

    # 2. Παραγωγή και Αξιολόγηση
    generated_summaries = []
    reference_summaries = []

    print("Δημιουργία περιλήψεων...")
    for i, item in enumerate(train_subset):
        article = item['article']
        ref_highlight = item['highlights']

        # Δημιουργία δικής μας περίληψης
        gen_summary = extractive_summarization(article, num_sentences=3)

        generated_summaries.append(gen_summary)
        reference_summaries.append(ref_highlight)

        if (i + 1) % 50 == 0:
            print(f"Ολοκληρώθηκαν {i + 1} / 500 άρθρα.")


    # -------------ΠΡΟΣΩΡΙΝΑ ----------------
    print("\n--- ΠΑΡΑΔΕΙΓΜΑ ---")
    print("ΑΡΘΡΟ (πρώτες 3 προτάσεις):")
    print(" ".join(nltk.sent_tokenize(train_subset[0]['article'])[:3]))
    print("\nΠΕΡΙΛΗΨΗ TextRank:")
    print(generated_summaries[0])
    print("\nHIGHLIGHT:")
    print(reference_summaries[0])
    # -------------ΠΡΟΣΩΡΙΝΑ ----------------

    # 3. Υπολογισμός ROUGE Scores
    print("\nΥπολογισμός ROUGE Scores...")
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    rouge1_f1, rouge2_f1, rougeL_f1 = [], [], []

    for gen, ref in zip(generated_summaries, reference_summaries):
        scores = scorer.score(ref, gen)
        rouge1_f1.append(scores['rouge1'].fmeasure)
        rouge2_f1.append(scores['rouge2'].fmeasure)
        rougeL_f1.append(scores['rougeL'].fmeasure)

    print("----------------------------------------")
    print("ΤΕΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ (Average F1-Scores):")
    print(f"ROUGE-1: {np.mean(rouge1_f1):.4f}")
    print(f"ROUGE-2: {np.mean(rouge2_f1):.4f}")
    print(f"ROUGE-L: {np.mean(rougeL_f1):.4f}")
    print("----------------------------------------")


if __name__ == "__main__":
    main()