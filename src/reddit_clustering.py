"""
=============================================================
 NLP Εργασία  Θέμα 1: Συσταδοποίηση σύντομων κειμένων
 Dataset: Reddit Comments (40 subreddits)
=============================================================

ΒΗΜΑΤΑ:
  1. Φόρτωση & προεπεξεργασία δεδομένων
  2. Αναπαραστάσεις: TF-IDF, Sentence-BERT
  3. Μέτρα ομοιότητας: Cosine, Euclidean
  4. Αλγόριθμοι: K-Means, Agglomerative, DBSCAN
  5. Αξιολόγηση: ARI, Silhouette
  6. Οπτικοποίηση: t-SNE / UMAP
"""

# ── 0. IMPORTS ──────────────────────────────────────────────
import os, re, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import umap

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (adjusted_rand_score, silhouette_score)
from sklearn.manifold import TSNE
from sklearn.decomposition import TruncatedSVD

from sentence_transformers import SentenceTransformer

from sklearn.metrics.cluster import normalized_mutual_info_score, pair_confusion_matrix


from collections import Counter

import nltk
from nltk.corpus import stopwords

import spacy
from scipy.sparse import issparse
from scipy.optimize import linear_sum_assignment

from sklearn.neighbors import NearestNeighbors


nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)



# ── 1. ΦΟΡΤΩΣΗ ΔΕΔΟΜΕΝΩΝ ─────────────────────────────────────
DATA_DIR = "/home/stelios/.cache/kagglehub/datasets/smagnan/1-million-reddit-comments-from-40-subreddits/versions/1"
N_SAMPLES  = 5000                # τουλάχιστον 1000
N_CLUSTERS = None                # None = auto από μοναδικά subreddits

print("=" * 60)
print(" Φόρτωση δεδομένων...")
print("=" * 60)

# Έλεγχος και εύρεση του σωστού CSV
available_files = os.listdir(DATA_DIR)
if "train.csv" in available_files:
    DATA_PATH = os.path.join(DATA_DIR, "train.csv")
else:
    csv_files = [f for f in available_files if f.endswith('.csv')]
    DATA_PATH = os.path.join(DATA_DIR, csv_files[0])

df = pd.read_csv(DATA_PATH)



# Επιλογή 10 subreddits με μέγιστη θεματική διαφορά
SELECTED_SUBREDDITS = [
    "gameofthrones",       # TV/Fantasy
    "nba",                 # Sports
    "politics",            # Politics
    "aww",                 # Animals/Cute
    "wallstreetbets",      # Finance
    "teenagers",           # Age group
    "todayilearned",       # Education/Facts
    "Showerthoughts",      # Philosophy/Random
    "relationship_advice", # Relationships
    "Pikabu",              # Russian (πολύ διαφορετικό!)
] 

"""SELECTED_SUBREDDITS = None""" # None για όλα τα subreddits (40)



TEXT_COL  = "body"
LABEL_COL = "subreddit"

if SELECTED_SUBREDDITS is not None:
    df = df[df[LABEL_COL].isin(SELECTED_SUBREDDITS)]


# Κρατάμε μόνο γραμμές με κείμενο
df = df[[TEXT_COL, LABEL_COL]].dropna()
# Μετατροπή σε string πριν το strip για αποφυγή σφαλμάτων με αριθμούς
df = df[df[TEXT_COL].astype(str).str.strip() != ""]

# Ισορροπημένο δείγμα: ίσος αριθμός ανά subreddit
subreddits = df[LABEL_COL].unique()
if N_CLUSTERS is None:
    N_CLUSTERS = len(subreddits)

per_class = max(1, N_SAMPLES // len(subreddits))
df_sample = (
    df.groupby(LABEL_COL, group_keys=False)
      .apply(lambda x: x.sample(min(len(x), per_class), random_state=42)) # Αν μια ομαδα έχει λιγότερα από per_class δείγματα, παίρνουμε όσα έχει
      .reset_index(drop=True)
)

# Random shuffle των δειγμάτων 
df_sample = df_sample.sample(frac=1, random_state=42).reset_index(drop=True)

texts  = df_sample[TEXT_COL].tolist()
labels_true = df_sample[LABEL_COL].tolist()

# Αριθμητικές ετικέτες για αξιολόγηση
label_map = {s: i for i, s in enumerate(sorted(set(labels_true)))}
y_true    = np.array([label_map[l] for l in labels_true])

print(f"\nΔείγμα: {len(texts)} σχόλια από {len(set(labels_true))} subreddits")
print(f"Δείγμα ανά subreddit: ~{per_class}")




# ── 2. ΠΡΟΕΠΕΞΕΡΓΑΣΙΑ ΚΕΙΜΕΝΟΥ ──────────────────────────────
print("\n[2] Προεπεξεργασία κειμένων...")

STOP_EN = set(stopwords.words("english"))

def preprocess(text: str) -> str:
    """Καθαρισμός, Reddit cleaning, lowercasing, 
       αφαίρεση stopwords, lemmatization."""
    # Reddit-specific cleaning
    text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
    text = re.sub(r"/u/\w+", " ", text)                   # /u/username
    text = re.sub(r"/r/\w+", " ", text)                   # /r/subreddit
    text = re.sub(r"\[deleted\]|\[removed\]", " ", text)  # deleted comments
    text = re.sub(r"&amp;|&lt;|&gt;", " ", text)          # HTML entities
    text = re.sub(r"[^a-zA-Zа-яА-ЯёЁ\s]", " ", text)             # μη-αλφαβητικά
    text = text.lower().strip()

    # Lemmatization με spacy (αντί stemming)
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc
              if not token.is_stop
              and not token.is_punct
              and len(token.text) > 2
              and token.text not in STOP_EN]
    return " ".join(tokens)

texts_clean = [preprocess(t) for t in texts]

# Φιλτράρισμα κενών κειμένων μετά την επεξεργασία
valid_idx   = [i for i, t in enumerate(texts_clean) if t.strip()]
texts_clean = [texts_clean[i] for i in valid_idx]
texts       = [texts[i]       for i in valid_idx]
y_true      = y_true[valid_idx]

print(f"Έγκυρα κείμενα μετά προεπεξεργασία: {len(texts_clean)}")

# ── 2.5 ΟΡΙΣΜΟΣ ΣΥΝΑΡΤΗΣΕΩΝ CLUSTERING ──────────────────────
# (ορίζονται εδώ γιατί χρησιμοποιούνται στον πειραματισμό section 3)


def run_kmeans(X, k):
    """K-Means (init=k-means++, 10 επαναλήψεις)."""
    km = KMeans(n_clusters=k, n_init=10, random_state=42, max_iter=300)
    return km.fit_predict(X)

k = N_CLUSTERS 
#-------------------------------------------------------


# ── 3. ΑΝΑΠΑΡΑΣΤΑΣΕΙΣ ────────────────────────────────────────
print("\n[3] Δημιουργία αναπαραστάσεων...\n")

# ─── 3a. Boolean ─────────────────────────────────────────────
print("  → Boolean (binary TF-IDF)...")
bool_vec = TfidfVectorizer(max_features=10_000, binary=True, 
                           min_df=2, ngram_range=(1, 2))
X_bool = bool_vec.fit_transform(texts_clean)
X_bool_l2 = normalize(X_bool, norm="l2")

# ─── 3b. TF-IDF ─────────────────────────────────────────────
print("  → TF-IDF...")
tfidf = TfidfVectorizer(max_features=10_000, sublinear_tf=True, 
                        min_df=2, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(texts_clean)
X_tfidf_l2 = normalize(X_tfidf, norm="l2")

# ─── 3c. TF-IDF + SVD (LSA) ─────────────────────────────────
# Πειραματισμός n_components για επιλογή βέλτιστης τιμής
print("  → Πειραματισμός SVD n_components...")
best_svd_ari  = -1
best_svd_comp = 300
for n_comp in [100, 200, 300, 500]:
    svd_exp  = TruncatedSVD(n_components=n_comp, random_state=42)
    X_exp    = normalize(svd_exp.fit_transform(X_tfidf), norm="l2")
    y_km_exp = run_kmeans(X_exp, k)
    ari_exp  = adjusted_rand_score(y_true, y_km_exp)
    sil_exp  = silhouette_score(X_exp, y_km_exp, metric="cosine", sample_size=500)
    print(f"     SVD n_components={n_comp}: ARI={ari_exp:.3f}  Sil={sil_exp:.3f}")
    if ari_exp > best_svd_ari:
        best_svd_ari  = ari_exp
        best_svd_comp = n_comp

print(f"  → Βέλτιστο SVD n_components={best_svd_comp} (ARI={best_svd_ari:.3f})")
print(f"  → TF-IDF + LSA (TruncatedSVD {best_svd_comp} διαστάσεις)...")
svd   = TruncatedSVD(n_components=best_svd_comp, random_state=42)
X_lsa = normalize(svd.fit_transform(X_tfidf), norm="l2")

# ─── 3d. Sentence-BERT ──────────────────────────────────────
print("  → Sentence-BERT (all-mpnet-base-v2)...") 
sbert   = SentenceTransformer("all-mpnet-base-v2")
X_sbert = sbert.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
X_sbert = normalize(X_sbert, norm="l2")

# ─── 3e. S-BERT + UMAP ──────────────────────────────────────
# Πειραματισμός n_components για επιλογή βέλτιστης τιμής
print("  → Πειραματισμός UMAP n_components...")
best_umap_ari  = -1
best_umap_comp = 10
for n_comp in [5, 10, 15, 20]:
    umap_exp  = umap.UMAP(n_neighbors=30, n_components=n_comp,
                           min_dist=0.0, metric="cosine", random_state=42)
    X_exp     = umap_exp.fit_transform(X_sbert)
    y_km_exp  = run_kmeans(X_exp, k)
    ari_exp   = adjusted_rand_score(y_true, y_km_exp)
    sil_exp   = silhouette_score(X_exp, y_km_exp, metric="cosine", sample_size=500)
    print(f"     UMAP n_components={n_comp}: ARI={ari_exp:.3f}  Sil={sil_exp:.3f}")
    if ari_exp > best_umap_ari:
        best_umap_ari  = ari_exp
        best_umap_comp = n_comp

print(f"  → Βέλτιστο UMAP n_components={best_umap_comp} (ARI={best_umap_ari:.3f})")
print(f"  → S-BERT + UMAP (μείωση σε {best_umap_comp} διαστάσεις)...")
umap_reducer = umap.UMAP(n_neighbors=30, n_components=best_umap_comp,
                          min_dist=0.0, metric="cosine", random_state=42)
X_sbert_umap = umap_reducer.fit_transform(X_sbert)

representations = {
    "Boolean":       X_bool_l2,
    "TF-IDF":        X_tfidf_l2,
    "LSA":           X_lsa,
    "S-BERT":        X_sbert,
    "S-BERT + UMAP": X_sbert_umap
}



# ── 4. ΑΛΓΟΡΙΘΜΟΙ ΣΥΣΤΑΔΟΠΟΙΗΣΗΣ ─────────────────────────────
print("\n[4] Συσταδοποίηση...\n")

# kmeans οριστηκε στο section 2.5 γιατί χρησιμοποιείται και στον πειραματισμό επιλογής παραμέτρων των αναπαραστάσεων




def run_agglomerative(X, k, linkage="ward"):
    """Ιεραρχική (Agglomerative) με Ward ή Complete linkage."""
    if linkage == "ward":
        
        ag = AgglomerativeClustering(n_clusters=k, 
                                     linkage="ward",
                                     metric="euclidean")
        return ag.fit_predict(X)
    else:
        
        ag = AgglomerativeClustering(n_clusters=k,
                                     linkage="complete",
                                     metric="euclidean")
        return ag.fit_predict(X)

def run_dbscan(X, eps=0.5, min_samples=5):
    """DBSCAN με cosine metric."""
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", n_jobs=-1)
    return db.fit_predict(X)

# ── 5. ΑΞΙΟΛΟΓΗΣΗ ─────────────────────────────────────────────

def evaluate(y_true, y_pred, X, label=""):
    # Εξωτερικές μετρικές (χρειάζονται αληθινές ετικέτες)
    ari = adjusted_rand_score(y_true, y_pred)

    nmi = normalized_mutual_info_score(y_true, y_pred)
    

    # Silhouette (εσωτερική μετρική)
    mask = y_pred != -1
    labels_no_noise = y_pred[mask]
    unique_clusters = set(labels_no_noise)
    if len(labels_no_noise) > 1 and len(unique_clusters) >= 2:
            try:
                # Αφαιρούμε το sample_size για να υπολογιστεί σε όλα τα valid δείγματα
                sil = silhouette_score(X[mask], labels_no_noise, metric="cosine")
            except ValueError:
                # Αν παρόλα αυτά υπάρξει θέμα (π.χ. εσωτερικό scikit-learn error)
                sil = float("nan")
    else:
        sil = float("nan")

    # Pairwise Precision, Recall, F1 
    # pair_confusion_matrix: [[TN, FP], [FN, TP]]
    pcm = pair_confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = pcm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    noise_pct = (y_pred == -1).mean() * 100

    print(f"  {label:40s} ARI={ari:.3f}  NMI={nmi:.3f}  "
        f"Sil={sil:.3f}  F1={f1:.3f}  Noise%={noise_pct:.1f}")

    return {"label": label, "ARI": ari, "NMI": nmi,
            "Silhouette": sil, "Precision": precision,
            "Recall": recall, "F1": f1, "Noise%": noise_pct}

print("  {'Μέθοδος':40s} {'ARI':>8}  {'NMI':>8}  {'Silhouette':>10} {'Noise%':>7}")
print("-" * 75)

results = []
# K =  N_CLUSTERS που ορίστηκε στην αρχή 

for rep_name, X in representations.items():
    # Boolean και TF-IDF είναι sparse matrices
    X_dense = X.toarray() if issparse(X) else X

    # K-Means
    y_km   = run_kmeans(X_dense, k)
    results.append(evaluate(y_true, y_km, X_dense,
                             f"KMeans + {rep_name}"))

    # Agglomerative Ward
    y_ag_w = run_agglomerative(X_dense, k, linkage="ward")
    results.append(evaluate(y_true, y_ag_w, X_dense,
                             f"Agglomerative(ward) + {rep_name}"))

    # Agglomerative Complete (euclidean) - πιο σταθερό από cosine
    y_ag_a = run_agglomerative(X_dense, k, linkage="complete")
    results.append(evaluate(y_true, y_ag_a, X_dense,
                             f"Agglomerative(complete) + {rep_name}"))

    # DBSCAN (δοκιμάζουμε 2-3 τιμές eps)
    for eps in [0.1, 0.3, 0.5]:
        y_db = run_dbscan(X_dense, eps=eps, min_samples=3)
        results.append(evaluate(y_true, y_db, X_dense,
                                 f"DBSCAN(eps={eps}) + {rep_name}"))

df_results = pd.DataFrame(results)





# ── 6. ΑΠΟΘΗΚΕΥΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ ───────────────────────────────
df_results.to_csv("clustering_results.csv", index=False)
print("\nΤα αποτελέσματα αποθηκεύτηκαν στο clustering_results.csv")





# ── 7. ΟΠΤΙΚΟΠΟΙΗΣΗ ───────────────────────────────────────────
print("\n[7] Οπτικοποίηση με t-SNE...\n")

def plot_tsne(X, y, title, filename, n_labels=None):
    """Σχεδιάζει t-SNE 2D προβολή."""
    perp = min(30, len(X) // 5)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42,
            max_iter=1000)
    Z = tsne.fit_transform(X[:2000])   # max 2000 για ταχύτητα
    yy = y[:2000]

    unique_labels = np.unique(yy)
    palette = plt.get_cmap("tab20")

    fig, ax = plt.subplots(figsize=(10, 7))
    inv_label_map = {v: k for k, v in label_map.items()}
    for i, lbl in enumerate(unique_labels):
        mask = yy == lbl
        label_name = inv_label_map.get(lbl, str(lbl))
        ax.scatter(Z[mask, 0], Z[mask, 1],
                color=palette(i), s=12, alpha=0.7,
                label=label_name if n_labels is None or i < n_labels else "")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    if n_labels:
        ax.legend(markerscale=2, fontsize=7, loc="best",
                  ncol=2, framealpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"   {filename}")

# Αληθινές ετικέτες
plot_tsne(X_sbert, y_true,  "t-SNE – Πραγματικά Subreddits (S-BERT)",
          "tsne_true_labels.png", n_labels=15)

# KMeans + S-BERT
y_km_sbert = run_kmeans(X_sbert, k)
plot_tsne(X_sbert, y_km_sbert, f"t-SNE – K-Means (k={k}) + S-BERT",
          "tsne_kmeans_sbert.png", n_labels=15)

# KMeans + LSA
y_km_lsa = run_kmeans(X_lsa, k)
plot_tsne(X_lsa, y_km_lsa, f"t-SNE – K-Means (k={k}) + LSA",
          "tsne_kmeans_lsa.png", n_labels=15)

# KMeans + S-BERT + UMAP
y_km_umap = run_kmeans(X_sbert_umap, k)
plot_tsne(X_sbert, y_km_umap, f"t-SNE – K-Means (k={k}) + S-BERT + UMAP",
          "tsne_kmeans_umap.png", n_labels=15)





# ── 8. ΠΙΝΑΚΑΣ ΣΥΓΧΥΣΗΣ (CONFUSION MATRIX) ────────────────────
def best_label_map_accuracy(y_true, y_pred):
    """Απλή greedy αντιστοίχιση πλειοψηφίας cluster→class."""
    
    k = max(y_true.max(), y_pred.max()) + 1
    cost = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cost[t, p] += 1
    row, col = linear_sum_assignment(-cost)
    return cost[row, col].sum() / len(y_true)

print("\n[8] Clustering Accuracy (Optimal Assignment):")
for rep_name, X in [("S-BERT", X_sbert), ("LSA", X_lsa)]:
    y_km = run_kmeans(X, k)
    acc  = best_label_map_accuracy(y_true, y_km)
    print(f"  KMeans + {rep_name}: {acc:.3f}")





# ── 9. ΣΥΓΚΕΝΤΡΩΤΙΚΟΣ ΠΙΝΑΚΑΣ ─────────────────────────────────
print("\n" + "=" * 60)
print(" ΤΕΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ")
print("=" * 60)
print(df_results.sort_values("ARI", ascending=False).to_string(index=False))

# Οπτικοποίηση συγκριτικός πίνακας
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
metrics = ["ARI", "F1"]
colors = ["steelblue", "darkorange"]

for ax, metric, color in zip(axes, metrics, colors):
    # Εξαίρεση DBSCAN από το γράφημα (θόρυβος >60%)
    filtered = df_results[df_results["Noise%"] < 60]
    sorted_df = filtered.sort_values(metric, ascending=True)
    ax.barh(sorted_df["label"], sorted_df[metric], color=color)
    ax.set_xlabel(metric, fontsize=12)
    ax.set_title(f"Σύγκριση μεθόδων — {metric}", fontsize=13)

plt.tight_layout()
plt.savefig("comparison_bar.png", dpi=150)
plt.close()
print("\n Οπτικοποίηση αποθηκεύτηκε στο comparison_bar.png")
print("\n Ολοκλήρωση!")

nbrs = NearestNeighbors(n_neighbors=5,
                        metric="cosine").fit(X_sbert)
distances, _ = nbrs.kneighbors(X_sbert)
distances = np.sort(distances[:, -1])

plt.figure(figsize=(8, 4))
plt.plot(distances)
plt.xlabel("Σημεία (ταξινομημένα)")
plt.ylabel("5-NN Cosine Distance")
plt.title("K-distance plot για επιλογή eps (S-BERT)")
plt.axhline(y=0.1, color='b', linestyle='--', label='eps=0.1')
plt.axhline(y=0.3, color='r', linestyle='--', label='eps=0.3')
plt.axhline(y=0.5, color='g', linestyle='--', label='eps=0.5')
plt.legend()
plt.tight_layout()
plt.savefig("kdistance_plot.png", dpi=150)
plt.close()
print("K-distance plot αποθηκεύτηκε.")




# ── ΠΑΡΑΔΕΙΓΜΑΤΑ ΑΝΑ ΣΥΣΤΑΔΑ ─────────────────────────────────
print("\n[5] Παραδείγματα ανά συστάδα (KMeans + S-BERT):")
print("=" * 60)

# Αντιστροφή label_map για εμφάνιση πραγματικών subreddit ονομάτων
inv_label_map = {v: k for k, v in label_map.items()}

# Χρησιμοποιούμε την καλύτερη μέθοδο: KMeans + S-BERT
y_km_sbert = run_kmeans(X_sbert, k)

for cluster_id in range(k):
    # Δείκτες δειγμάτων που ανήκουν στη συστάδα
    cluster_idx = np.where(y_km_sbert == cluster_id)[0]
    
    # Πραγματικά subreddits μέσα στη συστάδα
    real_labels = [inv_label_map[y_true[i]] for i in cluster_idx]
    most_common = Counter(real_labels).most_common(3)
    
    print(f"\n Συστάδα {cluster_id+1} "
          f"({len(cluster_idx)} σχόλια) "
          f"→ Πραγματικά subreddits: {most_common}")
    
    # 2 παραδείγματα κειμένων
    for i in cluster_idx[:2]:
        text_preview = texts[i][:100].replace('\n', ' ')
        real_sub = inv_label_map[y_true[i]]
        print(f"  [{real_sub}] {text_preview}...")

print("=" * 60)