import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
import pandas as pd
import os

# Φόρτωση δεδομένων
DATA_DIR = "/home/stelios/.cache/kagglehub/datasets/smagnan/1-million-reddit-comments-from-40-subreddits/versions/1"
csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
df = pd.read_csv(os.path.join(DATA_DIR, csv_files[0]))

SELECTED_SUBREDDITS = [
    "gameofthrones", "nba", "politics", "aww",
    "wallstreetbets", "teenagers", "todayilearned",
    "Showerthoughts", "relationship_advice", "Pikabu"
]

df = df[df["subreddit"].isin(SELECTED_SUBREDDITS)]
df = df[["body", "subreddit"]].dropna()
df = df.sample(2000, random_state=42)  # μικρό sample για ταχύτητα

texts = df["body"].tolist()

# S-BERT embeddings
sbert = SentenceTransformer("all-mpnet-base-v2")
X_sbert = sbert.encode(texts, batch_size=64,
                        show_progress_bar=True,
                        convert_to_numpy=True)
X_sbert = normalize(X_sbert, norm="l2")

# K-distance plot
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
print("Αποθηκεύτηκε: kdistance_plot.png")