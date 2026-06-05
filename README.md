# NLP & Information Retrieval Pipeline 🚀

A comprehensive Natural Language Processing (NLP) pipeline covering three distinct tasks: **Short Text Clustering**, **Extractive Summarization**, and **Question Answering**. Developed as part of the "Natural Language Processing" university course.

## 📂 Repository Structure

```text
NLP-and-information-retrieval/
│
├── src/                        # Source code for the 3 main tasks
│   ├── reddit_clustering.py
│   ├── text_summarization.py
│   ├── question_answering.py
│   └── kdistance.py
│
├── docs/                       # Project documentation and presentations
│   ├── Αναφορα_Εργασιας_NLP.pdf
│   └── Παρουσιαση_Ομαδα4.pptx
│
└── results/                    # Visualizations and exported CSVs
    ├── clustering_results.csv
    ├── comparison_bar.png
    ├── tsne_kmeans_sbert.png
    └── ...
🛠️ Tasks Overview1. Short Text Clustering (Reddit Dataset)Clustering 1,000,000 Reddit comments across 40 subreddits to identify underlying topics without predefined labels.Challenge: High thematic overlap and noisy, short-form text.Approach: Compared traditional lexical models (Boolean, TF-IDF, LSA) against modern semantic embeddings (Sentence-BERT).Dimensionality Reduction: Utilized UMAP for structure preservation and noise reduction before clustering.Result: K-Means + S-BERT + UMAP drastically outperformed traditional models (TF-IDF ARI: 0.005 vs S-BERT ARI: 0.347 on 10 topics). The experiment proved that thematic overlap is the main bottleneck in short text clustering, and semantic embeddings are essential for this task.2. Extractive Text Summarization (CNN/DailyMail)Implementing an extractive summarization technique to generate highlights for news articles.Evaluated sentence importance based on vector similarities and graph-based ranking algorithms (TextRank).Extracted the top-$N$ most informative sentences to construct the summary without generating new words, evaluated using ROUGE metrics.3. Question Answering System (SQuAD)Building a two-stage QA engine (Retriever-Reader architecture).Retriever: Indexed document paragraphs and retrieved the top-$k$ most relevant contexts for a given query using similarity metrics.Reader: Extracted the exact answer span from the retrieved contexts using a pre-trained Transformer model.🚀 How to RunClone the repository:Bashgit clone [https://github.com/steliosorfa/NLP-and-information-retrieval.git](https://github.com/steliosorfa/NLP-and-information-retrieval.git)
cd NLP-and-information-retrieval
Install the required dependencies:Bashpip install transformers sentence-transformers spacy scikit-learn pandas umap-learn
python -m spacy download en_core_web_sm
Run the desired module, e.g., the clustering pipeline:Bashpython src/reddit_clustering.py
👥 AuthorsStylianos OrfanidisNikolaos Douros
