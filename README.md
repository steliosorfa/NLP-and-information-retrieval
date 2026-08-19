# NLP & Information Retrieval Pipeline

Comprehensive Natural Language Processing pipeline covering three distinct tasks — **Short Text Clustering**, **Extractive Summarization**, and **Question Answering** — developed as part of the *Natural Language Processing* course at Harokopio University.

## Repository Structure

NLP-and-information-retrieval/
├── src/ # Source code for the 3 tasks
│ ├── reddit_clustering.py
│ ├── text_summarization.py
│ ├── question_answering.py
│ └── kdistance.py
├── docs/ # Report and presentation
│ ├── Αναφορα_Εργασιας_NLP.pdf
│ └── Παρουσιαση_Ομαδα4.pptx
└── results/ # Visualizations and exported CSVs
├── clustering_results.csv
├── comparison_bar.png
├── tsne_kmeans_sbert.png
└── ...


## Tasks Overview

### 1. Short Text Clustering (Reddit Dataset)

Clustering **1,000,000 Reddit comments** across 40 subreddits to identify underlying topics without predefined labels.

- **Challenge**: High thematic overlap and noisy, short-form text
- **Approach**: Compared traditional lexical models (Boolean, TF-IDF, LSA) against modern semantic embeddings (Sentence-BERT)
- **Dimensionality reduction**: UMAP for structure preservation and noise reduction before clustering

**Key result**: K-Means + Sentence-BERT + UMAP drastically outperformed traditional models.

| Model | ARI (10 topics) |
|---|---|
| TF-IDF | 0.005 |
| **S-BERT + UMAP** | **0.347** |

The experiment proved that thematic overlap is the main bottleneck in short-text clustering, and that semantic embeddings are essential for this task.

### 2. Extractive Text Summarization (CNN/DailyMail)

Extractive summarization for news article highlights.

- Sentence importance based on vector similarities and graph-based ranking (TextRank)
- Top-N most informative sentences extracted to construct summaries without generating new words
- Evaluation with ROUGE metrics

### 3. Question Answering System (SQuAD)

Two-stage retriever-reader QA engine.

- **Retriever**: Indexes document paragraphs and retrieves the top-k most relevant contexts for a given query using similarity metrics
- **Reader**: Extracts the exact answer span from retrieved contexts using a pre-trained Transformer model

## Technologies

- **NLP frameworks**: Hugging Face Transformers, Sentence-BERT, spaCy
- **Machine Learning**: scikit-learn
- **Dimensionality reduction**: UMAP
- **Data processing**: pandas, NumPy
- **Datasets**: Reddit (1M comments), CNN/DailyMail, SQuAD

## Setup and Execution

```bash
# Clone the repository
git clone https://github.com/steliosorfa/NLP-and-information-retrieval.git
cd NLP-and-information-retrieval

# Install dependencies
pip install transformers sentence-transformers spacy scikit-learn pandas umap-learn
python -m spacy download en_core_web_sm

# Run any of the three tasks
python src/reddit_clustering.py
python src/text_summarization.py
python src/question_answering.py
```

## Documentation

- [`docs/Αναφορα_Εργασιας_NLP.pdf`](docs/Αναφορα_Εργασιας_NLP.pdf) — Full experimental report (in Greek)
- [`docs/Παρουσιαση_Ομαδα4.pptx`](docs/Παρουσιαση_Ομαδα4.pptx) — Project presentation

## Authors

- **Stylianos Orfanidis**
- **Nikolaos Douros**

Harokopio University of Athens — Department of Informatics and Telematics
Course: *Natural Language Processing* (2025-2026)
