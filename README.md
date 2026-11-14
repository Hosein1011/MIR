# 📚 Goodreads Information Retrieval & Search Engine

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![Course](https://img.shields.io/badge/Course-Modern%20Information%20Retrieval-0052CC?style=flat-square)](https://sharif.edu/)
[![University](https://img.shields.io/badge/Sharif%20University%20of%20Technology-CE%20Dept-blue?style=flat-square)](https://ce.sharif.edu/)

A production-grade, end-to-end **Information Retrieval (IR) System and Search Engine** developed for large-scale book discovery over the Goodreads corpus. The engine integrates custom positional inverted indexing, BM25 probabilistic ranking, vector space modeling (TF-IDF), Locality-Sensitive Hashing (LSH) for high-dimensional duplicate detection, query spell correction, dynamic snippet generation, and a Streamlit-powered visual frontend.

---

## 🏛️ Search Engine Architecture

```mermaid
flowchart TD
    RawData["Goodreads Corpus\n(crawled.json / top_3000_rated_books.csv)"]
    Preproc["Text Preprocessing Pipeline\n(Tokenization, Normalization, Lemmatization, Stopwords)"]
    Indexer["Positional Inverted Indexer\n(Term Frequencies, Document Pointers, Positional Offsets)"]
    LSH["Locality-Sensitive Hashing\n(MinHash Permutations & Near-Duplicate Clustering)"]

    QueryInput["User Search Query"]
    SpellCheck["Spell Corrector & Normalizer\n(Levenshtein Distance + Language Model)"]
    Scorer["Dual-Mode Scoring Engine\n(BM25 Probabilistic + Vector Space TF-IDF)"]
    SnippetGen["Contextual Snippet Generator\n(Keyword-Biased Dynamic Summary)"]
    UI["Streamlit Interactive UI\n(Ranked Results, Relevance Metrics, Book Metadata)"]

    RawData --> Preproc
    Preproc --> Indexer
    Preproc --> LSH
    QueryInput --> SpellCheck
    SpellCheck --> Scorer
    Indexer --> Scorer
    Scorer --> SnippetGen
    SnippetGen --> UI
```

---

## ✨ Key Technical Capabilities

### 1. Robust Preprocessing & Linguistic Analysis
- Tokenization, unicode character normalization, Persian/English stemmer integration, and customizable stopword filtering (`stopwords.txt`).
- Positional inverted index construction supporting exact phrase queries and proximity queries.

### 2. Dual-Engine Relevance Scoring
- **Probabilistic Retrieval (Okapi BM25)**: Tuned term-frequency saturation ($k_1$) and document-length normalization ($b$).
- **Vector Space Model (VSM)**: Multiple TF-IDF weighting schemes (e.g., `lnc.ltc`, logarithmic term frequency, inverse document frequency with cosine normalization).

### 3. Locality-Sensitive Hashing (LSH)
- Custom MinHash algorithm with randomized hash permutations for $O(1)$ near-duplicate book detection and clustering across high-dimensional text representations.

### 4. Query Intelligence & Contextual Snippets
- **Spell Correction**: Edit-distance (Damerau-Levenshtein) scoring combined with corpus unigram probabilities to detect and suggest corrected search terms.
- **Dynamic Snippet Generation**: Identifies highest-density query token windows within book descriptions to render contextual snippets with highlighted matches.

### 5. Rigorous Information Retrieval Evaluation
- Benchmark suite (`Evaluation.py`) computing standard IR metrics:
  - **Mean Average Precision (MAP)**
  - **Mean Reciprocal Rank (MRR)**
  - **Normalized Discounted Cumulative Gain (NDCG@K)**

---

## 📂 Repository Layout

```text
.
├── Logic/                    # Core search engine algorithms
│   ├── preprocess.py         # Tokenization, cleaning, and normalization
│   ├── indexer/              # Positional inverted index data structures
│   ├── Scorer.py             # BM25 & TF-IDF vector space scoring implementations
│   ├── Search.py             # Search orchestration & phrase query handling
│   ├── LSH.py                # Locality-Sensitive Hashing & MinHash clustering
│   ├── spell_correction.py   # Edit-distance query corrector
│   ├── snippet.py            # Dynamic keyword-biased snippet generator
│   └── Evaluation.py         # MAP, MRR, and NDCG benchmark suite
├── UI/                       # Streamlit web application frontend
├── crawled.json              # Raw Goodreads dataset
├── top_3000_rated_books.csv  # Curated benchmark metadata
├── stopwords.txt             # Multilingual stopword dictionary
├── requirements.txt          # Python dependency specifications
└── test_search.py            # Automated retrieval validation tests
```

---

## 🚀 Getting Started

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/Hosein1011/MIR.git
cd MIR

# Create and activate virtual environment
python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows:
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Web Interface

```bash
# Start Streamlit application
streamlit run UI/main.py
```

The search interface will be accessible at `http://localhost:8501`.

### 3. Run Retrieval Tests & Evaluation

```bash
# Execute automated retrieval verification
python test_search.py

# Run benchmark evaluation
python Logic/Evaluation.py
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
