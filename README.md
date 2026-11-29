# Legal RAG: Retrieval-Augmented Generation over Serbian Financial Law

A Retrieval-Augmented Generation (RAG) system that answers legal questions grounded in three Serbian financial laws. It compares two document-chunking strategies and a hybrid retrieval variant, measuring retrieval quality (Precision@5, Recall@5, MRR), search latency, and LLM response latency.

## Overview

The system is designed from the perspective of a legal analyst at a hedge fund who needs fast, precise access to specific provisions. Given a question in Serbian, it retrieves the most relevant articles and generates an answer that cites its sources.

**Knowledge base** (official consolidated texts from the Serbian Official Gazette / Pravno-informacioni sistem RS):

- Law on Alternative Investment Funds (ZAIF)
- Law on Capital Market (ZTK)
- Law on the Prevention of Money Laundering and Terrorism Financing (ZSPNFT)

The corpus is kept intentionally small: the goal is the smallest knowledge base that yields at least 1,000 indexed fragments.

## Approaches

| | Approach A: fixed chunks | Approach B: article chunks |
|---|---|---|
| Splitting | 420-token windows, 60-token overlap | One article per chunk (split by paragraph if longer than 420 tokens) |
| Chunk header | No | Yes ("Law name, article N." is part of the embedded text) |
| Metadata | Article at the start of the chunk | Law, article, paragraph, page |
| Fragments | 1,506 | 2,007 |

Both approaches use the same embedding model, the same vector database, and the same top-5 retrieval. A third variant, **hybrid retrieval**, combines the vector ranking with a BM25 keyword ranking using Reciprocal Rank Fusion (k = 60). It is applied to both approaches (H-A and H-B).

**Embedding model:** `intfloat/multilingual-e5-small` (384 dimensions), chosen for multilingual coverage, including Serbian. Documents use the `passage:` prefix and queries use `query:`.

**LLM:** `openai/gpt-oss-120b` via the Groq API, temperature 0, with a prompt that restricts answers to the retrieved sources and requires citations.

## Results

Evaluated on three questions with manually verified ground truth (5, 4, and 5 relevant articles respectively).

| Approach | Precision@5 | Recall@5 | MRR | Search latency (ms) |
|---|---|---|---|---|
| A (fixed chunks) | 0.400 | 0.383 | 0.667 | 10.8 |
| B (article chunks) | 0.333 | 0.350 | 1.000 | 11.1 |
| H-A (hybrid on A) | 0.400 | 0.383 | 0.667 | 19.4 |
| H-B (hybrid on B) | 0.467 | 0.450 | 1.000 | 19.9 |

Key observations:

- **Approach B ranks the first relevant article first for every question (MRR = 1.0)**, while A returned no relevant article in the top 5 for one question.
- **Approach A has higher precision on one question**, because several of its top fragments came from the same article, which Precision@5 counts separately and Recall@5 does not.
- **Hybrid retrieval improves Approach B** on precision and recall, but roughly doubles search latency because BM25 scores every fragment.
- **LLM latency** was about 0.9–3.5 s per answer (one measurement per question and approach).

These results come from three questions. They illustrate the trade-offs, but they are not statistically conclusive.

## Limitations

- Only three evaluation questions; results are indicative, not statistically significant.
- Relevance is determined from metadata (law and article). For Approach A, the metadata article is the one at the start of the chunk, so relevant text inside a chunk can be missed by the metric.
- Answer quality was not scored; the generated answers are included for inspection.
- The model occasionally cites articles that were not in the retrieved context.

## Project structure

```
legal_rag_system/
├── knowledge_base/          # Source PDFs (three laws)
├── src/
│   ├── config.py            # Central paths and law metadata
│   ├── pdf_extractor.py     # PDF text extraction (PyMuPDF)
│   ├── text_cleaner.py      # Cleaning, article detection, transliteration
│   ├── chunker.py           # Approach A and B chunking
│   └── embed_index.py       # Embeddings and ChromaDB collections
├── evaluation/
│   ├── ground_truth.json    # Questions and relevant articles
│   ├── retrieval_eval.py    # Precision@5, Recall@5, MRR, search latency
│   ├── hybrid_eval.py       # BM25 + vector hybrid retrieval
│   └── llm_eval.py          # LLM answers and latency
├── reports/                 # Evaluation outputs (CSV and Markdown)
├── requirements.txt
└── README.md
```

## Tech stack

Python · PyMuPDF · tiktoken · Sentence Transformers · ChromaDB · rank-bm25 · Groq API · pandas · matplotlib · python-dotenv

## Setup

Requires Python 3.10 or newer and a Groq API key (https://console.groq.com).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

## Running the pipeline

Run from the project root, in order:

```powershell
python src/pdf_extractor.py
python src/text_cleaner.py
python src/chunker.py
python src/embed_index.py
python evaluation/retrieval_eval.py
python evaluation/hybrid_eval.py
python evaluation/llm_eval.py
```

Each step writes its output to `data/processed/` or `reports/`. The `data/` folder is generated and is not stored in the repository.

## Author

**Srdjan Kostic** - [GitHub](https://github.com/SrdjanKostic)
