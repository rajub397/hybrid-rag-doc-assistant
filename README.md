# Hybrid-RAG Technical Documentation Assistant

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Hybrid%20Retrieval-informational)
![Testing](https://img.shields.io/badge/Tested%20with-pytest-brightgreen)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-black?logo=github-actions)

A deterministic Retrieval-Augmented Generation (RAG) engine that fuses **Okapi BM25** and **1–2 n-gram TF-IDF cosine similarity** via **Reciprocal Rank Fusion (RRF)** over sliding-window Markdown chunks, enforcing strict citation grounding and out-of-domain abstention guardrails.

## Architecture

```mermaid
flowchart LR
    A[Markdown Docs<br/>data/*.md] --> B[Sliding-Window Chunking<br/>filename#chunk-n]
    B --> C[Okapi BM25<br/>k1=1.5, b=0.75]
    B --> D[TF-IDF Cosine<br/>1-2 n-grams]
    C --> E[Reciprocal Rank Fusion<br/>k=60]
    D --> E
    E --> F[Citation Grounding<br/>min_content_overlap=2]
    F --> G[Grounded Answer or<br/>Out-of-Domain Abstention]
```

## Key Engineering Features

- **Hybrid Retrieval Fusion:** Combines lexical **Okapi BM25** ($k_1 = 1.5, b = 0.75$) with **1–2 n-gram TF-IDF cosine similarity** using **Reciprocal Rank Fusion ($k = 60$)** for deterministic ranking.
- **Sliding-Window Chunking:** Indexes **3 technical Markdown guides** (`architecture_notes.md`, `ml_pipeline_guide.md`, `sql_warehouse_guide.md`) into addressable `[filename#chunk-n]` passages.
- **Citation Grounding & Abstention:** Enforces strict `[filename#chunk-n]` citations (`min_content_overlap=2`) and rejects out-of-domain queries instead of hallucinating answers.
- **Automated Testing & CI:** Verified with **3 passing `pytest` checks (`3 passed in 12.01s`)** and **GitHub Actions CI**.

## Verified Demo Output (`python3 src/rag_assistant.py`)

| Query | Status | Cited Source |
| :--- | :--- | :--- |
| *How do you prevent match-level data leakage in IPL score forecasting?* | Grounded (`GroupShuffleSplit` answer) | `ml_pipeline_guide.md#chunk-1` |
| *How are customer versions tracked in SCD Type 2 dimensions?* | Grounded (surrogate keys, `effective_from` / `effective_to`) | `architecture_notes.md#chunk-1` |
| *What SQL validation blocks DDL and DML mutations?* | Grounded (AST + regex read-only `SELECT` validation) | `sql_warehouse_guide.md#chunk-1` |
| *What is the weather forecast in Tokyo tomorrow?* | **Abstained** (`Insufficient grounded evidence`) | `[]` |

## Project Structure

```text
hybrid-rag-doc-assistant/
 .github/workflows/          # GitHub Actions CI workflow (pytest)
 data/
   ├── architecture_notes.md   # System architecture documentation
   ├── ml_pipeline_guide.md    # ML pipeline reference guide
   └── sql_warehouse_guide.md  # SQL warehouse reference guide
 src/
   ├── hybrid_retriever.py     # BM25 + TF-IDF + RRF retrieval engine
   └── rag_assistant.py        # Grounded answering & abstention logic
 tests/
   └── test_hybrid_rag.py      # Retrieval & grounding pytest suite
 requirements.txt            # Python dependencies (incl. scikit-learn)
 .gitignore
 README.md
```

## Quick Start & Usage

```bash
# Install dependencies (requires scikit-learn)
pip install -r requirements.txt

# Run the assistant
python3 src/rag_assistant.py
```

## Local Testing

```bash
pytest -v
# tests/test_hybrid_rag.py::test_chunk_document_overlap PASSED            [ 33%]
# tests/test_hybrid_rag.py::test_hybrid_rrf_ranking PASSED                [ 66%]
# tests/test_hybrid_rag.py::test_grounded_rag_citations_and_abstention PASSED [100%]
# 3 passed in 12.01s
```

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| Language & NLP | Python, `scikit-learn` (TF-IDF), Okapi BM25, RRF |
| Knowledge Base | Markdown (`data/*.md`, 3 guides) |
| Testing & CI | `pytest`, GitHub Actions |

---

Built by **Begari Raju** — [github.com/rajub397](https://github.com/rajub397)
