# Hybrid-RAG Technical Documentation Assistant

A deterministic Retrieval-Augmented Generation (RAG) engine combining **Okapi BM25 lexical scoring** and **n-gram TF-IDF cosine similarity** via **Reciprocal Rank Fusion (RRF)**, backed by strict citation grounding and out-of-domain abstention guardrails.

## Architecture & Retrieval Pipeline

1. **Overlapping Sliding-Window Chunker (`src/hybrid_retriever.py`)**: Splits Markdown documentation (`data/*.md`) into overlapping chunks with deterministic citation IDs (`<filename>#chunk-<n>`).
2. **Dual-Signal Hybrid Retrieval + RRF (`HybridRetriever`)**: Combines Okapi BM25 ($k_1=1.5, b=0.75$) with 1-2 n-gram TF-IDF cosine similarity via Reciprocal Rank Fusion ($k=60$).
3. **Citation Grounding & Abstention Guardrails (`src/rag_assistant.py`)**: Filters English stopwords and enforces `min_content_overlap=2` before returning `[filename#chunk-n]` citations, cleanly refusing out-of-domain queries.

## Quickstart & Verification

```bash
pip install -r requirements.txt
python3 src/hybrid_retriever.py
python3 src/rag_assistant.py
pytest -v
```
