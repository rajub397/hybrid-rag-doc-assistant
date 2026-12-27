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
- **Sliding-Window Chunking:** Indexes Markdown documentation (`data/*.md`) into addressable `[filename#chunk-n]` passages.
- **Citation Grounding & Abstention:** Enforces strict `[filename#chunk-n]` citations (`min_content_overlap=2`) and rejects out-of-domain queries instead of hallucinating answers.
- **Automated Testing & CI:** Verified with automated `pytest` suites wired into **GitHub Actions CI**.

## Local Testing

```bash
pip install -r requirements.txt
pytest -v
```

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| Language & NLP | Python, Okapi BM25, TF-IDF (1–2 n-grams), RRF |
| Data Source | Markdown (`data/*.md`) |
| Testing & CI | `pytest`, GitHub Actions |

---

Built by **Begari Raju** — [github.com/rajub397](https://github.com/rajub397)
