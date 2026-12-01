import math
import re
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def chunk_document(text: str, source_name: str, chunk_size: int = 350, overlap: int = 60) -> list[dict]:
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for idx, start in enumerate(range(0, len(words), step)):
        segment = " ".join(words[start : start + chunk_size])
        if segment.strip():
            chunks.append({
                "chunk_id": f"{source_name}#chunk-{idx+1}",
                "source": source_name,
                "text": segment,
            })
    return chunks

class HybridRetriever:
    """Combines BM25 lexical scoring with TF-IDF cosine similarity via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.corpus = [c["text"] for c in chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

        self.tokenized = [self._tokenize(doc) for doc in self.corpus]
        self.avgdl = sum(len(d) for d in self.tokenized) / max(1, len(self.tokenized))
        self.doc_freqs = Counter()
        for doc in self.tokenized:
            for term in set(doc):
                self.doc_freqs[term] += 1

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_terms = self._tokenize(query)
        N = len(self.tokenized)
        scores = np.zeros(N, dtype=float)
        for idx, doc in enumerate(self.tokenized):
            dl = len(doc)
            tf = Counter(doc)
            for term in q_terms:
                if term not in tf:
                    continue
                df = self.doc_freqs[term]
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                freq = tf[term]
                scores[idx] += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * (dl / self.avgdl)))
        return scores

    def search(self, query: str, top_k: int = 3, rrf_k: int = 60) -> list[dict]:
        vec_scores = cosine_similarity(self.vectorizer.transform([query]), self.tfidf_matrix).flatten()
        bm25_scores = self._bm25_scores(query)

        vec_ranks = np.argsort(-vec_scores)
        bm25_ranks = np.argsort(-bm25_scores)

        rrf_scores = np.zeros(len(self.chunks), dtype=float)
        for rank, doc_idx in enumerate(vec_ranks):
            rrf_scores[doc_idx] += 1.0 / (rrf_k + rank + 1)
        for rank, doc_idx in enumerate(bm25_ranks):
            rrf_scores[doc_idx] += 1.0 / (rrf_k + rank + 1)

        top_indices = np.argsort(-rrf_scores)[:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "chunk_id": self.chunks[idx]["chunk_id"],
                "source": self.chunks[idx]["source"],
                "rrf_score": round(float(rrf_scores[idx]), 5),
                "text": self.chunks[idx]["text"],
            })
        return results

if __name__ == "__main__":
    sample_docs = [
        ("architecture_notes.md", "In SCD Type 2 dimensions, surrogate keys uniquely version each customer row while effective_from and effective_to track validity windows."),
        ("ml_pipeline_guide.md", "GroupShuffleSplit prevents match-level data leakage in IPL score forecasting by keeping all balls from a match inside either train or test."),
        ("api_deployment.md", "FastAPI with Pydantic validation rejects malformed requests with HTTP 422 before invoking serialized joblib pipelines."),
    ]
    all_chunks = []
    for name, content in sample_docs:
        all_chunks.extend(chunk_document(content, name, chunk_size=40, overlap=5))

    retriever = HybridRetriever(all_chunks)
    hits = retriever.search("How do you prevent data leakage in cricket match splits?", top_k=2)
    for h in hits:
        print(f"[{h['chunk_id']}] (RRF={h['rrf_score']}): {h['text']}")
