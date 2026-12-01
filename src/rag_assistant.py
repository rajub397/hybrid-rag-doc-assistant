from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from hybrid_retriever import HybridRetriever, chunk_document


def load_markdown_corpus(data_dir: str = "data", chunk_size: int = 80, overlap: int = 15) -> list[dict]:
    """Loads all Markdown documents from data_dir and splits them into overlapping chunks."""
    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Corpus directory not found: {data_dir}")

    all_chunks: list[dict] = []
    for md_file in sorted(base.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        all_chunks.extend(chunk_document(content, md_file.name, chunk_size=chunk_size, overlap=overlap))
    return all_chunks


class GroundedRAGAssistant:
    """Retrieves top-k chunks via Hybrid RRF and formats deterministic citation-backed answers."""

    def __init__(self, data_dir: str = "data", min_content_overlap: int = 2):
        self.chunks = load_markdown_corpus(data_dir=data_dir)
        self.retriever = HybridRetriever(self.chunks)
        self.min_content_overlap = min_content_overlap

    def _content_tokens(self, text: str) -> set[str]:
        return {t for t in self.retriever._tokenize(text) if t not in ENGLISH_STOP_WORDS and len(t) > 1}

    def answer(self, query: str, top_k: int = 2) -> dict:
        q_tokens = self._content_tokens(query)
        hits = self.retriever.search(query, top_k=top_k)

        valid_hits = []
        for hit in hits:
            doc_tokens = self._content_tokens(hit["text"])
            if len(q_tokens & doc_tokens) >= self.min_content_overlap:
                valid_hits.append(hit)

        if not valid_hits:
            return {
                "query": query,
                "answer": "Insufficient grounded evidence in the indexed knowledge base to answer this query.",
                "citations": [],
                "hits": [],
            }

        top_hit = valid_hits[0]
        return {
            "query": query,
            "answer": f"{top_hit['text']} [{top_hit['chunk_id']}]",
            "citations": [h["chunk_id"] for h in valid_hits],
            "hits": valid_hits,
        }


if __name__ == "__main__":
    assistant = GroundedRAGAssistant(data_dir="data")
    sample_queries = [
        "How do you prevent match-level data leakage in IPL score forecasting?",
        "How are customer versions tracked in SCD Type 2 dimensions?",
        "What SQL validation blocks DDL and DML mutations?",
        "What is the weather forecast in Tokyo tomorrow?",
    ]
    for q in sample_queries:
        res = assistant.answer(q, top_k=2)
        print(f"Q: {res['query']}")
        print(f"A: {res['answer']}")
        print(f"Citations: {res['citations']}\n")
