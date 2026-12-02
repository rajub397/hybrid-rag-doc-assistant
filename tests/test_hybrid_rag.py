import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_retriever import HybridRetriever, chunk_document
from rag_assistant import GroundedRAGAssistant, load_markdown_corpus


def test_chunk_document_overlap():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_document(text, "sample.md", chunk_size=40, overlap=10)
    assert len(chunks) == 4
    assert chunks[0]["chunk_id"] == "sample.md#chunk-1"
    assert chunks[1]["chunk_id"] == "sample.md#chunk-2"


def test_hybrid_rrf_ranking():
    docs = [
        ("ml.md", "GroupShuffleSplit prevents match-level data leakage in IPL score forecasting."),
        ("dw.md", "SCD Type 2 dimensions track historical customer attributes with surrogate keys."),
        ("sql.md", "SQLGlot AST parsing blocks DROP and DELETE statements before database execution."),
    ]
    chunks = []
    for name, body in docs:
        chunks.extend(chunk_document(body, name, chunk_size=50, overlap=5))

    retriever = HybridRetriever(chunks)
    hits = retriever.search("How do we stop data leakage in IPL match splits?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["source"] == "ml.md"
    assert hits[0]["rrf_score"] > 0


def test_grounded_rag_citations_and_abstention():
    assistant = GroundedRAGAssistant(data_dir="data")

    in_domain = assistant.answer("How are customer versions tracked in SCD Type 2 dimensions?", top_k=2)
    assert "architecture_notes.md#chunk-1" in in_domain["citations"]
    assert "[architecture_notes.md#chunk-1]" in in_domain["answer"]

    out_of_domain = assistant.answer("What is the weather forecast in Tokyo tomorrow?", top_k=2)
    assert out_of_domain["citations"] == []
    assert "Insufficient grounded evidence" in out_of_domain["answer"]
