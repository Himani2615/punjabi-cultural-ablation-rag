"""
Unit tests for Cultural Retrieval and Vector Store Isolation.
Verifies:
- Each cultural corpus is stored in its own isolated vector index.
- Retrieval queries against one corpus never return documents from other corpora.
- Retrieved passages retain complete source citations and metadata.
- Cosine similarity scores are correctly bounded.
"""

from pathlib import Path
from src.retrieval.retriever import CulturalKnowledgeManager, CulturalRetriever
from src.retrieval.embeddings import TFIDFEmbeddings

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_isolated_retrievers():
    config = {
        "paths": {
            "knowledge_bases": {
                "punjabi": str(ROOT_DIR / "cultural_knowledge" / "punjabi_context.txt"),
                "indian": str(ROOT_DIR / "cultural_knowledge" / "indian_context.txt"),
                "western": str(ROOT_DIR / "cultural_knowledge" / "western_context.txt"),
            },
            "indexes": {
                "punjabi": str(ROOT_DIR / "indexes" / "test_punjabi"),
                "indian": str(ROOT_DIR / "indexes" / "test_indian"),
                "western": str(ROOT_DIR / "indexes" / "test_western"),
            },
        },
        "retrieval": {
            "embedding_type": "tfidf",
            "top_k": 2,
        },
    }

    manager = CulturalKnowledgeManager(config)
    manager.build_all_indexes()

    punjabi_retriever = manager.get_retriever("punjabi")
    indian_retriever = manager.get_retriever("indian")
    western_retriever = manager.get_retriever("western")

    assert punjabi_retriever is not None
    assert indian_retriever is not None
    assert western_retriever is not None

    # Check document counts in isolated stores
    assert punjabi_retriever.store.count() > 0
    assert indian_retriever.store.count() > 0
    assert western_retriever.store.count() > 0

    # Query Punjabi store with Sarpanch query
    pj_query = "ਸਰਪੰਚ attitude"
    pj_results = punjabi_retriever.retrieve(pj_query, top_k=2)
    assert len(pj_results) > 0

    # Ensure every retrieved document is strictly from the Punjabi corpus
    for doc, score in pj_results:
        assert doc.doc_id.startswith("PJ_"), f"Isolation breach! Non-Punjabi doc retrieved: {doc.doc_id}"
        assert 0.0 <= score <= 1.0, f"Score out of bounds: {score}"
        assert doc.metadata["source_name"], "Source citation missing."
        assert doc.metadata["source_url"], "Source URL missing."

    # Query Indian store with Sharma ji query
    in_query = "ਸ਼ਰਮਾ ਜੀ ਦਾ ਮੁੰਡਾ"
    in_results = indian_retriever.retrieve(in_query, top_k=2)
    assert len(in_results) > 0
    for doc, score in in_results:
        assert doc.doc_id.startswith("IN_"), f"Isolation breach! Non-Indian doc retrieved: {doc.doc_id}"

    # Query Western store with break a leg query
    wst_query = "break a leg actor"
    wst_results = western_retriever.retrieve(wst_query, top_k=2)
    assert len(wst_results) > 0
    for doc, score in wst_results:
        assert doc.doc_id.startswith("WST_"), f"Isolation breach! Non-Western doc retrieved: {doc.doc_id}"


def test_formatting_specification():
    sample_retriever = CulturalRetriever("punjabi")
    sample_retriever.build_from_file(ROOT_DIR / "cultural_knowledge" / "punjabi_context.txt", save_index=False)

    results = sample_retriever.retrieve("ਸਰਪੰਚ", top_k=1)
    assert len(results) == 1
    formatted = sample_retriever.format_for_model(results)
    assert len(formatted) > 0
    # Must contain context about Sarpanch
    assert "sarpanch" in formatted.lower() or "ਸਰਪੰਚ" in formatted


if __name__ == "__main__":
    test_isolated_retrievers()
    test_formatting_specification()
    print("All Retrieval & Isolation tests passed successfully!")
