"""
Unit tests for Cultural Knowledge Base ingestion and validation.
Verifies:
- All three knowledge bases (Punjabi, Indian, Western) load independently.
- Entries have non-empty text, socio-pragmatic metadata, and source citations.
- Missing or empty knowledge files produce appropriate warnings without crashing.
"""

import tempfile
import warnings
from pathlib import Path
import pytest

from src.retrieval.retriever import CulturalKnowledgeIngestor


ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "cultural_knowledge"


def test_punjabi_knowledge_base_exists_and_parses():
    punjabi_file = KB_DIR / "punjabi_context.txt"
    assert punjabi_file.exists(), f"File missing: {punjabi_file}"

    docs = CulturalKnowledgeIngestor.parse_file(punjabi_file)
    assert len(docs) > 0, "Punjabi knowledge base should have at least 1 parsed entry."

    # Verify structural integrity of entries
    for doc in docs:
        assert doc.doc_id.startswith("PJ_"), f"Unexpected ID: {doc.doc_id}"
        assert doc.text.strip(), "Document text should not be empty."
        meta = doc.metadata
        assert "concept" in meta and meta["concept"]
        assert "category" in meta and meta["category"]
        assert "cultural_context" in meta and meta["cultural_context"]
        assert "source_name" in meta and meta["source_name"]
        assert "source_url" in meta and meta["source_url"]


def test_indian_knowledge_base_exists_and_parses():
    indian_file = KB_DIR / "indian_context.txt"
    assert indian_file.exists(), f"File missing: {indian_file}"

    docs = CulturalKnowledgeIngestor.parse_file(indian_file)
    assert len(docs) > 0, "Indian knowledge base should have at least 1 parsed entry."

    for doc in docs:
        assert doc.doc_id.startswith("IN_"), f"Unexpected ID: {doc.doc_id}"
        meta = doc.metadata
        assert meta["source_name"], "Source name must be populated for traceability."
        assert meta["cultural_context"], "Cultural context must be populated."


def test_western_knowledge_base_exists_and_parses():
    western_file = KB_DIR / "western_context.txt"
    assert western_file.exists(), f"File missing: {western_file}"

    docs = CulturalKnowledgeIngestor.parse_file(western_file)
    assert len(docs) > 0, "Western knowledge base should have at least 1 parsed entry."

    for doc in docs:
        assert doc.doc_id.startswith("WST_"), f"Unexpected ID: {doc.doc_id}"
        meta = doc.metadata
        assert meta["source_name"], "Source name must be populated for traceability."


def test_missing_and_empty_file_handling():
    # Test non-existent file
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        docs_missing = CulturalKnowledgeIngestor.parse_file(KB_DIR / "non_existent.txt")
        assert len(docs_missing) == 0
        assert len(w) == 1
        assert "not found" in str(w[-1].message).lower()

    # Test empty file
    with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".txt") as tmp:
        tmp.write("   \n\n  ")
        tmp_path = Path(tmp.name)

    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            docs_empty = CulturalKnowledgeIngestor.parse_file(tmp_path)
            assert len(docs_empty) == 0
            assert len(w) == 1
            assert "empty" in str(w[-1].message).lower()
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


if __name__ == "__main__":
    test_punjabi_knowledge_base_exists_and_parses()
    test_indian_knowledge_base_exists_and_parses()
    test_western_knowledge_base_exists_and_parses()
    test_missing_and_empty_file_handling()
    print("All Knowledge Base unit tests passed successfully!")
