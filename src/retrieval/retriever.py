"""
Retriever and Cultural Knowledge Ingestor for Punjabi Cultural Ablation RAG.
Parses structured socio-pragmatic reference files, indexes them into isolated
vector stores, and performs traceable cultural retrieval for each ablation stream.
"""

import os
import re
import warnings
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union

from .embeddings import BaseEmbeddingModel, TFIDFEmbeddings, get_embeddings
from .vector_store import Document, IsolatedVectorStore


class CulturalKnowledgeIngestor:
    """
    Parses structured cultural knowledge files (.txt) into Document objects.
    Extracts explicit concept tags, socio-cultural context, pragmatic notes,
    and traceable source citations.
    """

    @staticmethod
    def parse_file(file_path: Union[str, Path]) -> List[Document]:
        path = Path(file_path)
        if not path.exists():
            warnings.warn(f"[WARNING] Cultural knowledge file not found: {path}")
            return []

        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content:
            warnings.warn(f"[WARNING] Cultural knowledge file is empty: {path}")
            return []

        # Split entries by delimiter
        raw_entries = content.split("---")
        documents = []

        for idx, entry in enumerate(raw_entries):
            entry_str = entry.strip()
            # Ignore comments and headers
            if not entry_str or entry_str.startswith("#"):
                # Check if there are key fields inside despite header comments
                if "[ENTRY_ID]" not in entry_str:
                    continue

            # Extract fields using regex
            doc_id_match = re.search(r"\[ENTRY_ID\]:\s*(.+)", entry_str)
            concept_match = re.search(r"\[CONCEPT\]:\s*(.+)", entry_str)
            category_match = re.search(r"\[CATEGORY\]:\s*(.+)", entry_str)
            script_match = re.search(r"\[SCRIPT\]:\s*(.+)", entry_str)
            meaning_match = re.search(r"\[MEANING\]:\s*(.+)", entry_str)
            context_match = re.search(r"\[CULTURAL_CONTEXT\]:\s*(.+)", entry_str)
            example_match = re.search(r"\[EXAMPLE\]:\s*(.+)", entry_str)
            pragmatic_match = re.search(r"\[PRAGMATIC_RELEVANCE\]:\s*(.+)", entry_str)
            variation_match = re.search(r"\[REGIONAL_VARIATION\]:\s*(.+)", entry_str)
            source_match = re.search(r"\[SOURCE_NAME\]:\s*(.+)", entry_str)
            url_match = re.search(r"\[SOURCE_URL\]:\s*(.+)", entry_str)
            status_match = re.search(r"\[VERIFICATION_STATUS\]:\s*(.+)", entry_str)

            doc_id = doc_id_match.group(1).strip() if doc_id_match else f"DOC_{idx:03d}"
            concept = concept_match.group(1).strip() if concept_match else "Unspecified Concept"
            category = category_match.group(1).strip() if category_match else "General Cultural Reference"
            script = script_match.group(1).strip() if script_match else "Multilingual"
            meaning = meaning_match.group(1).strip() if meaning_match else ""
            cultural_context = context_match.group(1).strip() if context_match else ""
            example = example_match.group(1).strip() if example_match else ""
            pragmatic = pragmatic_match.group(1).strip() if pragmatic_match else ""
            variation = variation_match.group(1).strip() if variation_match else ""
            source_name = source_match.group(1).strip() if source_match else "Academic Cultural Archive"
            source_url = url_match.group(1).strip() if url_match else ""
            status = status_match.group(1).strip() if status_match else "Unverified"

            # Formulate text representation for retrieval indexing
            text_blocks = [
                f"Concept: {concept}.",
                f"Meaning: {meaning}.",
                f"Cultural Context: {cultural_context}.",
                f"Pragmatic Relevance: {pragmatic}.",
                f"Example: {example}",
            ]
            full_text = " ".join([b for b in text_blocks if b])

            metadata = {
                "concept": concept,
                "category": category,
                "script": script,
                "meaning": meaning,
                "cultural_context": cultural_context,
                "example": example,
                "pragmatic_relevance": pragmatic,
                "regional_variation": variation,
                "source_name": source_name,
                "source_url": source_url,
                "verification_status": status,
            }

            documents.append(Document(doc_id=doc_id, text=full_text, metadata=metadata))

        return documents


class CulturalRetriever:
    """
    Retriever for a single isolated cultural corpus.
    Combines parsing, embedding computation, and vector search.
    """

    def __init__(
        self,
        corpus_name: str,
        embedding_model: Optional[BaseEmbeddingModel] = None,
        index_dir: Optional[Union[str, Path]] = None,
    ):
        self.corpus_name = corpus_name
        self.embedding_model = embedding_model or TFIDFEmbeddings()
        self.index_dir = Path(index_dir) if index_dir else None
        self.store = IsolatedVectorStore(corpus_name)
        self._is_ready = False

    def build_from_file(self, file_path: Union[str, Path], save_index: bool = True):
        """Build index from source text file."""
        documents = CulturalKnowledgeIngestor.parse_file(file_path)
        if not documents:
            warnings.warn(f"[WARNING] No documents parsed from {file_path}. Index is empty.")
            return

        texts = [doc.text for doc in documents]
        embeddings = self.embedding_model.embed_texts(texts)
        self.store.add_documents(documents, embeddings)
        self._is_ready = True

        if save_index and self.index_dir:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            self.store.save(self.index_dir)
            # Save embedding model state for TF-IDF
            if isinstance(self.embedding_model, TFIDFEmbeddings) and hasattr(self.embedding_model, 'vectorizer') and self.embedding_model.vectorizer is not None:
                emb_file = self.index_dir / f"{self.corpus_name}_vectorizer.pkl"
                with open(emb_file, "wb") as f:
                    pickle.dump(self.embedding_model.vectorizer, f)

    def load_or_build(self, file_path: Union[str, Path]):
        """Attempt loading persisted index; build from file if missing."""
        if self.index_dir and self.store.load(self.index_dir):
            # Load embedding model state for TF-IDF
            emb_file = self.index_dir / f"{self.corpus_name}_vectorizer.pkl"
            if emb_file.exists() and isinstance(self.embedding_model, TFIDFEmbeddings):
                with open(emb_file, "rb") as f:
                    self.embedding_model.vectorizer = pickle.load(f)
                    self.embedding_model._is_fitted = True
            self._is_ready = True
        else:
            self.build_from_file(file_path, save_index=True)

    def retrieve(
        self, query: str, top_k: int = 2, min_score: float = 0.0
    ) -> List[Tuple[Document, float]]:
        """Retrieve the top-k relevant cultural passages."""
        if not self._is_ready or self.store.count() == 0:
            return []

        query_emb = self.embedding_model.embed_query(query)
        return self.store.search(query_emb, top_k=top_k, min_score=min_score)

    @staticmethod
    def format_for_model(results: List[Tuple[Document, float]]) -> str:
        """
        Formats retrieved passages into the standardized conditioning string:
        '[CLS] Cultural Context: c_retrieved [SEP] Utterance: x [SEP]'
        as specified in Section 3.4.2 of the research paper.
        """
        if not results:
            return ""

        passages = []
        for doc, score in results:
            # Prefer concise context explanation for prompt injection
            context_snippet = doc.metadata.get("cultural_context") or doc.text
            passages.append(context_snippet)

        return " ".join(passages)


class CulturalKnowledgeManager:
    """
    Orchestrates the three isolated cultural knowledge bases:
    1. Punjabi (K_Punjabi) -> Condition C
    2. Pan-Indian (K_Indian) -> Condition B
    3. Western Mismatched (K_Western) -> Condition D
    """

    def __init__(
        self,
        config: Dict[str, Any],
        embedding_model: Optional[BaseEmbeddingModel] = None,
    ):
        self.config = config
        self.kb_paths = config.get("paths", {}).get("knowledge_bases", {})
        self.index_paths = config.get("paths", {}).get("indexes", {})

        emb_type = config.get("retrieval", {}).get("embedding_type", "tfidf")
        emb_name = config.get("retrieval", {}).get("embedding_model_name")
        self.embedding_model = embedding_model or get_embeddings(emb_type, emb_name)

        self.retrievers: Dict[str, CulturalRetriever] = {
            "punjabi": CulturalRetriever(
                corpus_name="punjabi",
                embedding_model=self.embedding_model,
                index_dir=self.index_paths.get("punjabi"),
            ),
            "indian": CulturalRetriever(
                corpus_name="indian",
                embedding_model=self.embedding_model,
                index_dir=self.index_paths.get("indian"),
            ),
            "western": CulturalRetriever(
                corpus_name="western",
                embedding_model=self.embedding_model,
                index_dir=self.index_paths.get("western"),
            ),
        }

    def build_all_indexes(self):
        """Ingest and index all three cultural corpora."""
        for corpus, retriever in self.retrievers.items():
            file_path = self.kb_paths.get(corpus)
            if file_path:
                retriever.build_from_file(file_path, save_index=True)

    def load_all_indexes(self):
        """Load or build all three indexes."""
        for corpus, retriever in self.retrievers.items():
            file_path = self.kb_paths.get(corpus)
            if file_path:
                retriever.load_or_build(file_path)

    def get_retriever(self, corpus_key: str) -> Optional[CulturalRetriever]:
        return self.retrievers.get(corpus_key.lower())
