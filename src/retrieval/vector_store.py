"""
Isolated Vector Store implementation for Punjabi Cultural Ablation RAG.
Maintains independent indices for each cultural corpus (Punjabi, Indian, Western)
to strictly prevent cross-corpus data leakage during ablation experiments.
"""

import json
import os
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        return cls(
            doc_id=data["doc_id"],
            text=data["text"],
            metadata=data.get("metadata", {}),
        )


class IsolatedVectorStore:
    """
    In-memory vector store with disk persistence.
    Provides isolated indexing and cosine-similarity search for a single cultural corpus.
    """

    def __init__(self, corpus_name: str):
        self.corpus_name = corpus_name
        self.documents: List[Document] = []
        self.embeddings: Optional[np.ndarray] = None

    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """Add documents and their precomputed embeddings to the index."""
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Count mismatch: {len(documents)} documents vs {len(embeddings)} embeddings."
            )
        self.documents = list(documents)
        # Normalize embeddings for fast cosine similarity via dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = (embeddings / norms).astype(np.float32)

    def search(
        self, query_embedding: np.ndarray, top_k: int = 2, min_score: float = 0.0
    ) -> List[Tuple[Document, float]]:
        """
        Execute cosine similarity search against the isolated index.
        Returns top-k documents sorted by relevance score descending.
        """
        if self.embeddings is None or len(self.documents) == 0:
            return []

        # Ensure query is 1D and normalized
        q = np.array(query_embedding, dtype=np.float32).flatten()
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        scores = np.dot(self.embeddings, q)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= min_score:
                results.append((self.documents[idx], score))

        return results

    def save(self, index_dir: Union[str, Path]):
        """Persist index documents and embedding matrix to disk."""
        path = Path(index_dir)
        path.mkdir(parents=True, exist_ok=True)

        meta_file = path / f"{self.corpus_name}_docs.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump([doc.to_dict() for doc in self.documents], f, ensure_ascii=False, indent=2)

        if self.embeddings is not None:
            emb_file = path / f"{self.corpus_name}_vectors.npy"
            np.save(emb_file, self.embeddings)

    def load(self, index_dir: Union[str, Path]) -> bool:
        """Load index from disk. Returns True if successfully loaded."""
        path = Path(index_dir)
        meta_file = path / f"{self.corpus_name}_docs.json"
        emb_file = path / f"{self.corpus_name}_vectors.npy"

        if not meta_file.exists() or not emb_file.exists():
            return False

        with open(meta_file, "r", encoding="utf-8") as f:
            docs_data = json.load(f)
            self.documents = [Document.from_dict(d) for d in docs_data]

        self.embeddings = np.load(emb_file)
        return True

    def count(self) -> int:
        return len(self.documents)
