"""
Embedding models for Punjabi Cultural Ablation RAG.
Provides both dense Transformer embeddings (via SentenceTransformers/HuggingFace)
and offline deterministic character/word n-gram TF-IDF embeddings.
"""

from abc import ABC, abstractmethod
from typing import List, Union
import numpy as np


class BaseEmbeddingModel(ABC):
    """Abstract base class for cultural knowledge embeddings."""

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of text passages."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string."""
        pass


class TFIDFEmbeddings(BaseEmbeddingModel):
    """
    Multilingual-aware TF-IDF embedding model.
    Utilizes character n-grams (2-4 chars) to robustly bridge Gurmukhi,
    Romanized (Punglish), and code-mixed orthographic variations without
    requiring multi-gigabyte neural network downloads or active internet.
    """

    def __init__(self, ngram_range=(2, 4), max_features=10000):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vectorizer = None
        self._is_fitted = False

    def fit(self, texts: List[str]):
        """Fit the vectorizer on the corpus passages."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                lowercase=True,
                norm="l2",
            )
            self.vectorizer.fit(texts)
            self._is_fitted = True
        except ImportError:
            # Pure Python fallback for environments without scikit-learn
            self._fit_simple(texts)

    def _fit_simple(self, texts: List[str]):
        """Simple pure-Python n-gram vocabulary builder."""
        vocab = {}
        for text in texts:
            for i in range(len(text) - 2):
                ngram = text[i:i + 3].lower()
                vocab[ngram] = vocab.get(ngram, 0) + 1
        sorted_items = sorted(vocab.items(), key=lambda x: x[1], reverse=True)[:self.max_features]
        self._vocab = {item[0]: idx for idx, item in enumerate(sorted_items)}
        self._is_fitted = True

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not self._is_fitted:
            self.fit(texts)

        if hasattr(self, "vectorizer") and self.vectorizer is not None:
            sparse_matrix = self.vectorizer.transform(texts)
            return sparse_matrix.toarray().astype(np.float32)
        else:
            # Fallback dense calculation
            dim = len(self._vocab)
            matrix = np.zeros((len(texts), dim), dtype=np.float32)
            for row_idx, text in enumerate(texts):
                for i in range(len(text) - 2):
                    ngram = text[i:i + 3].lower()
                    if ngram in self._vocab:
                        matrix[row_idx, self._vocab[ngram]] += 1.0
                norm = np.linalg.norm(matrix[row_idx])
                if norm > 0:
                    matrix[row_idx] /= norm
            return matrix

    def embed_query(self, query: str) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(
                "TFIDFEmbeddings must be fitted on corpus before embedding queries. "
                "Call fit() or embed_texts() with the corpus first."
            )
        if hasattr(self, "vectorizer") and self.vectorizer is not None:
            sparse_matrix = self.vectorizer.transform([query])
            return sparse_matrix.toarray().astype(np.float32)[0]
        else:
            # Fallback dense calculation
            dim = len(self._vocab)
            vec = np.zeros(dim, dtype=np.float32)
            for i in range(len(query) - 2):
                ngram = query[i:i + 3].lower()
                if ngram in self._vocab:
                    vec[self._vocab[ngram]] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            return vec


class HuggingFaceSentenceEmbeddings(BaseEmbeddingModel):
    """
    Dense multilingual embeddings utilizing SentenceTransformer or HuggingFace models.
    Supports multilingual models such as paraphrase-multilingual-MiniLM-L12-v2 or LaBSE.
    """

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        except ImportError:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModel

                class TransformerEmbedder:
                    def __init__(self, name):
                        self.tokenizer = AutoTokenizer.from_pretrained(name)
                        self.model = AutoModel.from_pretrained(name)
                        self.model.eval()

                    def encode(self, texts, normalize_embeddings=True):
                        inputs = self.tokenizer(
                            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
                        )
                        with torch.no_grad():
                            outputs = self.model(**inputs)
                            # Mean pooling over attention mask
                            mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                            sum_embeddings = torch.sum(outputs.last_hidden_state * mask, 1)
                            sum_mask = torch.clamp(mask.sum(1), min=1e-9)
                            embeddings = sum_embeddings / sum_mask
                            if normalize_embeddings:
                                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                        return embeddings.cpu().numpy()

                self._model = TransformerEmbedder(self.model_name)
            except Exception as e:
                raise ImportError(
                    f"Could not load HuggingFace sentence embedding model '{self.model_name}'. "
                    f"Ensure torch and transformers/sentence-transformers are installed: {e}"
                )

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if self._model is None:
            self._load_model()
        return self._model.encode(texts, normalize_embeddings=True)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


def get_embeddings(embedding_type: str = "tfidf", model_name: str = None) -> BaseEmbeddingModel:
    """Factory function to instantiate the selected embedding model."""
    if embedding_type.lower() == "huggingface":
        name = model_name or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        return HuggingFaceSentenceEmbeddings(model_name=name)
    elif embedding_type.lower() == "tfidf":
        return TFIDFEmbeddings()
    else:
        raise ValueError(f"Unknown embedding type: {embedding_type}. Choose 'tfidf' or 'huggingface'.")
