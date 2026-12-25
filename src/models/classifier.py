"""
Classifier Interface for Punjabi Cultural Ablation RAG.
Encapsulates XLM-RoBERTa conditioning, inference, and graceful fallback when
checkpoints are pending fine-tuning.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Union


class PunjabiClassifierInterface:
    """
    Interface for XLM-RoBERTa classification across cultural ablation streams.
    When a fine-tuned model checkpoint is unavailable, it reports 'classifier_pending'
    status without crashing or fabricating synthetic labels.
    """
    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        model_name: str = "xlm-roberta-base",
        max_length: int = 128,
    ):
        self.model_dir = Path(model_dir) if model_dir else None
        self.model_name = model_name
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
        if self.model_dir and self.model_dir.exists():
            self._load_model()
    def _load_model(self):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
            self.model.eval()
            self.is_loaded = True
        except Exception as e:
            print(f"[WARNING] Could not load classifier from {self.model_dir}: {e}")
            self.is_loaded = False