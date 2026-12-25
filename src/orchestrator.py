"""
Core Orchestrator for the Four-Condition Cultural Ablation Study.
Implements the experimental protocol specified in Section 3.5 of the research paper:
- Condition A: Zero Context (Baseline)
- Condition B: Pan-Indian Context (K_Indian)
- Condition C: Punjabi-Specific Context (K_Punjabi - Proposed System)
- Condition D: Mismatched Cultural Context (K_Western - Negative Control)
"""

import time
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List

try:
    from .retrieval.retriever import CulturalKnowledgeManager, CulturalRetriever
    from .models.classifier import PunjabiClassifierInterface
    from .preprocessing.text_cleaner import PunjabiTextCleaner
except ImportError:
    # Allow running when src is in sys.path or standalone
    from retrieval.retriever import CulturalKnowledgeManager, CulturalRetriever
    from models.classifier import PunjabiClassifierInterface
    from preprocessing.text_cleaner import PunjabiTextCleaner


class PunjabiHumorOrchestrator:
    """
    Coordinates the four-stream cultural ablation pipeline.
    Maintains isolation among Punjabi, Pan-Indian, and Western corpora.
    """

    DEFAULT_CONFIG = {
        "paths": {
            "knowledge_bases": {
                "punjabi": "cultural_knowledge/punjabi_context.txt",
                "indian": "cultural_knowledge/indian_context.txt",
                "western": "cultural_knowledge/western_context.txt",
            },
            "indexes": {
                "punjabi": "indexes/punjabi",
                "indian": "indexes/indian",
                "western": "indexes/western",
            },
            "models": {
                "baseline_dir": "models/xlmr_punjabi_baseline",
                "pretrained_name": "xlm-roberta-base",
            },
        },
        "retrieval": {
            "top_k": 2,
            "min_score": 0.0,
            "embedding_type": "tfidf",
        },
        "classifier": {
            "model_name": "xlm-roberta-base",
            "max_sequence_length": 128,
        },
    }

    def __init__(
        self,
        config_path: Optional[str] = None,
        core_model: str = "xlm-roberta-base",
        top_k: int = 2,
    ):
        self.root_dir = Path(__file__).resolve().parent.parent
        self.config = self._load_config(config_path)

        if core_model:
            self.config["classifier"]["model_name"] = core_model
        if top_k:
            self.config["retrieval"]["top_k"] = top_k

        # Resolve relative paths against root_dir
        self._resolve_paths()

        print(f"[ORCHESTRATOR] Initializing Cultural Knowledge Manager...")
        self.knowledge_manager = CulturalKnowledgeManager(self.config)
        self.knowledge_manager.load_all_indexes()

        print(f"[ORCHESTRATOR] Initializing Classifier Interfaces for all conditions...")
        # Load condition-specific models
        self.classifiers = {}
        condition_models = {
            "A": "xlmr_zero_context",
            "B": "xlmr_pan_indian",
            "C": "xlmr_punjabi_specific",
            "D": "xlmr_western_mismatched",
        }
        models_dir = self.root_dir / "models"
        for cond, model_name in condition_models.items():
            model_path = models_dir / model_name
            self.classifiers[cond] = PunjabiClassifierInterface(
                model_dir=model_path if model_path.exists() else None,
                model_name=self.config["classifier"]["model_name"],
                max_length=self.config["classifier"].get("max_sequence_length", 128),
            )
            status = "loaded" if model_path.exists() else "pending"
            print(f"  Condition {cond} ({model_name}): {status}")

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        if config_path and Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)

        default_yaml = self.root_dir / "config" / "config.yaml"
        if default_yaml.exists():
            with open(default_yaml, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)

        return self.DEFAULT_CONFIG

    def _resolve_paths(self):
        """Converts relative paths in config to absolute paths."""
        kb = self.config.get("paths", {}).get("knowledge_bases", {})
        for k, v in kb.items():
            kb[k] = str((self.root_dir / v).resolve())

        idx = self.config.get("paths", {}).get("indexes", {})
        for k, v in idx.items():
            idx[k] = str((self.root_dir / v).resolve())

        models = self.config.get("paths", {}).get("models", {})
        if "baseline_dir" in models and models["baseline_dir"]:
            models["baseline_dir"] = str((self.root_dir / models["baseline_dir"]).resolve())

    def evaluate_condition(
        self,
        text: str,
        condition: str,
        instance_id: Optional[str] = None,
        ground_truth: Optional[str] = None,
        culture_dependency: int = 0,
    ) -> Dict[str, Any]:
        """
        Evaluates a single utterance under a specific cultural condition:
        'A': Zero Context (Baseline)
        'B': Pan-Indian Context
        'C': Punjabi-Specific Context (Proposed)
        'D': Western / Mismatched Context (Negative Control)
        """
        start_time = time.time()
        cleaned_text = PunjabiTextCleaner.clean_text(text)
        script = PunjabiTextCleaner.detect_script(cleaned_text)

        corpus_map = {
            "A": None,
            "B": "indian",
            "C": "punjabi",
            "D": "western",
        }

        condition_key = condition.upper()
        if condition_key not in corpus_map:
            raise ValueError(f"Invalid condition '{condition}'. Must be 'A', 'B', 'C', or 'D'.")

        target_corpus = corpus_map[condition_key]
        retrieved_passages = []
        context_string = ""

        # Perform retrieval if condition specifies a cultural corpus
        if target_corpus is not None:
            retriever = self.knowledge_manager.get_retriever(target_corpus)
            if retriever:
                top_k = self.config["retrieval"].get("top_k", 2)
                results = retriever.retrieve(cleaned_text, top_k=top_k)
                context_string = retriever.format_for_model(results)

                for doc, score in results:
                    retrieved_passages.append({
                        "doc_id": doc.doc_id,
                        "concept": doc.metadata.get("concept"),
                        "category": doc.metadata.get("category"),
                        "cultural_context": doc.metadata.get("cultural_context"),
                        "source_name": doc.metadata.get("source_name"),
                        "source_url": doc.metadata.get("source_url"),
                        "similarity_score": round(float(score), 4),
                    })

        # Run classification with condition-specific model
        classifier = self.classifiers.get(condition_key, self.classifiers.get("A"))
        pred_result = classifier.predict(cleaned_text, cultural_context=context_string)
        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "id": instance_id or "inst_001",
            "condition": condition_key,
            "condition_description": {
                "A": "Zero Context (Baseline)",
                "B": "Pan-Indian Context",
                "C": "Punjabi-Specific Context (Proposed System)",
                "D": "Western / Mismatched Context (Negative Control)",
            }[condition_key],
            "input_utterance": text,
            "cleaned_utterance": cleaned_text,
            "script": script,
            "target_corpus": target_corpus,
            "retrieved_passages": retrieved_passages,
            "context_string": context_string,
            "formatted_model_input": pred_result.get("formatted_input"),
            "classifier_status": pred_result.get("status"),
            "predicted_label": pred_result.get("predicted_label"),
            "confidence": pred_result.get("confidence"),
            "probabilities": pred_result.get("probabilities"),
            "ground_truth": ground_truth,
            "culture_dependency": culture_dependency,
            "execution_time_ms": elapsed_ms,
        }

    def run_ablation_study(
        self,
        input_text: str,
        instance_id: Optional[str] = None,
        ground_truth: Optional[str] = None,
        culture_dependency: int = 0,
    ) -> Dict[str, Any]:
        """
        Executes the complete 4-condition comparative cultural ablation matrix
        for a given input text.
        """
        results = {
            "condition_A_no_context": self.evaluate_condition(
                input_text, condition="A", instance_id=instance_id, ground_truth=ground_truth, culture_dependency=culture_dependency
            ),
            "condition_B_pan_indian": self.evaluate_condition(
                input_text, condition="B", instance_id=instance_id, ground_truth=ground_truth, culture_dependency=culture_dependency
            ),
            "condition_C_punjabi_specific": self.evaluate_condition(
                input_text, condition="C", instance_id=instance_id, ground_truth=ground_truth, culture_dependency=culture_dependency
            ),
            "condition_D_western_control": self.evaluate_condition(
                input_text, condition="D", instance_id=instance_id, ground_truth=ground_truth, culture_dependency=culture_dependency
            ),
        }
        return results


if __name__ == "__main__":
    orchestrator = PunjabiHumorOrchestrator()
    sample = "ਕੰਮ ਤਾਂ ਕੁਝ ਕੀਤਾ ਨਹੀਂ, ਪਰ attitude ਐਵੇਂ ਜਿਵੇਂ ਪਿੰਡ ਦਾ ਸਰਪੰਚ ਹੋਵੇ।"
    print(f"\nEvaluating sample: {sample}")
    res = orchestrator.run_ablation_study(sample)
    for cond_name, details in res.items():
        print(f"\n[{cond_name.upper()}]")
        print(f"Condition: {details['condition_description']}")
        print(f"Retrieved Passages: {len(details['retrieved_passages'])}")
        if details['retrieved_passages']:
            for p in details['retrieved_passages']:
                print(f"  - Concept: {p['concept']} (Score: {p['similarity_score']}) | Source: {p['source_name']}")
        print(f"Formatted Input: {details['formatted_model_input']}")
        print(f"Classifier Status: {details['classifier_status']}")
