"""
Interactive Prediction Script for Punjabi Cultural Ablation RAG.
Evaluates utterances with fine-tuned XLM-RoBERTa checkpoints for any ablation condition.
"""

import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.models.classifier import PunjabiClassifierInterface
from src.retrieval.retriever import CulturalKnowledgeManager
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive Prediction for Punjabi Humor Classifier")
    parser.add_argument(
        "--condition",
        type=str,
        default="C",
        choices=["A", "B", "C", "D", "baseline"],
        help="Ablation condition to test: A (Zero Context), B (Pan-Indian), C (Punjabi RAG), D (Western), or baseline",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Custom path to model checkpoint (overrides --condition)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cond = args.condition.upper()

    condition_map = {
        "A": ("xlmr_zero_context", None, "Condition A (Zero Context)"),
        "B": ("xlmr_pan_indian", "indian", "Condition B (Pan-Indian Context)"),
        "C": ("xlmr_punjabi_specific", "punjabi", "Condition C (Punjabi Context - Proposed)"),
        "D": ("xlmr_western_mismatched", "western", "Condition D (Western Context - Control)"),
        "BASELINE": ("xlmr_punjabi_baseline", None, "Baseline Classifier"),
    }

    model_subdir, corpus_key, cond_desc = condition_map[cond]
    model_dir = Path(args.model_dir) if args.model_dir else ROOT / "models" / model_subdir

    print("=" * 65)
    print(f"PUNJABI HUMOR & SARCASM CLASSIFIER ({cond_desc})")
    print(f"Checkpoint: {model_dir}")
    print("=" * 65)

    if not model_dir.exists():
        print(f"\n[WARNING] Checkpoint directory not found at: {model_dir}")
        print(f"To train this model, run: python src/train_ablation.py --conditions {cond}")
        print("Falling back to pending mode.\n")

    classifier = PunjabiClassifierInterface(
        model_dir=model_dir if model_dir.exists() else None,
        model_name="xlm-roberta-base",
    )

    # Initialize retrieval if condition uses cultural context
    retriever = None
    if corpus_key:
        config_path = ROOT / "config" / "config.yaml"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            mgr = CulturalKnowledgeManager(cfg)
            mgr.load_all_indexes()
            retriever = mgr.get_retriever(corpus_key)

    print("Type your Punjabi utterance (Gurmukhi, Romanized, or Code-mixed).")
    print("Enter 'quit' to exit.\n")

    while True:
        try:
            text = input("Enter utterance: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if text.lower() == "quit":
            break
        if not text:
            continue

        context_string = ""
        if retriever:
            results = retriever.retrieve(text, top_k=2)
            context_string = retriever.format_for_model(results)
            if results:
                print(f"  [Retrieved Context]: {results[0][0].metadata.get('concept')} (Score: {results[0][1]:.3f})")

        res = classifier.predict(text, cultural_context=context_string)
        print(f"  [Input Formatted]:   {res['formatted_input']}")
        print(f"  [Classifier Status]: {res['status']}")

        if res.get("predicted_label"):
            print(f"  [Predicted Label]:   {res['predicted_label']} ({res['confidence']:.2%})")
            print(f"  [Probabilities]:     {res['probabilities']}")
        print("-" * 65)


if __name__ == "__main__":
    main()
