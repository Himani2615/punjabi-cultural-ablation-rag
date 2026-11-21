"""
Interactive Prediction Script for Punjabi Humor Classifier.
Evaluates utterances with fine-tuned XLM-RoBERTa checkpoint.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

MODEL_DIR = ROOT / "models" / "xlmr_punjabi_baseline"


def main():
    if not MODEL_DIR.exists():
        print(f"Model checkpoint directory not found at: {MODEL_DIR}")
        print("Supervised fine-tuning is pending. Run 'python src/train.py' first.")
        return

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
        model.eval()
    except Exception as e:
        print(f"Error loading model from {MODEL_DIR}: {e}")
        return

    print("=" * 60)
    print("PUNJABI HUMOR & SARCASM CLASSIFIER (XLM-RoBERTa)")
    print("=" * 60)
    print("Enter 'quit' to exit.\n")

    while True:
        text = input("\nEnter text: ").strip()

        if text.lower() == "quit":
            break

        if not text:
            continue

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)[0]

        predicted_id = int(probabilities.argmax().item())
        label = model.config.id2label.get(predicted_id, str(predicted_id))
        confidence = probabilities[predicted_id].item()

        print(f"Predicted category: {label}")
        print(f"Model confidence:   {confidence:.2%}")


if __name__ == "__main__":
    main()
