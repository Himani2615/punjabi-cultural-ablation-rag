"""
Training script for four-condition ablation study.
Trains separate XLM-RoBERTa models for each condition:
- Condition A: Zero context (plain text)
- Condition B: Pan-Indian context
- Condition C: Punjabi context
- Condition D: Western context
"""

import sys
import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_loader import load_data
from src.retrieval.retriever import CulturalKnowledgeManager
from src.preprocessing.text_cleaner import PunjabiTextCleaner

CONFIG_PATH = ROOT / "config" / "config.yaml"


def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def prepare_condition_data(
    df,
    condition,
    knowledge_manager,
    config,
    label2id,
    id2label,
):
    """
    Prepares training data for a specific condition.
    - Condition A: Plain text only
    - Conditions B/C/D: Text + retrieved cultural context
    """
    texts = []
    labels = df["labels"].tolist()

    corpus_map = {
        "A": None,
        "B": "indian",
        "C": "punjabi",
        "D": "western",
    }

    target_corpus = corpus_map.get(condition.upper())
    top_k = config.get("retrieval", {}).get("top_k", 2)

    print(f"\nPreparing data for Condition {condition} (corpus: {target_corpus})...")

    for idx, row in df.iterrows():
        text = str(row["text"]).strip()
        cleaned_text = PunjabiTextCleaner.clean_text(text)

        if target_corpus is None:
            # Condition A: Zero context
            formatted_input = f"Utterance: {cleaned_text}"
        else:
            # Conditions B/C/D: Retrieve and append context
            retriever = knowledge_manager.get_retriever(target_corpus)
            if retriever:
                results = retriever.retrieve(cleaned_text, top_k=top_k)
                context_string = retriever.format_for_model(results)
                formatted_input = f"Cultural Context: {context_string} | Utterance: {cleaned_text}"
            else:
                formatted_input = f"Utterance: {cleaned_text}"

        texts.append(formatted_input)

    return Dataset.from_dict({"text": texts, "labels": labels})


def train_condition_model(
    condition,
    train_dataset,
    test_dataset,
    label2id,
    id2label,
    output_dir,
    config,
    epochs=3,
    batch_size=4,
    learning_rate=2e-5,
):
    """Trains XLM-RoBERTa model for a specific condition."""
    model_name = config.get("classifier", {}).get("model_name", "xlm-roberta-base")
    max_length = config.get("classifier", {}).get("max_sequence_length", 128)

    print(f"\n{'='*60}")
    print(f"Training model for Condition {condition} ({model_name})")
    print(f"Epochs: {epochs} | Batch size: {batch_size} | Learning rate: {learning_rate}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    train_dataset = train_dataset.map(tokenize_batch, batched=True)
    train_dataset = train_dataset.remove_columns(["text"])

    test_dataset = test_dataset.map(tokenize_batch, batched=True)
    test_dataset = test_dataset.remove_columns(["text"])

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        }

    args = TrainingArguments(
        output_dir=str(ROOT / "outputs" / f"training_{condition.lower()}"),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        seed=42,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print(f"\nStarting fine-tuning for Condition {condition}...")
    trainer.train()

    print(f"\nTest-set evaluation for Condition {condition}:")
    metrics = trainer.evaluate()
    print(metrics)

    predictions = trainer.predict(test_dataset)
    predicted_ids = np.argmax(predictions.predictions, axis=-1)

    print(f"\nClassification report for Condition {condition}:")
    print(
        classification_report(
            test_dataset["labels"],
            predicted_ids,
            labels=list(range(len(label2id))),
            target_names=[id2label[i] for i in range(len(id2label))],
            zero_division=0,
        )
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print(f"\nModel for Condition {condition} saved to: {output_dir}")

    return metrics, predicted_ids


def parse_args():
    parser = argparse.ArgumentParser(description="Train Condition-Specific XLM-RoBERTa Models")
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to dataset CSV (if omitted, uses config.yaml default)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for training and eval (default: 4)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5)",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["A", "B", "C", "D"],
        help="List of conditions to train (e.g., --conditions A B C D, or --conditions C)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("FOUR-CONDITION ABLATION TRAINING")
    print("=" * 60)

    # Load configuration
    config = load_config()

    # Load data
    train_df, test_df, label2id, id2label = load_data(data_path=args.data_path)

    # Initialize knowledge manager for contextual conditions
    print("\nInitializing Cultural Knowledge Manager...")
    knowledge_manager = CulturalKnowledgeManager(config)
    knowledge_manager.load_all_indexes()

    conditions = [c.upper() for c in args.conditions]
    condition_names = {
        "A": "zero_context",
        "B": "pan_indian",
        "C": "punjabi_specific",
        "D": "western_mismatched",
    }

    all_results = {}

    for condition in conditions:
        if condition not in condition_names:
            print(f"[WARNING] Skipping unknown condition: {condition}")
            continue

        condition_name = condition_names[condition]
        output_dir = ROOT / "models" / f"xlmr_{condition_name}"

        # Prepare condition-specific data
        train_dataset = prepare_condition_data(
            train_df,
            condition,
            knowledge_manager,
            config,
            label2id,
            id2label,
        )
        test_dataset = prepare_condition_data(
            test_df,
            condition,
            knowledge_manager,
            config,
            label2id,
            id2label,
        )

        # Train model
        metrics, predictions = train_condition_model(
            condition=condition,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            label2id=label2id,
            id2label=id2label,
            output_dir=output_dir,
            config=config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
        )

        all_results[condition] = {
            "metrics": metrics,
            "predictions": predictions,
            "output_dir": str(output_dir),
        }

    # Summary comparison
    print("\n" + "=" * 60)
    print("SUMMARY: CONDITION COMPARISON")
    print("=" * 60)
    for condition, results in all_results.items():
        print(f"\nCondition {condition}:")
        eval_acc = results["metrics"].get("eval_accuracy", 0.0)
        eval_f1 = results["metrics"].get("eval_macro_f1", 0.0)
        print(f"  Accuracy: {eval_acc:.4f}")
        print(f"  Macro F1: {eval_f1:.4f}")
        print(f"  Saved Checkpoint: {results['output_dir']}")

    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
