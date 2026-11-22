"""
Baseline training script for Punjabi Humor Classifier (XLM-RoBERTa).
Trains a standalone baseline model without external cultural retrieval.
"""

import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding

from src.data_loader import load_data
from src.baseline import PunjabiBaseline

MODEL_NAME = "xlm-roberta-base"
OUTPUT_DIR = ROOT / "models" / "xlmr_punjabi_baseline"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Punjabi XLM-RoBERTa Baseline")
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to dataset CSV (uses config.yaml default if omitted)",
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
        help="Batch size (default: 4)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    train_df, test_df, label2id, id2label = load_data(data_path=args.data_path)

    baseline = PunjabiBaseline(
        model_name=MODEL_NAME,
        label2id=label2id,
        id2label=id2label,
    )

    def prepare_dataset(df):
        dataset = Dataset.from_dict({
            "text": df["text"].tolist(),
            "labels": df["labels"].astype(int).tolist(),
        })

        def tokenize_batch(batch):
            return baseline.tokenize(batch["text"])

        dataset = dataset.map(tokenize_batch, batched=True)
        dataset = dataset.remove_columns(["text"])
        return dataset

    train_dataset = prepare_dataset(train_df)
    test_dataset = prepare_dataset(test_df)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        }

    training_args = TrainingArguments(
        output_dir=str(ROOT / "outputs" / "training_baseline"),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        seed=42,
    )

    data_collator = DataCollatorWithPadding(tokenizer=baseline.tokenizer)

    trainer = Trainer(
        model=baseline.model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("\nStarting baseline fine-tuning...")
    trainer.train()

    print("\nTest-set results:")
    metrics = trainer.evaluate()
    print(metrics)

    predictions = trainer.predict(test_dataset)
    predicted_ids = np.argmax(predictions.predictions, axis=-1)

    print("\nClassification report:")
    print(
        classification_report(
            test_df["labels"].astype(int),
            predicted_ids,
            labels=list(range(len(label2id))),
            target_names=[id2label[i] for i in range(len(id2label))],
            zero_division=0,
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUTPUT_DIR))
    baseline.tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"\nBaseline model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
