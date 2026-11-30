"""
Controlled four-condition XLM-R ablation training.

Condition A is deliberately identical to src/train.py:
- same raw text (no prefix and no text cleaning)
- same XLM-R checkpoint and max length
- same train/test split from load_data()
- same optimizer/training arguments
- same class weighting policy (none)

Conditions B/C/D differ from A only by the retrieved context prepended to
the same original utterance. All conditions are trained from a fresh model
initialized with the same random seed.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    set_seed,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_loader import load_data
from src.baseline import PunjabiBaseline
from src.retrieval.retriever import CulturalKnowledgeManager

CONFIG_PATH = ROOT / "config" / "config.yaml"

CONDITIONS = {
    "A": ("zero_context", None),
    "B": ("pan_indian", "indian"),
    "C": ("punjabi_specific", "punjabi"),
    "D": ("western_mismatched", "western"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train controlled XLM-R cultural ablation models."
    )
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["A", "B", "C", "D"],
        choices=["A", "B", "C", "D"],
    )
    parser.add_argument(
        "--rebuild_indexes",
        action="store_true",
        help="Force rebuilding cultural indexes from the source knowledge files.",
    )
    return parser.parse_args()


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def make_condition_texts(df, condition, knowledge_manager, config):
    """
    Return model inputs in the original dataframe order.

    IMPORTANT: A returns exactly df['text'].str.strip(), matching train.py.
    For B/C/D, the original utterance is preserved verbatim and only retrieved
    context is added. The cleaner is intentionally not applied to model input,
    so preprocessing does not become an extra experimental variable.
    """
    _, corpus = CONDITIONS[condition]
    raw_texts = df["text"].fillna("").astype(str).str.strip().tolist()

    if corpus is None:
        return raw_texts

    retrieval_cfg = config.get("retrieval", {})
    top_k = int(retrieval_cfg.get("top_k", 2))
    min_score = float(retrieval_cfg.get("min_score", 0.0))

    retriever = knowledge_manager.get_retriever(corpus)
    if retriever is None:
        raise RuntimeError(f"No retriever initialized for corpus '{corpus}'.")

    prepared = []
    for text in raw_texts:
        # Query with original text. The model still receives the untouched text.
        results = retriever.retrieve(
            text,
            top_k=top_k,
            min_score=min_score,
        )
        context = retriever.format_for_model(results).strip()

        if context:
            model_input = f"Cultural Context: {context} | Utterance: {text}"
        else:
            # Do not inject an empty context marker.
            model_input = text

        prepared.append(model_input)

    return prepared


def make_hf_dataset(texts, labels, baseline):
    dataset = Dataset.from_dict({
        "text": list(texts),
        "labels": [int(x) for x in labels],
    })

    def tokenize_batch(batch):
        # Same tokenizer method and max_length as src/train.py.
        return baseline.tokenize(batch["text"])

    dataset = dataset.map(tokenize_batch, batched=True)
    dataset = dataset.remove_columns(["text"])
    return dataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(
            labels, predictions, average="macro", zero_division=0
        ),
    }


def train_one_condition(
    condition,
    train_texts,
    test_texts,
    train_df,
    test_df,
    label2id,
    id2label,
    args,
):
    condition_name, _ = CONDITIONS[condition]
    output_dir = ROOT / "models" / f"xlmr_{condition_name}"
    trainer_output = ROOT / "outputs" / f"training_{condition_name}"

    # Reset before model construction so the classification head starts from
    # the same random initialization for every condition.
    set_seed(args.seed)

    model_name = "xlm-roberta-base"
    baseline = PunjabiBaseline(
        model_name=model_name,
        label2id=label2id,
        id2label=id2label,
        max_length=256,  # same default as src/baseline.py / train.py
    )

    train_dataset = make_hf_dataset(
        train_texts, train_df["labels"].tolist(), baseline
    )
    test_dataset = make_hf_dataset(
        test_texts, test_df["labels"].tolist(), baseline
    )

    training_args = TrainingArguments(
        output_dir=str(trainer_output),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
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

    print("\n" + "=" * 72)
    print(f"CONDITION {condition}: {condition_name}")
    print(f"Epochs={args.epochs}, batch={args.batch_size}, "
          f"lr={args.learning_rate}, seed={args.seed}, max_length=256")
    print(f"Train examples={len(train_dataset)}, test examples={len(test_dataset)}")
    print("=" * 72)

    trainer.train()

    # This matches train.py's final evaluation behavior. Note that the
    # repository's existing train.py also evaluates the test split per epoch;
    # for publication-quality final results, use a separate validation split.
    metrics = trainer.evaluate(eval_dataset=test_dataset)
    predictions_output = trainer.predict(test_dataset)
    predicted_ids = np.argmax(predictions_output.predictions, axis=-1)

    print(f"\nCondition {condition} test metrics: {metrics}")
    print(classification_report(
        test_df["labels"].astype(int).tolist(),
        predicted_ids,
        labels=list(range(len(label2id))),
        target_names=[id2label[i] for i in range(len(id2label))],
        zero_division=0,
    ))

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    baseline.tokenizer.save_pretrained(str(output_dir))

    prediction_df = test_df.copy()
    prediction_df["predicted_id"] = predicted_ids
    prediction_df["predicted_label"] = [
        id2label[int(x)] for x in predicted_ids
    ]
    prediction_df["condition"] = condition
    prediction_path = ROOT / "results" / "ablation_predictions"
    prediction_path.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(
        prediction_path / f"condition_{condition}_predictions.csv",
        index=False,
    )

    return {
        "condition": condition,
        "condition_name": condition_name,
        "metrics": {
            k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float, np.integer, np.floating))
        },
        "model_dir": str(output_dir),
    }


def main():
    args = parse_args()
    config = load_config()

    print("=" * 72)
    print("CONTROLLED FOUR-CONDITION ABLATION TRAINING")
    print("Condition A is configured to match src/train.py.")
    print("=" * 72)

    # Use exactly the same data loader, test_size and random_state as train.py.
    train_df, test_df, label2id, id2label = load_data(data_path=args.data_path)

    # Export the exact split used by this run for traceability.
    eval_dir = ROOT / "data" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    split_export = test_df.copy()
    split_export["primary_label"] = split_export["labels"].map(id2label)
    split_export.to_csv(eval_dir / "test_split_used_by_ablation.csv", index=False)

    # One manager only. load_all_indexes() loads existing indexes or builds
    # missing ones; the old script redundantly built and loaded twice.
    knowledge_manager = CulturalKnowledgeManager(config)
    if args.rebuild_indexes:
        knowledge_manager.build_all_indexes()
    else:
        knowledge_manager.load_all_indexes()

    all_results = []
    for condition in args.conditions:
        train_texts = make_condition_texts(
            train_df, condition, knowledge_manager, config
        )
        test_texts = make_condition_texts(
            test_df, condition, knowledge_manager, config
        )

        result = train_one_condition(
            condition=condition,
            train_texts=train_texts,
            test_texts=test_texts,
            train_df=train_df,
            test_df=test_df,
            label2id=label2id,
            id2label=id2label,
            args=args,
        )
        all_results.append(result)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for item in all_results:
        row = {
            "condition": item["condition"],
            "condition_name": item["condition_name"],
            "model_dir": item["model_dir"],
        }
        row.update(item["metrics"])
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(
        results_dir / "ablation_training_summary.csv", index=False
    )
    with open(results_dir / "ablation_training_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("ABLATION TRAINING COMPLETE")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSummary saved to: {results_dir / 'ablation_training_summary.csv'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
