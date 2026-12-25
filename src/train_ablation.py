import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    set_seed,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_loader import load_data_splits
from src.baseline import PunjabiBaseline
from src.retrieval.retriever import CulturalKnowledgeManager

CONFIG_PATH = ROOT / "config" / "config.yaml"
DRIVE_OUT = Path("/content/drive/MyDrive/punjabi_rag_outputs")

CONDITIONS = {
    "A": ("zero_context", None),
    "B": ("pan_indian", "indian"),
    "C": ("punjabi_specific", "punjabi"),
    "D": ("western_mismatched", "western"),
}

HUMOR_3CLASS_MAP = {
    "non_humorous": "non_humorous",
    "sarcasm": "sarcasm",
    "dark_humor": "other_humor",
    "regular_humor": "other_humor",
    "offensive_humor": "other_humor",
}


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
            loss_fct = nn.CrossEntropyLoss(weight=weights)
        else:
            loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train controlled cultural ablation models.")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--model_name", type=str, default="xlm-roberta-base")
    parser.add_argument("--label_mode", type=str, default="3class", choices=["3class", "5class"])
    parser.add_argument("--gating", type=str, default="dense", choices=["dense", "oracle"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["A", "C"],
        choices=["A", "B", "C", "D"],
    )
    parser.add_argument("--rebuild_indexes", action="store_true")
    return parser.parse_args()


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_3class_mapping(train_df, val_df, test_df):
    label2id = {"non_humorous": 0, "sarcasm": 1, "other_humor": 2}
    id2label = {v: k for k, v in label2id.items()}
    for d in (train_df, val_df, test_df):
        d["primary_label_orig"] = d["primary_label"]
        d["primary_label"] = d["primary_label"].map(HUMOR_3CLASS_MAP)
        d["labels"] = d["primary_label"].map(label2id).astype(int)
    print("\n[LABEL MODE: 3-CLASS] Train distribution:")
    print(train_df["primary_label"].value_counts().to_string())
    return train_df, val_df, test_df, label2id, id2label


def make_condition_pairs(df, condition, knowledge_manager, config, gating="dense"):
    """Return list of (utterance, context_or_empty) pairs."""
    _, corpus = CONDITIONS[condition]
    raw_texts = df["text"].fillna("").astype(str).str.strip().tolist()
    deps = df["culture_dependency"].fillna(0).astype(int).tolist()

    if corpus is None:
        return [(t, "") for t in raw_texts]

    retrieval_cfg = config.get("retrieval", {})
    top_k = int(retrieval_cfg.get("top_k", 2))
    min_score = float(retrieval_cfg.get("min_score", 0.35))

    retriever = knowledge_manager.get_retriever(corpus)
    pairs = []
    hits = 0
    for text, dep in zip(raw_texts, deps):
        if gating == "oracle":
            if dep == 1:
                results = retriever.retrieve(text, top_k=top_k, min_score=0.0)
                context = retriever.format_for_model(results).strip()
            else:
                context = ""
        else:
            results = retriever.retrieve(text, top_k=top_k, min_score=min_score)
            context = retriever.format_for_model(results).strip()

        if context:
            hits += 1
        pairs.append((text, context))

    print(f"  [Cond {condition} | {gating}] Context attached for {hits}/{len(raw_texts)} rows")
    return pairs


def make_hf_dataset(pairs, labels, tokenizer, max_length=256):
    dataset = Dataset.from_dict({
        "text": [p[0] for p in pairs],
        "context": [p[1] for p in pairs],
        "labels": [int(x) for x in labels],
    })

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            batch["context"],
            truncation="only_second",
            max_length=max_length,
        )

    dataset = dataset.map(tokenize_batch, batched=True)
    dataset = dataset.remove_columns(["text", "context"])
    return dataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
    }


def train_one_condition(
    condition, train_pairs, val_pairs, test_pairs,
    train_df, val_df, test_df, label2id, id2label, args
):
    condition_name, _ = CONDITIONS[condition]
    tag = f"{args.model_name.replace('/', '_')}_{args.label_mode}_{args.gating}_{condition}_seed{args.seed}"
    trainer_output = ROOT / "outputs" / tag

    set_seed(args.seed)
    baseline = PunjabiBaseline(
        model_name=args.model_name,
        label2id=label2id,
        id2label=id2label,
        max_length=256,
    )

    train_dataset = make_hf_dataset(train_pairs, train_df["labels"].tolist(), baseline.tokenizer)
    val_dataset = make_hf_dataset(val_pairs, val_df["labels"].tolist(), baseline.tokenizer)
    test_dataset = make_hf_dataset(test_pairs, test_df["labels"].tolist(), baseline.tokenizer)

    y_train = np.array(train_df["labels"].astype(int).tolist())
    present_classes = np.unique(y_train)
    weights = np.ones(len(label2id), dtype=np.float32)
    computed = compute_class_weight(class_weight="balanced", classes=present_classes, y=y_train)
    for cls_idx, w in zip(present_classes, computed):
        weights[int(cls_idx)] = float(w)
    class_weights = torch.tensor(weights, dtype=torch.float32)

    training_args = TrainingArguments(
        output_dir=str(trainer_output),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=20,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        fp16=torch.cuda.is_available(),
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=baseline.model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=baseline.tokenizer),
        compute_metrics=compute_metrics,
    )

    print(f"\n=== CONDITION {condition} ({condition_name}) | {args.model_name} | {args.label_mode} | {args.gating} | seed={args.seed} ===")
    trainer.train()

    test_metrics = trainer.evaluate(eval_dataset=test_dataset)
    preds_out = trainer.predict(test_dataset)
    predicted_ids = np.argmax(preds_out.predictions, axis=-1)

    print(f"\nCondition {condition} HELD-OUT TEST metrics: {test_metrics}")
    print(classification_report(
        test_df["labels"].astype(int).tolist(),
        predicted_ids,
        labels=list(range(len(label2id))),
        target_names=[id2label[i] for i in range(len(id2label))],
        zero_division=0,
    ))

    # Slice report on culture_dependency == 1
    dep_mask = (test_df["culture_dependency"].fillna(0).astype(int) == 1).values
    if dep_mask.sum() > 0:
        dep_f1 = f1_score(
            test_df["labels"].astype(int).values[dep_mask],
            predicted_ids[dep_mask],
            average="macro",
            zero_division=0,
        )
        dep_acc = accuracy_score(
            test_df["labels"].astype(int).values[dep_mask],
            predicted_ids[dep_mask],
        )
        print(f"  -> culture_dependency=1 slice (n={dep_mask.sum()}): acc={dep_acc:.4f}, macro_f1={dep_f1:.4f}")
    else:
        dep_acc, dep_f1 = 0.0, 0.0

    pred_df = test_df.copy()
    pred_df["predicted_id"] = predicted_ids
    pred_df["predicted_label"] = [id2label[int(x)] for x in predicted_ids]
    pred_df["condition"] = condition
    pred_df["gating"] = args.gating
    pred_df["seed"] = args.seed

    for out_root in [ROOT / "results" / "ablation_predictions", DRIVE_OUT / "predictions"]:
        out_root.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(out_root / f"{tag}_preds.csv", index=False)

    return {
        "model_name": args.model_name,
        "label_mode": args.label_mode,
        "gating": args.gating,
        "condition": condition,
        "condition_name": condition_name,
        "seed": args.seed,
        "accuracy": float(test_metrics.get("eval_accuracy", 0.0)),
        "macro_f1": float(test_metrics.get("eval_macro_f1", 0.0)),
        "dep1_acc": float(dep_acc),
        "dep1_macro_f1": float(dep_f1),
    }


def main():
    args = parse_args()
    config = load_config()

    train_df, val_df, test_df, label2id, id2label = load_data_splits(
        data_path=args.data_path,
        val_size=0.15,
        test_size=0.15,
        random_state=args.seed,
    )

    if args.label_mode == "3class":
        train_df, val_df, test_df, label2id, id2label = apply_3class_mapping(
            train_df, val_df, test_df
        )

    knowledge_manager = CulturalKnowledgeManager(config)
    if args.rebuild_indexes:
        knowledge_manager.build_all_indexes()
    else:
        knowledge_manager.load_all_indexes()

    all_results = []
    for condition in args.conditions:
        train_pairs = make_condition_pairs(train_df, condition, knowledge_manager, config, gating=args.gating)
        val_pairs = make_condition_pairs(val_df, condition, knowledge_manager, config, gating=args.gating)
        test_pairs = make_condition_pairs(test_df, condition, knowledge_manager, config, gating=args.gating)

        res = train_one_condition(
            condition, train_pairs, val_pairs, test_pairs,
            train_df, val_df, test_df, label2id, id2label, args
        )
        all_results.append(res)

    df_res = pd.DataFrame(all_results)
    print("\n=== SUMMARY ===")
    print(df_res.to_string(index=False))

    out_name = f"summary_{args.model_name.replace('/', '_')}_{args.label_mode}_{args.gating}_seed{args.seed}.csv"
    for out_dir in [ROOT / "results", DRIVE_OUT]:
        out_dir.mkdir(parents=True, exist_ok=True)
        df_res.to_csv(out_dir / out_name, index=False)


if __name__ == "__main__":
    main()