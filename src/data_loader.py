from pathlib import Path
from typing import Optional, Union, Tuple, Dict
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"
DEFAULT_DATA_PATH = ROOT / "data" / "annotated" / "sample_punjabi_humor_dataset.csv"

STANDARD_LABELS = [
    "dark_humor",
    "non_humorous",
    "offensive_humor",
    "regular_humor",
    "sarcasm",
]


def _get_default_data_path() -> Path:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            rel = cfg.get("paths", {}).get("data", {}).get("annotated")
            if rel and (ROOT / rel).exists():
                return ROOT / rel
        except Exception:
            pass
    return DEFAULT_DATA_PATH


def load_data(
    data_path: Optional[Union[str, Path]] = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int], Dict[int, str]]:
    """
    Loads dataset from CSV, validates required columns, encodes labels consistently,
    and returns stratified train and test splits.
    """
    path = Path(data_path) if data_path else _get_default_data_path()
    if not path.is_absolute():
        path = ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    print(f"[DATA LOADER] Loading dataset from: {path}")
    df = pd.read_csv(path)

    # Standardize column names (lowercase & stripped)
    df.columns = [c.strip().lower() for c in df.columns]

    # Flexible column mapping if user's dataset used slightly different names
    col_mapping = {
        "utterance": "text",
        "sentence": "text",
        "content": "text",
        "label": "primary_label",
        "category": "primary_label",
        "class": "primary_label",
    }
    for old_col, new_col in col_mapping.items():
        if old_col in df.columns and new_col not in df.columns:
            df = df.rename(columns={old_col: new_col})

    required = ["text", "primary_label"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Dataset must contain 'text' and 'primary_label' "
            f"(Found columns: {list(df.columns)})"
        )

    df = df.dropna(subset=required).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["primary_label"] = df["primary_label"].astype(str).str.strip()
    df = df[df["text"] != ""]

    # Use standard 5 labels if matched, otherwise infer sorted unique labels
    dataset_labels = sorted(df["primary_label"].unique())
    all_standard = all(l in STANDARD_LABELS for l in dataset_labels)
    if all_standard:
        labels = STANDARD_LABELS
    else:
        labels = dataset_labels

    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}

    df["labels"] = df["primary_label"].map(label2id)

    # Ensure all labels were mapped
    unmapped = df[df["labels"].isna()]
    if not unmapped.empty:
        raise ValueError(f"Unrecognized labels found: {unmapped['primary_label'].unique()}")

    df["labels"] = df["labels"].astype(int)

    # Stratified split if each class has >= 2 examples
    min_count = df["primary_label"].value_counts().min()
    stratify = df["primary_label"] if min_count >= 2 else None

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    print(f"Total instances: {len(df)}")
    print(f"Train split:     {len(train_df)} ({100 - int(test_size*100)}%)")
    print(f"Test split:      {len(test_df)} ({int(test_size*100)}%)")
    print("Class distribution:\n" + df["primary_label"].value_counts().to_string())

    return train_df, test_df, label2id, id2label
