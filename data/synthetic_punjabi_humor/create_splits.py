"""
Create train/validation/test splits with stratification.
"""

import csv
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


def create_splits(input_path: Path, output_dir: Path):
    """Create stratified train/validation/test splits."""
    # Load dataset
    df = pd.read_csv(input_path)
    print(f"[INFO] Loaded {len(df)} unique records")
    
    # Stratify by primary_label and script_type
    df['stratify_key'] = df['primary_label'] + '_' + df['script_type']
    
    # First split: 70% train, 30% temp
    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        stratify=df['stratify_key'],
        random_state=42
    )
    
    # Second split: 15% val, 15% test (from temp)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df['stratify_key'],
        random_state=42
    )
    
    # Remove stratify_key column
    for split_df in [train_df, val_df, test_df]:
        if 'stratify_key' in split_df.columns:
            split_df = split_df.drop(columns=['stratify_key'])
    
    print(f"[INFO] Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"[INFO] Validation: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"[INFO] Test: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    # Save splits
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "validation.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    
    print(f"[INFO] Saved splits to {output_dir}")
    
    # Check for data leakage by scenario_group_id
    train_scenarios = set(train_df['scenario_group_id'])
    val_scenarios = set(val_df['scenario_group_id'])
    test_scenarios = set(test_df['scenario_group_id'])
    
    val_leak = train_scenarios & val_scenarios
    test_leak = train_scenarios & test_scenarios
    
    if val_leak:
        print(f"[WARNING] Scenario leakage between train and validation: {len(val_leak)} scenarios")
    if test_leak:
        print(f"[WARNING] Scenario leakage between train and test: {len(test_leak)} scenarios")
    
    if not val_leak and not test_leak:
        print(f"[INFO] No scenario leakage detected")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    input_path = Path(__file__).parent / "punjabi_humor_unique.csv"
    output_dir = Path(__file__).parent
    
    train_df, val_df, test_df = create_splits(input_path, output_dir)
