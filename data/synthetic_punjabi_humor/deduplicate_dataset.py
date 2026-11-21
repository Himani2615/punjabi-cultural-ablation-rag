"""
Remove duplicates from the generated dataset.
"""

import csv
from pathlib import Path
from collections import Counter


def deduplicate_dataset(input_path: Path, output_path: Path):
    """Remove duplicate text entries."""
    with open(input_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        records = list(reader)
    
    print(f"[INFO] Original records: {len(records)}")
    
    # Track seen texts
    seen_texts = set()
    unique_records = []
    
    for record in records:
        text = record['text']
        if text not in seen_texts:
            seen_texts.add(text)
            unique_records.append(record)
    
    print(f"[INFO] Unique records: {len(unique_records)}")
    print(f"[INFO] Removed {len(records) - len(unique_records)} duplicates")
    
    # Save unique records
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        if unique_records:
            writer = csv.DictWriter(f, fieldnames=unique_records[0].keys())
            writer.writeheader()
            writer.writerows(unique_records)
    
    print(f"[INFO] Saved unique records to {output_path}")
    
    return unique_records


if __name__ == "__main__":
    input_path = Path(__file__).parent / "punjabi_humor_master.csv"
    output_path = Path(__file__).parent / "punjabi_humor_unique.csv"
    
    unique_records = deduplicate_dataset(input_path, output_path)
