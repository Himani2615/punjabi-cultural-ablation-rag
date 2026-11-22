"""
Reproducible Ablation Experiment Runner.
Executes the four-condition cultural ablation matrix across an evaluation dataset:
- Condition A: Zero Context (Baseline)
- Condition B: Pan-Indian Context
- Condition C: Punjabi-Specific Context (Proposed System)
- Condition D: Western / Mismatched Control (Negative Control)

Outputs:
- results/ablation_results.json: Full per-instance execution logs
- results/ablation_summary.csv: Tabular comparison of metrics
"""

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from src.orchestrator import PunjabiHumorOrchestrator
from src.evaluation.metrics import AblationEvaluator


def parse_args():
    parser = argparse.ArgumentParser(description="Run 4-Condition Cultural Ablation Study")
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/annotated/sample_punjabi_humor_dataset.csv",
        help="Path to evaluation dataset CSV",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=2,
        help="Number of cultural context documents to retrieve per query",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory where evaluation JSON and CSV summaries will be saved",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = ROOT_DIR / args.data_path if not Path(args.data_path).is_absolute() else Path(args.data_path)
    output_dir = ROOT_DIR / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        print(f"[ERROR] Evaluation dataset not found at: {data_path}")
        sys.exit(1)

    print("=" * 70)
    print("PUNJABI CULTURAL ABLATION STUDY: EVALUATION RUNNER")
    print("=" * 70)
    print(f"Dataset:    {data_path}")
    print(f"Top-K:      {args.top_k}")
    print(f"Output Dir: {output_dir}\n")

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} evaluation instances.")

    orchestrator = PunjabiHumorOrchestrator(top_k=args.top_k)

    detailed_results = []
    condition_records = {"A": [], "B": [], "C": [], "D": []}

    print("\nRunning ablation evaluation across all instances...")
    for idx, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        inst_id = str(row.get("id", f"inst_{idx:04d}"))
        ground_truth = str(row.get("primary_label", "")) if "primary_label" in row else None
        culture_dep = int(row.get("culture_dependency", 0)) if "culture_dependency" in row else 0

        eval_res = orchestrator.run_ablation_study(
            input_text=text,
            instance_id=inst_id,
            ground_truth=ground_truth,
            culture_dependency=culture_dep,
        )

        detailed_results.append({
            "id": inst_id,
            "text": text,
            "ground_truth": ground_truth,
            "culture_dependency": culture_dep,
            "evaluations": eval_res,
        })

        condition_records["A"].append(eval_res["condition_A_no_context"])
        condition_records["B"].append(eval_res["condition_B_pan_indian"])
        condition_records["C"].append(eval_res["condition_C_punjabi_specific"])
        condition_records["D"].append(eval_res["condition_D_western_control"])

    # Save detailed JSON logs
    results_json = output_dir / "ablation_results.json"
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved detailed execution logs to: {results_json}")

    # Compute comparative metrics across conditions
    summary_rows = []
    cond_names = {
        "A": "Condition A (Zero Context)",
        "B": "Condition B (Pan-Indian Context)",
        "C": "Condition C (Punjabi Context - Proposed)",
        "D": "Condition D (Western Context - Control)",
    }

    for cond, records in condition_records.items():
        y_true = [r["ground_truth"] for r in records if r["ground_truth"] and r["predicted_label"]]
        y_pred = [r["predicted_label"] for r in records if r["ground_truth"] and r["predicted_label"]]

        if y_true and y_pred:
            metrics = AblationEvaluator.compute_classification_metrics(y_true, y_pred)
            acc = metrics.get("accuracy", 0.0)
            macro_f1 = metrics.get("macro_f1", 0.0)
            fpor = AblationEvaluator.compute_fpor(records)
        else:
            acc = None
            macro_f1 = None
            fpor = None

        summary_rows.append({
            "condition": cond,
            "condition_name": cond_names[cond],
            "total_instances": len(records),
            "classifier_status": records[0]["classifier_status"] if records else "unknown",
            "accuracy": round(acc, 4) if acc is not None else "N/A (Pending)",
            "macro_f1": round(macro_f1, 4) if macro_f1 is not None else "N/A (Pending)",
            "fpor": round(fpor, 4) if fpor is not None else "N/A (Pending)",
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_dir / "ablation_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved ablation summary table to: {summary_csv}")

    print("\n" + "=" * 70)
    print("FOUR-CONDITION ABLATION SUMMARY")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
