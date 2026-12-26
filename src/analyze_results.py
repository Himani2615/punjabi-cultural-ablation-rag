"""
Punjabi Cultural RAG Ablation Results Analysis Script

This script:
1. Loads and merges all summary_*.csv files into a single summary table
2. Runs McNemar's test for key model comparisons
3. Extracts qualitative error-analysis examples
4. Generates publication-ready LaTeX tables
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import binomtest
import warnings
warnings.filterwarnings('ignore')


def load_summaries(outputs_dir: Path) -> pd.DataFrame:
    """Load and merge all summary_*.csv files."""
    summary_files = list(outputs_dir.glob("summary_*.csv"))
    summaries = []
    
    for f in summary_files:
        df = pd.read_csv(f)
        summaries.append(df)
        print(f"Loaded {f.name}: {len(df)} rows")
    
    merged = pd.concat(summaries, ignore_index=True)
    print(f"\nMerged summary: {len(merged)} rows")
    return merged


def load_predictions(outputs_dir: Path) -> dict:
    """Load all prediction files into a dictionary."""
    pred_files = list((outputs_dir / "predictions").glob("*.csv"))
    predictions = {}
    
    for f in pred_files:
        key = f.stem.replace("_preds", "")
        predictions[key] = pd.read_csv(f)
        print(f"Loaded {f.name}: {len(predictions[key])} rows")
    
    return predictions


def compute_metrics_from_predictions(df: pd.DataFrame, slice_name: str = "ALL") -> dict:
    """
    Compute accuracy and macro F1 from predictions dataframe.
    
    For oracle/dense files: uses 'labels' (0,1,2) vs 'predicted_id'
    For baseline files: uses 'labels' vs 'predicted_id' (but labels are encoded differently)
    """
    if 'labels' not in df.columns or 'predicted_id' not in df.columns:
        return None
    
    # Apply slice if needed
    if slice_name == "dep1":
        if 'culture_dependency' not in df.columns:
            # Baseline files don't have culture_dependency column
            return None
        df_slice = df[df['culture_dependency'] == 1].copy()
    else:
        df_slice = df.copy()
    
    if len(df_slice) == 0:
        return None
    
    # For baseline files, labels are encoded differently (0=non_humorous, 4=sarcasm, etc.)
    # We need to handle this by comparing predicted_label vs primary_label
    if 'primary_label' in df.columns and 'predicted_label' in df.columns:
        y_true = df_slice['primary_label']
        y_pred = df_slice['predicted_label']
    else:
        # For oracle/dense files, use labels (0,1,2) and predicted_id
        y_true = df_slice['labels']
        y_pred = df_slice['predicted_id']
    
    accuracy = (y_true == y_pred).mean()
    
    # Compute macro F1
    labels = sorted(y_true.unique())
    f1_scores = []
    for label in labels:
        tp = ((y_true == label) & (y_pred == label)).sum()
        fp = ((y_true != label) & (y_pred == label)).sum()
        fn = ((y_true == label) & (y_pred != label)).sum()
        
        if tp + fp + fn == 0:
            f1 = 0.0
        else:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
    
    macro_f1 = np.mean(f1_scores)
    
    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'n_samples': len(df_slice)
    }


def reconcile_summary_with_predictions(summary_df: pd.DataFrame, predictions: dict) -> pd.DataFrame:
    """
    Reconcile summary CSV with predictions by computing metrics from predictions
    where summary entries are missing or incomplete.
    """
    # Parse prediction file keys to extract model, condition, gating, seed
    new_rows = []
    
    for key, df in predictions.items():
        # Parse key
        # Examples:
        # google_muril-base-cased_3class_oracle_A_seed42
        # xlm-roberta-base_3class_oracle_A_seed42
        # xlm-roberta-base_3class_dense_C_seed42
        # xlm-roberta-base_A_seed42 (baseline, no gating)
        
        parts = key.split('_')
        
        if '3class' in key:
            # Oracle or dense
            if 'oracle' in key:
                gating = 'oracle'
            elif 'dense' in key:
                gating = 'dense'
            else:
                gating = 'none'
            
            # Find condition (A, C, D)
            condition = None
            for p in parts:
                if p in ['A', 'C', 'D']:
                    condition = p
                    break
            
            # Find seed
            seed = None
            for p in parts:
                if p.startswith('seed'):
                    seed = int(p.replace('seed', ''))
                    break
            
            # Model name
            if 'google_muril' in key:
                model_name = 'google/muril-base-cased'
            elif 'xlm-roberta-base' in key:
                model_name = 'xlm-roberta-base'
            else:
                model_name = 'unknown'
            
            label_mode = '3class'
        else:
            # Baseline (no gating)
            gating = 'none'
            condition = None
            seed = None
            for p in parts:
                if p in ['A', 'C']:
                    condition = p
                elif p.startswith('seed'):
                    seed = int(p.replace('seed', ''))
            
            if 'xlm-roberta-base' in key:
                model_name = 'xlm-roberta-base'
            else:
                model_name = 'unknown'
            
            label_mode = 'unknown'
        
        if condition is None or seed is None:
            continue
        
        # Check if this entry exists in summary
        mask = (
            (summary_df['model_name'] == model_name) &
            (summary_df['condition'] == condition) &
            (summary_df['seed'] == seed)
        )
        
        if 'gating' in summary_df.columns:
            mask &= (summary_df['gating'] == gating)
        
        existing = summary_df[mask]
        
        if len(existing) == 0:
            # Missing entry - compute from predictions
            print(f"\nComputing metrics for missing entry: {model_name}, {gating}, {condition}, seed={seed}")
            
            metrics_all = compute_metrics_from_predictions(df, "ALL")
            metrics_dep1 = compute_metrics_from_predictions(df, "dep1")
            
            if metrics_all:
                row = {
                    'model_name': model_name,
                    'label_mode': label_mode,
                    'gating': gating,
                    'condition': condition,
                    'condition_name': {'A': 'zero_context', 'C': 'punjabi_specific', 'D': 'western_mismatched'}.get(condition, condition),
                    'seed': seed,
                    'accuracy': metrics_all['accuracy'],
                    'macro_f1': metrics_all['macro_f1'],
                    'dep1_acc': metrics_dep1['accuracy'] if metrics_dep1 else None,
                    'dep1_macro_f1': metrics_dep1['macro_f1'] if metrics_dep1 else None,
                    'computed_from_predictions': True
                }
                new_rows.append(row)
                print(f"  ALL: acc={metrics_all['accuracy']:.4f}, f1={metrics_all['macro_f1']:.4f}")
                if metrics_dep1:
                    print(f"  DEP1: acc={metrics_dep1['accuracy']:.4f}, f1={metrics_dep1['macro_f1']:.4f}")
    
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        summary_df = pd.concat([summary_df, new_df], ignore_index=True)
        print(f"\nAdded {len(new_rows)} computed rows to summary")
    
    return summary_df


def run_mcnemar_test(pred1: pd.DataFrame, pred2: pd.DataFrame, slice_name: str = "ALL") -> dict:
    """
    Run McNemar's test comparing two prediction sets.
    Returns test statistic, p-value, and contingency table.
    """
    # Merge on id
    merged = pred1[['id', 'predicted_id']].merge(
        pred2[['id', 'predicted_id']], 
        on='id', 
        suffixes=('_1', '_2')
    )
    
    # Apply slice if needed
    if slice_name == "dep1" and 'culture_dependency' in pred1.columns:
        dep_ids = pred1[pred1['culture_dependency'] == 1]['id']
        merged = merged[merged['id'].isin(dep_ids)]
    
    if len(merged) == 0:
        return None
    
    # Compare with ground truth (labels from pred1)
    if 'labels' in pred1.columns:
        merged = merged.merge(pred1[['id', 'labels']], on='id')
        y_true = merged['labels']
    elif 'primary_label' in pred1.columns:
        # For baseline files, use primary_label
        merged = merged.merge(pred1[['id', 'primary_label']], on='id')
        y_true = merged['primary_label']
    else:
        return None
    
    y_pred1 = merged['predicted_id_1']
    y_pred2 = merged['predicted_id_2']
    
    # Build contingency table
    # b: model 1 correct, model 2 incorrect
    # c: model 1 incorrect, model 2 correct
    b = ((y_pred1 == y_true) & (y_pred2 != y_true)).sum()
    c = ((y_pred1 != y_true) & (y_pred2 == y_true)).sum()
    
    # McNemar's test
    if b + c == 0:
        # No discordant pairs
        statistic = 0
        p_value = 1.0
    else:
        # Use exact binomial test for small samples
        p_value = binomtest(min(b, c), b + c, 0.5, alternative='two-sided').pvalue
        statistic = (abs(b - c) - 1)**2 / (b + c) if b + c > 0 else 0
    
    return {
        'statistic': statistic,
        'p_value': p_value,
        'b': b,
        'c': c,
        'n': len(merged),
        'significant': p_value < 0.05
    }


def extract_error_examples(predictions: dict) -> pd.DataFrame:
    """
    Extract examples where MuRIL Oracle C fixes errors from MuRIL Oracle A
    on culture_dependency=1 samples.
    """
    key_a = 'google_muril-base-cased_3class_oracle_A_seed42'
    key_c = 'google_muril-base-cased_3class_oracle_C_seed42'
    
    if key_a not in predictions or key_c not in predictions:
        print(f"Missing required prediction files for error analysis")
        return None
    
    pred_a = predictions[key_a]
    pred_c = predictions[key_c]
    
    # Merge predictions
    merged = pred_a[['id', 'text', 'labels', 'predicted_id', 'culture_dependency', 'culture_tag']].merge(
        pred_c[['id', 'predicted_id']], 
        on='id', 
        suffixes=('_a', '_c')
    )
    
    # Filter for culture_dependency=1
    merged = merged[merged['culture_dependency'] == 1]
    
    # Find cases where A is wrong but C is correct
    merged['a_correct'] = merged['predicted_id_a'] == merged['labels']
    merged['c_correct'] = merged['predicted_id_c'] == merged['labels']
    
    fixed = merged[(~merged['a_correct']) & (merged['c_correct'])]
    
    return fixed[['id', 'text', 'labels', 'predicted_id_a', 'predicted_id_c', 'culture_tag']]


def generate_latex_table(summary_df: pd.DataFrame, mcnemar_results: dict) -> str:
    """Generate publication-ready LaTeX table."""
    
    # Clean up: remove rows with nan gating, replace with 'baseline' for baseline models
    summary_df = summary_df.copy()
    summary_df['gating'] = summary_df['gating'].fillna('baseline')
    
    # Remove duplicate baseline entries (keep only those with gating='baseline')
    summary_df = summary_df[~((summary_df['gating'] == 'none') & (summary_df['model_name'] == 'xlm-roberta-base'))]
    
    # Sort by model, gating, condition, seed
    summary_df = summary_df.sort_values(['model_name', 'gating', 'condition', 'seed'])
    
    latex = r"""\begin{table}[h]
\centering
\caption{Main Results: Punjabi Cultural RAG Ablation Study}
\label{tab:main_results}
\begin{tabular}{lcccccc}
\toprule
Model & Gating & Cond. & Seed & Acc. & Macro F1 & Dep-1 Acc. \\
\midrule
"""
    
    for _, row in summary_df.iterrows():
        model_short = row['model_name'].split('/')[-1] if '/' in row['model_name'] else row['model_name']
        model_short = model_short.replace('google/', '').replace('xlm-', 'XLM-')
        
        acc = f"{row['accuracy']:.3f}" if pd.notna(row['accuracy']) else "N/A"
        f1 = f"{row['macro_f1']:.3f}" if pd.notna(row['macro_f1']) else "N/A"
        dep1_acc = f"{row['dep1_acc']:.3f}" if pd.notna(row['dep1_acc']) else "N/A"
        
        latex += f"{model_short} & {row['gating']} & {row['condition']} & {row['seed']} & {acc} & {f1} & {dep1_acc} \\\\\n"
    
    latex += r"""\midrule
\multicolumn{7}{l}{\textbf{McNemar's Test Results (p-values):}} \\
"""
    
    for comparison, result in mcnemar_results.items():
        if result:
            sig = "$^*$" if result['significant'] else ""
            p_val = f"{result['p_value']:.4f}" if result['p_value'] >= 0.0001 else "<0.0001"
            latex += f"{comparison}: {p_val}{sig} ($b={result['b']}, c={result['c']}$) \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\footnotesize{$^*$ p < 0.05$}
\end{table}
"""
    
    return latex


def main():
    outputs_dir = Path(__file__).parent.parent / "outputs"
    
    print("=" * 60)
    print("Punjabi Cultural RAG Ablation Results Analysis")
    print("=" * 60)
    
    # Load summaries
    print("\n[1] Loading summary files...")
    summary_df = load_summaries(outputs_dir)
    
    # Load predictions
    print("\n[2] Loading prediction files...")
    predictions = load_predictions(outputs_dir)
    
    # Reconcile summary with predictions
    print("\n[3] Reconciling summary with predictions...")
    summary_df = reconcile_summary_with_predictions(summary_df, predictions)
    
    # Deduplicate baseline/summary rows (prefer gating=none over blank)
    key_cols = [c for c in ["model_name", "label_mode", "condition", "seed"] if c in summary_df.columns]
    if "gating" in summary_df.columns and key_cols:
        g = summary_df["gating"].fillna("").astype(str).str.strip().str.lower()
        summary_df["_g_rank"] = g.map(lambda x: 0 if x == "none" else (1 if x else 2))
        summary_df = summary_df.sort_values(key_cols + ["_g_rank"]).drop_duplicates(key_cols, keep="first").drop(columns=["_g_rank"])

    # Save merged summary
    summary_output = outputs_dir / "merged_summary.csv"
    summary_df.to_csv(summary_output, index=False)
    print(f"\nSaved merged summary to {summary_output}")
    
    # Run McNemar's tests
    print("\n[4] Running McNemar's tests...")
    mcnemar_results = {}
    
    # Define key comparisons
    comparisons = [
        ("MuRIL seed42 A vs Oracle C", 
         'google_muril-base-cased_3class_oracle_A_seed42',
         'google_muril-base-cased_3class_oracle_C_seed42'),
        ("XLM-R seed42 A vs Oracle C", 
         'xlm-roberta-base_3class_oracle_A_seed42',
         'xlm-roberta-base_3class_oracle_C_seed42'),
        ("XLM-R seed100 A vs Oracle C", 
         'xlm-roberta-base_3class_oracle_A_seed100',
         'xlm-roberta-base_3class_oracle_C_seed100'),
        ("XLM-R seed42 A vs Dense C", 
         'xlm-roberta-base_3class_oracle_A_seed42',
         'xlm-roberta-base_3class_dense_C_seed42'),
        ("XLM-R seed42 Oracle C vs D", 
         'xlm-roberta-base_3class_oracle_C_seed42',
         'xlm-roberta-base_3class_oracle_D_seed42'),
        ("XLM-R seed100 Oracle C vs D", 
         'xlm-roberta-base_3class_oracle_C_seed100',
         'xlm-roberta-base_3class_oracle_D_seed100'),
        ("XLM-R seed42 Oracle C vs B", 'xlm-roberta-base_3class_oracle_C_seed42', 'xlm-roberta-base_3class_oracle_B_seed42'),
        ("XLM-R seed100 Oracle C vs B", 'xlm-roberta-base_3class_oracle_C_seed100', 'xlm-roberta-base_3class_oracle_B_seed100'),
        ("XLM-R seed2024 Oracle C vs B", 'xlm-roberta-base_3class_oracle_C_seed2024', 'xlm-roberta-base_3class_oracle_B_seed2024'),
    ]
    
    for name, key1, key2 in comparisons:
        if key1 in predictions and key2 in predictions:
            print(f"\n  {name} (ALL):")
            result_all = run_mcnemar_test(predictions[key1], predictions[key2], "ALL")
            if result_all:
                mcnemar_results[f"{name} (ALL)"] = result_all
                print(f"    p-value: {result_all['p_value']:.4f}, b={result_all['b']}, c={result_all['c']}")
            
            print(f"  {name} (dep=1):")
            result_dep1 = run_mcnemar_test(predictions[key1], predictions[key2], "dep1")
            if result_dep1:
                mcnemar_results[f"{name} (dep=1)"] = result_dep1
                print(f"    p-value: {result_dep1['p_value']:.4f}, b={result_dep1['b']}, c={result_dep1['c']}")
        else:
            print(f"  Skipping {name}: missing prediction files")
    
    # Extract error examples
    print("\n[5] Extracting error analysis examples...")
    error_examples = extract_error_examples(predictions)
    if error_examples is not None and len(error_examples) > 0:
        error_output = outputs_dir / "error_examples_muril_fixes.csv"
        error_examples.to_csv(error_output, index=False)
        print(f"  Found {len(error_examples)} examples where MuRIL Oracle C fixes A errors on dep=1")
        print(f"  Saved to {error_output}")
        
        # Print a few examples
        print("\n  Sample examples:")
        for _, row in error_examples.head(3).iterrows():
            print(f"\n    ID: {row['id']}")
            print(f"    Text: {row['text'][:100]}...")
            print(f"    True: {row['labels']}, A pred: {row['predicted_id_a']}, C pred: {row['predicted_id_c']}")
            print(f"    Culture tag: {row['culture_tag']}")
    
    # Generate LaTeX table
    print("\n[6] Generating LaTeX table...")
    latex_table = generate_latex_table(summary_df, mcnemar_results)
    latex_output = outputs_dir / "paper_tables.tex"
    with open(latex_output, 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print(f"  Saved LaTeX table to {latex_output}")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
