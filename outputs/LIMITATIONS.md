# Limitations

This document outlines the current limitations, data hygiene observations, and remaining missing experiments in the Punjabi Cultural RAG Ablation Study.

## Remaining Missing Experiments

### 1. XLM-R Dense Retrieval with seed=2024
- **Status**: Not completed
- **Expected**: `xlm-roberta-base_3class_dense_C_seed2024` predictions and summary (and optional A/D dense runs)
- **Impact**: Dense retrieval for XLM-R currently covers seeds `42` and `100` only; `seed=2024` is still missing

### 2. MuRIL Oracle Retrieval with seeds 100 and 2024
- **Status**: Not completed
- **Expected**: `google/muril-base-cased` 3-class oracle predictions and summaries for seeds `100` and `2024`
- **Impact**: MuRIL results currently reflect `seed=42` only (Conditions A and C), limiting multi-seed robustness claims

## Completed / Recovered Since Previous Draft
- **XLM-R 3-class Oracle (`seed=2024`)**: Recovered and merged for Conditions A, B (`pan_indian`), C, and D (`merged_summary.csv`, `paper_tables.tex`)
- **XLM-R 3-class Oracle Condition B (`pan_indian`)**: Prediction CSVs recovered and merged across seeds `42`, `100`, and `2024`
- **XLM-R 3-class Dense (`seed=100`, Condition C)**: Recovered and merged, though flagged for verification below

## Data & Analysis Limitations

### 1. Anomalous Dense C `seed=100` Metrics
- **Observation**: `summary_xlm-roberta-base_3class_dense_seed100.csv` reports `accuracy=0.5741`, `macro_f1=0.2432`, and `dep1_acc=0.0` (identical to XLM-R oracle Condition A at `seed=2024`)
- **Impact**: Likely a collapsed/mis-saved run or constant-class prediction; should be sanity-checked before treating as a valid dense retrieval baseline

### 2. Small Culture-Dependent Slice (dep=1)
- **Sample Size**: n=20-21 samples with `culture_dependency == 1`
- **Impact**: Statistical power for `dep=1` analyses is limited
  - Paired significance tests on the `dep=1` slice have low power due to small sample size
  - Results should be interpreted with caution
  - Some comparisons show `p=1.0000` due to zero discordant pairs (e.g., XLM-R `seed=100` Oracle C vs D on `dep=1`)

### 3. Baseline Model Limitations
- **Missing Culture Dependency Labels**: Baseline prediction files (`xlm-roberta-base_A_seed42_preds.csv`, `xlm-roberta-base_C_seed42_preds.csv`) do not include the `culture_dependency` column
- **Impact**: Unable to compute `dep=1` accuracy/macro F1 for baseline models
- **Workaround**: `dep=1` metrics for baseline models are marked as `N/A` in `paper_tables.tex`

### 4. Analysis Script Gaps
- **Missing `C vs B` McNemar Pairs**: `src/analyze_results.py` does not yet include Condition C vs B (`pan_indian`) McNemar comparisons in its automated output
- **Duplicate Baseline Rows**: `outputs/merged_summary.csv` currently contains both blank-gating and `gating=none` baseline rows for XLM-R `seed=42` (A/C) with identical metrics; these should be deduplicated

## Summary File Discrepancies

### Reconciled Discrepancies
Several entries missing from the merged `outputs/summary_*.csv` set (including XLM-R oracle A/C/D across seeds and baseline A/C `seed=42`) were reconstructed directly from `outputs/predictions/*.csv` via `src/analyze_results.py` to keep `outputs/merged_summary.csv` complete.

## Recommendations for Future Work
1. **Complete remaining seed runs**: Run XLM-R dense `seed=2024` and MuRIL oracle seeds `100` and `2024`
2. **Verify dense C `seed=100`**: Inspect the prediction distribution for `xlm-roberta-base_3class_dense_C_seed100_preds.csv` and rerun if collapsed
3. **Add `C vs B` McNemar tests & deduplicate baselines**: Extend `src/analyze_results.py` to test Condition C vs B and merge duplicate baseline rows
4. **Expand `dep=1` dataset**: Collect more culture-dependent samples to improve statistical power

## Collapsed Runs (Excluded from Headline Comparisons)
* **`xlm-roberta-base`, dense, Condition C, `seed=100`:** Completely collapsed to a single class, predicting `non_humorous` (`predicted_id=0`) for all 371/371 evaluation rows (`acc=0.5741`, `macro_f1=0.2432`, `dep=1 acc=0.0000`). Do not cite as a valid dense retrieval baseline.
* **`xlm-roberta-base`, oracle, Condition A, `seed=2024`:** Exhibits the same constant-class collapse signature (`acc=0.5741`, `macro_f1=0.2432`, `dep=1 acc=0.0000`). Flagged and excluded from headline comparisons.
