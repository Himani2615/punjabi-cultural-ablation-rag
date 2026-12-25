# Limitations

This document outlines the limitations and missing experiments in the Punjabi Cultural RAG Ablation Study.

## Missing Experiments

### 1. Dense Retrieval with seed=100
- **Status**: Not completed
- **Expected**: xlm-roberta-base_3class_dense_C_seed100 predictions and summary
- **Impact**: Unable to compare Dense retrieval performance across different random seeds for Condition C

### 2. Dense Retrieval with seed=2024
- **Status**: Not completed
- **Expected**: Dense retrieval experiments with seed=2024 for Conditions A, C, D
- **Impact**: Limited seed diversity for Dense retrieval ablation

### 3. Oracle Retrieval with seed=2024
- **Status**: Not completed
- **Expected**: Oracle retrieval experiments with seed=2024 for all conditions
- **Impact**: Limited seed diversity for Oracle retrieval ablation

## Data Limitations

### 1. Small Culture-Dependent Slice (dep=1)
- **Sample Size**: n=20-21 samples with culture_dependency == 1
- **Impact**: Statistical power for dep=1 analyses is limited
  - McNemar's test on dep=1 slice has low power due to small sample size
  - Results should be interpreted with caution
  - Some comparisons show p=1.0000 due to zero discordant pairs (e.g., XLM-R seed100 Oracle C vs D on dep=1)

### 2. Baseline Model Limitations
- **Missing Culture Dependency Labels**: Baseline prediction files (xlm-roberta-base_A_seed42_preds.csv, xlm-roberta-base_C_seed42_preds.csv) do not include the culture_dependency column
- **Impact**: Unable to compute dep=1 accuracy/macro F1 for baseline models
- **Workaround**: Dep-1 metrics for baseline models are marked as "N/A" in the results table

## Summary File Discrepancies

### Reconciled Discrepancies
The following summary entries were missing from outputs/summary_*.csv but were reconstructed from prediction files:
- xlm-roberta-base Oracle Condition A, seed=42
- xlm-roberta-base Oracle Condition C, seed=42
- xlm-roberta-base Baseline Condition A, seed=42
- xlm-roberta-base Baseline Condition C, seed=42

These were computed directly from the prediction files to ensure completeness of the analysis.

## Recommendations for Future Work

1. **Expand dep=1 dataset**: Collect more culture-dependent samples to improve statistical power for cultural dependency analyses
2. **Complete missing seed runs**: Run Dense and Oracle retrieval with seed=100 and seed=2024 to enable more robust ablation comparisons
3. **Add culture_dependency to baseline**: Ensure baseline prediction files include culture_dependency labels for consistent evaluation
