# MuRIL Oracle Condition B vs. Condition D — Consolidated Report

- **Model / Setup:** `google/muril-base-cased`, 3-class `oracle` gating, 371 aligned test rows/seed (1,113 pooled).
- **Label-provenance lock:** Audited `D` accuracy is identical against `primary_label` and `primary_label_orig` (`0.7601`, `0.7466`, `0.7089`), ruling out a label-mapping bug. The earlier summary note (`0.7493` / `0.7466` / `0.7062`, mean `0.7340`) comes from a prior export/checkpoint and is **superseded** by the audited `muril_oracle_D_preds_clean` predictions.

| Seed / Metric | n | Acc B | Acc D | Δ Acc (D − B) | DEP1 Acc (B / D) | B_only | D_only | Exact McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seed 42 | 371 | 0.7655 | 0.7601 | -0.0054 | 0.8095 / 0.8095 | 19 | 17 | 0.8679 |
| Seed 100 | 371 | 0.7412 | 0.7466 | +0.0054 | 0.8500 / 0.8500 | 13 | 15 | 0.8506 |
| Seed 2024 | 371 | 0.7197 | 0.7089 | -0.0108 | 0.6429 / 0.6429 | 14 | 10 | 0.5413 |
| **Mean ± SD (ddof=0)** | 371 | 0.7421 ± 0.0187 | 0.7385 ± 0.0217 | -0.0036 | 0.7675 ± 0.0896 / 0.7675 ± 0.0896 | — | — | — |
| **Pooled** | 1113 | 0.7421 | 0.7385 | -0.0036 | dep1 n=55 (inv.) | 46 | 42 | 0.7493 |

## Provenance Reconciliation (Prior Note vs. Audited Export)

| Seed | Prior Summary Note (D) | Audited Export (D) | Delta | Status |
| :--- | :---: | :---: | :---: | :--- |
| 42 | 0.7493 | 0.7601 | +0.0108 | Superseded by verified CSV |
| 100 | 0.7466 | 0.7466 | +0.0000 | Matches |
| 2024 | 0.7062 | 0.7089 | +0.0027 | Superseded by verified CSV |
