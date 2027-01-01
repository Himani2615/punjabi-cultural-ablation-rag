# Punjabi Cultural Ablation RAG

Audit and artifact snapshot for MuRIL and XLM-R 3-class ablation runs (`results/ablation_predictions/` and `artifacts/`).

## Audit & Conditioning Notes (Item 3)
- **Threshold gating (`min_score`):** Unverified in Git (`config/config.yaml` and `src/` are not checked into this repository).
- **Utterance-first truncation (`truncation="only_second"`):** Unverified in Git due to missing training source files.
- **KB sizes (`artifacts/kaggle_csv_only_backup/`):** `punjabi_docs.json` (10 entries, 25,278 B), `indian_docs.json` (8 entries, 18,842 B), `western_docs.json` (8 entries, 15,091 B) — moderately balanced, below the 30–50 entry target.
- **Manual Hit@k (`culture_dependency == 1`):** Pending; constrained by held-out test slice counts.
- **KB text hygiene (`PJ_001`, `IN_001`, `WST_001`):** Sampled entries show minor string noise/typos (e.g., `Mockingly y`, `Mea aning`) and truncated/partial text slices; verify full JSON records before any v2 re-run.
- **Manual Hit@k (`culture_dependency == 1`, `results/dep1_manual_hitk_sheet.csv`):** Scored `n=31/47` readable unique rows (16 `NaN` rows skipped during export): **Hit@1 = 0.194 (6/31)**, **Hit@3 = 0.516 (16/31)**.
