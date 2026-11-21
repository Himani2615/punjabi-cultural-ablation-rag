"""
Evaluation metrics for Punjabi Cultural Ablation RAG.
Computes standard multi-class classification metrics as well as the specialized
diagnostic metrics defined in the research paper:
1. False-Positive Offensive Rate (FPOR)
2. Cultural Sensitivity Transition Score (CSTS)
3. Script-Stratified Performance (Gurmukhi, Romanized, Code-Mixed)
4. Cultural Dependency Stratification (c=1 vs c=0)
"""

from typing import List, Dict, Any, Optional
import numpy as np


class AblationEvaluator:
    """
    Evaluator computing standard and diagnostic metrics for cultural ablation studies.
    """

    LABELS = [
        "dark_humor",
        "non_humorous",
        "offensive_humor",
        "regular_humor",
        "sarcasm",
    ]

    @staticmethod
    def compute_classification_metrics(
        y_true: List[str], y_pred: List[str], labels: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Computes Accuracy, Macro-Precision, Macro-Recall, Macro-F1, and Confusion Matrix.
        Works purely with numpy/collections so it is 100% self-contained and reproducible.
        """
        target_labels = labels or AblationEvaluator.LABELS
        label_to_idx = {lbl: i for i, lbl in enumerate(target_labels)}
        n_labels = len(target_labels)

        cm = np.zeros((n_labels, n_labels), dtype=int)
        valid_pairs = 0

        for yt, yp in zip(y_true, y_pred):
            if yt in label_to_idx and yp in label_to_idx:
                cm[label_to_idx[yt], label_to_idx[yp]] += 1
                valid_pairs += 1

        if valid_pairs == 0:
            return {
                "accuracy": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
                "macro_f1": 0.0,
                "confusion_matrix": cm.tolist(),
                "labels": target_labels,
            }

        total_correct = np.trace(cm)
        accuracy = total_correct / valid_pairs

        precisions = []
        recalls = []
        f1s = []

        for i in range(n_labels):
            tp = cm[i, i]
            fp = np.sum(cm[:, i]) - tp
            fn = np.sum(cm[i, :]) - tp

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

        return {
            "accuracy": float(accuracy),
            "macro_precision": float(np.mean(precisions)),
            "macro_recall": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1s)),
            "per_class": {
                target_labels[i]: {
                    "precision": float(precisions[i]),
                    "recall": float(recalls[i]),
                    "f1": float(f1s[i]),
                    "support": int(np.sum(cm[i, :])),
                }
                for i in range(n_labels)
            },
            "confusion_matrix": cm.tolist(),
            "labels": target_labels,
        }

    @staticmethod
    def compute_fpor(
        records: List[Dict[str, Any]], offensive_label: str = "offensive_humor"
    ) -> float:
        """
        False-Positive Offensive Rate (FPOR):
        The percentage of benign humor, banter, and jugats incorrectly classified
        as offensive or toxic.
        FPOR = (False Positives on Offensive) / (Total True Non-Offensive Banter Instances)
        """
        fp_offensive = 0
        true_non_offensive = 0

        for r in records:
            gt = r.get("ground_truth")
            pred = r.get("predicted_label")

            if gt is None or pred is None:
                continue

            # Non-offensive instances: regular_humor, sarcasm, non_humorous
            if gt != offensive_label:
                true_non_offensive += 1
                if pred == offensive_label:
                    fp_offensive += 1

        if true_non_offensive == 0:
            return 0.0

        return float(fp_offensive / true_non_offensive)

    @staticmethod
    def compute_cultural_sensitivity_transition_score(
        baseline_records: List[Dict[str, Any]],
        grounded_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Cultural Sensitivity Transition Score (CSTS):
        Measures the proportion of predictions that correctly shift from literal
        misinterpretations in Condition A (Zero Context) to pragmatically accurate
        categories when conditioned on Punjabi knowledge in Condition C.
        """
        # Map by instance id
        base_map = {r["id"]: r for r in baseline_records if "id" in r}
        c_dependent_count = 0
        correct_shifts = 0
        total_shifts = 0

        for g_rec in grounded_records:
            rec_id = g_rec.get("id")
            if rec_id not in base_map:
                continue

            b_rec = base_map[rec_id]
            gt = g_rec.get("ground_truth")
            pred_base = b_rec.get("predicted_label")
            pred_grounded = g_rec.get("predicted_label")
            culture_dep = int(g_rec.get("culture_dependency", 0))

            if pred_base != pred_grounded:
                total_shifts += 1

            if culture_dep == 1 and gt is not None:
                c_dependent_count += 1
                # Was wrong in baseline (Condition A) and correct in grounded (Condition C)
                if pred_base != gt and pred_grounded == gt:
                    correct_shifts += 1

        score = (correct_shifts / c_dependent_count) if c_dependent_count > 0 else 0.0

        return {
            "cultural_sensitivity_transition_score": float(score),
            "correct_shifts": correct_shifts,
            "culturally_dependent_instances": c_dependent_count,
            "total_prediction_shifts": total_shifts,
        }

    @staticmethod
    def stratify_by_script(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Stratifies evaluation by script (Gurmukhi, Romanized, Code-Mixed)."""
        grouped = {}
        for r in records:
            script = r.get("script", "Unknown")
            grouped.setdefault(script, []).append(r)

        results = {}
        for script, recs in grouped.items():
            y_true = [r["ground_truth"] for r in recs if r.get("ground_truth")]
            y_pred = [r["predicted_label"] for r in recs if r.get("predicted_label")]
            if y_true and y_pred and len(y_true) == len(y_pred):
                results[script] = AblationEvaluator.compute_classification_metrics(y_true, y_pred)
            else:
                results[script] = {"count": len(recs), "evaluation": "pending"}

        return results
