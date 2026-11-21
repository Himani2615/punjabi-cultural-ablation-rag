"""
Unit tests for the Four-Condition Cultural Ablation Protocol and Evaluation Metrics.
Verifies:
- Condition A bypasses retrieval.
- Condition B queries Indian context only.
- Condition C queries Punjabi context only.
- Condition D queries Western context only.
- Sequence formatting adheres to research paper specifications.
- Metrics calculation (Accuracy, F1, FPOR, CSTS) is mathematically correct.
"""

from pathlib import Path
from src.orchestrator import PunjabiHumorOrchestrator
from src.evaluation.metrics import AblationEvaluator

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_four_condition_orchestration():
    orchestrator = PunjabiHumorOrchestrator()
    sample_text = "ਕੰਮ ਤਾਂ ਕੁਝ ਕੀਤਾ ਨਹੀਂ, ਪਰ attitude ਐਵੇਂ ਜਿਵੇਂ ਪਿੰਡ ਦਾ ਸਰਪੰਚ ਹੋਵੇ।"

    results = orchestrator.run_ablation_study(sample_text)

    # Condition A: Zero Context
    cond_a = results["condition_A_no_context"]
    assert cond_a["condition"] == "A"
    assert cond_a["target_corpus"] is None
    assert len(cond_a["retrieved_passages"]) == 0
    assert cond_a["context_string"] == ""
    assert "Cultural Context:" not in cond_a["formatted_model_input"]
    assert "Utterance:" in cond_a["formatted_model_input"]

    # Condition B: Pan-Indian Context
    cond_b = results["condition_B_pan_indian"]
    assert cond_b["condition"] == "B"
    assert cond_b["target_corpus"] == "indian"
    assert len(cond_b["retrieved_passages"]) > 0
    for p in cond_b["retrieved_passages"]:
        assert p["doc_id"].startswith("IN_")
    assert "Cultural Context:" in cond_b["formatted_model_input"]

    # Condition C: Punjabi-Specific Context
    cond_c = results["condition_C_punjabi_specific"]
    assert cond_c["condition"] == "C"
    assert cond_c["target_corpus"] == "punjabi"
    assert len(cond_c["retrieved_passages"]) > 0
    for p in cond_c["retrieved_passages"]:
        assert p["doc_id"].startswith("PJ_")
    assert "Cultural Context:" in cond_c["formatted_model_input"]

    # Condition D: Western / Mismatched Control
    cond_d = results["condition_D_western_control"]
    assert cond_d["condition"] == "D"
    assert cond_d["target_corpus"] == "western"
    assert len(cond_d["retrieved_passages"]) > 0
    for p in cond_d["retrieved_passages"]:
        assert p["doc_id"].startswith("WST_")
    assert "Cultural Context:" in cond_d["formatted_model_input"]


def test_metrics_calculation():
    # Synthetic test data
    y_true = ["regular_humor", "sarcasm", "dark_humor", "offensive_humor", "non_humorous"]
    y_pred = ["regular_humor", "sarcasm", "dark_humor", "offensive_humor", "non_humorous"]

    metrics = AblationEvaluator.compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0

    # Test FPOR calculation
    records = [
        {"ground_truth": "regular_humor", "predicted_label": "offensive_humor"},  # False Positive
        {"ground_truth": "sarcasm", "predicted_label": "sarcasm"},                # True Negative
        {"ground_truth": "non_humorous", "predicted_label": "non_humorous"},      # True Negative
        {"ground_truth": "offensive_humor", "predicted_label": "offensive_humor"} # True Positive (offensive)
    ]
    # Total true non-offensive = 3. False positives on offensive = 1. FPOR = 1/3 = 0.3333
    fpor = AblationEvaluator.compute_fpor(records)
    assert round(fpor, 4) == round(1 / 3, 4)

    # Test Cultural Sensitivity Transition Score (CSTS)
    base_records = [
        {"id": "p001", "ground_truth": "sarcasm", "predicted_label": "offensive_humor", "culture_dependency": 1},
        {"id": "p002", "ground_truth": "regular_humor", "predicted_label": "regular_humor", "culture_dependency": 0},
    ]
    grounded_records = [
        {"id": "p001", "ground_truth": "sarcasm", "predicted_label": "sarcasm", "culture_dependency": 1},
        {"id": "p002", "ground_truth": "regular_humor", "predicted_label": "regular_humor", "culture_dependency": 0},
    ]
    # p001 was wrong in baseline, became correct in grounded, and culture_dependency == 1.
    csts = AblationEvaluator.compute_cultural_sensitivity_transition_score(base_records, grounded_records)
    assert csts["cultural_sensitivity_transition_score"] == 1.0
    assert csts["correct_shifts"] == 1
    assert csts["culturally_dependent_instances"] == 1


if __name__ == "__main__":
    test_four_condition_orchestration()
    test_metrics_calculation()
    print("All Ablation & Evaluation Metric tests passed successfully!")
