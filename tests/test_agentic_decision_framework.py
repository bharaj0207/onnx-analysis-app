import json

from core.agentic_decision import run_agentic_decision_framework


def _report_for_softmax(bitwidth=8):
    return {
        "metadata": {"model_path": "fixture.onnx"},
        "thresholds": {
            "kurtosis": 20.0,
            "iqr_to_range_ratio": 0.015,
            "outlier_6sigma_ratio": 0.005,
            "outlier_3sigma_ratio": 0.02,
        },
        "layers": [
            {
                "tensor_name": "/encoder/layers.0/self_attn/Softmax_output_0",
                "bitwidth": bitwidth,
                "precision_candidate": "INT8/FP8" if bitwidth == 8 else "FP16/BF16",
                "reason": "Safe",
                "decision_reason_codes": [],
                "decision_score": 0.0,
                "sensitivity_priority": "low",
                "agent_review_required": False,
                "metrics": {
                    "std": 0.1,
                    "kurtosis": 1.0,
                    "outlier_3sigma_ratio": 0.0,
                    "outlier_6sigma_ratio": 0.0,
                    "iqr_to_range_ratio": 0.2,
                },
            }
        ],
    }


def test_agent_promotes_layer_from_empirical_sensitivity_and_learns(tmp_path):
    kb_path = tmp_path / "agentic_decision_kb.json"
    report = _report_for_softmax()

    first = run_agentic_decision_framework(
        dynamic_range_report=report,
        sensitivity_stats={
            "/encoder/layers.0/self_attn/Softmax_output_0": {
                "mse": 0.02,
                "nmse": 0.01,
                "sqnr": 12.0,
            }
        },
        knowledge_base_path=str(kb_path),
    )
    first_decision = first["decisions"][0]
    assert first_decision["recommended_bitwidth"] == 16
    assert first_decision["decision_action"] == "promote_to_16"
    assert kb_path.exists()

    with open(kb_path, "r", encoding="utf-8") as f:
        kb = json.load(f)
    assert kb["observations"]
    assert next(iter(kb["patterns"].values()))["bad_outcomes"] == 1

    second = run_agentic_decision_framework(
        dynamic_range_report=report,
        knowledge_base_path=str(kb_path),
    )
    second_decision = second["decisions"][0]
    assert second_decision["recommended_bitwidth"] == 16
    assert any("Knowledge base" in item for item in second_decision["evidence"])
