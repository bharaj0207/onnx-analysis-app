import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from core.dynamic_range import prepare_calibration_data, run_dynamic_range_pipeline
from core.pipeline import UnifiedDataLoader


def _initializer(name, array):
    return numpy_helper.from_array(np.asarray(array), name=name)


def _save_model(path, nodes, inputs, outputs, initializers):
    graph = helper.make_graph(nodes, "dynamic_range_fixture", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def _make_mobilenet_v3_fixture(path):
    rng = np.random.default_rng(11)
    nodes = [
        helper.make_node("Conv", ["image", "conv_w", "conv_b"], ["conv_out"], name="mobilenet_stem_conv", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv_out"], ["relu_out"], name="mobilenet_relu"),
        helper.make_node("GlobalAveragePool", ["relu_out"], ["gap_out"], name="mobilenet_pool"),
        helper.make_node("Flatten", ["gap_out"], ["flat_out"], name="mobilenet_flatten", axis=1),
        helper.make_node("Gemm", ["flat_out", "fc_w", "fc_b"], ["logits"], name="mobilenet_classifier"),
    ]
    inputs = [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])]
    initializers = [
        _initializer("conv_w", rng.normal(0, 0.2, size=(4, 3, 3, 3)).astype(np.float32)),
        _initializer("conv_b", np.zeros(4, dtype=np.float32)),
        _initializer("fc_w", rng.normal(0, 0.2, size=(4, 2)).astype(np.float32)),
        _initializer("fc_b", np.zeros(2, dtype=np.float32)),
    ]
    return _save_model(path, nodes, inputs, outputs, initializers)


def _make_resnet50_fixture(path):
    rng = np.random.default_rng(23)
    nodes = [
        helper.make_node("Conv", ["image", "conv1_w", "conv1_b"], ["stem_out"], name="resnet_stem", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["stem_out"], ["stem_relu"], name="resnet_stem_relu"),
        helper.make_node("Conv", ["stem_relu", "conv2_w", "conv2_b"], ["block_conv"], name="resnet_block_conv", pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["block_conv", "stem_out"], ["residual_out"], name="resnet_residual_add"),
        helper.make_node("Relu", ["residual_out"], ["block_relu"], name="resnet_block_relu"),
        helper.make_node("GlobalAveragePool", ["block_relu"], ["gap_out"], name="resnet_pool"),
        helper.make_node("Flatten", ["gap_out"], ["flat_out"], name="resnet_flatten", axis=1),
        helper.make_node("Gemm", ["flat_out", "fc_w", "fc_b"], ["logits"], name="resnet_classifier"),
    ]
    inputs = [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])]
    initializers = [
        _initializer("conv1_w", rng.normal(0, 0.2, size=(4, 3, 3, 3)).astype(np.float32)),
        _initializer("conv1_b", np.zeros(4, dtype=np.float32)),
        _initializer("conv2_w", rng.normal(0, 0.2, size=(4, 4, 3, 3)).astype(np.float32)),
        _initializer("conv2_b", np.zeros(4, dtype=np.float32)),
        _initializer("fc_w", rng.normal(0, 0.2, size=(4, 3)).astype(np.float32)),
        _initializer("fc_b", np.zeros(3, dtype=np.float32)),
    ]
    return _save_model(path, nodes, inputs, outputs, initializers)


def _make_lightweight_vlm_fixture(path):
    rng = np.random.default_rng(37)
    nodes = [
        helper.make_node("Conv", ["pixel_values", "vision_w", "vision_b"], ["vision_conv"], name="vlm_vision_conv", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["vision_conv"], ["vision_relu"], name="vlm_vision_relu"),
        helper.make_node("GlobalAveragePool", ["vision_relu"], ["vision_gap"], name="vlm_vision_pool"),
        helper.make_node("Flatten", ["vision_gap"], ["vision_vec"], name="vlm_vision_flatten", axis=1),
        helper.make_node("Cast", ["input_ids"], ["input_ids_float"], name="vlm_ids_cast", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["attention_mask"], ["mask_float"], name="vlm_mask_cast", to=TensorProto.FLOAT),
        helper.make_node("ReduceMean", ["input_ids_float"], ["ids_mean"], name="vlm_ids_mean", axes=[1], keepdims=1),
        helper.make_node("ReduceMean", ["mask_float"], ["mask_mean"], name="vlm_mask_mean", axes=[1], keepdims=1),
        helper.make_node("MatMul", ["ids_mean", "text_w"], ["text_vec"], name="vlm_text_projection"),
        helper.make_node("MatMul", ["mask_mean", "mask_w"], ["mask_vec"], name="vlm_mask_projection"),
        helper.make_node("Add", ["text_vec", "mask_vec"], ["text_context"], name="vlm_text_context"),
        helper.make_node("Add", ["vision_vec", "text_context"], ["vlm_logits"], name="vlm_fusion"),
    ]
    inputs = [
        helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 16, 16]),
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 8]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, 8]),
    ]
    outputs = [helper.make_tensor_value_info("vlm_logits", TensorProto.FLOAT, [1, 4])]
    initializers = [
        _initializer("vision_w", rng.normal(0, 0.2, size=(4, 3, 3, 3)).astype(np.float32)),
        _initializer("vision_b", np.zeros(4, dtype=np.float32)),
        _initializer("text_w", rng.normal(0, 0.002, size=(1, 4)).astype(np.float32)),
        _initializer("mask_w", rng.normal(0, 0.2, size=(1, 4)).astype(np.float32)),
    ]
    return _save_model(path, nodes, inputs, outputs, initializers)


def _make_symbolic_mixed_dtype_fixture(path):
    rng = np.random.default_rng(53)
    nodes = [
        helper.make_node("MatMul", ["features", "feature_w"], ["feature_proj"], name="generic_feature_projection"),
        helper.make_node("Cast", ["token_ids"], ["token_ids_float"], name="generic_token_cast", to=TensorProto.FLOAT),
        helper.make_node("ReduceMean", ["token_ids_float"], ["token_mean"], name="generic_token_mean", axes=[1], keepdims=1),
        helper.make_node("MatMul", ["token_mean", "token_w"], ["token_proj"], name="generic_token_projection"),
        helper.make_node("Add", ["feature_proj", "token_proj"], ["fused"], name="generic_fusion"),
        helper.make_node("Tanh", ["fused"], ["bounded"], name="generic_bounded_activation"),
        helper.make_node("Reshape", ["bounded", "out_shape"], ["output"], name="generic_output_reshape"),
    ]
    inputs = [
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", "feature_dim"]),
        helper.make_tensor_value_info("token_ids", TensorProto.INT64, ["batch", "sequence"]),
    ]
    outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 3])]
    initializers = [
        _initializer("feature_w", rng.normal(0, 0.2, size=(5, 3)).astype(np.float32)),
        _initializer("token_w", rng.normal(0, 0.002, size=(1, 3)).astype(np.float32)),
        _initializer("out_shape", np.array([-1, 3], dtype=np.int64)),
    ]
    return _save_model(path, nodes, inputs, outputs, initializers)


@pytest.mark.parametrize(
    ("model_name", "builder"),
    [
        ("mobilenet_v3", _make_mobilenet_v3_fixture),
        ("resnet50", _make_resnet50_fixture),
        ("lightweight_vlm", _make_lightweight_vlm_fixture),
    ],
)
def test_dynamic_range_pipeline_prepares_reports_for_model_profiles(tmp_path, model_name, builder):
    model_path = builder(tmp_path / f"{model_name}.onnx")
    calibration = prepare_calibration_data(
        str(model_path),
        str(tmp_path / model_name / "calibration"),
        sample_count=2,
        seed=101,
    )
    result = run_dynamic_range_pipeline(
        str(model_path),
        calibration["input_list_path"],
        batch_limit=2,
        report_dir=str(tmp_path / model_name / "reports"),
    )

    assert result["phase1_stats"]
    assert result["encodings"]
    assert result["decision_report"]["summary"]["layer_count"] == len(result["phase1_stats"])

    first_layer_stats = next(iter(result["phase1_stats"].values()))
    for key in [
        "std",
        "kurtosis",
        "outlier_3sigma_ratio",
        "outlier_6sigma_ratio",
        "iqr_to_range_ratio",
        "percentiles",
        "proposed_bw",
        "recommended_precision",
        "sensitivity_priority",
    ]:
        assert key in first_layer_stats

    for path in result["report_paths"].values():
        assert Path(path).exists()

    with open(result["report_paths"]["dynamic_range_report"], "r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["agent_interaction_payload"]["objective"]
    assert "agentic_decision_framework" in report
    assert "agentic_decision_report" in result["report_paths"]
    assert "sensitivity_analysis_queue" in report
    assert {layer["bitwidth"] for layer in report["layers"]}.issubset({8, 16})
    assert all("agentic_recommendation" in layer for layer in report["layers"])


def test_vlm_calibration_preserves_int64_token_inputs(tmp_path):
    model_path = _make_lightweight_vlm_fixture(tmp_path / "lightweight_vlm.onnx")
    calibration = prepare_calibration_data(
        str(model_path),
        str(tmp_path / "vlm_calibration"),
        sample_count=1,
        seed=202,
    )

    shapes = {item["name"]: item["resolved_shape"] for item in calibration["inputs"]}
    types = {item["name"]: item["type"] for item in calibration["inputs"]}
    batch = next(UnifiedDataLoader(calibration["input_list_path"], shapes, types).get_batch_generator())

    assert batch["pixel_values"].dtype == np.float32
    assert batch["input_ids"].dtype == np.int64
    assert batch["attention_mask"].dtype == np.int64


def test_pipeline_uses_onnx_metadata_and_shape_overrides_for_generic_graph(tmp_path):
    model_path = _make_symbolic_mixed_dtype_fixture(tmp_path / "generic_symbolic.onnx")
    calibration = prepare_calibration_data(
        str(model_path),
        str(tmp_path / "generic_calibration"),
        sample_count=2,
        seed=303,
        input_shape_overrides={
            "features": [2, 5],
            "token_ids": [2, 7],
        },
        input_range_overrides={
            "features": (-0.5, 0.5),
            "token_ids": (0, 100),
        },
    )
    result = run_dynamic_range_pipeline(
        str(model_path),
        calibration["input_list_path"],
        batch_limit=2,
        report_dir=str(tmp_path / "generic_reports"),
        calibration_manifest=calibration,
    )

    stats = result["phase1_stats"]
    assert "token_ids_float" in stats
    assert "feature_proj" in stats
    assert "bounded" in stats
    assert result["decision_report"]["calibration"]["input_list_path"] == calibration["input_list_path"]
    assert all(item["dynamic_dims_resolved"] for item in calibration["inputs"])

    shapes = {item["name"]: item["resolved_shape"] for item in calibration["inputs"]}
    types = {item["name"]: item["type"] for item in calibration["inputs"]}
    batch = next(UnifiedDataLoader(calibration["input_list_path"], shapes, types).get_batch_generator())
    assert batch["features"].shape == (2, 5)
    assert batch["token_ids"].shape == (2, 7)
    assert batch["token_ids"].dtype == np.int64
