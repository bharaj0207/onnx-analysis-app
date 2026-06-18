import csv
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnx import shape_inference

from core.agentic_decision import (
    apply_agentic_decisions,
    run_agentic_decision_framework,
    write_agentic_decision_report,
)
from core.pipeline import UnifiedDataLoader

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False


NUMERIC_TENSOR_TYPES = {
    onnx.TensorProto.FLOAT,
    onnx.TensorProto.UINT8,
    onnx.TensorProto.INT8,
    onnx.TensorProto.UINT16,
    onnx.TensorProto.INT16,
    onnx.TensorProto.INT32,
    onnx.TensorProto.INT64,
    onnx.TensorProto.FLOAT16,
    onnx.TensorProto.DOUBLE,
    onnx.TensorProto.UINT32,
    onnx.TensorProto.UINT64,
    onnx.TensorProto.BFLOAT16,
}
DEFAULT_PERCENTILES = (0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except Exception:
        pass
    return default


def _percentile_key(percentile: float) -> str:
    text = str(percentile).replace(".", "_")
    return f"p{text}"


def _ort_to_tensor(ort_val):
    if isinstance(ort_val, np.ndarray):
        return ort_val
    if not HAS_CUPY:
        return np.array(ort_val.numpy())
    try:
        if hasattr(ort_val, "to_dlpack"):
            return cp.from_dlpack(ort_val.to_dlpack())
        ptr = ort_val.data_ptr()
        shape = ort_val.shape()
        ort_type = ort_val.data_type()
        dtype_map = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(double)": np.float64,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
        }
        if ort_type not in dtype_map:
            return cp.array(ort_val.numpy())
        dtype = np.dtype(dtype_map[ort_type])
        size_bytes = int(np.prod(shape) * dtype.itemsize)
        mem = cp.cuda.UnownedMemory(ptr, size_bytes, owner=ort_val)
        memptr = cp.cuda.MemoryPointer(mem, 0)
        return cp.ndarray(shape, dtype=dtype, memptr=memptr)
    except Exception:
        return cp.array(ort_val.numpy())


def _numpy_dtype_from_ort_type(dtype: str):
    return UnifiedDataLoader._numpy_dtype_from_ort_type(dtype)


def _sanitize_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return clean or "input"


def _is_symbolic_dim(value: Any) -> bool:
    return value is None or isinstance(value, str) or not isinstance(value, int) or value <= 0


def _resolve_dim(
    value: Any,
    rank: int,
    index: int,
    default_dynamic_dim: int,
    default_image_size: Optional[int],
    default_sequence_length: Optional[int],
) -> int:
    if isinstance(value, int) and value > 0:
        return value
    if default_image_size is not None and rank == 4 and index in (2, 3):
        return default_image_size
    if default_sequence_length is not None and rank in (2, 3) and index == 1:
        return default_sequence_length
    return default_dynamic_dim


def _safe_shape(
    shape: Iterable[Any],
    default_dynamic_dim: int = 1,
    default_image_size: Optional[int] = None,
    default_sequence_length: Optional[int] = None,
) -> List[int]:
    shape = list(shape or [])
    rank = len(shape)
    return [
        _resolve_dim(dim, rank, idx, default_dynamic_dim, default_image_size, default_sequence_length)
        for idx, dim in enumerate(shape)
    ]


def _get_input_metadata(model_path: str) -> Tuple[Dict[str, List[int]], Dict[str, str], List[Dict[str, Any]]]:
    sess_meta = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    shapes: Dict[str, List[int]] = {}
    types: Dict[str, str] = {}
    manifest_inputs: List[Dict[str, Any]] = []
    for meta in sess_meta.get_inputs():
        shapes[meta.name] = list(meta.shape)
        types[meta.name] = meta.type
        manifest_inputs.append({"name": meta.name, "shape": list(meta.shape), "type": meta.type})
    return shapes, types, manifest_inputs


def prepare_calibration_data(
    model_path: str,
    output_dir: str,
    sample_count: int = 8,
    seed: int = 7,
    input_shape_overrides: Optional[Dict[str, Iterable[int]]] = None,
    input_range_overrides: Optional[Dict[str, Tuple[float, float]]] = None,
    default_dynamic_dim: int = 1,
    default_image_size: Optional[int] = None,
    default_sequence_length: Optional[int] = None,
    token_vocab_size: int = 30522,
    max_generated_elements: int = 25_000_000,
) -> Dict[str, Any]:
    """
    Create a raw calibration set that matches ONNX Runtime input metadata.

    The generated data is deterministic and intended for pipeline validation or dry-run
    calibration. Production calibration should still use representative samples.
    Use input_shape_overrides for symbolic/dynamic dimensions that cannot safely be
    inferred from ONNX metadata.
    """
    os.makedirs(output_dir, exist_ok=True)
    raw_dir = os.path.join(output_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    input_shapes, input_types, manifest_inputs = _get_input_metadata(model_path)
    rng = np.random.default_rng(seed)
    input_list_path = os.path.join(output_dir, "inp_list.txt")
    lines: List[str] = []

    for sample_idx in range(sample_count):
        sample_paths: List[str] = []
        for inp in manifest_inputs:
            name = inp["name"]
            requested_shape = input_shape_overrides.get(name) if input_shape_overrides else None
            shape = list(requested_shape) if requested_shape is not None else _safe_shape(
                input_shapes[name],
                default_dynamic_dim=default_dynamic_dim,
                default_image_size=default_image_size,
                default_sequence_length=default_sequence_length,
            )
            numel = int(np.prod(shape)) if shape else 1
            if numel > max_generated_elements:
                raise ValueError(
                    f"Refusing to generate {numel} elements for input '{name}'. "
                    "Provide a smaller input_shape_overrides entry or raise max_generated_elements."
                )
            dtype = np.dtype(_numpy_dtype_from_ort_type(input_types[name]))
            lower_name = name.lower()
            value_range = input_range_overrides.get(name) if input_range_overrides else None

            if np.issubdtype(dtype, np.floating):
                if value_range is not None:
                    low, high = value_range
                    data = rng.uniform(float(low), float(high), size=shape).astype(np.float32)
                else:
                    data = rng.normal(loc=0.0, scale=1.0, size=shape).astype(np.float32)
                data = data.astype(dtype, copy=False)
            elif np.issubdtype(dtype, np.bool_):
                data = rng.integers(0, 2, size=shape, dtype=np.uint8).astype(dtype)
            elif "mask" in lower_name:
                data = np.ones(shape, dtype=dtype)
            elif "segment" in lower_name or "type" in lower_name:
                data = np.zeros(shape, dtype=dtype)
            else:
                if value_range is not None:
                    low, high = value_range
                    low = int(low)
                    high = int(high)
                else:
                    low = 0
                    high = token_vocab_size if np.issubdtype(dtype, np.signedinteger) else min(token_vocab_size, 255)
                data = rng.integers(low, high, size=shape, dtype=dtype)

            raw_path = os.path.join(raw_dir, f"sample_{sample_idx:04d}_{_sanitize_name(name)}.raw")
            np.ascontiguousarray(data).tofile(raw_path)
            sample_paths.append(raw_path)
        lines.append(" ".join(sample_paths))

    with open(input_list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    manifest = {
        "model_path": os.path.abspath(model_path),
        "input_list_path": os.path.abspath(input_list_path),
        "raw_dir": os.path.abspath(raw_dir),
        "sample_count": int(sample_count),
        "seed": int(seed),
        "inputs": [
            {
                **inp,
                "resolved_shape": list(input_shape_overrides[inp["name"]]) if input_shape_overrides and inp["name"] in input_shape_overrides else _safe_shape(
                    input_shapes[inp["name"]],
                    default_dynamic_dim=default_dynamic_dim,
                    default_image_size=default_image_size,
                    default_sequence_length=default_sequence_length,
                ),
                "dynamic_dims_resolved": any(_is_symbolic_dim(dim) for dim in input_shapes[inp["name"]]),
                "dtype": str(np.dtype(_numpy_dtype_from_ort_type(input_types[inp["name"]]))),
            }
            for inp in manifest_inputs
        ],
    }
    manifest_path = os.path.join(output_dir, "calibration_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    manifest["manifest_path"] = os.path.abspath(manifest_path)
    return manifest


def compute_distribution_metrics(flat, percentiles: Iterable[float] = DEFAULT_PERCENTILES) -> Dict[str, Any]:
    xp = cp if HAS_CUPY and cp is not None and isinstance(flat, cp.ndarray) else np
    flat = flat.ravel()
    count = int(flat.size)
    if count == 0:
        return {}
    if not np.issubdtype(np.dtype(flat.dtype), np.number):
        return {}

    g_min = _safe_float(xp.min(flat))
    g_max = _safe_float(xp.max(flat))
    g_mean = _safe_float(xp.mean(flat))
    g_std = _safe_float(xp.std(flat))
    g_median = _safe_float(xp.median(flat))
    value_range = g_max - g_min

    percentile_values = xp.percentile(flat, list(percentiles))
    percentiles_dict = {
        _percentile_key(float(p)): _safe_float(v)
        for p, v in zip(percentiles, percentile_values)
    }
    q25 = percentiles_dict.get("p25_0", _safe_float(xp.percentile(flat, 25.0)))
    q75 = percentiles_dict.get("p75_0", _safe_float(xp.percentile(flat, 75.0)))
    iqr = q75 - q25
    iqr_to_range = float(iqr / value_range) if value_range > 0 else 1.0

    if g_std < 1e-9:
        kurtosis = 0.0
        outliers_3sigma_count = 0
        outliers_6sigma_count = 0
    else:
        normalized = (flat - g_mean) / g_std
        kurtosis = _safe_float(xp.mean(normalized ** 4) - 3.0)
        abs_delta = xp.abs(flat - g_mean)
        outliers_3sigma_count = int(xp.sum(abs_delta > 3.0 * g_std))
        outliers_6sigma_count = int(xp.sum(abs_delta > 6.0 * g_std))

    outlier_3sigma_ratio = float(outliers_3sigma_count) / float(count)
    outlier_6sigma_ratio = float(outliers_6sigma_count) / float(count)
    near_zero_ratio = float(xp.sum(xp.abs(flat) < 1e-6)) / float(count)

    return {
        "numel": count,
        "min": g_min,
        "max": g_max,
        "range": value_range,
        "mean": g_mean,
        "std": g_std,
        "median": g_median,
        "kurtosis": kurtosis,
        "kurt": kurtosis,
        "outliers_3sigma_count": outliers_3sigma_count,
        "outliers_6sigma_count": outliers_6sigma_count,
        "outlier_3sigma_ratio": outlier_3sigma_ratio,
        "outlier_6sigma_ratio": outlier_6sigma_ratio,
        "outlier": outlier_6sigma_ratio,
        "iqr": iqr,
        "iqr_to_range_ratio": iqr_to_range,
        "bin_collapse": iqr_to_range,
        "sparsity": near_zero_ratio,
        "percentiles": percentiles_dict,
    }


def aggregate_distribution_metrics(batch_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [m for m in batch_metrics if m]
    if not valid:
        return {}
    total = sum(int(m.get("numel", 0)) for m in valid)
    if total <= 0:
        total = len(valid)

    def weighted_average(key: str) -> float:
        return float(sum(_safe_float(m.get(key)) * int(m.get("numel", 1)) for m in valid) / total)

    percentile_keys = sorted({k for m in valid for k in m.get("percentiles", {}).keys()})
    return {
        "numel": int(total),
        "min": min(_safe_float(m.get("min")) for m in valid),
        "max": max(_safe_float(m.get("max")) for m in valid),
        "range": max(_safe_float(m.get("max")) for m in valid) - min(_safe_float(m.get("min")) for m in valid),
        "mean": weighted_average("mean"),
        "std": weighted_average("std"),
        "median": weighted_average("median"),
        "kurtosis": weighted_average("kurtosis"),
        "kurt": weighted_average("kurtosis"),
        "outliers_3sigma_count": int(sum(int(m.get("outliers_3sigma_count", 0)) for m in valid)),
        "outliers_6sigma_count": int(sum(int(m.get("outliers_6sigma_count", 0)) for m in valid)),
        "outlier_3sigma_ratio": weighted_average("outlier_3sigma_ratio"),
        "outlier_6sigma_ratio": weighted_average("outlier_6sigma_ratio"),
        "outlier": weighted_average("outlier_6sigma_ratio"),
        "iqr": weighted_average("iqr"),
        "iqr_to_range_ratio": weighted_average("iqr_to_range_ratio"),
        "bin_collapse": weighted_average("iqr_to_range_ratio"),
        "sparsity": weighted_average("sparsity"),
        "percentiles": {
            key: float(sum(_safe_float(m.get("percentiles", {}).get(key)) * int(m.get("numel", 1)) for m in valid) / total)
            for key in percentile_keys
        },
    }


def decide_bitwidth(
    metrics: Dict[str, Any],
    kurt_thresh: float = 20.0,
    bin_collapse_thresh: float = 0.015,
    outlier_thresh: float = 0.005,
    outlier_3sigma_thresh: float = 0.02,
) -> Tuple[int, str, List[str], float, str]:
    reasons: List[str] = []
    score = 0.0

    bin_ratio = _safe_float(metrics.get("iqr_to_range_ratio", metrics.get("bin_collapse", 1.0)), 1.0)
    kurtosis = _safe_float(metrics.get("kurtosis", metrics.get("kurt", 0.0)))
    outlier_6 = _safe_float(metrics.get("outlier_6sigma_ratio", metrics.get("outlier", 0.0)))
    outlier_3 = _safe_float(metrics.get("outlier_3sigma_ratio", 0.0))

    if bin_ratio < bin_collapse_thresh:
        reasons.append("Bin Collapse")
        score += min(3.0, bin_collapse_thresh / max(bin_ratio, 1e-12))
    if kurtosis > kurt_thresh:
        reasons.append("High Kurtosis")
        score += min(3.0, kurtosis / max(kurt_thresh, 1e-12))
    if outlier_6 > outlier_thresh:
        reasons.append("6-Sigma Outliers")
        score += min(3.0, outlier_6 / max(outlier_thresh, 1e-12))
    if outlier_3 > outlier_3sigma_thresh:
        reasons.append("3-Sigma Outliers")
        score += min(2.0, outlier_3 / max(outlier_3sigma_thresh, 1e-12))

    bitwidth = 16 if reasons else 8
    reason = ", ".join(reasons) if reasons else "Safe"
    priority = "high" if bitwidth == 16 and score >= 2.0 else "medium" if bitwidth == 16 else "low"
    return bitwidth, reason, reasons, float(score), priority


def collect_dynamic_range_stats(
    model_path: str,
    input_list_path: str,
    kurt_thresh: float = 20.0,
    bin_collapse_thresh: float = 0.015,
    outlier_thresh: float = 0.005,
    outlier_3sigma_thresh: float = 0.02,
    batch_limit: int = 5,
    input_shape_overrides: Optional[Dict[str, Iterable[int]]] = None,
    max_tensors_per_pass: int = 64,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    model = onnx.load(model_path)
    input_shapes, input_types, _ = _get_input_metadata(model_path)
    if input_shape_overrides:
        for name, shape in input_shape_overrides.items():
            if name in input_shapes:
                input_shapes[name] = list(shape)
    loader = UnifiedDataLoader(input_list_path, input_shapes, input_types)

    actual_tensor_names = set()
    initializers = {init.name for init in model.graph.initializer}
    for node in model.graph.node:
        for output in node.output:
            if output:
                actual_tensor_names.add(output)

    try:
        model_inferred = shape_inference.infer_shapes(model)
        value_infos = (
            list(model_inferred.graph.value_info)
            + list(model_inferred.graph.input)
            + list(model_inferred.graph.output)
        )
    except Exception:
        value_infos = list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)

    value_info_map = {vi.name: vi for vi in value_infos if vi.type.HasField("tensor_type")}
    type_map = {
        name: vi.type.tensor_type.elem_type
        for name, vi in value_info_map.items()
        if vi.type.tensor_type.elem_type
    }

    existing_outputs = {o.name for o in model.graph.output}
    tensors_to_expose = []
    for name in actual_tensor_names:
        if name in existing_outputs or name in initializers:
            continue
        elem_type = type_map.get(name)
        if elem_type is None or elem_type not in NUMERIC_TENSOR_TYPES:
            continue
        tensors_to_expose.append((name, elem_type, value_info_map.get(name)))

    use_gpu = HAS_CUPY and "CUDAExecutionProvider" in ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    agg_stats: Dict[str, List[Dict[str, Any]]] = {}
    any_batch = False

    chunk_size = max(1, int(max_tensors_per_pass))
    chunks = [tensors_to_expose[i:i + chunk_size] for i in range(0, len(tensors_to_expose), chunk_size)]
    if not chunks:
        chunks = [[]]

    for chunk_index, tensor_chunk in enumerate(chunks):
        exposed_model = onnx.ModelProto()
        exposed_model.CopyFrom(model)
        collect_names = set(existing_outputs) if chunk_index == 0 else set()
        for name, elem_type, value_info in tensor_chunk:
            collect_names.add(name)
            if value_info is not None:
                new_output = onnx.ValueInfoProto()
                new_output.CopyFrom(value_info)
                exposed_model.graph.output.append(new_output)
            else:
                exposed_model.graph.output.append(onnx.helper.make_tensor_value_info(name, elem_type, None))

        fd, temp_path = tempfile.mkstemp(prefix="dynamic_range_", suffix=".onnx")
        os.close(fd)
        try:
            onnx.save(exposed_model, temp_path)
            sess = ort.InferenceSession(temp_path, providers=providers)
            binding = sess.io_binding() if use_gpu else None
            output_names = [x.name for x in sess.get_outputs()]
            curr_batch = 0

            for feed in loader.get_batch_generator():
                if curr_batch >= batch_limit:
                    break
                any_batch = True
                if use_gpu:
                    for name, data in feed.items():
                        binding.bind_cpu_input(name, data)
                    for out_name in output_names:
                        binding.bind_output(out_name, "cuda")
                    sess.run_with_iobinding(binding)
                    ort_values = binding.get_outputs()
                else:
                    ort_values = sess.run(None, feed)

                for index, val in enumerate(ort_values):
                    name = output_names[index]
                    if name not in collect_names:
                        continue
                    data = _ort_to_tensor(val)
                    flat = data.ravel() if hasattr(data, "ravel") else data.flatten()
                    metrics = compute_distribution_metrics(flat)
                    if metrics:
                        agg_stats.setdefault(name, []).append(metrics)

                if use_gpu:
                    binding.clear_binding_inputs()
                    binding.clear_binding_outputs()
                curr_batch += 1
        finally:
            try:
                del sess
            except Exception:
                pass
            try:
                del exposed_model
            except Exception:
                pass
        if os.path.exists(temp_path):
            os.remove(temp_path)

    if not any_batch:
        raise ValueError(
            f"No valid batches were produced from the input list ({len(loader.lines)} lines). "
            f"Check that each line has {len(loader.input_names)} paths and files exist with correct shapes."
        )

    final_stats: Dict[str, Dict[str, Any]] = {}
    encodings: Dict[str, List[Dict[str, Any]]] = {}
    for name, batch_stats in agg_stats.items():
        metrics = aggregate_distribution_metrics(batch_stats)
        bitwidth, reason, reason_codes, score, priority = decide_bitwidth(
            metrics,
            kurt_thresh=kurt_thresh,
            bin_collapse_thresh=bin_collapse_thresh,
            outlier_thresh=outlier_thresh,
            outlier_3sigma_thresh=outlier_3sigma_thresh,
        )
        final_stats[name] = {
            **metrics,
            "proposed_bw": bitwidth,
            "recommended_precision": "INT8/FP8" if bitwidth == 8 else "FP16/BF16",
            "reason": reason,
            "decision_reason_codes": reason_codes,
            "decision_score": score,
            "sensitivity_priority": priority,
            "agent_review_required": bitwidth == 16 or priority != "low",
        }
        encodings[name] = [{"bitwidth": bitwidth, "dtype": "int"}]

    for input_name in input_shapes:
        encodings[input_name] = [{"bitwidth": 8, "dtype": "int"}]

    return final_stats, encodings


def enforce_concat_consistency(stats: Dict[str, Dict[str, Any]], encodings: Dict[str, Any], model: onnx.ModelProto) -> None:
    changed = True
    while changed:
        changed = False
        for node in model.graph.node:
            if node.op_type != "Concat" or not node.output:
                continue
            tensors = list(node.input) + [node.output[0]]
            requires_16 = any(
                tensor in encodings and encodings[tensor][0].get("bitwidth") == 16
                for tensor in tensors
            )
            if not requires_16:
                continue
            for tensor in tensors:
                if tensor in encodings and encodings[tensor][0].get("bitwidth") != 16:
                    encodings[tensor][0]["bitwidth"] = 16
                    if tensor in stats:
                        stats[tensor]["proposed_bw"] = 16
                        stats[tensor]["recommended_precision"] = "FP16/BF16"
                        stats[tensor]["reason"] = f"{stats[tensor].get('reason', 'Safe')}, Concat Consistency"
                        stats[tensor]["agent_review_required"] = True
                        stats[tensor]["sensitivity_priority"] = "medium"
                    changed = True


def build_dynamic_range_report(
    model_path: str,
    input_list_path: str,
    stats: Dict[str, Dict[str, Any]],
    encodings: Dict[str, Any],
    thresholds: Dict[str, float],
    calibration_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    layers = []
    for name, layer_stats in stats.items():
        bitwidth = int(encodings.get(name, [{"bitwidth": layer_stats.get("proposed_bw", 8)}])[0].get("bitwidth", 8))
        layers.append({
            "tensor_name": name,
            "bitwidth": bitwidth,
            "precision_candidate": "INT8/FP8" if bitwidth == 8 else "FP16/BF16",
            "reason": layer_stats.get("reason", "Safe"),
            "decision_reason_codes": layer_stats.get("decision_reason_codes", []),
            "decision_score": layer_stats.get("decision_score", 0.0),
            "sensitivity_priority": layer_stats.get("sensitivity_priority", "low"),
            "agent_review_required": bool(layer_stats.get("agent_review_required", False)),
            "agentic_recommendation": {
                "bitwidth": layer_stats.get("agentic_recommended_bw", bitwidth),
                "precision": layer_stats.get("agentic_precision", "INT8/FP8" if bitwidth == 8 else "FP16/BF16"),
                "confidence": layer_stats.get("agentic_confidence"),
                "risk_score": layer_stats.get("agentic_risk_score"),
                "action": layer_stats.get("agentic_action", "keep"),
                "priority": layer_stats.get("agentic_priority", layer_stats.get("sensitivity_priority", "low")),
                "rationale": layer_stats.get("agentic_rationale"),
                "evidence": layer_stats.get("agentic_evidence", []),
            },
            "metrics": {
                "std": layer_stats.get("std"),
                "kurtosis": layer_stats.get("kurtosis", layer_stats.get("kurt")),
                "outlier_3sigma_ratio": layer_stats.get("outlier_3sigma_ratio"),
                "outlier_6sigma_ratio": layer_stats.get("outlier_6sigma_ratio", layer_stats.get("outlier")),
                "iqr_to_range_ratio": layer_stats.get("iqr_to_range_ratio", layer_stats.get("bin_collapse")),
                "min": layer_stats.get("min"),
                "max": layer_stats.get("max"),
                "percentiles": layer_stats.get("percentiles", {}),
            },
        })

    def _report_risk(layer: Dict[str, Any]) -> float:
        agent_risk = layer.get("agentic_recommendation", {}).get("risk_score")
        return _safe_float(agent_risk, _safe_float(layer.get("decision_score", 0.0)))

    layers.sort(key=lambda x: (x["bitwidth"] != 16, -_report_risk(x), x["tensor_name"]))
    int16_count = sum(1 for layer in layers if layer["bitwidth"] == 16)
    high_priority_layers = [layer for layer in layers if layer["sensitivity_priority"] == "high"]
    sensitivity_queue = [
        {
            "tensor_name": layer["tensor_name"],
            "bitwidth": layer["bitwidth"],
            "priority": layer["sensitivity_priority"],
            "reason": layer["reason"],
            "decision_score": layer["decision_score"],
            "agentic_risk_score": layer.get("agentic_recommendation", {}).get("risk_score"),
        }
        for layer in layers
        if layer["bitwidth"] == 16 or layer["sensitivity_priority"] in {"high", "medium"}
    ]

    return {
        "metadata": {
            "model_path": os.path.abspath(model_path),
            "input_list_path": os.path.abspath(input_list_path),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "analysis_type": "dynamic_range",
            "target_decisions": ["INT8/FP8", "FP16/BF16"],
        },
        "thresholds": thresholds,
        "calibration": calibration_manifest or {},
        "summary": {
            "layer_count": len(layers),
            "int8_count": len(layers) - int16_count,
            "int16_count": int16_count,
            "high_priority_count": len(high_priority_layers),
        },
        "layers": layers,
        "agent_interaction_payload": {
            "objective": "Review agent-refined statistical precision recommendations and validate high-risk layers.",
            "review_layers": [layer["tensor_name"] for layer in layers if layer["agent_review_required"]],
            "decision_framework": "deterministic_hybrid_agent_v1",
        },
        "sensitivity_analysis_queue": sensitivity_queue,
    }


def write_dynamic_range_reports(report: Dict[str, Any], report_dir: str) -> Dict[str, str]:
    os.makedirs(report_dir, exist_ok=True)
    json_path = os.path.join(report_dir, "dynamic_range_report.json")
    csv_path = os.path.join(report_dir, "bitwidth_decisions.csv")
    queue_path = os.path.join(report_dir, "sensitivity_queue.json")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    fieldnames = [
        "tensor_name", "bitwidth", "precision_candidate", "reason", "decision_score",
        "sensitivity_priority", "agentic_bitwidth", "agentic_risk_score",
        "agentic_confidence", "agentic_action", "agentic_rationale", "std",
        "kurtosis", "outlier_3sigma_ratio", "outlier_6sigma_ratio", "iqr_to_range_ratio",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for layer in report.get("layers", []):
            metrics = layer.get("metrics", {})
            writer.writerow({
                "tensor_name": layer.get("tensor_name"),
                "bitwidth": layer.get("bitwidth"),
                "precision_candidate": layer.get("precision_candidate"),
                "reason": layer.get("reason"),
                "decision_score": layer.get("decision_score"),
                "sensitivity_priority": layer.get("sensitivity_priority"),
                "agentic_bitwidth": layer.get("agentic_recommendation", {}).get("bitwidth"),
                "agentic_risk_score": layer.get("agentic_recommendation", {}).get("risk_score"),
                "agentic_confidence": layer.get("agentic_recommendation", {}).get("confidence"),
                "agentic_action": layer.get("agentic_recommendation", {}).get("action"),
                "agentic_rationale": layer.get("agentic_recommendation", {}).get("rationale"),
                "std": metrics.get("std"),
                "kurtosis": metrics.get("kurtosis"),
                "outlier_3sigma_ratio": metrics.get("outlier_3sigma_ratio"),
                "outlier_6sigma_ratio": metrics.get("outlier_6sigma_ratio"),
                "iqr_to_range_ratio": metrics.get("iqr_to_range_ratio"),
            })

    with open(queue_path, "w", encoding="utf-8") as f:
        json.dump(report.get("sensitivity_analysis_queue", []), f, indent=2)

    paths = {
        "dynamic_range_report": os.path.abspath(json_path),
        "bitwidth_decisions": os.path.abspath(csv_path),
        "sensitivity_queue": os.path.abspath(queue_path),
    }
    agent_report = report.get("agentic_decision_framework")
    if agent_report:
        paths.update(write_agentic_decision_report(agent_report, report_dir))
    return paths


def run_dynamic_range_pipeline(
    model_path: str,
    input_list_path: str,
    kurt_thresh: float = 20.0,
    bin_collapse_thresh: float = 0.015,
    outlier_thresh: float = 0.005,
    outlier_3sigma_thresh: float = 0.02,
    batch_limit: int = 5,
    report_dir: Optional[str] = None,
    calibration_manifest: Optional[Dict[str, Any]] = None,
    input_shape_overrides: Optional[Dict[str, Iterable[int]]] = None,
    max_tensors_per_pass: int = 64,
) -> Dict[str, Any]:
    if report_dir is None:
        report_dir = os.path.join(os.path.dirname(os.path.abspath(model_path)), "dynamic_range_reports")
    if input_shape_overrides is None and calibration_manifest:
        input_shape_overrides = {
            item["name"]: item["resolved_shape"]
            for item in calibration_manifest.get("inputs", [])
            if "name" in item and "resolved_shape" in item
        }
    stats, encodings = collect_dynamic_range_stats(
        model_path=model_path,
        input_list_path=input_list_path,
        kurt_thresh=kurt_thresh,
        bin_collapse_thresh=bin_collapse_thresh,
        outlier_thresh=outlier_thresh,
        outlier_3sigma_thresh=outlier_3sigma_thresh,
        batch_limit=batch_limit,
        input_shape_overrides=input_shape_overrides,
        max_tensors_per_pass=max_tensors_per_pass,
    )
    model = onnx.load(model_path)
    enforce_concat_consistency(stats, encodings, model)

    thresholds = {
        "kurtosis": float(kurt_thresh),
        "iqr_to_range_ratio": float(bin_collapse_thresh),
        "outlier_6sigma_ratio": float(outlier_thresh),
        "outlier_3sigma_ratio": float(outlier_3sigma_thresh),
    }
    report = build_dynamic_range_report(
        model_path=model_path,
        input_list_path=input_list_path,
        stats=stats,
        encodings=encodings,
        thresholds=thresholds,
        calibration_manifest=calibration_manifest,
    )
    knowledge_base_path = os.path.join(report_dir, "agentic_decision_kb.json")
    agent_report = run_agentic_decision_framework(
        dynamic_range_report=report,
        model_path=model_path,
        knowledge_base_path=knowledge_base_path,
    )
    apply_agentic_decisions(stats, encodings, agent_report)
    report = build_dynamic_range_report(
        model_path=model_path,
        input_list_path=input_list_path,
        stats=stats,
        encodings=encodings,
        thresholds=thresholds,
        calibration_manifest=calibration_manifest,
    )
    report["agentic_decision_framework"] = agent_report
    report_paths = write_dynamic_range_reports(report, report_dir)
    return {
        "phase1_stats": stats,
        "encodings": encodings,
        "decision_report": report,
        "agentic_decision_report": agent_report,
        "report_paths": report_paths,
    }
