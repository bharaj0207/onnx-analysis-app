import os
import numpy as np
import onnx
import onnxruntime as ort
from onnx import shape_inference
from core.dynamic_range import (
    enforce_concat_consistency,
    prepare_calibration_data,
    run_dynamic_range_pipeline,
)
from core.pipeline import UnifiedDataLoader

def _ort_to_tensor(ort_val):
    if isinstance(ort_val, np.ndarray):
        return ort_val
    if not HAS_CUPY:
        return np.array(ort_val.numpy())
    try:
        if hasattr(ort_val, 'to_dlpack'):
            return cp.from_dlpack(ort_val.to_dlpack())
        ptr = ort_val.data_ptr()
        shape = ort_val.shape()
        ort_type = ort_val.data_type()
        dtype_map = {
            'tensor(float)': np.float32, 'tensor(float16)': np.float16,
            'tensor(int32)': np.int32, 'tensor(int64)': np.int64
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

try:
    from aimet_onnx.quantsim import QuantizationSimModel, QuantScheme
    HAS_AIMET = True
except ImportError:
    HAS_AIMET = False
    print("[WARNING] AIMET not found. Quantization features will be disabled.")

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    
class QuantUtils:
    @staticmethod
    def prepare_calibration_data(model_path, output_dir, sample_count=8, seed=7, **kwargs):
        return prepare_calibration_data(
            model_path=model_path,
            output_dir=output_dir,
            sample_count=sample_count,
            seed=seed,
            **kwargs,
        )

    @staticmethod
    def run_dynamic_range_pipeline(
        model_path,
        input_list_path,
        kurt_thresh=20.0,
        bin_collapse_thresh=0.015,
        outlier_thresh=0.005,
        outlier_3sigma_thresh=0.02,
        batch_limit=5,
        report_dir=None,
        calibration_manifest=None,
        input_shape_overrides=None,
        max_tensors_per_pass=64,
    ):
        return run_dynamic_range_pipeline(
            model_path=model_path,
            input_list_path=input_list_path,
            kurt_thresh=kurt_thresh,
            bin_collapse_thresh=bin_collapse_thresh,
            outlier_thresh=outlier_thresh,
            outlier_3sigma_thresh=outlier_3sigma_thresh,
            batch_limit=batch_limit,
            report_dir=report_dir,
            calibration_manifest=calibration_manifest,
            input_shape_overrides=input_shape_overrides,
            max_tensors_per_pass=max_tensors_per_pass,
        )

    @staticmethod
    def run_dynamic_range_analysis(model_path, input_list_path, kurt_thresh=20.0, bin_collapse_thresh=0.015, outlier_thresh=0.005):
        """
        Phase 1: Generates initial statistics and proposes an 8-bit vs 16-bit mixed precision config.
        """
        result = QuantUtils.run_dynamic_range_pipeline(
            model_path=model_path,
            input_list_path=input_list_path,
            kurt_thresh=kurt_thresh,
            bin_collapse_thresh=bin_collapse_thresh,
            outlier_thresh=outlier_thresh,
        )
        return result["phase1_stats"], result["encodings"]

    @staticmethod
    def _enforce_concat_consistency(stats, encodings, model):
        enforce_concat_consistency(stats, encodings, model)

    @staticmethod
    def _apply_mixed_precision(sim, config):
        layer_configs = {}
        for name, conf_list in config.items():
            layer_configs[name] = conf_list[0]

        if hasattr(sim, 'qc_quantize_op_dict'): quantizers = sim.qc_quantize_op_dict
        elif hasattr(sim, '_qc_quantize_op_dict'): quantizers = sim._qc_quantize_op_dict
        else: raise AttributeError("Could not find 'qc_quantize_op_dict' in AIMET sim")

        updated_count, fixed_count = 0, 0
        for name, quantizer in quantizers.items():
            if name in layer_configs:
                settings = layer_configs[name]
                if hasattr(quantizer, 'bitwidth'): quantizer.bitwidth = settings.get("bitwidth", 8)
                updated_count += 1
                if any(k in settings for k in ["min", "max", "scale", "offset"]):
                    encoding_obj = next(iter(getattr(quantizer, 'encoding', [])), None)
                    if encoding_obj:
                        if "min" in settings: encoding_obj.min = float(settings["min"])
                        if "max" in settings: encoding_obj.max = float(settings["max"])
                        if "scale" in settings: encoding_obj.delta = float(settings["scale"])
                        if "offset" in settings: encoding_obj.offset = float(settings["offset"])
                        if hasattr(quantizer, '_is_encoding_frozen'):
                            quantizer._is_encoding_frozen = True
                            fixed_count += 1
        return updated_count

    @staticmethod
    def run_aimet_quantization(model_path, input_list_path, encodings_override, output_dir="output"):
        if not HAS_AIMET:
            raise RuntimeError("AIMET library not found. Cannot perform quantization.")
            
        model = onnx.load(model_path)
        
        sess_meta = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
        shapes, types = {}, {}
        for meta in sess_meta.get_inputs():
            shapes[meta.name] = meta.shape
            types[meta.name] = meta.type
            
        loader = UnifiedDataLoader(input_list_path, shapes, types)
        
        sim = QuantizationSimModel(
            model=model,
            dummy_input=next(loader.get_batch_generator()),
            quant_scheme=QuantScheme.training_range_learning_with_tf_init,
            default_activation_bw=8, default_param_bw=8, use_cuda=True
        )
        
        updated = QuantUtils._apply_mixed_precision(sim, encodings_override)
        print(f"Applied mixed precision to {updated} layers.")
        
        sim.compute_encodings(lambda s, a: [s.run(None, b) for i, b in enumerate(a.get_batch_generator()) if i < 10], loader)
        os.makedirs(output_dir, exist_ok=True)
        qdq_path = os.path.join(output_dir, "qdq_model.onnx")
        onnx.save(sim.to_onnx_qdq(), qdq_path)
        
        return qdq_path

    @staticmethod
    def _expose_specific_tensors(model_path, tensor_names_to_expose):
        model = onnx.load(model_path)
        try: model = shape_inference.infer_shapes(model)
        except Exception as e: pass
        value_info_map = {vi.name: vi for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)}
        valid_tensor_names = {t for n in model.graph.node for t in n.output} | {i.name for i in model.graph.input}
        existing_outputs = {o.name for o in model.graph.output}
        for name in tensor_names_to_expose:
            if name in existing_outputs or name not in valid_tensor_names: continue
            new_output = onnx.helper.ValueInfoProto(); new_output.CopyFrom(value_info_map[name]) if name in value_info_map else onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
            model.graph.output.append(new_output)
        temp_path = model_path.replace(".onnx", "_exposed.onnx"); onnx.save(model, temp_path)
        return temp_path

    @staticmethod
    def compute_sensitivity(fp_path, qdq_path, input_list_path):
        q_model = onnx.load(qdq_path)
        initializers = {init.name for init in q_model.graph.initializer}
        tensor_map = {}
        for node in q_model.graph.node:
            if node.op_type == "QuantizeLinear" and node.input[0] not in initializers:
                for dq_node in q_model.graph.node:
                    if dq_node.op_type == "DequantizeLinear" and dq_node.input[0] == node.output[0]:
                        tensor_map[node.input[0]] = dq_node.output[0]; break
        if not tensor_map: return {}, {}, {}
        
        temp_fp32 = QuantUtils._expose_specific_tensors(fp_path, list(tensor_map.keys()))
        temp_quant = QuantUtils._expose_specific_tensors(qdq_path, list(tensor_map.values()))
        
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess_fp = ort.InferenceSession(temp_fp32, opts, providers=['CPUExecutionProvider'])
        sess_q = ort.InferenceSession(temp_quant, opts, providers=['CPUExecutionProvider'])
        
        sess_meta = ort.InferenceSession(q_model.SerializeToString(), providers=['CPUExecutionProvider'])
        shapes, types = {}, {}
        for meta in sess_meta.get_inputs():
            shapes[meta.name] = meta.shape; types[meta.name] = meta.type
        loader = UnifiedDataLoader(input_list_path, shapes, types)
        
        feed = next(loader.get_batch_generator())
        outputs_fp = dict(zip([x.name for x in sess_fp.get_outputs()], sess_fp.run(None, feed)))
        outputs_q = dict(zip([x.name for x in sess_q.get_outputs()], sess_q.run(None, feed)))
        
        stats = {}
        traced_fp = {}
        traced_qdq = {}
        
        from core.onnx_utils import calculate_error_metrics  # Reuse our comparison math
        
        for clean_name, qdq_out_name in tensor_map.items():
            if clean_name in outputs_fp and qdq_out_name in outputs_q:
                arr_fp = outputs_fp[clean_name].astype(np.float32)
                arr_q = outputs_q[qdq_out_name].astype(np.float32)
                if arr_fp.shape == arr_q.shape:
                    err = calculate_error_metrics(arr_fp, arr_q)
                    stats[clean_name] = {
                        "mse": err['mse'],
                        "nmse": err['nmse'],
                        "sqnr": err['sqnr']
                    }
                    traced_fp[clean_name] = arr_fp
                    traced_qdq[clean_name] = arr_q
                    
        for f in [temp_fp32, temp_quant]:
            if os.path.exists(f): os.remove(f)
            
        return stats, traced_fp, traced_qdq

def extract_graph_json(model_path):
    model = onnx.load(model_path)
    nodes, edges, producer_map = [], [], {}
    for inp in model.graph.input:
        nodes.append({"id": inp.name, "label": inp.name, "type": "Input", "inputs": [], "outputs": [inp.name]})
        producer_map[inp.name] = inp.name
    for node in model.graph.node:
        nid = node.name if node.name else f"{node.op_type}_{node.output[0]}"
        nodes.append({"id": nid, "label": nid, "type": node.op_type, "inputs": list(node.input), "outputs": list(node.output)})
        for o in node.output: producer_map[o] = nid
    for node in nodes:
        for inp in node['inputs']:
            if inp in producer_map:
                edges.append({"source": producer_map[inp], "target": node['id']})
    return {"nodes": nodes, "edges": edges}
