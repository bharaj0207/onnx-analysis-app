import os
import copy
import numpy as np
import onnx
import onnxruntime as ort
from onnx import shape_inference
from core.onnx_utils import calculate_statistics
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
    def run_dynamic_range_analysis(model_path, input_list_path, kurt_thresh=20.0, bin_collapse_thresh=0.015, outlier_thresh=0.005):
        """
        Phase 1: Generates initial statistics and proposes an 8-bit vs 16-bit mixed precision config.
        """
        model = onnx.load(model_path)
        
        # 1. Initialize Loader
        sess_meta = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
        shapes, types = {}, {}
        for meta in sess_meta.get_inputs():
            shapes[meta.name] = meta.shape
            types[meta.name] = meta.type
            
        loader = UnifiedDataLoader(input_list_path, shapes, types)
        
        # 2. Expose activation layers
        tensor_to_node_map = {}
        actual_tensor_names = set()
        initializers = {init.name for init in model.graph.initializer}
        
        for node in model.graph.node:
            for output in node.output:
                if output:
                    actual_tensor_names.add(output)
                    tensor_to_node_map[output] = node
                    
        try:
            model_inferred = shape_inference.infer_shapes(model)
            type_map = {vi.name: vi.type.tensor_type.elem_type 
                       for vi in list(model_inferred.graph.value_info) + list(model_inferred.graph.output)}
        except:
            type_map = {}

        NON_FLOAT_OPS = {
            'Equal', 'Less', 'Greater', 'Not', 'And', 'Or', 'Xor', 'LessOrEqual', 'GreaterOrEqual',
            'Shape', 'Size', 'ArgMax', 'ArgMin', 'TopK', 'NonMaxSuppression', 'Multinomial', 'IsNaN', 'IsInf',
            'Cast', 'Loop', 'If', 'Scan', 'Compress', 'OneHot', 'Unsqueeze', 'Squeeze', 'Gather', 'GatherElements', 
            'Scatter', 'Slice', 'Reshape', 'Tile', 'Where', 'Constant', 'ConstantOfShape'
        }
        VALID_FLOAT_TYPES = {1, 10, 11} # float32, float16, double

        existing_outputs = {o.name for o in model.graph.output}
        tensors_to_expose = []
        
        for name in actual_tensor_names:
            if name in existing_outputs or name in initializers: continue
            if name in tensor_to_node_map and tensor_to_node_map[name].op_type in NON_FLOAT_OPS: continue
            
            elem_type = type_map.get(name, onnx.TensorProto.FLOAT)
            if name in type_map and elem_type not in VALID_FLOAT_TYPES: continue
            tensors_to_expose.append((name, elem_type))

        exposed_model = copy.deepcopy(model)
        for name, elem_type in tensors_to_expose:
            exposed_model.graph.output.append(onnx.helper.make_tensor_value_info(name, elem_type, None))
            
        temp_path = "temp_quant_phase1.onnx"
        onnx.save(exposed_model, temp_path)
        
        use_gpu = HAS_CUPY and 'CUDAExecutionProvider' in ort.get_available_providers()
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        
        sess = ort.InferenceSession(temp_path, providers=providers)
        if use_gpu: binding = sess.io_binding()
        output_names = [x.name for x in sess.get_outputs()]
        
        agg_stats = {}
        batch_limit = 5
        curr_batch = 0
        
        for feed in loader.get_batch_generator():
            if curr_batch >= batch_limit: break
            if use_gpu:
                for name, data in feed.items():
                    binding.bind_cpu_input(name, data)
                for out_name in output_names:
                    binding.bind_output(out_name, 'cuda')
                sess.run_with_iobinding(binding)
                ort_values = binding.get_outputs()
            else:
                ort_values = sess.run(None, feed)
            
            for i, val in enumerate(ort_values):
                name = output_names[i]
                data = _ort_to_tensor(val)

                if hasattr(data, 'ravel'): flat = data.ravel()
                else: flat = data.flatten()
                if flat.size == 0: continue
                
                xp = cp if (use_gpu and isinstance(data, cp.ndarray)) else np
                
                g_min, g_max = float(xp.min(flat)), float(xp.max(flat))
                g_mean, g_std = float(xp.mean(flat)), float(xp.std(flat))
                
                if g_std < 1e-9:
                    kurt, out_r, bin_c = 0.0, 0.0, 1.0
                else:
                    kurt = float(xp.mean(((flat - g_mean)/g_std)**4) - 3.0)
                    outliers = xp.sum(xp.abs(flat - g_mean) > 6*g_std)
                    out_r = float(outliers) / flat.size
                    q25, q75 = xp.percentile(flat, [25, 75])
                    rng = g_max - g_min
                    bin_c = float((q75 - q25)/rng) if rng > 0 else 1.0

                if name not in agg_stats: agg_stats[name] = []
                agg_stats[name].append({
                    "min": g_min, "max": g_max, "mean": g_mean, "std": g_std,
                    "kurt": kurt, "outlier": out_r, "bin_collapse": bin_c
                })
            
            if use_gpu:
                binding.clear_binding_inputs()
                binding.clear_binding_outputs()
            curr_batch += 1
            
        final_stats = {}
        initial_encodings = {}
        
        for name, batch_stats in agg_stats.items():
            avg = {k: np.mean([b[k] for b in batch_stats]) for k in batch_stats[0]}
            bw = 8
            reason = "Safe"
            if avg['bin_collapse'] < bin_collapse_thresh: bw, reason = 16, "Bin Collapse"
            elif avg['kurt'] > kurt_thresh: bw, reason = 16, "High Kurtosis"
            elif avg['outlier'] > outlier_thresh: bw, reason = 16, "Heavy Tails"
            
            final_stats[name] = {**avg, "proposed_bw": bw, "reason": reason}
            
            # Use arrays matching AIMET expected config
            initial_encodings[name] = [{"bitwidth": bw, "dtype": "int"}]
            
            # Also attach 8-bit to all input nodes explicitly per legacy logic
            model_inp_list = [{"bitwidth": 8, "max": 255.0, "min": 0.0, "offset": 0, "scale": 1.0}]
            input_names_model = [inp.name for inp in model.graph.input]
            for i in input_names_model:
                initial_encodings[i] = model_inp_list
            
        if os.path.exists(temp_path): os.remove(temp_path)
        
        QuantUtils._enforce_concat_consistency(final_stats, initial_encodings, model)
        return final_stats, initial_encodings

    @staticmethod
    def _enforce_concat_consistency(stats, encodings, model):
        changed = True
        while changed:
            changed = False
            for node in model.graph.node:
                if node.op_type == "Concat":
                    inputs_16 = False
                    input_tensors = []
                    for inp in node.input:
                        input_tensors.append(inp)
                        if inp in encodings and encodings[inp][0]['bitwidth'] == 16:
                            inputs_16 = True
                    
                    out_tensor = node.output[0]
                    if out_tensor in encodings and encodings[out_tensor][0]['bitwidth'] == 16:
                        inputs_16 = True
                        
                    if inputs_16:
                        if out_tensor in encodings and encodings[out_tensor][0]['bitwidth'] != 16:
                            encodings[out_tensor][0]['bitwidth'] = 16
                            if out_tensor in stats: stats[out_tensor]['proposed_bw'] = 16
                            changed = True
                        
                        for inp in input_tensors:
                            if inp in encodings and encodings[inp][0]['bitwidth'] != 16:
                                encodings[inp][0]['bitwidth'] = 16
                                if inp in stats: stats[inp]['proposed_bw'] = 16
                                changed = True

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
