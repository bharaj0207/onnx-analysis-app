import os
import copy
import numpy as np
import onnx
import onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
from onnx import shape_inference

# Optional CuPy
try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

class SensitivityMetrics:
    @staticmethod
    def compute_mse(a, b):
        return np.mean((a - b) ** 2)

    @staticmethod
    def compute_nmse(a, b):
        mse = np.mean((a - b) ** 2)
        norm = np.mean(a ** 2)
        return mse / norm if norm != 0 else 0.0

    @staticmethod
    def compute_sqnr(signal, noise):
        raw_signal = np.mean(signal ** 2)
        raw_noise = np.mean(noise ** 2)
        if raw_noise == 0: return float('inf')
        return 10 * np.log10(raw_signal / raw_noise)


class UnifiedDataLoader:
    def __init__(self, input_list_path, input_shapes, input_types):
        self.input_list_path = input_list_path
        self.input_shapes = input_shapes
        self.input_types = input_types
        self.input_names = list(input_shapes.keys())
        self.lines = self._read_lines()

    def _read_lines(self):
        if not os.path.exists(self.input_list_path): return []
        with open(self.input_list_path, 'r') as f:
            return [line.strip() for line in f if line.strip()]

    @staticmethod
    def _numpy_dtype_from_ort_type(dtype):
        dtype_str = str(dtype).lower()
        if "float16" in dtype_str:
            return np.float16
        if "double" in dtype_str or "float64" in dtype_str:
            return np.float64
        if "float" in dtype_str:
            return np.float32
        if "int64" in dtype_str:
            return np.int64
        if "int32" in dtype_str:
            return np.int32
        if "int16" in dtype_str:
            return np.int16
        if "int8" in dtype_str:
            return np.int8
        if "uint64" in dtype_str:
            return np.uint64
        if "uint32" in dtype_str:
            return np.uint32
        if "uint16" in dtype_str:
            return np.uint16
        if "uint8" in dtype_str:
            return np.uint8
        if "bool" in dtype_str:
            return np.bool_
        return np.float32

    def _read_single_file(self, args):
        file_path, shape, dtype = args
        if not os.path.exists(file_path): return None
        safe_shape = [x if (x is not None and isinstance(x, int)) else 1 for x in shape]
        
        reshape_shape = None
        if '_y.raw' in file_path or '_uv.raw' in file_path:
            reshape_shape = [safe_shape[0], safe_shape[2], safe_shape[3], safe_shape[1]]

        fsize = os.path.getsize(file_path)
        num_el = int(np.prod(safe_shape))
        target_dtype = np.dtype(self._numpy_dtype_from_ort_type(dtype))
        is_float = np.issubdtype(target_dtype, np.floating)
        
        if fsize == num_el * target_dtype.itemsize:
            data = np.fromfile(file_path, dtype=target_dtype)
        elif is_float and fsize == num_el * np.dtype(np.float32).itemsize:
            data = np.fromfile(file_path, dtype=np.float32).astype(target_dtype, copy=False)
        elif fsize == num_el * np.dtype(np.uint8).itemsize:
            data = np.fromfile(file_path, dtype=np.uint8)
            if is_float: data = data.astype(target_dtype)
        else:
            data = np.fromfile(file_path, dtype=target_dtype)

        try:
            if reshape_shape: data = data.reshape(reshape_shape).transpose(0, 3, 1, 2)
            else: data = data.reshape(safe_shape)
        except:
            data = data.reshape(safe_shape)
        return np.ascontiguousarray(data)

    def get_batch_generator(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            for line_idx, line in enumerate(self.lines):
                paths = line.split()
                if len(paths) < len(self.input_names):
                    continue
                tasks = []
                for i, name in enumerate(self.input_names):
                    tasks.append((paths[i], self.input_shapes[name], self.input_types[name]))
                
                results = list(executor.map(self._read_single_file, tasks))
                if any(x is None for x in results):
                    continue
                yield {self.input_names[i]: data for i, data in enumerate(results)}


class AnalysisPipeline:
    def __init__(self, model_path, input_list=None):
        self.model_path = model_path
        self.input_list = input_list
        # Lazily build the data loader only when activation/output tracing is requested.
        # This avoids spinning up an ORT session (which can fail for unsupported/custom ops)
        # when we're only doing weight analysis.
        self.loader = None
        self.use_gpu = HAS_CUPY and 'CUDAExecutionProvider' in ort.get_available_providers()
        
        print("\n" + "="*50)
        print(f"🔧 INITIATING PIpeline Analysis: {model_path}")
        print(f"✅ CuPy Installed: {HAS_CUPY}")
        print(f"✅ ONNX Providers: {ort.get_available_providers()}")
        print(f"🚀 Using GPU Hardware Acceleration: {'YES' if self.use_gpu else 'NO'}")
        print("="*50 + "\n")
        
    def _init_loader(self):
        model = onnx.load(self.model_path)
        sess = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
        shapes, types = {}, {}
        for meta in sess.get_inputs():
            shapes[meta.name] = meta.shape
            types[meta.name] = meta.type
        return UnifiedDataLoader(self.input_list, shapes, types)

    def _ort_to_tensor(self, ort_val):
        if isinstance(ort_val, np.ndarray):
            if self.use_gpu:
                return cp.array(ort_val)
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

    def analyze_weights(self):
        model = onnx.load(self.model_path)
        weight_stats = {}
        for init in model.graph.initializer:
            if len(init.dims) < 2 and ('bias' in init.name.lower() or '_b' in init.name.lower()):
                continue
            try:
                w = onnx.numpy_helper.to_array(init)
                flat = w.flatten()
                if flat.size == 0: continue
                mn, mx = float(np.min(flat)), float(np.max(flat))
                mean, std = float(np.mean(flat)), float(np.std(flat))
                weight_stats[init.name] = {
                    "min": mn, "max": mx, "mean": mean, "std": std,
                    "shape": str(list(init.dims)),
                    "raw": w
                }
            except Exception as e:
                pass
        if not weight_stats:
            raise ValueError(
                "No weights found in the ONNX graph. Ensure the model contains initializers and any external data files are present."
            )
        return weight_stats

    def run_activation_analysis(self, trace_layers_filter=None, batch_limit=100):
        if not self.loader:
            if not self.input_list:
                raise ValueError("Input list is required for activation analysis")
            # Build loader on demand so weight-only runs never depend on ORT session creation.
            self.loader = self._init_loader()

        model = onnx.load(self.model_path)
        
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
            value_infos = list(model_inferred.graph.value_info) + list(model_inferred.graph.output)
            type_map = {vi.name: vi.type.tensor_type.elem_type for vi in value_infos}
            shape_map = {}
            for vi in value_infos:
                dims = []
                for d in vi.type.tensor_type.shape.dim:
                    if d.HasField("dim_value"):
                        dims.append(d.dim_value)
                    else:
                        dims.append(1)
                shape_map[vi.name] = dims
        except:
            type_map = {}
            shape_map = {}
            
        NON_FLOAT_OPS = {
            'Equal', 'Less', 'Greater', 'Not', 'And', 'Or', 'Xor', 'LessOrEqual', 'GreaterOrEqual',
            'Shape', 'Size', 'ArgMax', 'ArgMin', 'TopK', 'NonMaxSuppression', 'Multinomial', 'IsNaN', 'IsInf',
            'Cast', 'Loop', 'If', 'Scan', 'Compress', 'OneHot', 'Unsqueeze', 'Squeeze', 'Gather', 'GatherElements', 
            'Scatter', 'Slice', 'Reshape', 'Tile', 'Where', 'Constant', 'ConstantOfShape'
        }
        VALID_FLOAT_TYPES = {1, 10, 11} # FLOAT, FLOAT16, DOUBLE
        existing_outputs = {o.name for o in model.graph.output}
        candidates = []
        
        for name in actual_tensor_names:
            if name in existing_outputs: continue
            if name in initializers: continue
            if name in tensor_to_node_map and tensor_to_node_map[name].op_type in NON_FLOAT_OPS: continue
            
            elem_type = type_map.get(name, onnx.TensorProto.FLOAT)
            if name in type_map and elem_type not in VALID_FLOAT_TYPES: continue
            numel = None
            if name in shape_map:
                try:
                    numel = int(np.prod([max(1, int(x)) for x in shape_map[name]]))
                except Exception:
                    numel = None
            candidates.append((numel if numel is not None else float('inf'), name, elem_type))

        # Prefer smaller tensors first but **do not drop any**.
        candidates.sort(key=lambda x: x[0])
        tensors_to_expose = [(name, etype) for _, name, etype in candidates]
        print(f"⚖️ Capturing activations for ALL {len(tensors_to_expose)} tensors (no size filtering).")

        exposed_model = copy.deepcopy(model)
        for name, elem_type in tensors_to_expose:
            exposed_model.graph.output.append(onnx.helper.make_tensor_value_info(name, elem_type, None))
            
        temp_path = self.model_path + ".temp_exposed.onnx"
        onnx.save(exposed_model, temp_path)
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.use_gpu else ['CPUExecutionProvider']
        sess = ort.InferenceSession(temp_path, providers=providers)
        
        # If no GPU, we don't strictly need iobinding for CPU speed, but let's keep it consistent
        binding = sess.io_binding() if self.use_gpu else None
        output_names = [x.name for x in sess.get_outputs()]
        
        traced_activations = {}
        layers_to_trace = set()
        for name in output_names:
            if trace_layers_filter is None or trace_layers_filter in name:
                layers_to_trace.add(name)
                traced_activations[name] = []

        print(f"🔍 Starting activation extraction for {len(layers_to_trace)} layers using {'GPU' if self.use_gpu else 'CPU'}")

        agg_stats = {}
        curr_batch = 0
        
        any_batch = False
        for feed in self.loader.get_batch_generator():
            if curr_batch >= batch_limit: break
            any_batch = True
            print(f"▶️ Processing Batch {curr_batch + 1}/{batch_limit} ...")
            
            if self.use_gpu:
                for name_in, data_in in feed.items():
                    binding.bind_cpu_input(name_in, data_in)
                for out_name in output_names:
                    binding.bind_output(out_name, 'cuda')
                sess.run_with_iobinding(binding)
                ort_values = binding.get_outputs()
            else:
                ort_values = sess.run(None, feed)
            
            for i, val in enumerate(ort_values):
                name = output_names[i]
                data = self._ort_to_tensor(val)

                if name in layers_to_trace:
                    # Collect a lightweight sample so we can plot distributions without OOM.
                    sample_limit = 50000
                    flat_all = data.ravel()
                    if flat_all.size > sample_limit:
                        step = max(1, flat_all.size // sample_limit)
                        flat_sample = flat_all[::step][:sample_limit]
                    else:
                        flat_sample = flat_all
                    if self.use_gpu and isinstance(flat_sample, cp.ndarray):
                        flat_sample = cp.asnumpy(flat_sample)
                    traced_activations[name].append(np.array(flat_sample, dtype=np.float32))

                if hasattr(data, 'ravel'): flat = data.ravel()
                else: flat = data.flatten()
                if flat.size == 0: continue
                
                xp = cp if (self.use_gpu and isinstance(data, cp.ndarray)) else np
                
                g_min, g_max = float(xp.min(flat)), float(xp.max(flat))
                g_mean, g_std = float(xp.mean(flat)), float(xp.std(flat))
                
                if g_std < 1e-9:
                    kurt, out_r, bin_c = 0.0, 0.0, 1.0
                else:
                    kurt = float(xp.mean(((flat - g_mean)/g_std)**4) - 3.0)
                    outliers = xp.sum(xp.abs(flat - g_mean) > 6*g_std)
                    out_r = float(outliers) / float(flat.size)
                    q25, q75 = xp.percentile(flat, [25, 75])
                    rng = g_max - g_min
                    bin_c = float((q75 - q25)/rng) if rng > 0 else 1.0

                if name not in agg_stats: agg_stats[name] = []
                agg_stats[name].append({
                    "min": g_min, "max": g_max, "mean": g_mean, "std": g_std,
                    "kurt": kurt, "outlier": out_r, "bin_collapse": bin_c
                })
            
            if self.use_gpu:
                binding.clear_binding_inputs()
                binding.clear_binding_outputs()
            curr_batch += 1
            
        if not any_batch:
            raise ValueError(
                f"No valid batches were produced from the input list ({len(self.loader.lines)} lines). "
                f"Check that each line has {len(self.loader.input_names)} paths and files exist with correct shapes."
            )

        final_stats = {}
        for name, batch_stats in agg_stats.items():
            avg = {k: np.mean([b[k] for b in batch_stats]) for k in batch_stats[0]}
            bw = 8
            reason = "Safe"
            if avg['bin_collapse'] < 0.015: bw, reason = 16, "Bin Collapse"
            elif avg['kurt'] > 20.0: bw, reason = 16, "High Kurtosis"
            elif avg['outlier'] > 0.005: bw, reason = 16, "Heavy Tails"
            
            final_stats[name] = {**avg, "proposed_bw": bw, "reason": reason}
            
        if os.path.exists(temp_path): os.remove(temp_path)
        print("✅ Activation analysis completed successfully!\n")
        return final_stats, traced_activations

    def run_per_layer_output_comparison(self, other_model_path, batch_limit=100):
        """ Compare per layer outputs between two models """
        if not self.loader:
            if not self.input_list:
                raise ValueError("Input list is required for output comparison")
            self.loader = self._init_loader()

        def get_meta(m_path):
            m = onnx.load(m_path)
            try: m = shape_inference.infer_shapes(m)
            except: pass
            value_info_map = {vi.name: vi for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
            valid_tensors = {t for n in m.graph.node for t in n.output}
            existing_outputs = {o.name for o in m.graph.output}
            dims_map = {}
            for name, vi in value_info_map.items():
                dims = []
                for d in vi.type.tensor_type.shape.dim:
                    dims.append(d.dim_value if d.HasField("dim_value") else 1)
                dims_map[name] = dims
            return m, value_info_map, valid_tensors, existing_outputs, dims_map

        modelA, viA, vtA, existingA, dimsA = get_meta(self.model_path)
        modelB, viB, vtB, existingB, dimsB = get_meta(other_model_path)

        common_valid = vtA & vtB
        candidates = []
        for name in common_valid:
            vi_map = viA if name in viA else viB
            elem_type = vi_map[name].type.tensor_type.elem_type if name in vi_map else onnx.TensorProto.FLOAT
            dims = dimsA.get(name, dimsB.get(name, []))
            numel = int(np.prod(dims)) if dims else None
            candidates.append((numel if numel is not None else float('inf'), name, elem_type))

        # Prefer smaller tensors first but do not drop any
        candidates.sort(key=lambda x: x[0])
        chosen = [(name, etype) for _, name, etype in candidates]
        print(f"⚖️ Output comparison exposing ALL {len(chosen)} common tensors.")

        def expose_subset(model, vi_map, existing_outputs, chosen_list):
            for name, elem_type in chosen_list:
                if name in existing_outputs: 
                    continue
                new_output = onnx.helper.ValueInfoProto()
                if name in vi_map:
                    new_output.CopyFrom(vi_map[name])
                else:
                    new_output = onnx.helper.make_tensor_value_info(name, elem_type, None)
                model.graph.output.append(new_output)

        expose_subset(modelA, viA, existingA, chosen)
        expose_subset(modelB, viB, existingB, chosen)

        t1 = self.model_path + ".compare.temp.onnx"
        t2 = other_model_path + ".compare.temp.onnx"
        onnx.save(modelA, t1)
        onnx.save(modelB, t2)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.use_gpu else ['CPUExecutionProvider']
        
        sess1 = ort.InferenceSession(t1, opts, providers=providers)
        sess2 = ort.InferenceSession(t2, opts, providers=providers)

        outputs1_names = [x.name for x in sess1.get_outputs()]
        outputs2_names = [x.name for x in sess2.get_outputs()]

        common_layers = list(set(outputs1_names) & set(outputs2_names))
        print(f"[Compare] outputs modelA: {len(outputs1_names)}, modelB: {len(outputs2_names)}, common: {len(common_layers)}")
        if not common_layers:
            raise ValueError("No common output tensors between the two models; ensure architectures align.")

        try:
            feed = next(self.loader.get_batch_generator())
        except StopIteration:
            if not getattr(self, "loader", None):
                raise ValueError("self.loader is None; cannot obtain batches.")
            lines_len = len(getattr(self.loader, 'lines', []))
            inputs_len = len(getattr(self.loader, 'input_names', []))
            list_path = getattr(self.loader, 'input_list_path', 'Unknown')
            raise ValueError(f"Input list ({list_path}) produced no valid batches (lines={lines_len}). Input names expected: {inputs_len}. Ensure the input model matches this.")
        # Map feed to model B input names if they differ.
        feed_values_ordered = [feed[k] for k in self.loader.input_names if k in feed]
        feed2 = {}
        inputs2 = sess2.get_inputs()
        for i, meta in enumerate(inputs2):
            if meta.name in feed:
                feed2[meta.name] = feed[meta.name]
            elif i < len(feed_values_ordered):
                feed2[meta.name] = feed_values_ordered[i]
            elif feed_values_ordered:
                feed2[meta.name] = feed_values_ordered[0]
        if self.use_gpu:
            binding1 = sess1.io_binding()
            for name_in, data_in in feed.items():
                binding1.bind_cpu_input(name_in, data_in)
            for out_name in outputs1_names:
                binding1.bind_output(out_name, 'cuda')
            sess1.run_with_iobinding(binding1)
            res1 = binding1.get_outputs()

            binding2 = sess2.io_binding()
            for name_in, data_in in feed2.items():
                binding2.bind_cpu_input(name_in, data_in)
            for out_name in outputs2_names:
                binding2.bind_output(out_name, 'cuda')
            sess2.run_with_iobinding(binding2)
            res2 = binding2.get_outputs()
        else:
            res1 = sess1.run(None, feed)
            res2 = sess2.run(None, feed2)

        out1 = dict(zip(outputs1_names, res1))
        out2 = dict(zip(outputs2_names, res2))

        stats = {}
        outA = {}
        outB = {}
        sample_limit = 20000
        mismatch_shapes = 0
        non_numeric = 0
        for layer in common_layers:
            arr1_gpu = self._ort_to_tensor(out1[layer])
            arr2_gpu = self._ort_to_tensor(out2[layer])
            
            if self.use_gpu and HAS_CUPY and isinstance(arr1_gpu, cp.ndarray):
                arr1_full = cp.asnumpy(arr1_gpu)
                arr2_full = cp.asnumpy(arr2_gpu)
            else:
                arr1_full = np.array(arr1_gpu)
                arr2_full = np.array(arr2_gpu)

            a_flat = arr1_full.ravel()
            b_flat = arr2_full.ravel()
            if a_flat.size > sample_limit:
                step = max(1, a_flat.size // sample_limit)
                a_sample = a_flat[::step][:sample_limit]
                b_sample = b_flat[::step][:sample_limit]
            else:
                a_sample = a_flat
                b_sample = b_flat

            outA[layer] = np.array(a_sample, dtype=np.float32)
            outB[layer] = np.array(b_sample, dtype=np.float32)

            if arr1_full.shape != arr2_full.shape:
                mismatch_shapes += 1
                continue
            try:
                arr1_metric = arr1_full if arr1_full.size <= sample_limit else a_sample
                arr2_metric = arr2_full if arr2_full.size <= sample_limit else b_sample
                arr1_metric = arr1_metric.astype(np.float32)
                arr2_metric = arr2_metric.astype(np.float32)
            except Exception:
                non_numeric += 1
                continue

            noise = arr1_metric - arr2_metric
            mse = float(SensitivityMetrics.compute_mse(arr1_metric, arr2_metric))
            nmse = float(SensitivityMetrics.compute_nmse(arr1_metric, arr2_metric))
            sqnr = float(SensitivityMetrics.compute_sqnr(arr1_metric, noise))
            stats[layer] = {"nmse": nmse, "mse": mse, "sqnr": sqnr, "shape": arr1_full.shape}

        if self.use_gpu:
            try:
                binding1.clear_binding_inputs()
                binding1.clear_binding_outputs()
                binding2.clear_binding_inputs()
                binding2.clear_binding_outputs()
            except Exception:
                pass

        if os.path.exists(t1): os.remove(t1)
        if os.path.exists(t2): os.remove(t2)

        if not stats:
            reason_parts = []
            if mismatch_shapes:
                reason_parts.append(f"{mismatch_shapes} tensors had mismatched shapes")
            if non_numeric:
                reason_parts.append(f"{non_numeric} tensors not convertible to float")
            if not reason_parts:
                reason_parts.append("no matching outputs produced")
            raise ValueError("Ran comparison but produced no stats: " + "; ".join(reason_parts))

        # Persist a small debug snapshot
        try:
            with open("/tmp/streamlit_debug_comp.txt", "w") as f:
                f.write(f"common_layers={len(common_layers)}\n")
                f.write(f"stats_keys={list(stats.keys())[:10]}\n")
        except Exception:
            pass

        return stats, outA, outB
