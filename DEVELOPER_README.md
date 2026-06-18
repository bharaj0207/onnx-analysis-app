# Quant Lab: Developer Guide & Architecture

This document provides a comprehensive, module-by-module breakdown of the **Quant Lab** application. It is designed for developers, maintainers, and researchers looking to understand the internal architecture, extend its capabilities, or debug complex interactions.

---

## 🏗️ Architectural Overview

The application is structured as a modular Streamlit web application powered by a LangGraph orchestration layer. The backend computation relies heavily on `onnx`, `onnxruntime` (with GPU support via CuPy), and `aimet-onnx` for Post-Training Quantization (PTQ).

### Key Architectural Patterns:
1. **Frontend (Streamlit):** Located in the root and `pages/` directory. Handles state management (`st.session_state`), user inputs, file uploads, and Plotly visualizations.
2. **Orchestration (LangGraph):** Located in `workflow/`. Separates the complex, multi-step analysis pipelines into directed acyclic graphs (DAGs). This prevents UI blocks during heavy computation and standardizes data flow.
3. **Core Engine:** Located in `core/`. Contains the stateless, functional logic for ONNX graph manipulation, inference execution, statistical calculations, and AIMET integration.

---

## 📂 Directory & File Breakdown

### 1. Root Application
#### `Home.py`
* **What it is:** The main entry point for the Streamlit application.
* **Why it's written:** To serve as a landing page that configures the global page layout (`st.set_page_config`) and provides navigation to the distinct functional modules via `st.switch_page`.

---

### 2. User Interface Pages (`pages/`)
#### `pages/1_🔍_ONNX_Parameter_Analysis.py`
* **What it is:** The UI for analyzing single ONNX models or comparing two ONNX models.
* **Why it's written:** To collect user parameters (target model, input list, analysis mode), invoke the corresponding LangGraph workflow (`single_model_app` or `comparison_app`), and render the resulting statistical dictionaries and Plotly histograms.
* **Key Functions/Methods:**
  * `render_weights_single()`: Renders tables and histograms for a single model's weights.
  * `render_acts_single()`: Renders activation distributions, including a sub-routine to highlight layers with high outliers/kurtosis.
  * `render_weights_comp()`: Renders comparative metrics (NMSE) and overlay histograms for two models' weights.
  * `render_acts_comp()`: Renders drift metrics (MSE, SQNR) and overlay histograms for two models' outputs.

#### `pages/2_🔬_Quant_Lab.py`
* **What it is:** The UI for the mixed-precision quantization simulator.
* **Why it's written:** To guide the user through the full dynamic-range and agentic workflow: run or reload dynamic range reports, inspect calibration/statistical evidence, review agentic recommendations, triage sensitivity queues, edit bitwidths, and execute AIMET PTQ/QDQ validation.
* **Key Functions/Methods:**
  * `_load_dynamic_range_report_for_ui(report_path)`: Rehydrates a saved `dynamic_range_report.json` plus sibling agent/queue artifacts into the same state shape produced by a fresh LangGraph run.
  * `_build_layer_rows(report, stats, encodings)`: Normalizes both old and new report schemas into a Streamlit-friendly layer table with heuristic, percentile, risk, and agentic fields.
  * `render_dag(graph_json, encodings)`: A custom HTML/JS component embedding Cytoscape.js. It visualizes the ONNX topology and color-codes nodes based on the current 8-bit/16-bit session encodings. The Streamlit data editor remains the source of truth for persisted bitwidth decisions.
  * UI tabs expose `Precision Editor & DAG`, `Dynamic Range Metrics`, `Sensitivity Queue`, `QDQ Sensitivity Results`, and `Agentic Decisions`.

---

### 3. Orchestration & Workflows (`workflow/`)
LangGraph is used to manage state across heavy computational steps.

#### `workflow/graph.py`
* **What it is:** State graphs for the ONNX Parameter Analysis module.
* **Why it's written:** To encapsulate the extraction and inference logic so the UI simply passes a `TypedDict` state and waits for the result.
* **Key Nodes:**
  * `load_and_analyze_weights()`: Extracts parameters without needing an active ORT session.
  * `analyze_activations()`: Triggers the `AnalysisPipeline` to run inference and gather activation statistics.
  * `compare_weights_node()` / `compare_outputs_node()`: Analogs for the dual-model comparison workflows.

#### `workflow/quant_graph.py`
* **What it is:** State graphs for the Quant Lab (Mixed Precision) module.
* **Why it's written:** To break the quantization process into two independent workflows: Setup (analysis) and Execution (compilation). This allows the user to pause and manually edit configurations in the UI between phases.
* **Key Workflows:**
  * `quant_setup_app`: Runs `run_phase1_analysis` to generate agent-refined bitwidth proposals and extracts the graph topology for the UI DAG.
  * `quant_exec_app`: Runs `run_aimet_quantization` to compile the QDQ model, followed immediately by `compute_sensitivity` to measure the drift against the FP32 baseline and update the agent knowledge base when phase-1 reports are available.
* **State Notes:**
  * Phase-1 state now carries `decision_report`, `agentic_decision_report`, and `report_paths` so the UI can render report downloads, calibration metadata, and sensitivity queues.
  * Runtime controls include `outlier_3sigma_thresh`, `batch_limit`, and `max_tensors_per_pass`; these are passed through to the dynamic range engine.
  * Phase-3 state carries the selected `sensitivity_mode` label so the UI can show which diagnostic handoff was used for the run.

---

### 4. Core Computational Engine (`core/`)

#### `core/onnx_utils.py`
* **What it is:** Pure functional utilities for static ONNX graph analysis and math.
* **Why it's written:** To isolate math and structural manipulation from runtime/inference logic.
* **Key Functions:**
  * `extract_weights_from_onnx(model_path)`: Uses `onnx.numpy_helper` to convert graph initializers into standard numpy dictionaries.
  * `calculate_statistics(weights)`: The core math engine. Calculates mean, std, median, 3σ/6σ outliers, sparsity, **kurtosis** (heavy tails), **bin collapse** (range compression risk), and outlier ratios.
  * `calculate_error_metrics(w1, w2)` / `calculate_global_errors(...)`: Computes MSE, Normalized MSE (NMSE), and Signal-to-Quantization-Noise Ratio (SQNR) for model comparisons.

#### `core/pipeline.py`
* **What it is:** The inference execution engine.
* **Why it's written:** To safely execute ONNX models, feed data from raw `.txt` file lists, and trace intermediate activations without encountering Out-Of-Memory (OOM) errors.
* **Key Classes & Methods:**
  * `SensitivityMetrics`: Static helpers for MSE, NMSE, and SQNR.
  * `UnifiedDataLoader`: Parses the `inp_list.txt`. It reads raw binary files (`np.fromfile`), preserves ONNX input dtypes including int64 token tensors, shapes them dynamically based on the ONNX graph's expected input dimensions, and yields batches.
  * `AnalysisPipeline`:
    * `run_activation_analysis()`: Mutates the ONNX graph to expose all hidden intermediate tensors as outputs (`onnx.helper.make_tensor_value_info`). It then runs inference batches, collecting a *sampled limit* of activations (to prevent memory crashes) and computes running statistics across batches.
    * `run_per_layer_output_comparison()`: Modifies two distinct models to expose their common internal layers, runs them simultaneously on the same inputs, and calculates layer-wise drift.

#### `core/dynamic_range.py`
* **What it is:** The phase-1 dynamic range analysis engine and report contract.
* **Why it's written:** To keep calibration preparation, activation distribution metrics, bitwidth recommendations, and downstream JSON/CSV artifacts callable from tests, agents, workflows, and the Streamlit UI.
* **Key Functions:**
  * `prepare_calibration_data()`: Generates deterministic raw calibration tensors from ONNX input metadata and accepts explicit shape/range overrides for symbolic or dynamic inputs.
  * `run_dynamic_range_pipeline()`: Exposes inferred numeric activations across arbitrary runnable ONNX graphs, executes calibration batches, computes kurtosis, 3-sigma/6-sigma outlier ratios, IQR-to-range ratios, standard deviation, and percentile checkpoints, then invokes the agentic decision framework for final 8-bit/16-bit recommendations.
  * `write_dynamic_range_reports()`: Writes `dynamic_range_report.json`, `agentic_decision_report.json`, `bitwidth_decisions.csv`, and `sensitivity_queue.json` for agent review and sensitivity-analysis handoff.
* **Report Contract:**
  * `metadata`: model path, input list path, generation time, analysis type, and supported precision decisions.
  * `thresholds`: kurtosis, IQR-to-range, 3-sigma outlier, and 6-sigma outlier cutoffs.
  * `calibration`: optional manifest with resolved input shapes, dtypes, sample count, seed, and raw-data location.
  * `layers`: one row per analyzed tensor with bitwidth, reason codes, risk score, priority, metrics, percentiles, and optional `agentic_recommendation`.
  * `agent_interaction_payload`: compact payload for agent review.
  * `sensitivity_analysis_queue`: high/medium priority layer handoff for one-shot, cumulative, individual, or binary sensitivity workflows.

#### `core/agentic_decision.py`
* **What it is:** A deterministic hybrid agent for report-driven quantization decisions.
* **Why it's written:** To implement the dissertation's agentic decision framework without making core experiments depend on an external LLM service. It can later be wrapped by an LLM planner because the inputs and outputs are explicit JSON contracts.
* **Key Classes & Functions:**
  * `AgenticQuantizationDecisionAgent`: Combines statistical risk, graph role tags, optional sensitivity metrics, and past outcomes to recommend `INT8/FP8` or `FP16/BF16`.
  * `QuantizationKnowledgeBase`: Maintains a local JSON memory of prior decision patterns and QDQ sensitivity outcomes.
  * `run_agentic_decision_framework()`: Convenience entry point used by dynamic-range analysis and post-QDQ sensitivity validation.
  * `apply_agentic_decisions()`: Updates AIMET-style encodings and per-layer stats with final agent recommendations.
* **Decision Inputs:** statistical risk, graph role tags, optional QDQ sensitivity metrics, and knowledge-base patterns from prior outcomes.
* **Decision Outputs:** final bitwidth, precision label, action, priority, confidence, risk score, rationale, evidence list, graph context, and experience signature.

#### `core/quant_utils.py`
* **What it is:** The bridge to AIMET (AI Model Efficiency Toolkit) and heuristic quantization logic.
* **Why it's written:** To abstract away the complex AIMET API and provide automated, data-driven suggestions for mixed-precision quantization.
* **Key Classes & Methods:**
  * `_ort_to_tensor(ort_val)`: A critical memory bridge. It zero-copy maps ORT GPU tensors directly to CuPy arrays using DLPack/MemoryPointers to avoid CPU-GPU transfer bottlenecks.
  * `QuantUtils.run_dynamic_range_pipeline()`: Compatibility facade for the dynamic range engine, returning stats, AIMET-style encodings, decision reports, and report paths.
  * `QuantUtils._enforce_concat_consistency()`: Graph surgery helper. Ensures that all inputs feeding into a `Concat` node, and its output, share the exact same bitwidth to prevent runtime crashing in target compilers.
  * `QuantUtils.run_aimet_quantization()`: Phase 2 execution. Instantiates an AIMET `QuantizationSimModel`, overrides specific layers with the user's 8/16-bit configurations, computes quantization encodings, and exports a QDQ (Quantize-Dequantize) ONNX model.
  * `extract_graph_json()`: Parses the ONNX protobuf into a lightweight JSON representation of Nodes and Edges for the Cytoscape frontend DAG.

#### `core/log_utils.py`
* **What it is:** A utility for capturing standard output (`stdout`/`stderr`).
* **Why it's written:** Streamlit natively swallows terminal `print()` statements. This context manager (`st_stdout_redirect`) captures terminal output from libraries like ONNXRuntime and AIMET and pipes it into a Streamlit text/code block in real-time.

---

## 🛠️ Performance Considerations & Technical Debt

* **Memory Management:** The application aggressively limits collected tensor sizes (`sample_limit = 50000` in `pipeline.py`) when building histograms. Changing this limit will exponentially increase RAM/VRAM usage during large model analysis.
* **Zero-Copy Transfers:** The system checks for `cupy` and relies on `io_binding()` in ONNXRuntime. If GPU tensors are brought back to the CPU via standard `.numpy()`, performance will degrade severely. Always maintain the `_ort_to_tensor` DLPack bridge.
* **AIMET Dependency:** The `quant_utils.py` fails gracefully if AIMET is missing, but core quantization features will be disabled. AIMET often requires strict Python versioning and specific PyTorch/CUDA index wheels.
