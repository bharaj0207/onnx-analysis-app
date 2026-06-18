# Quant Lab: ONNX Analysis and Mixed-Precision Quantization Workbench

Quant Lab is a Streamlit application for inspecting ONNX models, comparing model variants, and prototyping mixed-precision quantization decisions before committing to a QDQ export. It is built for model optimization workflows where engineers need to understand weight distributions, activation ranges, outliers, layer drift, and post-training quantization sensitivity.

The app has two primary tools:

- ONNX Parameter Analysis: single-model statistics and two-model comparison for weights and activations.
- Quant Lab: dynamic range analysis, editable 8-bit/16-bit layer assignments, topology visualization, AIMET PTQ execution, and QDQ sensitivity reporting.
- Quant Lab now surfaces the full dynamic-range and agentic pipeline in the UI, including report loading, calibration provenance, percentile checkpoints, sensitivity queues, and post-QDQ agent feedback.

For implementation-level details, see [DEVELOPER_README.md](DEVELOPER_README.md).

## Table of Contents

- [Why This Exists](#why-this-exists)
- [Core Capabilities](#core-capabilities)
- [Application Structure](#application-structure)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Docker Usage](#docker-usage)
- [Input Data Format](#input-data-format)
- [Using ONNX Parameter Analysis](#using-onnx-parameter-analysis)
- [Using Quant Lab](#using-quant-lab)
- [Metrics Reference](#metrics-reference)
- [Generated Files](#generated-files)
- [Troubleshooting](#troubleshooting)
- [Development Workflow](#development-workflow)

## Why This Exists

ONNX quantization is rarely solved by a single global bitwidth. Some layers tolerate INT8 well, while others have heavy-tailed activations, collapsed dynamic range, or visible output drift after quantization. Quant Lab gives engineers an interactive workflow for finding those sensitive layers, reviewing the topology, applying manual overrides, and validating the result with measurable sensitivity metrics.

Typical use cases include:

- Inspecting weight distributions before quantization.
- Capturing intermediate activation statistics from calibration inputs.
- Comparing FP32 and quantized ONNX variants layer by layer.
- Finding layers that should remain at higher precision.
- Exporting an AIMET-generated QDQ ONNX model.
- Explaining quantization decisions with repeatable statistics.

## Core Capabilities

### Single ONNX Analysis

- Extracts ONNX initializers and computes per-layer weight statistics.
- Optionally runs inference and exposes intermediate tensors for activation statistics.
- Renders interactive Plotly histograms with sigma markers.
- Shows sparsity, kurtosis, outlier ratio, and bin-collapse indicators.
- Supports uploaded ONNX files or absolute model paths.

### Two-Model Comparison

- Compares common weight tensors between two ONNX models.
- Computes per-layer MSE, NMSE, and SQNR where tensor shapes match.
- Runs both models on the same input sample and compares common intermediate outputs.
- Helps quantify FP32 versus INT8, FP32 versus QDQ, or candidate model regressions.

### Mixed-Precision Quant Lab

- Runs dynamic range analysis on model activations.
- Proposes INT8 or INT16 per tensor using configurable thresholds.
- Refines the first-pass proposal with an agentic decision framework that combines statistics, graph role tags, sensitivity feedback, and a local knowledge base of prior outcomes.
- Prepares deterministic raw calibration data from ONNX input metadata for dry-run validation, with explicit overrides for symbolic or dynamic input dimensions.
- Emits JSON/CSV decision reports for downstream agent review and sensitivity analysis.
- Loads existing `dynamic_range_report.json` artifacts back into the UI for review without rerunning the model.
- Shows calibration provenance, thresholds, layer percentiles, risk charts, report downloads, and the sensitivity-analysis queue.
- Provides sensitivity handoff views for one-shot layerwise, cumulative layerwise, individual layerwise, and binary subgraph isolation workflows.
- Enforces consistency for Concat-related tensor bitwidths.
- Displays a Cytoscape topology DAG with precision status.
- Lets users edit bitwidth assignments in a Streamlit data editor.
- Executes AIMET post-training quantization and exports a QDQ model.
- Measures FP32 versus QDQ sensitivity after export.

## Application Structure

```text
.
|-- Home.py
|-- pages/
|   |-- 1_*_ONNX_Parameter_Analysis.py
|   `-- 2_*_Quant_Lab.py
|-- core/
|   |-- agentic_decision.py
|   |-- dynamic_range.py
|   |-- log_utils.py
|   |-- onnx_utils.py
|   |-- pipeline.py
|   `-- quant_utils.py
|-- workflow/
|   |-- graph.py
|   `-- quant_graph.py
|-- requirements.txt
|-- Dockerfile
|-- DEVELOPER_README.md
|-- additional_instructions.md
|-- tests/
`-- README.md
```

Key modules:

- `Home.py`: Streamlit landing page and navigation.
- `pages/1_*_ONNX_Parameter_Analysis.py`: UI for single-model and comparison analysis.
- `pages/2_*_Quant_Lab.py`: UI for mixed-precision analysis, editing, DAG review, PTQ execution, and sensitivity results.
- `workflow/graph.py`: LangGraph workflows for single-model analysis and two-model comparison.
- `workflow/quant_graph.py`: LangGraph workflows for Quant Lab setup and execution.
- `core/dynamic_range.py`: Calibration data preparation, per-layer activation statistics, bitwidth decisions, and downstream report generation.
- `core/agentic_decision.py`: Hybrid agentic precision recommender that turns reports into final 8-bit/16-bit decisions with rationale, confidence, review priority, and experience-memory updates.
- `core/pipeline.py`: ONNX Runtime execution, raw input loading, activation tracing, and output comparison.
- `core/onnx_utils.py`: ONNX weight extraction and statistical/error metric helpers.
- `core/quant_utils.py`: AIMET integration, dynamic range heuristics, graph JSON extraction, and QDQ sensitivity.
- `core/log_utils.py`: Streamlit stdout/stderr redirection for live runtime logs.

## Requirements

Recommended runtime:

- Python 3.10
- Streamlit
- ONNX
- ONNX Runtime or ONNX Runtime GPU
- NumPy 1.x
- pandas
- Plotly
- LangGraph
- AIMET ONNX for Quant Lab PTQ export
- CuPy and CUDA for GPU acceleration

The checked-in `requirements.txt` contains the lightweight application dependencies. Because ONNX Runtime and AIMET installations are environment-specific, choose the correct runtime packages for your machine:

```bash
# CPU inference path
pip install onnxruntime

# GPU inference path, version should match your CUDA environment
pip install onnxruntime-gpu cupy-cuda12x
```

For AIMET, follow your platform's AIMET installation process. The Dockerfile provides a CUDA-oriented baseline that installs `aimet-onnx`, `onnxruntime-gpu`, CuPy, and PyTorch.

## Quick Start

Create and activate a Python environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install onnxruntime
```

Run the app:

```bash
streamlit run Home.py
```

Open the URL printed by Streamlit, usually:

```text
http://localhost:8501
```

For GPU or AIMET workflows, install the GPU/AIMET packages before launching the app.

## Docker Usage

The Dockerfile targets CUDA 12.4 with cuDNN on Ubuntu 22.04.

Build:

```bash
docker build -t quant-lab .
```

Run with GPU access:

```bash
docker run --rm --gpus all -p 8501:8501 \
  -v /path/to/models:/models \
  -v /path/to/data:/data \
  quant-lab
```

Then open:

```text
http://localhost:8501
```

When using path-based inputs inside Docker, use container paths such as `/models/model.onnx` and `/data/inp_list.txt`.

## Input Data Format

Activation analysis and Quant Lab require a raw input list text file.

Each non-empty line represents one inference sample. For a single-input model, each line contains one raw tensor file path:

```text
/data/sample_000.raw
/data/sample_001.raw
/data/sample_002.raw
```

For multi-input models, each line contains one path per model input in ONNX input order:

```text
/data/sample_000_input0.raw /data/sample_000_input1.raw
/data/sample_001_input0.raw /data/sample_001_input1.raw
```

The loader reads binary files with `numpy.fromfile`, preserves ONNX Runtime input dtypes, infers expected shapes from model metadata or calibration manifests, and reshapes the data to the model input shape. It has special handling for raw Y/UV image naming patterns that need NHWC-to-NCHW conversion.

Important input rules:

- File paths must be visible from the machine or container running Streamlit.
- Each line must include enough paths for all model inputs.
- Raw binary sizes should match the model input shape and dtype.
- Activation and comparison runs skip invalid lines and fail if no valid batch can be produced.

## Using ONNX Parameter Analysis

Start from the home page and select `Launch Analysis`.

### Single Model

1. Select `Single ONNX Analysis`.
2. Select `Weights`, `Activations`, or `Combined`.
3. Upload an ONNX file or enter an absolute ONNX path.
4. For activation or combined analysis, provide the raw input list path.
5. Adjust histogram bins if needed.
6. Click `Run Analysis`.

Results include:

- Weight histogram and statistics for the selected initializer.
- Activation statistics across exposed intermediate tensors.
- Proposed bitwidth hints based on activation distribution heuristics.
- Layer filters for easier navigation in large graphs.

### Model Comparison

1. Select `Comparison Between 2 ONNX`.
2. Select `Weights`, `Activations`, or `Combined`.
3. Provide Model A and Model B by upload or absolute path.
4. For activation/output comparison, provide the raw input list path.
5. Click `Run Analysis`.

Results include:

- Common-layer weight comparison.
- Global layer error tables.
- Output drift metrics for common intermediate tensors.
- Overlay histograms for selected tensors.

## Using Quant Lab

Start from the home page and select `Launch Quant Lab`.

### Phase 1: Dynamic Range Analysis

1. Upload an ONNX file or enter an absolute ONNX path.
2. Provide the raw input list path.
3. Tune the thresholds if needed:
   - `Kurtosis Ratio`
   - `Bin Collapse Threshold`
   - `Outlier Ratio`
   - `3-Sigma Outlier Ratio`
4. Open `Runtime Controls` to adjust calibration batch count or tensors exposed per pass when debugging large graphs.
5. Click `1. Run Dynamic Range Analysis`.

The app runs calibration batches, computes activation statistics, applies the agentic decision framework, extracts graph topology, and stores the initial encodings in Streamlit session state.
It also writes downstream-ready reports beside the model under `dynamic_range_reports/`.

To review a previously generated run, use `Load Existing Reports` in the sidebar and point it at a `dynamic_range_report.json`, such as:

```text
artifacts/resnet50_dynamic_range/reports/dynamic_range_report.json
```

The UI reconstructs the layer table, report paths, agentic decision panel, and topology DAG when the report references a model path that exists on the current machine.

### Phase 2: Review and Override

Use the `Precision Editor & DAG` tab.

- Edit the `Bitwidth` column to choose 8 or 16.
- Review the heuristic reason plus the agent risk, confidence, action, and rationale for each layer.
- Inspect the topology DAG for graph context.
- The table is the source of truth for the AIMET execution path.

Use the `Dynamic Range Metrics` tab to inspect:

- Summary counts for INT8/FP8, FP16/BF16, high-priority layers, agent promotions, and queued sensitivity layers.
- Thresholds used for kurtosis, IQR-to-range, 3-sigma outliers, and 6-sigma outliers.
- Calibration input metadata, including resolved dynamic dimensions and input dtypes.
- Per-layer standard deviation, min/max range, kurtosis, outlier ratios, IQR-to-range ratio, and percentile checkpoints.
- Filtered tables and charts for quickly finding high-risk tensors.

Use the `Sensitivity Queue` tab to inspect the handoff queue generated by the dynamic range and agentic analysis. The UI exposes the dissertation diagnostic modes:

- `One-shot layerwise snooping`: rapid first-pass drift triage.
- `Cumulative layerwise snooping`: sequential isolation with preceding layers protected.
- `Individual layerwise snooping`: focused validation of one high-risk tensor.
- `Binary subgraph isolation`: queue splitting for divide-and-conquer error localization.

Use the `Agentic Decisions` tab to inspect the full review queue and every agent recommendation. The agent is deterministic by default, so results are reproducible without an external LLM key while still preserving the same report-driven reasoning structure needed for future LLM integration.

### Phase 3: AIMET PTQ and Sensitivity

1. Select the desired sensitivity diagnostic mode in the sidebar.
2. Click `2. Execute AIMET PTQ -> QDQ`.
3. Quant Lab applies the approved encodings to AIMET.
4. AIMET computes encodings and exports a QDQ model.
5. The app compares FP32 and QDQ outputs.
6. Review results in `QDQ Sensitivity Results`.
7. Revisit `Agentic Decisions` to see the post-QDQ validation report when sensitivity metrics are available.

The QDQ model is written next to the source model under:

```text
quantized_output/qdq_model.onnx
```

## Metrics Reference

### Distribution Metrics

- `mean`: Average tensor value.
- `std`: Standard deviation.
- `min` / `max`: Tensor value range.
- `median`: Middle value of the flattened tensor.
- `sparsity`: Percentage of values close to zero.
- `kurtosis`: Excess kurtosis. High values indicate heavy-tailed distributions.
- `outlier_3sigma_ratio`: Fraction of values outside three standard deviations from the mean.
- `outlier_6sigma_ratio`: Fraction of values outside six standard deviations from the mean.
- `iqr_to_range_ratio` / `bin_collapse`: Interquartile range divided by full value range. Very small values suggest that most values are compressed into a narrow part of the range.
- `percentiles`: P0.1, P1, P5, P25, P50, P75, P95, P99, and P99.9 distribution checkpoints.
- `proposed_bw`: Recommended activation bitwidth, either 8 or 16.
- `sensitivity_priority`: Low, medium, or high priority hint for sensitivity validation.
- `agentic_recommended_bw`: Final bitwidth after the agentic framework combines statistical, graph-aware, empirical, and experience-memory evidence.
- `agentic_risk_score`: Composite risk score used to prioritize higher-precision candidates.
- `agentic_confidence`: Confidence score for the recommendation.

### Error Metrics

- `MSE`: Mean squared error between reference and candidate tensors.
- `NMSE`: MSE normalized by reference signal power.
- `SQNR`: Signal-to-quantization-noise ratio in decibels. Higher is better.

## Generated Files

The app may create temporary or generated artifacts during analysis:

- `*.temp_exposed.onnx`
- `*.compare.temp.onnx`
- `*_exposed.onnx`
- `temp_quant_phase1.onnx`
- `quantized_output/qdq_model.onnx`
- `dynamic_range_reports/dynamic_range_report.json`
- `dynamic_range_reports/agentic_decision_report.json`
- `dynamic_range_reports/agentic_sensitivity_decision_report.json`
- `dynamic_range_reports/agentic_decision_kb.json`
- `dynamic_range_reports/bitwidth_decisions.csv`
- `dynamic_range_reports/sensitivity_queue.json`
- Streamlit and Python cache directories

Large local model/data outputs such as `.onnx`, `.raw`, and `inp_list.txt` are ignored by Git through the project `.gitignore`. JSON/CSV reports can be checked in intentionally as lightweight examples or regression artifacts.

## Troubleshooting

### `ModuleNotFoundError: onnxruntime`

Install the appropriate ONNX Runtime package:

```bash
pip install onnxruntime
```

or for GPU:

```bash
pip install onnxruntime-gpu
```

### Quant Lab says AIMET is missing

Install `aimet-onnx` in an environment compatible with your Python, CUDA, PyTorch, and ONNX Runtime versions. Without AIMET, analysis and comparison can still work, but PTQ/QDQ export is disabled.

### Activation analysis produces no batches

Check that:

- The input list file exists.
- Each line contains one file path per model input.
- The raw files exist from the Streamlit process or Docker container.
- Raw file sizes match the ONNX input shape and dtype.
- The model used for the input metadata matches the data.

### Weight-only analysis fails on unsupported custom ops

Weight analysis is designed to avoid building an ONNX Runtime session. If it fails, confirm that the ONNX graph contains initializers and that any external tensor data files are available.

### GPU is not used

The app uses GPU only when CuPy is installed and `CUDAExecutionProvider` is available from ONNX Runtime. Confirm with:

```bash
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

### Large models run out of memory

Activation plotting samples tensor values to keep histograms manageable, but exposing many intermediate tensors can still consume memory. Reduce calibration data size, use a GPU-enabled environment, or run focused comparisons when possible.

## Development Workflow

Install development dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install onnxruntime
```

Run the app locally:

```bash
streamlit run Home.py
```

Check repository state:

```bash
git status --short
```

Recommended commit style:

```text
<type>: <short imperative summary>

Detailed body explaining why the change exists, what changed, and any validation performed.
```

Examples:

```text
docs: add project readme
chore: initialize repository metadata
feat: add activation comparison workflow
fix: handle missing input batches
```

## Current Limitations

- Quant Lab PTQ depends on AIMET and a compatible CUDA/Python stack.
- Persist precision decisions through the Streamlit table before executing PTQ; the DAG reflects the current table/session encodings.
- Raw input loading assumes binary tensors compatible with ONNX input metadata.
- Very large graphs can be expensive to expose fully for activation tracing.

## License

No license file is currently included. Add one before distributing this project outside the owning organization.
