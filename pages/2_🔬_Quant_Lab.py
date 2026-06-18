import streamlit as st
import tempfile
import os
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from workflow.quant_graph import quant_setup_app, quant_exec_app
from core.quant_utils import extract_graph_json

st.set_page_config(page_title="Quant Lab", layout="wide")
st.title("🔬 Quant Lab (Mixed Precision)")

if "ql_phase1_res" not in st.session_state:
    st.session_state.ql_phase1_res = None
if "ql_active_enc" not in st.session_state:
    st.session_state.ql_active_enc = None
if "ql_phase3_res" not in st.session_state:
    st.session_state.ql_phase3_res = None
if "ql_loaded_report_path" not in st.session_state:
    st.session_state.ql_loaded_report_path = ""
if "ql_sensitivity_mode" not in st.session_state:
    st.session_state.ql_sensitivity_mode = "One-shot layerwise snooping"


def _safe_float(value, default=0.0):
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except Exception:
        pass
    return default


def _round(value, digits=4):
    return round(_safe_float(value), digits)


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _report_paths_from_dynamic_report(report_path):
    report_dir = os.path.dirname(os.path.abspath(report_path))
    candidates = {
        "dynamic_range_report": os.path.abspath(report_path),
        "bitwidth_decisions": os.path.join(report_dir, "bitwidth_decisions.csv"),
        "sensitivity_queue": os.path.join(report_dir, "sensitivity_queue.json"),
        "agentic_decision_report": os.path.join(report_dir, "agentic_decision_report.json"),
        "agentic_sensitivity_decision_report": os.path.join(report_dir, "agentic_sensitivity_decision_report.json"),
    }
    return {name: path for name, path in candidates.items() if os.path.exists(path)}


def _stats_from_report(report):
    stats = {}
    encodings = {}
    for layer in report.get("layers", []):
        name = layer.get("tensor_name")
        if not name:
            continue
        metrics = dict(layer.get("metrics", {}) or {})
        agentic = layer.get("agentic_recommendation", {}) or {}
        bitwidth = int(layer.get("bitwidth", agentic.get("bitwidth", 8)) or 8)
        stats[name] = {
            **metrics,
            "proposed_bw": bitwidth,
            "recommended_precision": layer.get("precision_candidate", "INT8/FP8" if bitwidth == 8 else "FP16/BF16"),
            "reason": layer.get("reason", "Safe"),
            "decision_reason_codes": layer.get("decision_reason_codes", []),
            "decision_score": layer.get("decision_score", 0.0),
            "sensitivity_priority": agentic.get("priority", layer.get("sensitivity_priority", "low")),
            "agent_review_required": layer.get("agent_review_required", False),
            "agentic_recommended_bw": agentic.get("bitwidth", bitwidth),
            "agentic_precision": agentic.get("precision"),
            "agentic_confidence": agentic.get("confidence"),
            "agentic_risk_score": agentic.get("risk_score"),
            "agentic_action": agentic.get("action", "keep"),
            "agentic_rationale": agentic.get("rationale"),
            "agentic_evidence": agentic.get("evidence", []),
        }
        encodings[name] = [{"bitwidth": bitwidth, "dtype": "int"}]
    return stats, encodings


def _load_dynamic_range_report_for_ui(report_path):
    report = _load_json(report_path)
    stats, encodings = _stats_from_report(report)
    report_paths = _report_paths_from_dynamic_report(report_path)
    agentic_report = report.get("agentic_decision_framework", {})
    agent_path = report_paths.get("agentic_decision_report")
    if not agentic_report and agent_path:
        agentic_report = _load_json(agent_path)

    model_path = report.get("metadata", {}).get("model_path", "")
    graph_json = {"nodes": [], "edges": []}
    if model_path and os.path.exists(model_path):
        graph_json = extract_graph_json(model_path)

    return {
        "phase1_stats": stats,
        "encodings": encodings,
        "graph_json": graph_json,
        "decision_report": report,
        "agentic_decision_report": agentic_report,
        "report_paths": report_paths,
    }


def _get_dynamic_range_report(result):
    report = result.get("decision_report", {}) if result else {}
    if report:
        return report
    report_path = (result.get("report_paths", {}) if result else {}).get("dynamic_range_report")
    if report_path and os.path.exists(report_path):
        return _load_json(report_path)
    return {}


def _download_button(label, path, key):
    if not path or not os.path.exists(path):
        return
    with open(path, "rb") as f:
        data = f.read()
    st.download_button(
        label,
        data=data,
        file_name=os.path.basename(path),
        mime="application/json" if path.endswith(".json") else "text/csv",
        key=key,
        use_container_width=True,
    )


def _build_layer_rows(report, stats, encodings):
    report_layers = {layer.get("tensor_name"): layer for layer in report.get("layers", []) if layer.get("tensor_name")}
    names = list(report_layers.keys()) or list(stats.keys())
    rows = []
    for name in names:
        stat = stats.get(name, {})
        layer = report_layers.get(name, {})
        metrics = layer.get("metrics", {}) or stat
        percentiles = metrics.get("percentiles", {}) or stat.get("percentiles", {}) or {}
        enc_list = encodings.get(name, [{}])
        bitwidth = int(enc_list[0].get("bitwidth", layer.get("bitwidth", stat.get("proposed_bw", 8))) if enc_list else 8)
        agentic = layer.get("agentic_recommendation", {}) or {}
        rows.append({
            "Layer": name,
            "Bitwidth": bitwidth,
            "Precision": "INT8/FP8" if bitwidth == 8 else "FP16/BF16",
            "Priority": agentic.get("priority", stat.get("sensitivity_priority", layer.get("sensitivity_priority", "low"))),
            "Reason": layer.get("reason", stat.get("reason", "Safe")),
            "Decision Score": _round(layer.get("decision_score", stat.get("decision_score", 0.0)), 6),
            "Agent BW": int(agentic.get("bitwidth", stat.get("agentic_recommended_bw", bitwidth)) or bitwidth),
            "Agent Risk": _round(agentic.get("risk_score", stat.get("agentic_risk_score", 0.0)), 6),
            "Confidence": agentic.get("confidence", stat.get("agentic_confidence")),
            "Agent Action": agentic.get("action", stat.get("agentic_action", "keep")),
            "Std": _round(metrics.get("std", stat.get("std")), 6),
            "Min": _round(metrics.get("min", stat.get("min")), 6),
            "Max": _round(metrics.get("max", stat.get("max")), 6),
            "Kurtosis": _round(metrics.get("kurtosis", stat.get("kurtosis", stat.get("kurt"))), 6),
            "3-Sigma %": _round(_safe_float(metrics.get("outlier_3sigma_ratio", stat.get("outlier_3sigma_ratio"))) * 100.0, 6),
            "6-Sigma %": _round(_safe_float(metrics.get("outlier_6sigma_ratio", stat.get("outlier_6sigma_ratio", stat.get("outlier")))) * 100.0, 6),
            "IQR/Range": _round(metrics.get("iqr_to_range_ratio", stat.get("iqr_to_range_ratio", stat.get("bin_collapse"))), 6),
            "P1": _round(percentiles.get("p1_0"), 6),
            "P50": _round(percentiles.get("p50_0"), 6),
            "P99": _round(percentiles.get("p99_0"), 6),
            "P99.9": _round(percentiles.get("p99_9"), 6),
            "Agent Rationale": agentic.get("rationale", stat.get("agentic_rationale", "")),
        })
    return rows

# Custom DAG HTML Component wrapper
def render_dag(graph_json, encodings):
    """Embeds the Javascript visualizer using Streamlit HTML component"""
    
    # We serialize the data so the Javascript context can read it
    graph_str = json.dumps(graph_json)
    enc_str = json.dumps(encodings)
    
    html_code = f"""
    <!DOCTYPE html>
    <html lang="en" class="dark">
    <head>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.26.0/cytoscape.min.js"></script>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/dagre/0.8.5/dagre.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/cytoscape-dagre@2.5.0/cytoscape-dagre.min.js"></script>
        <style>
            body {{ font-family: 'Inter', sans-serif; background: #030712; color: #f3f4f6; margin: 0; padding: 0; overflow: hidden; height: 100vh; width: 100vw; }}
            #cy {{ width: 100%; height: 100%; position: absolute; left: 0; top: 0; }}
            .legend-box {{ position: absolute; top: 1rem; right: 1rem; background: rgba(31,41,55,0.9); padding: 1rem; border-radius: 0.5rem; border: 1px solid #374151; font-size: 10px; color: #d1d5db; z-index: 10; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5); }}
            .legend-box p {{ margin: 0; margin-top: 6px; font-size: 9px; opacity: 0.8; font-style: italic; }}
        </style>
    </head>
    <body>
        <div id="cy"></div>
        <div class="legend-box">
            <div style="font-weight: bold; margin-bottom: 8px; text-transform: uppercase;">Quant Status</div>
            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
                <span style="width: 10px; height: 10px; border-radius: 50%; background: #22c55e;"></span> INT8
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="width: 10px; height: 10px; border-radius: 50%; background: #ef4444;"></span> INT16
            </div>
            <p>Edit the table to update AIMET bitwidths</p>
        </div>
        <script>

            const graphData = {graph_str};
            const encodings = {enc_str};
            
            const getColor = (type) => {{
                const t = (type || '').toLowerCase();
                if (t.includes('conv')) return '#4f46e5'; 
                if (t.includes('relu') || t.includes('act')) return '#ea580c'; 
                if (t.includes('pool')) return '#0891b2'; 
                if (t.includes('concat') || t.includes('add')) return '#475569'; 
                if (t.includes('input') || t.includes('output')) return '#1f2937'; 
                return '#4b5563'; 
            }};

            const getStatusColor = (nodeId) => {{
                const node = graphData.nodes.find(n => n.id === nodeId);
                if (!node || !node.outputs) return '#6b7280'; 
                const tensor = node.outputs[0];
                const encList = encodings[tensor];
                const enc = (encList && encList.length > 0) ? encList[0] : null;
                
                if (!enc) return '#22c55e'; // Green if not active
                if (enc.bitwidth === 16) return '#ef4444'; // Red 16-bit
                return '#22c55e'; // Green 8-bit
            }};

            const elements = [];
            
            if (graphData && graphData.nodes) {{
                graphData.nodes.forEach(n => {{
                    elements.push({{
                        data: {{ 
                            id: n.id, 
                            label: n.id.length > 22 ? n.id.slice(0,20)+'...' : n.id,
                            type: n.type,
                            bgColor: getColor(n.type),
                            statusColor: getStatusColor(n.id)
                        }}
                    }});
                }});
            }}
            
            if (graphData && graphData.edges) {{
                graphData.edges.forEach((e, i) => {{
                    elements.push({{
                        data: {{ id: 'e'+i, source: e.source, target: e.target }}
                    }});
                }});
            }}

            const cy = cytoscape({{
                container: document.getElementById('cy'),
                elements: elements,
                style: [
                    {{
                        selector: 'node',
                        style: {{
                            'shape': 'round-rectangle',
                            'background-color': 'data(bgColor)',
                            'label': 'data(label)',
                            'color': '#fff',
                            'text-valign': 'center',
                            'text-halign': 'center',
                            'font-size': '10px',
                            'width': '180px',
                            'height': '40px',
                            'border-width': '2px',
                            'border-color': 'data(statusColor)'
                        }}
                    }},
                    {{
                        selector: 'edge',
                        style: {{
                            'width': 2,
                            'line-color': '#4b5563',
                            'target-arrow-color': '#4b5563',
                            'target-arrow-shape': 'triangle',
                            'curve-style': 'bezier',
                            'arrow-scale': 1.2
                        }}
                    }}
                ],
                layout: {{
                    name: 'dagre',
                    rankDir: 'TB',
                    nodeSep: 50,
                    rankSep: 80,
                    animate: true
                }}
            }});
            
        </script>
    </body>
    </html>
    """
    import streamlit.components.v1 as components
    return components.html(html_code, height=600, scrolling=False)


with st.sidebar:
    st.header("Upload Data")
    input_method = st.radio("Choose Input Method", ["Upload File", "Enter File Path"])
    
    model_file = None
    model_path_input = ""
    if input_method == "Upload File":
        model_file = st.file_uploader("Upload ONNX Model", type=["onnx"])
    else:
        model_path_input = st.text_input("ONNX Model File Path")

    input_list_path = st.text_input("Raw Input List (.txt) Paths", "/home/bkavuri@vnet.valeo.com/data/qnn_data_from_apn/inp_list.txt")

    st.divider()
    st.header("Load Existing Reports")
    report_path_input = st.text_input(
        "Dynamic Range Report JSON",
        value=st.session_state.ql_loaded_report_path,
        placeholder="artifacts/resnet50_dynamic_range/reports/dynamic_range_report.json",
    )
    if st.button("Load Dynamic Range Report", use_container_width=True):
        if not report_path_input or not os.path.exists(report_path_input):
            st.error("Provide a valid dynamic_range_report.json path.")
        else:
            try:
                loaded = _load_dynamic_range_report_for_ui(report_path_input)
                st.session_state.ql_phase1_res = loaded
                st.session_state.ql_active_enc = loaded.get("encodings", {})
                report = loaded.get("decision_report", {})
                st.session_state.ql_model_path = report.get("metadata", {}).get("model_path", "")
                st.session_state.ql_input_list = report.get("metadata", {}).get("input_list_path", "")
                st.session_state.ql_phase3_res = None
                st.session_state.ql_loaded_report_path = report_path_input
                st.success("Loaded dynamic range report.")
            except Exception as exc:
                st.error(f"Could not load report: {exc}")
    
    st.divider()
    st.header("Quantization Thresholds")
    kurt_thresh = st.slider("Kurtosis Ratio", 5.0, 50.0, 20.0, 1.0, help="If the layer's activation kurtosis exceeds this value, it's flagged for 16-bit to preserve heavy-tailed distributions.")
    bin_collapse_thresh = st.slider("Bin Collapse Threshold", 0.001, 0.05, 0.015, 0.001, help="If the interquartile range normalized by the total range drops below this, the layer is prone to collapse and marked for 16-bit.")
    outlier_thresh = st.slider("Outlier Ratio", 0.001, 0.05, 0.005, 0.001, help="If the fraction of 6sigma outliers exceeds this ratio, the layer is flagged for 16-bit.")
    outlier_3sigma_thresh = st.slider("3-Sigma Outlier Ratio", 0.001, 0.10, 0.020, 0.001, help="If the fraction of 3sigma outliers exceeds this ratio, the layer receives additional risk in dynamic range and agentic scoring.")

    with st.expander("Runtime Controls"):
        batch_limit = st.number_input("Calibration Batch Limit", min_value=1, max_value=100, value=5, step=1)
        max_tensors_per_pass = st.number_input("Tensors Exposed Per Pass", min_value=8, max_value=512, value=64, step=8)

    st.divider()
    st.header("Sensitivity Validation")
    st.session_state.ql_sensitivity_mode = st.selectbox(
        "Diagnostic Mode",
        [
            "One-shot layerwise snooping",
            "Cumulative layerwise snooping",
            "Individual layerwise snooping",
            "Binary subgraph isolation",
        ],
        index=[
            "One-shot layerwise snooping",
            "Cumulative layerwise snooping",
            "Individual layerwise snooping",
            "Binary subgraph isolation",
        ].index(st.session_state.ql_sensitivity_mode),
    )
    
    st.divider()

    if (model_file or (model_path_input and os.path.exists(model_path_input))) and input_list_path:
        if st.button("1. Run Dynamic Range Analysis", type="primary", use_container_width=True):
            with st.spinner("Analyzing model layers to find Quantization bottlenecks..."):
                if input_method == "Upload File" and model_file:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".onnx") as tmp_m:
                        tmp_m.write(model_file.getvalue())
                        model_path = tmp_m.name
                else:
                    model_path = model_path_input
                
                initial_state = {
                    "model_path": model_path, 
                    "input_list": input_list_path,
                    "kurt_thresh": float(kurt_thresh),
                    "bin_collapse_thresh": float(bin_collapse_thresh),
                    "outlier_thresh": float(outlier_thresh),
                    "outlier_3sigma_thresh": float(outlier_3sigma_thresh),
                    "batch_limit": int(batch_limit),
                    "max_tensors_per_pass": int(max_tensors_per_pass),
                }
                result = quant_setup_app.invoke(initial_state)
                
                if result.get("error"): st.error(result["error"])
                else:
                    st.session_state.ql_phase1_res = result
                    st.session_state.ql_active_enc = result.get("encodings", {})
                    st.session_state.ql_model_path = model_path
                    st.session_state.ql_input_list = input_list_path
                    st.session_state.ql_phase3_res = None # Clear old results
                    st.session_state.ql_loaded_report_path = ""

    # Execute Phase 2 and 3
    if st.session_state.ql_phase1_res:
        st.divider()
        if st.button("2. Execute AIMET PTQ -> QDQ", type="primary", use_container_width=True):
            with st.spinner("Compiling QDQ model and measuring output sensitivity..."):
                initial_state = {
                    "model_path": st.session_state.ql_model_path, 
                    "input_list": st.session_state.ql_input_list,
                    "user_approved_encodings": st.session_state.ql_active_enc,
                    "decision_report": st.session_state.ql_phase1_res.get("decision_report", {}),
                    "report_paths": st.session_state.ql_phase1_res.get("report_paths", {}),
                    "sensitivity_mode": st.session_state.ql_sensitivity_mode,
                }
                
                result = quant_exec_app.invoke(initial_state)
                if result.get("error"): st.error(result["error"])
                else: st.session_state.ql_phase3_res = result

# --- Main Content ---
if not st.session_state.ql_phase1_res:
    st.info("Upload an ONNX model, run dynamic range analysis, or load an existing dynamic_range_report.json.")
else:
    res = st.session_state.ql_phase1_res
    stats = res.get("phase1_stats", {})
    graph_json = res.get("graph_json", {})
    report_paths = res.get("report_paths", {})
    decision_report = _get_dynamic_range_report(res)
    layer_rows = _build_layer_rows(decision_report, stats, st.session_state.ql_active_enc or {})
    layer_df = pd.DataFrame(layer_rows)
    summary = decision_report.get("summary", {})
    agent_report_initial = res.get("agentic_decision_report", {}) or decision_report.get("agentic_decision_framework", {})
    agent_summary = agent_report_initial.get("summary", {})

    st.success("Dynamic Range Analysis is available. Review the recommendations, reports, and validation queue below.")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Layers", summary.get("layer_count", len(layer_rows)))
    m2.metric("INT8/FP8", summary.get("int8_count", int((layer_df.get("Bitwidth", pd.Series(dtype=int)) == 8).sum()) if not layer_df.empty else 0))
    m3.metric("FP16/BF16", summary.get("int16_count", int((layer_df.get("Bitwidth", pd.Series(dtype=int)) == 16).sum()) if not layer_df.empty else 0))
    m4.metric("High Priority", summary.get("high_priority_count", int((layer_df.get("Priority", pd.Series(dtype=str)) == "high").sum()) if not layer_df.empty else 0))
    m5.metric("Agent Promotions", agent_summary.get("promoted_to_16_count", int((layer_df.get("Agent Action", pd.Series(dtype=str)) == "promote_to_16").sum()) if not layer_df.empty else 0))
    m6.metric("Sensitivity Queue", len(decision_report.get("sensitivity_analysis_queue", [])))

    if report_paths:
        with st.expander("Generated Reports", expanded=False):
            report_cols = st.columns(min(4, max(1, len(report_paths))))
            for idx, (name, path) in enumerate(report_paths.items()):
                with report_cols[idx % len(report_cols)]:
                    st.caption(f"`{name}`")
                    st.code(path, language=None)
                    label = "Download CSV" if path.endswith(".csv") else "Download JSON"
                    _download_button(label, path, f"download_{name}_{idx}")
    
    # --- Tab Layout ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Precision Editor & DAG",
        "📈 Dynamic Range Metrics",
        "🎯 Sensitivity Queue",
        "📊 QDQ Sensitivity Results",
        "🧠 Agentic Decisions",
    ])
    
    with tab1:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Data Editor Config")
            st.markdown("Edit the `Bitwidth` column. Edits sync to the DAG viewer and AIMET runner.")
            
            # Format dataframe for Editor
            df_rows = []
            valid_layers = [row["Layer"] for row in layer_rows]
            for layer in valid_layers:
                stat = stats.get(layer, {})
                row_info = next((row for row in layer_rows if row["Layer"] == layer), {})
                encList = st.session_state.ql_active_enc.get(layer, [{}])
                bw = int(encList[0].get("bitwidth", row_info.get("Bitwidth", 8)) if encList else row_info.get("Bitwidth", 8))
                df_rows.append({
                    "Layer": layer,
                    "Bitwidth": bw,
                    "Agent BW": int(row_info.get("Agent BW", stat.get("agentic_recommended_bw", stat.get("proposed_bw", bw))) or bw),
                    "Agent Risk": row_info.get("Agent Risk", _round(stat.get("agentic_risk_score", stat.get("decision_score", 0.0)), 4)),
                    "Confidence": row_info.get("Confidence", stat.get("agentic_confidence")),
                    "Agent Action": row_info.get("Agent Action", stat.get("agentic_action", "keep")),
                    "Heuristic": row_info.get("Reason", stat.get("reason", "N/A")),
                    "IQR/Range": row_info.get("IQR/Range", _round(stat.get("bin_collapse", 0), 4)),
                    "Kurtosis": row_info.get("Kurtosis", _round(stat.get("kurt", 0), 4)),
                    "3-Sigma %": row_info.get("3-Sigma %", _round(stat.get("outlier_3sigma_ratio", 0) * 100, 4)),
                    "6-Sigma %": row_info.get("6-Sigma %", _round(stat.get("outlier_6sigma_ratio", stat.get("outlier", 0)) * 100, 4)),
                    "Priority": row_info.get("Priority", stat.get("sensitivity_priority", "low")),
                    "Agent Rationale": row_info.get("Agent Rationale", stat.get("agentic_rationale", "")),
                })
            
            df = pd.DataFrame(df_rows)
            # Make only Bitwidth editable
            edited_df = st.data_editor(
                df,
                disabled=[
                    "Layer", "Agent BW", "Agent Risk", "Confidence", "Agent Action",
                    "Heuristic", "IQR/Range", "Kurtosis", "3-Sigma %",
                    "6-Sigma %", "Priority", "Agent Rationale",
                ],
                column_config={
                    "Bitwidth": st.column_config.SelectboxColumn(
                        "Bitwidth",
                        help="Select target bitwidth (8 or 16)",
                        options=[8, 16],
                        required=True,
                    )
                },
                hide_index=True,
                use_container_width=True,
                height=550
            )
            
            sync_encodings = {
                name: enc
                for name, enc in st.session_state.ql_active_enc.items()
                if name not in set(valid_layers)
            }
            for index, row in edited_df.iterrows():
                layer = row["Layer"]
                bw = int(row["Bitwidth"])
                sync_encodings[layer] = [{"bitwidth": bw, "dtype": "int"}]
                
            st.session_state.ql_active_enc = sync_encodings
            
        with col2:
            st.subheader("Interactive Topology DAG")
            if graph_json.get("nodes"):
                render_dag(graph_json, st.session_state.ql_active_enc)
            else:
                st.info("Graph topology appears when the report includes an accessible model path.")

    with tab2:
        st.subheader("Dynamic Range Distribution Analysis")
        thresholds = decision_report.get("thresholds", {})
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Kurtosis Threshold", thresholds.get("kurtosis", "N/A"))
        t2.metric("IQR/Range Threshold", thresholds.get("iqr_to_range_ratio", "N/A"))
        t3.metric("6-Sigma Threshold", thresholds.get("outlier_6sigma_ratio", "N/A"))
        t4.metric("3-Sigma Threshold", thresholds.get("outlier_3sigma_ratio", "N/A"))

        calibration = decision_report.get("calibration", {})
        if calibration:
            with st.expander("Calibration Data", expanded=False):
                c1, c2, c3 = st.columns(3)
                c1.metric("Samples", calibration.get("sample_count", "N/A"))
                c2.metric("Seed", calibration.get("seed", "N/A"))
                c3.metric("Inputs", len(calibration.get("inputs", [])))
                st.code(calibration.get("input_list_path", decision_report.get("metadata", {}).get("input_list_path", "")), language=None)
                input_rows = []
                for item in calibration.get("inputs", []):
                    input_rows.append({
                        "Input": item.get("name"),
                        "ONNX Shape": item.get("shape"),
                        "Resolved Shape": item.get("resolved_shape"),
                        "Type": item.get("type"),
                        "DType": item.get("dtype"),
                        "Dynamic Dims": item.get("dynamic_dims_resolved"),
                    })
                if input_rows:
                    st.dataframe(pd.DataFrame(input_rows), use_container_width=True, hide_index=True)

        if layer_df.empty:
            st.info("No layer metrics were found in the current result.")
        else:
            f1, f2, f3 = st.columns([1, 1, 2])
            priority_options = ["all"] + sorted(str(x) for x in layer_df["Priority"].dropna().unique())
            bitwidth_options = ["all"] + sorted(str(int(x)) for x in layer_df["Bitwidth"].dropna().unique())
            priority_filter = f1.selectbox("Priority", priority_options)
            bitwidth_filter = f2.selectbox("Bitwidth", bitwidth_options)
            search_filter = f3.text_input("Layer Search")

            filtered = layer_df.copy()
            if priority_filter != "all":
                filtered = filtered[filtered["Priority"].astype(str) == priority_filter]
            if bitwidth_filter != "all":
                filtered = filtered[filtered["Bitwidth"].astype(str) == bitwidth_filter]
            if search_filter:
                filtered = filtered[filtered["Layer"].str.contains(search_filter, case=False, regex=False)]

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                counts = filtered.groupby(["Bitwidth", "Priority"]).size().reset_index(name="Count")
                if not counts.empty:
                    fig = go.Figure()
                    for priority in sorted(counts["Priority"].astype(str).unique()):
                        subset = counts[counts["Priority"].astype(str) == priority]
                        fig.add_trace(go.Bar(x=subset["Bitwidth"].astype(str), y=subset["Count"], name=priority))
                    fig.update_layout(title_text="Layer Count by Bitwidth and Priority", barmode="stack", height=340)
                    st.plotly_chart(fig, use_container_width=True)
            with chart_col2:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=filtered["Kurtosis"],
                    y=filtered["IQR/Range"],
                    mode="markers",
                    marker=dict(
                        size=9,
                        color=filtered["Bitwidth"],
                        colorscale=[[0, "#22c55e"], [1, "#ef4444"]],
                        showscale=True,
                    ),
                    text=filtered["Layer"],
                    hovertemplate="%{text}<br>Kurtosis=%{x}<br>IQR/Range=%{y}<extra></extra>",
                ))
                fig.update_layout(title_text="Kurtosis vs IQR/Range", height=340)
                st.plotly_chart(fig, use_container_width=True)

            st.dataframe(filtered, use_container_width=True, height=460, hide_index=True)

            selected_layer = st.selectbox("Layer Detail", filtered["Layer"].tolist() if not filtered.empty else layer_df["Layer"].tolist())
            selected_report_layer = next((layer for layer in decision_report.get("layers", []) if layer.get("tensor_name") == selected_layer), {})
            selected_stats = stats.get(selected_layer, {})
            selected_metrics = selected_report_layer.get("metrics", selected_stats) or {}
            pvals = selected_metrics.get("percentiles", {}) or {}
            d1, d2 = st.columns([1, 1])
            with d1:
                st.json({
                    "decision": {
                        "bitwidth": selected_report_layer.get("bitwidth", st.session_state.ql_active_enc.get(selected_layer, [{}])[0].get("bitwidth", 8)),
                        "reason": selected_report_layer.get("reason", selected_stats.get("reason")),
                        "score": selected_report_layer.get("decision_score", selected_stats.get("decision_score")),
                        "priority": selected_report_layer.get("sensitivity_priority", selected_stats.get("sensitivity_priority")),
                    },
                    "metrics": {k: v for k, v in selected_metrics.items() if k != "percentiles"},
                })
            with d2:
                if pvals:
                    st.dataframe(
                        pd.DataFrame([{"Percentile": key, "Value": value} for key, value in pvals.items()]),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No percentile checkpoints are available for this layer.")

    with tab3:
        st.subheader("Sensitivity Analysis Queue")
        payload = decision_report.get("agent_interaction_payload", {})
        q1, q2, q3 = st.columns(3)
        q1.metric("Review Layers", len(payload.get("review_layers", [])))
        q2.metric("Queued Layers", len(decision_report.get("sensitivity_analysis_queue", [])))
        q3.metric("Mode", st.session_state.ql_sensitivity_mode.replace(" snooping", ""))

        mode_rows = [
            {
                "Mode": "One-shot layerwise snooping",
                "Use": "Rapid first pass across queued layers",
                "UI Handoff": "Sort by risk and run QDQ drift once",
            },
            {
                "Mode": "Cumulative layerwise snooping",
                "Use": "Sequentially isolate drift with preceding layers protected",
                "UI Handoff": "Review queue in model order after risk triage",
            },
            {
                "Mode": "Individual layerwise snooping",
                "Use": "Check a single layer against a golden reference",
                "UI Handoff": "Filter to selected high-risk tensor",
            },
            {
                "Mode": "Binary subgraph isolation",
                "Use": "Divide large queues into suspicious subgraphs",
                "UI Handoff": "Split queue by risk-ranked midpoint",
            },
        ]
        st.dataframe(pd.DataFrame(mode_rows), use_container_width=True, hide_index=True)

        queue = decision_report.get("sensitivity_analysis_queue", [])
        if queue:
            queue_rows = []
            for idx, item in enumerate(queue, start=1):
                queue_rows.append({
                    "Rank": idx,
                    "Layer": item.get("tensor_name"),
                    "Bitwidth": item.get("bitwidth"),
                    "Priority": item.get("priority"),
                    "Reason": item.get("reason"),
                    "Decision Score": _round(item.get("decision_score"), 6),
                    "Agent Risk": _round(item.get("agentic_risk_score"), 6),
                })
            queue_df = pd.DataFrame(queue_rows)
            if st.session_state.ql_sensitivity_mode == "Binary subgraph isolation" and len(queue_df) > 1:
                midpoint = len(queue_df) // 2
                queue_df["Binary Group"] = ["A"] * midpoint + ["B"] * (len(queue_df) - midpoint)
            st.dataframe(queue_df, use_container_width=True, height=420, hide_index=True)
        else:
            st.info("No layers were queued for sensitivity validation.")

        queue_path = report_paths.get("sensitivity_queue")
        if queue_path:
            _download_button("Download Sensitivity Queue", queue_path, "download_sensitivity_queue_tab")

    with tab4:
        if not st.session_state.ql_phase3_res:
            st.info("Execute AIMET PTQ using the sidebar to view output sensitivity metrics here.")
        else:
            sens_res = st.session_state.ql_phase3_res
            metrics = sens_res.get("sensitivity_stats", {})
            t_fp = sens_res.get("traced_outputs_fp32", {})
            t_qdq = sens_res.get("traced_outputs_qdq", {})
            
            st.success(f"Generated QDQ model at: `{sens_res.get('qdq_model_path')}`")
            st.caption(f"Diagnostic mode: `{sens_res.get('sensitivity_mode', st.session_state.ql_sensitivity_mode)}`")
            if sens_res.get("report_paths"):
                with st.expander("Sensitivity Decision Reports", expanded=False):
                    for idx, (name, path) in enumerate(sens_res.get("report_paths", {}).items()):
                        st.caption(f"`{name}`")
                        st.code(path, language=None)
                        _download_button("Download", path, f"download_phase3_{name}_{idx}")
            
            st.subheader("Global Layer-wise Errors")
            err_rows = []
            for layer, stats_dict in metrics.items():
                err_rows.append({
                    "Layer": layer,
                    "NMSE": f"{stats_dict['nmse']:.8e}",
                    "MSE": f"{stats_dict['mse']:.8e}",
                    "SQNR (dB)": f"{stats_dict['sqnr']:.4f}"
                })
            if err_rows:
                err_df = pd.DataFrame(err_rows)
                st.dataframe(err_df, use_container_width=True, hide_index=True)
            else:
                st.info("No QDQ layer mappings were produced for sensitivity metrics.")
            
            st.divider()
            st.subheader("Output Distributions: FP32 vs QDQ")
            layers = sorted(list(t_fp.keys()))
            if layers:
                selected_layer = st.selectbox("Select Layer to Plot Shift", layers)
                arr_fp = t_fp[selected_layer]
                arr_qdq = t_qdq[selected_layer]
                
                bins = st.slider("Bins", 100, 5000, 700)
                
                min_val_o = min(float(np.min(arr_fp)), float(np.min(arr_qdq)))
                max_val_o = max(float(np.max(arr_fp)), float(np.max(arr_qdq)))
                if min_val_o == max_val_o: max_val_o = min_val_o + 1e-5
                
                countsA, bin_edges = np.histogram(arr_fp.flatten(), bins=bins, range=(min_val_o, max_val_o))
                countsB, _ = np.histogram(arr_qdq.flatten(), bins=bin_edges)
                
                fig = go.Figure()
                fig.add_trace(go.Bar(x=bin_edges[:-1], y=countsA, width=np.diff(bin_edges), name="FP32", opacity=0.6, marker_color='#636EFA', offset=0))
                fig.add_trace(go.Bar(x=bin_edges[:-1], y=countsB, width=np.diff(bin_edges), name="QDQ (AIMET)", opacity=0.6, marker_color='#EF553B', offset=0))
                
                fig.update_layout(barmode='overlay', title_text=f"Quantization Drift - {selected_layer}", height=500, bargap=0)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No traced output tensors are available to plot.")

    with tab5:
        validation_report = {}
        if st.session_state.ql_phase3_res:
            validation_report = st.session_state.ql_phase3_res.get("agentic_validation_report", {})
        agent_report = validation_report or res.get("agentic_decision_report", {}) or res.get("decision_report", {}).get("agentic_decision_framework", {})
        if not agent_report:
            payload = decision_report.get("agent_interaction_payload", {})
            if payload:
                st.subheader("Agent Interaction Payload")
                st.json(payload)
            else:
                st.info("Run Dynamic Range Analysis to generate the agentic decision report.")
        else:
            if validation_report:
                st.success("Agent decisions include the latest QDQ sensitivity feedback.")
            summary = agent_report.get("summary", {})
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("INT8", summary.get("recommended_int8_count", 0))
            c2.metric("16-bit", summary.get("recommended_int16_count", 0))
            c3.metric("Promoted", summary.get("promoted_to_16_count", 0))
            c4.metric("Demoted", summary.get("demoted_to_8_count", 0))
            c5.metric("High", summary.get("high_priority_count", 0))
            c6.metric("Review Queue", len(agent_report.get("review_queue", [])))

            metadata = agent_report.get("metadata", {})
            policy = agent_report.get("decision_policy", {})
            with st.expander("Decision Policy and Knowledge Base", expanded=False):
                p1, p2 = st.columns(2)
                with p1:
                    st.json(metadata)
                with p2:
                    st.json(policy)

            st.subheader("High-Signal Review Queue")
            queue_rows = []
            for item in agent_report.get("review_queue", []):
                queue_rows.append({
                    "Layer": item.get("tensor_name"),
                    "Bitwidth": item.get("recommended_bitwidth"),
                    "Priority": item.get("priority"),
                    "Risk": item.get("risk_score"),
                    "Confidence": item.get("confidence"),
                    "Evidence": " | ".join(item.get("top_evidence", [])),
                })
            if queue_rows:
                st.dataframe(pd.DataFrame(queue_rows), use_container_width=True, height=300, hide_index=True)
            else:
                st.info("The agent did not flag any high or medium priority layers.")

            st.subheader("All Agent Decisions")
            decision_rows = []
            for item in agent_report.get("decisions", []):
                sensitivity = item.get("sensitivity", {}) or {}
                decision_rows.append({
                    "Layer": item.get("tensor_name"),
                    "Initial BW": item.get("initial_bitwidth"),
                    "Agent BW": item.get("recommended_bitwidth"),
                    "Action": item.get("decision_action"),
                    "Priority": item.get("priority"),
                    "Risk": item.get("risk_score"),
                    "Confidence": item.get("confidence"),
                    "NMSE": sensitivity.get("nmse"),
                    "SQNR": sensitivity.get("sqnr"),
                    "Roles": ", ".join(item.get("role_tags", [])),
                    "Rationale": item.get("rationale"),
                })
            st.dataframe(pd.DataFrame(decision_rows), use_container_width=True, height=420, hide_index=True)
