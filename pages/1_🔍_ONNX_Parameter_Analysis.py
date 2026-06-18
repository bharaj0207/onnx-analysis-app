import streamlit as st
import tempfile
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core.onnx_utils import extract_weights_from_onnx, calculate_statistics, compare_statistics, calculate_global_errors
import copy
from workflow.graph import single_model_app, comparison_app
from core.log_utils import st_stdout_redirect
import contextlib

st.set_page_config(page_title="ONNX Parameter Analysis", layout="wide")
st.title("🔍 ONNX Parameter Analysis")
import streamlit as st

# 1. Initialize the variable if it doesn't exist yet
if "single_target" not in st.session_state:
    st.session_state.single_target = None  # You can change None to a sensible default like "" or []
# 2. Now it is safe to access
if "single_res" not in st.session_state:
    st.session_state.single_res = None
if "comp_res" not in st.session_state:
    st.session_state.comp_res = None
if "single_has_data" not in st.session_state:
    st.session_state.single_has_data = False
if "comp_has_data" not in st.session_state:
    st.session_state.comp_has_data = False

with st.sidebar:
    st.header("Analysis Configuration")
    mode = st.radio("Mode", ["Single ONNX Analysis", "Comparison Between 2 ONNX"])
    analyze_target = st.radio("What to Analyze", ["Weights", "Activations", "Combined"])
    
    st.divider()
    st.header("Upload Data")
    
    model1_file, model1_path_input = None, ""
    modelA_file, modelA_path_input = None, ""
    modelB_file, modelB_path_input = None, ""

    if mode == "Single ONNX Analysis":
        input_method = st.radio("Choose Input Method", ["Upload File", "Enter File Path"])
        if input_method == "Upload File":
            model1_file = st.file_uploader("Upload ONNX Model", type=["onnx"])
        else:
            model1_path_input = st.text_input("ONNX Model File Path")
    else:
        input_method_a = st.radio("Choose Input Method for Model A", ["Upload File", "Enter File Path"], key="input_method_a")
        if input_method_a == "Upload File":
            modelA_file = st.file_uploader("Upload Model A (e.g. FP32)", type=["onnx"], key="modelA")
        else:
            modelA_path_input = st.text_input("Model A File Path", key="model_path_a")

        input_method_b = st.radio("Choose Input Method for Model B", ["Upload File", "Enter File Path"], key="input_method_b")
        if input_method_b == "Upload File":
            modelB_file = st.file_uploader("Upload Model B (e.g. INT8)", type=["onnx"], key="modelB")
        else:
            modelB_path_input = st.text_input("Model B File Path", key="model_path_b")

    input_list_path = st.text_input("Raw Input List (.txt) Paths", "/home/bkavuri@vnet.valeo.com/data/qnn_data_from_apn/inp_list.txt")
    st.divider()
    # Always show live logs to help users trace progress/errors.
    show_logs = True
    bins = st.slider("Histogram Bins", 100, 5000, 700)

has_model_single = model1_file is not None or (model1_path_input and os.path.exists(model1_path_input))
has_model_comp = (modelA_file is not None or (modelA_path_input and os.path.exists(modelA_path_input))) and \
                 (modelB_file is not None or (modelB_path_input and os.path.exists(modelB_path_input)))


def get_path(uploaded_file, text_input):
    is_temp = False
    path = ""
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".onnx") as tmp:
            tmp.write(uploaded_file.getvalue())
            path = tmp.name
        is_temp = True
    else:
        path = text_input
    return path, is_temp

if st.button("Run Analysis", type="primary"):
    log_container = st.empty() if show_logs else None
    log_context = st_stdout_redirect(log_container) if show_logs else contextlib.nullcontext()
    
    with st.spinner("Processing workflows..."):
        with log_context:
            if mode == "Single ONNX Analysis":
                if has_model_single and (analyze_target == "Weights" or input_list_path):
                    path, is_tmp = get_path(model1_file, model1_path_input)
                    initial_state = {"model_path": path, "input_list": input_list_path if analyze_target in ["Activations", "Combined"] else None}
                    result_state = single_model_app.invoke(initial_state)
                    if is_tmp: os.unlink(path)
                    
                    safe_res = {
                        "weight_stats": copy.deepcopy(result_state.get("weight_stats", {})),
                        "activation_stats": copy.deepcopy(result_state.get("activation_stats", {})),
                        "traced_activations": copy.deepcopy(result_state.get("traced_activations", {}))
                    }
                    # Fallback: if graph returned nothing, attempt direct pipeline calls so the user
                    # still gets data instead of an empty screen.
                    if not safe_res["weight_stats"]:
                        try:
                            from core.pipeline import AnalysisPipeline
                            p = AnalysisPipeline(path, None)
                            safe_res["weight_stats"] = p.analyze_weights()
                        except Exception as e:
                            if not result_state.get("error"):
                                result_state["error"] = f"Weight extraction failed: {e}"
                    if analyze_target in ["Activations", "Combined"] and not safe_res["activation_stats"] and input_list_path:
                        try:
                            from core.pipeline import AnalysisPipeline
                            p = AnalysisPipeline(path, input_list_path)
                            acts, traced = p.run_activation_analysis(batch_limit=100)
                            safe_res["activation_stats"] = acts
                            safe_res["traced_activations"] = traced
                        except Exception as e:
                            if not result_state.get("error"):
                                result_state["error"] = f"Activation extraction failed: {e}"
                    data_present = bool(safe_res["weight_stats"]) or bool(safe_res["activation_stats"])
                    error_msg = result_state.get("error")

                    try:
                        with open("/tmp/streamlit_debug.txt", "w") as f:
                            f.write("--- RAW RESULT STATE ---\n")
                            f.write(f"Type: {type(result_state)}\n")
                            f.write(f"Keys: {list(result_state.keys())}\n")
                            f.write(f"raw weights: {len(result_state.get('weight_stats', {}))}\n")
                            f.write(f"raw acts: {len(result_state.get('activation_stats', {}))}\n")
                            f.write(f"raw traces: {len(result_state.get('traced_activations', {}))}\n")
                            f.write(f"raw error: {error_msg}\n")
                            f.write(f"model_path: {path}\ninput_list: {input_list_path}\n")
                            f.write("--- SAFE RES STATE ---\n")
                            f.write(f"safe weights: {len(safe_res.get('weight_stats', {}))}\n")
                            f.write(f"safe acts: {len(safe_res.get('activation_stats', {}))}\n")
                            f.write(f"safe traces: {len(safe_res.get('traced_activations', {}))}\n")
                            f.write(f"data_present: {data_present}\n")
                    except Exception:
                        pass

                    st.session_state.comp_res = None
                    st.session_state.comp_has_data = False

                    if error_msg:
                        st.error(f"Error: {error_msg}")
                        # Still show whatever partial data we have (e.g., weights) to aid debugging.
                        st.session_state.single_res = safe_res if data_present else None
                        st.session_state.single_has_data = data_present
                    else:
                        st.session_state.single_res = safe_res
                        st.session_state.single_target = analyze_target
                        st.session_state.single_has_data = data_present
                        if not data_present:
                            st.warning("No weights or activations were produced. Double-check the ONNX path and input list; unsupported ops may prevent activation tracing.")
                else:
                    st.error("Please provide valid inputs for Single Analysis.")
                    
            else:
                if has_model_comp and (analyze_target == "Weights" or input_list_path):
                    pathA, is_tmpA = get_path(modelA_file, modelA_path_input)
                    pathB, is_tmpB = get_path(modelB_file, modelB_path_input)
                    
                    initial_state = {"model_A_path": pathA, "model_B_path": pathB, "input_list": input_list_path if analyze_target in ["Activations", "Combined"] else None}
                    result_state = comparison_app.invoke(initial_state)
                    
                    if is_tmpA: os.unlink(pathA)
                    if is_tmpB: os.unlink(pathB)
                    
                    if result_state.get("error"):
                        st.error(f"Error: {result_state['error']}")
                        st.session_state.comp_res = None
                        st.session_state.comp_has_data = False
                    else:
                        safe_comp = {
                            "weights_A": copy.deepcopy(result_state.get("weights_A", {})),
                            "weights_B": copy.deepcopy(result_state.get("weights_B", {})),
                            "weight_diff_stats": copy.deepcopy(result_state.get("weight_diff_stats", {})),
                            "output_diff_stats": copy.deepcopy(result_state.get("output_diff_stats", {})),
                            "traced_outputs_A": copy.deepcopy(result_state.get("traced_outputs_A", {})),
                            "traced_outputs_B": copy.deepcopy(result_state.get("traced_outputs_B", {}))
                        }
                        if analyze_target == "Combined":
                            data_present = bool(safe_comp["weight_diff_stats"]) and bool(safe_comp["output_diff_stats"])
                        elif analyze_target == "Weights":
                            data_present = bool(safe_comp["weight_diff_stats"])
                        else:
                            data_present = bool(safe_comp["output_diff_stats"])

                        st.session_state.comp_res = safe_comp
                        st.session_state.comp_target = analyze_target
                        st.session_state.comp_has_data = data_present
                        st.session_state.single_res = None
                        st.session_state.single_has_data = False
                        if not data_present:
                            st.warning("Comparison produced no outputs. Verify both models load correctly and the input list has valid samples.")
                else:
                    st.error("Please provide valid inputs for Comparison Analysis.")


def render_weights_single(w_stats):
    st.header("📊 Weights Analysis")
    if w_stats:
        layers = list(w_stats.keys())
        selected_layer = st.selectbox("Select Weight Layer", sorted(layers), key="select_w_s")
        if selected_layer:
            raw_w = w_stats[selected_layer]['raw']
            stats = calculate_statistics(raw_w)
            
            st.subheader("📈 Weights Histogram")
            counts, bin_edges = np.histogram(raw_w.flatten(), bins=bins)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=bin_edges[:-1], y=counts, width=np.diff(bin_edges), name="Weights", marker_color='#636EFA', offset=0))
            m, s = stats.get('mean', 0), stats.get('std', 0)
            if s > 1e-9:
                fig.add_vline(x=m - 3*s, line_width=2, line_dash="dash", line_color="green", annotation_text="-3σ", annotation_position="top left")
                fig.add_vline(x=m + 3*s, line_width=2, line_dash="dash", line_color="green", annotation_text="+3σ", annotation_position="top right")
                fig.add_vline(x=m - 6*s, line_width=2, line_dash="dash", line_color="red", annotation_text="-6σ", annotation_position="bottom left")
                fig.add_vline(x=m + 6*s, line_width=2, line_dash="dash", line_color="red", annotation_text="+6σ", annotation_position="bottom right")
            fig.update_layout(title_text=f"Parameter Distribution - {selected_layer}", height=500, bargap=0)
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("📊 Weights Statistics")
            stat_df = pd.DataFrame([{"Statistic": k, "Value": v} for k, v in stats.items() if k != 'shape'])
            st.dataframe(stat_df, use_container_width=True)

def render_acts_single(act_stats, act_traced):
    st.header("📈 Activations Analysis")
    if act_stats:
        filter_text = st.text_input("Filter layers (substring match)", "", key="act_filter_single")
        df_rows = []
        for layer, stat in act_stats.items():
            proposed_bw = stat.get("proposed_bw")
            reason = stat.get("reason")
            outlier_percent = 0.0

            if act_traced and layer in act_traced and act_traced[layer]:
                raw_acts = np.concatenate(act_traced[layer], axis=0) if isinstance(act_traced[layer], list) else act_traced[layer]
                raw_acts = raw_acts.flatten()
                if raw_acts.size > 0:
                    limit = np.percentile(np.abs(raw_acts), 99)
                    outliers_count = np.sum(np.abs(raw_acts) > limit)
                    outlier_percent = (outliers_count / raw_acts.size) * 100
                    
                    if outlier_percent > 10.0:
                        proposed_bw = 16
                        reason = f"High Outliers (>10%)"

            df_rows.append({
                "Layer Name": layer,
                "Proposed Bitwidth": proposed_bw,
                "Heuristic": reason,
                "Outlier %": f"{outlier_percent:.4f}%",
                "Min": f"{stat.get('min', 0):.4f}",
                "Max": f"{stat.get('max', 0):.4f}",
                "Kurtosis": f"{stat.get('kurt', 0):.4f}",
                "Bin Collapse": f"{stat.get('bin_collapse', 0):.4f}"
            })
        if filter_text:
            df_rows = [row for row in df_rows if filter_text.lower() in row["Layer Name"].lower()]
        st.dataframe(pd.DataFrame(df_rows), use_container_width=True)
        
        out_layers = sorted(list(act_traced.keys()))
        if filter_text:
            out_layers = [l for l in out_layers if filter_text.lower() in l.lower()]
        if out_layers:
            selected_out_layer = st.selectbox("Select Output Validation Layer", out_layers, key="select_o_s")
            if selected_out_layer and act_traced[selected_out_layer]:
                raw_activations = np.concatenate(act_traced[selected_out_layer], axis=0) 
                statsA = calculate_statistics(raw_activations)
                
                st.subheader("📈 Activation Histogram")
                counts, bin_edges = np.histogram(raw_activations.flatten(), bins=bins)
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(x=bin_edges[:-1], y=counts, width=np.diff(bin_edges), name="Activations", marker_color='#EF553B', offset=0))
                m, s = statsA.get('mean', 0), statsA.get('std', 0)
                if s > 1e-9:
                    fig2.add_vline(x=m - 3*s, line_width=2, line_dash="dash", line_color="green", annotation_text="-3σ", annotation_position="top left")
                    fig2.add_vline(x=m + 3*s, line_width=2, line_dash="dash", line_color="green", annotation_text="+3σ", annotation_position="top right")
                    fig2.add_vline(x=m - 6*s, line_width=2, line_dash="dash", line_color="red", annotation_text="-6σ", annotation_position="bottom left")
                    fig2.add_vline(x=m + 6*s, line_width=2, line_dash="dash", line_color="red", annotation_text="+6σ", annotation_position="bottom right")
                fig2.update_layout(title_text=f"Activation Distribution - {selected_out_layer}", height=500, bargap=0)
                st.plotly_chart(fig2, use_container_width=True)

                st.subheader("📊 Activation Statistics")
                st_df = pd.DataFrame([{"Statistic": k, "Value": v} for k, v in statsA.items() if k != 'shape'])
                st.dataframe(st_df, use_container_width=True)

def render_weights_comp(df_errors, weightsA, weightsB):
    st.header("⚖️ Weights Differences")
    st.subheader("Global Layer-wise NMSE")
    if df_errors:
        st.dataframe(pd.DataFrame(df_errors), use_container_width=True)
        
    common_weights = list(set(weightsA.keys()) & set(weightsB.keys()))
    if common_weights:
        selected_w_layer = st.selectbox("Select Weight Layer to Drill Down", sorted(common_weights), key="w_select_c")
        if selected_w_layer:
            wA = weightsA[selected_w_layer]
            wB = weightsB[selected_w_layer]
            
            st.subheader("📈 Weights Histogram")
            
            statsWA = calculate_statistics(wA)
            statsWB = calculate_statistics(wB)
            
            min_val_w = min(statsWA.get('min', 0), statsWB.get('min', 0))
            max_val_w = max(statsWA.get('max', 0), statsWB.get('max', 0))
            if min_val_w == max_val_w: max_val_w = min_val_w + 1e-5
            countsA_w, bin_edges_w = np.histogram(wA.flatten(), bins=bins, range=(min_val_w, max_val_w))
            countsB_w, _ = np.histogram(wB.flatten(), bins=bin_edges_w)
            
            fig = go.Figure()
            fig.add_trace(go.Bar(x=bin_edges_w[:-1], y=countsA_w, width=np.diff(bin_edges_w), name="Model A", opacity=0.6, marker_color='#636EFA', offset=0))
            fig.add_trace(go.Bar(x=bin_edges_w[:-1], y=countsB_w, width=np.diff(bin_edges_w), name="Model B", opacity=0.6, marker_color='#EF553B', offset=0))
            
            mA, sA = statsWA.get('mean', 0), statsWA.get('std', 0)
            if sA > 1e-9:
                fig.add_vline(x=mA - 3*sA, line_width=1.5, line_dash="dot", line_color="blue", annotation_text="-3σ (A)", annotation_position="top left")
                fig.add_vline(x=mA + 3*sA, line_width=1.5, line_dash="dot", line_color="blue", annotation_text="+3σ (A)", annotation_position="top right")
            mB, sB = statsWB.get('mean', 0), statsWB.get('std', 0)
            if sB > 1e-9:
                fig.add_vline(x=mB - 3*sB, line_width=1.5, line_dash="dot", line_color="red", annotation_text="-3σ (B)", annotation_position="bottom left")
                fig.add_vline(x=mB + 3*sB, line_width=1.5, line_dash="dot", line_color="red", annotation_text="+3σ (B)", annotation_position="bottom right")

            fig.update_layout(barmode='overlay', title_text=f"Parameter Distribution - {selected_w_layer}", height=500, bargap=0)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("📊 Weights Statistics")
            stat_w_df = pd.DataFrame({
                'Statistic': ['Mean', 'Std Dev', 'Min', 'Max', 'Median', 'Sparsity (%)', 'Kurtosis', 'Bin Collapse', 'Outlier Ratio'],
                'Model A': [f"{statsWA.get('mean',0):.6f}", f"{statsWA.get('std',0):.6f}", f"{statsWA.get('min',0):.6f}", f"{statsWA.get('max',0):.6f}", f"{statsWA.get('median',0):.6f}", f"{statsWA.get('sparsity',0):.4f}%", f"{statsWA.get('kurtosis',0):.4f}", f"{statsWA.get('bin_collapse',0):.4f}", f"{statsWA.get('outlier_ratio',0):.6f}"],
                'Model B': [f"{statsWB.get('mean',0):.6f}", f"{statsWB.get('std',0):.6f}", f"{statsWB.get('min',0):.6f}", f"{statsWB.get('max',0):.6f}", f"{statsWB.get('median',0):.6f}", f"{statsWB.get('sparsity',0):.4f}%", f"{statsWB.get('kurtosis',0):.4f}", f"{statsWB.get('bin_collapse',0):.4f}", f"{statsWB.get('outlier_ratio',0):.6f}"],
                'Difference': [f"{(statsWB.get('mean',0)-statsWA.get('mean',0)):+.6f}", f"{(statsWB.get('std',0)-statsWA.get('std',0)):+.6f}", f"{(statsWB.get('min',0)-statsWA.get('min',0)):+.6f}", f"{(statsWB.get('max',0)-statsWA.get('max',0)):+.6f}", f"{(statsWB.get('median',0)-statsWA.get('median',0)):+.6f}", f"{(statsWB.get('sparsity',0)-statsWA.get('sparsity',0)):+.4f}%", f"{(statsWB.get('kurtosis',0)-statsWA.get('kurtosis',0)):+.4f}", f"{(statsWB.get('bin_collapse',0)-statsWA.get('bin_collapse',0)):+.4f}", f"{(statsWB.get('outlier_ratio',0)-statsWA.get('outlier_ratio',0)):+.6f}"]
            })
            st.dataframe(stat_w_df, use_container_width=True)

def render_acts_comp(out_diff, traced_out_A, traced_out_B):
    st.header("⚖️ Output Differences")
    st.subheader("Output Layer-wise Error Metrics")
    if out_diff:
        filter_text = st.text_input("Filter layers (substring match)", "", key="act_filter_comp")
        df_out = []
        for layer, stat in out_diff.items():
            if filter_text and filter_text.lower() not in layer.lower():
                continue
            df_out.append({
                "Layer Name": layer,
                "MSE": f"{stat['mse']:.8e}",
                "NMSE": f"{stat['nmse']:.8e}",
                "SQNR (dB)": f"{stat['sqnr']:.4f}"
            })
        st.dataframe(pd.DataFrame(df_out), use_container_width=True)
    else:
        st.info("No output differences computed yet. Check that your input list matches the models' inputs.")
        return
        
    out_layers = sorted(list(out_diff.keys()))
    if 'filter_text' in locals() and filter_text:
        out_layers = [l for l in out_layers if filter_text.lower() in l.lower()]
    if out_layers:
        selected_out_layer = st.selectbox("Select Output Layer to Drill Down", out_layers, key="o_select_c")
        if selected_out_layer and selected_out_layer in traced_out_A and selected_out_layer in traced_out_B:
                arrA = traced_out_A[selected_out_layer]
                arrB = traced_out_B[selected_out_layer]
                statsA = calculate_statistics(arrA)
                statsB = calculate_statistics(arrB)
                
                st.subheader("📈 Output Histogram Overlay")
                
                min_val_o = min(statsA.get('min', 0), statsB.get('min', 0))
                max_val_o = max(statsA.get('max', 0), statsB.get('max', 0))
                if min_val_o == max_val_o: max_val_o = min_val_o + 1e-5
                countsA_o, bin_edges_o = np.histogram(arrA.flatten(), bins=bins, range=(min_val_o, max_val_o))
                countsB_o, _ = np.histogram(arrB.flatten(), bins=bin_edges_o)
                
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(x=bin_edges_o[:-1], y=countsA_o, width=np.diff(bin_edges_o), name="Model A", opacity=0.6, marker_color='#636EFA', offset=0))
                fig2.add_trace(go.Bar(x=bin_edges_o[:-1], y=countsB_o, width=np.diff(bin_edges_o), name="Model B", opacity=0.6, marker_color='#EF553B', offset=0))
                
                mA, sA = statsA.get('mean', 0), statsA.get('std', 0)
                if sA > 1e-9:
                    fig2.add_vline(x=mA - 3*sA, line_width=1.5, line_dash="dot", line_color="blue", annotation_text="-3σ (A)", annotation_position="top left")
                    fig2.add_vline(x=mA + 3*sA, line_width=1.5, line_dash="dot", line_color="blue", annotation_text="+3σ (A)", annotation_position="top right")
                mB, sB = statsB.get('mean', 0), statsB.get('std', 0)
                if sB > 1e-9:
                    fig2.add_vline(x=mB - 3*sB, line_width=1.5, line_dash="dot", line_color="red", annotation_text="-3σ (B)", annotation_position="bottom left")
                    fig2.add_vline(x=mB + 3*sB, line_width=1.5, line_dash="dot", line_color="red", annotation_text="+3σ (B)", annotation_position="bottom right")

                fig2.update_layout(barmode='overlay', title_text=f"Activation Distribution Comparison - {selected_out_layer}", height=500, bargap=0)
                st.plotly_chart(fig2, use_container_width=True)
                
                st.subheader("📊 Comparative Output Statistics")
                stat_df = pd.DataFrame({
                    'Statistic': ['Mean', 'Std Dev', 'Min', 'Max', 'Median', 'Sparsity (%)', 'Kurtosis', 'Bin Collapse', 'Outlier Ratio'],
                    'Model A': [f"{statsA.get('mean',0):.6f}", f"{statsA.get('std',0):.6f}", f"{statsA.get('min',0):.6f}", f"{statsA.get('max',0):.6f}", f"{statsA.get('median',0):.6f}", f"{statsA.get('sparsity',0):.4f}%", f"{statsA.get('kurtosis',0):.4f}", f"{statsA.get('bin_collapse',0):.4f}", f"{statsA.get('outlier_ratio',0):.6f}"],
                    'Model B': [f"{statsB.get('mean',0):.6f}", f"{statsB.get('std',0):.6f}", f"{statsB.get('min',0):.6f}", f"{statsB.get('max',0):.6f}", f"{statsB.get('median',0):.6f}", f"{statsB.get('sparsity',0):.4f}%", f"{statsB.get('kurtosis',0):.4f}", f"{statsB.get('bin_collapse',0):.4f}", f"{statsB.get('outlier_ratio',0):.6f}"],
                    'Difference': [f"{(statsB.get('mean',0)-statsA.get('mean',0)):+.6f}", f"{(statsB.get('std',0)-statsA.get('std',0)):+.6f}", f"{(statsB.get('min',0)-statsA.get('min',0)):+.6f}", f"{(statsB.get('max',0)-statsA.get('max',0)):+.6f}", f"{(statsB.get('median',0)-statsA.get('median',0)):+.6f}", f"{(statsB.get('sparsity',0)-statsA.get('sparsity',0)):+.4f}%", f"{(statsB.get('kurtosis',0)-statsA.get('kurtosis',0)):+.4f}", f"{(statsB.get('bin_collapse',0)-statsA.get('bin_collapse',0)):+.4f}", f"{(statsB.get('outlier_ratio',0)-statsA.get('outlier_ratio',0)):+.6f}"]
                })
                st.dataframe(stat_df, use_container_width=True)

if st.session_state.single_res and mode == "Single ONNX Analysis":
    if st.session_state.single_has_data:
        st.success("Analysis complete!")
    else:
        st.warning("Analysis finished, but no weights/activations were generated. Check the ONNX file and input list.")
    res = st.session_state.single_res
    target = st.session_state.single_target
    
    if target in ["Weights", "Combined"]:
        render_weights_single(res.get("weight_stats", {}))
        if target == "Combined": st.divider()
    if target in ["Activations", "Combined"]:
        render_acts_single(res.get("activation_stats", {}), res.get("traced_activations", {}))

if st.session_state.comp_res and mode == "Comparison Between 2 ONNX":
    if st.session_state.comp_has_data:
        st.success("Comparison logic fully executed!")
    else:
        st.warning("Comparison finished, but no differences were produced. Validate the models and input list.")
    res = st.session_state.comp_res
    target = st.session_state.comp_target
    
    weights_available = bool(res.get("weight_diff_stats", []))
    outputs_available = bool(res.get("output_diff_stats", {}))

    if target == "Combined":
        if weights_available and outputs_available:
            render_weights_comp(res.get("weight_diff_stats", []), res.get("weights_A", {}), res.get("weights_B", {}))
            st.divider()
            render_acts_comp(res.get("output_diff_stats", {}), res.get("traced_outputs_A", {}), res.get("traced_outputs_B", {}))
        else:
            missing_parts = []
            if not weights_available: missing_parts.append("weight differences")
            if not outputs_available: missing_parts.append("output differences")
            st.error(f"Combined view needs both weight and output differences; missing: {', '.join(missing_parts)}.")
    elif target == "Weights":
        render_weights_comp(res.get("weight_diff_stats", []), res.get("weights_A", {}), res.get("weights_B", {}))
    elif target == "Activations":
        render_acts_comp(res.get("output_diff_stats", {}), res.get("traced_outputs_A", {}), res.get("traced_outputs_B", {}))
