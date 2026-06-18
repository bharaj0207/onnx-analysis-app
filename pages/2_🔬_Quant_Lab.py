import streamlit as st
import tempfile
import os
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from workflow.quant_graph import quant_setup_app, quant_exec_app

st.set_page_config(page_title="Quant Lab", layout="wide")
st.title("🔬 Quant Lab (Mixed Precision)")

if "ql_phase1_res" not in st.session_state:
    st.session_state.ql_phase1_res = None
if "ql_active_enc" not in st.session_state:
    st.session_state.ql_active_enc = None
if "ql_phase3_res" not in st.session_state:
    st.session_state.ql_phase3_res = None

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
            <p>Click a node to toggle 8/16 bit</p>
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
            
            cy.on('tap', 'node', function(evt){{
                const node = evt.target;
                const nodeId = node.id();
                
                // Find tensor name for this node
                const gNode = graphData.nodes.find(n => n.id === nodeId);
                if (gNode && gNode.outputs && gNode.outputs.length > 0) {{
                    const tensorName = gNode.outputs[0];
                    // Toggle bitwidth logic
                    let currentBw = 8;
                    if (encodings[tensorName] && encodings[tensorName].length > 0) {{
                        currentBw = encodings[tensorName][0].bitwidth || 8;
                    }}
                    
                    const newBw = currentBw === 8 ? 16 : 8;
                    // Visually update immediately
                    encodings[tensorName] = [{{bitwidth: newBw, dtype: "int"}}];
                    node.style('border-color', getStatusColor(nodeId));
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
    st.header("Quantization Thresholds")
    kurt_thresh = st.slider("Kurtosis Ratio", 5.0, 50.0, 20.0, 1.0, help="If the layer's activation kurtosis exceeds this value, it's flagged for 16-bit to preserve heavy-tailed distributions.")
    bin_collapse_thresh = st.slider("Bin Collapse Threshold", 0.001, 0.05, 0.015, 0.001, help="If the interquartile range normalized by the total range drops below this, the layer is prone to collapse and marked for 16-bit.")
    outlier_thresh = st.slider("Outlier Ratio", 0.001, 0.05, 0.005, 0.001, help="If the fraction of 6sigma outliers exceeds this ratio, the layer is flagged for 16-bit.")
    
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
                    "outlier_thresh": float(outlier_thresh)
                }
                result = quant_setup_app.invoke(initial_state)
                
                if result.get("error"): st.error(result["error"])
                else:
                    st.session_state.ql_phase1_res = result
                    st.session_state.ql_active_enc = result.get("encodings", {})
                    st.session_state.ql_model_path = model_path
                    st.session_state.ql_input_list = input_list_path
                    st.session_state.ql_phase3_res = None # Clear old results

    # Execute Phase 2 and 3
    if st.session_state.ql_phase1_res:
        st.divider()
        if st.button("2. Execute AIMET PTQ -> QDQ", type="primary", use_container_width=True):
            with st.spinner("Compiling QDQ model and measuring output sensitivity..."):
                initial_state = {
                    "model_path": st.session_state.ql_model_path, 
                    "input_list": st.session_state.ql_input_list,
                    "user_approved_encodings": st.session_state.ql_active_enc
                }
                
                result = quant_exec_app.invoke(initial_state)
                if result.get("error"): st.error(result["error"])
                else: st.session_state.ql_phase3_res = result

# --- Main Content ---
if not st.session_state.ql_phase1_res:
    st.info("Upload an ONNX Model and click 'Run Dynamic Range Analysis' to begin.")
else:
    st.success("Dynamic Range Analysis complete. Review proposed bitwidths below.")
    res = st.session_state.ql_phase1_res
    stats = res.get("phase1_stats", {})
    graph_json = res.get("graph_json", {})
    
    # --- Tab Layout ---
    tab1, tab2 = st.tabs(["📝 Interactive Precision Editor & DAG", "📊 Sensitivity Results (Output)"])
    
    with tab1:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Data Editor Config")
            st.markdown("Edit the `Bitwidth` column. Edits automatically sync to the DAG viewer and AIMET runner.")
            
            # Format dataframe for Editor
            df_rows = []
            valid_layers = list(stats.keys())
            for layer in valid_layers:
                stat = stats[layer]
                encList = st.session_state.ql_active_enc.get(layer, [{}])
                bw = encList[0].get("bitwidth", 8) if encList else 8
                df_rows.append({
                    "Layer": layer,
                    "Bitwidth": bw,
                    "Heuristic": stat.get("reason", "N/A"),
                    "Bin Collapse": round(stat.get("bin_collapse", 0), 4),
                    "Kurtosis": round(stat.get("kurt", 0), 4),
                    "Outlier %": round(stat.get("outlier", 0) * 100, 4)
                })
            
            df = pd.DataFrame(df_rows)
            # Make only Bitwidth editable
            edited_df = st.data_editor(
                df,
                disabled=["Layer", "Heuristic", "Bin Collapse", "Kurtosis", "Outlier %"],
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
            
            sync_encodings = {}
            for index, row in edited_df.iterrows():
                layer = row["Layer"]
                bw = int(row["Bitwidth"])
                sync_encodings[layer] = [{"bitwidth": bw, "dtype": "int"}]
                
            st.session_state.ql_active_enc = sync_encodings
            
        with col2:
            st.subheader("Interactive Topology DAG")
            render_dag(graph_json, st.session_state.ql_active_enc)

    with tab2:
        if not st.session_state.ql_phase3_res:
            st.info("Execute AIMET PTQ using the sidebar to view output sensitivity metrics here.")
        else:
            sens_res = st.session_state.ql_phase3_res
            metrics = sens_res.get("sensitivity_stats", {})
            t_fp = sens_res.get("traced_outputs_fp32", {})
            t_qdq = sens_res.get("traced_outputs_qdq", {})
            
            st.success(f"Generated QDQ model at: `{sens_res.get('qdq_model_path')}`")
            
            st.subheader("Global Layer-wise Errors")
            err_rows = []
            for layer, stats_dict in metrics.items():
                err_rows.append({
                    "Layer": layer,
                    "NMSE": f"{stats_dict['nmse']:.8e}",
                    "MSE": f"{stats_dict['mse']:.8e}",
                    "SQNR (dB)": f"{stats_dict['sqnr']:.4f}"
                })
            st.dataframe(pd.DataFrame(err_rows), use_container_width=True)
            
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
