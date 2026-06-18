import os
from typing import TypedDict, Dict, Any, List
from langgraph.graph import StateGraph, END
from core.quant_utils import QuantUtils, extract_graph_json

class QuantLabState(TypedDict):
    model_path: str
    input_list: str
    error: str
    
    # Thresholds
    kurt_thresh: float
    bin_collapse_thresh: float
    outlier_thresh: float
    
    # Phase 1: Range Analysis
    phase1_stats: Dict[str, Any]
    encodings: Dict[str, Any]
    graph_json: Dict[str, Any]
    
    # Phase 2: Quantization Override
    user_approved_encodings: Dict[str, Any]
    
    # Phase 3: Results
    qdq_model_path: str
    sensitivity_stats: Dict[str, Any]
    traced_outputs_fp32: Dict[str, Any]
    traced_outputs_qdq: Dict[str, Any]

# --- Workflow Nodes ---

def run_phase1_analysis(state: QuantLabState) -> QuantLabState:
    print(f"[Run] Running Dynamic Range Analysis on {state['model_path']}")
    try:
        kurt_thresh = state.get("kurt_thresh", 20.0)
        bin_collapse_thresh = state.get("bin_collapse_thresh", 0.015)
        outlier_thresh = state.get("outlier_thresh", 0.005)
        
        stats, initial_encodings = QuantUtils.run_dynamic_range_analysis(
            state["model_path"], state["input_list"],
            kurt_thresh, bin_collapse_thresh, outlier_thresh
        )
        graph_json = extract_graph_json(state["model_path"])
        return {
            "phase1_stats": stats, 
            "encodings": initial_encodings,
            "graph_json": graph_json
        }
    except Exception as e:
        return {"error": str(e)}

def run_aimet_quantization(state: QuantLabState) -> QuantLabState:
    print(f"[Run] Kicking off AIMET Quantization with Mixed Precision...")
    try:
        out_dir = os.path.join(os.path.dirname(state["model_path"]), "quantized_output")
        qdq_path = QuantUtils.run_aimet_quantization(
            state["model_path"],
            state["input_list"],
            state["user_approved_encodings"],
            output_dir=out_dir
        )
        return {"qdq_model_path": qdq_path}
    except Exception as e:
        return {"error": str(e)}

def compute_sensitivity(state: QuantLabState) -> QuantLabState:
    if state.get("error") or not state.get("qdq_model_path"):
        return state
        
    print(f"[Run] Measuring QDQ Sensitivity...")
    try:
        stats, t_fp, t_qdq = QuantUtils.compute_sensitivity(
            state["model_path"],
            state["qdq_model_path"],
            state["input_list"]
        )
        return {
            "sensitivity_stats": stats,
            "traced_outputs_fp32": t_fp,
            "traced_outputs_qdq": t_qdq
        }
    except Exception as e:
        return {"error": str(e)}

# --- Graph Assembly ---

# Workflow 1: Dynamic Range setup
builder_setup = StateGraph(QuantLabState)
builder_setup.add_node("analyze_dynamic_range", run_phase1_analysis)
builder_setup.set_entry_point("analyze_dynamic_range")
builder_setup.add_edge("analyze_dynamic_range", END)
quant_setup_app = builder_setup.compile()

# Workflow 2: Execution (AIMET PTQ + Sensitivity)
builder_exec = StateGraph(QuantLabState)
builder_exec.add_node("quantize", run_aimet_quantization)
builder_exec.add_node("sensitivity", compute_sensitivity)
builder_exec.set_entry_point("quantize")
builder_exec.add_edge("quantize", "sensitivity")
builder_exec.add_edge("sensitivity", END)
quant_exec_app = builder_exec.compile()
