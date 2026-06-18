import json
import os
from typing import TypedDict, Dict, Any, List
from langgraph.graph import StateGraph, END
from core.agentic_decision import run_agentic_decision_framework
from core.quant_utils import QuantUtils, extract_graph_json

class QuantLabState(TypedDict):
    model_path: str
    input_list: str
    error: str
    
    # Thresholds
    kurt_thresh: float
    bin_collapse_thresh: float
    outlier_thresh: float
    outlier_3sigma_thresh: float
    batch_limit: int
    max_tensors_per_pass: int
    
    # Phase 1: Range Analysis
    phase1_stats: Dict[str, Any]
    encodings: Dict[str, Any]
    graph_json: Dict[str, Any]
    decision_report: Dict[str, Any]
    agentic_decision_report: Dict[str, Any]
    report_paths: Dict[str, str]
    
    # Phase 2: Quantization Override
    user_approved_encodings: Dict[str, Any]
    
    # Phase 3: Results
    qdq_model_path: str
    sensitivity_stats: Dict[str, Any]
    traced_outputs_fp32: Dict[str, Any]
    traced_outputs_qdq: Dict[str, Any]
    agentic_validation_report: Dict[str, Any]
    sensitivity_mode: str

# --- Workflow Nodes ---

def run_phase1_analysis(state: QuantLabState) -> QuantLabState:
    print(f"[Run] Running Dynamic Range Analysis on {state['model_path']}")
    try:
        kurt_thresh = state.get("kurt_thresh", 20.0)
        bin_collapse_thresh = state.get("bin_collapse_thresh", 0.015)
        outlier_thresh = state.get("outlier_thresh", 0.005)
        outlier_3sigma_thresh = state.get("outlier_3sigma_thresh", 0.02)
        batch_limit = state.get("batch_limit", 5)
        max_tensors_per_pass = state.get("max_tensors_per_pass", 64)
        
        report_dir = os.path.join(os.path.dirname(state["model_path"]), "dynamic_range_reports")
        phase1 = QuantUtils.run_dynamic_range_pipeline(
            state["model_path"],
            state["input_list"],
            kurt_thresh=kurt_thresh,
            bin_collapse_thresh=bin_collapse_thresh,
            outlier_thresh=outlier_thresh,
            outlier_3sigma_thresh=outlier_3sigma_thresh,
            batch_limit=batch_limit,
            max_tensors_per_pass=max_tensors_per_pass,
            report_dir=report_dir,
        )
        graph_json = extract_graph_json(state["model_path"])
        return {
            "phase1_stats": phase1["phase1_stats"],
            "encodings": phase1["encodings"],
            "graph_json": graph_json,
            "decision_report": phase1["decision_report"],
            "agentic_decision_report": phase1.get("agentic_decision_report", {}),
            "report_paths": phase1["report_paths"],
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
        result = {
            "sensitivity_stats": stats,
            "traced_outputs_fp32": t_fp,
            "traced_outputs_qdq": t_qdq,
            "sensitivity_mode": state.get("sensitivity_mode", "One-shot layerwise snooping"),
        }
        decision_report = state.get("decision_report")
        report_paths = dict(state.get("report_paths") or {})
        if decision_report and stats:
            report_dir = os.path.dirname(
                report_paths.get("agentic_decision_report")
                or report_paths.get("dynamic_range_report")
                or state["model_path"]
            )
            kb_path = os.path.join(report_dir, "agentic_decision_kb.json")
            validation_report = run_agentic_decision_framework(
                dynamic_range_report=decision_report,
                model_path=state["model_path"],
                sensitivity_stats=stats,
                knowledge_base_path=kb_path,
            )
            validation_path = os.path.join(report_dir, "agentic_sensitivity_decision_report.json")
            with open(validation_path, "w", encoding="utf-8") as f:
                json.dump(validation_report, f, indent=2)
            report_paths["agentic_sensitivity_decision_report"] = validation_path
            result["agentic_validation_report"] = validation_report
            result["report_paths"] = report_paths
        return result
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
