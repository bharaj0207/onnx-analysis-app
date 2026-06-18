from typing import TypedDict, Annotated, Dict, Any, List
from langgraph.graph import StateGraph, START, END
from core.pipeline import AnalysisPipeline
from core.onnx_utils import extract_weights_from_onnx, calculate_statistics, compare_statistics, calculate_global_errors

class ModelAnalysisState(TypedDict):
    model_path: str
    input_list: str | None
    
    # Outputs
    weight_stats: Dict[str, Any]
    activation_stats: Dict[str, Any]
    traced_activations: Dict[str, Any]
    error: str | None

def load_and_analyze_weights(state: ModelAnalysisState):
    try:
        # Weight analysis should not depend on input list / ORT session creation.
        pipeline = AnalysisPipeline(state["model_path"], None)
        w_stats = pipeline.analyze_weights()
        return {"weight_stats": w_stats}
    except Exception as e:
        return {"error": str(e)}

def analyze_activations(state: ModelAnalysisState):
    # If a previous node already failed, propagate without clobbering the error.
    if state.get("error"):
        return {}
    if not state.get("input_list"):
        return {"activation_stats": {}, "traced_activations": {}}
    try:
        pipeline = AnalysisPipeline(state["model_path"], state["input_list"])
        stats, traced = pipeline.run_activation_analysis(batch_limit=100)
        return {"activation_stats": stats, "traced_activations": traced}
    except Exception as e:
        return {"error": str(e)}

# Graph 1: Single Model Analysis (Weights + Activations)
single_model_graph = StateGraph(ModelAnalysisState)
single_model_graph.add_node("analyze_weights", load_and_analyze_weights)
single_model_graph.add_node("analyze_activations", analyze_activations)
single_model_graph.add_edge(START, "analyze_weights")
single_model_graph.add_edge("analyze_weights", "analyze_activations")
single_model_graph.add_edge("analyze_activations", END)
single_model_app = single_model_graph.compile()


class ModelComparisonState(TypedDict):
    model_A_path: str
    model_B_path: str
    input_list: str | None
    
    # Outputs
    weights_A: Dict[str, Any]
    weights_B: Dict[str, Any]
    weight_diff_stats: Dict[str, Any] # NMSE global errors dataframe dict
    
    output_diff_stats: Dict[str, Any]
    traced_outputs_A: Dict[str, Any]
    traced_outputs_B: Dict[str, Any]
    error: str | None

def compare_weights_node(state: ModelComparisonState):
    try:
        w_A = extract_weights_from_onnx(state["model_A_path"])
        w_B = extract_weights_from_onnx(state["model_B_path"])
        
        common = list(set(w_A.keys()) & set(w_B.keys()))
        df_errors = calculate_global_errors(w_A, w_B, common)
        
        return {
            "weights_A": w_A, 
            "weights_B": w_B, 
            "weight_diff_stats": df_errors.to_dict('records') if not df_errors.empty else {}
        }
    except Exception as e:
        return {"error": str(e)}

def compare_outputs_node(state: ModelComparisonState):
    if state.get("error"):
        return {}
    if not state.get("input_list"):
        return {"output_diff_stats": {}, "traced_outputs_A": {}, "traced_outputs_B": {}}
    try:
        pipeline = AnalysisPipeline(state["model_A_path"], state["input_list"])
        stats, outA, outB = pipeline.run_per_layer_output_comparison(state["model_B_path"], batch_limit=100)
        return {"output_diff_stats": stats, "traced_outputs_A": outA, "traced_outputs_B": outB}
    except Exception as e:
        # propagate errors so UI shows them
        return {"error": str(e)}

# Graph 2: Dual Model Comparison
comparison_graph = StateGraph(ModelComparisonState)
comparison_graph.add_node("compare_weights", compare_weights_node)
comparison_graph.add_node("compare_outputs", compare_outputs_node)
comparison_graph.add_edge(START, "compare_weights")
comparison_graph.add_edge("compare_weights", "compare_outputs")
comparison_graph.add_edge("compare_outputs", END)
comparison_app = comparison_graph.compile()
