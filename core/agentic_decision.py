import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import onnx


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
        if value == value and value not in (float("inf"), float("-inf")):
            return value
    except Exception:
        pass
    return default


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _precision_name(bitwidth: int) -> str:
    return "INT8/FP8" if int(bitwidth) == 8 else "FP16/BF16"


@dataclass
class AgenticDecisionConfig:
    """
    Conservative, reproducible policy for hybrid agentic precision decisions.

    The framework is intentionally deterministic so dissertation experiments can
    be repeated without an external LLM service. The policy still exposes the
    same inputs a future LLM planner would need: statistical evidence, graph
    context, empirical sensitivity, and experience memory.
    """

    kurtosis_threshold: float = 20.0
    iqr_to_range_threshold: float = 0.015
    outlier_6sigma_threshold: float = 0.005
    outlier_3sigma_threshold: float = 0.02
    promote_risk_score: float = 2.4
    keep_16_risk_score: float = 1.2
    sensitive_op_risk_score: float = 1.15
    nmse_promote_threshold: float = 1e-3
    nmse_safe_threshold: float = 1e-5
    sqnr_promote_threshold: float = 25.0
    sqnr_safe_threshold: float = 40.0
    max_review_layers: int = 200
    role_risk_boosts: Dict[str, float] = field(default_factory=lambda: {
        "softmax": 1.0,
        "layer_norm": 0.9,
        "attention": 0.75,
        "residual": 0.55,
        "concat": 0.45,
        "reduction": 0.4,
        "final_output": 0.65,
        "projection": 0.25,
    })

    @classmethod
    def from_report(cls, report: Dict[str, Any]) -> "AgenticDecisionConfig":
        thresholds = report.get("thresholds", {}) or {}
        return cls(
            kurtosis_threshold=_safe_float(thresholds.get("kurtosis"), 20.0),
            iqr_to_range_threshold=_safe_float(thresholds.get("iqr_to_range_ratio"), 0.015),
            outlier_6sigma_threshold=_safe_float(thresholds.get("outlier_6sigma_ratio"), 0.005),
            outlier_3sigma_threshold=_safe_float(thresholds.get("outlier_3sigma_ratio"), 0.02),
        )


class QuantizationKnowledgeBase:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.data = {
            "version": 1,
            "updated_at": None,
            "patterns": {},
            "observations": [],
        }
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self.data.update(loaded)
                    self.data.setdefault("patterns", {})
                    self.data.setdefault("observations", [])
            except Exception:
                pass

    def lookup(self, signature: str) -> Dict[str, Any]:
        return self.data.get("patterns", {}).get(signature, {})

    def record_outcome(
        self,
        tensor_name: str,
        signature: str,
        bitwidth: int,
        sensitivity: Dict[str, Any],
        precision_worked: bool,
    ) -> None:
        patterns = self.data.setdefault("patterns", {})
        pattern = patterns.setdefault(signature, {
            "count": 0,
            "good_outcomes": 0,
            "bad_outcomes": 0,
            "avg_nmse": 0.0,
            "avg_sqnr": 0.0,
        })
        count = int(pattern.get("count", 0))
        nmse = _safe_float(sensitivity.get("nmse"), 0.0)
        sqnr = _safe_float(sensitivity.get("sqnr"), 0.0)
        pattern["count"] = count + 1
        pattern["good_outcomes"] = int(pattern.get("good_outcomes", 0)) + int(bool(precision_worked))
        pattern["bad_outcomes"] = int(pattern.get("bad_outcomes", 0)) + int(not precision_worked)
        pattern["avg_nmse"] = ((pattern.get("avg_nmse", 0.0) * count) + nmse) / max(1, count + 1)
        pattern["avg_sqnr"] = ((pattern.get("avg_sqnr", 0.0) * count) + sqnr) / max(1, count + 1)

        self.data.setdefault("observations", []).append({
            "tensor_name": tensor_name,
            "signature": signature,
            "bitwidth": int(bitwidth),
            "sensitivity": {
                "mse": _safe_float(sensitivity.get("mse"), 0.0),
                "nmse": nmse,
                "sqnr": sqnr,
            },
            "precision_worked": bool(precision_worked),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        })
        self.data["observations"] = self.data["observations"][-1000:]

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)


def extract_tensor_graph_context(model_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not model_path:
        return {}
    try:
        model = onnx.load(model_path)
    except Exception:
        return {}

    context: Dict[str, Dict[str, Any]] = {}
    for node in model.graph.node:
        producer_name = node.name if node.name else f"{node.op_type}_{node.output[0] if node.output else 'node'}"
        for output in node.output:
            if output:
                context.setdefault(output, {})["producer_node"] = producer_name
                context[output]["op_type"] = node.op_type
                context[output].setdefault("consumer_nodes", [])
                context[output].setdefault("consumer_ops", [])
        for input_name in node.input:
            if not input_name:
                continue
            entry = context.setdefault(input_name, {})
            entry.setdefault("consumer_nodes", []).append(producer_name)
            entry.setdefault("consumer_ops", []).append(node.op_type)

    model_outputs = {output.name for output in model.graph.output}
    model_inputs = {input_value.name for input_value in model.graph.input}
    for name, entry in context.items():
        entry["is_model_output"] = name in model_outputs
        entry["is_model_input"] = name in model_inputs
        entry["consumer_ops"] = sorted(set(entry.get("consumer_ops", [])))
    return context


class AgenticQuantizationDecisionAgent:
    def __init__(
        self,
        config: Optional[AgenticDecisionConfig] = None,
        knowledge_base: Optional[QuantizationKnowledgeBase] = None,
    ):
        self.config = config or AgenticDecisionConfig()
        self.knowledge_base = knowledge_base or QuantizationKnowledgeBase()

    def decide(
        self,
        report: Dict[str, Any],
        model_path: Optional[str] = None,
        sensitivity_stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        graph_context = extract_tensor_graph_context(model_path)
        sensitivity_stats = sensitivity_stats or {}
        decisions = []

        for layer in report.get("layers", []):
            decision = self._decide_layer(layer, graph_context.get(layer.get("tensor_name", ""), {}), sensitivity_stats)
            decisions.append(decision)

        decisions.sort(key=lambda item: (-item["risk_score"], item["tensor_name"]))
        final_int16 = sum(1 for item in decisions if item["recommended_bitwidth"] == 16)
        promoted = sum(1 for item in decisions if item["decision_action"] == "promote_to_16")
        demoted = sum(1 for item in decisions if item["decision_action"] == "demote_to_8")
        review_queue = [
            {
                "tensor_name": item["tensor_name"],
                "recommended_bitwidth": item["recommended_bitwidth"],
                "priority": item["priority"],
                "risk_score": item["risk_score"],
                "confidence": item["confidence"],
                "top_evidence": item["evidence"][:3],
            }
            for item in decisions
            if item["priority"] in {"high", "medium"}
        ][: self.config.max_review_layers]

        return {
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "framework": "agentic_quantization_decision",
                "policy": "deterministic_hybrid_agent_v1",
                "model_path": report.get("metadata", {}).get("model_path", model_path),
            },
            "summary": {
                "layer_count": len(decisions),
                "recommended_int8_count": len(decisions) - final_int16,
                "recommended_int16_count": final_int16,
                "promoted_to_16_count": promoted,
                "demoted_to_8_count": demoted,
                "high_priority_count": sum(1 for item in decisions if item["priority"] == "high"),
                "medium_priority_count": sum(1 for item in decisions if item["priority"] == "medium"),
            },
            "decision_policy": {
                "risk_inputs": [
                    "kurtosis",
                    "iqr_to_range_ratio",
                    "outlier_3sigma_ratio",
                    "outlier_6sigma_ratio",
                    "graph_role_tags",
                    "empirical_sensitivity",
                    "knowledge_base_patterns",
                ],
                "thresholds": {
                    "promote_risk_score": self.config.promote_risk_score,
                    "keep_16_risk_score": self.config.keep_16_risk_score,
                    "nmse_promote_threshold": self.config.nmse_promote_threshold,
                    "sqnr_promote_threshold": self.config.sqnr_promote_threshold,
                },
            },
            "decisions": decisions,
            "review_queue": review_queue,
        }

    def learn_from_sensitivity(
        self,
        agent_report: Dict[str, Any],
        sensitivity_stats: Dict[str, Any],
    ) -> None:
        decision_map = {
            item["tensor_name"]: item
            for item in agent_report.get("decisions", [])
        }
        for tensor_name, sensitivity in (sensitivity_stats or {}).items():
            decision = decision_map.get(tensor_name)
            if not decision:
                continue
            nmse = _safe_float(sensitivity.get("nmse"), 0.0)
            sqnr = _safe_float(sensitivity.get("sqnr"), 0.0)
            worked = nmse <= self.config.nmse_promote_threshold and (
                sqnr == 0.0 or sqnr >= self.config.sqnr_promote_threshold
            )
            self.knowledge_base.record_outcome(
                tensor_name=tensor_name,
                signature=decision.get("experience_signature", "unknown"),
                bitwidth=int(decision.get("recommended_bitwidth", 8)),
                sensitivity=sensitivity,
                precision_worked=worked,
            )
        self.knowledge_base.save()

    def _decide_layer(
        self,
        layer: Dict[str, Any],
        graph_context: Dict[str, Any],
        sensitivity_stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        tensor_name = layer.get("tensor_name", "")
        metrics = layer.get("metrics", {}) or {}
        initial_bitwidth = int(layer.get("bitwidth", 8))
        role_tags = self._role_tags(tensor_name, graph_context)
        signature = self._experience_signature(graph_context.get("op_type"), role_tags, layer.get("decision_reason_codes", []))
        experience = self.knowledge_base.lookup(signature)
        sensitivity = sensitivity_stats.get(tensor_name, {}) or {}

        statistical_risk, evidence = self._statistical_risk(metrics)
        role_risk = sum(self.config.role_risk_boosts.get(tag, 0.0) for tag in role_tags)
        if role_risk > 0:
            evidence.append(f"Graph role risk: {', '.join(role_tags)}")

        empirical_risk, empirical_label = self._empirical_risk(sensitivity)
        if empirical_label:
            evidence.append(empirical_label)

        experience_risk, experience_summary = self._experience_risk(experience)
        if experience_summary:
            evidence.append(experience_summary)

        risk_score = statistical_risk + role_risk + empirical_risk + experience_risk
        severe_statistical_signal = any(code in set(layer.get("decision_reason_codes", [])) for code in {
            "Bin Collapse",
            "High Kurtosis",
            "6-Sigma Outliers",
        }) and statistical_risk >= self.config.keep_16_risk_score
        sensitive_role = bool(set(role_tags) & {"softmax", "layer_norm", "attention", "residual", "final_output"})
        empirical_failure = empirical_risk >= 2.0

        if empirical_failure or risk_score >= self.config.promote_risk_score:
            final_bitwidth = 16
        elif sensitive_role and risk_score >= self.config.sensitive_op_risk_score:
            final_bitwidth = 16
        elif initial_bitwidth == 16 and severe_statistical_signal:
            final_bitwidth = 16
        else:
            final_bitwidth = 8

        if final_bitwidth == initial_bitwidth:
            action = "keep"
        elif final_bitwidth == 16:
            action = "promote_to_16"
        else:
            action = "demote_to_8"

        priority = "low"
        if final_bitwidth == 16 and (risk_score >= 4.0 or empirical_failure):
            priority = "high"
        elif final_bitwidth == 16 or risk_score >= self.config.keep_16_risk_score:
            priority = "medium"

        confidence = self._confidence(risk_score, bool(evidence), bool(experience), bool(sensitivity))
        if not evidence:
            evidence.append("Distribution is within configured INT8 tolerance and no prior failure pattern was found.")

        rationale = self._rationale(final_bitwidth, action, evidence, risk_score)
        return {
            "tensor_name": tensor_name,
            "initial_bitwidth": initial_bitwidth,
            "recommended_bitwidth": final_bitwidth,
            "recommended_precision": _precision_name(final_bitwidth),
            "decision_action": action,
            "priority": priority,
            "confidence": confidence,
            "risk_score": round(float(risk_score), 6),
            "rationale": rationale,
            "evidence": evidence,
            "role_tags": role_tags,
            "graph_context": {
                "producer_node": graph_context.get("producer_node"),
                "op_type": graph_context.get("op_type"),
                "consumer_ops": graph_context.get("consumer_ops", []),
                "is_model_output": bool(graph_context.get("is_model_output", False)),
            },
            "metrics": metrics,
            "sensitivity": sensitivity,
            "experience_signature": signature,
            "experience": experience,
        }

    def _statistical_risk(self, metrics: Dict[str, Any]) -> Tuple[float, List[str]]:
        evidence: List[str] = []
        risk = 0.0
        iqr = _safe_float(metrics.get("iqr_to_range_ratio"), 1.0)
        kurtosis = _safe_float(metrics.get("kurtosis"), 0.0)
        outlier_6 = _safe_float(metrics.get("outlier_6sigma_ratio"), 0.0)
        outlier_3 = _safe_float(metrics.get("outlier_3sigma_ratio"), 0.0)

        if iqr < self.config.iqr_to_range_threshold:
            severity = _clamp((self.config.iqr_to_range_threshold - iqr) / max(self.config.iqr_to_range_threshold, 1e-12), 0.0, 1.0)
            risk += 2.0 * severity
            evidence.append(f"IQR/range {iqr:.6g} is below {self.config.iqr_to_range_threshold:.6g}, indicating bin-collapse risk.")
        if kurtosis > self.config.kurtosis_threshold:
            severity = _clamp(kurtosis / max(self.config.kurtosis_threshold, 1e-12) - 1.0, 0.0, 3.0)
            risk += 1.2 + (0.6 * severity)
            evidence.append(f"Kurtosis {kurtosis:.4g} exceeds {self.config.kurtosis_threshold:.4g}, indicating heavy tails.")
        if outlier_6 > self.config.outlier_6sigma_threshold:
            severity = _clamp(outlier_6 / max(self.config.outlier_6sigma_threshold, 1e-12) - 1.0, 0.0, 3.0)
            risk += 1.1 + (0.5 * severity)
            evidence.append(f"6-sigma outlier ratio {outlier_6:.6g} exceeds {self.config.outlier_6sigma_threshold:.6g}.")
        if outlier_3 > self.config.outlier_3sigma_threshold:
            severity = _clamp(outlier_3 / max(self.config.outlier_3sigma_threshold, 1e-12) - 1.0, 0.0, 2.0)
            risk += 0.7 + (0.35 * severity)
            evidence.append(f"3-sigma outlier ratio {outlier_3:.6g} exceeds {self.config.outlier_3sigma_threshold:.6g}.")
        return risk, evidence

    def _empirical_risk(self, sensitivity: Dict[str, Any]) -> Tuple[float, str]:
        if not sensitivity:
            return 0.0, ""
        nmse = _safe_float(sensitivity.get("nmse"), 0.0)
        sqnr = _safe_float(sensitivity.get("sqnr"), 0.0)
        if nmse >= self.config.nmse_promote_threshold:
            return 2.6, f"Empirical sensitivity NMSE {nmse:.6g} exceeds {self.config.nmse_promote_threshold:.6g}."
        if sqnr and sqnr < self.config.sqnr_promote_threshold:
            return 2.2, f"Empirical sensitivity SQNR {sqnr:.4g} dB is below {self.config.sqnr_promote_threshold:.4g} dB."
        if nmse <= self.config.nmse_safe_threshold and (not sqnr or sqnr >= self.config.sqnr_safe_threshold):
            return -0.45, "Prior sensitivity looked stable for low precision."
        return 0.2, "Prior sensitivity was marginal but not a hard failure."

    def _experience_risk(self, experience: Dict[str, Any]) -> Tuple[float, str]:
        count = int(experience.get("count", 0)) if experience else 0
        if count <= 0:
            return 0.0, ""
        bad = int(experience.get("bad_outcomes", 0))
        good = int(experience.get("good_outcomes", 0))
        bad_ratio = bad / max(1, count)
        if bad_ratio >= 0.5:
            return 0.85, f"Knowledge base found {bad}/{count} similar prior failures."
        if good >= 2 and bad == 0:
            return -0.35, f"Knowledge base found {good} similar stable prior outcomes."
        return 0.1, f"Knowledge base has {count} similar prior observations."

    def _role_tags(self, tensor_name: str, graph_context: Dict[str, Any]) -> List[str]:
        text = " ".join([
            tensor_name.lower(),
            str(graph_context.get("producer_node", "")).lower(),
            str(graph_context.get("op_type", "")).lower(),
            " ".join(str(op).lower() for op in graph_context.get("consumer_ops", [])),
        ])
        tags = []
        if "softmax" in text:
            tags.append("softmax")
        if "layer_norm" in text or "layernorm" in text or "batchnorm" in text:
            tags.append("layer_norm")
        if "attn" in text or "attention" in text or "query" in text or "key" in text or "value" in text:
            tags.append("attention")
        if "add" in text or "residual" in text or "skip" in text:
            tags.append("residual")
        if "concat" in text:
            tags.append("concat")
        if "reducemean" in text or "reduce" in text or "sqrt" in text:
            tags.append("reduction")
        if "logits" in text or "final" in text or graph_context.get("is_model_output"):
            tags.append("final_output")
        if "matmul" in text or "gemm" in text or "projection" in text or "fc" in text:
            tags.append("projection")
        return sorted(set(tags))

    def _experience_signature(
        self,
        op_type: Optional[str],
        role_tags: Iterable[str],
        reason_codes: Iterable[str],
    ) -> str:
        op = (op_type or "unknown").lower()
        roles = ",".join(sorted(role_tags)) or "plain"
        reasons = ",".join(sorted(str(code).lower().replace(" ", "_") for code in reason_codes)) or "safe"
        return f"op={op}|roles={roles}|reasons={reasons}"

    def _confidence(self, risk_score: float, has_evidence: bool, has_experience: bool, has_sensitivity: bool) -> float:
        distance = abs(risk_score - self.config.promote_risk_score)
        confidence = 0.55 + _clamp(distance / 5.0, 0.0, 0.22)
        if has_evidence:
            confidence += 0.08
        if has_experience:
            confidence += 0.08
        if has_sensitivity:
            confidence += 0.1
        return round(_clamp(confidence, 0.5, 0.96), 4)

    def _rationale(self, bitwidth: int, action: str, evidence: List[str], risk_score: float) -> str:
        verb = {
            "keep": "Keep",
            "promote_to_16": "Promote to",
            "demote_to_8": "Demote to",
        }.get(action, "Use")
        headline = f"{verb} {_precision_name(bitwidth)} because risk score is {risk_score:.3g}."
        return headline + " " + " ".join(evidence[:3])


def apply_agentic_decisions(
    stats: Dict[str, Dict[str, Any]],
    encodings: Dict[str, List[Dict[str, Any]]],
    agent_report: Dict[str, Any],
) -> None:
    for decision in agent_report.get("decisions", []):
        name = decision.get("tensor_name")
        if not name:
            continue
        bitwidth = int(decision.get("recommended_bitwidth", 8))
        encodings[name] = [{"bitwidth": bitwidth, "dtype": "int"}]
        if name not in stats:
            continue
        stats[name]["proposed_bw"] = bitwidth
        stats[name]["recommended_precision"] = _precision_name(bitwidth)
        stats[name]["agentic_recommended_bw"] = bitwidth
        stats[name]["agentic_precision"] = _precision_name(bitwidth)
        stats[name]["agentic_confidence"] = decision.get("confidence")
        stats[name]["agentic_risk_score"] = decision.get("risk_score")
        stats[name]["agentic_action"] = decision.get("decision_action")
        stats[name]["agentic_priority"] = decision.get("priority")
        stats[name]["agentic_evidence"] = decision.get("evidence", [])
        stats[name]["agentic_rationale"] = decision.get("rationale")
        stats[name]["sensitivity_priority"] = decision.get("priority", stats[name].get("sensitivity_priority", "low"))
        stats[name]["agent_review_required"] = decision.get("priority") in {"high", "medium"}


def write_agentic_decision_report(agent_report: Dict[str, Any], report_dir: str) -> Dict[str, str]:
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, "agentic_decision_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(agent_report, f, indent=2)
    return {"agentic_decision_report": os.path.abspath(report_path)}


def run_agentic_decision_framework(
    dynamic_range_report: Dict[str, Any],
    model_path: Optional[str] = None,
    sensitivity_stats: Optional[Dict[str, Any]] = None,
    knowledge_base_path: Optional[str] = None,
) -> Dict[str, Any]:
    config = AgenticDecisionConfig.from_report(dynamic_range_report)
    knowledge_base = QuantizationKnowledgeBase(knowledge_base_path)
    agent = AgenticQuantizationDecisionAgent(config=config, knowledge_base=knowledge_base)
    agent_report = agent.decide(
        report=dynamic_range_report,
        model_path=model_path,
        sensitivity_stats=sensitivity_stats,
    )
    if sensitivity_stats:
        agent.learn_from_sensitivity(agent_report, sensitivity_stats)
    else:
        knowledge_base.save()
    if knowledge_base_path:
        agent_report["metadata"]["knowledge_base_path"] = os.path.abspath(knowledge_base_path)
    return agent_report
