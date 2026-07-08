"""
Strategy wrapper for strict closed-world debate verification pipeline.

Flow:
start -> proposer -> assign_advocates -> advocate_a -> advocate_b -> judge
"""

from __future__ import annotations

from typing import Any, Dict

from src.agents.factcheck_closed.graph import build_closed_factcheck_graph
from src.agents.factcheck_closed.nodes import ClosedFactCheckNodeRunner


class LangGraphClosedMinimalStrategy:
    """Strict closed-world strategy wrapper compatible with run_experiment.py."""

    def __init__(
        self,
        client: Any,
        max_docs: int = 8,
        max_chars: int = 12000,
        retries: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_coverage_support_refute: float = 0.34,  # kept for constructor compatibility
    ) -> None:
        _ = min_coverage_support_refute
        self.nodes = ClosedFactCheckNodeRunner(
            client=client,
            max_docs=max_docs,
            max_chars=max_chars,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
        )
        self.graph = build_closed_factcheck_graph(self.nodes)

    @staticmethod
    def _clip01(x: float) -> float:
        x = float(x)
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

    def predict(self, example: Dict[str, Any]) -> Dict[str, Any]:
        state = self.nodes.make_initial_state(example)
        result = self.graph.invoke(state)
        final_label = self.nodes._to_label(result.get("final_label", "NOT_ENOUGH_INFO"))
        decision = result.get("decision", {}) if isinstance(result.get("decision"), dict) else {}

        return {
            "pred_label": final_label,
            "pred_rationale": result.get("judge_rationale", ""),
            "final_label": final_label,
            "confidence": self._clip01(float(result.get("confidence", 0.0))),
            "need_search": False,
            "normalized": {},
            "retrieved_evidence": result.get("retrieved_evidence", []),
            "grounded_facts": result.get("grounded_facts", []),
            "decision": decision,
            "critic_report": {},
            "verifier_report": result.get("judge_report", {}),
            "web_evidence": [],
            "web_failed": False,
            "web_sources_used": [],
            "evidence": [],
            "initial_evidence": [],
            "evidence_pool": [],
            "pipeline": {
                "type": "langgraph_closed_strict_debate",
                "max_iter": 0,
                "search_iterations": 0,
            },
            "decoding": {
                "temperature": self.nodes.temperature,
                "top_p": self.nodes.top_p,
            },
            "closed_reports": {
                "proposer_report": result.get("proposer_report", {}),
                "advocate_labels": result.get("advocate_labels", []),
                "advocate_a_report": result.get("advocate_a_report", {}),
                "advocate_b_report": result.get("advocate_b_report", {}),
                "judge_report": result.get("judge_report", {}),
            },
        }
