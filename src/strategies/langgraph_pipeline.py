"""
Strategy wrapper for the modular LangGraph fact-checking agent pipeline.

All heavy logic lives under:
- src/agents/factcheck/types.py
- src/agents/factcheck/nodes.py
- src/agents/factcheck/graph.py
"""

from __future__ import annotations

from typing import Any, Dict

from src.agents.factcheck.graph import build_factcheck_graph
from src.agents.factcheck.nodes import FactCheckNodeRunner


class LangGraphFactCheckStrategy:
    """Minimal strategy wrapper compatible with run_experiment.py."""

    LABEL_MAP_TO_STANDARD = {
        "Supported": "SUPPORT",
        "Refuted": "REFUTE",
        "Not Enough Evidence": "NOT_ENOUGH_INFO",
    }

    def __init__(
        self,
        client: Any,
        max_docs: int = 8,
        max_chars: int = 12000,
        retries: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_iter: int = 2,
        search_k: int = 5,
        search_timeout: int = 12,
    ) -> None:
        self.nodes = FactCheckNodeRunner(
            client=client,
            max_docs=max_docs,
            max_chars=max_chars,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
            max_iter=max_iter,
            search_k=search_k,
            search_timeout=search_timeout,
        )
        self.graph = self.build_graph()

    @staticmethod
    def _clip01(x: float) -> float:
        x = float(x)
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

    def _to_standard_label(self, final_label: str) -> str:
        return self.LABEL_MAP_TO_STANDARD.get(final_label, "NOT_ENOUGH_INFO")

    def build_graph(self):
        return build_factcheck_graph(self.nodes)

    # Backward-compatible alias for older references.
    def _build_graph(self):
        return self.build_graph()

    def predict(self, example: Dict[str, Any]) -> Dict[str, Any]:
        state = self.nodes.make_initial_state(example)
        result = self.graph.invoke(state)
        final_label = self.nodes.to_final_label(result.get("final_label", "Not Enough Evidence"))
        pred_label = self._to_standard_label(final_label)
        decision = result.get("decision", {}) if isinstance(result.get("decision"), dict) else {}

        return {
            "pred_label": pred_label,
            "pred_rationale": result.get("judge_rationale", ""),
            "final_label": final_label,
            "confidence": self._clip01(float(result.get("confidence", 0.0))),
            "need_search": bool(decision.get("need_search", False)),
            "normalized": result.get("normalized", {}),
            "retrieved_evidence": result.get("retrieved_evidence", []),
            "grounded_facts": result.get("grounded_facts", []),
            "initial_evidence": result.get("initial_evidence", result.get("evidence", [])),
            "evidence_pool": result.get("evidence_pool", []),
            "decision": decision,
            "proposer_draft": result.get("proposer_draft", ""),
            "verifier_report": result.get("verifier_report", {}),
            "critic_report": result.get("critic_report", {}),
            "web_evidence": result.get("web_evidence", []),
            "web_sources_used": result.get("web_sources_used", []),
            "web_failed": bool(result.get("web_failed", False)),
            "evidence": result.get("evidence", []),
            "pipeline": {
                "type": "langgraph_retrieval_verification",
                "max_iter": self.nodes.max_iter,
                "search_iterations": int(result.get("search_iter", 0)),
            },
            "decoding": {
                "temperature": self.nodes.temperature,
                "top_p": self.nodes.top_p,
            },
        }


def build_graph(
    client: Any,
    max_docs: int = 8,
    max_chars: int = 12000,
    retries: int = 2,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_iter: int = 2,
    search_k: int = 5,
    search_timeout: int = 12,
):
    """Module-level helper used by notebooks/scripts."""
    strategy = LangGraphFactCheckStrategy(
        client=client,
        max_docs=max_docs,
        max_chars=max_chars,
        retries=retries,
        temperature=temperature,
        top_p=top_p,
        max_iter=max_iter,
        search_k=search_k,
        search_timeout=search_timeout,
    )
    return strategy.build_graph()
