from typing import Any, Dict, List, Literal, TypedDict


ClosedLabel = Literal["SUPPORT", "REFUTE", "NOT_ENOUGH_INFO"]


class FactCheckClosedState(TypedDict, total=False):
    claim: str
    documents_text: str
    documents: List[Dict[str, str]]

    proposer_report: Dict[str, Any]
    advocate_labels: List[ClosedLabel]
    advocate_a_report: Dict[str, Any]
    advocate_b_report: Dict[str, Any]
    judge_report: Dict[str, Any]

    decision: Dict[str, Any]
    final_label: ClosedLabel
    confidence: float
    judge_rationale: str

    grounded_facts: List[Dict[str, Any]]
    retrieved_evidence: List[Dict[str, str]]
