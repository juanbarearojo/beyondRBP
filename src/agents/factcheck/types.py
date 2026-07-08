from typing import Any, Dict, List, Literal, TypedDict


FinalLabel = Literal["Supported", "Refuted", "Not Enough Evidence"]


class FactCheckState(TypedDict, total=False):
    claim: str
    evidence: List[str]
    initial_evidence: List[str]
    web_evidence: List[str]
    web_sources_used: List[str]
    web_failed: bool
    normalized: Dict[str, Any]
    retrieved_evidence: List[Dict[str, str]]
    evidence_pool: List[Dict[str, str]]
    grounded_facts: List[Dict[str, Any]]
    decision: Dict[str, Any]
    proposer_draft: str
    verifier_report: Dict[str, Any]
    critic_report: Dict[str, Any]
    final_label: FinalLabel
    confidence: float
    need_search: bool
    search_iter: int
    max_iter: int
    judge_rationale: str
