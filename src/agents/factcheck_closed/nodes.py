from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from src.core import extract_json, normalize_docs

from .types import ClosedLabel, FactCheckClosedState


class ClosedFactCheckNodeRunner:
    """Strict closed-world multi-agent debate runner with citation grounding."""

    LABELS: List[ClosedLabel] = ["SUPPORT", "REFUTE", "NOT_ENOUGH_INFO"]

    def __init__(
        self,
        client: Any,
        max_docs: int = 8,
        max_chars: int = 12000,
        retries: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_confidence_with_valid_citation: float = 0.55,
    ) -> None:
        self.client = client
        self.max_docs = max_docs
        self.max_chars = max_chars
        self.retries = retries
        self.temperature = temperature
        self.top_p = top_p
        self.min_confidence_with_valid_citation = float(min_confidence_with_valid_citation)

    @staticmethod
    def _clip01(x: float) -> float:
        x = float(x)
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

    @staticmethod
    def _to_label(x: Any) -> ClosedLabel:
        s = str(x or "").strip().upper()
        if s in ("SUPPORT", "SUPPORTS", "SUPPORTED"):
            return "SUPPORT"
        if s in ("REFUTE", "REFUTES", "REFUTED"):
            return "REFUTE"
        return "NOT_ENOUGH_INFO"

    def _chat(self, system_prompt: str, user_prompt: str, temperature: Optional[float] = None, top_p: Optional[float] = None) -> str:
        temp = self.temperature if temperature is None else float(temperature)
        nucleus = self.top_p if top_p is None else float(top_p)
        try:
            return self.client.chat(
                system_prompt,
                user_prompt,
                retries=self.retries,
                temperature=temp,
                top_p=nucleus,
            )
        except TypeError:
            try:
                return self.client.chat(
                    system_prompt,
                    user_prompt,
                    retries=self.retries,
                    temperature=temp,
                )
            except TypeError:
                return self.client.chat(
                    system_prompt,
                    user_prompt,
                    retries=self.retries,
                )

    @staticmethod
    def _parse_json_or_default(raw: str, default: Dict[str, Any]) -> Dict[str, Any]:
        try:
            parsed = extract_json(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return dict(default)

    @staticmethod
    def _safe_list(x: Any) -> List[Any]:
        if isinstance(x, list):
            return x
        return []

    @staticmethod
    def _norm_space(s: str) -> str:
        return re.sub(r"\s+", " ", str(s or "").strip())

    @staticmethod
    def _parse_documents_text(documents_text: str) -> List[Dict[str, str]]:
        docs: List[Dict[str, str]] = []
        matches = list(re.finditer(r"\[DOC\s+(\d+)\]", documents_text or ""))
        if not matches:
            text = str(documents_text or "").strip()
            if text:
                return [{"doc_id": "DOC 1", "text": text}]
            return []

        for idx, m in enumerate(matches):
            doc_num = m.group(1)
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(documents_text)
            body = str(documents_text[start:end]).strip()
            docs.append({"doc_id": f"DOC {doc_num}", "text": body})
        return docs

    @staticmethod
    def _extract_doc_num(doc_id_raw: Any) -> Optional[str]:
        s = str(doc_id_raw or "").strip().upper()
        if not s:
            return None
        m = re.search(r"(\d+)", s)
        if not m:
            return None
        return m.group(1)

    def _validate_citations(self, citations: List[Dict[str, Any]], docs: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        docs_by_num = {}
        for d in docs:
            n = self._extract_doc_num(d.get("doc_id", ""))
            if n:
                docs_by_num[n] = str(d.get("text", ""))

        valid: List[Dict[str, Any]] = []
        invalid: List[Dict[str, Any]] = []

        for c in citations:
            if not isinstance(c, dict):
                invalid.append({"raw": c, "reason": "citation_not_object"})
                continue
            doc_id = str(c.get("doc_id", "")).strip()
            quote = str(c.get("quote", "")).strip()
            reason = str(c.get("reason", "")).strip()
            num = self._extract_doc_num(doc_id)
            if not num or num not in docs_by_num:
                invalid.append({"doc_id": doc_id, "quote": quote, "reason": "doc_not_found"})
                continue
            if not quote:
                invalid.append({"doc_id": doc_id, "quote": quote, "reason": "empty_quote"})
                continue

            doc_text = docs_by_num[num]
            quote_ok = quote in doc_text
            if not quote_ok:
                quote_ok = self._norm_space(quote) in self._norm_space(doc_text)

            if quote_ok:
                valid.append({
                    "doc_id": f"DOC {num}",
                    "quote": quote,
                    "reason": reason,
                })
            else:
                invalid.append({"doc_id": doc_id, "quote": quote, "reason": "quote_not_verbatim"})

        return valid, invalid

    def make_initial_state(self, example: Dict[str, Any]) -> FactCheckClosedState:
        claim = str(example.get("claim", ""))
        docs_text = normalize_docs(example, max_docs=self.max_docs, max_chars=self.max_chars)
        documents = self._parse_documents_text(docs_text)
        return {
            "claim": claim,
            "documents_text": docs_text,
            "documents": documents,
            "proposer_report": {},
            "advocate_labels": [],
            "advocate_a_report": {},
            "advocate_b_report": {},
            "judge_report": {},
            "decision": {},
            "final_label": "NOT_ENOUGH_INFO",
            "confidence": 0.0,
            "judge_rationale": "",
            "retrieved_evidence": [],
            "grounded_facts": [],
        }

    def proposer_node(self, state: FactCheckClosedState) -> FactCheckClosedState:
        claim = str(state.get("claim", ""))
        docs_text = str(state.get("documents_text", ""))

        system_prompt = (
            "You are PROPOSER in a strict closed-world fact-checking protocol.\\n"
            "Hard constraints (must obey):\\n"
            "- Documents are the ONLY admissible source of truth.\\n"
            "- No external knowledge, no scientific plausibility, no inferred mechanisms.\\n"
            "- If a fact is not explicitly present in documents, treat it as unknown.\\n"
            "- Do not strengthen/rewrite the claim with new requirements.\\n"
            "- SUPPORT/REFUTE is INVALID without at least one textual citation.\\n"
            "Return strict JSON only."
        )

        user_prompt = f"""Claim:
{claim}

Documents:
{docs_text}

Return JSON:
{{
  "label": "SUPPORT|REFUTE|NOT_ENOUGH_INFO",
  "rationale": "short explanation strictly grounded in text",
  "citations": [
    {{"doc_id": "DOC 1", "quote": "exact verbatim span", "reason": "how this quote supports/refutes"}}
  ],
  "no_evidence": false,
  "confidence": 0.0
}}"""

        raw = self._chat(system_prompt, user_prompt)
        parsed = self._parse_json_or_default(
            raw,
            {
                "label": "NOT_ENOUGH_INFO",
                "rationale": "Fallback proposer output: no reliable grounded citation extracted.",
                "citations": [],
                "no_evidence": True,
                "confidence": 0.0,
            },
        )

        label = self._to_label(parsed.get("label", "NOT_ENOUGH_INFO"))
        citations_raw = self._safe_list(parsed.get("citations"))
        valid, invalid = self._validate_citations(citations_raw, self._safe_list(state.get("documents")))

        if label in ("SUPPORT", "REFUTE") and len(valid) == 0:
            label = "NOT_ENOUGH_INFO"

        report = {
            "role": "proposer",
            "label": label,
            "rationale": str(parsed.get("rationale", "")).strip(),
            "citations": valid,
            "invalid_citations": invalid,
            "no_evidence": bool(parsed.get("no_evidence", len(valid) == 0)),
            "confidence": self._clip01(float(parsed.get("confidence", 0.0))),
            "raw": raw,
        }
        return {"proposer_report": report}

    def assign_advocate_labels_node(self, state: FactCheckClosedState) -> FactCheckClosedState:
        proposer = state.get("proposer_report", {}) if isinstance(state.get("proposer_report"), dict) else {}
        proposer_label = self._to_label(proposer.get("label", "NOT_ENOUGH_INFO"))
        advocate_labels = [lab for lab in self.LABELS if lab != proposer_label]
        if len(advocate_labels) < 2:
            advocate_labels = ["SUPPORT", "REFUTE"] if proposer_label == "NOT_ENOUGH_INFO" else ["REFUTE", "NOT_ENOUGH_INFO"]
        return {"advocate_labels": advocate_labels[:2]}

    def _advocate_node(self, state: FactCheckClosedState, advocate_index: int) -> Dict[str, Any]:
        claim = str(state.get("claim", ""))
        docs_text = str(state.get("documents_text", ""))
        labels = self._safe_list(state.get("advocate_labels"))
        assigned = self._to_label(labels[advocate_index] if advocate_index < len(labels) else "NOT_ENOUGH_INFO")

        system_prompt = (
        "You are an ADVOCATE in a strict CLOSED-WORLD fact-checking debate.\n"
        "You MUST argue ONLY for your assigned label: SUPPORT or REFUTE.\n"
        "\n"
        "Hard constraints (must obey):\n"
        "- Use ONLY the provided documents.\n"
        "- Every claim you make MUST be backed by at least one VERBATIM quote from the documents.\n"
        "- Quotes must be exact substrings (copy-paste), no paraphrases.\n"
        "- No external knowledge, no plausibility, no background explanations.\n"
        "- Do NOT add new requirements to the claim.\n"
        "\n"
        "Label definitions (operate on the CLAIM CORE):\n"
        "- SUPPORT: documents entail the core proposition(s) of the claim.\n"
        "- REFUTE: documents explicitly contradict the core proposition(s) of the claim.\n"
        "- Metadata (authors, journal, 'just published', etc.) is NOT mandatory unless it is essential to the core.\n"
        "\n"
        "If you cannot find at least one valid verbatim quote that supports your assigned label,\n"
        "return label=NO_EVIDENCE and an empty citations list.\n"
        "\n"
        "Return STRICT JSON only (no markdown, no extra text)."
        )

        user_prompt = f"""Assigned label: {assigned}

Claim:
{claim}

Documents:
{docs_text}

Return JSON:
{{
  "assigned_label": "{assigned}",
  "argument": "strongest grounded argument for assigned label",
  "citations": [
    {{"doc_id": "DOC 1", "quote": "exact verbatim span", "reason": "why this supports assigned label"}}
  ],
  "no_evidence": false,
  "no_evidence_reason": "optional",
  "confidence": 0.0
}}"""

        raw = self._chat(system_prompt, user_prompt)
        parsed = self._parse_json_or_default(
            raw,
            {
                "assigned_label": assigned,
                "argument": "NO_EVIDENCE",
                "citations": [],
                "no_evidence": True,
                "no_evidence_reason": "Fallback advocate output.",
                "confidence": 0.0,
            },
        )

        citations_raw = self._safe_list(parsed.get("citations"))
        valid, invalid = self._validate_citations(citations_raw, self._safe_list(state.get("documents")))
        no_evidence = bool(parsed.get("no_evidence", False)) or len(valid) == 0

        report = {
            "role": f"advocate_{advocate_index + 1}",
            "assigned_label": assigned,
            "argument": str(parsed.get("argument", "")).strip(),
            "citations": valid,
            "invalid_citations": invalid,
            "no_evidence": no_evidence,
            "no_evidence_reason": str(parsed.get("no_evidence_reason", "")).strip(),
            "confidence": self._clip01(float(parsed.get("confidence", 0.0))),
            "raw": raw,
        }
        return report

    def advocate_a_node(self, state: FactCheckClosedState) -> FactCheckClosedState:
        return {"advocate_a_report": self._advocate_node(state, 0)}

    def advocate_b_node(self, state: FactCheckClosedState) -> FactCheckClosedState:
        return {"advocate_b_report": self._advocate_node(state, 1)}

    def _build_grounded_facts(self, reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        grounded: List[Dict[str, Any]] = []
        for rep in reports:
            label = self._to_label(rep.get("label", rep.get("assigned_label", "NOT_ENOUGH_INFO")))
            for c in self._safe_list(rep.get("citations")):
                if not isinstance(c, dict):
                    continue
                grounded.append(
                    {
                        "fact": str(c.get("quote", "")).strip(),
                        "source_title": str(c.get("doc_id", "")).strip(),
                        "source_type": "initial_dataset",
                        "supports_core": label == "SUPPORT",
                        "refutes_core": label == "REFUTE",
                    }
                )
        return grounded

    def judge_node(self, state: FactCheckClosedState) -> FactCheckClosedState:
        claim = str(state.get("claim", ""))
        docs_text = str(state.get("documents_text", ""))
        proposer = state.get("proposer_report", {}) if isinstance(state.get("proposer_report"), dict) else {}
        adv_a = state.get("advocate_a_report", {}) if isinstance(state.get("advocate_a_report"), dict) else {}
        adv_b = state.get("advocate_b_report", {}) if isinstance(state.get("advocate_b_report"), dict) else {}

        debate_bundle = {
            "proposer": proposer,
            "advocate_a": adv_a,
            "advocate_b": adv_b,
        }

        system_prompt = (
        "You are JUDGE in a strict closed-world fact-checking debate.\n"
        "Use ONLY the provided documents and ONLY verbatim textual citations.\n"
        "Ignore uncited or invalid reasoning.\n"
        "No external knowledge.\n"
        "\n"
        "Decision policy:\n"
        "1) Separate the claim into CORE proposition(s) vs METADATA (authors, journal, 'just published', etc.).\n"
        "2) SUPPORT requires: the CORE is entailed by the documents (with citations). Metadata may be missing unless it is essential.\n"
        "3) REFUTE requires: the CORE is explicitly contradicted by the documents (with citations). Missing metadata does NOT block REFUTE.\n"
        "4) If neither CORE entailment nor CORE contradiction is supported by citations, output NOT_ENOUGH_INFO.\n"
        "\n"
        "Output strict JSON only."
        )

        user_prompt = f"""Claim:
{claim}

Documents:
{docs_text}

Debate reports:
{json.dumps(debate_bundle, ensure_ascii=False)}

Return JSON:
{{
  "final_label": "SUPPORT|REFUTE|NOT_ENOUGH_INFO",
  "winning_agent": "proposer|advocate_1|advocate_2|none",
  "rationale": "explain decision using only cited text and scope alignment",
  "selected_citations": [
    {{"doc_id": "DOC 1", "quote": "exact verbatim span", "reason": "why decisive"}}
  ],
  "ignored_reasons": ["uncited claim", "invalid citation"],
  "confidence": 0.0
}}"""

        raw = self._chat(system_prompt, user_prompt)
        parsed = self._parse_json_or_default(
            raw,
            {
                "final_label": "NOT_ENOUGH_INFO",
                "winning_agent": "none",
                "rationale": "Fallback judge output.",
                "selected_citations": [],
                "ignored_reasons": ["judge_parse_failure"],
                "confidence": 0.0,
            },
        )

        proposed_final = self._to_label(parsed.get("final_label", "NOT_ENOUGH_INFO"))
        selected_citations_raw = self._safe_list(parsed.get("selected_citations"))
        valid_selected, invalid_selected = self._validate_citations(selected_citations_raw, self._safe_list(state.get("documents")))

        # Hard grounding rule: SUPPORT/REFUTE invalid without at least one valid textual citation.
        final_label: ClosedLabel = proposed_final
        guard_reasons: List[str] = []
        if final_label in ("SUPPORT", "REFUTE") and len(valid_selected) == 0:
            final_label = "NOT_ENOUGH_INFO"
            guard_reasons.append("invalid_final_without_valid_citation")

        if final_label in ("SUPPORT", "REFUTE"):
            conf = max(self.min_confidence_with_valid_citation, self._clip01(float(parsed.get("confidence", 0.0))))
        else:
            conf = min(0.6, self._clip01(float(parsed.get("confidence", 0.0))))

        judge_report = {
            "final_label_raw": proposed_final,
            "final_label_after_guard": final_label,
            "winning_agent": str(parsed.get("winning_agent", "none")).strip(),
            "rationale": str(parsed.get("rationale", "")).strip(),
            "selected_citations": valid_selected,
            "invalid_selected_citations": invalid_selected,
            "ignored_reasons": [str(x) for x in self._safe_list(parsed.get("ignored_reasons"))],
            "guard_reasons": guard_reasons,
            "confidence": conf,
            "raw": raw,
        }

        reports_for_grounded = [
            {
                "label": proposer.get("label", "NOT_ENOUGH_INFO"),
                "citations": proposer.get("citations", []),
            },
            {
                "label": adv_a.get("assigned_label", "NOT_ENOUGH_INFO"),
                "citations": adv_a.get("citations", []),
            },
            {
                "label": adv_b.get("assigned_label", "NOT_ENOUGH_INFO"),
                "citations": adv_b.get("citations", []),
            },
        ]

        decision = {
            "label": final_label,
            "confidence": conf,
            "rationale": judge_report["rationale"],
            "bridges_used": [],
            "missing_slots": [],
            "need_search": False,
            "winning_agent": judge_report["winning_agent"],
            "guard_reasons": guard_reasons,
        }

        return {
            "judge_report": judge_report,
            "decision": decision,
            "final_label": final_label,
            "confidence": conf,
            "judge_rationale": judge_report["rationale"],
            "grounded_facts": self._build_grounded_facts(reports_for_grounded),
        }
