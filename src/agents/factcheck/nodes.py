from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from src.core import extract_json, normalize_docs

from .search_providers import multi_source_search
from .types import FactCheckState, FinalLabel


logger = logging.getLogger(__name__)


class FactCheckNodeRunner:
    """Functional nodes for retrieval+verification fact-checking."""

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
        self.client = client
        self.max_docs = max_docs
        self.max_chars = max_chars
        self.retries = retries
        self.temperature = temperature
        self.top_p = top_p
        self.max_iter = max_iter
        self.search_k = search_k
        self.search_timeout = search_timeout

    @staticmethod
    def clip01(x: float) -> float:
        x = float(x)
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

    @staticmethod
    def to_final_label(x: str) -> FinalLabel:
        v = str(x).strip().lower()
        if v in ("supported", "support", "supports"):
            return "Supported"
        if v in ("refuted", "refute", "refutes"):
            return "Refuted"
        return "Not Enough Evidence"

    def chat(self, system_prompt: str, user_prompt: str, temperature: Optional[float] = None, top_p: Optional[float] = None) -> str:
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
    def as_list_of_text(items: Any) -> List[str]:
        if not isinstance(items, list):
            return []
        out: List[str] = []
        for item in items:
            if isinstance(item, str):
                txt = item.strip()
            elif isinstance(item, dict):
                txt = json.dumps(item, ensure_ascii=False)
            else:
                txt = str(item).strip()
            if txt:
                out.append(txt)
        return out

    @staticmethod
    def parse_json_or_default(raw: str, default: Dict[str, Any]) -> Dict[str, Any]:
        try:
            parsed = extract_json(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return dict(default)

    @staticmethod
    def _safe_list(raw: Any) -> List[str]:
        if isinstance(raw, list):
            return [str(x).strip() for x in raw if str(x).strip()]
        return []

    def build_initial_evidence(self, example: Dict[str, Any]) -> List[str]:
        docs = self.as_list_of_text(example.get("doc_associated", []))
        merged: List[str] = []
        seen = set()
        for txt in docs:
            key = txt[:300]
            if key not in seen:
                merged.append(txt)
                seen.add(key)
            if len(merged) >= self.max_docs:
                break
        if merged:
            return merged

        fallback = normalize_docs(example, self.max_docs, self.max_chars)
        if fallback:
            chunks = [c.strip() for c in fallback.split("[DOC ") if c.strip()]
            return [c[: self.max_chars] for c in chunks[: self.max_docs]]
        return []

    def make_initial_state(self, example: Dict[str, Any]) -> FactCheckState:
        initial_evidence = list(self.build_initial_evidence(example))
        return {
            "claim": str(example.get("claim", "")),
            "evidence": initial_evidence,
            "initial_evidence": list(initial_evidence),
            "web_evidence": [],
            "web_sources_used": [],
            "web_failed": False,
            "normalized": {},
            "retrieved_evidence": [],
            "evidence_pool": list(initial_evidence),
            "grounded_facts": [],
            "decision": {
                "label": "Not Enough Evidence",
                "confidence": 0.5,
                "rationale": "Initial placeholder decision before normalization/search.",
                "bridges_used": [],
                "missing_slots": [],
                "need_search": False,
            },
            "proposer_draft": "",
            "verifier_report": {},
            "critic_report": {},
            "final_label": "Not Enough Evidence",
            "confidence": 0.0,
            "need_search": False,
            "search_iter": 0,
            "max_iter": self.max_iter,
            "judge_rationale": "",
        }

    # Node functions
    def proposer_node(self, state: FactCheckState) -> FactCheckState:
        claim = state.get("claim", "")
        evidence = state.get("evidence", [])
        evidence_block = "\n".join([f"- {e}" for e in evidence[: self.max_docs]]) or "(no evidence provided)"
        system_prompt = (
            "You are a proposer for fact-checking.\n"
            "Generate an initial hypothesis and summarize the most relevant evidence.\n"
            "Return strict JSON only."
        )
        user_prompt = f"""Claim:
{claim}

Evidence:
{evidence_block}

Return JSON:
{{
  "hypothesis": "short initial stance",
  "evidence_summary": "concise summary of strongest evidence"
}}"""
        raw = self.chat(system_prompt, user_prompt)
        parsed = self.parse_json_or_default(
            raw,
            {
                "hypothesis": "Insufficient confidence without deeper verification.",
                "evidence_summary": "No structured draft available.",
            },
        )
        draft = (
            f"Hypothesis: {parsed.get('hypothesis', '')}\n"
            f"Evidence summary: {parsed.get('evidence_summary', '')}"
        ).strip()
        return {"proposer_draft": draft}

    def claim_normalizer_node(self, state: FactCheckState) -> FactCheckState:
        claim = state.get("claim", "")
        system_prompt = (
            "You normalize scientific/news claims for downstream fact-checking.\n"
            "Return strict JSON only."
        )
        user_prompt = f"""Claim:
{claim}

Return JSON:
{{
  "normalized_claim": "clarified claim",
  "claim_core": "minimal nucleus that could be contradicted directly",
  "claim_type": "causal|descriptive|temporal|comparative|other",
  "strength": "risk_trend|absolute|temporal_specific",
  "atomic_subclaims": ["..."],
  "key_terms": ["..."],
  "what_would_count_as_support": ["..."],
  "what_would_count_as_refute": ["..."]
}}"""
        raw = self.chat(system_prompt, user_prompt)
        normalized = self.parse_json_or_default(
            raw,
            {
                "normalized_claim": claim,
                "claim_core": claim,
                "claim_type": "other",
                "strength": "risk_trend",
                "atomic_subclaims": [claim] if claim else [],
                "key_terms": self._safe_list(claim.split())[:8],
                "what_would_count_as_support": ["Evidence of mechanism/trend consistent with claim core."],
                "what_would_count_as_refute": ["Direct contradiction of claim core."],
            },
        )
        # Normalize schema shape.
        normalized["atomic_subclaims"] = self._safe_list(normalized.get("atomic_subclaims"))
        normalized["key_terms"] = self._safe_list(normalized.get("key_terms"))
        normalized["what_would_count_as_support"] = self._safe_list(normalized.get("what_would_count_as_support"))
        normalized["what_would_count_as_refute"] = self._safe_list(normalized.get("what_would_count_as_refute"))

        decision = dict(state.get("decision", {}))
        decision.setdefault("label", "Not Enough Evidence")
        decision.setdefault("confidence", 0.5)
        decision.setdefault("rationale", "Need evidence grounding.")
        decision.setdefault("bridges_used", [])
        decision["missing_slots"] = []
        decision["need_search"] = False

        return {"normalized": normalized, "decision": decision}

    def web_search_node(self, state: FactCheckState) -> FactCheckState:
        claim = state.get("claim", "")
        search_iter = int(state.get("search_iter", 0))
        decision = state.get("decision", {}) if isinstance(state.get("decision"), dict) else {}
        normalized = state.get("normalized", {}) if isinstance(state.get("normalized"), dict) else {}
        initial_evidence = list(state.get("initial_evidence", []))

        missing_slots = self._safe_list(decision.get("missing_slots"))
        key_terms = self._safe_list(normalized.get("key_terms"))
        queries: List[str] = []
        queries.extend(missing_slots[:2])
        if key_terms:
            queries.append(" ".join(key_terms[:6]))
        if not queries:
            queries.append(claim)
        # Deduplicate/clean queries
        q_seen = set()
        clean_queries: List[str] = []
        for q in queries:
            qq = str(q).strip()
            if not qq:
                continue
            key = qq.lower()
            if key not in q_seen:
                clean_queries.append(qq)
                q_seen.add(key)
        if not clean_queries:
            clean_queries = [claim]

        retrieved = list(state.get("retrieved_evidence", []))
        web_sources_used = list(state.get("web_sources_used", []))
        web_failed = bool(state.get("web_failed", False))

        for q in clean_queries[:4]:
            provider_state = {
                "search_timeout": self.search_timeout,
                "web_sources_used": list(web_sources_used),
            }
            fetched = multi_source_search(q, provider_state)
            web_sources_used = list(provider_state.get("web_sources_used", web_sources_used))
            if not fetched:
                web_failed = True
                continue

            for item in fetched[: self.search_k]:
                title = str(item.get("title", "")).strip()
                text = str(item.get("text", "")).strip()
                source = str(item.get("source", "")).strip()
                source_type = str(item.get("source_type", "web")).strip() or "web"
                if not text:
                    continue
                retrieved.append(
                    {
                        "title": title,
                        "text": text,
                        "source": source,
                        "source_type": source_type,
                    }
                )
                if len(retrieved) >= self.search_k * 3:
                    break
            if len(retrieved) >= self.search_k * 3:
                break

        # lightweight dedupe
        seen = set()
        dedup_retrieved: List[Dict[str, str]] = []
        for it in retrieved:
            key = (it.get("title", "")[:100] + "|" + it.get("text", "")[:200]).lower()
            if key not in seen:
                dedup_retrieved.append(it)
                seen.add(key)

        # Build explicit pool for grounder: initial evidence + retrieved web evidence.
        evidence_pool: List[Dict[str, str]] = []
        for i, txt in enumerate(initial_evidence):
            evidence_pool.append(
                {
                    "title": f"initial_evidence_{i+1}",
                    "text": str(txt),
                    "source_type": "initial_dataset",
                }
            )
        evidence_pool.extend(dedup_retrieved)

        return {
            "initial_evidence": initial_evidence,
            "retrieved_evidence": dedup_retrieved,
            "evidence_pool": evidence_pool,
            "search_iter": search_iter + 1,
            "web_sources_used": web_sources_used,
            "web_failed": web_failed and len(dedup_retrieved) == 0,
        }

    def grounder_node(self, state: FactCheckState) -> FactCheckState:
        normalized = state.get("normalized", {}) if isinstance(state.get("normalized"), dict) else {}
        initial_evidence = list(state.get("initial_evidence", []))
        retrieved = list(state.get("retrieved_evidence", []))
        # ALWAYS rebuild pool from initial + retrieved to prevent losing initial evidence.
        evidence_pool = (
            [{"title": f"initial_evidence_{i+1}", "text": str(txt), "source_type": "initial_dataset"} for i, txt in enumerate(initial_evidence)]
            + retrieved
        )
        state["evidence_pool"] = evidence_pool

        logger.debug(
            "GROUND INPUT initial=%s retrieved=%s pool=%s",
            len(state.get("initial_evidence", [])),
            len(state.get("retrieved_evidence", [])),
            len(state.get("evidence_pool", [])),
        )

        if len(evidence_pool) == 0:
            logger.warning("NO EVIDENCE PASSED TO GROUNDER")
        else:
            logger.debug("[TRACE][grounder_input] first_2_snippets:")
            for i, snip in enumerate(evidence_pool[:2], 1):
                title = str(snip.get("title", "")) if isinstance(snip, dict) else ""
                text = str(snip.get("text", "")) if isinstance(snip, dict) else str(snip)
                logger.debug("  %s. title=%s text=%s", i, title[:120], text[:220])

        evidence_block = json.dumps(evidence_pool[: self.max_docs], ensure_ascii=False)
        system_prompt = (
            "You are a strict evidence grounder.\n"
            "Extract only explicit facts from evidence snippets. No inference.\n"
            "Return strict JSON only."
        )
        user_prompt = f"""Normalized claim:
{json.dumps(normalized, ensure_ascii=False)}

Evidence pool:
{evidence_block}

Return JSON:
{{
  "grounded_facts": [
    {{
      "fact": "explicit statement",
      "source_title": "title",
      "source_type": "source",
      "supports_core": true,
      "refutes_core": false
    }}
  ]
}}"""
        raw = self.chat(system_prompt, user_prompt)
        parsed = self.parse_json_or_default(raw, {"grounded_facts": []})
        facts = parsed.get("grounded_facts", [])
        if not isinstance(facts, list):
            facts = []
        normalized_facts: List[Dict[str, Any]] = []
        for f in facts[:50]:
            if not isinstance(f, dict):
                continue
            normalized_facts.append(
                {
                    "fact": str(f.get("fact", "")).strip(),
                    "source_title": str(f.get("source_title", "")).strip(),
                    "source_type": str(f.get("source_type", "")).strip(),
                    "supports_core": bool(f.get("supports_core", False)),
                    "refutes_core": bool(f.get("refutes_core", False)),
                }
            )

        logger.debug("GROUNDED FACTS: %s", len(normalized_facts))
        return {"grounded_facts": normalized_facts, "evidence_pool": evidence_pool}

    def decider_node(self, state: FactCheckState) -> FactCheckState:
        normalized = state.get("normalized", {}) if isinstance(state.get("normalized"), dict) else {}
        grounded_facts = state.get("grounded_facts", [])
        search_iter = int(state.get("search_iter", 0))
        max_iter = int(state.get("max_iter", self.max_iter))

        system_prompt = (
            "You are a fact-checking decider.\n"
            "Apply only these rules:\n"
            "R1=REFUTE if direct contradiction of claim core.\n"
            "R2=SUPPORT if reasonable causal chain aligns with claim strength "
            "(if strength=risk_trend, do NOT require strict timeline/numeric proof).\n"
            "R3=NEI only if key entity/mechanism slots are missing and no bridge A->B->C can be built.\n"
            "Set need_search=True only when a concrete slot is missing.\n"
            "Return strict JSON."
        )
        user_prompt = f"""Normalized claim:
{json.dumps(normalized, ensure_ascii=False)}

Grounded facts (explicit only):
{json.dumps(grounded_facts[:40], ensure_ascii=False)}

Return JSON:
{{
  "label": "Supported|Refuted|Not Enough Evidence",
  "confidence": 0.0,
  "rationale": "brief",
  "bridges_used": ["A->B->C ..."],
  "missing_slots": ["concrete slot"],
  "need_search": false
}}"""
        raw = self.chat(system_prompt, user_prompt)
        parsed = self.parse_json_or_default(
            raw,
            {
                "label": "Not Enough Evidence",
                "confidence": 0.5,
                "rationale": "Fallback decider output due to parsing issue.",
                "bridges_used": [],
                "missing_slots": ["missing direct evidence"],
                "need_search": True,
            },
        )

        label = self.to_final_label(parsed.get("label", "Not Enough Evidence"))
        confidence = self.clip01(float(parsed.get("confidence", 0.5)))
        bridges = self._safe_list(parsed.get("bridges_used"))
        missing_slots = self._safe_list(parsed.get("missing_slots"))
        need_search = bool(parsed.get("need_search", False))

        # Enforce: need_search only when a concrete slot is missing.
        if need_search and not missing_slots:
            need_search = False
        if search_iter >= max_iter:
            need_search = False

        # Quick safety override for strong explicit contradiction/support flags.
        supports = sum(1 for f in grounded_facts if isinstance(f, dict) and f.get("supports_core"))
        refutes = sum(1 for f in grounded_facts if isinstance(f, dict) and f.get("refutes_core"))
        if refutes > 0:
            label = "Refuted"
            confidence = max(confidence, 0.65)
            need_search = False
            missing_slots = []
        elif supports > 1 and label == "Not Enough Evidence" and normalized.get("strength") == "risk_trend":
            label = "Supported"
            confidence = max(confidence, 0.6)
            need_search = False
            missing_slots = []

        decision = {
            "label": label,
            "confidence": confidence,
            "rationale": str(parsed.get("rationale", "")).strip(),
            "bridges_used": bridges,
            "missing_slots": missing_slots,
            "need_search": need_search,
        }
        # Keep compatibility field.
        verifier_report = {
            "provisional_verdict": label,
            "rationale": decision["rationale"],
            "need_search": need_search,
            "missing_slots": missing_slots,
            "search_iter": search_iter,
        }
        return {"decision": decision, "need_search": need_search, "verifier_report": verifier_report}

    def calibrator_node(self, state: FactCheckState) -> FactCheckState:
        normalized = state.get("normalized", {}) if isinstance(state.get("normalized"), dict) else {}
        decision = dict(state.get("decision", {}))
        grounded_facts = state.get("grounded_facts", [])

        strength = str(normalized.get("strength", "")).strip().lower()
        label = self.to_final_label(decision.get("label", "Not Enough Evidence"))
        rationale = str(decision.get("rationale", "")).lower()

        threat_terms = ("threat", "endanger", "risk", "extinction", "decline", "vulnerable")
        has_threat_evidence = any(
            any(t in str(f.get("fact", "")).lower() for t in threat_terms)
            for f in grounded_facts
            if isinstance(f, dict)
        )
        lacks_numbers_pattern = any(tok in rationale for tok in ("no numbers", "no timeline", "insufficient quantitative", "lack of data"))

        if strength == "risk_trend" and label == "Not Enough Evidence" and has_threat_evidence and lacks_numbers_pattern:
            decision["label"] = "Supported"
            decision["confidence"] = 0.6
            decision["rationale"] = (
                "Calibrator override: entailment benchmark supports risk-trend claim with threat/endangerment evidence; "
                "strict scientific proof thresholds (exact numbers/timelines) are not required for this claim strength."
            )
            decision["need_search"] = False
            decision["missing_slots"] = []

        return {"decision": decision, "need_search": bool(decision.get("need_search", False))}

    def critic_node(self, state: FactCheckState) -> FactCheckState:
        claim = state.get("claim", "")
        decision = state.get("decision", {})
        normalized = state.get("normalized", {})
        grounded_facts = state.get("grounded_facts", [])

        system_prompt = (
            "You are an auditor critic.\n"
            "Audit for source conflict/cherry-picking/inferential leaps.\n"
            "You MUST NOT force NEI due to missing data.\n"
            "Only return confidence adjustment in [-0.1, 0.1].\n"
            "Return strict JSON only."
        )
        user_prompt = f"""Claim:
{claim}

Normalized:
{json.dumps(normalized, ensure_ascii=False)}

Decision:
{json.dumps(decision, ensure_ascii=False)}

Grounded facts:
{json.dumps(grounded_facts[:40], ensure_ascii=False)}

Return JSON:
{{
  "conflicts": ["..."],
  "cherry_picking_risk": "low|medium|high",
  "inferential_leaps": ["..."],
  "assessment": "brief synthesis",
  "confidence_adjustment": -0.05
}}"""
        raw = self.chat(system_prompt, user_prompt)
        parsed = self.parse_json_or_default(
            raw,
            {
                "conflicts": [],
                "cherry_picking_risk": "medium",
                "inferential_leaps": [],
                "assessment": "Fallback critic output.",
                "confidence_adjustment": 0.0,
            },
        )
        adj = float(parsed.get("confidence_adjustment", 0.0))
        if adj > 0.1:
            adj = 0.1
        if adj < -0.1:
            adj = -0.1
        report = {
            "conflicts": self._safe_list(parsed.get("conflicts")),
            "cherry_picking_risk": str(parsed.get("cherry_picking_risk", "medium")),
            "inferential_leaps": self._safe_list(parsed.get("inferential_leaps")),
            "assessment": str(parsed.get("assessment", "")),
            "confidence_adjustment": adj,
        }
        return {"critic_report": report}

    def judge_node(self, state: FactCheckState) -> FactCheckState:
        decision = state.get("decision", {}) if isinstance(state.get("decision"), dict) else {}
        critic = state.get("critic_report", {}) if isinstance(state.get("critic_report"), dict) else {}

        label = self.to_final_label(decision.get("label", "Not Enough Evidence"))
        base_conf = self.clip01(float(decision.get("confidence", 0.5)))
        adj = float(critic.get("confidence_adjustment", 0.0))
        if adj > 0.1:
            adj = 0.1
        if adj < -0.1:
            adj = -0.1
        final_conf = self.clip01(base_conf + adj)

        rationale = str(decision.get("rationale", "")).strip()
        if critic.get("assessment"):
            rationale = f"{rationale}\nAuditor: {critic.get('assessment')}".strip()

        initial_count = len(state.get("initial_evidence", []))
        retrieved_count = len(state.get("retrieved_evidence", []))
        grounded_count = len(state.get("grounded_facts", []))
        logger.debug(
            "[TRACE][pipeline_summary] initial_evidence_count=%s retrieved_evidence_count=%s grounded_facts_count=%s final_label=%s",
            initial_count,
            retrieved_count,
            grounded_count,
            label,
        )

        return {
            "final_label": label,
            "confidence": final_conf,
            "judge_rationale": rationale,
        }

    # Router logic
    def route_after_decider(self, state: FactCheckState) -> str:
        decision = state.get("decision", {}) if isinstance(state.get("decision"), dict) else {}
        need_search = bool(decision.get("need_search", False))
        search_iter = int(state.get("search_iter", 0))
        max_iter = int(state.get("max_iter", self.max_iter))
        if need_search and search_iter < max_iter:
            return "web_search"
        return "critic"

