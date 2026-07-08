"""
Unified fuzzy fact-checking strategy.

Design goals:
- Single runtime aggregation: OWA only.
- Arbiter policy controlled by `arbiter_mode`: off | conditional | always.
- Evidence assignment controlled by `evidence_mode`: shared | diverse.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

if __package__ in (None, ""):
    # Allow running this file directly from the repo root in debuggers/IDEs.
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.core import extract_json, normalize_docs, normalize_label
from src.labeling import DEFAULT_LABELS
from src.prompts import (
    build_fuzzy_arbiter_prompt,
    build_fuzzy_base_instructions,
    build_fuzzy_role_prompts,
)

logger = logging.getLogger(__name__)

ArbiterMode = Literal["off", "conditional", "always"]
EvidenceMode = Literal["shared", "diverse"]


class FuzzyFusionStrategy:
    """Unified fuzzy strategy with OWA aggregation and configurable arbitration."""

    LABELS = DEFAULT_LABELS

    def __init__(
        self,
        client: Any,
        num_votes: int = 5,
        max_docs: int = 10,
        max_chars: int = 100000,
        retries: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        role_prompts: Optional[List[str]] = None,
        owa_weights: Optional[List[float]] = None,
        arbiter_mode: ArbiterMode = "conditional",
        margin_threshold: float = 0.15,
        min_conflict_support_refute: float = 0.20,
        ordered_arbitration_eps: float = 0.12,
        evidence_mode: EvidenceMode = "shared",
        evidence_per_agent: int = 3,
        modulo_partition: bool = True,
        labels: Sequence[str] | None = None,
        domain_name: str = "scientific climate",
        third_label_description: str = (
            "Use ONLY when the documents genuinely lack relevant information to evaluate "
            "the claim, or when evidence is clearly insufficient."
        ),
    ):
        self.client = client
        self.num_votes = num_votes
        self.max_docs = max_docs
        self.max_chars = max_chars
        self.retries = retries
        self.temperature = temperature
        self.top_p = top_p
        self.labels = list(labels or self.LABELS)
        self.third_label = self.labels[2]
        self.domain_name = domain_name
        self.third_label_description = third_label_description
        self.role_prompts = (
            role_prompts if role_prompts is not None else build_fuzzy_role_prompts(self.third_label)
        )
        self.base_instructions = build_fuzzy_base_instructions(
            third_label=self.third_label,
            domain_name=self.domain_name,
            third_label_description=self.third_label_description,
        )
        self.arbiter_system_prompt = build_fuzzy_arbiter_prompt(self.third_label)

        self.arbiter_mode = arbiter_mode
        self.margin_threshold = float(margin_threshold)
        self.min_conflict_support_refute = float(min_conflict_support_refute)
        self.ordered_arbitration_eps = float(ordered_arbitration_eps)
        self.evidence_mode = evidence_mode
        self.evidence_per_agent = int(max(1, evidence_per_agent))
        self.modulo_partition = bool(modulo_partition)

        if owa_weights is None:
            self.owa_weights = self._default_owa_weights(num_votes)
        else:
            self.owa_weights = self._normalize_weights(list(owa_weights))
            if len(self.owa_weights) != num_votes:
                raise ValueError(f"owa_weights must have length={num_votes}, got {len(self.owa_weights)}")

    def _system_prompt_for_vote(self, vote_idx: int) -> str:
        role = self.role_prompts[vote_idx % len(self.role_prompts)]
        return f"{self.base_instructions}\n\n{role}"

    @staticmethod
    def _clip01(x: float) -> float:
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

    @staticmethod
    def _normalize_weights(w: List[float]) -> List[float]:
        w = [float(x) for x in w]
        s = sum(w)
        if s <= 0:
            raise ValueError("owa_weights must sum to > 0")
        return [x / s for x in w]

    @staticmethod
    def _default_owa_weights(n: int) -> List[float]:
        if n <= 0:
            raise ValueError("num_votes must be > 0")
        raw = []
        base = 0.65
        for k in range(n):
            raw.append(base**k)
        return FuzzyFusionStrategy._normalize_weights(raw)

    @staticmethod
    def _owa(values: List[float], weights: List[float]) -> float:
        vs = sorted((float(v) for v in values), reverse=True)
        return sum(w * v for w, v in zip(weights, vs))

    def _vote_to_membership(self, label: str, conf: float) -> Dict[str, float]:
        label = normalize_label(label.upper(), labels=self.labels)
        conf = self._clip01(float(conf))

        if label == "SUPPORT":
            return {"SUPPORT": conf, "REFUTE": 0.0, self.third_label: 1.0 - conf}

        if label == "REFUTE":
            return {"SUPPORT": 0.0, "REFUTE": conf, self.third_label: 1.0 - conf}

        return {"SUPPORT": 0.0, "REFUTE": 0.0, self.third_label: 1.0}

    def _compute_conflict(self, fused: Dict[str, float]) -> float:
        return min(float(fused.get("SUPPORT", 0.0)), float(fused.get("REFUTE", 0.0)))

    @staticmethod
    def _to_text_snippet(item: Any) -> str:
        if isinstance(item, str):
            return item.strip()
        if isinstance(item, dict):
            title = str(item.get("title", "")).strip()
            content = str(item.get("content", "")).strip()
            if title and content:
                return f"TITLE: {title}\nTEXT: {content}"
            if content:
                return content
            if title:
                return f"TITLE: {title}"
            return json.dumps(item, ensure_ascii=False)
        return str(item).strip()

    def _extract_docs_list(self, example: Dict[str, Any]) -> List[str]:
        raw_docs = example.get("doc_associated", [])
        if not isinstance(raw_docs, list):
            raw_docs = []

        docs: List[str] = []
        seen = set()
        for item in raw_docs:
            text = self._to_text_snippet(item)
            if not text:
                continue
            key = text[:300]
            if key in seen:
                continue
            seen.add(key)
            docs.append(text)
            if len(docs) >= self.max_docs:
                break
        return docs

    def _format_docs_block(self, docs: List[str]) -> str:
        if not docs:
            return ""
        out = []
        total_chars = 0
        for i, doc in enumerate(docs, 1):
            chunk = f"[DOC {i}]\n{doc}\n"
            if total_chars + len(chunk) > self.max_chars:
                break
            out.append(chunk)
            total_chars += len(chunk)
        return "\n".join(out).strip()

    def _docs_for_vote(self, all_docs: List[str], vote_idx: int) -> List[str]:
        if not all_docs:
            return []
        if self.evidence_mode == "shared":
            return list(all_docs[: self.max_docs])

        if self.modulo_partition:
            subset = [doc for j, doc in enumerate(all_docs) if (j % self.num_votes) == (vote_idx % self.num_votes)]
        else:
            start = (vote_idx * self.evidence_per_agent) % len(all_docs)
            subset = []
            for k in range(self.evidence_per_agent):
                subset.append(all_docs[(start + k) % len(all_docs)])

        if not subset:
            subset = list(all_docs)
        return subset[: self.evidence_per_agent]

    def _chat(self, system_prompt: str, user_prompt: str, temperature: float, top_p: float) -> str:
        try:
            return self.client.chat(
                system_prompt,
                user_prompt,
                retries=self.retries,
                temperature=temperature,
                top_p=top_p,
            )
        except TypeError:
            try:
                return self.client.chat(
                    system_prompt,
                    user_prompt,
                    retries=self.retries,
                    temperature=temperature,
                )
            except TypeError:
                return self.client.chat(
                    system_prompt,
                    user_prompt,
                    retries=self.retries,
                )

    @staticmethod
    def _extract_relevant_fragments(claim: str, docs_text: str, num_fragments: int = 2) -> str:
        claim_words = set(claim.lower().split())
        sentences = re.split(r"[.\n]+", docs_text)
        sentences = [s.strip() for s in sentences if s.strip()]
        scored = []
        for sent in sentences:
            sent_words = set(sent.lower().split())
            overlap = len(claim_words & sent_words)
            if overlap > 0:
                scored.append((overlap, sent))
        scored.sort(reverse=True, key=lambda x: x[0])
        fragments = [sent for _, sent in scored[:num_fragments]]
        return " ".join(fragments) if fragments else ""

    def _call_arbiter(
        self,
        claim: str,
        docs_text: str,
        votes: List[str],
        vote_confs: List[float],
        rationales: List[str],
        raw_responses: List[str],
        roles_used: List[str],
    ) -> Dict[str, Any]:
        fragments = self._extract_relevant_fragments(claim, docs_text, num_fragments=2)
        lines = []
        for i, (role, vote, conf, rationale, raw) in enumerate(zip(roles_used, votes, vote_confs, rationales, raw_responses)):
            key_fact = ""
            try:
                parsed = extract_json(raw)
                key_fact = str(parsed.get("key_fact", "")).strip()
            except Exception:
                key_fact = ""
            lines.append(f"Agent {i}: role={role}")
            lines.append(f"  label={vote} conf={conf:.2f}")
            lines.append(f"  rationale={rationale}")
            if key_fact:
                lines.append(f"  key_fact={key_fact}")
        block = "\n".join(lines)

        user_prompt = f"""Claim: {claim}

Relevant Evidence Fragments:
{fragments if fragments else "(none)"}

Documents:
{docs_text}

Agent responses:
{block}

Make the final deterministic decision."""

        raw = ""
        try:
            raw = self._chat(self.arbiter_system_prompt, user_prompt, temperature=0.0, top_p=1.0)
            result = extract_json(raw)
            label = normalize_label(str(result.get("label", self.third_label)), labels=self.labels)
            rationale = str(result.get("rationale", ""))
            conf = self._clip01(float(result.get("confidence", 0.5)))
            return {
                "arbiter_label": label,
                "arbiter_rationale": rationale,
                "arbiter_confidence": conf,
                "arbiter_raw": raw,
            }
        except Exception as e:
            return {
                "arbiter_label": self.third_label,
                "arbiter_rationale": f"Arbiter failed: {str(e)}",
                "arbiter_confidence": 0.0,
                "arbiter_raw": raw,
            }

    def predict(self, example: Dict[str, Any]) -> Dict[str, Any]:
        claim = str(example.get("claim", ""))
        all_docs = self._extract_docs_list(example)
        fallback_docs_text = normalize_docs(example, self.max_docs, self.max_chars)
        docs_for_arbiter = self._format_docs_block(all_docs) or fallback_docs_text

        votes: List[str] = []
        vote_confs: List[float] = []
        rationales: List[str] = []
        raw_responses: List[str] = []
        roles_used: List[str] = []
        memberships_per_vote: List[Dict[str, float]] = []
        docs_per_vote: List[int] = []

        for vote_idx in range(self.num_votes):
            pred_label = self.third_label
            pred_rationale = ""
            pred_conf = 0.0
            llm_raw = ""

            system_prompt = self._system_prompt_for_vote(vote_idx)
            roles_used.append(self.role_prompts[vote_idx % len(self.role_prompts)])
            selected_docs = self._docs_for_vote(all_docs, vote_idx)
            docs_per_vote.append(len(selected_docs))
            docs_text = self._format_docs_block(selected_docs) or fallback_docs_text

            user_prompt = f"""Claim: {claim}

Documents:
{docs_text}

Determine the relationship between the claim and documents."""

            for attempt in range(self.retries):
                try:
                    llm_raw = self._chat(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=self.temperature,
                        top_p=self.top_p,
                    )
                    result = extract_json(llm_raw)

                    label = result.get("label", self.third_label)
                    label = normalize_label(str(label).upper(), labels=self.labels)

                    conf = result.get("confidence", 0.0)
                    try:
                        conf = float(conf)
                    except Exception:
                        conf = 0.0
                    conf = self._clip01(conf)

                    pred_label = label
                    pred_conf = conf
                    pred_rationale = str(result.get("rationale", ""))
                    break
                except Exception as e:
                    if attempt == self.retries - 1:
                        logger.warning("Vote %s parse failed after retries: %s", vote_idx, str(e))
                        pred_label = self.third_label
                        pred_conf = 0.0
                        pred_rationale = f"Failed to parse LLM response after {self.retries} attempts."

            mu = self._vote_to_membership(pred_label, pred_conf)
            votes.append(pred_label)
            vote_confs.append(pred_conf)
            rationales.append(pred_rationale)
            raw_responses.append(llm_raw)
            memberships_per_vote.append(mu)

        fused = {}
        for c in self.labels:
            class_values = [mu.get(c, 0.0) for mu in memberships_per_vote]
            fused[c] = self._clip01(self._owa(class_values, self.owa_weights))

        conflict = self._compute_conflict(fused)
        sorted_labels = sorted(self.labels, key=lambda c: fused.get(c, 0.0), reverse=True)
        top_label = sorted_labels[0]
        second_label = sorted_labels[1] if len(sorted_labels) > 1 else self.third_label
        top_score = float(fused.get(top_label, 0.0))
        second_score = float(fused.get(second_label, 0.0))
        margin = top_score - second_score

        pred_label_pre_arbiter = top_label
        final_label = top_label
        final_rationale = ""

        arbitration = {
            "triggered": False,
            "reason": None,
            "arbiter_label": None,
            "arbiter_rationale": None,
            "arbiter_confidence": None,
            "arbiter_raw": None,
        }

        should_arbitrate = False
        reason = None
        if self.arbiter_mode == "always":
            should_arbitrate = True
            reason = "always_arbiter"
        elif self.arbiter_mode == "conditional":
            if (
                margin < self.margin_threshold
                and top_label in ("SUPPORT", "REFUTE")
                and min(float(fused.get("SUPPORT", 0.0)), float(fused.get("REFUTE", 0.0))) >= self.min_conflict_support_refute
            ):
                should_arbitrate = True
                reason = f"margin<{self.margin_threshold} with conflict gate"
            elif margin < self.ordered_arbitration_eps:
                should_arbitrate = True
                reason = f"ordered_arbitration margin<{self.ordered_arbitration_eps}"

        if should_arbitrate:
            arb = self._call_arbiter(
                claim=claim,
                docs_text=docs_for_arbiter,
                votes=votes,
                vote_confs=vote_confs,
                rationales=rationales,
                raw_responses=raw_responses,
                roles_used=roles_used,
            )
            final_label = arb["arbiter_label"]
            final_rationale = arb["arbiter_rationale"]
            arbitration = {
                "triggered": True,
                "reason": reason,
                "arbiter_label": arb["arbiter_label"],
                "arbiter_rationale": arb["arbiter_rationale"],
                "arbiter_confidence": arb["arbiter_confidence"],
                "arbiter_raw": arb["arbiter_raw"],
            }
        else:
            best_idx = None
            best_conf = -1.0
            for i, (v, conf, rat) in enumerate(zip(votes, vote_confs, rationales)):
                if v == final_label and conf >= best_conf:
                    best_conf = conf
                    best_idx = i
                    final_rationale = rat
            if not final_rationale and vote_confs:
                best_idx = max(range(len(vote_confs)), key=lambda i: vote_confs[i])
                final_rationale = rationales[best_idx] if best_idx is not None else ""

        return {
            "pred_label": final_label,
            "pred_label_pre_arbiter": pred_label_pre_arbiter,
            "pred_rationale": final_rationale,
            "llm_raw": raw_responses,
            "votes": votes,
            "vote_confidences": vote_confs,
            "memberships_per_vote": memberships_per_vote,
            "fused_memberships": fused,
            "conflict": conflict,
            "decision": {
                "top_label": top_label,
                "top_score": top_score,
                "second_label": second_label,
                "second_score": second_score,
                "margin": margin,
                "decision_rule": (
                    "always_arbiter"
                    if arbitration["triggered"] and self.arbiter_mode == "always"
                    else ("arbitration" if arbitration["triggered"] else "margin")
                ),
            },
            "arbitration": arbitration,
            "fusion": {
                "op": "owa",
                "owa_weights": self.owa_weights,
            },
            "roles_used": roles_used,
            "decoding": {"temperature": self.temperature, "top_p": self.top_p},
            "evidence_assignment": {
                "mode": self.evidence_mode,
                "evidence_per_agent": self.evidence_per_agent,
                "num_source_docs": len(all_docs),
                "docs_per_vote": docs_per_vote,
            },
        }
