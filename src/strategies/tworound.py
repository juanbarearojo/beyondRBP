"""
Two-round deliberation + vote fact-checking strategy.

Round 1 (deliberation):
- Each role-agent writes ONE short paragraph (max ~5 lines) stating its position and may refute earlier agents.
- No JSON required here; it's free-form but short.

Round 2 (vote):
- Each role-agent sees claim + docs + the full deliberation log.
- Each outputs strict JSON: {"label": "...", "confidence": 0.0, "rationale": "..."}.

Then we aggregate the 5 votes with a selectable fusion operator (majority, avg, max, probsum, owa, etc.).
"""

from typing import Dict, Any, List, Optional, Literal
from collections import Counter

from src.core import DeepSeekClient, extract_json, normalize_docs, normalize_label


FusionOp = Literal[
    "majority",
    "avg",
    "max",
    "probsum",
    "owa",
    "owa_conflict_penalty",
    "owa_conservative",
]


class TwoRoundDeliberationStrategy:
    BASE_INSTRUCTIONS_VOTE = """You are a scientific fact-checker.

Given a claim and supporting documents, determine if the claim is:
- SUPPORT: The evidence clearly confirms the claim
- REFUTE: The evidence clearly contradicts the claim
- NOT_ENOUGH_INFO: There is insufficient evidence to make a determination

Respond ONLY with valid JSON, no extra text:
{"label": "SUPPORT|REFUTE|NOT_ENOUGH_INFO", "confidence": 0.0, "rationale": "brief"}"""

    BASE_INSTRUCTIONS_DELIB = """You are a scientific fact-checker.

You will see a claim and documents, and possibly prior agents' arguments.
Write ONE short paragraph (max 5 lines) stating:
- your tentative stance (SUPPORT/REFUTE/NOT_ENOUGH_INFO) and why,
- and, if relevant, a brief refutation/correction of earlier arguments.

Do NOT output JSON. Be concise."""

    ROLE_PROMPTS = [
        # Role 0: Literal textual verifier
        """ROLE: Literal textual verifier.
Your task is to determine whether the claim is explicitly supported or contradicted by the documents.
Rely only on clear textual entailment or explicit contradiction.
Paraphrases are allowed, but do not perform multi-step inference.
If the key elements of the claim are not directly present, choose NOT_ENOUGH_INFO.
If you choose SUPPORT or REFUTE, include a key_fact (1-2 sentences from the documents).""",

        # Role 1: Semantic inference supporter
        """ROLE: Semantic inference supporter.
Evaluate whether the documents reasonably imply the claim through logical or semantic inference.
You may perform moderate inference (causal, quantitative, temporal, or definitional),
as long as it is grounded in the text.
If the documents make the claim reasonably true, choose SUPPORT.
If they make it clearly false, choose REFUTE.
Only choose NOT_ENOUGH_INFO if the claim cannot be reasonably inferred or contradicted.
If you choose SUPPORT or REFUTE, include a key_fact (1-2 sentences from the documents).""",

        # Role 2: Active refutation analyst
        """ROLE: Active refutation analyst.
Actively search for logical, semantic, numerical, temporal, or scope-based contradictions.
The contradiction does not need to be word-for-word.
If the documents imply that the claim overstates, misrepresents, or conflicts with the evidence,
choose REFUTE.
If they reasonably support it, choose SUPPORT.
Only use NOT_ENOUGH_INFO when neither support nor contradiction can be established.
If you choose SUPPORT or REFUTE, include a key_fact (1-2 sentences from the documents).""",

        # Role 3: Claim coverage analyst
        """ROLE: Claim coverage analyst.
Decompose the claim into its essential components and verify whether each component
is supported or contradicted by the documents.
If all essential components are supported, choose SUPPORT.
If any essential component is contradicted, choose REFUTE.
If some components are missing or unaddressed, choose NOT_ENOUGH_INFO.
If you choose SUPPORT or REFUTE, include a key_fact (1-2 sentences from the documents).""",

        # Role 4: Global coherence evaluator
        """ROLE: Global coherence evaluator.
Assess the overall coherence between the claim and the full set of documents.
Consider the broader narrative and consistency across sources.
If the documents as a whole align with the claim's meaning, choose SUPPORT.
If they collectively contradict its main idea, choose REFUTE.
If the global picture does not clearly support or contradict the claim, choose NOT_ENOUGH_INFO.
If you choose SUPPORT or REFUTE, include a key_fact (1-2 sentences from the documents)."""
    ]

    LABELS = ["SUPPORT", "REFUTE", "NOT_ENOUGH_INFO"]

    def __init__(
        self,
        client: DeepSeekClient,
        num_votes: int = 5,
        max_docs: int = 6,
        max_chars: int = 6000,
        retries: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        role_prompts: Optional[List[str]] = None,
        # aggregation
        fusion_op: FusionOp = "majority",
        owa_weights: Optional[List[float]] = None,
        conflict_lambda: float = 0.5,
        conflict_tau: float = 0.5,
    ):
        self.client = client
        self.num_votes = num_votes
        self.max_docs = max_docs
        self.max_chars = max_chars
        self.retries = retries
        self.temperature = temperature
        self.top_p = top_p
        self.role_prompts = role_prompts if role_prompts is not None else list(self.ROLE_PROMPTS)

        self.fusion_op = fusion_op
        self.conflict_lambda = float(conflict_lambda)
        self.conflict_tau = float(conflict_tau)

        if owa_weights is None:
            self.owa_weights = self._default_owa_weights(num_votes)
        else:
            self.owa_weights = self._normalize_weights(list(owa_weights))
            if len(self.owa_weights) != num_votes:
                raise ValueError(f"owa_weights must have length={num_votes}")

    # -----------------------
    # small math helpers
    # -----------------------
    @staticmethod
    def _clip01(x: float) -> float:
        return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

    @staticmethod
    def _normalize_weights(w: List[float]) -> List[float]:
        w = [float(x) for x in w]
        s = sum(w)
        if s <= 0:
            raise ValueError("owa_weights must sum to > 0")
        return [x / s for x in w]

    @staticmethod
    def _default_owa_weights(n: int) -> List[float]:
        base = 0.65
        raw = [base**k for k in range(n)]
        s = sum(raw)
        return [x / s for x in raw]

    @staticmethod
    def _owa(values: List[float], weights: List[float]) -> float:
        vs = sorted([float(v) for v in values], reverse=True)
        return sum(w * v for w, v in zip(weights, vs))

    @staticmethod
    def _probsum(values: List[float]) -> float:
        prod = 1.0
        for v in values:
            v = float(v)
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            prod *= (1.0 - v)
        return 1.0 - prod

    def _vote_to_membership(self, label: str, conf: float) -> Dict[str, float]:
        """
        Better geometry than uniform residual (helps Climate-FEVER):
        - SUPPORT: mu(S)=c, mu(NEI)=1-c, mu(R)=0
        - REFUTE:  mu(R)=c, mu(NEI)=1-c, mu(S)=0
        - NEI:     mu(NEI)=c, mu(S)=mu(R)=(1-c)/2
        """
        label = normalize_label(str(label).upper())
        conf = self._clip01(float(conf))
        if label == "SUPPORT":
            return {"SUPPORT": conf, "REFUTE": 0.0, "NOT_ENOUGH_INFO": 1.0 - conf}
        if label == "REFUTE":
            return {"SUPPORT": 0.0, "REFUTE": conf, "NOT_ENOUGH_INFO": 1.0 - conf}
        r = (1.0 - conf) / 2.0
        return {"SUPPORT": r, "REFUTE": r, "NOT_ENOUGH_INFO": conf}

    def _system_prompt_round1(self, vote_idx: int) -> str:
        role = self.role_prompts[vote_idx % len(self.role_prompts)]
        return f"{self.BASE_INSTRUCTIONS_DELIB}\n\n{role}"

    def _system_prompt_round2(self, vote_idx: int) -> str:
        role = self.role_prompts[vote_idx % len(self.role_prompts)]
        return f"{self.BASE_INSTRUCTIONS_VOTE}\n\n{role}"

    def _fuse(self, memberships_per_vote: List[Dict[str, float]]) -> Dict[str, float]:
        op = self.fusion_op

        if op == "majority":
            # Majority on discrete labels (ignores confidence)
            raise RuntimeError("majority fusion handled separately")

        fused = {}
        for c in self.LABELS:
            vals = [self._clip01(mu.get(c, 0.0)) for mu in memberships_per_vote]
            if op == "avg":
                fused[c] = sum(vals) / max(1, len(vals))
            elif op == "max":
                fused[c] = max(vals) if vals else 0.0
            elif op == "probsum":
                fused[c] = self._probsum(vals)
            elif op in ("owa", "owa_conflict_penalty", "owa_conservative"):
                fused[c] = self._owa(vals, self.owa_weights)
            else:
                raise ValueError(f"Unknown fusion_op: {op}")

        conflict = min(fused["SUPPORT"], fused["REFUTE"])

        if op == "owa_conflict_penalty":
            fused_adj = dict(fused)
            fused_adj["SUPPORT"] = self._clip01(fused_adj["SUPPORT"] - self.conflict_lambda * conflict)
            fused_adj["REFUTE"] = self._clip01(fused_adj["REFUTE"] - self.conflict_lambda * conflict)
            s = fused_adj["SUPPORT"] + fused_adj["REFUTE"] + fused_adj["NOT_ENOUGH_INFO"]
            if s > 0:
                fused = {k: v / s for k, v in fused_adj.items()}
            else:
                fused = {"SUPPORT": 0.0, "REFUTE": 0.0, "NOT_ENOUGH_INFO": 1.0}

        if op == "owa_conservative":
            if conflict > self.conflict_tau:
                fused = {"SUPPORT": 0.0, "REFUTE": 0.0, "NOT_ENOUGH_INFO": 1.0}

        return fused

    def predict(self, example: Dict[str, Any]) -> Dict[str, Any]:
        claim = example.get("claim", "")
        docs = normalize_docs(example, self.max_docs, self.max_chars)

        # -----------------------
        # Round 1: deliberation
        # -----------------------
        deliberation_msgs: List[str] = []
        roles_used: List[str] = []

        for i in range(self.num_votes):
            sys_prompt = self._system_prompt_round1(i)
            roles_used.append(self.role_prompts[i % len(self.role_prompts)])

            prior = "\n\n".join(
                [f"[Agent {j}] {m}" for j, m in enumerate(deliberation_msgs)]
            ) if deliberation_msgs else "(none)"

            user_prompt = f"""Claim: {claim}

Documents:
{docs}

Prior agent arguments:
{prior}

Write your ONE short paragraph now."""

            text = ""
            for attempt in range(self.retries):
                try:
                    text = self.client.chat(sys_prompt, user_prompt, retries=self.retries)
                    text = (text or "").strip()
                    break
                except Exception:
                    if attempt == self.retries - 1:
                        text = "Stance: NOT_ENOUGH_INFO. (Failed to generate deliberation.)"
            deliberation_msgs.append(text)

        deliberation_log = "\n\n".join(
            [f"[Agent {i}] {m}" for i, m in enumerate(deliberation_msgs)]
        )

        # -----------------------
        # Round 2: final vote
        # -----------------------
        votes: List[str] = []
        vote_confs: List[float] = []
        rationales: List[str] = []
        raw_responses: List[str] = []
        memberships_per_vote: List[Dict[str, float]] = []

        for i in range(self.num_votes):
            sys_prompt = self._system_prompt_round2(i)
            user_prompt = f"""Claim: {claim}

Documents:
{docs}

Team deliberation (Round 1):
{deliberation_log}

Now cast your FINAL vote as JSON."""
            llm_raw = ""
            label = "NOT_ENOUGH_INFO"
            conf = 0.0
            rat = ""

            for attempt in range(self.retries):
                try:
                    llm_raw = self.client.chat(sys_prompt, user_prompt, retries=self.retries)
                    result = extract_json(llm_raw)

                    label = normalize_label(str(result.get("label", "NOT_ENOUGH_INFO")).upper())
                    conf_val = result.get("confidence", 0.0)
                    try:
                        conf = float(conf_val)
                    except Exception:
                        conf = 0.0
                    conf = self._clip01(conf)
                    rat = str(result.get("rationale", ""))
                    break
                except Exception:
                    if attempt == self.retries - 1:
                        label = "NOT_ENOUGH_INFO"
                        conf = 0.0
                        rat = "Failed to parse LLM response"

            mu = self._vote_to_membership(label, conf)

            votes.append(label)
            vote_confs.append(conf)
            rationales.append(rat)
            raw_responses.append(llm_raw)
            memberships_per_vote.append(mu)

        # -----------------------
        # Aggregate
        # -----------------------
        if self.fusion_op == "majority":
            vote_counts = Counter(votes)
            final_label = vote_counts.most_common(1)[0][0]
            fused = None
            conflict = None
        else:
            fused = self._fuse(memberships_per_vote)
            conflict = min(float(fused["SUPPORT"]), float(fused["REFUTE"]))
            final_label = max(self.LABELS, key=lambda c: fused.get(c, 0.0))

        # rationale: pick the highest-confidence vote that matches final_label
        final_rationale = ""
        best_conf = -1.0
        for v, c, r in zip(votes, vote_confs, rationales):
            if v == final_label and c >= best_conf:
                best_conf = c
                final_rationale = r
        if not final_rationale:
            # fallback: max confidence overall
            idx = max(range(len(vote_confs)), key=lambda k: vote_confs[k]) if vote_confs else None
            final_rationale = rationales[idx] if idx is not None else ""

        out = {
            "pred_label": final_label,
            "pred_rationale": final_rationale,
            "round1_deliberation": deliberation_msgs,
            "round1_log": deliberation_log,
            "llm_raw": raw_responses,
            "votes": votes,
            "vote_confidences": vote_confs,
            "memberships_per_vote": memberships_per_vote,
            "roles_used": roles_used,
            "decoding": {"temperature": self.temperature, "top_p": self.top_p},
            "fusion": {
                "op": self.fusion_op,
                "owa_weights": self.owa_weights,
                "conflict_lambda": self.conflict_lambda,
                "conflict_tau": self.conflict_tau,
            },
        }
        if fused is not None:
            out["fused_memberships"] = fused
            out["conflict"] = conflict
        else:
            out["vote_counts"] = dict(Counter(votes))

        return out