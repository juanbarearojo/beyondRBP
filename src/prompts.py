"""Prompt builders for dataset-aware fact-checking strategies."""

from __future__ import annotations

from typing import Sequence


def build_naive_system_prompt(
    labels: Sequence[str],
    domain_name: str,
    third_label_description: str,
) -> str:
    third_label = labels[2]
    return f"""You are a {domain_name} fact-checker.

Given a claim and supporting documents, determine if the claim is:
- SUPPORT: The evidence clearly confirms the claim
- REFUTE: The evidence clearly contradicts the claim
- {third_label}: {third_label_description}

Respond ONLY with valid JSON, no extra text:
{{"label": "SUPPORT|REFUTE|{third_label}", "rationale": "brief explanation"}}"""


def build_fuzzy_base_instructions(
    third_label: str,
    domain_name: str,
    third_label_description: str,
) -> str:
    return f"""You are a {domain_name} fact-checker.

Your goal is to determine whether the provided documents make the claim
scientifically supported, contradicted, or inconclusive. Use a SEMANTIC and SCIENTIFIC interpretation of the evidence.
Do NOT rely on strict word matching.

Labels:

SUPPORT:
The overall scientific meaning of the documents reasonably supports the claim,
even if not stated word-for-word. Moderate inference is allowed.

REFUTE:
The documents contradict the claim OR show that the claim is misleading,
overstated, or scientifically inaccurate.

{third_label}:
{third_label_description}

IMPORTANT PRINCIPLES:

- Scientific evidence is often indirect but sufficient.
- Paraphrased or equivalent scientific meaning counts as support.
- Do NOT default to {third_label} just because wording differs.
- Use reasonable scientific inference.
- Prefer SUPPORT or REFUTE when evidence points clearly in one direction.

MANDATORY INTERNAL REASONING (do silently):
1. Identify the main scientific assertion of the claim.
2. Compare with overall meaning of documents.
3. Decide whether a reasonable scientific reader would accept the claim as:
   supported, contradicted, or inconclusive.

Respond ONLY with valid JSON:

{{
  "label": "SUPPORT|REFUTE|{third_label}",
  "rationale": "brief scientific justification",
  "confidence": 0.0,
  "key_fact": "optional short evidence snippet"
}}

Confidence guide:
0.90-1.00 -> strong explicit support/contradiction
0.70-0.89 -> clear semantic support/contradiction
0.40-0.69 -> moderate evidence
0.10-0.39 -> weak evidence"""


def build_fuzzy_role_prompts(third_label: str) -> list[str]:
    return [
        f"""ROLE: Scientific textual entailment verifier.

Determine whether the claim is supported or contradicted by the documents
through explicit statements or clear scientific paraphrases.

Guidelines:

- Exact wording is NOT required.
- Scientifically equivalent statements count as support.
- If documents clearly express the same meaning -> SUPPORT.
- If documents express the opposite meaning -> REFUTE.

Use {third_label} only if:
- documents do not establish support or contradiction
- or the evidence is not decisive for the claim.

Do NOT reject support merely because wording differs.
Focus on scientific meaning and equivalence.""",
        f"""ROLE: Core claim meaning and coverage evaluator.

Focus on the central scientific meaning of the claim,
not minor details or wording.

Process:
1. Identify the main scientific assertion of the claim.
2. Determine whether documents support or contradict that core meaning.

SUPPORT:
If the core scientific idea of the claim is supported,
even if some details are simplified.

REFUTE:
If the core scientific idea is contradicted.

{third_label}:
Only if the evidence does not decide the main idea.

Do NOT require every minor detail to be supported.
Focus on the central scientific conclusion.""",
        f"""ROLE: Semantic scientific inference evaluator.

Evaluate whether the documents logically and scientifically imply the claim.

You may use moderate scientific inference:
- causal reasoning
- general scientific knowledge implied by documents
- multi-step reasoning grounded in text

SUPPORT if:
A reasonable scientific reader would conclude the claim is true based on
the overall meaning of the documents.

REFUTE if:
A reasonable scientific reader would conclude the claim is false or misleading.

{third_label} only if:
The evidence does not clearly support or contradict the claim.

Do NOT require perfect or literal matches.
Scientific implication is sufficient.""",
        f"""ROLE: Scientific refutation and misleading-claim detector.

Actively look for ways the claim could be incorrect, exaggerated,
or scientifically misleading.

REFUTE if:
- documents contradict the claim
- claim overstates certainty or magnitude
- claim implies causation not supported
- claim misrepresents scientific consensus
- claim generalizes beyond evidence

SUPPORT if:
documents clearly align with the claim's scientific meaning.

{third_label} only if:
documents provide no decisive evidence either way.

Be decisive. Prefer REFUTE when evidence clearly conflicts with claim meaning.""",
        f"""ROLE: Global scientific coherence and consensus evaluator.

Assess the overall scientific conclusion suggested by all documents together.

SUPPORT if:
The overall direction of evidence supports the claim's scientific meaning.

REFUTE if:
The overall direction of evidence contradicts the claim or shows it is misleading.

{third_label} only if:
The documents provide no clear direction.

If most evidence points one way, follow the dominant scientific conclusion.
Do not be overly cautious.
Scientific claims are often supported by converging partial evidence.""",
    ]


def build_fuzzy_arbiter_prompt(third_label: str) -> str:
    return f"""ROLE: Conflict Arbiter.
You are an expert fact-checker resolving conflicting or uncertain judgments from specialized agents.

Respond with ONLY valid JSON:
{{
  "label": "SUPPORT|REFUTE|{third_label}",
  "rationale": "clear conflict resolution summary",
  "confidence": 0.0
}}"""
