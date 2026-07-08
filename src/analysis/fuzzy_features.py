"""Feature extraction from fuzzy multi-agent prediction rows."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.labeling import DEFAULT_LABELS, normalize_label


LABELS = list(DEFAULT_LABELS)
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}


BASELINE_16 = [
    "mu_support",
    "mu_refute",
    "mu_third",
    "mu_entropy",
    "mu_margin_top2",
    "conflict",
    "votes_support_ratio",
    "votes_refute_ratio",
    "votes_third_ratio",
    "votes_disagreement",
    "vote_conf_mean",
    "vote_conf_std",
    "vote_conf_max",
    "vote_conf_min",
    "claim_len_chars",
    "claim_len_words",
]

FEATURE_BLOCKS = {
    "baseline_16": BASELINE_16,
    "decision_shape": [
        "decision_top_score",
        "decision_second_score",
        "decision_margin",
        "mu_max",
        "mu_min",
        "mu_range",
        "mu_argmax_id",
    ],
    "vote_margin": [
        "vote_top_ratio",
        "vote_second_ratio",
        "vote_margin_top2",
        "vote_majority_id",
        "vote_has_tie",
        "vote_entropy",
    ],
    "confidence_structure": [
        "vote_conf_range",
        "vote_conf_median",
        "vote_conf_iqr",
        "vote_conf_cv",
    ],
    "owa_structure": [
        "owa_w1",
        "owa_w2",
        "owa_w3",
        "owa_w4",
        "owa_w5",
        "owa_entropy",
        "owa_top1_mass",
        "owa_top2_mass",
    ],
    "interactions": [
        "margin_x_conf_mean",
        "conflict_x_vote_disagreement",
        "entropy_x_conf_std",
        "owa_top1_x_margin",
    ],
}

FEATURE_SET_SPECS = {
    "baseline_16": ["baseline_16"],
    "baseline+decision": ["baseline_16", "decision_shape"],
    "baseline+voteshape": ["baseline_16", "vote_margin"],
    "baseline+confidence": ["baseline_16", "confidence_structure"],
    "baseline+owa": ["baseline_16", "owa_structure"],
    "baseline+interactions": ["baseline_16", "interactions"],
    "all_safe": [
        "baseline_16",
        "decision_shape",
        "vote_margin",
        "confidence_structure",
        "owa_structure",
        "interactions",
    ],
}


def to_label(value: object, labels: Sequence[str] | None = None) -> str:
    """Normalize dataset and model labels to the three canonical labels."""
    return normalize_label(value, labels=labels or LABELS)


def row_key(row: dict) -> str:
    """Return a stable key for matching the same example across runs."""
    for key in ("id", "claim_id", "qid", "uid", "example_id"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return str(row.get("claim", "") or "").strip()


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        if isinstance(value, float) and np.isnan(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def entropy_values(values: Sequence[float], eps: float = 1e-12) -> float:
    probs = np.array(values, dtype=float)
    total = probs.sum()
    if total <= 0:
        return 0.0
    probs = probs / total
    return float(-np.sum(probs * np.log(probs + eps)))


def get_feature_columns(feature_set: str) -> list[str]:
    """Resolve one of the benchmark feature-set names into stable columns."""
    name = feature_set.strip()
    if name not in FEATURE_SET_SPECS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    columns: list[str] = []
    for block in FEATURE_SET_SPECS[name]:
        columns.extend(FEATURE_BLOCKS[block])
    return list(dict.fromkeys(columns))


def feature_columns(feature_set: str) -> list[str]:
    """Alias used by notebooks."""
    return get_feature_columns(feature_set)


def featurize_row(row: dict, labels: Sequence[str] | None = None) -> dict[str, float]:
    """Build the stable fuzzy-signal vector used by the meta benchmark."""
    active_labels = list(labels or LABELS)
    third_label = active_labels[2]
    label2id = {label: idx for idx, label in enumerate(active_labels)}

    memberships = row.get("fused_memberships") if isinstance(row.get("fused_memberships"), dict) else {}
    mu_s = safe_float(memberships.get("SUPPORT"))
    mu_r = safe_float(memberships.get("REFUTE"))
    mu_t = safe_float(memberships.get(third_label, memberships.get("NOT_ENOUGH_INFO", memberships.get("NEUTRAL", 0.0))))
    mu_values = [mu_s, mu_r, mu_t]
    mu_sorted = sorted(mu_values)

    votes_raw = row.get("votes", [])
    votes = [to_label(v, labels=active_labels) for v in votes_raw] if isinstance(votes_raw, list) else []
    n_votes = max(1, len(votes))
    vote_counts = {label: votes.count(label) for label in active_labels}
    vote_ratios = [vote_counts.get(label, 0) / n_votes for label in active_labels]
    vote_sorted = sorted(vote_ratios)
    top_vote_count = max(vote_counts.values(), default=0)

    confidences_raw = row.get("vote_confidences", [])
    if isinstance(confidences_raw, list):
        confidences = [safe_float(x) for x in confidences_raw if x is not None]
    else:
        confidences = []
    if not confidences:
        confidences = [0.0]
    conf_arr = np.array(confidences, dtype=float)

    decision = row.get("decision") if isinstance(row.get("decision"), dict) else {}
    fusion = row.get("fusion") if isinstance(row.get("fusion"), dict) else {}
    weights_raw = fusion.get("owa_weights") if isinstance(fusion.get("owa_weights"), list) else []
    weights = [safe_float(w) for w in weights_raw]
    weight_pad = weights + [0.0] * max(0, 5 - len(weights))
    weight_total = sum(weights) or 1.0

    claim = str(row.get("claim", "") or "")

    out = {
        "mu_support": mu_s,
        "mu_refute": mu_r,
        "mu_third": mu_t,
        "mu_entropy": entropy_values(mu_values),
        "mu_margin_top2": float(mu_sorted[-1] - mu_sorted[-2]),
        "conflict": safe_float(row.get("conflict"), min(mu_s, mu_r)),
        "votes_support_ratio": vote_ratios[0],
        "votes_refute_ratio": vote_ratios[1],
        "votes_third_ratio": vote_ratios[2],
        "votes_disagreement": 1.0 - top_vote_count / n_votes,
        "vote_conf_mean": float(conf_arr.mean()),
        "vote_conf_std": float(conf_arr.std()),
        "vote_conf_max": float(conf_arr.max()),
        "vote_conf_min": float(conf_arr.min()),
        "claim_len_chars": float(len(claim)),
        "claim_len_words": float(len(claim.split())),
        "decision_top_score": safe_float(decision.get("top_score")),
        "decision_second_score": safe_float(decision.get("second_score")),
        "decision_margin": safe_float(decision.get("margin")),
        "mu_max": float(max(mu_values)),
        "mu_min": float(min(mu_values)),
        "mu_range": float(max(mu_values) - min(mu_values)),
        "mu_argmax_id": float(int(np.argmax(mu_values))),
        "vote_top_ratio": float(vote_sorted[-1]),
        "vote_second_ratio": float(vote_sorted[-2]),
        "vote_margin_top2": float(vote_sorted[-1] - vote_sorted[-2]),
        "vote_majority_id": float(label2id.get(max(vote_counts, key=vote_counts.get), 2)) if votes else 2.0,
        "vote_has_tie": float(len([v for v in vote_counts.values() if v == top_vote_count]) > 1) if votes else 0.0,
        "vote_entropy": entropy_values(vote_ratios),
        "vote_conf_range": float(conf_arr.max() - conf_arr.min()),
        "vote_conf_median": float(np.median(conf_arr)),
        "vote_conf_iqr": float(np.percentile(conf_arr, 75) - np.percentile(conf_arr, 25)),
        "vote_conf_cv": float(conf_arr.std() / (conf_arr.mean() + 1e-9)),
        "owa_w1": weight_pad[0],
        "owa_w2": weight_pad[1],
        "owa_w3": weight_pad[2],
        "owa_w4": weight_pad[3],
        "owa_w5": weight_pad[4],
        "owa_entropy": entropy_values(weights) if weights else 0.0,
        "owa_top1_mass": weight_pad[0] / weight_total,
        "owa_top2_mass": sum(weight_pad[:2]) / weight_total,
    }
    out["margin_x_conf_mean"] = out["decision_margin"] * out["vote_conf_mean"]
    out["conflict_x_vote_disagreement"] = out["conflict"] * out["votes_disagreement"]
    out["entropy_x_conf_std"] = out["mu_entropy"] * out["vote_conf_std"]
    out["owa_top1_x_margin"] = out["owa_top1_mass"] * out["decision_margin"]
    return out


def rows_to_frame(rows: list[dict], feature_set: str, labels: Sequence[str] | None = None) -> pd.DataFrame:
    """Return a numeric feature frame with a stable column order."""
    columns = get_feature_columns(feature_set)
    frame = pd.DataFrame([featurize_row(row, labels=labels) for row in rows])
    if frame.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    return frame.fillna(0.0)[columns]
