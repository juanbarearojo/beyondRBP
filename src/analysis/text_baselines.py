"""Text baseline helpers kept separate from fuzzy-signal experiments."""

from __future__ import annotations


def build_input_text(row: dict, sep: str = " [SEP] ", max_docs: int = 6, max_chars: int = 6000) -> str:
    """Build a claim+documents text field for TF-IDF or embedding baselines."""
    claim = str(row.get("claim", "") or "").strip()
    docs = row.get("doc_associated", [])
    if not isinstance(docs, list) or not docs:
        docs = row.get("evidence", [])
    if not isinstance(docs, list):
        docs = []
    docs = [str(doc or "").strip() for doc in docs if str(doc or "").strip()][:max_docs]
    joined = " ".join(docs)
    text = f"{claim}{sep}{joined}".strip() if joined else claim
    return text[:max_chars]

