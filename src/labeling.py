"""Dataset-aware label normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


DEFAULT_LABELS = ["SUPPORT", "REFUTE", "NOT_ENOUGH_INFO"]
HEALTHVER_LABELS = ["SUPPORT", "REFUTE", "NEUTRAL"]


@dataclass(frozen=True)
class LabelConfig:
    labels: list[str]
    third_label: str
    domain_name: str
    third_label_description: str


def label_config_for_dataset(dataset: str | None) -> LabelConfig:
    name = str(dataset or "").strip().lower()
    if name == "healthver":
        return LabelConfig(
            labels=list(HEALTHVER_LABELS),
            third_label="NEUTRAL",
            domain_name="biomedical and public health",
            third_label_description=(
                "The evidence is related to the claim, but it does not allow a "
                "clear support or refute decision."
            ),
        )
    return LabelConfig(
        labels=list(DEFAULT_LABELS),
        third_label="NOT_ENOUGH_INFO",
        domain_name="scientific",
        third_label_description=(
            "The documents genuinely lack relevant or sufficient information "
            "to evaluate the claim."
        ),
    )


def normalize_label(label: object, labels: Sequence[str] | None = None) -> str:
    """Normalize dataset and model labels into the active three-label schema."""
    active_labels = list(labels or DEFAULT_LABELS)
    third_label = active_labels[2] if len(active_labels) >= 3 else DEFAULT_LABELS[2]

    text = str(label or "").strip().upper()
    text = text.replace("-", "_").replace(" ", "_")

    if text in {"SUPPORT", "SUPPORTS", "SUPPORTED"} or text.startswith("SUPPORT"):
        return "SUPPORT"
    if text in {"REFUTE", "REFUTES", "REFUTED", "CONTRADICT", "CONTRADICTS", "CONTRADICTED"} or text.startswith(
        ("REFUTE", "CONTRADICT")
    ):
        return "REFUTE"
    if text in {"NEUTRAL", "NEI", "NOT_ENOUGH_INFO", "NOT_ENOUGH_EVIDENCE", "NOT_ENOUGH_INFORMATION"}:
        return third_label
    return third_label
