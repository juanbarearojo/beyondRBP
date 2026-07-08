"""Metric and aggregation helpers for analysis scripts."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.analysis.fuzzy_features import LABELS, to_label


LABEL_IDS = list(range(len(LABELS)))


def label_ids(values: Sequence[object], labels: Sequence[str] | None = None) -> np.ndarray:
    active_labels = list(labels or LABELS)
    label2id = {label: idx for idx, label in enumerate(active_labels)}
    return np.array([label2id[to_label(value, labels=active_labels)] for value in values], dtype=int)


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[str] | None = None
) -> dict[str, float]:
    label_ids_for_schema = list(range(len(labels or LABELS)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=label_ids_for_schema)),
    }


def normalized_confusion(
    y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[str] | None = None
) -> list[list[float]]:
    label_ids_for_schema = list(range(len(labels or LABELS)))
    matrix = confusion_matrix(y_true, y_pred, labels=label_ids_for_schema).astype(float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return (matrix / row_sums).tolist()


def aggregate_records(records: list[dict], group_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    return (
        df.groupby(group_cols, as_index=False)
        .agg(
            runs=("run", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
        )
        .sort_values(["macro_f1_mean", "accuracy_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )
