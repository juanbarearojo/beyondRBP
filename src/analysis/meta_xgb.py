"""XGBoost meta-classifier over fuzzy multi-agent signals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.analysis.evaluation import classification_metrics, label_ids, normalized_confusion
from src.analysis.fuzzy_features import LABELS, featurize_row, get_feature_columns, row_key


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_xgb(random_state: int = 999, n_jobs: int = 4, num_class: int = 3) -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=1.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
    )


def rows_to_frame(rows: list[dict], feature_set: str, labels: Sequence[str] | None = None) -> pd.DataFrame:
    columns = get_feature_columns(feature_set)
    frame = pd.DataFrame([featurize_row(row, labels=labels) for row in rows]).fillna(0.0)
    return frame[columns]


def train_validation_experiment(
    train_rows: list[dict],
    validation_rows: list[dict],
    feature_set: str,
    random_state: int = 999,
    n_jobs: int = 4,
    labels: Sequence[str] | None = None,
) -> dict:
    active_labels = list(labels or LABELS)
    id2label = {idx: label for idx, label in enumerate(active_labels)}
    X_train = rows_to_frame(train_rows, feature_set, labels=active_labels)
    X_val = rows_to_frame(validation_rows, feature_set, labels=active_labels)
    y_train = label_ids([row.get("label") for row in train_rows], labels=active_labels)
    y_val = label_ids([row.get("label") for row in validation_rows], labels=active_labels)
    y_fuzzy = label_ids([row.get("pred_label") for row in validation_rows], labels=active_labels)

    clf = make_xgb(random_state=random_state, n_jobs=n_jobs, num_class=len(active_labels))
    clf.fit(X_train, y_train)
    y_hat = clf.predict(X_val)

    preds = []
    for row, pred_id in zip(validation_rows, y_hat):
        out = {
            "id": row_key(row),
            "claim": row.get("claim"),
            "label": row.get("label"),
            "fuzzy_pred_label": row.get("pred_label"),
            "xgb_pred_label": id2label[int(pred_id)],
        }
        preds.append(out)

    return {
        "mode": "train_validation",
        "feature_set": feature_set,
        "n_train": len(train_rows),
        "n_validation": len(validation_rows),
        "features": list(X_train.columns),
        "labels": active_labels,
        "baseline_fuzzy": classification_metrics(y_val, y_fuzzy, labels=active_labels),
        "xgboost": classification_metrics(y_val, y_hat, labels=active_labels),
        "xgboost_confusion_norm": normalized_confusion(y_val, y_hat, labels=active_labels),
        "predictions": preds,
        "feature_importance": dict(zip(X_train.columns, map(float, clf.feature_importances_))),
    }


def holdout_cv_experiment(
    rows: list[dict],
    feature_set: str,
    holdout_keys: set[str] | None = None,
    test_size: float = 0.2,
    split_random_state: int = 123,
    cv_random_state: int = 42,
    n_jobs: int = 4,
    labels: Sequence[str] | None = None,
) -> dict:
    active_labels = list(labels or LABELS)
    id2label = {idx: label for idx, label in enumerate(active_labels)}
    keys = [row_key(row) for row in rows]
    y = label_ids([row.get("label") for row in rows], labels=active_labels)

    if holdout_keys is None:
        idx = np.arange(len(rows))
        _, te_idx = train_test_split(
            idx,
            test_size=test_size,
            random_state=split_random_state,
            stratify=y,
        )
        holdout_keys = {keys[i] for i in te_idx}

    te_mask = np.array([key in holdout_keys for key in keys], dtype=bool)
    tr_idx = np.where(~te_mask)[0]
    te_idx = np.where(te_mask)[0]

    X = rows_to_frame(rows, feature_set, labels=active_labels)
    y_fuzzy = label_ids([row.get("pred_label") for row in rows], labels=active_labels)

    X_train = X.iloc[tr_idx]
    y_train = y[tr_idx]
    X_test = X.iloc[te_idx]
    y_test = y[te_idx]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cv_random_state)
    oof = np.full(len(X_train), -1, dtype=int)
    fold_records = []

    for fold, (fold_train, fold_val) in enumerate(skf.split(X_train, y_train), 1):
        clf = make_xgb(random_state=1000 + fold, n_jobs=n_jobs, num_class=len(active_labels))
        clf.fit(X_train.iloc[fold_train], y_train[fold_train])
        fold_pred = clf.predict(X_train.iloc[fold_val])
        oof[fold_val] = fold_pred
        fold_records.append({
            "fold": fold,
            **classification_metrics(y_train[fold_val], fold_pred, labels=active_labels),
        })

    final_clf = make_xgb(random_state=999, n_jobs=n_jobs, num_class=len(active_labels))
    final_clf.fit(X_train, y_train)
    y_hat = final_clf.predict(X_test)

    preds = []
    test_rows = [rows[i] for i in te_idx]
    for row, pred_id in zip(test_rows, y_hat):
        preds.append({
            "id": row_key(row),
            "claim": row.get("claim"),
            "label": row.get("label"),
            "fuzzy_pred_label": row.get("pred_label"),
            "xgb_pred_label": id2label[int(pred_id)],
        })

    return {
        "mode": "holdout_cv5",
        "feature_set": feature_set,
        "n_train": int(len(tr_idx)),
        "n_holdout": int(len(te_idx)),
        "holdout_keys": sorted(holdout_keys),
        "features": list(X.columns),
        "labels": active_labels,
        "baseline_fuzzy": classification_metrics(y_test, y_fuzzy[te_idx], labels=active_labels),
        "xgboost_cv5_oof": classification_metrics(y_train, oof, labels=active_labels),
        "xgboost_holdout": classification_metrics(y_test, y_hat, labels=active_labels),
        "xgboost_confusion_norm": normalized_confusion(y_test, y_hat, labels=active_labels),
        "folds": fold_records,
        "predictions": preds,
        "feature_importance": dict(zip(X.columns, map(float, final_clf.feature_importances_))),
    }
