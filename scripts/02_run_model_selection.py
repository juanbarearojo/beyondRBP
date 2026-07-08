"""Run train-only CV model selection for the final consensus meta-aggregator.

This script is numeric-only. It does not create figures, PDFs, SHAP/LIME
artifacts, confusion matrices, or other visual outputs.

Methodological contract:
- all real model families are considered systematically;
- all benchmark feature sets are considered as representation ablations;
- hyperparameters are selected only with cross-validation on train;
- evaluation splits are used only after selecting the final configuration;
- final numeric comparisons are written against the primary single-agent LLM
  baseline, internal fuzzy baselines, and lightweight textual references.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - handled as a controlled warning at runtime.
    XGBClassifier = None


DATASETS = ("scifact", "climate_fever", "healthver")

# Edit these constants to choose what to tune. Use "all" to run all datasets.
# DATASET_NAME valid values: "scifact", "climate_fever", "healthver", "all".
# MODEL_NAME valid values: one model name below or "all".
# FEATURE_SET_NAME valid values: one feature set below or "all".
DATASET_NAME = "all"
MODEL_NAME = "all"
FEATURE_SET_NAME = "all"

DEFAULT_PROVIDER = "deepseek"
DEFAULT_RANDOM_STATE = 892003
DEFAULT_TEST_SIZE = 0.20
DEFAULT_CV_FOLDS = 5
SHORTLIST_TOP_K = 8
SHORTLIST_TOP_PER_MODEL = 2

EXPECTED_EVAL_SPLIT = {
    "scifact": "validation",
    "climate_fever": "test_from_preds2",
    "healthver": "dev",
}

MODEL_CANDIDATES = [
    "LogisticRegression",
    "RidgeClassifier",
    "LinearSVC",
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "XGBoost",
]

FEATURE_SET_CANDIDATES = [
    "baseline_16",
    "baseline+decision",
    "baseline+voteshape",
    "baseline+confidence",
    "baseline+owa",
    "baseline+interactions",
    "all_safe",
]

PARAM_GRIDS = {
    "LogisticRegression": {
        "clf__C": [0.03, 0.1, 0.3, 1.0, 3.0],
        "clf__tol": [1e-3],
    },
    "RidgeClassifier": {
        "clf__alpha": [0.03, 0.1, 0.3, 1.0, 3.0],
        "clf__tol": [1e-3],
    },
    "LinearSVC": {
        "clf__C": [0.03, 0.1, 0.3, 1.0, 3.0],
        "clf__tol": [1e-3],
    },
    "RandomForest": {
        "n_estimators": [300],
        "max_depth": [None, 16],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt"],
        "bootstrap": [False],
    },
    "ExtraTrees": {
        "n_estimators": [300],
        "max_depth": [None, 16],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt"],
        "bootstrap": [False],
    },
    "GradientBoosting": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
        "subsample": [1.0],
        "min_samples_leaf": [1, 3],
    },
    "XGBoost": {
        "n_estimators": [200, 400],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.9],
        "colsample_bytree": [0.9],
        "min_child_weight": [1.0],
        "reg_lambda": [1.0],
    },
}

METHOD_NAMES = {
    "single_agent": "Single-agent LLM verifier",
    "fuzzy_pre": "Fuzzy aggregation",
    "fuzzy_post": "Fuzzy + arbiter",
    "meta": "Consensus meta-aggregator",
    "tfidf": "TF-IDF + Logistic Regression",
    "sbert": "Sentence-BERT + Logistic Regression",
}

METHOD_LEVELS = {
    METHOD_NAMES["single_agent"]: "primary_system_baseline",
    METHOD_NAMES["fuzzy_pre"]: "agentic_internal_baseline",
    METHOD_NAMES["fuzzy_post"]: "agentic_internal_baseline",
    METHOD_NAMES["meta"]: "consensus_meta_aggregator",
    METHOD_NAMES["tfidf"]: "textual_auxiliary_reference",
    METHOD_NAMES["sbert"]: "textual_auxiliary_reference",
}

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")


def find_project_root(start: Path | None = None) -> Path:
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "output").exists() and (candidate / "src").exists():
            return candidate
    raise RuntimeError("Project root not found. Run this script from inside the ANTRAG repository.")


ROOT = find_project_root(Path(__file__).resolve())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.fuzzy_features import row_key, rows_to_frame  # noqa: E402
from src.analysis.text_baselines import build_input_text  # noqa: E402
from src.labeling import label_config_for_dataset, normalize_label  # noqa: E402


@dataclass(frozen=True)
class RunBundle:
    dataset: str
    run: str
    train_rows: list[dict]
    eval_splits: tuple[tuple[str, list[dict]], ...]


@dataclass(frozen=True)
class CVJob:
    bundle: RunBundle
    model_name: str
    feature_set: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    cv: StratifiedKFold


def selected_datasets() -> list[str]:
    dataset = DATASET_NAME.strip().lower()
    if dataset == "all":
        return list(DATASETS)
    if dataset not in DATASETS:
        raise ValueError(f"Invalid DATASET_NAME='{DATASET_NAME}'. Use one of {DATASETS} or 'all'.")
    return [dataset]


def selected_models() -> list[str]:
    name = MODEL_NAME.strip()
    if name == "all":
        names = list(MODEL_CANDIDATES)
    elif name in MODEL_CANDIDATES:
        names = [name]
    else:
        raise ValueError(f"Invalid MODEL_NAME='{MODEL_NAME}'. Use one of {MODEL_CANDIDATES} or 'all'.")
    if XGBClassifier is None and "XGBoost" in names:
        warnings.warn("xgboost is not available; XGBoost will be skipped.", stacklevel=2)
        names = [item for item in names if item != "XGBoost"]
    return names


def selected_feature_sets() -> list[str]:
    name = FEATURE_SET_NAME.strip()
    if name == "all":
        return list(FEATURE_SET_CANDIDATES)
    if name not in FEATURE_SET_CANDIDATES:
        raise ValueError(f"Invalid FEATURE_SET_NAME='{FEATURE_SET_NAME}'. Use one of {FEATURE_SET_CANDIDATES} or 'all'.")
    return [name]


def run_sort_key(path: Path | str) -> tuple[int, str]:
    name = Path(path).name
    match = re.search(r"(\d+)$", name)
    return (int(match.group(1)) if match else 10**9, name)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def labels_for_dataset(dataset: str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    labels = list(label_config_for_dataset(dataset).labels)
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return labels, label2id, id2label


def label_ids(values: Iterable[object], labels: list[str], label2id: dict[str, int]) -> np.ndarray:
    return np.array([label2id[normalize_label(value, labels=labels)] for value in values], dtype=int)


def clean_labeled_rows(rows: list[dict], context: str) -> list[dict]:
    clean = [row for row in rows if row.get("label") is not None]
    dropped = len(rows) - len(clean)
    if dropped:
        warnings.warn(f"{context}: skipped {dropped} rows without gold labels.", stacklevel=2)
    return clean


def discover_run_dirs(root: Path, dataset: str, strategy: str, provider: str) -> list[Path]:
    base = root / "output" / dataset / strategy / provider
    if not base.exists():
        warnings.warn(f"{dataset}/{strategy}: missing run directory {base}", stacklevel=2)
        return []
    return sorted([path for path in base.iterdir() if path.is_dir() and path.name.startswith("run")], key=run_sort_key)


def split_climate_rows(
    rows: list[dict],
    labels: list[str],
    label2id: dict[str, int],
    test_size: float,
    random_state: int,
    run_name: str,
) -> tuple[list[dict], list[dict]]:
    if not rows:
        return [], []
    y = label_ids([row.get("label") for row in rows], labels, label2id)
    idx = np.arange(len(rows))
    try:
        train_idx, eval_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=y)
    except ValueError as exc:
        warnings.warn(
            f"climate_fever/{run_name}: stratified split failed ({exc}); using deterministic unstratified split.",
            stacklevel=2,
        )
        train_idx, eval_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=None)
    return [rows[int(i)] for i in train_idx], [rows[int(i)] for i in eval_idx]


def load_strategy_run(
    args: argparse.Namespace,
    dataset: str,
    strategy: str,
    run: str,
    labels: list[str],
    label2id: dict[str, int],
) -> RunBundle | None:
    run_dir = ROOT / "output" / dataset / strategy / args.provider / run
    if dataset == "climate_fever":
        source_path = run_dir / "preds2.jsonl"
        if not source_path.exists():
            return None
        rows = clean_labeled_rows(load_jsonl(source_path), f"{dataset}/{strategy}/{run}/{source_path.name}")
        train_rows, eval_rows = split_climate_rows(rows, labels, label2id, args.test_size, args.random_state, run)
        if not train_rows or not eval_rows:
            return None
        return RunBundle(dataset, run, train_rows, (("test_from_preds2", eval_rows),))

    train_path = run_dir / "preds_train.jsonl"
    eval_path = run_dir / ("preds_dev.jsonl" if dataset == "healthver" else "preds_validation.jsonl")
    if not train_path.exists() or not eval_path.exists():
        return None
    train_rows = clean_labeled_rows(load_jsonl(train_path), f"{dataset}/{strategy}/{run}/{train_path.name}")
    eval_rows = clean_labeled_rows(load_jsonl(eval_path), f"{dataset}/{strategy}/{run}/{eval_path.name}")
    if not train_rows or not eval_rows:
        return None
    eval_name = "dev" if dataset == "healthver" else "validation"
    eval_splits: list[tuple[str, list[dict]]] = [(eval_name, eval_rows)]
    if dataset == "healthver":
        test_path = run_dir / "preds_test.jsonl"
        test_rows = clean_labeled_rows(load_jsonl(test_path), f"{dataset}/{strategy}/{run}/{test_path.name}")
        if test_rows:
            eval_splits.append(("test", test_rows))
    return RunBundle(dataset, run, train_rows, tuple(eval_splits))


def load_dataset_runs(args: argparse.Namespace, dataset: str, labels: list[str], label2id: dict[str, int]) -> list[RunBundle]:
    bundles: list[RunBundle] = []
    run_dirs = discover_run_dirs(ROOT, dataset, "fuzzy", args.provider)
    if args.max_runs is not None:
        run_dirs = run_dirs[: args.max_runs]
    for run_dir in run_dirs:
        bundle = load_strategy_run(args, dataset, "fuzzy", run_dir.name, labels, label2id)
        if bundle is None:
            warnings.warn(f"{dataset}/{run_dir.name}: missing or invalid fuzzy run; skipping.", stacklevel=2)
            continue
        bundles.append(bundle)
    return bundles


def make_xgb(labels: list[str], random_state: int, n_jobs: int):
    if XGBClassifier is None:
        raise RuntimeError("xgboost is not available")
    return XGBClassifier(
        objective="multi:softprob",
        num_class=len(labels),
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=1.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=0,
    )


def make_model(model_name: str, labels: list[str], random_state: int, n_jobs: int):
    if model_name == "LogisticRegression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=10000, class_weight="balanced", random_state=random_state)),
            ]
        )
    if model_name == "RidgeClassifier":
        return Pipeline([("scaler", StandardScaler()), ("clf", RidgeClassifier(class_weight="balanced"))])
    if model_name == "LinearSVC":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(class_weight="balanced", random_state=random_state, max_iter=10000)),
            ]
        )
    if model_name == "RandomForest":
        return RandomForestClassifier(class_weight="balanced", random_state=random_state, n_jobs=n_jobs)
    if model_name == "ExtraTrees":
        return ExtraTreesClassifier(class_weight="balanced", random_state=random_state, n_jobs=n_jobs)
    if model_name == "GradientBoosting":
        return GradientBoostingClassifier(random_state=random_state)
    if model_name == "XGBoost":
        return make_xgb(labels, random_state, n_jobs)
    raise ValueError(f"Unsupported model: {model_name}")


def metric_values(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    label_ids_for_schema = list(range(len(labels)))
    precision, recall, f1, _support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_ids_for_schema,
        zero_division=0,
    )
    record: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=label_ids_for_schema, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=label_ids_for_schema, average="weighted", zero_division=0)
        ),
    }
    for label, p_value, r_value, f_value in zip(labels, precision, recall, f1):
        record[f"precision_{label}"] = float(p_value)
        record[f"recall_{label}"] = float(r_value)
        record[f"f1_{label}"] = float(f_value)
    return record


def validate_metric_bounds(record: dict[str, object], context: str) -> None:
    metric_keys = [
        key
        for key in record
        if key in {"accuracy", "macro_f1", "weighted_f1"}
        or key.startswith("precision_")
        or key.startswith("recall_")
        or key.startswith("f1_")
    ]
    for key in metric_keys:
        value = float(record[key])
        if not np.isfinite(value) or value < -1e-12 or value > 1.0 + 1e-12:
            raise ValueError(f"{context}: metric {key}={value} outside [0, 1]")


def score_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_labels: int) -> float:
    return float(f1_score(y_true, y_pred, labels=list(range(n_labels)), average="macro", zero_division=0))


def validate_frame(frame: pd.DataFrame, context: str) -> None:
    if frame.empty:
        raise ValueError(f"{context}: empty feature frame")
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{context}: invalid values after featurization")


def cv_splits_for(y: np.ndarray, requested_folds: int, random_state: int) -> StratifiedKFold | None:
    _labels, counts = np.unique(y, return_counts=True)
    n_splits = min(int(requested_folds), int(counts.min()))
    if n_splits < 2:
        return None
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def params_json(params: dict[str, object]) -> str:
    return json.dumps(params, sort_keys=True, ensure_ascii=False)


def build_cv_jobs(
    args: argparse.Namespace,
    dataset: str,
    bundles: list[RunBundle],
    labels: list[str],
    label2id: dict[str, int],
) -> list[CVJob]:
    jobs: list[CVJob] = []
    for bundle in bundles:
        y_train = label_ids([row.get("label") for row in bundle.train_rows], labels, label2id)
        cv = cv_splits_for(y_train, args.cv_folds, args.random_state)
        if cv is None:
            warnings.warn(f"{dataset}/{bundle.run}: not enough class support for CV; skipping.", stacklevel=2)
            continue
        for feature_set in selected_feature_sets():
            try:
                X_train = rows_to_frame(bundle.train_rows, feature_set, labels=labels).astype(float)
                validate_frame(X_train, f"{dataset}/{bundle.run}/{feature_set}/train")
            except Exception as exc:
                warnings.warn(f"{dataset}/{bundle.run}/{feature_set}: featurization failed ({exc}); skipping.", stacklevel=2)
                continue
            for model_name in selected_models():
                jobs.append(CVJob(bundle, model_name, feature_set, X_train, y_train, cv))
    return jobs


def build_comparison_record(
    dataset: str,
    run: str,
    method: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    *,
    train_time_seconds: float,
    predict_time_seconds: float,
    train_eval_gap: float,
    n_train: int,
    n_eval: int,
    model: str | None = None,
    feature_set: str | None = None,
    n_features: int | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "dataset": dataset,
        "run": run,
        "method": method,
        "method_level": METHOD_LEVELS[method],
        "split": split,
        "model": model,
        "feature_set": feature_set,
        "n_features": n_features,
        "n_train": int(n_train),
        "n_eval": int(n_eval),
        "train_time_seconds": float(train_time_seconds),
        "predict_time_seconds": float(predict_time_seconds),
        "train_eval_gap": float(train_eval_gap),
        **metric_values(y_true, y_pred, labels),
    }
    validate_metric_bounds(record, f"{dataset}/{run}/{method}/{split}")
    return record


def rows_by_key(rows: list[dict]) -> dict[str, dict]:
    return {row_key(row): row for row in rows}


def aligned_rows(reference_rows: list[dict], candidate_rows: list[dict]) -> list[dict | None]:
    by_key = rows_by_key(candidate_rows)
    return [by_key.get(row_key(row)) for row in reference_rows]


def add_prediction_baseline_records(
    records: list[dict[str, object]],
    args: argparse.Namespace,
    bundle: RunBundle,
    labels: list[str],
    label2id: dict[str, int],
    method: str,
    field: str,
    strategy: str,
) -> None:
    baseline_bundle = bundle if strategy == "fuzzy" else load_strategy_run(args, bundle.dataset, strategy, bundle.run, labels, label2id)
    if baseline_bundle is None:
        return
    train_reference = bundle.train_rows
    train_candidate = baseline_bundle.train_rows
    train_pairs = [
        (ref_row, cand_row)
        for ref_row, cand_row in zip(train_reference, aligned_rows(train_reference, train_candidate))
        if cand_row is not None and cand_row.get(field) is not None
    ]
    train_macro_f1: float | None = None
    if train_pairs:
        ref_rows = [ref_row for ref_row, _cand_row in train_pairs]
        cand_rows = [cand_row for _ref_row, cand_row in train_pairs]
        y_train = label_ids([row.get("label") for row in ref_rows], labels, label2id)
        train_pred = label_ids([row.get(field) for row in cand_rows], labels, label2id)
        train_metrics = metric_values(y_train, train_pred, labels)
        train_macro_f1 = float(train_metrics["macro_f1"])
        records.append(
            build_comparison_record(
                bundle.dataset,
                bundle.run,
                method,
                "train",
                y_train,
                train_pred,
                labels,
                train_time_seconds=0.0,
                predict_time_seconds=0.0,
                train_eval_gap=0.0,
                n_train=len(bundle.train_rows),
                n_eval=len(ref_rows),
            )
        )

    candidate_eval_by_split = {split: rows for split, rows in baseline_bundle.eval_splits}
    for split_name, eval_rows in bundle.eval_splits:
        candidate_rows = candidate_eval_by_split.get(split_name, [])
        pairs = [
            (ref_row, cand_row)
            for ref_row, cand_row in zip(eval_rows, aligned_rows(eval_rows, candidate_rows))
            if cand_row is not None and cand_row.get(field) is not None
        ]
        if not pairs:
            continue
        ref_rows = [ref_row for ref_row, _cand_row in pairs]
        cand_rows = [cand_row for _ref_row, cand_row in pairs]
        y_eval = label_ids([row.get("label") for row in ref_rows], labels, label2id)
        eval_pred = label_ids([row.get(field) for row in cand_rows], labels, label2id)
        eval_metrics = metric_values(y_eval, eval_pred, labels)
        gap = max(0.0, (train_macro_f1 if train_macro_f1 is not None else float(eval_metrics["macro_f1"])) - float(eval_metrics["macro_f1"]))
        records.append(
            build_comparison_record(
                bundle.dataset,
                bundle.run,
                method,
                split_name,
                y_eval,
                eval_pred,
                labels,
                train_time_seconds=0.0,
                predict_time_seconds=0.0,
                train_eval_gap=gap,
                n_train=len(bundle.train_rows),
                n_eval=len(ref_rows),
            )
        )


def make_tfidf_model(random_state: int) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=80_000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_state)),
        ]
    )


def add_tfidf_records(
    records: list[dict[str, object]],
    bundle: RunBundle,
    labels: list[str],
    label2id: dict[str, int],
    random_state: int,
) -> None:
    train_texts = [build_input_text(row) for row in bundle.train_rows]
    y_train = label_ids([row.get("label") for row in bundle.train_rows], labels, label2id)
    model = make_tfidf_model(random_state)
    start = time.perf_counter()
    model.fit(train_texts, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    train_pred = model.predict(train_texts)
    train_predict_seconds = time.perf_counter() - start
    train_macro_f1 = score_macro_f1(y_train, train_pred, len(labels))
    records.append(
        build_comparison_record(
            bundle.dataset,
            bundle.run,
            METHOD_NAMES["tfidf"],
            "train",
            y_train,
            train_pred,
            labels,
            train_time_seconds=fit_seconds,
            predict_time_seconds=train_predict_seconds,
            train_eval_gap=0.0,
            n_train=len(bundle.train_rows),
            n_eval=len(bundle.train_rows),
        )
    )
    for split_name, eval_rows in bundle.eval_splits:
        eval_texts = [build_input_text(row) for row in eval_rows]
        y_eval = label_ids([row.get("label") for row in eval_rows], labels, label2id)
        start = time.perf_counter()
        eval_pred = model.predict(eval_texts)
        predict_seconds = time.perf_counter() - start
        eval_macro_f1 = score_macro_f1(y_eval, eval_pred, len(labels))
        records.append(
            build_comparison_record(
                bundle.dataset,
                bundle.run,
                METHOD_NAMES["tfidf"],
                split_name,
                y_eval,
                eval_pred,
                labels,
                train_time_seconds=fit_seconds,
                predict_time_seconds=predict_seconds,
                train_eval_gap=max(0.0, train_macro_f1 - eval_macro_f1),
                n_train=len(bundle.train_rows),
                n_eval=len(eval_rows),
            )
        )


def load_sentence_transformer(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        warnings.warn(f"sentence-transformers is not available; Sentence-BERT baseline skipped ({exc}).", stacklevel=2)
        return None
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    try:
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
    except Exception:
        pass
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return SentenceTransformer(model_name)
    except Exception as exc:
        warnings.warn(f"Sentence-BERT model '{model_name}' could not be loaded; baseline skipped ({exc}).", stacklevel=2)
        return None


def add_sbert_records(
    records: list[dict[str, object]],
    bundle: RunBundle,
    labels: list[str],
    label2id: dict[str, int],
    embedding_model,
    random_state: int,
) -> None:
    if embedding_model is None:
        return
    train_texts = [build_input_text(row) for row in bundle.train_rows]
    y_train = label_ids([row.get("label") for row in bundle.train_rows], labels, label2id)
    start = time.perf_counter()
    X_train = embedding_model.encode(
        train_texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    encode_train_seconds = time.perf_counter() - start
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_state)
    start = time.perf_counter()
    clf.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    train_pred = clf.predict(X_train)
    train_predict_seconds = time.perf_counter() - start
    train_macro_f1 = score_macro_f1(y_train, train_pred, len(labels))
    records.append(
        build_comparison_record(
            bundle.dataset,
            bundle.run,
            METHOD_NAMES["sbert"],
            "train",
            y_train,
            train_pred,
            labels,
            train_time_seconds=fit_seconds + encode_train_seconds,
            predict_time_seconds=train_predict_seconds,
            train_eval_gap=0.0,
            n_train=len(bundle.train_rows),
            n_eval=len(bundle.train_rows),
        )
    )
    for split_name, eval_rows in bundle.eval_splits:
        eval_texts = [build_input_text(row) for row in eval_rows]
        y_eval = label_ids([row.get("label") for row in eval_rows], labels, label2id)
        start = time.perf_counter()
        X_eval = embedding_model.encode(
            eval_texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        encode_eval_seconds = time.perf_counter() - start
        start = time.perf_counter()
        eval_pred = clf.predict(X_eval)
        predict_seconds = time.perf_counter() - start + encode_eval_seconds
        eval_macro_f1 = score_macro_f1(y_eval, eval_pred, len(labels))
        records.append(
            build_comparison_record(
                bundle.dataset,
                bundle.run,
                METHOD_NAMES["sbert"],
                split_name,
                y_eval,
                eval_pred,
                labels,
                train_time_seconds=fit_seconds + encode_train_seconds,
                predict_time_seconds=predict_seconds,
                train_eval_gap=max(0.0, train_macro_f1 - eval_macro_f1),
                n_train=len(bundle.train_rows),
                n_eval=len(eval_rows),
            )
        )


def add_consensus_records(
    records: list[dict[str, object]],
    args: argparse.Namespace,
    bundle: RunBundle,
    labels: list[str],
    label2id: dict[str, int],
    best_model: str,
    best_feature_set: str,
    best_params: dict[str, object],
) -> None:
    X_train = rows_to_frame(bundle.train_rows, best_feature_set, labels=labels).astype(float)
    validate_frame(X_train, f"{bundle.dataset}/{bundle.run}/{best_feature_set}/final/train")
    y_train = label_ids([row.get("label") for row in bundle.train_rows], labels, label2id)
    model = clone(make_model(best_model, labels, args.random_state, args.n_jobs))
    model.set_params(**best_params)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    train_pred = model.predict(X_train)
    train_predict_seconds = time.perf_counter() - start
    train_macro_f1 = score_macro_f1(y_train, train_pred, len(labels))
    records.append(
        build_comparison_record(
            bundle.dataset,
            bundle.run,
            METHOD_NAMES["meta"],
            "train",
            y_train,
            train_pred,
            labels,
            train_time_seconds=fit_seconds,
            predict_time_seconds=train_predict_seconds,
            train_eval_gap=0.0,
            n_train=len(bundle.train_rows),
            n_eval=len(bundle.train_rows),
            model=best_model,
            feature_set=best_feature_set,
            n_features=int(X_train.shape[1]),
        )
    )
    for split_name, eval_rows in bundle.eval_splits:
        X_eval = rows_to_frame(eval_rows, best_feature_set, labels=labels).astype(float)
        validate_frame(X_eval, f"{bundle.dataset}/{bundle.run}/{best_feature_set}/final/{split_name}")
        if list(X_train.columns) != list(X_eval.columns):
            raise ValueError(f"{bundle.dataset}/{bundle.run}/{split_name}: train and eval columns differ")
        y_eval = label_ids([row.get("label") for row in eval_rows], labels, label2id)
        start = time.perf_counter()
        eval_pred = model.predict(X_eval)
        predict_seconds = time.perf_counter() - start
        eval_macro_f1 = score_macro_f1(y_eval, eval_pred, len(labels))
        records.append(
            build_comparison_record(
                bundle.dataset,
                bundle.run,
                METHOD_NAMES["meta"],
                split_name,
                y_eval,
                eval_pred,
                labels,
                train_time_seconds=fit_seconds,
                predict_time_seconds=predict_seconds,
                train_eval_gap=max(0.0, train_macro_f1 - eval_macro_f1),
                n_train=len(bundle.train_rows),
                n_eval=len(eval_rows),
                model=best_model,
                feature_set=best_feature_set,
                n_features=int(X_train.shape[1]),
            )
        )


def build_final_comparison(
    args: argparse.Namespace,
    dataset: str,
    bundles: list[RunBundle],
    labels: list[str],
    label2id: dict[str, int],
    best_model: str,
    best_feature_set: str,
    best_params: dict[str, object],
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    embedding_model = load_sentence_transformer("sentence-transformers/all-MiniLM-L6-v2")
    for bundle in tqdm(
        bundles,
        desc=f"{dataset} final-comparison",
        unit="run",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        add_consensus_records(records, args, bundle, labels, label2id, best_model, best_feature_set, best_params)
        add_prediction_baseline_records(
            records,
            args,
            bundle,
            labels,
            label2id,
            METHOD_NAMES["fuzzy_pre"],
            "pred_label_pre_arbiter",
            "fuzzy",
        )
        add_prediction_baseline_records(
            records,
            args,
            bundle,
            labels,
            label2id,
            METHOD_NAMES["fuzzy_post"],
            "pred_label",
            "fuzzy",
        )
        add_prediction_baseline_records(
            records,
            args,
            bundle,
            labels,
            label2id,
            METHOD_NAMES["single_agent"],
            "pred_label",
            "naive",
        )
        add_tfidf_records(records, bundle, labels, label2id, args.random_state)
        add_sbert_records(records, bundle, labels, label2id, embedding_model, args.random_state)
    return pd.DataFrame(records)


def summarize_final_config(comparison: pd.DataFrame, dataset: str) -> dict[str, object]:
    eval_split = EXPECTED_EVAL_SPLIT[dataset]
    meta = comparison[comparison["method"].eq(METHOD_NAMES["meta"])].copy()
    train = meta[meta["split"].eq("train")]
    eval_rows = meta[meta["split"].eq(eval_split)]
    if eval_rows.empty:
        eval_rows = meta[~meta["split"].eq("train")]
        eval_split = str(eval_rows["split"].iloc[0]) if not eval_rows.empty else eval_split
    out = {
        "eval_split": eval_split,
        "train_macro_f1_mean": float(train["macro_f1"].mean()) if not train.empty else None,
        "train_accuracy_mean": float(train["accuracy"].mean()) if not train.empty else None,
        "eval_macro_f1_mean": float(eval_rows["macro_f1"].mean()) if not eval_rows.empty else None,
        "eval_macro_f1_std": float(eval_rows["macro_f1"].std(ddof=1)) if len(eval_rows) > 1 else 0.0,
        "eval_accuracy_mean": float(eval_rows["accuracy"].mean()) if not eval_rows.empty else None,
        "eval_accuracy_std": float(eval_rows["accuracy"].std(ddof=1)) if len(eval_rows) > 1 else 0.0,
        "eval_weighted_f1_mean": float(eval_rows["weighted_f1"].mean()) if not eval_rows.empty else None,
        "eval_weighted_f1_std": float(eval_rows["weighted_f1"].std(ddof=1)) if len(eval_rows) > 1 else 0.0,
        "train_eval_gap_mean": float(eval_rows["train_eval_gap"].mean()) if not eval_rows.empty else None,
        "train_time_seconds_mean": float(eval_rows["train_time_seconds"].mean()) if not eval_rows.empty else None,
        "predict_time_seconds_mean": float(eval_rows["predict_time_seconds"].mean()) if not eval_rows.empty else None,
    }
    class_cols = [col for col in eval_rows.columns if col.startswith(("precision_", "recall_", "f1_"))]
    for col in class_cols:
        out[f"{col}_mean"] = float(eval_rows[col].mean()) if not eval_rows.empty else None
    return out


def aggregate_cv_detail(detail: pd.DataFrame) -> pd.DataFrame:
    aggregate = (
        detail.groupby(["dataset", "model", "feature_set", "n_features", "params_json"], as_index=False)
        .agg(
            n_runs=("run", "nunique"),
            cv_macro_f1_mean=("cv_macro_f1_mean", "mean"),
            cv_macro_f1_std=("cv_macro_f1_mean", lambda values: float(values.std(ddof=1)) if len(values) > 1 else 0.0),
            mean_fold_std=("cv_macro_f1_std", "mean"),
            cv_fit_time_seconds_mean=("cv_fit_time_seconds_mean", "mean"),
            cv_predict_time_seconds_mean=("cv_predict_time_seconds_mean", "mean"),
            run_best_count=("is_run_best", "sum"),
        )
        .reset_index(drop=True)
    )
    time_scale = max(float(aggregate["cv_fit_time_seconds_mean"].median()), 1e-9)
    aggregate["selection_score"] = (
        aggregate["cv_macro_f1_mean"]
        - 0.50 * aggregate["cv_macro_f1_std"]
        - 0.25 * aggregate["mean_fold_std"]
        - 0.01 * (aggregate["cv_fit_time_seconds_mean"] / time_scale)
    )
    return aggregate.sort_values(
        ["selection_score", "cv_macro_f1_mean", "cv_macro_f1_std", "mean_fold_std", "cv_fit_time_seconds_mean"],
        ascending=[False, False, True, True, True],
    ).reset_index(drop=True)


def run_cv_stage(
    *,
    dataset: str,
    stage: str,
    jobs: list[CVJob],
    labels: list[str],
    args: argparse.Namespace,
    param_grids: dict[str, list[dict[str, object]]],
) -> tuple[pd.DataFrame, int]:
    total_executions = sum(len(param_grids[job.model_name]) * job.cv.get_n_splits() for job in jobs)
    records: list[dict[str, object]] = []
    progress = tqdm(
        total=total_executions,
        desc=f"{dataset} {stage}",
        unit="fold",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    )
    for job in jobs:
        run_rows: list[dict[str, object]] = []
        for params in param_grids[job.model_name]:
            fold_scores: list[float] = []
            fit_times: list[float] = []
            pred_times: list[float] = []
            for fold, (train_idx, val_idx) in enumerate(job.cv.split(job.X_train, job.y_train), start=1):
                estimator = clone(make_model(job.model_name, labels, args.random_state + fold, args.n_jobs))
                estimator.set_params(**params)
                start = time.perf_counter()
                estimator.fit(job.X_train.iloc[train_idx], job.y_train[train_idx])
                fit_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                pred = estimator.predict(job.X_train.iloc[val_idx])
                pred_times.append(time.perf_counter() - start)
                fold_scores.append(score_macro_f1(job.y_train[val_idx], pred, len(labels)))
                progress.update(1)
            run_rows.append(
                {
                    "dataset": dataset,
                    "run": job.bundle.run,
                    "model": job.model_name,
                    "feature_set": job.feature_set,
                    "n_features": int(job.X_train.shape[1]),
                    "params_json": params_json(params),
                    "selection_stage": stage,
                    "cv_folds": int(job.cv.get_n_splits()),
                    "cv_macro_f1_mean": float(np.mean(fold_scores)),
                    "cv_macro_f1_std": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
                    "cv_fit_time_seconds_mean": float(np.mean(fit_times)),
                    "cv_predict_time_seconds_mean": float(np.mean(pred_times)),
                }
            )
        run_frame = pd.DataFrame(run_rows)
        run_frame["rank_in_run"] = run_frame["cv_macro_f1_mean"].rank(method="min", ascending=False).astype(int)
        run_frame["is_run_best"] = run_frame["rank_in_run"].eq(1)
        records.extend(run_frame.to_dict("records"))
    progress.close()
    return pd.DataFrame(records), total_executions


def shortlist_model_feature_pairs(screening_aggregate: pd.DataFrame) -> set[tuple[str, str]]:
    if screening_aggregate.empty:
        return set()
    ordered = screening_aggregate.sort_values(
        ["selection_score", "cv_macro_f1_mean", "cv_macro_f1_std"],
        ascending=[False, False, True],
    )
    selected: list[tuple[str, str]] = []
    for model, group in ordered.groupby("model", sort=False):
        for _idx, row in group.head(SHORTLIST_TOP_PER_MODEL).iterrows():
            selected.append((str(row["model"]), str(row["feature_set"])))
    for _idx, row in ordered.iterrows():
        selected.append((str(row["model"]), str(row["feature_set"])))
    deduped = list(dict.fromkeys(selected))
    return set(deduped[:SHORTLIST_TOP_K])


def run_grid_for_dataset(args: argparse.Namespace, dataset: str) -> tuple[int, int, Path | None, Path | None, Path | None]:
    labels, label2id, _id2label = labels_for_dataset(dataset)
    bundles = load_dataset_runs(args, dataset, labels, label2id)
    if not bundles:
        warnings.warn(f"{dataset}: no valid fuzzy runs for model selection.", stacklevel=2)
        return 0, 0, None, None, None
    jobs = build_cv_jobs(args, dataset, bundles, labels, label2id)
    if not jobs:
        warnings.warn(f"{dataset}: no valid CV jobs for model selection.", stacklevel=2)
        return 0, 0, None, None, None

    screening_param_grids = {model_name: [{}] for model_name in selected_models()}
    screening_expected = sum(len(screening_param_grids[job.model_name]) * job.cv.get_n_splits() for job in jobs)
    print(
        f"{dataset}: screening all {len({(job.model_name, job.feature_set) for job in jobs})} "
        f"model-feature pairs ({screening_expected} CV folds)"
    )
    screening_detail, screening_executions = run_cv_stage(
        dataset=dataset,
        stage="screening",
        jobs=jobs,
        labels=labels,
        args=args,
        param_grids=screening_param_grids,
    )
    if screening_detail.empty:
        warnings.warn(f"{dataset}: screening produced no candidate rows.", stacklevel=2)
        return 0, screening_executions, None, None, None

    screening_aggregate = aggregate_cv_detail(screening_detail)
    shortlisted_pairs = shortlist_model_feature_pairs(screening_aggregate)
    tuning_jobs = [job for job in jobs if (job.model_name, job.feature_set) in shortlisted_pairs]
    tuning_param_grids = {model_name: list(ParameterGrid(PARAM_GRIDS[model_name])) for model_name in selected_models()}
    tuning_expected = sum(len(tuning_param_grids[job.model_name]) * job.cv.get_n_splits() for job in tuning_jobs)
    print(
        f"{dataset}: tuning {len(shortlisted_pairs)} shortlisted model-feature pairs "
        f"({tuning_expected} CV folds)"
    )
    tuning_detail, tuning_executions = run_cv_stage(
        dataset=dataset,
        stage="tuning",
        jobs=tuning_jobs,
        labels=labels,
        args=args,
        param_grids=tuning_param_grids,
    )
    total_executions = screening_executions + tuning_executions
    if tuning_detail.empty:
        warnings.warn(f"{dataset}: tuning produced no candidate rows.", stacklevel=2)
        return 0, total_executions, None, None, None

    aggregate = aggregate_cv_detail(tuning_detail)
    aggregate.insert(0, "rank", np.arange(1, len(aggregate) + 1))

    best = aggregate.iloc[0]
    best_model = str(best["model"])
    best_feature_set = str(best["feature_set"])
    best_params = json.loads(str(best["params_json"]))

    comparison = build_final_comparison(args, dataset, bundles, labels, label2id, best_model, best_feature_set, best_params)
    if comparison.empty:
        warnings.warn(f"{dataset}: final comparison produced no rows.", stacklevel=2)
        return len(aggregate), total_executions, None, None, None

    out_dir = Path(args.results_dir) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    selection_path = out_dir / "model_selection.csv"
    best_path = out_dir / "best_config.json"
    comparison_path = out_dir / "final_comparison.csv"

    aggregate.to_csv(selection_path, index=False)
    comparison = comparison.sort_values(["dataset", "run", "method", "split"]).reset_index(drop=True)
    comparison.to_csv(comparison_path, index=False)

    best_config = {
        "dataset": dataset,
        "model": best_model,
        "feature_set": best_feature_set,
        "params": best_params,
        "n_features": int(best["n_features"]),
        "n_runs": int(best["n_runs"]),
        "candidate_scope": {
            "models": selected_models(),
            "feature_sets": selected_feature_sets(),
            "selection_protocol": "two_stage_cross_validation_on_train_only",
            "screening": {
                "description": "All model and feature-set pairs are screened with default hyperparameters.",
                "n_model_feature_pairs": int(len({(job.model_name, job.feature_set) for job in jobs})),
                "n_fold_executions": int(screening_executions),
            },
            "tuning": {
                "description": "Only the strongest screened model-feature pairs are hyperparameter-tuned.",
                "shortlist_top_k": int(SHORTLIST_TOP_K),
                "shortlist_top_per_model": int(SHORTLIST_TOP_PER_MODEL),
                "n_model_feature_pairs": int(len(shortlisted_pairs)),
                "pairs": [
                    {"model": model_name, "feature_set": feature_set}
                    for model_name, feature_set in sorted(shortlisted_pairs)
                ],
                "n_fold_executions": int(tuning_executions),
            },
        },
        "grid": {
            "cv_folds": int(args.cv_folds),
            "n_model_feature_candidates_screened": int(len({(job.model_name, job.feature_set) for job in jobs})),
            "n_model_feature_candidates_tuned": int(len(shortlisted_pairs)),
            "n_param_candidates_for_selected_model": int(len(list(ParameterGrid(PARAM_GRIDS[best_model])))),
            "n_fold_executions": int(total_executions),
            "selection_score": float(best["selection_score"]),
            "cv_macro_f1_mean": float(best["cv_macro_f1_mean"]),
            "cv_macro_f1_std": float(best["cv_macro_f1_std"]),
            "mean_fold_std": float(best["mean_fold_std"]),
            "cv_fit_time_seconds_mean": float(best["cv_fit_time_seconds_mean"]),
            "cv_predict_time_seconds_mean": float(best["cv_predict_time_seconds_mean"]),
        },
        "final_evaluation": summarize_final_config(comparison, dataset),
        "selection_reason": (
            "All model and feature-set pairs were first screened with cross-validated train macro-F1 using default "
            "hyperparameters. Hyperparameters were then tuned only for a small train-CV shortlist, with penalties "
            "for run instability, fold instability, and fit time. Evaluation splits were used only after the "
            "configuration was selected."
        ),
        "final_comparison_csv": str(comparison_path),
    }
    best_path.write_text(json.dumps(best_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(aggregate), total_executions, selection_path, best_path, comparison_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run train-only CV model selection for final consensus meta-models.")
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-runs", type=int, default=None, help="Optional smoke-test limiter.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for dataset in selected_datasets():
        rows, executions, selection_path, best_path, comparison_path = run_grid_for_dataset(args, dataset)
        selection_dest = str(selection_path) if selection_path else "not written"
        best_dest = str(best_path) if best_path else "not written"
        comparison_dest = str(comparison_path) if comparison_path else "not written"
        print(
            f"{dataset}: executions={executions} candidates={rows} "
            f"csv={selection_dest} best={best_dest} comparison={comparison_dest}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
