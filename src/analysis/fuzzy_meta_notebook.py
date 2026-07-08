"""Helpers for the fuzzy/meta analysis notebook.

The notebook should stay visual and interpretive. Heavy experiment sweeps live
in scripts; these helpers only load existing artifacts, rebuild the selected
final model, and compute comparison views.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency in notebook use.
    XGBClassifier = None

from src.analysis.fuzzy_features import get_feature_columns, row_key, rows_to_frame
from src.analysis.text_baselines import build_input_text
from src.labeling import label_config_for_dataset, normalize_label

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

SINGLE_AGENT_METHOD = "Single-agent LLM verifier"
FUZZY_AGGREGATION_METHOD = "Fuzzy aggregation"
FUZZY_ARBITER_METHOD = "Fuzzy + arbiter"
CONSENSUS_META_METHOD = "Consensus meta-aggregator"
TFIDF_METHOD = "TF-IDF + Logistic Regression"
SBERT_METHOD = "Sentence-BERT + Logistic Regression"


@dataclass(frozen=True)
class AnalysisConfig:
    dataset_name: str = "scifact"
    provider: str = "deepseek"
    random_state: int = 892003
    test_size: float = 0.20
    n_runs: int = 5
    text_max_features: int = 80_000
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 64
    shap_max_samples: int = 120
    lime_cases_per_type: int = 2


@dataclass
class AnalysisBundle:
    root: Path
    config: AnalysisConfig
    labels: list[str]
    label2id: dict[str, int]
    id2label: dict[int, str]
    short_labels: list[str]
    meta_benchmark_df: pd.DataFrame
    model_selection_df: pd.DataFrame
    final_comparison_df: pd.DataFrame
    best_config: dict
    run_data: dict[str, dict[str, dict]]
    availability_df: pd.DataFrame
    run_names: list[str]


def find_project_root(start: Path | None = None) -> Path:
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "output").exists() and (candidate / "src").exists():
            return candidate
    raise RuntimeError("Project root not found. Run the notebook from inside ANTRAG.")


def run_sort_key(value: str | Path) -> tuple[int, str]:
    name = Path(value).name
    match = re.search(r"(\d+)$", name)
    return (int(match.group(1)) if match else 10**9, name)


def load_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_label_helpers(dataset_name: str):
    labels = list(label_config_for_dataset(dataset_name).labels)
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    short_labels = ["SUPPORT", "REFUTE", "NEI" if labels[2] == "NOT_ENOUGH_INFO" else labels[2]]
    return labels, label2id, id2label, short_labels


def label_ids(values: Iterable[object], labels: list[str], label2id: dict[str, int]) -> np.ndarray:
    return np.array([label2id[normalize_label(value, labels=labels)] for value in values], dtype=int)


def output_base(root: Path, config: AnalysisConfig, strategy: str) -> Path:
    return root / "output" / config.dataset_name / strategy / config.provider


def discover_run_names(root: Path, config: AnalysisConfig, strategy: str) -> list[str]:
    base = output_base(root, config, strategy)
    if not base.exists():
        return []
    found = sorted([p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("run")], key=run_sort_key)
    expected = [f"run{i}" for i in range(1, config.n_runs + 1)]
    ordered = [run for run in expected if run in found]
    return ordered or found


def stratified_source_split(
    rows: list[dict],
    labels: list[str],
    label2id: dict[str, int],
    test_size: float,
    random_state: int,
) -> tuple[list[dict], list[dict]]:
    if not rows:
        return [], []
    y = label_ids([row.get("label") for row in rows], labels, label2id)
    idx = np.arange(len(rows))
    try:
        train_idx, eval_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=y)
    except ValueError:
        train_idx, eval_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=None)
    return [rows[int(i)] for i in train_idx], [rows[int(i)] for i in eval_idx]


def load_strategy_run(
    root: Path,
    config: AnalysisConfig,
    labels: list[str],
    label2id: dict[str, int],
    strategy: str,
    run_name: str,
) -> dict:
    run_dir = output_base(root, config, strategy) / run_name
    result = {
        "strategy": strategy,
        "run": run_name,
        "run_dir": run_dir,
        "train_rows": [],
        "eval_rows": [],
        "test_rows": [],
        "analysis_rows": [],
        "eval_name": None,
    }
    if config.dataset_name == "climate_fever":
        source_rows = load_jsonl(run_dir / "preds2.jsonl")
        train_rows, eval_rows = stratified_source_split(
            source_rows, labels, label2id, config.test_size, config.random_state
        )
        result.update(
            train_rows=train_rows,
            eval_rows=eval_rows,
            test_rows=eval_rows,
            analysis_rows=source_rows,
            eval_name="test_from_preds2",
        )
        return result

    train_rows = load_jsonl(run_dir / "preds_train.jsonl")
    if config.dataset_name == "healthver":
        eval_rows = load_jsonl(run_dir / "preds_dev.jsonl")
        test_rows = load_jsonl(run_dir / "preds_test.jsonl")
        eval_name = "dev"
    else:
        eval_rows = load_jsonl(run_dir / "preds_validation.jsonl")
        test_rows = []
        eval_name = "validation"
    result.update(
        train_rows=train_rows,
        eval_rows=eval_rows,
        test_rows=test_rows,
        analysis_rows=eval_rows,
        eval_name=eval_name,
    )
    return result


def load_analysis_bundle(config: AnalysisConfig, root: Path | None = None) -> AnalysisBundle:
    root = root or find_project_root()
    labels, label2id, id2label, short_labels = make_label_helpers(config.dataset_name)
    results_dir = root / "results" / config.dataset_name
    meta_benchmark_df = pd.read_csv(results_dir / "meta_benchmark.csv")
    model_selection_df = pd.read_csv(results_dir / "model_selection.csv")
    final_comparison_path = results_dir / "final_comparison.csv"
    final_comparison_df = pd.read_csv(final_comparison_path) if final_comparison_path.exists() else pd.DataFrame()
    best_config = json.loads((results_dir / "best_config.json").read_text(encoding="utf-8"))
    if best_config.get("dataset") != config.dataset_name:
        raise ValueError(
            f"best_config dataset={best_config.get('dataset')} does not match {config.dataset_name}"
        )

    run_names = sorted(
        set(discover_run_names(root, config, "fuzzy")) | set(discover_run_names(root, config, "naive")),
        key=run_sort_key,
    )
    run_data = {strategy: {} for strategy in ["fuzzy", "naive"]}
    availability = []
    for strategy in ["fuzzy", "naive"]:
        for run in run_names:
            item = load_strategy_run(root, config, labels, label2id, strategy, run)
            run_data[strategy][run] = item
            availability.append(
                {
                    "dataset": config.dataset_name,
                    "strategy": strategy,
                    "provider": config.provider,
                    "run": run,
                    "train_rows": len(item["train_rows"]),
                    "eval_rows": len(item["eval_rows"]),
                    "test_rows": len(item["test_rows"]),
                    "analysis_rows": len(item["analysis_rows"]),
                    "eval_name": item["eval_name"],
                }
            )

    return AnalysisBundle(
        root=root,
        config=config,
        labels=labels,
        label2id=label2id,
        id2label=id2label,
        short_labels=short_labels,
        meta_benchmark_df=meta_benchmark_df,
        model_selection_df=model_selection_df,
        final_comparison_df=final_comparison_df,
        best_config=best_config,
        run_data=run_data,
        availability_df=pd.DataFrame(availability),
        run_names=run_names,
    )


def make_xgb(labels: list[str], random_state: int, n_jobs: int = -1):
    if XGBClassifier is None:
        raise RuntimeError("XGBoost is not available")
    return XGBClassifier(
        objective="multi:softprob",
        num_class=len(labels),
        n_estimators=300,
        max_depth=5,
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


def make_model(model_name: str, labels: list[str], params: dict | None, random_state: int):
    params = dict(params or {})
    if model_name == "LogisticRegression":
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=10000, class_weight="balanced", random_state=random_state)),
            ]
        )
    elif model_name == "RidgeClassifier":
        model = Pipeline([("scaler", StandardScaler()), ("clf", RidgeClassifier(class_weight="balanced"))])
    elif model_name == "LinearSVC":
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(class_weight="balanced", random_state=random_state, max_iter=10000)),
            ]
        )
    elif model_name == "RandomForest":
        model = RandomForestClassifier(class_weight="balanced", random_state=random_state, n_jobs=-1)
    elif model_name == "ExtraTrees":
        model = ExtraTreesClassifier(class_weight="balanced", random_state=random_state, n_jobs=-1)
    elif model_name == "GradientBoosting":
        model = GradientBoostingClassifier(random_state=random_state)
    elif model_name == "XGBoost":
        model = make_xgb(labels=labels, random_state=random_state)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    model.set_params(**params)
    return model


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    label_ids_for_schema = list(range(len(labels)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids_for_schema, zero_division=0
    )
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=label_ids_for_schema, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=label_ids_for_schema, average="weighted", zero_division=0)
        ),
    }
    for label, p_value, r_value, f_value in zip(labels, precision, recall, f1):
        out[f"precision_{label}"] = float(p_value)
        out[f"recall_{label}"] = float(r_value)
        out[f"f1_{label}"] = float(f_value)
    return out


def prediction_frame(
    run: str,
    method: str,
    rows: list[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: dict[int, str],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run": run,
            "method": method,
            "id": [row_key(row) for row in rows],
            "claim": [row.get("claim", "") for row in rows],
            "gold_id": y_true,
            "gold": [id2label[int(i)] for i in y_true],
            "pred_id": y_pred,
            "pred": [id2label[int(i)] for i in y_pred],
        }
    )


def rows_by_key(rows: list[dict]) -> dict[str, dict]:
    return {row_key(row): row for row in rows}


def aligned_rows(reference_rows: list[dict], candidate_rows: list[dict]) -> list[dict | None]:
    by_key = rows_by_key(candidate_rows)
    return [by_key.get(row_key(row)) for row in reference_rows]


def external_results_summary(bundle: AnalysisBundle):
    best = bundle.best_config
    best_summary = pd.DataFrame(
        [
            {
                "dataset": best["dataset"],
                "model": best["model"],
                "feature_set": best["feature_set"],
                "n_features": best.get("n_features"),
                "params": json.dumps(best.get("params", {}), sort_keys=True),
                **{f"grid_{k}": v for k, v in best.get("grid", {}).items() if isinstance(v, (int, float, str))},
                **{
                    f"final_{k}": v
                    for k, v in best.get("final_evaluation", {}).items()
                    if isinstance(v, (int, float, str))
                },
            }
        ]
    )
    preferred_eval = best.get("final_evaluation", {}).get("eval_split")
    benchmark_eval = bundle.meta_benchmark_df[bundle.meta_benchmark_df["split"].eq(preferred_eval)].copy()
    benchmark_summary = (
        benchmark_eval.groupby(["model", "feature_set", "n_features"], as_index=False)
        .agg(
            n_runs=("run", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
        )
        .fillna(0.0)
        .sort_values(["macro_f1_mean", "accuracy_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return best_summary, benchmark_summary


def evaluate_final_model(bundle: AnalysisBundle):
    config = bundle.config
    best = bundle.best_config
    model_name = best["model"]
    feature_set = best["feature_set"]
    params = best.get("params", {})
    records = []
    predictions = []
    artifacts = {}

    for run in bundle.run_names:
        item = bundle.run_data["fuzzy"].get(run, {})
        train_rows = item.get("train_rows", [])
        eval_rows = item.get("eval_rows", [])
        if not train_rows or not eval_rows:
            continue
        X_train = rows_to_frame(train_rows, feature_set, labels=bundle.labels).astype(float)
        X_eval = rows_to_frame(eval_rows, feature_set, labels=bundle.labels).astype(float)
        y_train = label_ids([row.get("label") for row in train_rows], bundle.labels, bundle.label2id)
        y_eval = label_ids([row.get("label") for row in eval_rows], bundle.labels, bundle.label2id)
        model = make_model(model_name, bundle.labels, params, config.random_state)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        for split_name, X_split, y_split, split_rows in [
            ("train", X_train, y_train, train_rows),
            (item.get("eval_name") or "eval", X_eval, y_eval, eval_rows),
        ]:
            start = time.perf_counter()
            pred = model.predict(X_split)
            predict_seconds = time.perf_counter() - start
            records.append(
                {
                    "run": run,
                    "method": CONSENSUS_META_METHOD,
                    "model": model_name,
                    "feature_set": feature_set,
                    "source": "consensus_meta_aggregator",
                    "split": split_name,
                    "n_features": X_train.shape[1],
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    **metric_row(y_split, pred, bundle.labels),
                }
            )
            if split_name != "train":
                predictions.append(prediction_frame(run, CONSENSUS_META_METHOD, split_rows, y_split, pred, bundle.id2label))
        artifacts[run] = {
            "model": model,
            "X_train": X_train,
            "y_train": y_train,
            "X_eval": X_eval,
            "y_eval": y_eval,
            "eval_rows": eval_rows,
            "feature_names": get_feature_columns(feature_set),
            "eval_name": item.get("eval_name") or "eval",
        }
    return pd.DataFrame(records), predictions, artifacts


def evaluate_fuzzy_naive(bundle: AnalysisBundle):
    records = []
    predictions = []
    for run in bundle.run_names:
        fuzzy_item = bundle.run_data["fuzzy"].get(run, {})
        eval_rows = fuzzy_item.get("eval_rows", [])
        if not eval_rows:
            continue
        y_eval = label_ids([row.get("label") for row in eval_rows], bundle.labels, bundle.label2id)
        for field, method in [
            ("pred_label_pre_arbiter", FUZZY_AGGREGATION_METHOD),
            ("pred_label", FUZZY_ARBITER_METHOD),
        ]:
            if any(row.get(field) is not None for row in eval_rows):
                pred = label_ids([row.get(field) for row in eval_rows], bundle.labels, bundle.label2id)
                records.append(
                    {
                        "run": run,
                        "method": method,
                        "source": "agentic_internal_baseline",
                        "split": fuzzy_item.get("eval_name"),
                        **metric_row(y_eval, pred, bundle.labels),
                    }
                )
                predictions.append(prediction_frame(run, method, eval_rows, y_eval, pred, bundle.id2label))

        naive_rows = bundle.run_data["naive"].get(run, {}).get("eval_rows", [])
        paired = [
            (fuzzy_row, naive_row)
            for fuzzy_row, naive_row in zip(eval_rows, aligned_rows(eval_rows, naive_rows))
            if naive_row is not None
        ]
        if paired:
            rows_paired = [fuzzy_row for fuzzy_row, _ in paired]
            y_naive = label_ids([row.get("label") for row in rows_paired], bundle.labels, bundle.label2id)
            pred_naive = label_ids([naive_row.get("pred_label") for _, naive_row in paired], bundle.labels, bundle.label2id)
            records.append(
                {
                    "run": run,
                    "method": SINGLE_AGENT_METHOD,
                    "source": "primary_system_baseline",
                    "split": fuzzy_item.get("eval_name"),
                    **metric_row(y_naive, pred_naive, bundle.labels),
                }
            )
            predictions.append(prediction_frame(run, SINGLE_AGENT_METHOD, rows_paired, y_naive, pred_naive, bundle.id2label))
    return pd.DataFrame(records), predictions


def make_text_baseline(config: AnalysisConfig):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=config.text_max_features,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=config.random_state)),
        ]
    )


def evaluate_text_embedding(bundle: AnalysisBundle):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        SentenceTransformer = None
        warnings.warn(f"sentence-transformers is not available: {exc}")
    else:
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

    config = bundle.config
    text_records = []
    embedding_records = []
    predictions = []
    embedding_model = None
    if SentenceTransformer is not None:
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                embedding_model = SentenceTransformer(config.embedding_model_name)
        except Exception as exc:
            warnings.warn(f"Sentence-BERT reference could not load {config.embedding_model_name}: {exc}")

    for run in bundle.run_names:
        item = bundle.run_data["fuzzy"].get(run, {})
        train_rows = item.get("train_rows", [])
        eval_rows = item.get("eval_rows", [])
        if not train_rows or not eval_rows:
            continue
        y_train = label_ids([row.get("label") for row in train_rows], bundle.labels, bundle.label2id)
        y_eval = label_ids([row.get("label") for row in eval_rows], bundle.labels, bundle.label2id)
        train_texts = [build_input_text(row) for row in train_rows]
        eval_texts = [build_input_text(row) for row in eval_rows]

        text_model = make_text_baseline(config)
        start = time.perf_counter()
        text_model.fit(train_texts, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        text_pred = text_model.predict(eval_texts)
        predict_seconds = time.perf_counter() - start
        text_records.append(
            {
                "run": run,
                "method": TFIDF_METHOD,
                "source": "textual_auxiliary_reference",
                "split": item.get("eval_name"),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
                **metric_row(y_eval, text_pred, bundle.labels),
            }
        )
        predictions.append(prediction_frame(run, TFIDF_METHOD, eval_rows, y_eval, text_pred, bundle.id2label))

        if embedding_model is not None:
            start = time.perf_counter()
            X_train_emb = embedding_model.encode(
                train_texts,
                batch_size=config.embedding_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            X_eval_emb = embedding_model.encode(
                eval_texts,
                batch_size=config.embedding_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            encode_seconds = time.perf_counter() - start
            emb_clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=config.random_state)
            start = time.perf_counter()
            emb_clf.fit(X_train_emb, y_train)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            emb_pred = emb_clf.predict(X_eval_emb)
            predict_seconds = time.perf_counter() - start
            embedding_records.append(
                {
                    "run": run,
                    "method": SBERT_METHOD,
                    "source": "textual_auxiliary_reference",
                    "split": item.get("eval_name"),
                    "encode_seconds": encode_seconds,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    **metric_row(y_eval, emb_pred, bundle.labels),
                }
            )
            predictions.append(prediction_frame(run, SBERT_METHOD, eval_rows, y_eval, emb_pred, bundle.id2label))
    return pd.DataFrame(text_records), pd.DataFrame(embedding_records), predictions


def comparison_summary(all_metric_df: pd.DataFrame) -> pd.DataFrame:
    if all_metric_df.empty:
        return pd.DataFrame()
    frame = all_metric_df.copy()
    if "source" not in frame.columns:
        frame["source"] = frame.get("method_level", "comparison")
    if "fit_seconds" not in frame.columns:
        frame["fit_seconds"] = frame.get("train_time_seconds", 0.0)
    if "predict_seconds" not in frame.columns:
        frame["predict_seconds"] = frame.get("predict_time_seconds", 0.0)
    if "train_eval_gap" not in frame.columns:
        frame["train_eval_gap"] = 0.0
    return (
        frame.groupby(["method", "source"], as_index=False)
        .agg(
            n_runs=("run", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            train_eval_gap_mean=("train_eval_gap", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
            predict_seconds_mean=("predict_seconds", "mean"),
        )
        .fillna(0.0)
        .sort_values(["macro_f1_mean", "accuracy_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )


def selection_protocol_summary(bundle: AnalysisBundle) -> pd.DataFrame:
    best = bundle.best_config
    scope = best.get("candidate_scope", {})
    grid = best.get("grid", {})
    rows = [
        {"item": "selected_model", "value": best.get("model")},
        {"item": "selected_feature_set", "value": best.get("feature_set")},
        {"item": "selected_n_features", "value": best.get("n_features")},
        {"item": "selection_protocol", "value": scope.get("selection_protocol")},
        {"item": "models_considered", "value": len(scope.get("models", []))},
        {"item": "feature_sets_considered", "value": len(scope.get("feature_sets", []))},
        {"item": "screened_model_feature_pairs", "value": scope.get("screening", {}).get("n_model_feature_pairs")},
        {"item": "screening_fold_executions", "value": scope.get("screening", {}).get("n_fold_executions")},
        {"item": "tuned_model_feature_pairs", "value": scope.get("tuning", {}).get("n_model_feature_pairs")},
        {"item": "tuning_fold_executions", "value": scope.get("tuning", {}).get("n_fold_executions")},
        {"item": "total_fold_executions", "value": grid.get("n_fold_executions")},
        {"item": "cv_macro_f1_mean", "value": grid.get("cv_macro_f1_mean")},
        {"item": "cv_macro_f1_std", "value": grid.get("cv_macro_f1_std")},
        {"item": "selection_score", "value": grid.get("selection_score")},
    ]
    return pd.DataFrame(rows)


def selection_shortlist_frame(bundle: AnalysisBundle) -> pd.DataFrame:
    pairs = bundle.best_config.get("candidate_scope", {}).get("tuning", {}).get("pairs", [])
    if not pairs:
        return pd.DataFrame()
    return pd.DataFrame(pairs)


def plot_comparison_summary(all_metric_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    if all_metric_df.empty or summary_df.empty:
        return
    plot_df = summary_df.sort_values("macro_f1_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, y="method", x="macro_f1_mean", ax=ax, color="steelblue")
    ax.errorbar(
        plot_df["macro_f1_mean"],
        np.arange(len(plot_df)),
        xerr=plot_df["macro_f1_std"],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    for idx, row in plot_df.reset_index(drop=True).iterrows():
        ax.text(
            min(float(row["macro_f1_mean"]) + float(row["macro_f1_std"]) + 0.015, 0.98),
            idx,
            mean_std_label(row["macro_f1_mean"], row["macro_f1_std"]),
            va="center",
            fontsize=8,
        )
    ax.set_title("Mean Macro-F1 Across Runs")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean macro-F1 +/- std")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=all_metric_df, y="method", x="macro_f1", ax=ax, color="lightsteelblue", showfliers=False)
    sns.stripplot(data=all_metric_df, y="method", x="macro_f1", ax=ax, color="black", alpha=0.65)
    ax.set_title("Run Variability")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()


def plot_external_results(best_summary: pd.DataFrame, benchmark_summary: pd.DataFrame, model_selection_df: pd.DataFrame) -> None:
    """Plot compact summaries of the externally generated benchmark artifacts."""
    if not best_summary.empty:
        best = best_summary.iloc[0]
        metrics = pd.DataFrame(
            [
                {
                    "metric": "CV macro-F1",
                    "value": best.get("grid_cv_macro_f1_mean", np.nan),
                    "std": best.get("grid_cv_macro_f1_std", 0.0),
                },
                {"metric": "Eval macro-F1", "value": best.get("final_eval_macro_f1_mean", np.nan), "std": 0.0},
                {"metric": "Eval accuracy", "value": best.get("final_eval_accuracy_mean", np.nan), "std": 0.0},
                {"metric": "Eval weighted-F1", "value": best.get("final_eval_weighted_f1_mean", np.nan), "std": 0.0},
            ]
        ).dropna().reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        sns.barplot(data=metrics, x="value", y="metric", ax=ax, color="steelblue")
        ax.errorbar(
            metrics["value"],
            np.arange(len(metrics)),
            xerr=metrics["std"].fillna(0.0),
            fmt="none",
            ecolor="black",
            capsize=3,
        )
        for idx, row in metrics.iterrows():
            ax.text(
                min(float(row["value"]) + float(row["std"]) + 0.015, 0.98),
                idx,
                mean_std_label(row["value"], row["std"]),
                va="center",
                fontsize=8,
            )
        ax.set_title(f"Best Config: {best.get('model')} / {best.get('feature_set')}")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Score")
        ax.set_ylabel("")
        plt.tight_layout()
        plt.show()

    if not benchmark_summary.empty:
        bench = benchmark_summary.head(12).sort_values("macro_f1_mean", ascending=True)
        bench["candidate"] = bench["model"].astype(str) + " | " + bench["feature_set"].astype(str)
        fig, ax = plt.subplots(figsize=(10, 7))
        plot_horizontal_mean_std(
            bench,
            "candidate",
            "macro_f1_mean",
            "macro_f1_std",
            ax,
            title="Benchmark Leaderboard",
            xlabel="Mean macro-F1 +/- std",
            color="seagreen",
            xlim=(0, 1),
        )
        ax.tick_params(axis="y", labelsize=8)
        plt.tight_layout()
        plt.show()

    if not model_selection_df.empty:
        selection = model_selection_df.head(15).copy()
        selection["candidate"] = selection["rank"].astype(str) + " | " + selection["params_json"].astype(str)
        selection = selection.sort_values("selection_score", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 7))
        if {"cv_macro_f1_mean", "cv_macro_f1_std"}.issubset(selection.columns):
            plot_horizontal_mean_std(
                selection,
                "candidate",
                "cv_macro_f1_mean",
                "cv_macro_f1_std",
                ax,
                title="Grid Search Top Candidates",
                xlabel="CV macro-F1 +/- std",
                color="darkcyan",
                xlim=(0, 1),
            )
        else:
            sns.barplot(data=selection, x="selection_score", y="candidate", ax=ax, color="seagreen")
            ax.set_title("Grid Search Top Candidates")
            ax.set_xlabel("Selection score")
            ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=7)
        plt.tight_layout()
        plt.show()


def benchmark_eval_frame(bundle: AnalysisBundle) -> pd.DataFrame:
    preferred_eval = bundle.best_config.get("final_evaluation", {}).get("eval_split")
    frame = bundle.meta_benchmark_df.copy()
    if preferred_eval in set(frame["split"].astype(str)):
        return frame[frame["split"].eq(preferred_eval)].copy()
    return frame[~frame["split"].eq("train")].copy()


def benchmark_train_eval_frame(bundle: AnalysisBundle) -> pd.DataFrame:
    preferred_eval = bundle.best_config.get("final_evaluation", {}).get("eval_split")
    frame = bundle.meta_benchmark_df.copy()
    if preferred_eval in set(frame["split"].astype(str)):
        return frame[frame["split"].isin(["train", preferred_eval])].copy()
    return frame.copy()


def mean_std_label(mean_value: float, std_value: float | None) -> str:
    std = 0.0 if std_value is None or pd.isna(std_value) else float(std_value)
    return f"{float(mean_value):.3f} +/- {std:.3f}"


def plot_horizontal_mean_std(
    data: pd.DataFrame,
    y_col: str,
    mean_col: str,
    std_col: str,
    ax,
    *,
    title: str,
    xlabel: str,
    color: str,
    xlim: tuple[float, float] | None = None,
) -> None:
    if data.empty:
        ax.axis("off")
        return
    plot_df = data.sort_values(mean_col, ascending=True).reset_index(drop=True)
    sns.barplot(data=plot_df, x=mean_col, y=y_col, ax=ax, color=color)
    mean_plus_std = plot_df[mean_col] + plot_df[std_col].fillna(0.0)
    if xlim is None:
        ax.set_xlim(0, max(float(mean_plus_std.max()) * 1.25, 1e-6))
    ax.errorbar(
        plot_df[mean_col],
        np.arange(len(plot_df)),
        xerr=plot_df[std_col].fillna(0.0),
        fmt="none",
        ecolor="black",
        capsize=3,
        lw=1,
    )
    right = xlim[1] if xlim else max(float(plot_df[mean_col].max()), 1e-9) * 1.15
    for idx, row in plot_df.iterrows():
        std = 0.0 if pd.isna(row[std_col]) else float(row[std_col])
        x = float(row[mean_col]) + std + (0.012 * right)
        ha = "left"
        if xlim and x > xlim[1] * 0.92:
            x = float(row[mean_col]) - 0.012 * right
            ha = "right"
        ax.text(
            x,
            idx,
            mean_std_label(row[mean_col], row[std_col]),
            va="center",
            ha=ha,
            fontsize=8,
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    if xlim:
        ax.set_xlim(*xlim)


def heatmap_mean_std(
    summary: pd.DataFrame,
    row_col: str,
    col_col: str,
    mean_col: str,
    std_col: str,
    ax,
    *,
    title: str,
    cmap: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> None:
    if summary.empty:
        ax.axis("off")
        return
    mean_pivot = summary.pivot(index=row_col, columns=col_col, values=mean_col)
    std_pivot = summary.pivot(index=row_col, columns=col_col, values=std_col).reindex_like(mean_pivot)
    annot = mean_pivot.copy().astype(object)
    for row in mean_pivot.index:
        for col in mean_pivot.columns:
            mean_value = mean_pivot.loc[row, col]
            if pd.isna(mean_value):
                annot.loc[row, col] = ""
            else:
                annot.loc[row, col] = mean_std_label(mean_value, std_pivot.loc[row, col])
    sns.heatmap(
        mean_pivot,
        annot=annot,
        fmt="",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        ax=ax,
        cbar_kws={"label": "Mean"},
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")


def meta_gap_frame(bundle: AnalysisBundle) -> pd.DataFrame:
    frame = benchmark_train_eval_frame(bundle)
    if frame.empty:
        return pd.DataFrame()
    preferred_eval = bundle.best_config.get("final_evaluation", {}).get("eval_split")
    gap_df = frame.pivot_table(
        index=["run", "model", "feature_set"],
        columns="split",
        values="macro_f1",
        aggfunc="first",
    ).reset_index()
    eval_col = preferred_eval if preferred_eval in gap_df.columns else next(
        (col for col in gap_df.columns if col not in {"run", "model", "feature_set", "train"}), None
    )
    if eval_col and "train" in gap_df.columns:
        gap_df["generalization_gap"] = (gap_df["train"] - gap_df[eval_col]).clip(lower=0.0)
        gap_df["eval_macro_f1"] = gap_df[eval_col]
        return gap_df
    return pd.DataFrame()


def summarize_eval_by(eval_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if eval_df.empty:
        return pd.DataFrame()
    return (
        eval_df.groupby(group_cols, as_index=False)
        .agg(
            n_runs=("run", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            train_time_seconds_mean=("train_time_seconds", "mean"),
            train_time_seconds_std=("train_time_seconds", "std"),
            predict_time_seconds_mean=("predict_time_seconds", "mean"),
            predict_time_seconds_std=("predict_time_seconds", "std"),
            n_features=("n_features", "median"),
        )
        .fillna(0.0)
    )


def article_model_performance_table(bundle: AnalysisBundle) -> pd.DataFrame:
    """Compact model-level table suitable for article text or appendix."""
    eval_df = benchmark_eval_frame(bundle)
    if eval_df.empty:
        return pd.DataFrame()
    summary = summarize_eval_by(eval_df, ["model"]).sort_values("macro_f1_mean", ascending=False)
    table = summary[
        [
            "model",
            "n_runs",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "weighted_f1_mean",
            "weighted_f1_std",
            "train_time_seconds_mean",
            "train_time_seconds_std",
        ]
    ].copy()
    table["accuracy"] = table.apply(lambda row: mean_std_label(row["accuracy_mean"], row["accuracy_std"]), axis=1)
    table["macro_f1"] = table.apply(lambda row: mean_std_label(row["macro_f1_mean"], row["macro_f1_std"]), axis=1)
    table["weighted_f1"] = table.apply(
        lambda row: mean_std_label(row["weighted_f1_mean"], row["weighted_f1_std"]), axis=1
    )
    table["train_time_seconds"] = table.apply(
        lambda row: mean_std_label(row["train_time_seconds_mean"], row["train_time_seconds_std"]), axis=1
    )
    return table[
        [
            "model",
            "n_runs",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "train_time_seconds",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "weighted_f1_mean",
            "weighted_f1_std",
            "train_time_seconds_mean",
            "train_time_seconds_std",
        ]
    ].reset_index(drop=True)


def benchmark_leaderboard_table(bundle: AnalysisBundle) -> pd.DataFrame:
    """Full benchmark leaderboard by model and feature set."""
    eval_df = benchmark_eval_frame(bundle)
    if eval_df.empty:
        return pd.DataFrame()
    summary = summarize_eval_by(eval_df, ["model", "feature_set", "n_features"]).sort_values(
        ["macro_f1_mean", "accuracy_mean"], ascending=[False, False]
    )
    table = summary.copy().reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table["accuracy"] = table.apply(lambda row: mean_std_label(row["accuracy_mean"], row["accuracy_std"]), axis=1)
    table["macro_f1"] = table.apply(lambda row: mean_std_label(row["macro_f1_mean"], row["macro_f1_std"]), axis=1)
    table["weighted_f1"] = table.apply(
        lambda row: mean_std_label(row["weighted_f1_mean"], row["weighted_f1_std"]), axis=1
    )
    table["train_time_seconds"] = table.apply(
        lambda row: mean_std_label(row["train_time_seconds_mean"], row["train_time_seconds_std"]), axis=1
    )
    table["predict_time_seconds"] = table.apply(
        lambda row: mean_std_label(row["predict_time_seconds_mean"], row["predict_time_seconds_std"]), axis=1
    )
    return table[
        [
            "rank",
            "model",
            "feature_set",
            "n_features",
            "n_runs",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "train_time_seconds",
            "predict_time_seconds",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "weighted_f1_mean",
            "weighted_f1_std",
        ]
    ]


def plot_meta_classifier_block(bundle: AnalysisBundle) -> None:
    """Classifier-focused benchmark block with mean +/- std across runs/configurations."""
    eval_df = benchmark_eval_frame(bundle)
    if eval_df.empty:
        return
    model_summary = summarize_eval_by(eval_df, ["model"]).sort_values("macro_f1_mean", ascending=False)
    gap_df = meta_gap_frame(bundle)
    if not gap_df.empty:
        gap_summary = (
            gap_df.groupby("model", as_index=False)
            .agg(
                generalization_gap_mean=("generalization_gap", "mean"),
                generalization_gap_std=("generalization_gap", "std"),
            )
            .fillna(0.0)
        )
    else:
        gap_summary = pd.DataFrame(columns=["model", "generalization_gap_mean", "generalization_gap_std"])

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_horizontal_mean_std(
        model_summary,
        "model",
        "macro_f1_mean",
        "macro_f1_std",
        ax,
        title="Classifiers: Macro-F1",
        xlabel="Mean macro-F1 +/- std",
        color="steelblue",
        xlim=(0, 1),
    )
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_horizontal_mean_std(
        model_summary,
        "model",
        "accuracy_mean",
        "accuracy_std",
        ax,
        title="Classifiers: Accuracy",
        xlabel="Mean accuracy +/- std",
        color="slategray",
        xlim=(0, 1),
    )
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_horizontal_mean_std(
        model_summary,
        "model",
        "train_time_seconds_mean",
        "train_time_seconds_std",
        ax,
        title="Classifiers: Fit Time",
        xlabel="Mean train seconds +/- std",
        color="darkorange",
        xlim=None,
    )
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_horizontal_mean_std(
        gap_summary,
        "model",
        "generalization_gap_mean",
        "generalization_gap_std",
        ax,
        title="Classifiers: Train-Eval Gap",
        xlabel="Mean macro-F1 gap +/- std",
        color="indianred",
        xlim=None,
    )
    plt.tight_layout()
    plt.show()


def plot_meta_feature_block(bundle: AnalysisBundle) -> None:
    """Feature-set-focused benchmark block with mean +/- std across models/runs."""
    eval_df = benchmark_eval_frame(bundle)
    if eval_df.empty:
        return
    feature_summary = summarize_eval_by(eval_df, ["feature_set"]).sort_values("macro_f1_mean", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_horizontal_mean_std(
        feature_summary,
        "feature_set",
        "macro_f1_mean",
        "macro_f1_std",
        ax,
        title="Feature Sets: Macro-F1",
        xlabel="Mean macro-F1 +/- std",
        color="seagreen",
        xlim=(0, 1),
    )
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_horizontal_mean_std(
        feature_summary,
        "feature_set",
        "weighted_f1_mean",
        "weighted_f1_std",
        ax,
        title="Feature Sets: Weighted-F1",
        xlabel="Mean weighted-F1 +/- std",
        color="teal",
        xlim=(0, 1),
    )
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_horizontal_mean_std(
        feature_summary,
        "feature_set",
        "predict_time_seconds_mean",
        "predict_time_seconds_std",
        ax,
        title="Feature Sets: Predict Time",
        xlabel="Mean predict seconds +/- std",
        color="mediumpurple",
        xlim=None,
    )
    plt.tight_layout()
    plt.show()


def plot_meta_interaction_block(bundle: AnalysisBundle) -> None:
    """Model x feature-set interaction block with mean +/- std annotations."""
    eval_df = benchmark_eval_frame(bundle)
    if eval_df.empty:
        return
    combo_summary = summarize_eval_by(eval_df, ["model", "feature_set"])
    gap_df = meta_gap_frame(bundle)
    if not gap_df.empty:
        gap_summary = (
            gap_df.groupby(["model", "feature_set"], as_index=False)
            .agg(
                generalization_gap_mean=("generalization_gap", "mean"),
                generalization_gap_std=("generalization_gap", "std"),
            )
            .fillna(0.0)
        )
    else:
        gap_summary = pd.DataFrame()

    fig, ax = plt.subplots(figsize=(13, 7))
    heatmap_mean_std(
        combo_summary,
        "model",
        "feature_set",
        "macro_f1_mean",
        "macro_f1_std",
        ax,
        title="Model x Feature Set: Macro-F1",
        cmap="viridis",
    )
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(13, 7))
    heatmap_mean_std(
        combo_summary,
        "model",
        "feature_set",
        "weighted_f1_mean",
        "weighted_f1_std",
        ax,
        title="Model x Feature Set: Weighted-F1",
        cmap="mako",
    )
    plt.tight_layout()
    plt.show()

    if not gap_summary.empty:
        fig, ax = plt.subplots(figsize=(13, 7))
        heatmap_mean_std(
            gap_summary,
            "model",
            "feature_set",
            "generalization_gap_mean",
            "generalization_gap_std",
            ax,
            title="Model x Feature Set: Train-Eval Gap",
            cmap="rocket_r",
            vmin=0.0,
            vmax=max(0.01, float(gap_summary["generalization_gap_mean"].max())),
        )
        plt.tight_layout()
        plt.show()


def plot_meta_benchmark_overview(bundle: AnalysisBundle) -> None:
    """Visual overview of model and feature-set performance from meta_benchmark.csv."""
    eval_df = benchmark_eval_frame(bundle)
    if eval_df.empty:
        return

    model_summary = (
        eval_df.groupby("model", as_index=False)
        .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"))
        .fillna(0.0)
        .sort_values("macro_f1_mean", ascending=False)
    )
    feature_summary = (
        eval_df.groupby("feature_set", as_index=False)
        .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"), n_features=("n_features", "median"))
        .fillna(0.0)
        .sort_values("macro_f1_mean", ascending=False)
    )
    combo_summary = (
        eval_df.groupby(["model", "feature_set"], as_index=False)
        .agg(macro_f1_mean=("macro_f1", "mean"))
        .pivot(index="model", columns="feature_set", values="macro_f1_mean")
    )

    fig, axes = plt.subplots(2, 2, figsize=(20, 13))
    model_plot = model_summary.sort_values("macro_f1_mean", ascending=True)
    sns.barplot(data=model_plot, x="macro_f1_mean", y="model", ax=axes[0, 0], color="steelblue")
    axes[0, 0].errorbar(
        model_plot["macro_f1_mean"],
        np.arange(len(model_plot)),
        xerr=model_plot["macro_f1_std"],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[0, 0].set_title("Classifier Performance")
    axes[0, 0].set_xlim(0, 1)
    axes[0, 0].set_xlabel("Mean macro-F1")
    axes[0, 0].set_ylabel("")

    feature_plot = feature_summary.sort_values("macro_f1_mean", ascending=True)
    sns.barplot(data=feature_plot, x="macro_f1_mean", y="feature_set", ax=axes[0, 1], color="seagreen")
    axes[0, 1].errorbar(
        feature_plot["macro_f1_mean"],
        np.arange(len(feature_plot)),
        xerr=feature_plot["macro_f1_std"],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[0, 1].set_title("Feature Set Performance")
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_xlabel("Mean macro-F1")
    axes[0, 1].set_ylabel("")

    sns.heatmap(combo_summary, annot=True, fmt=".3f", cmap="viridis", ax=axes[1, 0])
    axes[1, 0].set_title("Model x Feature Set Macro-F1")
    axes[1, 0].set_xlabel("Feature set")
    axes[1, 0].set_ylabel("Model")

    scatter_df = eval_df.groupby(["model", "feature_set", "n_features"], as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"), train_time_seconds_mean=("train_time_seconds", "mean")
    )
    sns.scatterplot(
        data=scatter_df,
        x="n_features",
        y="macro_f1_mean",
        hue="model",
        size="train_time_seconds_mean",
        sizes=(40, 280),
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Feature Count, Runtime, and Performance")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_xlabel("Number of features")
    axes[1, 1].set_ylabel("Mean macro-F1")
    axes[1, 1].legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_meta_benchmark_stability(bundle: AnalysisBundle) -> None:
    """Show run-level variability and train/eval gaps across meta benchmark candidates."""
    frame = benchmark_train_eval_frame(bundle)
    eval_df = benchmark_eval_frame(bundle)
    if frame.empty or eval_df.empty:
        return

    preferred_eval = bundle.best_config.get("final_evaluation", {}).get("eval_split")
    gap_df = frame.pivot_table(
        index=["run", "model", "feature_set"],
        columns="split",
        values="macro_f1",
        aggfunc="first",
    ).reset_index()
    eval_col = preferred_eval if preferred_eval in gap_df.columns else next(
        (col for col in gap_df.columns if col not in {"run", "model", "feature_set", "train"}), None
    )
    if eval_col and "train" in gap_df.columns:
        gap_df["generalization_gap"] = (gap_df["train"] - gap_df[eval_col]).clip(lower=0.0)
    else:
        gap_df["generalization_gap"] = np.nan

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    sns.boxplot(data=eval_df, x="macro_f1", y="model", ax=axes[0], color="lightsteelblue", showfliers=False)
    sns.stripplot(data=eval_df, x="macro_f1", y="model", ax=axes[0], color="black", alpha=0.45, size=3)
    axes[0].set_title("Run Variability by Classifier")
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Eval macro-F1")
    axes[0].set_ylabel("")

    sns.boxplot(data=eval_df, x="macro_f1", y="feature_set", ax=axes[1], color="palegreen", showfliers=False)
    sns.stripplot(data=eval_df, x="macro_f1", y="feature_set", ax=axes[1], color="black", alpha=0.45, size=3)
    axes[1].set_title("Run Variability by Feature Set")
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Eval macro-F1")
    axes[1].set_ylabel("")

    gap_plot = gap_df.dropna(subset=["generalization_gap"])
    if not gap_plot.empty:
        sns.boxplot(data=gap_plot, x="generalization_gap", y="model", ax=axes[2], color="mistyrose", showfliers=False)
        sns.stripplot(data=gap_plot, x="generalization_gap", y="model", ax=axes[2], color="black", alpha=0.45, size=3)
        axes[2].axvline(0, color="black", lw=1)
        axes[2].set_title("Train-Eval Gap by Classifier")
        axes[2].set_xlabel("Macro-F1 gap")
        axes[2].set_ylabel("")
    else:
        axes[2].axis("off")
    plt.tight_layout()
    plt.show()


def plot_meta_class_metrics(bundle: AnalysisBundle) -> None:
    """Plot per-class precision, recall, and F1 using dynamic benchmark columns."""
    eval_df = benchmark_eval_frame(bundle)
    if eval_df.empty:
        return
    metric_prefixes = [
        ("Precision", "precision_"),
        ("Recall", "recall_"),
        ("F1", "f1_"),
    ]
    available = [(name, prefix) for name, prefix in metric_prefixes if any(col.startswith(prefix) for col in eval_df.columns)]
    if not available:
        return
    for metric_name, prefix in available:
        rows = []
        class_cols = [col for col in eval_df.columns if col.startswith(prefix)]
        for col in class_cols:
            label = col.replace(prefix, "", 1)
            for _, row in eval_df.iterrows():
                rows.append(
                    {
                        "model": row["model"],
                        "feature_set": row["feature_set"],
                        "label": label,
                        "value": row[col],
                    }
                )
        class_df = pd.DataFrame(rows)
        by_model = (
            class_df.groupby(["model", "label"], as_index=False)
            .agg(value_mean=("value", "mean"), value_std=("value", "std"))
            .fillna(0.0)
        )
        fig, ax = plt.subplots(figsize=(9, 6))
        heatmap_mean_std(
            by_model,
            "model",
            "label",
            "value_mean",
            "value_std",
            ax,
            title=f"Per-Class {metric_name} by Classifier",
            cmap="mako",
        )
        plt.tight_layout()
        plt.show()

        by_feature = (
            class_df.groupby(["feature_set", "label"], as_index=False)
            .agg(value_mean=("value", "mean"), value_std=("value", "std"))
            .fillna(0.0)
        )
        fig, ax = plt.subplots(figsize=(9, 6))
        heatmap_mean_std(
            by_feature,
            "feature_set",
            "label",
            "value_mean",
            "value_std",
            ax,
            title=f"Per-Class {metric_name} by Feature Set",
            cmap="mako",
        )
        plt.tight_layout()
        plt.show()


def normalized_confusion_mean_std(
    predictions: pd.DataFrame,
    label_ids_for_schema: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    matrices = []
    groups = predictions.groupby("run", sort=False) if "run" in predictions.columns else [(None, predictions)]
    for _, run_predictions in groups:
        cm = confusion_matrix(
            run_predictions["gold_id"],
            run_predictions["pred_id"],
            labels=label_ids_for_schema,
        ).astype(float)
        denom = cm.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        matrices.append(cm / denom)
    if not matrices:
        shape = (len(label_ids_for_schema), len(label_ids_for_schema))
        return np.zeros(shape), np.zeros(shape)
    stack = np.stack(matrices)
    cm_mean = stack.mean(axis=0)
    cm_std = stack.std(axis=0, ddof=1) if len(matrices) > 1 else np.zeros_like(cm_mean)
    return cm_mean, cm_std


def plot_confusions(predictions_df: pd.DataFrame, labels: list[str], short_labels: list[str]) -> None:
    if predictions_df.empty:
        return
    label_ids_for_schema = list(range(len(labels)))
    methods = [
        method
        for method in [
            CONSENSUS_META_METHOD,
            FUZZY_ARBITER_METHOD,
            FUZZY_AGGREGATION_METHOD,
            SINGLE_AGENT_METHOD,
            TFIDF_METHOD,
            SBERT_METHOD,
        ]
        if method in set(predictions_df["method"])
    ]
    if not methods:
        return
    ncols = min(3, len(methods))
    nrows = math.ceil(len(methods) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.9 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, method in zip(axes, methods):
        sub = predictions_df[predictions_df["method"].eq(method)]
        cm_mean, cm_std = normalized_confusion_mean_std(sub, label_ids_for_schema)
        annot = np.empty_like(cm_mean, dtype=object)
        for row_idx in range(cm_mean.shape[0]):
            for col_idx in range(cm_mean.shape[1]):
                annot[row_idx, col_idx] = f"{cm_mean[row_idx, col_idx]:.2f}\n+/- {cm_std[row_idx, col_idx]:.2f}"
        sns.heatmap(
            pd.DataFrame(cm_mean, index=short_labels, columns=short_labels),
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            ax=ax,
            annot_kws={"fontsize": 14},
            cbar_kws={"label": "Mean"},
        )
        ax.set_title(method)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
    for ax in axes[len(methods) :]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_case_counts(case_counts: pd.DataFrame) -> None:
    if case_counts.empty:
        return
    order = ["meta_fixes_fuzzy", "meta_breaks_fuzzy", "both_wrong", "both_correct"]
    plot_df = case_counts.copy()
    plot_df["case_type"] = pd.Categorical(plot_df["case_type"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("case_type")
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=plot_df, x="n", y="case_type", color="steelblue")
    plt.title("Consensus Meta-Aggregator vs Fuzzy + Arbiter Cases")
    plt.xlabel("Examples")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()


def case_analysis(predictions_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if predictions_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    wide = predictions_df.pivot_table(
        index=["run", "id", "claim", "gold"], columns="method", values="pred", aggfunc="first"
    ).reset_index()
    if CONSENSUS_META_METHOD not in wide.columns or FUZZY_ARBITER_METHOD not in wide.columns:
        return wide, pd.DataFrame()
    wide["meta_correct"] = wide[CONSENSUS_META_METHOD].eq(wide["gold"])
    wide["fuzzy_post_correct"] = wide[FUZZY_ARBITER_METHOD].eq(wide["gold"])
    wide["case_type"] = np.select(
        [
            wide["meta_correct"] & ~wide["fuzzy_post_correct"],
            ~wide["meta_correct"] & wide["fuzzy_post_correct"],
            wide["meta_correct"] & wide["fuzzy_post_correct"],
        ],
        ["meta_fixes_fuzzy", "meta_breaks_fuzzy", "both_correct"],
        default="both_wrong",
    )
    counts = wide["case_type"].value_counts().rename_axis("case_type").reset_index(name="n")
    return wide, counts


def final_model_diagnostics(bundle: AnalysisBundle, artifacts: dict[str, dict]) -> pd.DataFrame:
    """Per-example diagnostic frame for the reconstructed final meta-model."""
    rows = []
    for run, artifact in artifacts.items():
        model = artifact["model"]
        X_eval = artifact["X_eval"]
        y_eval = np.asarray(artifact["y_eval"], dtype=int)
        pred = np.asarray(model.predict(X_eval), dtype=int)
        proba = predict_proba_for_lime(model, X_eval.to_numpy(), artifact["feature_names"], len(bundle.labels))
        pred_conf = proba[np.arange(len(pred)), pred]
        gold_score = proba[np.arange(len(pred)), y_eval]
        sorted_scores = np.sort(proba, axis=1)
        margin = sorted_scores[:, -1] - sorted_scores[:, -2] if proba.shape[1] > 1 else pred_conf
        for idx, source_row in enumerate(artifact["eval_rows"]):
            gold = bundle.id2label[int(y_eval[idx])]
            pred_label = bundle.id2label[int(pred[idx])]
            correct = bool(pred[idx] == y_eval[idx])
            rows.append(
                {
                    "run": run,
                    "id": row_key(source_row),
                    "claim": source_row.get("claim"),
                    "gold": gold,
                    "pred": pred_label,
                    "correct": correct,
                    "pred_confidence": float(pred_conf[idx]),
                    "gold_score": float(gold_score[idx]),
                    "margin": float(margin[idx]),
                    "gold_residual": float(1.0 - gold_score[idx]),
                    "error_transition": "correct" if correct else f"{gold} -> {pred_label}",
                }
            )
    return pd.DataFrame(rows)


def final_model_feature_residuals(artifacts: dict[str, dict]) -> pd.DataFrame:
    """Feature profile comparing final-model errors against correct predictions."""
    rows = []
    for run, artifact in artifacts.items():
        model = artifact["model"]
        X_eval = artifact["X_eval"].astype(float)
        y_eval = np.asarray(artifact["y_eval"], dtype=int)
        pred = np.asarray(model.predict(X_eval), dtype=int)
        correct_mask = pred == y_eval
        if correct_mask.all() or (~correct_mask).all():
            continue
        for feature in artifact["feature_names"]:
            values = X_eval[feature].to_numpy(dtype=float)
            correct_values = values[correct_mask]
            error_values = values[~correct_mask]
            pooled_std = float(np.nanstd(values))
            if pooled_std == 0 or np.isnan(pooled_std):
                continue
            rows.append(
                {
                    "run": run,
                    "feature": feature,
                    "mean_correct": float(np.nanmean(correct_values)),
                    "mean_error": float(np.nanmean(error_values)),
                    "std_all": pooled_std,
                    "standardized_error_minus_correct": float(
                        (np.nanmean(error_values) - np.nanmean(correct_values)) / pooled_std
                    ),
                    "n_correct": int(correct_mask.sum()),
                    "n_error": int((~correct_mask).sum()),
                }
            )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .groupby("feature", as_index=False)
        .agg(
            mean_correct=("mean_correct", "mean"),
            mean_error=("mean_error", "mean"),
            standardized_diff_mean=("standardized_error_minus_correct", "mean"),
            standardized_diff_std=("standardized_error_minus_correct", "std"),
            n_error=("n_error", "sum"),
        )
        .fillna(0.0)
        .assign(abs_standardized_diff=lambda frame: frame["standardized_diff_mean"].abs())
        .sort_values("abs_standardized_diff", ascending=False)
        .reset_index(drop=True)
    )


def plot_final_model_error_analysis(diagnostics_df: pd.DataFrame) -> None:
    if diagnostics_df.empty:
        return
    frame = diagnostics_df.copy()
    frame["error"] = ~frame["correct"]
    per_run_label = frame.groupby(["run", "gold"], as_index=False).agg(error_rate=("error", "mean"))
    label_summary = (
        per_run_label.groupby("gold", as_index=False)
        .agg(error_rate_mean=("error_rate", "mean"), error_rate_std=("error_rate", "std"))
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_horizontal_mean_std(
        label_summary,
        "gold",
        "error_rate_mean",
        "error_rate_std",
        ax,
        title="Final Meta-Model Error Rate by Gold Label",
        xlabel="Mean error rate +/- std",
        color="indianred",
        xlim=(0, 1),
    )
    plt.tight_layout()
    plt.show()

    errors = frame[~frame["correct"]]
    if not errors.empty:
        transitions = (
            errors["error_transition"]
            .value_counts()
            .head(15)
            .rename_axis("transition")
            .reset_index(name="n")
            .sort_values("n", ascending=True)
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=transitions, x="n", y="transition", ax=ax, color="firebrick")
        ax.set_title("Most Frequent Error Transitions")
        ax.set_xlabel("Errors")
        ax.set_ylabel("")
        plt.tight_layout()
        plt.show()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=frame, x="correct", y="pred_confidence", ax=ax, color="lightsteelblue", showfliers=False)
    sns.stripplot(data=frame, x="correct", y="pred_confidence", ax=ax, color="black", alpha=0.25, size=2)
    ax.set_title("Prediction Confidence: Correct vs Incorrect")
    ax.set_xlabel("Prediction correct")
    ax.set_ylabel("Predicted-class confidence")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=frame, x="correct", y="margin", ax=ax, color="palegreen", showfliers=False)
    sns.stripplot(data=frame, x="correct", y="margin", ax=ax, color="black", alpha=0.25, size=2)
    ax.set_title("Decision Margin: Correct vs Incorrect")
    ax.set_xlabel("Prediction correct")
    ax.set_ylabel("Top-1 minus top-2 score")
    plt.tight_layout()
    plt.show()

    bins = np.linspace(0.0, 1.0, 11)
    calibration = frame.copy()
    calibration["confidence_bin"] = pd.cut(calibration["pred_confidence"], bins=bins, include_lowest=True)
    calibration = (
        calibration.groupby("confidence_bin", observed=False)
        .agg(accuracy=("correct", "mean"), n=("correct", "size"), confidence=("pred_confidence", "mean"))
        .dropna(subset=["accuracy"])
        .reset_index()
    )
    if not calibration.empty:
        calibration["bin_label"] = calibration["confidence_bin"].astype(str)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=calibration, x="bin_label", y="accuracy", ax=ax, color="steelblue")
        ax.plot(np.arange(len(calibration)), calibration["confidence"], color="black", marker="o", label="Mean confidence")
        for idx, row in calibration.iterrows():
            ax.text(idx, min(float(row["accuracy"]) + 0.03, 0.98), f"n={int(row['n'])}", ha="center", fontsize=8)
        ax.set_title("Confidence Calibration by Bin")
        ax.set_xlabel("Predicted confidence bin")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=35)
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=frame, x="gold_residual", hue="correct", bins=25, stat="density", common_norm=False, ax=ax)
    ax.set_title("Gold-Label Residual Distribution")
    ax.set_xlabel("1 - model score assigned to the true label")
    ax.set_ylabel("Density")
    plt.tight_layout()
    plt.show()


def plot_feature_residual_profile(feature_residual_df: pd.DataFrame, top_n: int = 20) -> None:
    if feature_residual_df.empty:
        return
    plot_df = (
        feature_residual_df.head(top_n)
        .sort_values("abs_standardized_diff", ascending=True)
        .copy()
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = np.where(plot_df["standardized_diff_mean"] >= 0, "firebrick", "seagreen")
    ax.barh(plot_df["feature"], plot_df["standardized_diff_mean"], color=colors)
    ax.errorbar(
        plot_df["standardized_diff_mean"],
        np.arange(len(plot_df)),
        xerr=plot_df["standardized_diff_std"].fillna(0.0),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    ax.axvline(0, color="black", lw=1)
    ax.set_title("Feature Residual Profile: Errors vs Correct Predictions")
    ax.set_xlabel("Standardized mean difference (error - correct)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()


def representative_artifact(artifacts: dict[str, dict]) -> tuple[str, dict]:
    if not artifacts:
        raise RuntimeError("No final model artifacts available")
    run = sorted(artifacts.keys(), key=run_sort_key)[0]
    return run, artifacts[run]


def native_feature_importance(artifact: dict) -> pd.DataFrame:
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    if isinstance(model, Pipeline):
        clf = model.named_steps.get("clf")
        if hasattr(clf, "coef_"):
            coef = np.asarray(clf.coef_)
            values = np.abs(coef) if coef.ndim == 1 else np.abs(coef).mean(axis=0)
            return pd.DataFrame({"feature": feature_names, "importance": values, "source": "coef_abs"})
    if hasattr(model, "feature_importances_"):
        return pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_, "source": "native"})
    result = permutation_importance(
        model,
        artifact["X_eval"],
        artifact["y_eval"],
        scoring="f1_macro",
        n_repeats=10,
        random_state=892003,
        n_jobs=-1,
    )
    return pd.DataFrame({"feature": feature_names, "importance": result.importances_mean, "source": "permutation"})


def plot_partial_dependence(
    artifact: dict,
    labels: list[str],
    importance_df: pd.DataFrame | None = None,
    top_n: int = 4,
    grid_resolution: int = 30,
) -> None:
    """Plot separate PDP figures for the top features of the final model."""
    feature_names = artifact["feature_names"]
    if importance_df is not None and not importance_df.empty:
        top_features = [
            feature
            for feature in importance_df.sort_values("importance", ascending=False)["feature"].tolist()
            if feature in feature_names
        ][:top_n]
    else:
        top_features = feature_names[:top_n]
    if not top_features:
        return

    model = artifact["model"]
    X_eval = artifact["X_eval"].astype(float)
    targets = list(range(len(labels))) if len(labels) > 2 else [1]
    for feature in top_features:
        feature_idx = feature_names.index(feature)
        for target in targets:
            fig, ax = plt.subplots(figsize=(7.5, 5))
            try:
                PartialDependenceDisplay.from_estimator(
                    model,
                    X_eval,
                    features=[feature],
                    feature_names=feature_names,
                    target=target,
                    grid_resolution=grid_resolution,
                    ax=ax,
                )
            except Exception:
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(7.5, 5))
                PartialDependenceDisplay.from_estimator(
                    model,
                    X_eval,
                    features=[feature_idx],
                    feature_names=feature_names,
                    target=target,
                    grid_resolution=grid_resolution,
                    ax=ax,
                )
            ax.set_title(f"PDP: {feature} -> {labels[target] if target < len(labels) else target}")
            plt.tight_layout()
            plt.show()


def shap_global_importance(artifact: dict, max_samples: int, random_state: int) -> pd.DataFrame:
    try:
        import shap
    except Exception as exc:
        raise RuntimeError(f"SHAP is not installed: {exc}") from exc

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    X_train = artifact["X_train"]
    X_eval = artifact["X_eval"]
    sample_n = min(max_samples, len(X_eval))
    X_sample = X_eval.sample(sample_n, random_state=random_state) if sample_n < len(X_eval) else X_eval.copy()
    if isinstance(model, Pipeline):
        clf = model.named_steps.get("clf")
        scaler = model.named_steps.get("scaler")
        X_train_model = scaler.transform(X_train) if scaler is not None else X_train.to_numpy()
        X_sample_model = scaler.transform(X_sample) if scaler is not None else X_sample.to_numpy()
        explainer = shap.LinearExplainer(clf, X_train_model)
        shap_exp = explainer(X_sample_model)
    else:
        explainer = shap.TreeExplainer(model)
        shap_exp = explainer(X_sample, check_additivity=False)
    values = np.asarray(shap_exp.values if hasattr(shap_exp, "values") else shap_exp)
    n_features = len(feature_names)
    if values.ndim == 3 and values.shape[1] == n_features:
        global_abs = np.abs(values).mean(axis=(0, 2))
    elif values.ndim == 3 and values.shape[2] == n_features:
        global_abs = np.abs(values).mean(axis=(0, 1))
    elif values.ndim == 2 and values.shape[1] == n_features:
        global_abs = np.abs(values).mean(axis=0)
    else:
        raise ValueError(f"Unsupported SHAP shape: {values.shape}")
    return pd.DataFrame({"feature": feature_names, "mean_abs_shap": global_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )


def shap_explanation_frames(
    artifact: dict, max_samples: int, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return global and sample-level SHAP frames for visual analysis."""
    try:
        import shap
    except Exception as exc:
        raise RuntimeError(f"SHAP is not installed: {exc}") from exc

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    X_train = artifact["X_train"]
    X_eval = artifact["X_eval"]
    sample_n = min(max_samples, len(X_eval))
    X_sample = X_eval.sample(sample_n, random_state=random_state) if sample_n < len(X_eval) else X_eval.copy()

    if isinstance(model, Pipeline):
        clf = model.named_steps.get("clf")
        scaler = model.named_steps.get("scaler")
        X_train_model = scaler.transform(X_train) if scaler is not None else X_train.to_numpy()
        X_sample_model = scaler.transform(X_sample) if scaler is not None else X_sample.to_numpy()
        explainer = shap.LinearExplainer(clf, X_train_model)
        shap_exp = explainer(X_sample_model)
    else:
        X_sample_model = X_sample
        explainer = shap.TreeExplainer(model)
        shap_exp = explainer(X_sample_model, check_additivity=False)

    values = np.asarray(shap_exp.values if hasattr(shap_exp, "values") else shap_exp)
    n_features = len(feature_names)
    pred_ids = np.asarray(model.predict(X_sample), dtype=int)
    if values.ndim == 3 and values.shape[1] == n_features:
        sample_values = values[np.arange(len(X_sample)), :, np.clip(pred_ids, 0, values.shape[2] - 1)]
    elif values.ndim == 3 and values.shape[2] == n_features:
        sample_values = values[np.arange(len(X_sample)), np.clip(pred_ids, 0, values.shape[1] - 1), :]
    elif values.ndim == 2 and values.shape[1] == n_features:
        sample_values = values
    else:
        raise ValueError(f"Unsupported SHAP shape: {values.shape}")

    global_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": np.abs(sample_values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    top_features = list(global_df.head(15)["feature"])
    top_idx = [feature_names.index(feature) for feature in top_features]
    long_rows = []
    for local_idx, feature in zip(top_idx, top_features):
        feature_values = X_sample.iloc[:, local_idx].to_numpy(dtype=float)
        for shap_value, feature_value in zip(sample_values[:, local_idx], feature_values):
            long_rows.append(
                {
                    "feature": feature,
                    "shap_value": float(shap_value),
                    "abs_shap": float(abs(shap_value)),
                    "feature_value": float(feature_value),
                }
            )
    return global_df, pd.DataFrame(long_rows)


def plot_shap_explanations(global_df: pd.DataFrame, long_df: pd.DataFrame) -> None:
    if global_df.empty:
        return
    top = global_df.head(20).sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top, x="mean_abs_shap", y="feature", ax=ax, color="seagreen")
    ax.set_title("SHAP Global Importance")
    ax.set_xlabel("Mean |SHAP|")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()

    if not long_df.empty:
        order = list(global_df.head(15)["feature"])[::-1]
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.stripplot(
            data=long_df,
            x="shap_value",
            y="feature",
            hue="feature_value",
            order=order,
            palette="viridis",
            size=4,
            alpha=0.65,
            ax=ax,
        )
        ax.axvline(0, color="black", lw=1)
        ax.set_title("SHAP Sample Contributions")
        ax.set_xlabel("SHAP value for predicted class")
        ax.set_ylabel("")
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        plt.tight_layout()
        plt.show()

        signed = (
            long_df.groupby("feature", as_index=False)
            .agg(mean_shap=("shap_value", "mean"), mean_abs_shap=("abs_shap", "mean"))
            .sort_values("mean_abs_shap", ascending=False)
            .head(20)
            .sort_values("mean_abs_shap", ascending=True)
        )
        fig, ax = plt.subplots(figsize=(10, 7))
        colors = np.where(signed["mean_shap"] >= 0, "seagreen", "firebrick")
        ax.barh(signed["feature"], signed["mean_shap"], color=colors)
        ax.axvline(0, color="black", lw=1)
        ax.set_title("SHAP Signed Mean Direction")
        ax.set_xlabel("Mean SHAP value for predicted class")
        ax.set_ylabel("")
        plt.tight_layout()
        plt.show()


def plot_shap_feature_effects(long_df: pd.DataFrame, top_n: int = 6) -> None:
    if long_df.empty:
        return
    top_features = (
        long_df.groupby("feature", as_index=False)
        .agg(mean_abs_shap=("abs_shap", "mean"))
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n)["feature"]
        .tolist()
    )
    for feature in top_features:
        sub = long_df[long_df["feature"].eq(feature)]
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=sub, x="feature_value", y="shap_value", ax=ax, color="seagreen", alpha=0.7)
        sns.regplot(data=sub, x="feature_value", y="shap_value", ax=ax, scatter=False, ci=None, color="black")
        ax.axhline(0, color="black", lw=1)
        ax.set_title(f"SHAP Feature Effect: {feature}")
        ax.set_xlabel("Feature value")
        ax.set_ylabel("SHAP value for predicted class")
        plt.tight_layout()
        plt.show()


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def predict_proba_for_lime(model, array, columns: list[str], n_labels: int) -> np.ndarray:
    frame = pd.DataFrame(array, columns=columns)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(frame)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(frame))
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        if scores.shape[1] != n_labels:
            padded = np.zeros((scores.shape[0], n_labels))
            padded[:, : min(scores.shape[1], n_labels)] = scores[:, : min(scores.shape[1], n_labels)]
            scores = padded
        return softmax(scores)
    pred = model.predict(frame)
    out = np.zeros((len(pred), n_labels))
    out[np.arange(len(pred)), pred.astype(int)] = 1.0
    return out


def lime_case_explanations(
    artifact: dict,
    wide_cases: pd.DataFrame,
    run: str,
    labels: list[str],
    label2id: dict[str, int],
    cases_per_type: int,
) -> pd.DataFrame:
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception as exc:
        raise RuntimeError(f"LIME is not installed: {exc}") from exc
    if wide_cases.empty:
        return pd.DataFrame()
    feature_names = artifact["feature_names"]
    explainer = LimeTabularExplainer(
        training_data=artifact["X_train"].to_numpy(),
        feature_names=feature_names,
        class_names=labels,
        mode="classification",
        discretize_continuous=True,
        random_state=892003,
    )
    rows = []
    candidates = wide_cases[wide_cases["run"].eq(run)].copy()
    for case_type in ["meta_fixes_fuzzy", "meta_breaks_fuzzy", "both_wrong", "both_correct"]:
        subset = candidates[candidates.get("case_type", "").eq(case_type)].head(cases_per_type)
        for _, case in subset.iterrows():
            row_position = next((i for i, row in enumerate(artifact["eval_rows"]) if row_key(row) == case["id"]), None)
            if row_position is None:
                continue
            exp = explainer.explain_instance(
                artifact["X_eval"].iloc[row_position].to_numpy(),
                lambda arr: predict_proba_for_lime(artifact["model"], arr, feature_names, len(labels)),
                num_features=min(15, len(feature_names)),
                top_labels=len(labels),
            )
            pred_label = case.get(CONSENSUS_META_METHOD)
            proba = predict_proba_for_lime(
                artifact["model"],
                artifact["X_eval"].iloc[[row_position]].to_numpy(),
                feature_names,
                len(labels),
            )[0]
            pred_id = label2id.get(pred_label, int(np.argmax(proba)))
            for feature, weight in exp.as_list(label=pred_id):
                rows.append(
                    {
                        "case_type": case_type,
                        "id": case["id"],
                        "gold": case["gold"],
                        "meta_pred": pred_label,
                        "feature": feature,
                        "weight": weight,
                    }
                )
    return pd.DataFrame(rows)


def plot_lime_explanations(lime_df: pd.DataFrame, max_features_per_case: int = 10) -> None:
    if lime_df.empty:
        return
    plot_df = (
        lime_df.assign(abs_weight=lambda frame: frame["weight"].abs())
        .sort_values(["case_type", "id", "abs_weight"], ascending=[True, True, False])
        .groupby(["case_type", "id"], as_index=False)
        .head(max_features_per_case)
        .copy()
    )
    plot_df["case_label"] = plot_df["case_type"] + "\n" + plot_df["id"].astype(str)
    cases = list(plot_df["case_label"].drop_duplicates())
    for case_label in cases:
        sub = plot_df[plot_df["case_label"].eq(case_label)].sort_values("weight")
        colors = np.where(sub["weight"] >= 0, "seagreen", "firebrick")
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.barh(sub["feature"], sub["weight"], color=colors)
        ax.axvline(0, color="black", lw=1)
        ax.set_title(case_label)
        ax.set_xlabel("LIME weight")
        ax.tick_params(axis="y", labelsize=8)
        plt.tight_layout()
        plt.show()


def plot_lime_feature_summary(lime_df: pd.DataFrame, top_n: int = 20) -> None:
    if lime_df.empty:
        return
    summary = (
        lime_df.assign(abs_weight=lambda frame: frame["weight"].abs())
        .groupby("feature", as_index=False)
        .agg(mean_abs_weight=("abs_weight", "mean"), mean_signed_weight=("weight", "mean"), n=("weight", "size"))
        .sort_values("mean_abs_weight", ascending=False)
        .head(top_n)
        .sort_values("mean_abs_weight", ascending=True)
    )
    plt.figure(figsize=(9, 7))
    colors = np.where(summary["mean_signed_weight"] >= 0, "seagreen", "firebrick")
    plt.barh(summary["feature"], summary["mean_abs_weight"], color=colors)
    plt.title("LIME Feature Summary Across Selected Cases")
    plt.xlabel("Mean |LIME weight|")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()


def plot_lime_case_type_summary(lime_df: pd.DataFrame, top_n: int = 15) -> None:
    if lime_df.empty:
        return
    top_features = (
        lime_df.assign(abs_weight=lambda frame: frame["weight"].abs())
        .groupby("feature", as_index=False)
        .agg(mean_abs_weight=("abs_weight", "mean"))
        .sort_values("mean_abs_weight", ascending=False)
        .head(top_n)["feature"]
    )
    summary = (
        lime_df[lime_df["feature"].isin(top_features)]
        .groupby(["case_type", "feature"], as_index=False)
        .agg(mean_weight=("weight", "mean"))
    )
    if summary.empty:
        return
    pivot = summary.pivot(index="feature", columns="case_type", values="mean_weight").fillna(0.0)
    pivot = pivot.loc[pivot.abs().max(axis=1).sort_values(ascending=True).index]
    fig, ax = plt.subplots(figsize=(10, 7))
    max_abs = max(float(pivot.abs().max().max()), 1e-9)
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="vlag", center=0, vmin=-max_abs, vmax=max_abs, ax=ax)
    ax.set_title("LIME Mean Signed Weight by Case Type")
    ax.set_xlabel("Case type")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()


def plot_lime_direction_balance(lime_df: pd.DataFrame, top_n: int = 20) -> None:
    if lime_df.empty:
        return
    frame = lime_df.assign(
        abs_weight=lambda data: data["weight"].abs(),
        direction=lambda data: np.where(data["weight"] >= 0, "positive", "negative"),
    )
    top_features = (
        frame.groupby("feature", as_index=False)
        .agg(mean_abs_weight=("abs_weight", "mean"))
        .sort_values("mean_abs_weight", ascending=False)
        .head(top_n)["feature"]
    )
    direction = (
        frame[frame["feature"].isin(top_features)]
        .groupby(["feature", "direction"], as_index=False)
        .agg(mean_abs_weight=("abs_weight", "mean"))
    )
    if direction.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=direction, x="mean_abs_weight", y="feature", hue="direction", ax=ax)
    ax.set_title("LIME Positive vs Negative Contribution Balance")
    ax.set_xlabel("Mean |LIME weight|")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()
