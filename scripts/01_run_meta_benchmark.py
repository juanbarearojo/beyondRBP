"""Run reproducible meta-classifier benchmarks over fuzzy prediction runs.

This script is intentionally numeric-only: it writes one CSV per dataset and
does not create figures, PDFs, SHAP/LIME artifacts, confusion matrices, or
long console tables.
"""

from __future__ import annotations

import argparse
import json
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
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - handled as a controlled warning at runtime.
    XGBClassifier = None


DATASETS = ("scifact", "climate_fever", "healthver")

# Edit this constant to choose the dataset. Use "all" to run all datasets.
# Valid values: "scifact", "climate_fever", "healthver", "all".
DATASET_NAME = "all"

DEFAULT_PROVIDER = "deepseek"
DEFAULT_RANDOM_STATE = 892003
DEFAULT_TEST_SIZE = 0.20

MODEL_NAMES = [
    "LogisticRegression",
    "RidgeClassifier",
    "LinearSVC",
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "XGBoost",
]

FEATURE_SETS = [
    "baseline_16",
    "baseline+decision",
    "baseline+voteshape",
    "baseline+confidence",
    "baseline+owa",
    "baseline+interactions",
    "all_safe",
]


def find_project_root(start: Path | None = None) -> Path:
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "output").exists() and (candidate / "src").exists():
            return candidate
    raise RuntimeError("Project root not found. Run this script from inside the ANTRAG repository.")


ROOT = find_project_root(Path(__file__).resolve())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.fuzzy_features import rows_to_frame  # noqa: E402
from src.labeling import label_config_for_dataset, normalize_label  # noqa: E402


@dataclass(frozen=True)
class RunBundle:
    dataset: str
    run: str
    train_rows: list[dict]
    eval_splits: tuple[tuple[str, list[dict]], ...]


def parse_csv_arg(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


def selected_datasets() -> list[str]:
    dataset = DATASET_NAME.strip().lower()
    if dataset == "all":
        return list(DATASETS)
    if dataset not in DATASETS:
        raise ValueError(f"Invalid DATASET_NAME='{DATASET_NAME}'. Use one of {DATASETS} or 'all'.")
    return [dataset]


def run_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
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


def discover_run_dirs(root: Path, dataset: str, provider: str) -> list[Path]:
    base = root / "output" / dataset / "fuzzy" / provider
    if not base.exists():
        warnings.warn(f"{dataset}: missing run directory {base}", stacklevel=2)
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
        train_idx, eval_idx = train_test_split(
            idx,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    except ValueError as exc:
        warnings.warn(
            f"climate_fever/{run_name}: stratified split failed ({exc}); using deterministic unstratified split.",
            stacklevel=2,
        )
        train_idx, eval_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=None)
    return [rows[int(i)] for i in train_idx], [rows[int(i)] for i in eval_idx]


def load_dataset_runs(args: argparse.Namespace, dataset: str, labels: list[str], label2id: dict[str, int]) -> list[RunBundle]:
    bundles: list[RunBundle] = []
    run_dirs = discover_run_dirs(ROOT, dataset, args.provider)
    if args.max_runs is not None:
        run_dirs = run_dirs[: args.max_runs]

    for run_dir in run_dirs:
        run = run_dir.name
        if dataset == "climate_fever":
            source_path = run_dir / "preds2.jsonl"
            if not source_path.exists():
                warnings.warn(f"{dataset}/{run}: missing {source_path.name}; skipping run.", stacklevel=2)
                continue
            rows = clean_labeled_rows(load_jsonl(source_path), f"{dataset}/{run}/{source_path.name}")
            train_rows, eval_rows = split_climate_rows(rows, labels, label2id, args.test_size, args.random_state, run)
            if not train_rows or not eval_rows:
                warnings.warn(f"{dataset}/{run}: empty train/eval split; skipping run.", stacklevel=2)
                continue
            bundles.append(RunBundle(dataset, run, train_rows, (("test_from_preds2", eval_rows),)))
            continue

        train_path = run_dir / "preds_train.jsonl"
        eval_path = run_dir / ("preds_dev.jsonl" if dataset == "healthver" else "preds_validation.jsonl")
        if not train_path.exists() or not eval_path.exists():
            warnings.warn(f"{dataset}/{run}: missing train or eval file; skipping run.", stacklevel=2)
            continue

        train_rows = clean_labeled_rows(load_jsonl(train_path), f"{dataset}/{run}/{train_path.name}")
        eval_rows = clean_labeled_rows(load_jsonl(eval_path), f"{dataset}/{run}/{eval_path.name}")
        eval_name = "dev" if dataset == "healthver" else "validation"
        eval_splits: list[tuple[str, list[dict]]] = [(eval_name, eval_rows)]

        if dataset == "healthver":
            test_path = run_dir / "preds_test.jsonl"
            if test_path.exists():
                test_rows = clean_labeled_rows(load_jsonl(test_path), f"{dataset}/{run}/{test_path.name}")
                if test_rows:
                    eval_splits.append(("test", test_rows))

        if not train_rows or not eval_rows:
            warnings.warn(f"{dataset}/{run}: empty train or eval rows; skipping run.", stacklevel=2)
            continue
        bundles.append(RunBundle(dataset, run, train_rows, tuple(eval_splits)))
    return bundles


def make_xgb(labels: list[str], random_state: int, n_jobs: int):
    if XGBClassifier is None:
        raise RuntimeError("xgboost is not available")
    return XGBClassifier(
        objective="multi:softprob",
        num_class=len(labels),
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
        verbosity=0,
    )


def make_models(labels: list[str], random_state: int, n_jobs: int) -> dict[str, object]:
    models: dict[str, object] = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_state),
                ),
            ]
        ),
        "RidgeClassifier": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RidgeClassifier(class_weight="balanced")),
            ]
        ),
        "LinearSVC": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(class_weight="balanced", random_state=random_state)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
    }
    if XGBClassifier is None:
        warnings.warn("xgboost is not available; XGBoost will be skipped.", stacklevel=2)
    else:
        models["XGBoost"] = make_xgb(labels, random_state, n_jobs)
    return models


def validate_feature_frame(frame: pd.DataFrame, context: str) -> None:
    if frame.empty:
        raise ValueError(f"{context}: empty feature frame")
    if frame.isna().any().any():
        raise ValueError(f"{context}: NaN detected after featurization")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{context}: non-finite value detected after featurization")


def build_metric_record(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    label_ids_for_schema = list(range(len(labels)))
    precision, recall, f1, _ = precision_recall_fscore_support(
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


def rounded_seconds(seconds: float) -> float:
    return float(f"{seconds:.6f}")


def benchmark_total_executions(
    bundles: list[RunBundle],
    labels: list[str],
    label2id: dict[str, int],
    feature_sets: list[str],
    models: dict[str, object],
) -> int:
    eligible_runs = 0
    for bundle in bundles:
        y_train = label_ids([row.get("label") for row in bundle.train_rows], labels, label2id)
        if len(np.unique(y_train)) >= 2:
            eligible_runs += 1
    return eligible_runs * len(feature_sets) * len(models)


def evaluate_dataset(args: argparse.Namespace, dataset: str) -> tuple[int, int, int, Path | None]:
    labels, label2id, _id2label = labels_for_dataset(dataset)
    models_all = make_models(labels, args.random_state, args.n_jobs)
    model_names = parse_csv_arg(args.models, MODEL_NAMES)
    feature_sets = parse_csv_arg(args.feature_sets, FEATURE_SETS)
    models = {name: models_all[name] for name in model_names if name in models_all}
    unknown_models = [name for name in model_names if name not in models_all]
    for name in unknown_models:
        warnings.warn(f"{dataset}: unknown or unavailable model '{name}' skipped.", stacklevel=2)

    bundles = load_dataset_runs(args, dataset, labels, label2id)
    records: list[dict[str, object]] = []
    total_executions = benchmark_total_executions(bundles, labels, label2id, feature_sets, models)

    progress = tqdm(
        total=total_executions,
        desc=f"{dataset} benchmark",
        unit="fit",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    )
    for bundle in bundles:
        y_train = label_ids([row.get("label") for row in bundle.train_rows], labels, label2id)
        if len(np.unique(y_train)) < 2:
            warnings.warn(f"{dataset}/{bundle.run}: train split has fewer than two classes; skipping run.", stacklevel=2)
            continue

        for feature_set in feature_sets:
            try:
                X_train = rows_to_frame(bundle.train_rows, feature_set, labels=labels).astype(float)
                validate_feature_frame(X_train, f"{dataset}/{bundle.run}/{feature_set}/train")
            except Exception as exc:
                warnings.warn(f"{dataset}/{bundle.run}/{feature_set}: train featurization failed ({exc}); skipping.", stacklevel=2)
                progress.update(len(models))
                continue

            split_frames: list[tuple[str, pd.DataFrame, np.ndarray, int]] = [("train", X_train, y_train, len(bundle.train_rows))]
            for split_name, split_rows in bundle.eval_splits:
                try:
                    X_eval = rows_to_frame(split_rows, feature_set, labels=labels).astype(float)
                    validate_feature_frame(X_eval, f"{dataset}/{bundle.run}/{feature_set}/{split_name}")
                    if list(X_train.columns) != list(X_eval.columns):
                        raise ValueError("train and eval columns differ")
                    y_eval = label_ids([row.get("label") for row in split_rows], labels, label2id)
                    split_frames.append((split_name, X_eval, y_eval, len(split_rows)))
                except Exception as exc:
                    warnings.warn(
                        f"{dataset}/{bundle.run}/{feature_set}/{split_name}: eval featurization failed ({exc}); skipping split.",
                        stacklevel=2,
                    )

            if len(split_frames) == 1:
                warnings.warn(f"{dataset}/{bundle.run}/{feature_set}: no valid eval split; skipping.", stacklevel=2)
                progress.update(len(models))
                continue

            for model_name, model in models.items():
                clf = clone(model)
                try:
                    start = time.perf_counter()
                    clf.fit(X_train, y_train)
                    train_time = rounded_seconds(time.perf_counter() - start)
                except Exception as exc:
                    warnings.warn(
                        f"{dataset}/{bundle.run}/{feature_set}/{model_name}: fit failed ({exc}); skipping.",
                        stacklevel=2,
                    )
                    progress.update(1)
                    continue

                split_records: list[dict[str, object]] = []
                for split_name, X_split, y_split, n_rows in split_frames:
                    try:
                        start = time.perf_counter()
                        y_pred = clf.predict(X_split)
                        predict_time = rounded_seconds(time.perf_counter() - start)
                        metrics = build_metric_record(y_split, y_pred, labels)
                        record: dict[str, object] = {
                            "dataset": dataset,
                            "run": bundle.run,
                            "model": model_name,
                            "feature_set": feature_set,
                            "n_features": int(X_train.shape[1]),
                            "split": split_name,
                            "n_train": int(len(bundle.train_rows)),
                            "n_eval": int(n_rows),
                            "train_time_seconds": train_time,
                            "predict_time_seconds": predict_time,
                            **metrics,
                        }
                        validate_metric_bounds(record, f"{dataset}/{bundle.run}/{feature_set}/{model_name}/{split_name}")
                        split_records.append(record)
                    except Exception as exc:
                        warnings.warn(
                            f"{dataset}/{bundle.run}/{feature_set}/{model_name}/{split_name}: predict/eval failed ({exc}); skipping.",
                            stacklevel=2,
                        )
                train_macro_f1 = next(
                    (float(record["macro_f1"]) for record in split_records if record["split"] == "train"),
                    None,
                )
                for record in split_records:
                    if record["split"] == "train" or train_macro_f1 is None:
                        record["train_eval_gap"] = 0.0
                    else:
                        record["train_eval_gap"] = float(max(0.0, train_macro_f1 - float(record["macro_f1"])))
                    records.append(record)
                progress.update(1)
    progress.close()

    frame = pd.DataFrame(records)
    if frame.empty:
        warnings.warn(f"{dataset}: benchmark produced no rows; CSV not written.", stacklevel=2)
        return 0, len(bundles), total_executions, None

    class_cols = [f"{metric}_{label}" for label in labels for metric in ("precision", "recall", "f1")]
    base_cols = [
        "dataset",
        "run",
        "model",
        "feature_set",
        "n_features",
        "split",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "train_time_seconds",
        "predict_time_seconds",
        "train_eval_gap",
        "n_train",
        "n_eval",
    ]
    ordered_cols = [col for col in [*base_cols, *class_cols] if col in frame.columns]
    frame = frame[ordered_cols].sort_values(["dataset", "run", "model", "feature_set", "split"]).reset_index(drop=True)

    out_dir = Path(args.results_dir) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "meta_benchmark.csv"
    frame.to_csv(out_path, index=False)
    return len(frame), len(bundles), total_executions, out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run numeric-only fuzzy meta-classifier benchmarks.")
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-runs", type=int, default=None, help="Optional smoke-test limiter.")
    parser.add_argument("--models", default=None, help="Optional comma-separated model subset.")
    parser.add_argument("--feature-sets", default=None, help="Optional comma-separated feature-set subset.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    datasets = selected_datasets()
    for dataset in datasets:
        rows, valid_runs, total_executions, out_path = evaluate_dataset(args, dataset)
        destination = str(out_path) if out_path else "not written"
        print(f"{dataset}: executions={total_executions} rows={rows} runs={valid_runs} csv={destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
