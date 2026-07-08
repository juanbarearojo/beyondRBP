import sys
from pathlib import Path

# AÃ±ade root del proyecto al path (ANTRAG/)
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

"""
Run fact-checking experiments.

- Loads a JSONL dataset (e.g., Climate-FEVER processed)
- Runs a fact-checking strategy over all examples (concurrently)
- Saves predictions to JSONL
- Computes metrics (accuracy + confusion matrix + classification report)

IMPORTANT:
- Use absolute imports (no relative imports) to avoid "attempted relative import..." errors.
"""

import os
import json
import logging
import warnings
import argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Get logger for this module
logger = logging.getLogger(__name__)

# --- Core utilities ---
from src.core import (
    read_jsonl,
    write_jsonl,
    compute_metrics,
    run_dataset,
)
from src.labeling import label_config_for_dataset

# --- Strategies ---
from src.strategies.naive import NaiveStrategy
from src.strategies.fuzzy import FuzzyFusionStrategy
from src.strategies.langgraph_pipeline import LangGraphFactCheckStrategy
from src.strategies.langgraph_closed_minimal import LangGraphClosedMinimalStrategy
from collections import Counter
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

# ==============================================================
# âš™ï¸  GLOBAL CONFIGURATION - EDIT THESE VALUES
# ==============================================================
# Strategy selection
SELECTED_OPTION = 1         # 1-4: naive, fuzzy, langgraph_pipeline, langgraph_closed_minimal

# Experiment metadata
EXPERIMENT_NAME = "default_run"
EXPERIMENT_DATASET = "scifact"    # climate_fever | scifact | healthver
RUN_NAME = ""                           # e.g. run1, run2. Empty keeps old output path.

# Data paths
DATA_PATH = "data/fact_checking/climate_fever/processed/train.jsonl"
SCIFACT_TRAIN_PATH = "data/fact_checking/scifact/processed/train.jsonl"
SCIFACT_VALIDATION_PATH = "data/fact_checking/scifact/processed/validation.jsonl"
HEALTHVER_TRAIN_PATH = "data/fact_checking/HealthVer/processed/train.jsonl"
HEALTHVER_DEV_PATH = "data/fact_checking/HealthVer/processed/dev.jsonl"
HEALTHVER_TEST_PATH = "data/fact_checking/HealthVer/processed/test.jsonl"

# Concurrency
MAX_WORKERS = 10

# Fuzzy configuration (used when SELECTED_OPTION == 2)
FUZZY_ARBITER_MODE = "always"      # off | conditional | always
FUZZY_EVIDENCE_MODE = "shared"          # shared | diverse
FUZZY_EVIDENCE_PER_AGENT = 3
FUZZY_MODULO_PARTITION = True

# ==============================================================
# LLM PROVIDER CONFIGURATION - CHOOSE ONE
# ==============================================================

#OPTION A: Deepseek (Default)
PROVIDER = "deepseek"                    # deepseek, gemini, kimi, openai
MODEL = "deepseek-chat"                  # Deepseek default model
TEMPERATURE = 0.0                        # Deepseek supports flexible temperature
MAX_TOKENS = 15000                       # Maximum tokens per response

# OPTION B: Kimi K2.5 (Moonshot) âœ“ ACTIVE
#PROVIDER = "kimi"                          # Using Kimi/Moonshot
#MODEL = "kimi-k2.5"                        # IMPORTANT: Use kimi-k2.5 explicitly (not aliased)
#TEMPERATURE = 0.0                          # Will be auto-configured by K2.5 (fixed to 1.0 or 0.6)
#MAX_TOKENS = 10000                         # Maximum tokens per response (K2.5 defaults to 32K, but we limit to 10K)

# ==============================================================


def str_to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run ANTRAG fact-checking experiments. Defaults come from the "
            "hardcoded configuration at the top of this file; CLI args only "
            "override the values you pass."
        )
    )
    parser.add_argument("--option", type=int, default=SELECTED_OPTION, help="1=naive, 2=fuzzy, 3=langgraph, 4=closed.")
    parser.add_argument("--dataset", default=EXPERIMENT_DATASET, help="climate_fever, scifact, or healthver.")
    parser.add_argument("--experiment-name", default=EXPERIMENT_NAME)
    parser.add_argument("--run-name", default=RUN_NAME, help="Optional subfolder under output/.../provider/, e.g. run1.")

    parser.add_argument("--data-path", default=DATA_PATH, help="Climate-FEVER train path.")
    parser.add_argument("--scifact-train-path", default=SCIFACT_TRAIN_PATH)
    parser.add_argument("--scifact-validation-path", default=SCIFACT_VALIDATION_PATH)
    parser.add_argument("--healthver-train-path", default=HEALTHVER_TRAIN_PATH)
    parser.add_argument("--healthver-dev-path", default=HEALTHVER_DEV_PATH)
    parser.add_argument("--healthver-test-path", default=HEALTHVER_TEST_PATH)

    parser.add_argument("--provider", default=PROVIDER, help="deepseek, gemini, kimi, openai.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS)

    parser.add_argument("--fuzzy-arbiter-mode", default=FUZZY_ARBITER_MODE, choices=["off", "conditional", "always"])
    parser.add_argument("--fuzzy-evidence-mode", default=FUZZY_EVIDENCE_MODE, choices=["shared", "diverse"])
    parser.add_argument("--fuzzy-evidence-per-agent", type=int, default=FUZZY_EVIDENCE_PER_AGENT)
    parser.add_argument("--fuzzy-modulo-partition", type=str_to_bool, default=FUZZY_MODULO_PARTITION)
    return parser.parse_args()


def apply_cli_config(args) -> None:
    """Apply CLI overrides to the existing hardcoded global config."""
    global SELECTED_OPTION, EXPERIMENT_NAME, EXPERIMENT_DATASET, RUN_NAME
    global DATA_PATH, SCIFACT_TRAIN_PATH, SCIFACT_VALIDATION_PATH
    global HEALTHVER_TRAIN_PATH, HEALTHVER_DEV_PATH, HEALTHVER_TEST_PATH
    global MAX_WORKERS, FUZZY_ARBITER_MODE, FUZZY_EVIDENCE_MODE
    global FUZZY_EVIDENCE_PER_AGENT, FUZZY_MODULO_PARTITION
    global PROVIDER, MODEL, TEMPERATURE, MAX_TOKENS

    SELECTED_OPTION = args.option
    EXPERIMENT_NAME = args.experiment_name
    EXPERIMENT_DATASET = args.dataset
    RUN_NAME = args.run_name

    DATA_PATH = args.data_path
    SCIFACT_TRAIN_PATH = args.scifact_train_path
    SCIFACT_VALIDATION_PATH = args.scifact_validation_path
    HEALTHVER_TRAIN_PATH = args.healthver_train_path
    HEALTHVER_DEV_PATH = args.healthver_dev_path
    HEALTHVER_TEST_PATH = args.healthver_test_path

    PROVIDER = args.provider
    MODEL = args.model
    TEMPERATURE = args.temperature
    MAX_TOKENS = args.max_tokens
    MAX_WORKERS = args.max_workers

    FUZZY_ARBITER_MODE = args.fuzzy_arbiter_mode
    FUZZY_EVIDENCE_MODE = args.fuzzy_evidence_mode
    FUZZY_EVIDENCE_PER_AGENT = args.fuzzy_evidence_per_agent
    FUZZY_MODULO_PARTITION = args.fuzzy_modulo_partition


def short_key(key: str, n_head: int = 10, n_tail: int = 10) -> str:
    if not key:
        return ""
    if len(key) <= (n_head + n_tail + 3):
        return key
    return f"{key[:n_head]}...{key[-n_tail:]}"


def truncate_text(text, max_chars: int = 300) -> str:
    s = str(text or "").strip().replace("\n", " ")
    return s[:max_chars]


def to_float_or(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def append_jsonl_row(path: str, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def get_split_paths(dataset: str) -> dict:
    dataset_norm = str(dataset or "").strip().lower()
    if dataset_norm == "climate_fever":
        return {"train": DATA_PATH}
    if dataset_norm == "scifact":
        return {
            "train": SCIFACT_TRAIN_PATH,
            "validation": SCIFACT_VALIDATION_PATH,
        }
    if dataset_norm == "healthver":
        return {
            "train": HEALTHVER_TRAIN_PATH,
            "dev": HEALTHVER_DEV_PATH,
            "test": HEALTHVER_TEST_PATH,
        }
    raise ValueError(f"Unsupported DATASET='{dataset}'. Use 'climate_fever', 'scifact', or 'healthver'.")


def validate_no_evidence_input(data: list, split_name: str) -> None:
    """
    Enforce anti-leakage policy:
    - model inputs must come from doc_associated only
    - if doc_associated is missing/empty, run claim-only for those examples
    """
    bad_idx = []
    for idx, ex in enumerate(data):
        docs = ex.get("doc_associated", [])
        if not isinstance(docs, list) or len(docs) == 0:
            bad_idx.append(idx)
    if bad_idx:
        preview = bad_idx[:5]
        print(
            f"[WARN][{split_name}] {len(bad_idx)} examples without doc_associated. "
            f"Running claim-only for those examples. Sample indices: {preview}"
        )


def validate_code_no_evidence_prompt_usage() -> None:
    """
    Lightweight static guard against evidence leakage in multi-agent prompt inputs.
    """
    checks = [
        ("src/strategies/fuzzy.py", 'example.get("evidence"'),
        ("src/agents/factcheck/nodes.py", 'example.get("evidence"'),
    ]
    hits = []
    for rel_path, needle in checks:
        p = ROOT / rel_path
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if needle in text:
            hits.append(f"{rel_path}: contains `{needle}`")
    if hits:
        raise ValueError(
            "Evidence leakage guard failed. Remove evidence-based prompt inputs before running:\n"
            + "\n".join(hits)
        )


def build_langgraph_trace_entry(
    example: dict,
    pred: dict,
    *,
    run_id: str,
    example_index: int,
    provider: str,
    model: str,
) -> dict:
    decision = pred.get("decision", {}) if isinstance(pred.get("decision"), dict) else {}
    critic = pred.get("critic_report", {}) if isinstance(pred.get("critic_report"), dict) else {}
    pipeline = pred.get("pipeline", {}) if isinstance(pred.get("pipeline"), dict) else {}

    initial_evidence = pred.get("initial_evidence", [])
    if not isinstance(initial_evidence, list):
        initial_evidence = pred.get("evidence", [])
    if not isinstance(initial_evidence, list):
        initial_evidence = []

    retrieved_evidence = pred.get("retrieved_evidence", [])
    if not isinstance(retrieved_evidence, list):
        retrieved_evidence = []

    grounded_facts = pred.get("grounded_facts", [])
    if not isinstance(grounded_facts, list):
        grounded_facts = []

    evidence_pool = pred.get("evidence_pool", [])
    if not isinstance(evidence_pool, list):
        evidence_pool = []

    bridges_used = decision.get("bridges_used", [])
    if not isinstance(bridges_used, list):
        bridges_used = []

    conflicts = critic.get("conflicts", [])
    if not isinstance(conflicts, list):
        conflicts = []

    search_iter = int(pipeline.get("search_iterations", 0) or 0)
    used_web = bool(len(retrieved_evidence) > 0 or search_iter > 0)

    return {
        "run_id": run_id,
        "example_index": int(example_index),
        "provider": provider,
        "model": model,
        "id": example.get("id"),
        "claim": str(example.get("claim", "")),
        "gold_label": str(example.get("label", "NOT_ENOUGH_INFO")).strip().upper(),
        "pred_label": str(pred.get("pred_label", "NOT_ENOUGH_INFO")).strip().upper(),
        "is_correct": str(example.get("label", "NOT_ENOUGH_INFO")).strip().upper()
        == str(pred.get("pred_label", "NOT_ENOUGH_INFO")).strip().upper(),
        "confidence_final": to_float_or(pred.get("confidence", 0.0), default=0.0),
        "num_initial_evidence": len(initial_evidence),
        "num_retrieved_evidence": len(retrieved_evidence),
        "num_grounded_facts": len(grounded_facts),
        "decider_label": str(decision.get("label", "")),
        "decider_confidence": to_float_or(decision.get("confidence", 0.0), default=0.0),
        "need_search_final": bool(pred.get("need_search", decision.get("need_search", False))),
        "search_iter": search_iter,
        "bridges_used": bridges_used,
        "used_web": used_web,
        "web_failed": bool(pred.get("web_failed", False)),
        "had_conflict": bool(len(conflicts) > 0),
        "evidence_pool_len": len(evidence_pool),
        "rationale_decider": truncate_text(decision.get("rationale", ""), max_chars=300),
        "rationale_judge": truncate_text(pred.get("pred_rationale", ""), max_chars=300),
    }


def analyze_arbiter_impact(data, preds, output_dir="output", labels_list=None):
    """
    Detailed analysis of arbiter impact:
    1. For conditional arbiter: accuracy on arbitrated subset
    2. Tag change analysis: pre_arbiter -> final predictions
    3. Confusion matrices: before and after arbiter
    4. Summary statistics
    """
    from pathlib import Path
    
    print("\n" + "=" * 70)
    print("DETAILED ARBITER ANALYSIS")
    print("=" * 70)
    
    labels_list = list(labels_list or ["SUPPORT", "REFUTE", "NOT_ENOUGH_INFO"])
    third_label = labels_list[2]
    
    # Extract ground truth
    y_true = [str(ex.get("label", third_label)).strip().upper() for ex in data]
    
    # Extract predictions
    y_pred_pre_arbiter = []
    y_pred_post_arbiter = []
    arbitrated_indices = []
    arbitration_triggered_list = []
    
    for i, pred in enumerate(preds):
        # Pre-arbiter (baseline from fusion)
        pre = str(pred.get("pred_label_pre_arbiter", third_label)).strip().upper()
        y_pred_pre_arbiter.append(pre)
        
        # Post-arbiter (final prediction)
        post = str(pred.get("pred_label", third_label)).strip().upper()
        y_pred_post_arbiter.append(post)
        
        # Check if arbiter was triggered
        is_arbitrated = False
        if "arbitration" in pred and isinstance(pred["arbitration"], dict):
            is_arbitrated = pred["arbitration"].get("triggered", False)
        
        arbitration_triggered_list.append(is_arbitrated)
        if is_arbitrated:
            arbitrated_indices.append(i)
    
    # ============ CONDITIONAL ARBITER ANALYSIS ============
    if arbitrated_indices:
        print(f"\n1. CONDITIONAL ARBITRATION (arbiter triggered on N cases)")
        print(f"   Total examples arbitrated: {len(arbitrated_indices)}/{len(preds)}")
        print(f"   Arbitration rate: {len(arbitrated_indices)/len(preds)*100:.2f}%")
        
        # Accuracy on subset WHERE arbiter was triggered
        y_true_arbitrated = [y_true[i] for i in arbitrated_indices]
        y_pred_pre_arbitrated = [y_pred_pre_arbiter[i] for i in arbitrated_indices]
        y_pred_post_arbitrated = [y_pred_post_arbiter[i] for i in arbitrated_indices]
        
        baseline_correct_arbitrated = sum(1 for true, pred in zip(y_true_arbitrated, y_pred_pre_arbitrated) if true == pred)
        arbiter_correct_arbitrated = sum(1 for true, pred in zip(y_true_arbitrated, y_pred_post_arbitrated) if true == pred)
        
        baseline_acc_arbitrated = baseline_correct_arbitrated / len(y_true_arbitrated) if y_true_arbitrated else 0
        arbiter_acc_arbitrated = arbiter_correct_arbitrated / len(y_true_arbitrated) if y_true_arbitrated else 0
        
        print(f"\n   On ARBITRATED subset (N={len(arbitrated_indices)}):")
        print(f"     â€¢ Baseline accuracy (pre-arbiter): {baseline_acc_arbitrated:.4f} ({baseline_correct_arbitrated}/{len(y_true_arbitrated)})")
        print(f"     â€¢ Arbiter accuracy (post-arbiter): {arbiter_acc_arbitrated:.4f} ({arbiter_correct_arbitrated}/{len(y_true_arbitrated)})")
        print(f"     â€¢ Delta: {arbiter_acc_arbitrated - baseline_acc_arbitrated:+.4f}")
        
        # Label transitions
        print(f"\n   Label transitions (pre_arbiter -> post_arbiter) on arbitrated examples:")
        transitions = Counter()
        for pre, post in zip(y_pred_pre_arbitrated, y_pred_post_arbitrated):
            transitions[(pre, post)] += 1
        
        # Sort by frequency
        for (pre, post), count in transitions.most_common():
            pct = count / len(y_pred_pre_arbitrated) * 100
            if pre != post:  # Only show changes
                print(f"     â€¢ {pre} â†’ {post}: {count} ({pct:.2f}%)")
        
        # Confusion matrix: before arbiter
        print(f"\n   Confusion matrix (BEFORE arbiter) on arbitrated subset:")
        print(f"   True labels vs Pre-arbiter predictions:")
        cm_pre = confusion_matrix(y_true_arbitrated, y_pred_pre_arbitrated, labels=labels_list)
        print_confusion_matrix(cm_pre, labels_list)
        
        # Confusion matrix: after arbiter
        print(f"\n   Confusion matrix (AFTER arbiter) on arbitrated subset:")
        print(f"   True labels vs Arbiter predictions:")
        cm_post = confusion_matrix(y_true_arbitrated, y_pred_post_arbitrated, labels=labels_list)
        print_confusion_matrix(cm_post, labels_list)
        
        # Did arbiter fix errors or introduce them?
        fixed_errors = 0  # pre wrong, post correct
        introduced_errors = 0  # pre correct, post wrong
        for i, true_label in enumerate(y_true_arbitrated):
            pre_correct = y_pred_pre_arbitrated[i] == true_label
            post_correct = y_pred_post_arbitrated[i] == true_label
            if not pre_correct and post_correct:
                fixed_errors += 1
            elif pre_correct and not post_correct:
                introduced_errors += 1
        
        print(f"\n   Error effect on arbitrated examples:")
        print(f"     â€¢ Errors FIXED by arbiter: {fixed_errors}")
        print(f"     â€¢ Errors INTRODUCED by arbiter: {introduced_errors}")
        print(f"     â€¢ Net effect: {fixed_errors - introduced_errors:+d}")
    
    else:
        print(f"\n1. NO ARBITRATION TRIGGERED (e.g., always-arbiter would show here)")
    
    # ============ ABLATION: ALWAYS-ARBITER ANALYSIS ============
    # For configurations that always call arbiter (arbiter_mode=\"always\")
    if all(arbitration_triggered_list):  # All were arbitrated
        print(f"\n2. ALWAYS-ARBITER VARIANT (all examples use arbiter)")
        print(f"   Strategy: {preds[0].get('decision', {}).get('decision_rule', 'unknown')}")
        
        # Global accuracy comparison
        baseline_acc_global = sum(1 for t, p in zip(y_true, y_pred_pre_arbiter) if t == p) / len(y_true)
        arbiter_acc_global = sum(1 for t, p in zip(y_true, y_pred_post_arbiter) if t == p) / len(y_true)
        
        print(f"\n   Global accuracy comparison:")
        print(f"     â€¢ Baseline (fusion): {baseline_acc_global:.4f}")
        print(f"     â€¢ Arbiter (always):  {arbiter_acc_global:.4f}")
        print(f"     â€¢ Delta: {arbiter_acc_global - baseline_acc_global:+.4f}")
        
        # Global label transitions
        print(f"\n   Global label transitions (pre_arbiter -> arbiter):")
        transitions_global = Counter()
        for pre, post in zip(y_pred_pre_arbiter, y_pred_post_arbiter):
            transitions_global[(pre, post)] += 1
        
        no_change = transitions_global[('SUPPORT', 'SUPPORT')] + transitions_global[('REFUTE', 'REFUTE')] + transitions_global[(third_label, third_label)]
        print(f"     â€¢ No change: {no_change}/{len(y_pred_pre_arbiter)} ({no_change/len(y_pred_pre_arbiter)*100:.2f}%)")
        
        for (pre, post), count in transitions_global.most_common():
            pct = count / len(y_pred_pre_arbiter) * 100
            if pre != post:  # Only show changes
                print(f"     â€¢ {pre} â†’ {post}: {count} ({pct:.2f}%)")
        
        # Global confusion matrices
        print(f"\n   Global confusion matrix (BEFORE arbiter):")
        cm_pre_global = confusion_matrix(y_true, y_pred_pre_arbiter, labels=labels_list)
        print_confusion_matrix(cm_pre_global, labels_list)
        
        print(f"\n   Global confusion matrix (AFTER arbiter):")
        cm_post_global = confusion_matrix(y_true, y_pred_post_arbiter, labels=labels_list)
        print_confusion_matrix(cm_post_global, labels_list)
        
        # Arbiter value proposition
        fixed = 0
        introduced = 0
        for true_label, pre_pred, post_pred in zip(y_true, y_pred_pre_arbiter, y_pred_post_arbiter):
            pre_correct = pre_pred == true_label
            post_correct = post_pred == true_label
            if not pre_correct and post_correct:
                fixed += 1
            elif pre_correct and not post_correct:
                introduced += 1
        
        print(f"\n   Arbiter value proposition:")
        print(f"     â€¢ Errors fixed: {fixed}")
        print(f"     â€¢ Errors introduced: {introduced}")
        print(f"     â€¢ Net impact: {fixed - introduced:+d}")
        
        # Class-wise impact
        print(f"\n   Class-wise accuracy impact:")
        for label in labels_list:
            idx_class = [i for i, t in enumerate(y_true) if t == label]
            if not idx_class:
                continue
            
            baseline_class = sum(1 for i in idx_class if y_pred_pre_arbiter[i] == label) / len(idx_class)
            arbiter_class = sum(1 for i in idx_class if y_pred_post_arbiter[i] == label) / len(idx_class)
            
            print(f"     â€¢ {label}: {baseline_class:.4f} â†’ {arbiter_class:.4f} ({arbiter_class - baseline_class:+.4f})")


def print_confusion_matrix(cm, labels):
    """Pretty print confusion matrix."""
    print("\n   ", end="")
    for label in labels:
        print(f"{label:>12}", end="")
    print()
    
    for i, true_label in enumerate(labels):
        print(f"   {true_label:>2}", end="")
        for j in range(len(labels)):
            print(f"{cm[i, j]:>12d}", end="")
        print()


def main():
    """Main experiment runner."""
    apply_cli_config(parse_cli_args())

    print("=" * 70)
    print("FACT-CHECKING EXPERIMENT")
    print("=" * 70)
    start_time = datetime.now()
    print(f"Start time: {start_time.isoformat()}")

    option_names = {
        1: "naive",
        2: "fuzzy",
        3: "langgraph_pipeline",
        4: "langgraph_closed_minimal",
    }
    option_name = option_names.get(SELECTED_OPTION, f"option_{SELECTED_OPTION}")
    out_dir = f"output/{EXPERIMENT_DATASET}/{option_name}/{PROVIDER}"
    if str(RUN_NAME or "").strip():
        out_dir = f"{out_dir}/{str(RUN_NAME).strip()}"
    os.makedirs(out_dir, exist_ok=True)

    from src.llm_setup import configure_logging
    configure_logging(log_file=f"{out_dir}/experiment.log", console_level=logging.ERROR)
    warnings.filterwarnings(
        "ignore",
        message="Importing debug from langchain root module is no longer supported.*",
        category=UserWarning,
    )

    out_trace_path = f"{out_dir}/experiment_trace.jsonl"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    from src.llm_setup import get_llm_client, get_provider_info

    split_paths = get_split_paths(EXPERIMENT_DATASET)
    label_config = label_config_for_dataset(EXPERIMENT_DATASET)
    labels = label_config.labels
    fallback_label = label_config.third_label
    validate_code_no_evidence_prompt_usage()
    print("\nConfiguration:")
    print(f"  - Strategy: Option {SELECTED_OPTION}")
    print(f"  - Experiment: {EXPERIMENT_NAME}")
    print(f"  - Dataset: {EXPERIMENT_DATASET}")
    print(f"  - Run name: {RUN_NAME if RUN_NAME else '(none)'}")
    print(f"  - Provider: {PROVIDER}")
    print(f"  - Labels: {', '.join(labels)}")
    print(f"  - Model: {MODEL if MODEL else 'auto'}")
    print(f"  - Temperature: {TEMPERATURE}")
    print(f"  - Max tokens: {MAX_TOKENS}")
    print(f"  - Workers: {MAX_WORKERS}")
    for split_name, split_path in split_paths.items():
        print(f"  - Data [{split_name}]: {split_path}")

    client = get_llm_client(provider=PROVIDER, model=MODEL, temperature=TEMPERATURE)

    info = get_provider_info(PROVIDER)
    print(f"  - Default model: {info['default_model']}")
    print(f"  - Max tokens per response: {MAX_TOKENS}")

    if SELECTED_OPTION == 1:
        strategy = NaiveStrategy(
            client=client,
            max_docs=10,
            max_chars=6000,
            retries=2,
            labels=labels,
            domain_name=label_config.domain_name,
            third_label_description=label_config.third_label_description,
        )
    elif SELECTED_OPTION == 2:
        strategy = FuzzyFusionStrategy(
            client=client,
            num_votes=5,
            max_docs=10,
            max_chars=100000,
            retries=2,
            temperature=0.0,
            owa_weights=None,
            arbiter_mode=FUZZY_ARBITER_MODE,
            margin_threshold=0.15,
            min_conflict_support_refute=0.20,
            ordered_arbitration_eps=0.12,
            evidence_mode=FUZZY_EVIDENCE_MODE,
            evidence_per_agent=FUZZY_EVIDENCE_PER_AGENT,
            modulo_partition=FUZZY_MODULO_PARTITION,
            labels=labels,
            domain_name=label_config.domain_name,
            third_label_description=label_config.third_label_description,
        )
    elif SELECTED_OPTION == 3:
        strategy = LangGraphFactCheckStrategy(
            client=client,
            max_docs=10,
            max_chars=100000,
            retries=2,
            temperature=0.0,
            top_p=1.0,
            max_iter=2,
            search_k=5,
            search_timeout=12,
        )
    elif SELECTED_OPTION == 4:
        strategy = LangGraphClosedMinimalStrategy(
            client=client,
            max_docs=10,
            max_chars=100000,
            retries=2,
            temperature=0.0,
            top_p=1.0,
            min_coverage_support_refute=0.34,
        )
    else:
        raise ValueError(f"Unknown option: {SELECTED_OPTION}. Choose 1-4.")

    print(f"\nUsing strategy: {strategy.__class__.__name__}")
    print(f"Output directory: {out_dir}")

    if SELECTED_OPTION in (3, 4):
        with open(out_trace_path, "w", encoding="utf-8"):
            pass
        with open(f"{out_dir}/experiment_trace_meta.json", "w", encoding="utf-8") as f_meta:
            json.dump(
                {
                    "run_id": run_id,
                    "created_at": datetime.now().isoformat(),
                    "experiment_name": EXPERIMENT_NAME,
                    "dataset": EXPERIMENT_DATASET,
                    "run_name": RUN_NAME,
                    "splits": list(split_paths.keys()),
                    "strategy_option": SELECTED_OPTION,
                    "provider": PROVIDER,
                    "model": MODEL,
                    "data_paths": split_paths,
                    "max_workers": MAX_WORKERS,
                },
                f_meta,
                ensure_ascii=False,
                indent=2,
            )

    split_metrics = {}
    total_examples = 0

    for split_name, split_path in split_paths.items():
        print("\n" + "-" * 70)
        print(f"Split: {split_name}")
        print("-" * 70)

        print(f"Loading data from: {split_path}")
        data = read_jsonl(split_path)
        print(f"Loaded {len(data)} examples")
        total_examples += len(data)

        validate_no_evidence_input(data, split_name=split_name)

        print(f"Running predictions (max_workers={MAX_WORKERS})...")
        t0 = datetime.now()
        if SELECTED_OPTION in (3, 4):
            preds = [None] * len(data)

            def process_with_index(idx_example):
                idx, example = idx_example
                result = strategy.predict(example)
                return idx, result

            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {
                    executor.submit(process_with_index, (idx, ex)): idx
                    for idx, ex in enumerate(data)
                }
                for fut in tqdm(as_completed(futures), total=len(data), desc=f"Processing {split_name}"):
                    idx, pred = fut.result()
                    preds[idx] = pred
                    trace_row = build_langgraph_trace_entry(
                        data[idx],
                        pred,
                        run_id=run_id,
                        example_index=idx,
                        provider=PROVIDER,
                        model=MODEL,
                    )
                    trace_row["split"] = split_name
                    append_jsonl_row(out_trace_path, trace_row)
        else:
            preds = run_dataset(strategy=strategy, data=data, max_workers=MAX_WORKERS)
        t1 = datetime.now()

        elapsed = (t1 - t0).total_seconds()
        per_example = elapsed / max(len(data), 1)
        print(f"Completed in {elapsed:.2f} seconds ({per_example:.2f}s per example)")

        merged_rows = []
        for ex, pred in zip(data, preds):
            row = dict(ex)
            row.update(pred)
            merged_rows.append(row)

        out_preds_path = f"{out_dir}/preds_{split_name}.jsonl"
        out_metrics_txt = f"{out_dir}/metrics_{split_name}.txt"
        out_metrics_json = f"{out_dir}/metrics_{split_name}.json"

        print(f"Saving predictions to: {out_preds_path}")
        write_jsonl(out_preds_path, merged_rows)
        print(f"Saved {len(merged_rows)} predictions")

        y_true = [str(ex.get("label", fallback_label)).strip().upper() for ex in data]
        y_pred = [str(p.get("pred_label", fallback_label)).strip().upper() for p in preds]
        report_txt, cm_list, metrics_dict = compute_metrics(y_true, y_pred, labels=labels)

        os.makedirs(os.path.dirname(out_metrics_txt), exist_ok=True)
        with open(out_metrics_txt, "w", encoding="utf-8") as f:
            f.write(report_txt)
            f.write("\n\nConfusion matrix (rows=true, cols=pred):\n")
            f.write(json.dumps({"labels": labels, "cm": cm_list}, indent=2))
            f.write("\n\n")
            f.write(json.dumps(metrics_dict, indent=2))

        with open(out_metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, ensure_ascii=False, indent=2)

        print(f"Metrics saved to: {out_metrics_txt}")
        print(f"Metrics JSON saved to: {out_metrics_json}")

        if SELECTED_OPTION == 2:
            analyze_arbiter_impact(data, preds, output_dir=out_dir, labels_list=labels)

        split_metrics[split_name] = metrics_dict
        print(f"ACCURACY [{split_name}]: {metrics_dict['accuracy']:.4f}")

    summary_path = f"{out_dir}/metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(split_metrics, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("SPLIT SUMMARY")
    for split_name, metrics_dict in split_metrics.items():
        print(f"{split_name}: {metrics_dict.get('accuracy', 0.0):.4f}")
    print("=" * 70)

    end_time = datetime.now()
    print(f"\nEnd time: {end_time.isoformat()}")

    from src.llm_setup import get_llm_call_count
    llm_calls = get_llm_call_count()
    print(f"\nLLM API Calls Made: {llm_calls}")
    print(f"Examples Processed: {total_examples}")
    if llm_calls > 0:
        print(f"Avg Calls per Example: {llm_calls / max(total_examples, 1):.2f}")
    print("=" * 70)
if __name__ == "__main__":
    main()
