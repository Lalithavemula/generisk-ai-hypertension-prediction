"""
Safeguarded, non-destructive GA-DNN improvement experiment runner.

Runs the controlled GA-DNN experiment using:
- ``val_auc`` early-stopping monitor (``mode="max"``, ``restore_best_weights=True``)
- SHA-256-keyed fold-preprocessing cache inside ``GeneticAlgorithmOptimizer``
- Matched symmetrical Baseline DNN control (enabled by default)
- Non-destructive output paths only (never overwrites production models/reports)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BASELINE_CONFIG,
    BASELINE_MODEL_PATH,
    DATASET_PATH,
    EVALUATION_METRICS_PATH,
    FEATURE_SELECTION_K,
    FEATURE_SELECTION_METHOD,
    FINAL_EPOCH_SAFETY_FACTOR,
    GA_EXP_BASELINE_MODEL_PATH,
    GA_EXP_HISTORY_PATH,
    GA_EXP_MODEL_PATH,
    GA_EXP_RESULTS_PATH,
    GA_IMPROVED_CONFIG,
    GA_IMPROVED_SEARCH_SPACE,
    IMBALANCE_STRATEGY,
    MIN_FINAL_EPOCHS,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
)
from ml.data_loader import DatasetLoader
from ml.evaluate_model import compute_comprehensive_metrics
from ml.feature_selector import prepare_fold_features
from ml.genetic_algorithm import GeneticAlgorithmOptimizer
from ml.model_builder import set_seed
from ml.train_model import run_stratified_cv, train_final_model


def parse_args(argv=None):
    """Parse CLI arguments for the GA-DNN experiment."""
    parser = argparse.ArgumentParser(
        description="Run the safeguarded, non-destructive GA-DNN experiment."
    )
    parser.add_argument(
        "--include-symmetrical-baseline",
        dest="include_symmetrical_baseline",
        action="store_true",
        default=True,
        help=(
            "Run a matched val_auc symmetrical Baseline DNN control on the same "
            "folds and protocol (enabled by default)."
        ),
    )
    parser.add_argument(
        "--skip-symmetrical-baseline",
        dest="include_symmetrical_baseline",
        action="store_false",
        help="Skip the matched symmetrical Baseline DNN control run.",
    )
    parser.add_argument(
        "--min-final-epochs",
        type=int,
        default=MIN_FINAL_EPOCHS,
        help=f"Minimum final training epochs (default: {MIN_FINAL_EPOCHS}).",
    )
    parser.add_argument(
        "--max-cv-epochs",
        type=int,
        default=25,
        help="Maximum epochs per CV fold for final epoch selection (default: 25).",
    )
    parser.add_argument(
        "--base-paper-mode",
        action="store_true",
        default=False,
        help=(
            "Use base-paper representation inside leak-free folds: one-hot encoding, "
            "all SNPs (no chi2 pruning), and SMOTE on training folds only."
        ),
    )
    parser.add_argument(
        "--resume-from-history",
        action="store_true",
        default=False,
        help=(
            "Load best_individual and best_fitness from existing GA_EXP_HISTORY_PATH "
            "instead of rerunning the GA search."
        ),
    )
    return parser.parse_args(argv)


def evaluate_saved_baseline(X_test_df, y_test: np.ndarray) -> Dict[str, Any]:
    """
    Evaluate the untouched saved Baseline DNN on the exact outer holdout test set.

    This comparison is labeled ``partially_non_symmetrical`` because the saved
    baseline was trained with ``val_loss`` early stopping during CV rather than
    ``val_auc``.
    """
    if not BASELINE_MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        return {
            "available": False,
            "comparison_type": "partially_non_symmetrical",
            "reason": "Saved baseline model or preprocessor not found.",
        }

    saved_bundle = joblib.load(PREPROCESSOR_PATH)
    if isinstance(saved_bundle, dict) and "preprocessor" in saved_bundle:
        preprocessor = saved_bundle["preprocessor"]
        selector = saved_bundle.get("feature_selector")
    else:
        preprocessor = saved_bundle
        selector = None

    X_test_proc = preprocessor.transform(X_test_df)
    if selector is not None:
        X_test_proc = selector.transform(X_test_proc)

    model = tf.keras.models.load_model(BASELINE_MODEL_PATH)
    probs = model.predict(X_test_proc, verbose=0).flatten()
    metrics_050 = compute_comprehensive_metrics(y_test, probs, threshold=0.5)

    saved_eval_ref: Optional[Dict[str, Any]] = None
    if EVALUATION_METRICS_PATH.exists():
        with open(EVALUATION_METRICS_PATH, "r", encoding="utf-8") as f:
            eval_json = json.load(f)
        saved_eval_ref = eval_json.get("baseline_dnn")

    return {
        "available": True,
        "comparison_type": "partially_non_symmetrical",
        "reason": (
            "Saved baseline used the same outer split and chi2 top-300/class_weight "
            "preprocessing, but used val_loss early stopping in 5-fold CV."
        ),
        "model_path": str(BASELINE_MODEL_PATH),
        "holdout_metrics_050": metrics_050,
        "saved_report_reference": saved_eval_ref,
    }


def _to_json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and Paths to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def run_experiment(
    include_symmetrical_baseline: bool = True,
    min_final_epochs: int = MIN_FINAL_EPOCHS,
    max_cv_epochs: int = 25,
    base_paper_mode: bool = False,
    resume_from_history: bool = False,
) -> Dict[str, Any]:
    """Execute the safeguarded GA-DNN experiment and save to experiment paths only."""
    set_seed(RANDOM_STATE)

    encoding = "one_hot" if base_paper_mode else "ordinal"
    fs_method = FEATURE_SELECTION_METHOD
    fs_k = 500 if base_paper_mode else FEATURE_SELECTION_K
    imbalance_strategy = "smote" if base_paper_mode else IMBALANCE_STRATEGY

    loader = DatasetLoader(DATASET_PATH)
    X_df, y_series = loader.get_feature_matrix_and_target()
    y = y_series.to_numpy(dtype=int)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv_splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Fit final full-train preprocessing and feature selection strictly on X_train_df.
    X_train_final, X_test_final, _, _ = prepare_fold_features(
        X_train_raw=X_train_df,
        y_train_fold=y_train,
        X_eval_raw=X_test_df,
        feature_selection_method=fs_method,
        feature_selection_k=fs_k,
        encoding=encoding,
        random_state=RANDOM_STATE,
    )

    saved_baseline_result = evaluate_saved_baseline(X_test_df, y_test)

    symmetrical_baseline_result: Optional[Dict[str, Any]] = None
    if include_symmetrical_baseline:
        base_cv = run_stratified_cv(
            X_train_df=X_train_df,
            y_train=y_train,
            cv_splitter=cv_splitter,
            model_config=BASELINE_CONFIG,
            max_epochs=max_cv_epochs,
            label_prefix="Symmetrical Baseline CV",
            imbalance_strategy=imbalance_strategy,
            feature_selection_method=fs_method,
            feature_selection_k=fs_k,
            safety_factor=FINAL_EPOCH_SAFETY_FACTOR,
            min_epochs=min_final_epochs,
            early_stopping_monitor="val_auc",
            early_stopping_patience=5,
            encoding=encoding,
        )
        base_epochs = int(base_cv["epoch_selection"]["selected_epochs"])
        base_050, base_val_thr, _, base_cls, base_proto = train_final_model(
            model_name="Symmetrical Baseline DNN (Experiment)",
            model_config=BASELINE_CONFIG,
            model_path=GA_EXP_BASELINE_MODEL_PATH,
            X_train=X_train_final,
            y_train=y_train,
            X_test=X_test_final,
            y_test=y_test,
            imbalance_strategy=imbalance_strategy,
            epochs=base_epochs,
            oof_probabilities=base_cv["oof_probabilities"],
            legacy_split=None,
        )
        symmetrical_baseline_result = {
            "comparison_type": "fully_symmetrical_comparison",
            "model_path": str(GA_EXP_BASELINE_MODEL_PATH),
            "config": BASELINE_CONFIG,
            "early_stopping_monitor": "val_auc",
            "cv_summary": base_cv["cv_summary"],
            "epoch_selection": base_cv["epoch_selection"],
            "holdout_metrics_050": base_050,
            "holdout_metrics_val_threshold": base_val_thr,
            "classification_report": base_cls,
            "protocol_info": base_proto,
        }

    # Experimental GA-DNN search on training split only (or resume from saved history).
    if resume_from_history and GA_EXP_HISTORY_PATH.exists():
        with open(GA_EXP_HISTORY_PATH, "r", encoding="utf-8") as f:
            saved_ga = json.load(f)
        best_chromosome = saved_ga["best_individual"]
        best_ga_fitness = float(saved_ga["best_fitness"])
        print(
            f"\nResumed best GA chromosome from {GA_EXP_HISTORY_PATH} "
            f"(fitness={best_ga_fitness:.4f}): {best_chromosome}"
        )
    else:
        ga_optimizer = GeneticAlgorithmOptimizer(
            search_space=GA_IMPROVED_SEARCH_SPACE,
            config=GA_IMPROVED_CONFIG,
            random_state=RANDOM_STATE,
            fitness_metric="weighted_f1",
            imbalance_strategy=imbalance_strategy,
            feature_selection_method=fs_method,
            feature_selection_k=fs_k,
            early_stopping_monitor="val_auc",
            history_path=GA_EXP_HISTORY_PATH,
            encoding=encoding,
        )
        ga_result = ga_optimizer.run_optimization(
            X_train_df,
            y_train,
        )
        best_chromosome = ga_result["best_individual"]
        best_ga_fitness = ga_result["best_fitness"]

    ga_cv = run_stratified_cv(
        X_train_df=X_train_df,
        y_train=y_train,
        cv_splitter=cv_splitter,
        model_config=best_chromosome,
        max_epochs=max_cv_epochs,
        label_prefix="Experimental GA-DNN CV",
        imbalance_strategy=imbalance_strategy,
        feature_selection_method=fs_method,
        feature_selection_k=fs_k,
        safety_factor=FINAL_EPOCH_SAFETY_FACTOR,
        min_epochs=min_final_epochs,
        early_stopping_monitor="val_auc",
        early_stopping_patience=5,
        encoding=encoding,
    )
    ga_epochs = int(ga_cv["epoch_selection"]["selected_epochs"])
    ga_050, ga_val_thr, _, ga_cls, ga_proto = train_final_model(
        model_name="Experimental GA-DNN",
        model_config=best_chromosome,
        model_path=GA_EXP_MODEL_PATH,
        X_train=X_train_final,
        y_train=y_train,
        X_test=X_test_final,
        y_test=y_test,
        imbalance_strategy=imbalance_strategy,
        epochs=ga_epochs,
        oof_probabilities=ga_cv["oof_probabilities"],
        legacy_split=None,
    )

    results: Dict[str, Any] = {
        "experiment_name": "safeguarded_ga_dnn_val_auc_experiment",
        "non_destructive_guarantee": {
            "untouched_production_paths": [
                str(BASELINE_MODEL_PATH),
                str(PREPROCESSOR_PATH),
                str(EVALUATION_METRICS_PATH),
            ],
            "experiment_output_paths": [
                str(GA_EXP_MODEL_PATH),
                str(GA_EXP_HISTORY_PATH),
                str(GA_EXP_RESULTS_PATH),
            ]
            + ([str(GA_EXP_BASELINE_MODEL_PATH)] if include_symmetrical_baseline else []),
        },
        "settings": {
            "random_state": RANDOM_STATE,
            "base_paper_mode": base_paper_mode,
            "encoding": encoding,
            "imbalance_strategy": imbalance_strategy,
            "feature_selection_method": fs_method,
            "feature_selection_k": fs_k,
            "early_stopping_monitor": "val_auc",
            "ga_search_space": GA_IMPROVED_SEARCH_SPACE,
            "ga_config": GA_IMPROVED_CONFIG,
            "include_symmetrical_baseline": include_symmetrical_baseline,
            "min_final_epochs": min_final_epochs,
            "max_cv_epochs": max_cv_epochs,
        },
        "saved_baseline_comparison": saved_baseline_result,
        "symmetrical_baseline_control": symmetrical_baseline_result,
        "experimental_ga_dnn": {
            "model_path": str(GA_EXP_MODEL_PATH),
            "ga_history_path": str(GA_EXP_HISTORY_PATH),
            "best_chromosome": best_chromosome,
            "best_ga_fitness": float(best_ga_fitness),
            "cv_summary": ga_cv["cv_summary"],
            "epoch_selection": ga_cv["epoch_selection"],
            "holdout_metrics_050": ga_050,
            "holdout_metrics_val_threshold": ga_val_thr,
            "classification_report": ga_cls,
            "protocol_info": ga_proto,
        },
    }

    GA_EXP_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GA_EXP_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(_to_json_safe(results), f, indent=2)

    print(f"\nSaved experiment results to {GA_EXP_RESULTS_PATH}")
    return results


if __name__ == "__main__":
    args = parse_args()
    run_experiment(
        include_symmetrical_baseline=args.include_symmetrical_baseline,
        min_final_epochs=args.min_final_epochs,
        max_cv_epochs=args.max_cv_epochs,
        base_paper_mode=args.base_paper_mode,
        resume_from_history=args.resume_from_history,
    )
