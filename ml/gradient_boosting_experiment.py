"""
ml/gradient_boosting_experiment.py

Regularized Gradient Boosted Decision Trees (HistGradientBoosting) Experiment
=============================================================================
Compares two regularized HistGradientBoostingClassifier configurations
against the Random Forest benchmark reference on the Hypertension Genetic
Risk dataset.

Evaluation Procedure (Strictly Leakage-Free):
  1. Load dataset via DatasetLoader; verify exclusion of 'rsid', 'target', 'rs699'.
  2. Stratified 80/20 train/test split (random_state=42).
     The 20% test partition (n=411) is LOCKED and never seen during cross-validation,
     model selection, or threshold tuning.
  3. Stratified 5-Fold Cross-Validation on the training partition (n=1,640)
     using identical fold splits across all models.
  4. In-Fold Preprocessing:
     GenotypePreprocessor(encoding="ordinal") is fitted strictly on the outer
     training fold and applied to the outer validation fold.
  5. Models Evaluated:
     - HistGradientBoosting (Config 1 - Conservative):
       learning_rate=0.03, max_iter=150, l2_regularization=1.0, min_samples_leaf=20
     - HistGradientBoosting (Config 2 - Moderate):
       learning_rate=0.05, max_iter=100, l2_regularization=0.1, min_samples_leaf=15
     - Random Forest (Benchmark Reference):
       n_estimators=100, max_depth=10, min_samples_leaf=5, max_features="sqrt"
  6. Primary Selection Metric: Mean 5-Fold Cross-Validation ROC-AUC.
  7. Threshold Derivation: Derived strictly from out-of-fold (OOF) training predictions
     using Youden's J statistic.
  8. Final Single-Pass Test Evaluation:
     The winning model from cross-validation is fitted on the full training set
     and evaluated ONCE on the locked test partition.
  9. Results saved to reports/gradient_boosting_experiment.json without modifying
     existing reports.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from config import DATASET_PATH, REPORTS_DIR, RANDOM_STATE
from ml.data_loader import DatasetLoader
from ml.preprocessing import GenotypePreprocessor
from ml.evaluate_model import (
    compute_comprehensive_metrics,
    compute_cross_validation_summary,
    find_optimal_threshold,
)

REPORT_PATH = REPORTS_DIR / "gradient_boosting_experiment.json"

# Reference results from previous benchmarks (reports/model_benchmark_comparison.json)
BASELINE_DNN_TEST_AUC = 0.6145
BASELINE_DNN_CV_AUC = 0.6123
RANDOM_FOREST_TEST_AUC = 0.6574
RANDOM_FOREST_CV_AUC = 0.6390


# ---------------------------------------------------------------------------
# Model Factories
# ---------------------------------------------------------------------------

def build_models(fold_seed: int) -> Dict[str, Any]:
    """
    Construct model instances for a given fold seed.
    """
    return {
        "HistGradientBoosting (Conservative)": HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=150,
            l2_regularization=1.0,
            min_samples_leaf=20,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=fold_seed,
        ),
        "HistGradientBoosting (Moderate)": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=100,
            l2_regularization=0.1,
            min_samples_leaf=15,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=fold_seed,
        ),
        "Random Forest (Reference)": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=fold_seed,
            n_jobs=-1,
        ),
    }


# ---------------------------------------------------------------------------
# Main Experiment Pipeline
# ---------------------------------------------------------------------------

def run_experiment():
    print("=" * 78)
    print("GENERISK AI — REGULARIZED GRADIENT BOOSTING EXPERIMENT")
    print("Comparing: HistGradientBoosting (Conservative, Moderate) vs. Random Forest")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # 1. Dataset Loading and Validation
    # -----------------------------------------------------------------------
    print("\n[1/5] Loading dataset and verifying leakage exclusions...")
    loader = DatasetLoader(DATASET_PATH)
    loader.load_and_inspect()

    X_df, y_series = loader.get_feature_matrix_and_target()
    y = y_series.astype(int).to_numpy()

    for forbidden in ("rsid", "target", "rs699"):
        assert forbidden not in {str(c).lower() for c in X_df.columns}, (
            f"Leakage check failed: '{forbidden}' present in predictors."
        )

    n_samples, n_features = X_df.shape
    n_controls = int(np.sum(y == 0))
    n_cases = int(np.sum(y == 1))
    print(f"  Samples: {n_samples} | Raw predictors: {n_features}")
    print(f"  Class balance: Control(0) = {n_controls} ({n_controls/n_samples*100:.1f}%), "
          f"Case(1) = {n_cases} ({n_cases/n_samples*100:.1f}%)")

    # -----------------------------------------------------------------------
    # 2. Stratified 80/20 Train/Test Split (Locked Test Partition)
    # -----------------------------------------------------------------------
    print("\n[2/5] Stratified 80/20 Train/Test split (test set LOCKED)...")
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"  Training samples: {len(y_train)} | Locked test samples: {len(y_test)}")

    # -----------------------------------------------------------------------
    # 3. Stratified 5-Fold Cross-Validation on Training Partition
    # -----------------------------------------------------------------------
    print("\n[3/5] Running Stratified 5-Fold Cross-Validation on Training Partition...")
    cv_splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    candidate_names = [
        "HistGradientBoosting (Conservative)",
        "HistGradientBoosting (Moderate)",
        "Random Forest (Reference)",
    ]

    cv_tracker: Dict[str, Dict[str, Any]] = {
        name: {
            "fold_metrics": [],
            "oof_probs": np.zeros(len(y_train), dtype=float),
            "fold_times": [],
        }
        for name in candidate_names
    }

    t0_cv = time.time()

    for fold, (train_idx, val_idx) in enumerate(
        cv_splitter.split(X_train_df, y_train), start=1
    ):
        print(f"\n--- Fold {fold}/5 (Train: {len(train_idx)}, Val: {len(val_idx)}) ---")
        X_fold_train_raw = X_train_df.iloc[train_idx]
        X_fold_val_raw = X_train_df.iloc[val_idx]
        y_fold_train = y_train[train_idx]
        y_fold_val = y_train[val_idx]

        # In-fold preprocessing: strictly fitted on fold training partition
        preprocessor = GenotypePreprocessor(encoding="ordinal")
        preprocessor.fit(X_fold_train_raw)
        X_fold_train = preprocessor.transform(X_fold_train_raw)
        X_fold_val = preprocessor.transform(X_fold_val_raw)

        models = build_models(RANDOM_STATE + fold)

        for name, model in models.items():
            t_start = time.time()
            model.fit(X_fold_train, y_fold_train)
            t_fit = time.time() - t_start

            val_probs = model.predict_proba(X_fold_val)[:, 1]
            cv_tracker[name]["oof_probs"][val_idx] = val_probs
            cv_tracker[name]["fold_times"].append(t_fit)

            m = compute_comprehensive_metrics(y_fold_val, val_probs)
            cv_tracker[name]["fold_metrics"].append(m)

            print(
                f"  {name:<36} | AUC: {m['roc_auc']:.4f} | "
                f"Acc: {m['accuracy']:.4f} | Sens: {m['recall_sensitivity']:.4f} | "
                f"Spec: {m['specificity']:.4f} | Fit: {t_fit:.1f}s"
            )

    cv_duration = round(time.time() - t0_cv, 2)
    print(f"\nCross-validation completed in {cv_duration}s.")

    # -----------------------------------------------------------------------
    # 4. Cross-Validation Summary & Model Selection (Training Only)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("CROSS-VALIDATION SUMMARY (TRAINING DATA ONLY)")
    print("=" * 78)
    header = (
        f"{'Model':<38} {'Mean AUC ± Std':<20} "
        f"{'Mean Acc':<10} {'Mean Sens':<10} {'Mean Spec':<10} {'Mean F1-W':<10}"
    )
    print(header)
    print("-" * 78)

    cv_summaries: Dict[str, Any] = {}
    best_model_name = ""
    best_cv_auc = -1.0

    for name in candidate_names:
        summary = compute_cross_validation_summary(cv_tracker[name]["fold_metrics"])
        cv_summaries[name] = summary

        mean_auc = summary["roc_auc"]["mean"]
        std_auc = summary["roc_auc"]["std"]
        mean_acc = summary["accuracy"]["mean"]
        mean_sens = summary["recall_sensitivity"]["mean"]
        mean_spec = summary["specificity"]["mean"]
        mean_f1w = summary["f1_weighted"]["mean"]

        marker = " [BEST]" if mean_auc > best_cv_auc else ""
        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_model_name = name

        print(
            f"{name:<38} {mean_auc:.4f} ± {std_auc:.4f}    "
            f"{mean_acc:<10.4f} {mean_sens:<10.4f} {mean_spec:<10.4f} {mean_f1w:<10.4f}"
            f"{marker}"
        )

    print("-" * 78)
    print(f"\nWinning Model by Mean CV ROC-AUC: '{best_model_name}' (CV AUC = {best_cv_auc:.4f})")
    print(f"  vs. Baseline DNN CV AUC ({BASELINE_DNN_CV_AUC:.4f}): "
          f"{'+' if best_cv_auc >= BASELINE_DNN_CV_AUC else ''}{best_cv_auc - BASELINE_DNN_CV_AUC:.4f}")
    print(f"  vs. Random Forest CV AUC ({RANDOM_FOREST_CV_AUC:.4f}): "
          f"{'+' if best_cv_auc >= RANDOM_FOREST_CV_AUC else ''}{best_cv_auc - RANDOM_FOREST_CV_AUC:.4f}")

    # -----------------------------------------------------------------------
    # 5. Threshold Selection from Training Out-Of-Fold Predictions Only
    # -----------------------------------------------------------------------
    print("\n[4/5] Deriving classification threshold using training OOF predictions...")
    best_oof_probs = cv_tracker[best_model_name]["oof_probs"]
    val_optimal_threshold = find_optimal_threshold(y_train, best_oof_probs)
    print(f"  Training out-of-fold Youden's J threshold: {val_optimal_threshold:.4f}")

    # -----------------------------------------------------------------------
    # 6. Fit Selected Model on Full Training Partition & Single Test Evaluation
    # -----------------------------------------------------------------------
    print(f"\n[5/5] Fitting selected model '{best_model_name}' on full training set...")

    full_preprocessor = GenotypePreprocessor(encoding="ordinal")
    full_preprocessor.fit(X_train_df)
    X_train_proc = full_preprocessor.transform(X_train_df)
    X_test_proc = full_preprocessor.transform(X_test_df)

    final_models = build_models(RANDOM_STATE)
    final_model = final_models[best_model_name]
    final_model.fit(X_train_proc, y_train)

    test_probs = final_model.predict_proba(X_test_proc)[:, 1]

    # Evaluate at default 0.50 and validation-derived threshold
    test_metrics_05 = compute_comprehensive_metrics(y_test, test_probs, threshold=0.5)
    test_metrics_val_thr = compute_comprehensive_metrics(
        y_test, test_probs, threshold=val_optimal_threshold
    )
    test_metrics_val_thr["optimal_threshold"] = round(val_optimal_threshold, 4)
    test_metrics_val_thr["threshold_source"] = "training_oof_youden_j"

    print("\n" + "=" * 78)
    print("FINAL TEST-SET EVALUATION (EVALUATED ONCE — LOCKED TEST PARTITION)")
    print("=" * 78)
    print(f"Selected Model: {best_model_name}")
    print(f"Test ROC-AUC (Unthresholded): {test_metrics_05['roc_auc']:.4f}")
    print(f"\nMetrics at Default Threshold (0.5000):")
    print(
        f"  Accuracy: {test_metrics_05['accuracy']:.4f} | "
        f"Sensitivity: {test_metrics_05['recall_sensitivity']:.4f} | "
        f"Specificity: {test_metrics_05['specificity']:.4f} | "
        f"F1-Weighted: {test_metrics_05['f1_weighted']:.4f}"
    )
    print(f"\nMetrics at Validation-Derived Threshold ({val_optimal_threshold:.4f}):")
    print(
        f"  Accuracy: {test_metrics_val_thr['accuracy']:.4f} | "
        f"Sensitivity: {test_metrics_val_thr['recall_sensitivity']:.4f} | "
        f"Specificity: {test_metrics_val_thr['specificity']:.4f} | "
        f"F1-Weighted: {test_metrics_val_thr['f1_weighted']:.4f}"
    )

    delta_rf = round(test_metrics_05["roc_auc"] - RANDOM_FOREST_TEST_AUC, 4)
    delta_dnn = round(test_metrics_05["roc_auc"] - BASELINE_DNN_TEST_AUC, 4)
    print("\nComparison vs. Reference Test Results:")
    print(f"  vs. Baseline DNN Test AUC ({BASELINE_DNN_TEST_AUC:.4f}): "
          f"{'+' if delta_dnn >= 0 else ''}{delta_dnn:.4f}")
    print(f"  vs. Random Forest Test AUC ({RANDOM_FOREST_TEST_AUC:.4f}): "
          f"{'+' if delta_rf >= 0 else ''}{delta_rf:.4f}")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # 7. Save Structured Experiment Report
    # -----------------------------------------------------------------------
    report = {
        "experiment_metadata": {
            "script": "ml/gradient_boosting_experiment.py",
            "description": "Comparison of HistGradientBoosting against Random Forest",
            "dataset_filename": Path(DATASET_PATH).name,
            "total_samples": n_samples,
            "features_raw": n_features,
            "features_encoded": int(X_train_proc.shape[1]),
            "leakage_columns_excluded": ["rsid", "target", "rs699"],
            "random_state": RANDOM_STATE,
            "outer_splits": 5,
            "selection_metric": "mean_outer_fold_roc_auc",
            "threshold_selection_method": "training_oof_youden_j",
            "baseline_references": {
                "baseline_dnn": {
                    "cv_roc_auc": BASELINE_DNN_CV_AUC,
                    "test_roc_auc": BASELINE_DNN_TEST_AUC,
                },
                "random_forest": {
                    "cv_roc_auc": RANDOM_FOREST_CV_AUC,
                    "test_roc_auc": RANDOM_FOREST_TEST_AUC,
                },
            },
        },
        "model_configurations": {
            "HistGradientBoosting (Conservative)": {
                "learning_rate": 0.03,
                "max_iter": 150,
                "l2_regularization": 1.0,
                "min_samples_leaf": 20,
                "max_leaf_nodes": 31,
                "class_weight": "balanced",
            },
            "HistGradientBoosting (Moderate)": {
                "learning_rate": 0.05,
                "max_iter": 100,
                "l2_regularization": 0.1,
                "min_samples_leaf": 15,
                "max_leaf_nodes": 31,
                "class_weight": "balanced",
            },
            "Random Forest (Reference)": {
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_leaf": 5,
                "max_features": "sqrt",
                "class_weight": "balanced",
            },
        },
        "cross_validation_summaries": cv_summaries,
        "selected_model": {
            "model_name": best_model_name,
            "selection_cv_roc_auc": round(best_cv_auc, 4),
            "validation_derived_threshold": round(val_optimal_threshold, 4),
            "threshold_source": "training_oof_youden_j",
        },
        "final_test_evaluation": {
            "test_sample_count": len(y_test),
            "test_class_distribution": {
                "Control (0)": int(np.sum(y_test == 0)),
                "Case (1)": int(np.sum(y_test == 1)),
            },
            "metrics_at_05": test_metrics_05,
            "metrics_at_val_threshold": test_metrics_val_thr,
            "delta_test_auc_vs_rf": delta_rf,
            "delta_test_auc_vs_dnn": delta_dnn,
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nReport successfully saved to: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    run_experiment()
