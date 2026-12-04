"""
ml/feature_selection_experiment.py

Chi-Square Feature Selection Experiment
========================================
Tests whether selecting the top-K most informative SNPs (by chi-square
association with hypertension) improves cross-validation ROC-AUC over
the existing no-selection baseline.

Evaluation procedure (leakage-free):
  1. Stratified 80/20 train/test split — identical to benchmark_models.py
     (random_state=42), test set is LOCKED until the very end.
  2. Stratified 5-fold CV on the training partition — identical folds to
     benchmark_models.py so results are directly comparable.
  3. Inside each outer fold:
       a. GenotypePreprocessor fitted on outer training fold only.
       b. SelectKBest(chi2, k=K) fitted on outer training fold only.
       c. Both applied to the outer validation fold (transform only).
  4. Three k values compared: k=500, k=1000, k=2000.
  5. Two models run per k: Logistic Regression and Random Forest
     (the two fastest, non-DNN models from the benchmark).
  6. Best (model, k) pair selected by mean 5-fold CV ROC-AUC.
  7. Selected configuration re-fitted on the full training set.
  8. Threshold derived from training out-of-fold predictions (Youden's J).
  9. Test set evaluated ONCE with that threshold.
 10. Results saved to reports/feature_selection_experiment.json.
     Existing benchmark report is NEVER overwritten.

Important:
  - chi2 requires non-negative feature values. GenotypePreprocessor with
    ordinal encoding outputs {-1, 0, 1, 2}. The -1 unseen-genotype code
    is shifted to 0 inside this script before calling chi2; the shift is
    applied consistently to train, val, and test partitions.
  - Test labels are NEVER used to select k, the model, or the threshold.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2

from config import DATASET_PATH, REPORTS_DIR, RANDOM_STATE
from ml.data_loader import DatasetLoader
from ml.preprocessing import GenotypePreprocessor
from ml.evaluate_model import (
    compute_comprehensive_metrics,
    compute_cross_validation_summary,
    find_optimal_threshold,
)

REPORT_PATH = REPORTS_DIR / "feature_selection_experiment.json"

# K values to test (number of SNPs to keep after chi-square ranking)
K_VALUES = [500, 1000, 2000]

# Baseline AUC from benchmark_models.py (Random Forest, no feature selection)
BASELINE_TEST_AUC = 0.6574
BASELINE_CV_AUC = None  # will be loaded from benchmark report if available


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shift_to_nonneg(X: np.ndarray) -> np.ndarray:
    """
    Shift ordinal-encoded genotype matrix so all values are >= 0.

    GenotypePreprocessor uses -1 for unseen genotypes; chi2 requires
    non-negative inputs. Adding 1 maps {-1, 0, 1, 2} -> {0, 1, 2, 3}
    uniformly and preserves relative ordering.
    This shift is deterministic and applied identically to every partition.
    """
    return X + 1.0


def _build_lr(fold_seed: int) -> LogisticRegression:
    return LogisticRegression(
        penalty="l2",
        C=0.01,
        solver="saga",
        class_weight="balanced",
        max_iter=1000,
        random_state=fold_seed,
        n_jobs=-1,
    )


def _build_rf(fold_seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=fold_seed,
        n_jobs=-1,
    )


# ---------------------------------------------------------------------------
# Per-fold runner
# ---------------------------------------------------------------------------

def _run_fold(
    fold: int,
    X_fold_train_raw,
    X_fold_val_raw,
    y_fold_train: np.ndarray,
    y_fold_val: np.ndarray,
    k: int,
) -> Dict[str, Any]:
    """
    Run one outer CV fold for a given k.

    Returns a dict with keys 'LR' and 'RF', each containing fold metrics
    and the validation probabilities for later OOF threshold selection.
    """
    seed = RANDOM_STATE + fold

    # Step 1: Fit preprocessor on outer training fold only
    preprocessor = GenotypePreprocessor(encoding="ordinal")
    preprocessor.fit(X_fold_train_raw)
    X_tr = preprocessor.transform(X_fold_train_raw)   # (n_train, n_features)
    X_vl = preprocessor.transform(X_fold_val_raw)     # (n_val,   n_features)

    # Step 2: Shift to non-negative for chi2 compatibility
    X_tr_nn = _shift_to_nonneg(X_tr)
    X_vl_nn = _shift_to_nonneg(X_vl)

    # Step 3: Fit SelectKBest on outer training fold only
    actual_k = min(k, X_tr_nn.shape[1])
    selector = SelectKBest(chi2, k=actual_k)
    selector.fit(X_tr_nn, y_fold_train)
    X_tr_sel = selector.transform(X_tr_nn)
    X_vl_sel = selector.transform(X_vl_nn)

    fold_result: Dict[str, Any] = {}

    # -- Logistic Regression --
    lr = _build_lr(seed)
    lr.fit(X_tr_sel, y_fold_train)
    lr_probs = lr.predict_proba(X_vl_sel)[:, 1]
    lr_metrics = compute_comprehensive_metrics(y_fold_val, lr_probs)
    fold_result["LR"] = {"metrics": lr_metrics, "val_probs": lr_probs}

    # -- Random Forest --
    rf = _build_rf(seed)
    rf.fit(X_tr_sel, y_fold_train)
    rf_probs = rf.predict_proba(X_vl_sel)[:, 1]
    rf_metrics = compute_comprehensive_metrics(y_fold_val, rf_probs)
    fold_result["RF"] = {"metrics": rf_metrics, "val_probs": rf_probs}

    return fold_result


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment():
    print("=" * 75)
    print("GENERISK AI — CHI-SQUARE FEATURE SELECTION EXPERIMENT")
    print(f"Testing k ∈ {K_VALUES} SNPs  |  Models: Logistic Regression, Random Forest")
    print("=" * 75)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    print("\n[1/5] Loading dataset...")
    loader = DatasetLoader(DATASET_PATH)
    loader.load_and_inspect()
    X_df, y_series = loader.get_feature_matrix_and_target()
    y = y_series.astype(int).to_numpy()

    for forbidden in ("rsid", "target", "rs699"):
        assert forbidden not in {str(c).lower() for c in X_df.columns}, (
            f"Leakage check failed: '{forbidden}' still in predictor columns."
        )

    n_samples, n_raw = X_df.shape
    print(f"  Samples: {n_samples} | Raw predictors: {n_raw}")
    print(f"  Class distribution: 0={int(np.sum(y==0))}, 1={int(np.sum(y==1))}")

    # ------------------------------------------------------------------
    # 2. Stratified 80/20 split — IDENTICAL to benchmark_models.py
    # ------------------------------------------------------------------
    print("\n[2/5] Reproducing locked 80/20 split (random_state=42)...")
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"  Training: {len(y_train)} | Locked test: {len(y_test)}")

    # ------------------------------------------------------------------
    # 3. Stratified 5-fold CV — IDENTICAL splitter to benchmark_models.py
    # ------------------------------------------------------------------
    print("\n[3/5] Running 5-fold CV for each (model, k) combination...\n")
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Storage: results[k][model_name] = {fold_metrics: [...], oof_probs: array}
    results: Dict[int, Dict[str, Any]] = {}

    for k in K_VALUES:
        results[k] = {
            "LR": {"fold_metrics": [], "oof_probs": np.zeros(len(y_train), dtype=float)},
            "RF": {"fold_metrics": [], "oof_probs": np.zeros(len(y_train), dtype=float)},
        }

    t0 = time.time()

    for fold, (train_idx, val_idx) in enumerate(
        cv_splitter.split(X_train_df, y_train), start=1
    ):
        print(f"--- Fold {fold}/5  (Train: {len(train_idx)}, Val: {len(val_idx)}) ---")

        X_fold_train_raw = X_train_df.iloc[train_idx]
        X_fold_val_raw   = X_train_df.iloc[val_idx]
        y_fold_train     = y_train[train_idx]
        y_fold_val       = y_train[val_idx]

        for k in K_VALUES:
            fold_res = _run_fold(
                fold,
                X_fold_train_raw, X_fold_val_raw,
                y_fold_train, y_fold_val,
                k,
            )

            for model_key in ("LR", "RF"):
                results[k][model_key]["fold_metrics"].append(
                    fold_res[model_key]["metrics"]
                )
                results[k][model_key]["oof_probs"][val_idx] = (
                    fold_res[model_key]["val_probs"]
                )

            lr_auc = fold_res["LR"]["metrics"]["roc_auc"]
            rf_auc = fold_res["RF"]["metrics"]["roc_auc"]
            print(f"  k={k:>5}  |  LR AUC: {lr_auc:.4f}  |  RF AUC: {rf_auc:.4f}")

        print()

    cv_elapsed = round(time.time() - t0, 1)
    print(f"CV completed in {cv_elapsed}s.\n")

    # ------------------------------------------------------------------
    # 4. Summarise CV results & pick best configuration
    # ------------------------------------------------------------------
    print("=" * 75)
    print("CROSS-VALIDATION SUMMARY (TRAINING DATA ONLY)")
    print("=" * 75)
    header = (
        f"{'k':>6}  {'Model':<24}  {'Mean AUC ± Std':<20}"
        f"{'Mean Sens':<12}{'Mean Spec':<12}{'Mean F1-W':<12}"
    )
    print(header)
    print("-" * 75)

    cv_summaries: Dict[str, Any] = {}
    best_config_key: str = ""
    best_cv_auc: float = -1.0

    for k in K_VALUES:
        for model_key, model_label in (("LR", "Logistic Regression"), ("RF", "Random Forest")):
            fold_metrics = results[k][model_key]["fold_metrics"]
            summary = compute_cross_validation_summary(fold_metrics)
            config_key = f"k={k}_{model_key}"
            cv_summaries[config_key] = summary

            mean_auc = summary["roc_auc"]["mean"]
            std_auc  = summary["roc_auc"]["std"]
            mean_sens = summary["recall_sensitivity"]["mean"]
            mean_spec = summary["specificity"]["mean"]
            mean_f1w  = summary["f1_weighted"]["mean"]

            marker = " ← BEST" if mean_auc > best_cv_auc else ""
            if mean_auc > best_cv_auc:
                best_cv_auc = mean_auc
                best_config_key = config_key

            print(
                f"{k:>6}  {model_label:<24}  "
                f"{mean_auc:.4f} ± {std_auc:.4f}      "
                f"{mean_sens:<12.4f}{mean_spec:<12.4f}{mean_f1w:<12.4f}"
                f"{marker}"
            )

    print("-" * 75)

    # Parse best config key, e.g. "k=1000_RF"
    best_k_str, best_model_key = best_config_key.split("_", 1)
    best_k = int(best_k_str.split("=")[1])
    best_model_label = "Logistic Regression" if best_model_key == "LR" else "Random Forest"

    print(f"\nSelected: {best_model_label} with k={best_k}  (CV AUC = {best_cv_auc:.4f})")

    # Comparison vs baseline
    delta = best_cv_auc - BASELINE_TEST_AUC
    direction = "↑" if delta >= 0 else "↓"
    print(f"vs. baseline test AUC {BASELINE_TEST_AUC}  →  {direction} {abs(delta):.4f}")

    # ------------------------------------------------------------------
    # 5. Threshold from training out-of-fold predictions
    # ------------------------------------------------------------------
    print("\n[4/5] Deriving threshold from training OOF predictions (Youden's J)...")
    oof_probs = results[best_k][best_model_key]["oof_probs"]
    optimal_threshold = find_optimal_threshold(y_train, oof_probs)
    print(f"  OOF optimal threshold: {optimal_threshold:.4f}")

    # ------------------------------------------------------------------
    # 6. Fit on full training set → single-pass test evaluation
    # ------------------------------------------------------------------
    print(f"\n[5/5] Fitting {best_model_label} (k={best_k}) on full training set...")

    # Preprocess full training set
    full_preprocessor = GenotypePreprocessor(encoding="ordinal")
    full_preprocessor.fit(X_train_df)
    X_train_proc = full_preprocessor.transform(X_train_df)
    X_test_proc  = full_preprocessor.transform(X_test_df)

    # Shift to non-negative
    X_train_nn = _shift_to_nonneg(X_train_proc)
    X_test_nn  = _shift_to_nonneg(X_test_proc)

    # Fit selector on full training set
    actual_k_final = min(best_k, X_train_nn.shape[1])
    final_selector = SelectKBest(chi2, k=actual_k_final)
    final_selector.fit(X_train_nn, y_train)
    X_train_sel = final_selector.transform(X_train_nn)
    X_test_sel  = final_selector.transform(X_test_nn)

    print(f"  Features after chi-square selection: {X_train_sel.shape[1]}")

    # Train final model
    if best_model_key == "LR":
        final_model = _build_lr(RANDOM_STATE)
    else:
        final_model = _build_rf(RANDOM_STATE)

    final_model.fit(X_train_sel, y_train)
    test_probs = final_model.predict_proba(X_test_sel)[:, 1]

    # Evaluate at default 0.5 and validation-derived threshold
    test_metrics_05  = compute_comprehensive_metrics(y_test, test_probs, threshold=0.5)
    test_metrics_vt  = compute_comprehensive_metrics(y_test, test_probs, threshold=optimal_threshold)
    test_metrics_vt["optimal_threshold"]  = round(optimal_threshold, 4)
    test_metrics_vt["threshold_source"]   = "training_oof_youden_j"

    print("\n" + "=" * 75)
    print("FINAL TEST-SET EVALUATION (EVALUATED ONCE — LOCKED TEST PARTITION)")
    print("=" * 75)
    print(f"Model: {best_model_label}  |  k={best_k}  |  Test samples: {len(y_test)}")
    print(f"\nTest ROC-AUC (raw probabilities, unthresholded): {test_metrics_05['roc_auc']:.4f}")

    print(f"\nMetrics at default threshold (0.5000):")
    print(
        f"  Accuracy: {test_metrics_05['accuracy']:.4f}  "
        f"Sensitivity: {test_metrics_05['recall_sensitivity']:.4f}  "
        f"Specificity: {test_metrics_05['specificity']:.4f}  "
        f"F1-W: {test_metrics_05['f1_weighted']:.4f}"
    )
    print(f"\nMetrics at validation-derived threshold ({optimal_threshold:.4f}):")
    print(
        f"  Accuracy: {test_metrics_vt['accuracy']:.4f}  "
        f"Sensitivity: {test_metrics_vt['recall_sensitivity']:.4f}  "
        f"Specificity: {test_metrics_vt['specificity']:.4f}  "
        f"F1-W: {test_metrics_vt['f1_weighted']:.4f}"
    )
    print("=" * 75)

    # ------------------------------------------------------------------
    # 7. Save report — does NOT overwrite model_benchmark_comparison.json
    # ------------------------------------------------------------------
    report = {
        "experiment_metadata": {
            "script": "ml/feature_selection_experiment.py",
            "description": "Chi-square SNP feature selection experiment",
            "dataset_filename": Path(DATASET_PATH).name,
            "total_samples": n_samples,
            "raw_snp_features": n_raw,
            "random_state": RANDOM_STATE,
            "outer_cv_splits": 5,
            "k_values_tested": K_VALUES,
            "models_tested": ["Logistic Regression", "Random Forest"],
            "selection_metric": "mean_outer_fold_roc_auc",
            "threshold_method": "training_oof_youden_j",
            "chi2_nonneg_shift": "ordinal values shifted by +1 before chi2 (maps -1->0, 0->1, 1->2, 2->3)",
            "baseline_reference": {
                "model": "Random Forest (no feature selection)",
                "test_roc_auc": BASELINE_TEST_AUC,
                "source": "reports/model_benchmark_comparison.json",
            },
        },
        "cross_validation_summaries": cv_summaries,
        "selected_configuration": {
            "model": best_model_label,
            "k_snps_selected": best_k,
            "actual_k_used": actual_k_final,
            "cv_mean_roc_auc": round(best_cv_auc, 4),
            "validation_derived_threshold": round(optimal_threshold, 4),
            "threshold_source": "training_oof_youden_j",
        },
        "final_test_evaluation": {
            "test_sample_count": len(y_test),
            "test_class_distribution": {
                "Control (0)": int(np.sum(y_test == 0)),
                "Case (1)": int(np.sum(y_test == 1)),
            },
            "metrics_at_0.5": test_metrics_05,
            "metrics_at_val_threshold": test_metrics_vt,
            "delta_test_auc_vs_baseline": round(
                test_metrics_05["roc_auc"] - BASELINE_TEST_AUC, 4
            ),
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nReport saved to: {REPORT_PATH}")
    print("\nDone. The locked test partition was evaluated exactly once.")
    return report


if __name__ == "__main__":
    run_experiment()
