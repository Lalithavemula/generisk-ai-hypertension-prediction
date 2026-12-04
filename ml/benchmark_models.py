"""
ml/benchmark_models.py

Standalone Benchmark Script:
Compares Logistic Regression, Random Forest, and Baseline DNN.
Evaluates using a leakage-free nested validation procedure:
1. Stratified 80/20 train/test split (locked test partition).
2. Stratified 5-fold cross-validation on training data with identical outer folds.
3. Within each outer fold:
   - Preprocessing (GenotypePreprocessor) fitted strictly on the outer training fold.
   - An inner validation split of the outer training fold is used for DNN Early Stopping.
   - The outer validation fold is purely held-out for honest performance estimation.
4. Model selection based on mean outer-fold ROC-AUC.
5. Threshold selected from training-only out-of-fold validation predictions.
6. The winning model is fitted on full training data and evaluated once on the locked test set.
7. Results saved to reports/model_benchmark_comparison.json.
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
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from config import (
    DATASET_PATH,
    REPORTS_DIR,
    RANDOM_STATE,
    BASELINE_CONFIG,
)
from ml.data_loader import DatasetLoader
from ml.preprocessing import GenotypePreprocessor, apply_training_smote
from ml.model_builder import build_dnn_model, set_seed
from ml.evaluate_model import (
    compute_comprehensive_metrics,
    compute_cross_validation_summary,
    find_optimal_threshold,
)

BENCHMARK_REPORT_PATH = REPORTS_DIR / "model_benchmark_comparison.json"


def run_benchmark():
    print("=" * 75)
    print("GENERISK AI — MODEL BENCHMARK PIPELINE")
    print("Comparing: Logistic Regression, Random Forest, and Baseline DNN")
    print("=" * 75)

    # -------------------------------------------------------------------------
    # 1. Dataset Loading and Schema Validation
    # -------------------------------------------------------------------------
    print("\n[1/5] Loading dataset and enforcing leakage exclusions...")
    loader = DatasetLoader(DATASET_PATH)
    summary = loader.load_and_inspect()

    X_df, y_series = loader.get_feature_matrix_and_target()
    y = y_series.astype(int).to_numpy()

    # Double check explicit exclusions
    for forbidden in ("rsid", "target", "rs699"):
        assert forbidden not in {str(c).lower() for c in X_df.columns}, (
            f"Leakage check failed: {forbidden} present in predictors"
        )

    n_samples, n_raw_features = X_df.shape
    print(f"  Samples: {n_samples}, Predictor columns: {n_raw_features}")
    print(f"  Target distribution: 0={int(np.sum(y == 0))}, 1={int(np.sum(y == 1))}")

    # -------------------------------------------------------------------------
    # 2. Stratified 80/20 Train/Test Split (Locked Test Partition)
    # -------------------------------------------------------------------------
    print("\n[2/5] Partitioning held-out test split (test_size=0.20, locked)...")
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"  Training samples: {len(y_train)}, Locked test samples: {len(y_test)}")

    # -------------------------------------------------------------------------
    # 3. Stratified 5-Fold Cross-Validation on Training Partition
    # -------------------------------------------------------------------------
    print("\n[3/5] Running Stratified 5-Fold Cross-Validation on Training Data...")
    cv_splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models_cv_results = {
        "Logistic Regression": {"fold_metrics": [], "oof_probs": np.zeros(len(y_train), dtype=float)},
        "Random Forest": {"fold_metrics": [], "oof_probs": np.zeros(len(y_train), dtype=float)},
        "Baseline DNN": {"fold_metrics": [], "oof_probs": np.zeros(len(y_train), dtype=float)},
    }

    t0_cv = time.time()

    for fold, (train_idx, val_idx) in enumerate(cv_splitter.split(X_train_df, y_train), start=1):
        print(f"\n--- Outer Fold {fold}/5 (Train: {len(train_idx)}, Val: {len(val_idx)}) ---")
        X_fold_train_raw = X_train_df.iloc[train_idx]
        X_fold_val_raw = X_train_df.iloc[val_idx]
        y_fold_train = y_train[train_idx]
        y_fold_val = y_train[val_idx]

        # Fit preprocessor strictly on outer training fold
        fold_preprocessor = GenotypePreprocessor(encoding="ordinal")
        fold_preprocessor.fit(X_fold_train_raw)
        X_fold_train = fold_preprocessor.transform(X_fold_train_raw)
        X_fold_val = fold_preprocessor.transform(X_fold_val_raw)

        # ---------------------------------------------------------------------
        # Model A: Logistic Regression (L2, SAGA, balanced class weights)
        # ---------------------------------------------------------------------
        lr_model = LogisticRegression(
            penalty="l2",
            C=0.01,
            solver="saga",
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE + fold,
            n_jobs=-1,
        )
        lr_model.fit(X_fold_train, y_fold_train)
        lr_val_probs = lr_model.predict_proba(X_fold_val)[:, 1]
        models_cv_results["Logistic Regression"]["oof_probs"][val_idx] = lr_val_probs
        lr_m = compute_comprehensive_metrics(y_fold_val, lr_val_probs)
        models_cv_results["Logistic Regression"]["fold_metrics"].append(lr_m)
        print(f"  [LR]   AUC: {lr_m['roc_auc']:.4f} | Acc: {lr_m['accuracy']:.4f} | F1-W: {lr_m['f1_weighted']:.4f}")

        # ---------------------------------------------------------------------
        # Model B: Random Forest (Balanced, bounded depth to prevent overfitting)
        # ---------------------------------------------------------------------
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE + fold,
            n_jobs=-1,
        )
        rf_model.fit(X_fold_train, y_fold_train)
        rf_val_probs = rf_model.predict_proba(X_fold_val)[:, 1]
        models_cv_results["Random Forest"]["oof_probs"][val_idx] = rf_val_probs
        rf_m = compute_comprehensive_metrics(y_fold_val, rf_val_probs)
        models_cv_results["Random Forest"]["fold_metrics"].append(rf_m)
        print(f"  [RF]   AUC: {rf_m['roc_auc']:.4f} | Acc: {rf_m['accuracy']:.4f} | F1-W: {rf_m['f1_weighted']:.4f}")

        # ---------------------------------------------------------------------
        # Model C: Baseline DNN
        # Split inner train into inner-train and inner-val for honest Early Stopping.
        # Outer fold validation is NEVER used for early stopping.
        # ---------------------------------------------------------------------
        X_dnn_inner_train, X_dnn_inner_val, y_dnn_inner_train, y_dnn_inner_val = train_test_split(
            X_fold_train,
            y_fold_train,
            test_size=0.15,
            stratify=y_fold_train,
            random_state=RANDOM_STATE + fold,
        )

        # Apply SMOTE only to inner training subset
        X_dnn_res, y_dnn_res = apply_training_smote(
            X_dnn_inner_train,
            y_dnn_inner_train,
            random_state=RANDOM_STATE + fold,
        )

        set_seed(RANDOM_STATE + fold)
        dnn_model = build_dnn_model(
            input_dim=X_fold_train.shape[1],
            hidden_layers=BASELINE_CONFIG["hidden_layers"],
            dropout_rate=BASELINE_CONFIG["dropout_rate"],
            learning_rate=BASELINE_CONFIG["learning_rate"],
            activation=BASELINE_CONFIG["activation"],
            optimizer_name=BASELINE_CONFIG["optimizer"],
        )

        dnn_model.fit(
            X_dnn_res,
            y_dnn_res,
            validation_data=(X_dnn_inner_val, y_dnn_inner_val),
            epochs=BASELINE_CONFIG["epochs"],
            batch_size=BASELINE_CONFIG["batch_size"],
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=5,
                    restore_best_weights=True,
                )
            ],
            verbose=0,
        )

        dnn_val_probs = dnn_model.predict(X_fold_val, verbose=0).ravel()
        models_cv_results["Baseline DNN"]["oof_probs"][val_idx] = dnn_val_probs
        dnn_m = compute_comprehensive_metrics(y_fold_val, dnn_val_probs)
        models_cv_results["Baseline DNN"]["fold_metrics"].append(dnn_m)
        print(f"  [DNN]  AUC: {dnn_m['roc_auc']:.4f} | Acc: {dnn_m['accuracy']:.4f} | F1-W: {dnn_m['f1_weighted']:.4f}")

        del dnn_model
        tf.keras.backend.clear_session()

    cv_elapsed = round(time.time() - t0_cv, 2)
    print(f"\nCV Completed in {cv_elapsed} seconds.")

    # -------------------------------------------------------------------------
    # 4. Cross-Validation Summary & Model Selection (Training Only)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("CROSS-VALIDATION SUMMARY (TRAINING DATA ONLY)")
    print("=" * 75)
    header = f"{'Model':<24} {'Mean AUC ± Std':<18} {'Mean Acc':<10} {'Mean F1-W':<10} {'Mean Sens':<10} {'Mean Spec':<10}"
    print(header)
    print("-" * 75)

    cv_summaries = {}
    best_model_name = None
    best_cv_auc = -1.0

    for name, data in models_cv_results.items():
        summary_dict = compute_cross_validation_summary(data["fold_metrics"])
        cv_summaries[name] = summary_dict
        mean_auc = summary_dict["roc_auc"]["mean"]
        std_auc = summary_dict["roc_auc"]["std"]
        mean_acc = summary_dict["accuracy"]["mean"]
        mean_f1w = summary_dict["f1_weighted"]["mean"]
        mean_sens = summary_dict["recall_sensitivity"]["mean"]
        mean_spec = summary_dict["specificity"]["mean"]

        print(
            f"{name:<24} {mean_auc:.4f} ± {std_auc:.4f}    "
            f"{mean_acc:<10.4f} {mean_f1w:<10.4f} {mean_sens:<10.4f} {mean_spec:<10.4f}"
        )

        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_model_name = name

    print("-" * 75)
    print(f"Selected Model based on Cross-Validation ROC-AUC: '{best_model_name}' (AUC = {best_cv_auc:.4f})")

    # -------------------------------------------------------------------------
    # 5. Threshold Selection from Training Out-of-Fold Predictions
    # -------------------------------------------------------------------------
    print("\n[4/5] Deriving classification threshold using training out-of-fold predictions...")
    selected_oof_probs = models_cv_results[best_model_name]["oof_probs"]
    val_optimal_threshold = find_optimal_threshold(y_train, selected_oof_probs)
    print(f"  Training out-of-fold Youden's J optimal threshold: {val_optimal_threshold:.4f}")

    # -------------------------------------------------------------------------
    # 6. Fit Selected Model on Full Training Partition & Single-Pass Test Eval
    # -------------------------------------------------------------------------
    print(f"\n[5/5] Fitting selected model '{best_model_name}' on complete training set and evaluating on locked test set...")

    full_preprocessor = GenotypePreprocessor(encoding="ordinal")
    full_preprocessor.fit(X_train_df)
    X_train_proc = full_preprocessor.transform(X_train_df)
    X_test_proc = full_preprocessor.transform(X_test_df)

    if best_model_name == "Logistic Regression":
        final_model = LogisticRegression(
            penalty="l2",
            C=0.01,
            solver="saga",
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        final_model.fit(X_train_proc, y_train)
        test_probabilities = final_model.predict_proba(X_test_proc)[:, 1]

    elif best_model_name == "Random Forest":
        final_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        final_model.fit(X_train_proc, y_train)
        test_probabilities = final_model.predict_proba(X_test_proc)[:, 1]

    else:  # Baseline DNN
        # Carve a 15% inner validation holdout for early stopping from full training set
        X_inner_tr, X_inner_v, y_inner_tr, y_inner_v = train_test_split(
            X_train_proc,
            y_train,
            test_size=0.15,
            stratify=y_train,
            random_state=RANDOM_STATE,
        )
        X_tr_res, y_tr_res = apply_training_smote(
            X_inner_tr,
            y_inner_tr,
            random_state=RANDOM_STATE,
        )

        set_seed(RANDOM_STATE)
        final_model = build_dnn_model(
            input_dim=X_train_proc.shape[1],
            hidden_layers=BASELINE_CONFIG["hidden_layers"],
            dropout_rate=BASELINE_CONFIG["dropout_rate"],
            learning_rate=BASELINE_CONFIG["learning_rate"],
            activation=BASELINE_CONFIG["activation"],
            optimizer_name=BASELINE_CONFIG["optimizer"],
        )
        final_model.fit(
            X_tr_res,
            y_tr_res,
            validation_data=(X_inner_v, y_inner_v),
            epochs=BASELINE_CONFIG["epochs"],
            batch_size=BASELINE_CONFIG["batch_size"],
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=5,
                    restore_best_weights=True,
                )
            ],
            verbose=0,
        )
        test_probabilities = final_model.predict(X_test_proc, verbose=0).ravel()

    # Final test evaluation metrics
    test_metrics_05 = compute_comprehensive_metrics(y_test, test_probabilities, threshold=0.5)
    test_metrics_val_thr = compute_comprehensive_metrics(y_test, test_probabilities, threshold=val_optimal_threshold)
    test_metrics_val_thr["optimal_threshold"] = round(val_optimal_threshold, 4)
    test_metrics_val_thr["threshold_source"] = "training_oof_youden_j"

    print("\n" + "=" * 75)
    print("FINAL TEST-SET EVALUATION (EVALUATED ONCE)")
    print("=" * 75)
    print(f"Selected Model: {best_model_name}")
    print(f"Test ROC-AUC (Continuous / Unthresholded): {test_metrics_05['roc_auc']:.4f}")
    print("\nMetrics at Default Threshold (0.5000):")
    print(f"  Accuracy: {test_metrics_05['accuracy']:.4f} | Sensitivity: {test_metrics_05['recall_sensitivity']:.4f} | Specificity: {test_metrics_05['specificity']:.4f} | F1-W: {test_metrics_05['f1_weighted']:.4f}")
    print(f"\nMetrics at Validation-Derived Threshold ({val_optimal_threshold:.4f}):")
    print(f"  Accuracy: {test_metrics_val_thr['accuracy']:.4f} | Sensitivity: {test_metrics_val_thr['recall_sensitivity']:.4f} | Specificity: {test_metrics_val_thr['specificity']:.4f} | F1-W: {test_metrics_val_thr['f1_weighted']:.4f}")
    print("=" * 75)

    # -------------------------------------------------------------------------
    # 7. Save Consolidated Benchmark Report
    # -------------------------------------------------------------------------
    benchmark_report = {
        "benchmark_metadata": {
            "dataset_filename": Path(DATASET_PATH).name,
            "total_samples": n_samples,
            "features_raw": n_raw_features,
            "features_encoded": int(X_train_proc.shape[1]),
            "leakage_columns_excluded": ["rsid", "target", "rs699"],
            "random_state": RANDOM_STATE,
            "outer_splits": 5,
            "selection_metric": "mean_outer_fold_roc_auc",
            "threshold_selection_method": "training_oof_youden_j",
        },
        "model_configurations": {
            "Logistic Regression": {
                "penalty": "l2",
                "C": 0.01,
                "solver": "saga",
                "class_weight": "balanced",
                "max_iter": 1000,
            },
            "Random Forest": {
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_leaf": 5,
                "max_features": "sqrt",
                "class_weight": "balanced",
            },
            "Baseline DNN": {
                "hidden_layers": BASELINE_CONFIG["hidden_layers"],
                "dropout_rate": BASELINE_CONFIG["dropout_rate"],
                "learning_rate": BASELINE_CONFIG["learning_rate"],
                "activation": BASELINE_CONFIG["activation"],
                "optimizer": BASELINE_CONFIG["optimizer"],
                "early_stopping_patience": 5,
            },
        },
        "cross_validation_summaries": cv_summaries,
        "selected_model": {
            "model_name": best_model_name,
            "selection_cv_roc_auc": best_cv_auc,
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
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2, default=str)

    print(f"\nBenchmark report successfully saved to: {BENCHMARK_REPORT_PATH}")
    return benchmark_report


if __name__ == "__main__":
    run_benchmark()
