"""
Training and Evaluation Pipeline for Hypertension Genetic Risk Prediction.

Steps:
1. Stratified 80/20 train/test split.
2. Fit deployment preprocessing on training data only.
3. Baseline DNN with leakage-safe cross-validation.
4. GA hyperparameter optimization with fold-specific preprocessing.
5. Evaluate the GA-selected architecture with cross-validation.
6. Evaluate final models on the untouched test partition.
7. Save models and evaluation metrics.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Optional

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tensorflow as tf

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report

from config import (
    DATASET_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    BASELINE_MODEL_PATH,
    GA_MODEL_PATH,
    PREPROCESSOR_PATH,
    FEATURE_SCHEMA_PATH,
    EVALUATION_METRICS_PATH,
    GA_SEARCH_HISTORY_PATH,
    RANDOM_STATE,
    BASELINE_CONFIG,
    IMBALANCE_STRATEGY,
    SUPPORTED_IMBALANCE_STRATEGIES,
    FEATURE_SELECTION_METHOD,
    FEATURE_SELECTION_K,
    SUPPORTED_FEATURE_SELECTION_METHODS,
    HARMONIZE_TRAINING,
    FINAL_EPOCH_SAFETY_FACTOR,
    MIN_FINAL_EPOCHS,
)

from ml.data_loader import DatasetLoader
from ml.preprocessing import (
    GenotypePreprocessor,
    apply_imbalance_strategy,
    apply_training_smote,
)
from ml.feature_selector import (
    compute_jaccard_stability,
    prepare_fold_features,
)
from ml.model_builder import build_dnn_model, build_early_stopping, fit_dnn_model, set_seed
from ml.evaluate_model import (
    compute_comprehensive_metrics,
    compute_cross_validation_summary,
    compute_cv_optimal_epochs,
    compute_optimal_threshold_metrics,
    extract_best_epoch,
    find_optimal_threshold,
)
from ml.genetic_algorithm import GeneticAlgorithmOptimizer


def add_f1_summary_metrics(metrics, cls_report=None):
    """Add clearly named positive-class, weighted, and macro F1 metrics."""
    result = dict(metrics)

    result["f1_positive_class"] = result.get(
        "f1_positive_class",
        result.get("f1_score"),
    )

    if cls_report is not None:
        result["f1_weighted"] = round(
            float(cls_report["weighted avg"]["f1-score"]), 4
        )
        result["f1_macro"] = round(
            float(cls_report["macro avg"]["f1-score"]), 4
        )

    return result


def make_classification_report(y_true, probabilities):
    """Create a classification report using a fixed 0.5 threshold."""
    predictions = (probabilities >= 0.5).astype(int)

    return classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["Control (0)", "Case (1)"],
        output_dict=True,
        zero_division=0,
    )


def evaluate_holdout_predictions(
    y_test,
    test_probabilities,
    y_val_ref,
    val_probabilities,
    threshold_source: str,
):
    """Evaluate untouched holdout predictions at 0.50, validation-derived, and diagnostic thresholds."""
    overall_metrics = compute_comprehensive_metrics(y_test, test_probabilities)
    cls_report = make_classification_report(y_test, test_probabilities)
    overall_metrics = add_f1_summary_metrics(overall_metrics, cls_report)

    val_threshold = find_optimal_threshold(y_val_ref, val_probabilities)
    val_thr_metrics = compute_comprehensive_metrics(
        y_test,
        test_probabilities,
        threshold=val_threshold,
    )
    val_thr_metrics["optimal_threshold"] = round(val_threshold, 4)
    val_thr_metrics["threshold_source"] = threshold_source

    legacy_posthoc = compute_optimal_threshold_metrics(y_test, test_probabilities)
    legacy_posthoc["threshold_source"] = "legacy_test_youden_j_posthoc_invalid"

    return overall_metrics, val_thr_metrics, legacy_posthoc, cls_report


def run_stratified_cv(
    X_train_df,
    y_train,
    cv_splitter,
    model_config,
    max_epochs: int,
    label_prefix: str,
    imbalance_strategy: str,
    feature_selection_method: str,
    feature_selection_k: Optional[int],
    safety_factor: float = FINAL_EPOCH_SAFETY_FACTOR,
    min_epochs: int = MIN_FINAL_EPOCHS,
    early_stopping_monitor: str = "val_loss",
    early_stopping_patience: int = 5,
    encoding: str = "ordinal",
):
    """
    Execute leakage-safe stratified cross-validation with fold-specific
    preprocessing, feature selection, and imbalance handling.

    Returns CV summary, out-of-fold probabilities, selected feature lists,
    and CV-median optimal epoch selection.
    """
    fold_metrics = []
    fold_best_epochs = []
    fold_selected_features = []
    oof_probabilities = np.zeros(len(y_train), dtype=float)

    n_splits = cv_splitter.get_n_splits()

    for fold, (train_idx, val_idx) in enumerate(
        cv_splitter.split(X_train_df, y_train),
        start=1,
    ):
        print(f"\n{label_prefix} fold {fold}/{n_splits}")

        X_fold_train_raw = X_train_df.iloc[train_idx]
        X_fold_val_raw = X_train_df.iloc[val_idx]

        y_fold_train = y_train[train_idx]
        y_fold_val = y_train[val_idx]

        X_fold_train, X_fold_val, _, fold_selector = prepare_fold_features(
            X_train_raw=X_fold_train_raw,
            y_train_fold=y_fold_train,
            X_eval_raw=X_fold_val_raw,
            feature_selection_method=feature_selection_method,
            feature_selection_k=feature_selection_k,
            encoding=encoding,
            random_state=RANDOM_STATE + fold,
        )
        fold_selected_features.append(fold_selector.selected_columns_)

        X_fold_train_fit, y_fold_train_fit, fold_class_weights = apply_imbalance_strategy(
            X_fold_train,
            y_fold_train,
            strategy=imbalance_strategy,
            random_state=RANDOM_STATE + fold,
        )

        set_seed(RANDOM_STATE + fold)

        model = build_dnn_model(
            input_dim=X_fold_train.shape[1],
            hidden_layers=model_config["hidden_layers"],
            dropout_rate=model_config["dropout_rate"],
            learning_rate=model_config["learning_rate"],
            activation=model_config["activation"],
            optimizer_name=model_config["optimizer"],
        )

        early_stopping = build_early_stopping(
            monitor=early_stopping_monitor,
            patience=early_stopping_patience,
            restore_best_weights=True,
        )

        try:
            history = fit_dnn_model(
                model,
                X_fold_train_fit,
                y_fold_train_fit,
                validation_data=(X_fold_val, y_fold_val),
                epochs=max_epochs,
                batch_size=model_config["batch_size"],
                callbacks_list=[early_stopping],
                class_weight=fold_class_weights,
                verbose=0,
            )

            best_ep = extract_best_epoch(history, monitor=early_stopping_monitor)
            fold_best_epochs.append(best_ep)

            probabilities = model.predict(X_fold_val, verbose=0).ravel()
            oof_probabilities[val_idx] = probabilities

            metrics = compute_comprehensive_metrics(y_fold_val, probabilities)
            fold_metrics.append(metrics)

            print(
                f"Best Epoch: {best_ep}, "
                f"Accuracy: {metrics.get('accuracy')}, "
                f"Positive F1: {metrics.get('f1_positive_class')}, "
                f"ROC-AUC: {metrics.get('roc_auc')}"
            )
        finally:
            del model
            tf.keras.backend.clear_session()

    cv_summary = compute_cross_validation_summary(fold_metrics)
    epoch_selection = compute_cv_optimal_epochs(
        fold_best_epochs,
        safety_factor=safety_factor,
        min_epochs=min_epochs,
        default_epochs=max_epochs,
        source_metric=early_stopping_monitor,
    )

    return {
        "cv_summary": cv_summary,
        "epoch_selection": epoch_selection,
        "oof_probabilities": oof_probabilities,
        "fold_selected_features": fold_selected_features,
    }


def train_final_model(
    model_name: str,
    model_config,
    model_path: Path,
    X_train,
    y_train,
    X_test,
    y_test,
    imbalance_strategy: str,
    epochs: int,
    oof_probabilities=None,
    legacy_split=None,
):
    """
    Train and evaluate a final DNN model.

    When legacy_split is None (harmonized protocol):
    - Trains symmetrically on 100% of X_train for CV-derived epochs without
      premature early stopping or validation data starvation.
    - Selects decision threshold exclusively from out-of-fold CV probabilities.

    When legacy_split is provided (rollback path):
    - Preserves legacy early-stopping / validation split behavior.
    """
    print(f"\nTraining final {model_name}...")
    set_seed(RANDOM_STATE)

    if legacy_split is None:
        X_fit_raw, y_fit_raw = X_train, y_train
        val_data = None
        callbacks_list = None
        fit_epochs = int(epochs)
    elif legacy_split.get("use_early_stopping"):
        X_fit_raw = legacy_split["X_train_main"]
        y_fit_raw = legacy_split["y_train_main"]
        val_data = (legacy_split["X_val"], legacy_split["y_val"])
        callbacks_list = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=7,
                restore_best_weights=True,
            )
        ]
        fit_epochs = 50
    else:
        X_fit_raw, y_fit_raw = X_train, y_train
        val_data = None
        callbacks_list = None
        fit_epochs = int(epochs)

    X_fit, y_fit, class_weights = apply_imbalance_strategy(
        X_fit_raw,
        y_fit_raw,
        strategy=imbalance_strategy,
        random_state=RANDOM_STATE,
    )

    print(
        f"  {model_name} final train ({imbalance_strategy}): "
        f"{len(X_fit_raw)} original samples ({X_fit.shape[0]} fit rows), "
        f"epochs={fit_epochs}"
    )

    model = build_dnn_model(
        input_dim=X_train.shape[1],
        hidden_layers=model_config["hidden_layers"],
        dropout_rate=model_config["dropout_rate"],
        learning_rate=model_config["learning_rate"],
        activation=model_config["activation"],
        optimizer_name=model_config["optimizer"],
    )

    try:
        fit_dnn_model(
            model,
            X_fit,
            y_fit,
            validation_data=val_data,
            epochs=fit_epochs,
            batch_size=model_config["batch_size"],
            callbacks_list=callbacks_list,
            class_weight=class_weights,
            verbose=0,
        )

        model.save(model_path)
        print(f"{model_name} saved: {model_path}")

        test_probabilities = model.predict(X_test, verbose=0).ravel()

        if legacy_split is None and oof_probabilities is not None:
            y_val_ref = y_train
            val_probabilities = oof_probabilities
            threshold_source = "cv_oof_youden_j"
        else:
            X_val_ref = legacy_split["X_val"]
            y_val_ref = legacy_split["y_val"]
            val_probabilities = model.predict(X_val_ref, verbose=0).ravel()
            threshold_source = "validation_youden_j"

        overall_metrics, val_thr_metrics, legacy_posthoc, cls_report = evaluate_holdout_predictions(
            y_test=y_test,
            test_probabilities=test_probabilities,
            y_val_ref=y_val_ref,
            val_probabilities=val_probabilities,
            threshold_source=threshold_source,
        )

        protocol_info = {
            "harmonized": legacy_split is None,
            "training_samples": int(len(X_fit_raw)),
            "fit_rows": int(X_fit.shape[0]),
            "epochs": int(fit_epochs),
            "early_stopping_used": bool(callbacks_list),
            "threshold_source": threshold_source,
        }

        return (
            overall_metrics,
            val_thr_metrics,
            legacy_posthoc,
            cls_report,
            protocol_info,
        )
    finally:
        del model
        tf.keras.backend.clear_session()


def run_training_pipeline(
    imbalance_strategy: str = IMBALANCE_STRATEGY,
    feature_selection_method: str = FEATURE_SELECTION_METHOD,
    feature_selection_k: Optional[int] = FEATURE_SELECTION_K,
    harmonize_training: bool = HARMONIZE_TRAINING,
):
    imbalance_strategy = str(imbalance_strategy).lower().strip()
    if imbalance_strategy not in SUPPORTED_IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unsupported imbalance_strategy '{imbalance_strategy}'. "
            f"Must be one of {sorted(SUPPORTED_IMBALANCE_STRATEGIES)}."
        )

    feature_selection_method = str(feature_selection_method).lower().strip()
    if feature_selection_method not in SUPPORTED_FEATURE_SELECTION_METHODS:
        raise ValueError(
            f"Unsupported feature_selection_method '{feature_selection_method}'. "
            f"Must be one of {sorted(SUPPORTED_FEATURE_SELECTION_METHODS)}."
        )

    if feature_selection_k is not None:
        feature_selection_k = int(feature_selection_k)

    print("=" * 70)
    print("STEP 1: DATASET INGESTION AND VALIDATION")
    print("=" * 70)
    print(f"Configured imbalance handling strategy: {imbalance_strategy}")
    print(
        "Configured training-fold feature selection: "
        f"method={feature_selection_method}, top_k={feature_selection_k}"
    )

    loader = DatasetLoader(DATASET_PATH)
    summary = loader.load_and_inspect()

    print(f"Dataset: {summary['file_path']}")
    print(
        f"Rows: {summary['num_samples']}, "
        f"Columns: {summary['total_columns']}"
    )
    print(f"Identifier column: {summary['id_column']}")
    print(f"Target column: {summary['target_column']}")
    print(f"Target distribution: {summary['target_distribution']}")

    X_df, y_series = loader.get_feature_matrix_and_target()
    y_series = y_series.astype(int)

    predictor_names = {str(column).lower() for column in X_df.columns}

    for forbidden in ("rsid", "target", "rs699"):
        if forbidden in predictor_names:
            raise ValueError(
                f"Potential target leakage: '{forbidden}' is in predictors."
            )

    if not set(np.unique(y_series)).issubset({0, 1}):
        raise ValueError("Target must contain only binary labels 0 and 1.")

    if y_series.nunique() != 2:
        raise ValueError("Both target classes must be present.")

    print(f"Predictor shape: {X_df.shape}")

    # ---------------------------------------------------------
    # STEP 1A: Hold out the test set before model development.
    # ---------------------------------------------------------
    X_train_df, X_test_df, y_train_series, y_test_series = train_test_split(
        X_df,
        y_series,
        test_size=0.20,
        stratify=y_series,
        random_state=RANDOM_STATE,
    )

    y_train = y_train_series.to_numpy(dtype=int)
    y_test = y_test_series.to_numpy(dtype=int)

    print(f"Training samples: {len(X_train_df)}")
    print(f"Test samples: {len(X_test_df)}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Fit deployment preprocessing and feature selection on the training partition only.
    print("\nFitting deployment preprocessor and training feature selector...")

    X_train, X_test, preprocessor, deployment_selector = prepare_fold_features(
        X_train_raw=X_train_df,
        y_train_fold=y_train,
        X_eval_raw=X_test_df,
        feature_selection_method=feature_selection_method,
        feature_selection_k=feature_selection_k,
        encoding="ordinal",
        random_state=RANDOM_STATE,
    )

    preprocessor.save(PREPROCESSOR_PATH)

    print(f"Preprocessor saved: {PREPROCESSOR_PATH}")
    print(f"Feature schema path: {FEATURE_SCHEMA_PATH}")
    print(
        f"Selected training features: {X_train.shape[1]} "
        f"(from {X_train_df.shape[1]} raw loci)"
    )
    print(f"Harmonized final training protocol enabled: {harmonize_training}")

    legacy_val_split = None
    if not harmonize_training:
        # Legacy rollback validation holdout for unharmonized GA early stopping and thresholding.
        X_train_main, X_val, y_train_main, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.10,
            stratify=y_train,
            random_state=RANDOM_STATE + 1,
        )
        legacy_val_split = {
            "X_train_main": X_train_main,
            "y_train_main": y_train_main,
            "X_val": X_val,
            "y_val": y_val,
        }

    cv_splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # =========================================================
    # STEP 2: BASELINE DNN CROSS-VALIDATION & FINAL TRAINING
    # =========================================================
    print("\n" + "=" * 70)
    print("STEP 2: BASELINE DNN CROSS-VALIDATION")
    print("=" * 70)

    baseline_start = time.time()
    baseline_cv_res = run_stratified_cv(
        X_train_df=X_train_df,
        y_train=y_train,
        cv_splitter=cv_splitter,
        model_config=BASELINE_CONFIG,
        max_epochs=BASELINE_CONFIG["epochs"],
        label_prefix="Baseline",
        imbalance_strategy=imbalance_strategy,
        feature_selection_method=feature_selection_method,
        feature_selection_k=feature_selection_k,
    )
    baseline_cv_summary = baseline_cv_res["cv_summary"]
    baseline_fold_selected_features = baseline_cv_res["fold_selected_features"]
    baseline_epoch_selection = baseline_cv_res["epoch_selection"]

    print("\nBaseline cross-validation summary:")
    print(json.dumps(baseline_cv_summary, indent=2))
    print(f"Baseline CV optimal epoch selection: {baseline_epoch_selection}")

    if harmonize_training:
        baseline_final_epochs = baseline_epoch_selection["selected_epochs"]
        baseline_legacy_split = None
    else:
        baseline_final_epochs = BASELINE_CONFIG["epochs"]
        baseline_legacy_split = {**legacy_val_split, "use_early_stopping": False}

    (
        baseline_test_metrics,
        baseline_test_metrics_val_thr,
        baseline_test_metrics_legacy_posthoc,
        baseline_report,
        baseline_protocol,
    ) = train_final_model(
        model_name="Baseline DNN",
        model_config=BASELINE_CONFIG,
        model_path=BASELINE_MODEL_PATH,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        imbalance_strategy=imbalance_strategy,
        epochs=baseline_final_epochs,
        oof_probabilities=baseline_cv_res["oof_probabilities"],
        legacy_split=baseline_legacy_split,
    )

    baseline_time = round(time.time() - baseline_start, 2)

    # =========================================================
    # STEP 3: GENETIC ALGORITHM OPTIMIZATION
    # =========================================================
    print("\n" + "=" * 70)
    print("STEP 3: GENETIC ALGORITHM OPTIMIZATION")
    print("=" * 70)

    ga_start = time.time()

    ga_config = {
        "population_size": 10,
        "generations": 6,
        "crossover_prob": 0.8,
        "mutation_prob": 0.25,
        "epochs_per_candidate": 15,
        "tournament_size": 3,
    }

    ga = GeneticAlgorithmOptimizer(
        config=ga_config,
        random_state=RANDOM_STATE,
        fitness_metric="roc_auc",   # threshold-independent; fairer for imbalanced classes
        imbalance_strategy=imbalance_strategy,
        feature_selection_method=feature_selection_method,
        feature_selection_k=feature_selection_k,
    )

    # Raw genotype data is passed so preprocessing is fitted per CV fold.
    ga_result = ga.run_optimization(
        X_train_df,
        y_train,
        verbose=True,
    )

    best_chromosome = ga_result["best_individual"]
    best_fitness = ga_result["best_fitness"]

    if best_chromosome is None:
        raise RuntimeError(
            "The genetic algorithm did not find a valid configuration."
        )

    print(f"Fitness metric: {ga_result['fitness_metric']}")
    print(f"Best fitness: {best_fitness:.4f}")
    print(f"Selected configuration: {best_chromosome}")

    # Save history using the format expected by the website.
    ga_history = []

    for record in ga_result["history"]:
        ga_history.append({
            "generation": record.get("generation"),
            "best_fitness": round(
                float(record.get("best_fitness", 0.0)), 4
            ),
            "mean_fitness": round(
                float(record.get("average_fitness", 0.0)), 4
            ),
            "min_fitness": None,
            "generation_time_sec": None,
            "fitness_metric": record.get(
                "fitness_metric",
                ga_result.get("fitness_metric", "roc_auc"),
            ),
        })

    GA_SEARCH_HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        GA_SEARCH_HISTORY_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "config": ga.config,
                "best_individual": best_chromosome,
                "best_fitness": round(float(best_fitness), 4),
                "fitness_metric": ga_result["fitness_metric"],
                "imbalance_strategy": imbalance_strategy,
                "feature_selection_method": feature_selection_method,
                "feature_selection_k": feature_selection_k,
                "history": ga_history,
            },
            file,
            indent=2,
        )

    # =========================================================
    # STEP 4: GA MODEL CROSS-VALIDATION
    # =========================================================
    print("\n" + "=" * 70)
    print("STEP 4: GA MODEL CROSS-VALIDATION")
    print("=" * 70)

    ga_cv_max_epochs = BASELINE_CONFIG["epochs"] if harmonize_training else 15
    ga_cv_res = run_stratified_cv(
        X_train_df=X_train_df,
        y_train=y_train,
        cv_splitter=cv_splitter,
        model_config=best_chromosome,
        max_epochs=ga_cv_max_epochs,
        label_prefix="GA evaluation",
        imbalance_strategy=imbalance_strategy,
        feature_selection_method=feature_selection_method,
        feature_selection_k=feature_selection_k,
    )
    ga_cv_summary = ga_cv_res["cv_summary"]
    ga_fold_selected_features = ga_cv_res["fold_selected_features"]
    ga_epoch_selection = ga_cv_res["epoch_selection"]

    print("\nGA cross-validation summary:")
    print(json.dumps(ga_cv_summary, indent=2))
    print(f"GA CV optimal epoch selection: {ga_epoch_selection}")

    # =========================================================
    # STEP 5: TRAIN FINAL GA MODEL AND TEST
    # =========================================================
    if harmonize_training:
        ga_final_epochs = ga_epoch_selection["selected_epochs"]
        ga_legacy_split = None
    else:
        ga_final_epochs = 50
        ga_legacy_split = {**legacy_val_split, "use_early_stopping": True}

    (
        ga_test_metrics,
        ga_test_metrics_val_thr,
        ga_test_metrics_legacy_posthoc,
        ga_report,
        ga_protocol,
    ) = train_final_model(
        model_name="GA-Optimized DNN",
        model_config=best_chromosome,
        model_path=GA_MODEL_PATH,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        imbalance_strategy=imbalance_strategy,
        epochs=ga_final_epochs,
        oof_probabilities=ga_cv_res["oof_probabilities"],
        legacy_split=ga_legacy_split,
    )

    ga_time = round(time.time() - ga_start, 2)

    print("\nGA test metrics (threshold=0.5):")
    print(json.dumps(ga_test_metrics, indent=2))

    print("\nBaseline test metrics (threshold=0.5):")
    print(json.dumps(baseline_test_metrics, indent=2))

    # =========================================================
    # STEP 6: LOGISTIC REGRESSION REFERENCE BASELINE
    # =========================================================
    print("\n" + "=" * 70)
    print("STEP 6: LOGISTIC REGRESSION REFERENCE BASELINE")
    print("=" * 70)

    lr_start = time.time()

    def _build_lr():
        return LogisticRegression(
            C=0.01,
            penalty="l2",
            solver="saga",
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    lr_model = _build_lr()
    lr_model.fit(X_train, y_train)
    lr_test_probabilities = lr_model.predict_proba(X_test)[:, 1]

    if harmonize_training:
        lr_oof_probabilities = np.zeros(len(y_train), dtype=float)
        for fold, (train_idx, val_idx) in enumerate(
            cv_splitter.split(X_train_df, y_train),
            start=1,
        ):
            X_lr_tr, X_lr_val, _, _ = prepare_fold_features(
                X_train_raw=X_train_df.iloc[train_idx],
                y_train_fold=y_train[train_idx],
                X_eval_raw=X_train_df.iloc[val_idx],
                feature_selection_method=feature_selection_method,
                feature_selection_k=feature_selection_k,
                encoding="ordinal",
                random_state=RANDOM_STATE + fold,
            )
            fold_lr = _build_lr()
            fold_lr.fit(X_lr_tr, y_train[train_idx])
            lr_oof_probabilities[val_idx] = fold_lr.predict_proba(X_lr_val)[:, 1]

        lr_y_val_ref = y_train
        lr_val_probabilities = lr_oof_probabilities
        lr_threshold_source = "cv_oof_youden_j"
    else:
        lr_y_val_ref = legacy_val_split["y_val"]
        lr_val_probabilities = lr_model.predict_proba(legacy_val_split["X_val"])[:, 1]
        lr_threshold_source = "validation_youden_j"

    lr_test_metrics, lr_test_metrics_val_thr, lr_test_metrics_legacy_posthoc, lr_report = evaluate_holdout_predictions(
        y_test=y_test,
        test_probabilities=lr_test_probabilities,
        y_val_ref=lr_y_val_ref,
        val_probabilities=lr_val_probabilities,
        threshold_source=lr_threshold_source,
    )

    lr_time = round(time.time() - lr_start, 2)

    print("\nLogistic Regression test metrics (threshold=0.5):")
    print(json.dumps(lr_test_metrics, indent=2))

    # =========================================================
    # Majority-class baseline: always predict Case (1)
    # =========================================================
    majority_probs = np.ones(len(y_test), dtype=float)
    majority_metrics = compute_comprehensive_metrics(y_test, majority_probs)

    # =========================================================
    # Print comparison table
    # =========================================================
    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON (test set)")
    print("=" * 70)
    headers = ["Model", "Acc", "ROC-AUC", "Sensitivity", "Specificity", "F1-W"]
    rows = [
        ["Majority-class", majority_metrics["accuracy"], majority_metrics["roc_auc"],
         majority_metrics["recall_sensitivity"], majority_metrics["specificity"],
         majority_metrics["f1_weighted"]],
        ["Logistic Reg.", lr_test_metrics["accuracy"], lr_test_metrics["roc_auc"],
         lr_test_metrics["recall_sensitivity"], lr_test_metrics["specificity"],
         lr_test_metrics["f1_weighted"]],
        ["Baseline DNN", baseline_test_metrics["accuracy"], baseline_test_metrics["roc_auc"],
         baseline_test_metrics["recall_sensitivity"], baseline_test_metrics["specificity"],
         baseline_test_metrics["f1_weighted"]],
        ["Baseline (val thr.)", baseline_test_metrics_val_thr["accuracy"], baseline_test_metrics_val_thr["roc_auc"],
         baseline_test_metrics_val_thr["recall_sensitivity"], baseline_test_metrics_val_thr["specificity"],
         baseline_test_metrics_val_thr["f1_weighted"]],
        ["GA-DNN (0.5 thr.)", ga_test_metrics["accuracy"], ga_test_metrics["roc_auc"],
         ga_test_metrics["recall_sensitivity"], ga_test_metrics["specificity"],
         ga_test_metrics["f1_weighted"]],
        ["GA-DNN (val thr.)", ga_test_metrics_val_thr["accuracy"], ga_test_metrics_val_thr["roc_auc"],
         ga_test_metrics_val_thr["recall_sensitivity"], ga_test_metrics_val_thr["specificity"],
         ga_test_metrics_val_thr["f1_weighted"]],
        ["GA-DNN (test posthoc)", ga_test_metrics_legacy_posthoc["accuracy"], ga_test_metrics_legacy_posthoc["roc_auc"],
         ga_test_metrics_legacy_posthoc["recall_sensitivity"], ga_test_metrics_legacy_posthoc["specificity"],
         ga_test_metrics_legacy_posthoc["f1_weighted"]],
    ]
    col_w = [20, 7, 8, 13, 13, 7]
    header_line = "".join(h.ljust(w) for h, w in zip(headers, col_w))
    print(header_line)
    print("-" * sum(col_w))
    for row in rows:
        print("".join(str(v).ljust(w) for v, w in zip(row, col_w)))
    print("=" * 70)

    # =========================================================
    # STEP 7: SAVE METRICS FOR THE WEBSITE
    # =========================================================
    baseline_selection_stability = compute_jaccard_stability(
        baseline_fold_selected_features
    )
    ga_selection_stability = compute_jaccard_stability(
        ga_fold_selected_features
    )

    evaluation_results = {
        "dataset_name": Path(DATASET_PATH).name,
        "random_state": RANDOM_STATE,
        "imbalance_strategy": imbalance_strategy,
        "harmonize_training": harmonize_training,
        "feature_selection": {
            "method": feature_selection_method,
            "top_k": feature_selection_k,
            "num_features_raw": int(X_train_df.shape[1]),
            "num_features_selected": int(X_train.shape[1]),
            "selected_columns": deployment_selector.selected_columns_,
            "cv_jaccard_stability": baseline_selection_stability,
            "ga_cv_jaccard_stability": ga_selection_stability,
        },
        "split_strategy": (
            "Stratified 80/20 train/test split; 5-fold stratified "
            "cross-validation on training data; fold-specific "
            "preprocessing, training-fold feature selection "
            f"({feature_selection_method}, top_k={feature_selection_k}), "
            f"and training-fold-only imbalance handling ({imbalance_strategy}). "
            "GA fitness metric: roc_auc (threshold-independent)."
        ),
        "sample_counts": {
            "total": int(len(y_series)),
            "train": int(len(y_train)),
            "test": int(len(y_test)),
            "features_in": int(X_train_df.shape[1]),
            "features_selected": int(X_train.shape[1]),
        },
        "majority_class_baseline": {
            "description": "Always predicts the majority class (Case=1).",
            "overall_metrics": majority_metrics,
        },
        "logistic_regression": {
            "config": {
                "C": 0.01,
                "penalty": "l2",
                "solver": "saga",
                "class_weight": "balanced",
            },
            "training_time_seconds": lr_time,
            "overall_metrics": lr_test_metrics,
            "optimal_threshold_metrics": lr_test_metrics_val_thr,
            "val_threshold_metrics": lr_test_metrics_val_thr,
            "legacy_posthoc_test_threshold_metrics": lr_test_metrics_legacy_posthoc,
            "classification_report": lr_report,
        },
        "baseline_dnn": {
            "config": BASELINE_CONFIG,
            "training_protocol": baseline_protocol,
            "cv_epoch_selection": baseline_epoch_selection,
            "training_time_seconds": baseline_time,
            "cv_summary": baseline_cv_summary,
            "overall_metrics": baseline_test_metrics,
            "optimal_threshold_metrics": baseline_test_metrics_val_thr,
            "val_threshold_metrics": baseline_test_metrics_val_thr,
            "legacy_posthoc_test_threshold_metrics": baseline_test_metrics_legacy_posthoc,
            "classification_report": baseline_report,
        },
        "ga_optimized_dnn": {
            "config": best_chromosome,
            "ga_config": ga_config,
            "fitness_metric": "roc_auc",
            "training_protocol": ga_protocol,
            "cv_epoch_selection": ga_epoch_selection,
            "training_time_seconds": ga_time,
            "cv_summary": ga_cv_summary,
            "overall_metrics": ga_test_metrics,
            "optimal_threshold_metrics": ga_test_metrics_val_thr,
            "val_threshold_metrics": ga_test_metrics_val_thr,
            "legacy_posthoc_test_threshold_metrics": ga_test_metrics_legacy_posthoc,
            "classification_report": ga_report,
        },
    }

    EVALUATION_METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        EVALUATION_METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(evaluation_results, file, indent=2)

    print(f"\nMetrics saved to: {EVALUATION_METRICS_PATH}")
    print("Training pipeline completed.")

    return evaluation_results


if __name__ == "__main__":
    run_training_pipeline()