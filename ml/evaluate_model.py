
"""
Comprehensive Model Evaluation Module.

Computes:
- Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, ROC-AUC
- Positive-class F1, weighted F1, and macro F1
- Confusion Matrix (TP, TN, FP, FN)
- ROC Curve coordinates (FPR, TPR) for frontend Chart.js rendering
- Stratified K-fold cross-validation metrics (means and standard deviations)
- Optimal-threshold metrics (Youden's J statistic)
"""

from typing import Dict, List, Any, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Compute comprehensive binary classification metrics.

    Class 1 is treated as the positive class (Case).
    The existing 'f1_score' key is retained for backward compatibility
    and represents the positive-class F1 score.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred_prob = np.asarray(y_pred_prob, dtype=float).ravel()

    if y_true.size == 0:
        raise ValueError("y_true must not be empty.")

    if y_true.size != y_pred_prob.size:
        raise ValueError(
            "y_true and y_pred_prob must have the same number of samples."
        )

    if not np.isfinite(y_pred_prob).all():
        raise ValueError("y_pred_prob contains NaN or infinite values.")

    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0 and 1.")

    y_pred = (y_pred_prob >= threshold).astype(int)

    # Confusion matrix:
    # [[TN, FP],
    #  [FN, TP]]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Standard classification metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # F1 metrics: class 1 is the positive class
    f1_positive = f1_score(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    f1_weighted = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    f1_macro = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    # ROC AUC and ROC curve
    try:
        auc = roc_auc_score(y_true, y_pred_prob)

        fpr, tpr, _ = roc_curve(y_true, y_pred_prob)

        # Limit ROC curve points to reduce JSON size
        if len(fpr) > 100:
            indices = np.linspace(
                0,
                len(fpr) - 1,
                100,
            ).astype(int)

            fpr = fpr[indices]
            tpr = tpr[indices]

        roc_data = [
            {
                "fpr": round(float(f), 4),
                "tpr": round(float(t), 4),
            }
            for f, t in zip(fpr, tpr)
        ]

    except ValueError:
        # AUC is undefined if y_true contains only one class.
        auc = 0.5
        roc_data = [
            {"fpr": 0.0, "tpr": 0.0},
            {"fpr": 1.0, "tpr": 1.0},
        ]

    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall_sensitivity": round(float(rec), 4),
        "specificity": round(float(spec), 4),

        # Backward-compatible key: positive-class F1
        "f1_score": round(float(f1_positive), 4),

        # Explicitly named F1 metrics
        "f1_positive_class": round(float(f1_positive), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "f1_macro": round(float(f1_macro), 4),

        "roc_auc": round(float(auc), 4),

        "confusion_matrix": {
            "true_positive": int(tp),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "matrix": [
                [int(tn), int(fp)],
                [int(fn), int(tp)],
            ],
        },

        "roc_curve": roc_data,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_prob: np.ndarray,
) -> float:
    """
    Find optimal probability threshold by maximising Youden's J statistic:
        J = Sensitivity + Specificity - 1  (equivalent to TPR - FPR)

    Must only be called with VALIDATION or OUT-OF-FOLD labels, never test labels.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred_prob = np.asarray(y_pred_prob, dtype=float).ravel()

    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))
    optimal_threshold = float(thresholds[best_idx])
    return float(max(0.01, min(0.99, optimal_threshold)))


def compute_optimal_threshold_metrics(
    y_true: np.ndarray,
    y_pred_prob: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute classification metrics at the optimal probability threshold.

    The optimal threshold is chosen by maximising Youden's J statistic:
        J = Sensitivity + Specificity - 1  (equivalent to TPR - FPR)

    This is preferable to a fixed 0.5 threshold for imbalanced datasets,
    because it accounts for the class distribution when setting the decision
    boundary.

    .. warning::
        **Post-hoc analysis only.**  The threshold is computed from the
        ``y_true`` labels supplied to *this* call.  If those labels are the
        test-set labels, the threshold has been fitted on the test set and
        cannot be used as a prospective deployment threshold — it would
        overestimate performance on genuinely unseen data.

        For a deployable threshold, fit on a held-out validation set (not the
        test set) and report the resulting test metrics separately.

    Returns the same metric keys as compute_comprehensive_metrics() with an
    additional 'optimal_threshold' key.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred_prob = np.asarray(y_pred_prob, dtype=float).ravel()

    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))
    optimal_threshold = float(thresholds[best_idx])

    # Clamp to a valid probability range.
    optimal_threshold = max(0.01, min(0.99, optimal_threshold))

    metrics = compute_comprehensive_metrics(
        y_true, y_pred_prob, threshold=optimal_threshold
    )
    metrics["optimal_threshold"] = round(optimal_threshold, 4)
    return metrics


def compute_cross_validation_summary(
    fold_metrics_list: List[Dict[str, float]],
) -> Dict[str, Any]:
    """
    Compute mean, standard deviation, and individual fold values
    for each available metric.

    Uses population standard deviation (ddof=0), preserving the
    behavior of the original implementation.
    """
    if not fold_metrics_list:
        return {}

    metric_keys = [
        "accuracy",
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1_score",
        "f1_positive_class",
        "f1_weighted",
        "f1_macro",
        "roc_auc",
    ]

    summary = {}

    for key in metric_keys:
        values = [
            float(fold[key])
            for fold in fold_metrics_list
            if key in fold
        ]

        if values:
            summary[key] = {
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values)), 4),
                "values": [
                    round(float(value), 4)
                    for value in values
                ],
            }

    return summary


def _find_best_finite_epoch(
    values: Any,
    maximize: bool = False,
) -> Optional[int]:
    """Return the 1-based index of the best finite metric entry, or None if unavailable."""
    if not values:
        return None

    finite_pairs = [
        (idx, float(val))
        for idx, val in enumerate(values)
        if val is not None and np.isfinite(val)
    ]
    if not finite_pairs:
        return None

    if maximize:
        best_idx = max(finite_pairs, key=lambda pair: (pair[1], -pair[0]))[0]
    else:
        best_idx = min(finite_pairs, key=lambda pair: (pair[1], pair[0]))[0]
    return int(best_idx) + 1


def extract_best_epoch(
    history: Any,
    monitor: str = "val_loss",
) -> Optional[int]:
    """
    Extract the 1-based epoch index corresponding to the optimal finite metric value
    from a Keras History object or history dictionary.

    For 'val_auc' (or accuracy metrics), selects the maximum finite value.
    If the requested monitor is missing or contains no finite values, safely falls
    back to minimum finite 'val_loss', then 'loss', then None.
    """
    history_dict = getattr(history, "history", history)
    if not isinstance(history_dict, dict):
        return None

    requested = str(monitor).strip()
    maximize = "auc" in requested.lower() or "acc" in requested.lower()

    best = _find_best_finite_epoch(history_dict.get(requested), maximize=maximize)
    if best is not None:
        return best

    for fallback_key in ("val_loss", "loss"):
        if fallback_key == requested:
            continue
        best = _find_best_finite_epoch(history_dict.get(fallback_key), maximize=False)
        if best is not None:
            return best

    return None


def compute_cv_optimal_epochs(
    fold_best_epochs: List[Optional[int]],
    safety_factor: float = 0.9,
    min_epochs: int = 5,
    default_epochs: int = 30,
    source_metric: str = "val_loss",
) -> Dict[str, Any]:
    """
    Determine final full-training epoch count strictly from CV validation metric
    optima without accessing holdout test data:
        selected_epochs = max(1, min_epochs, floor(safety_factor * median(fold_best_epochs)))
    """
    if not (0.0 < safety_factor <= 1.0):
        raise ValueError("safety_factor must be in (0.0, 1.0].")

    if min_epochs < 1:
        raise ValueError("min_epochs must be at least 1.")

    effective_min = max(1, int(min_epochs))
    valid = [int(ep) for ep in fold_best_epochs if ep is not None and int(ep) >= 1]
    if not valid:
        fallback = max(effective_min, int(default_epochs))
        return {
            "fold_best_epochs": [],
            "median_best_epoch": float(fallback),
            "safety_factor": float(safety_factor),
            "min_epochs": effective_min,
            "clamped_to_min_epochs": False,
            "selected_epochs": int(fallback),
            "source_metric": str(source_metric),
            "source": "default_fallback",
        }

    median_epoch = float(np.median(valid))
    raw_scaled = int(np.floor(safety_factor * median_epoch))
    selected_epochs = max(effective_min, raw_scaled)

    return {
        "fold_best_epochs": valid,
        "median_best_epoch": round(median_epoch, 2),
        "safety_factor": float(safety_factor),
        "min_epochs": effective_min,
        "clamped_to_min_epochs": bool(raw_scaled < effective_min),
        "selected_epochs": int(selected_epochs),
        "source_metric": str(source_metric),
        "source": f"cv_median_{source_metric}",
    }
