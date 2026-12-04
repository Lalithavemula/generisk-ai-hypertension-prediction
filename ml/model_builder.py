"""
Baseline Deep Neural Network (DNN) builder and trainer.
Follows the architecture principles outlined in Muflikhah et al. (Array 2026).
"""

from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

from config import RANDOM_STATE, BASELINE_CONFIG


def set_seed(seed: int = RANDOM_STATE):
    """Sets random seeds for reproducibility across Python, NumPy, and TensorFlow."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_dnn_model(
    input_dim: int,
    hidden_layers: List[int] = [64, 32],
    dropout_rate: float = 0.2,
    learning_rate: float = 0.001,
    activation: str = "relu",
    optimizer_name: str = "adam"
) -> models.Model:
    """
    Constructs a Deep Neural Network classifier for binary risk classification.
    Final layer uses sigmoid activation for binary risk probability.
    """
    model = models.Sequential()
    model.add(layers.Input(shape=(input_dim,)))

    for idx, units in enumerate(hidden_layers):
        model.add(layers.Dense(units, activation=activation, name=f"dense_{idx+1}"))
        model.add(layers.BatchNormalization(name=f"bn_{idx+1}"))
        if dropout_rate > 0.0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_{idx+1}"))

    # Output layer for binary classification (0: Normal, 1: Increased Risk)
    model.add(layers.Dense(1, activation="sigmoid", name="output_layer"))

    # Optimizer
    if optimizer_name.lower() == "adam":
        opt = optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name.lower() == "rmsprop":
        opt = optimizers.RMSprop(learning_rate=learning_rate)
    else:
        opt = optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=opt,
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")]
    )
    return model


def fit_dnn_model(
    model: models.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    callbacks_list: Optional[List[Any]] = None,
    class_weight: Optional[Dict[int, float]] = None,
    verbose: int = 0,
):
    """
    Fit a compiled DNN classifier with optional validation data, callbacks,
    and per-class loss weighting.
    """
    fit_kwargs: Dict[str, Any] = {
        "epochs": epochs,
        "batch_size": batch_size,
        "verbose": verbose,
    }

    if validation_data is not None:
        fit_kwargs["validation_data"] = validation_data

    if callbacks_list:
        fit_kwargs["callbacks"] = callbacks_list

    if class_weight is not None:
        fit_kwargs["class_weight"] = {
            int(k): float(v) for k, v in class_weight.items()
        }

    return model.fit(X_train, y_train, **fit_kwargs)


def build_early_stopping(
    monitor: str = "val_loss",
    patience: int = 5,
    restore_best_weights: bool = True,
) -> callbacks.EarlyStopping:
    """
    Construct a Keras EarlyStopping callback with automatic mode selection:
    'max' for AUC/accuracy metrics, 'min' for loss metrics.
    """
    normalized = str(monitor).strip()
    mode = "max" if ("auc" in normalized.lower() or "acc" in normalized.lower()) else "min"
    return callbacks.EarlyStopping(
        monitor=normalized,
        mode=mode,
        patience=int(patience),
        restore_best_weights=restore_best_weights,
    )
