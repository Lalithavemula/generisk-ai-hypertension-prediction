
"""
Compare SMOTE with class-weight training.
Uses the same stratified test split for both methods.
Does not overwrite the existing project models or metrics.
"""

import json
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from config import DATASET_PATH, RANDOM_STATE, BASELINE_CONFIG
from ml.data_loader import DatasetLoader
from ml.preprocessing import GenotypePreprocessor, apply_training_smote
from ml.model_builder import build_dnn_model, set_seed
from ml.evaluate_model import compute_comprehensive_metrics


def main():
    loader = DatasetLoader(DATASET_PATH)
    summary = loader.load_and_inspect()

    if summary.get("status") != "loaded":
        raise RuntimeError(f"Dataset could not be loaded: {summary}")

    X_df, y_ser = loader.get_feature_matrix_and_target()
    y = y_ser.to_numpy(dtype=int)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Fit preprocessing on training data only.
    preprocessor = GenotypePreprocessor(encoding="ordinal")
    preprocessor.fit(X_train_df)

    X_train = preprocessor.transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)

    results = {}

    for method in ("smote", "class_weights"):
        print(f"\nTraining method: {method}")

        tf.keras.backend.clear_session()
        set_seed(RANDOM_STATE)

        model = build_dnn_model(
            input_dim=X_train.shape[1],
            hidden_layers=BASELINE_CONFIG["hidden_layers"],
            dropout_rate=BASELINE_CONFIG["dropout_rate"],
            learning_rate=BASELINE_CONFIG["learning_rate"],
            activation=BASELINE_CONFIG["activation"],
            optimizer_name=BASELINE_CONFIG["optimizer"],
        )

        fit_args = {}

        if method == "smote":
            X_fit, y_fit = apply_training_smote(
                X_train, y_train, random_state=RANDOM_STATE
            )
        else:
            X_fit, y_fit = X_train, y_train

            classes = np.unique(y_train)
            weights = compute_class_weight(
                class_weight="balanced",
                classes=classes,
                y=y_train,
            )
            fit_args["class_weight"] = {
                int(label): float(weight)
                for label, weight in zip(classes, weights)
            }

        model.fit(
            X_fit,
            y_fit,
            epochs=BASELINE_CONFIG["epochs"],
            batch_size=BASELINE_CONFIG["batch_size"],
            verbose=0,
            **fit_args,
        )

        probabilities = model.predict(X_test, verbose=0).ravel()
        metrics = compute_comprehensive_metrics(y_test, probabilities)
        results[method] = metrics

        print(f"Accuracy:    {metrics['accuracy']}")
        print(f"ROC-AUC:     {metrics['roc_auc']}")
        print(f"Weighted F1: {metrics['f1_weighted']}")
        print(f"Sensitivity: {metrics['recall_sensitivity']}")
        print(f"Specificity: {metrics['specificity']}")

        del model
        tf.keras.backend.clear_session()

    # Save to a separate report file, not the existing evaluation_metrics.json.
    output_path = DATASET_PATH.parent.parent / "reports" / "sampling_comparison.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"\nComparison saved to: {output_path}")
    print("The existing model files and evaluation metrics were not overwritten.")


if __name__ == "__main__":
    main()
