
"""
Predictor inference module.

Validates uploaded genetic data against the fitted feature schema,
transforms inputs using the fitted training pipeline, and returns
dataset-category predictions with research limitations.
"""

from typing import Dict, List, Any, Optional, Tuple
import json

import numpy as np
import pandas as pd

from config import (
    GA_MODEL_PATH,
    BASELINE_MODEL_PATH,
    PREPROCESSOR_PATH,
    FEATURE_SCHEMA_PATH,
    LEAKAGE_COLUMNS,
)
from ml.preprocessing import GenotypePreprocessor


class PredictionEngine:
    def __init__(self, model_type: str = "ga_optimized"):
        self.model_type = model_type
        self.model: Optional[Any] = None
        self.preprocessor: Optional[GenotypePreprocessor] = None
        self.schema: Optional[Dict[str, Any]] = None
        self.load_artifacts()

    def artifacts_available(self) -> bool:
        """Check whether the required model artifacts exist."""
        target_model = (
            GA_MODEL_PATH
            if self.model_type == "ga_optimized"
            else BASELINE_MODEL_PATH
        )
        return (
            target_model.is_file()
            and PREPROCESSOR_PATH.is_file()
            and FEATURE_SCHEMA_PATH.is_file()
        )

    def load_artifacts(self) -> bool:
        """Load the trained model, preprocessor, and feature schema."""
        if not self.artifacts_available():
            return False

        try:
            import tensorflow as tf

            target_model = (
                GA_MODEL_PATH
                if self.model_type == "ga_optimized"
                else BASELINE_MODEL_PATH
            )

            self.model = tf.keras.models.load_model(target_model)
            self.preprocessor = GenotypePreprocessor.load(PREPROCESSOR_PATH)

            with open(FEATURE_SCHEMA_PATH, "r", encoding="utf-8") as file:
                self.schema = json.load(file)

            return True

        except Exception as error:
            print(f"[PredictionEngine] Error loading artifacts: {error}")
            self.model = None
            self.preprocessor = None
            self.schema = None
            return False

    def validate_input_dataframe(
        self, df: pd.DataFrame
    ) -> Tuple[bool, str, List[str]]:
        """Validate the uploaded dataframe against the saved feature schema."""
        if self.schema is None:
            return (
                False,
                "Model feature schema is not loaded. Train the model first.",
                [],
            )

        if not isinstance(df, pd.DataFrame) or df.empty:
            return False, "The uploaded file contains no data rows.", []

        if not df.columns.is_unique:
            return False, "The uploaded file contains duplicate column names.", []

        expected_features = self.schema.get("feature_names_in", [])

        if not expected_features:
            return False, "The saved feature schema contains no model features.", []

        # The saved feature schema must not contain labels or known leakage columns.
        forbidden = {"target", *LEAKAGE_COLUMNS}
        forbidden_features = [
            feature for feature in expected_features if feature in forbidden
        ]

        if forbidden_features:
            return (
                False,
                "The saved feature schema contains a target or leakage column: "
                + ", ".join(forbidden_features),
                forbidden_features,
            )

        missing = [
            feature for feature in expected_features if feature not in df.columns
        ]

        if missing:
            return (
                False,
                f"Uploaded file is missing {len(missing)} required genetic "
                f"feature columns. Examples: {missing[:5]}",
                missing,
            )

        return True, "Feature schema validation successful.", []

    def predict_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate dataset-category predictions from genetic features."""
        if (
            not self.artifacts_available()
            or self.model is None
            or self.preprocessor is None
            or self.schema is None
        ):
            return {
                "status": "error",
                "message": (
                    "Model artifacts are unavailable. Check the trained model, "
                    "preprocessor, and feature schema."
                ),
            }

        valid, message, missing = self.validate_input_dataframe(df)

        if not valid:
            return {
                "status": "validation_error",
                "message": message,
                "missing_features": missing,
            }

        expected_features = self.schema["feature_names_in"]

        # Only columns explicitly listed as model features are used.
        # Extra columns such as target or rsid are not passed to the model.
        X_df = df.loc[:, expected_features].copy()

        try:
            X_transformed = self.preprocessor.transform(X_df)
            raw_outputs = np.asarray(
                self.model.predict(X_transformed, verbose=0)
            ).reshape(-1)

            if len(raw_outputs) != len(df):
                return {
                    "status": "error",
                    "message": "The model output count does not match the input rows.",
                }

            if not np.isfinite(raw_outputs).all():
                return {
                    "status": "error",
                    "message": "The model produced a non-finite score.",
                }

            # A sigmoid output is a model score; it is not necessarily
            # a calibrated probability of clinical risk.
            scores = np.clip(raw_outputs.astype(float), 0.0, 1.0)
            classes = (scores >= 0.5).astype(int)

            results = []

            for index, (score, predicted_class) in enumerate(
                zip(scores, classes), start=1
            ):
                predicted_class = int(predicted_class)

                category = (
                    "Hypertension-case Category (1)"
                    if predicted_class == 1
                    else "Control Category (0)"
                )

                results.append(
                    {
                        "sample_index": index,
                        "predicted_category": category,
                        "risk_class": predicted_class,
                        "model_score": round(float(score), 8),
                    }
                )

            return {
                "status": "success",
                "count": len(results),
                "predictions": results,
                "disclaimer": (
                    "Research notice: These predictions represent categories "
                    "defined by the dataset. The sigmoid output is a model score, "
                    "not a calibrated probability of developing hypertension, "
                    "medical certainty, or a diagnosis. The model's saved held-out "
                    "evaluation showed limited discrimination and does not support "
                    "clinical use."
                ),
            }

        except Exception as error:
            return {
                "status": "error",
                "message": f"Prediction failed during preprocessing or inference: {error}",
            }
