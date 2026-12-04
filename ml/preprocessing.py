"""
Genotype preprocessing pipeline.

Handles:
1. Canonical allele-pair normalisation (sorts 2-character genotypes so AG == GA).
2. Missing-value imputation using modes learned from training data only.
3. Constant-locus removal based on the training partition.
4. Ordinal or one-hot encoding of genotype categories.
5. Saving and loading the fitted preprocessor and feature schema.
6. Optional SMOTE resampling for training partitions only.

Important:
- Fit this preprocessor only on the relevant training partition.
- Do not fit it on validation or test data.
- Ordinal encoding is the default because one-hot encoding can produce
  a very large feature matrix for datasets with thousands of loci.
- Unseen genotypes are handled explicitly during transformation.
"""

from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Set

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from imblearn.over_sampling import SMOTE

from config import (
    RANDOM_STATE,
    PREPROCESSOR_PATH,
    FEATURE_SCHEMA_PATH,
    MISSING_VALUE_MARKERS,
    IMBALANCE_STRATEGY,
    SUPPORTED_IMBALANCE_STRATEGIES,
)


# ---------------------------------------------------------------------------
# Allele-pair normalisation
# ---------------------------------------------------------------------------

def normalize_allele_pair(raw: str) -> str:
    """Canonicalise a two-character genotype, e.g. GA -> AG."""
    raw = str(raw).strip().upper()

    if len(raw) == 2:
        return "".join(sorted(raw))

    return raw


# ---------------------------------------------------------------------------
# Missing-value markers
# ---------------------------------------------------------------------------

def _build_missing_set() -> Set[str]:
    """Return all recognized missing-value markers in uppercase."""
    return {
        str(marker).strip().upper()
        for marker in MISSING_VALUE_MARKERS
    } | {"NAN", "NONE", "NULL", ""}


def _normalise_series(series: pd.Series) -> pd.Series:
    """Normalize genotype strings while preserving missing markers."""
    missing_set = _build_missing_set()
    values = series.astype("string").str.strip().str.upper()

    def normalize_value(value: Any) -> str:
        if pd.isna(value):
            return ""

        value = str(value).strip().upper()

        if value in missing_set:
            return value

        return normalize_allele_pair(value)

    return values.map(normalize_value)


# ---------------------------------------------------------------------------
# GenotypePreprocessor
# ---------------------------------------------------------------------------

class GenotypePreprocessor(BaseEstimator, TransformerMixin):
    """
    Preprocess genotype data using training-fitted information.

    Parameters
    ----------
    min_unique:
        Minimum number of distinct observed non-missing genotypes required
        to retain a locus.

    encoding:
        "ordinal" maps categories to integer codes.
        "one_hot" expands each retained locus into one column per category.
    """

    def __init__(
        self,
        min_unique: int = 2,
        encoding: str = "ordinal",
    ):
        self.min_unique = min_unique
        self.encoding = encoding

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ) -> "GenotypePreprocessor":
        """Learn retained loci, genotype categories, and imputation modes."""
        if self.min_unique < 1:
            raise ValueError("min_unique must be at least 1.")

        if self.encoding not in {"ordinal", "one_hot"}:
            raise ValueError(
                "encoding must be either 'ordinal' or 'one_hot'."
            )

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        if X.columns.duplicated().any():
            duplicates = X.columns[X.columns.duplicated()].tolist()
            raise ValueError(
                f"Duplicate input columns found: {duplicates[:10]}"
            )

        self.feature_names_in_ = list(X.columns)
        self.locus_modes_: Dict[str, str] = {}
        self.categories_per_locus_: Dict[str, List[str]] = {}
        self.cat_to_idx_: Dict[str, Dict[str, int]] = {}
        self.retained_columns_: List[str] = []
        self.selected_columns_: Optional[List[str]] = None
        self.feature_selection_metadata_: Optional[Dict[str, Any]] = None
        self.feature_names_out_: List[str] = []
        self.n_dropped_constant_ = 0
        self.is_fitted_ = False

        retained: List[str] = []
        missing_set = _build_missing_set()

        for col in self.feature_names_in_:
            normalized = _normalise_series(X[col])
            valid = normalized[~normalized.isin(missing_set)]
            categories = sorted(valid.unique().tolist())

            # Drop loci with too few observed genotype categories.
            if len(categories) < self.min_unique:
                continue

            mode_value = valid.mode().iloc[0]

            retained.append(col)
            self.locus_modes_[col] = str(mode_value)
            self.categories_per_locus_[col] = categories
            self.cat_to_idx_[col] = {
                category: index
                for index, category in enumerate(categories)
            }

        self.retained_columns_ = retained
        self.n_dropped_constant_ = (
            len(self.feature_names_in_) - len(self.retained_columns_)
        )
        self.feature_names_out_ = self._build_output_feature_names(self.retained_columns_)

        self.is_fitted_ = True
        return self

    def _build_output_feature_names(self, active_columns: List[str]) -> List[str]:
        """Construct output feature names for the supplied list of retained/selected loci."""
        if self.encoding == "ordinal":
            return list(active_columns)
        return [
            f"{col}={category}"
            for col in active_columns
            for category in self.categories_per_locus_[col]
        ]

    def _get_active_columns(self) -> List[str]:
        """Return active post-selection columns, falling back to all retained columns."""
        selected = getattr(self, "selected_columns_", None)
        return list(selected) if selected is not None else list(self.retained_columns_)

    def apply_feature_selection(
        self,
        selected_columns: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "GenotypePreprocessor":
        """
        Restrict transform() output to training-selected loci while preserving raw
        input schema validation on feature_names_in_.
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "GenotypePreprocessor.fit() must be called before apply_feature_selection()."
            )

        retained_set = set(self.retained_columns_)
        unknown = [col for col in selected_columns if col not in retained_set]
        if unknown:
            raise ValueError(
                f"Selected columns are not in retained_columns_: {unknown[:10]}"
            )

        if len(selected_columns) == 0:
            raise ValueError("selected_columns must contain at least one column.")

        self.selected_columns_ = list(selected_columns)
        self.feature_selection_metadata_ = dict(metadata) if metadata is not None else None
        self.feature_names_out_ = self._build_output_feature_names(self.selected_columns_)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform data using fitted categories and training modes."""
        if not self.is_fitted_:
            raise RuntimeError(
                "GenotypePreprocessor.fit() must be called before transform()."
            )

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)

        missing_columns = [
            col for col in self.feature_names_in_
            if col not in X.columns
        ]

        if missing_columns:
            raise ValueError(
                "Input is missing expected columns: "
                f"{missing_columns[:10]}"
            )

        # Always use the original training feature order.
        X = X[self.feature_names_in_]
        n_rows = len(X)
        missing_set = _build_missing_set()
        active_columns = self._get_active_columns()

        if self.encoding == "ordinal":
            output = np.empty(
                (n_rows, len(active_columns)),
                dtype=np.float32,
            )

            for j, col in enumerate(active_columns):
                normalized = _normalise_series(X[col])
                mode = self.locus_modes_[col]
                categories = self.cat_to_idx_[col]
                encoded_values = []

                for value in normalized:
                    if value in missing_set:
                        value = mode

                    # Use -1 as a dedicated code for an unseen genotype.
                    # Do not confuse it with a known category.
                    if value not in categories:
                        encoded_values.append(-1)
                    else:
                        encoded_values.append(categories[value])

                output[:, j] = encoded_values

            return output

        # One-hot encoding.
        total_features = len(self.feature_names_out_)
        output = np.zeros(
            (n_rows, total_features),
            dtype=np.float32,
        )
        column_offset = 0

        for col in active_columns:
            normalized = _normalise_series(X[col])
            mode = self.locus_modes_[col]
            category_map = self.cat_to_idx_[col]
            category_count = len(category_map)

            for row_index, value in enumerate(normalized):
                if value in missing_set:
                    value = mode

                # Keep all zeros for a genotype not seen during fitting.
                if value not in category_map:
                    continue

                category_index = category_map[value]
                output[
                    row_index,
                    column_offset + category_index
                ] = 1.0

            column_offset += category_count

        return output

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output feature names in model input order."""
        if not self.is_fitted_:
            raise RuntimeError(
                "GenotypePreprocessor.fit() must be called first."
            )

        return np.asarray(self.feature_names_out_, dtype=object)

    def save(self, filepath: Optional[Any] = None) -> None:
        """Save the fitted preprocessor and its JSON feature schema."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted preprocessor.")

        path = (
            Path(filepath)
            if filepath is not None
            else Path(PREPROCESSOR_PATH)
        )
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self, path)

        schema_path = Path(FEATURE_SCHEMA_PATH)
        schema_path.parent.mkdir(parents=True, exist_ok=True)

        schema_data = {
            "feature_names_in": self.feature_names_in_,
            "feature_names_out": self.feature_names_out_,
            "retained_columns": self.retained_columns_,
            "selected_columns": getattr(self, "selected_columns_", None),
            "feature_selection": getattr(self, "feature_selection_metadata_", None),
            "num_features_in": len(self.feature_names_in_),
            "num_features_out": len(self.feature_names_out_),
            "n_dropped_constant": self.n_dropped_constant_,
            "encoding": self.encoding,
            "allele_normalisation": "canonical_sort",
            "locus_modes": self.locus_modes_,
            "categories_per_locus": self.categories_per_locus_,
        }

        with open(schema_path, "w", encoding="utf-8") as file:
            json.dump(schema_data, file, indent=2)

    @classmethod
    def load(
        cls,
        filepath: Optional[Any] = None,
    ) -> "GenotypePreprocessor":
        """Load a previously saved preprocessor."""
        path = (
            Path(filepath)
            if filepath is not None
            else Path(PREPROCESSOR_PATH)
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Preprocessor artifact not found at {path}"
            )

        preprocessor = joblib.load(path)

        if not isinstance(preprocessor, cls):
            raise TypeError(
                "The saved artifact is not a GenotypePreprocessor."
            )

        return preprocessor


# ---------------------------------------------------------------------------
# Class imbalance helpers (training only)
# ---------------------------------------------------------------------------

def compute_class_weights(y_train: np.ndarray) -> Dict[int, float]:
    """
    Compute balanced inverse-frequency class weights for training labels:
        w_c = n_samples / (n_classes * count_c)

    Preserves discrete genotype values without synthetic interpolation.
    """
    y_arr = np.asarray(y_train, dtype=int).ravel()

    if y_arr.size == 0:
        raise ValueError("y_train must not be empty when computing class weights.")

    unique_classes, counts = np.unique(y_arr, return_counts=True)
    n_samples = int(y_arr.size)
    n_classes = int(len(unique_classes))

    if n_classes < 2:
        return {int(unique_classes[0]): 1.0}

    return {
        int(cls): float(n_samples / (n_classes * int(count)))
        for cls, count in zip(unique_classes, counts)
    }


def apply_training_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to training data only.

    Note:
    SMOTE interpolates numeric values. With ordinal genotype codes,
    interpolated values may not represent valid genotypes. Consider class
    weighting or a categorical-aware sampling strategy for final evaluation.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)

    unique_classes, counts = np.unique(y_train, return_counts=True)

    if len(unique_classes) < 2:
        return X_train, y_train

    min_samples = int(np.min(counts))

    if min_samples <= 1:
        return X_train, y_train

    k_neighbors = min(5, min_samples - 1)

    sampler = SMOTE(
        k_neighbors=k_neighbors,
        random_state=random_state,
    )

    X_resampled, y_resampled = sampler.fit_resample(
        X_train,
        y_train,
    )

    return np.asarray(X_resampled), np.asarray(y_resampled)


def apply_imbalance_strategy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str = IMBALANCE_STRATEGY,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[int, float]]]:
    """
    Prepare training features, labels, and optional class weights according to
    the configured imbalance-handling strategy ("class_weight", "smote", or "none").

    Returns
    -------
    (X_fit, y_fit, class_weight)
        When strategy is "class_weight", X_fit and y_fit remain unmodified
        discrete arrays and class_weight maps each class label to its weight.
        When strategy is "smote", SMOTE is applied to X_train/y_train and
        class_weight is None.
        When strategy is "none", X_fit/y_fit are unmodified and class_weight is None.
    """
    normalized = str(strategy).strip().lower()
    if normalized not in SUPPORTED_IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unsupported imbalance strategy '{strategy}'. "
            f"Must be one of {sorted(SUPPORTED_IMBALANCE_STRATEGIES)}."
        )

    X_arr = np.asarray(X_train)
    y_arr = np.asarray(y_train, dtype=int).ravel()

    if len(X_arr) != len(y_arr):
        raise ValueError("X_train and y_train must contain the same number of samples.")

    if normalized == "smote":
        X_res, y_res = apply_training_smote(
            X_arr,
            y_arr,
            random_state=random_state,
        )
        return X_res, y_res, None

    if normalized == "class_weight":
        return X_arr, y_arr, compute_class_weights(y_arr)

    return X_arr, y_arr, None
