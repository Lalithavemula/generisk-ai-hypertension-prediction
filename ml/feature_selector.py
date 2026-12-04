"""
Leakage-safe SNP feature selection module for discrete genotype matrices.

Supports:
- "chi2": Contingency Chi-Square association test across discrete genotype categories.
- "fisher": Fisher's exact test for 2x2 loci with Pearson contingency Chi-Square
  fallback for multi-category (>2) loci.
- "elasticnet": Standardized L1/L2 ElasticNet-penalized Logistic Regression ranking.
- "none": Bypass feature selection and retain all input predictors.

Important:
- Fit strictly on training-fold data (X_train_fold, y_train_fold).
- Never fit on validation or holdout test partitions.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist, fisher_exact
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import (
    FEATURE_SELECTION_K,
    FEATURE_SELECTION_METHOD,
    RANDOM_STATE,
    SUPPORTED_FEATURE_SELECTION_METHODS,
)


def _compute_contingency_table(col: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Build a (n_categories, 2) contingency table for one discrete locus."""
    categories, inv = np.unique(col, return_inverse=True)
    n_cats = len(categories)
    return np.bincount(
        inv * 2 + y,
        minlength=n_cats * 2,
    ).reshape(n_cats, 2)


def _score_contingency_table(
    table: np.ndarray,
    use_fisher: bool = False,
) -> Tuple[float, float]:
    """
    Compute association statistic and p-value for a (n_cats, 2) contingency table.

    Returns (statistic, p_value).
    """
    n_cats = table.shape[0]
    if n_cats < 2:
        return 0.0, 1.0

    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    total = float(table.sum())
    if total <= 0.0:
        return 0.0, 1.0

    expected = (row_sums @ col_sums) / total
    valid = expected > 0.0
    chi2_stat = float(
        np.sum(((table[valid] - expected[valid]) ** 2) / expected[valid])
    )
    df = max(1, n_cats - 1)
    pval = float(chi2_dist.sf(chi2_stat, df))

    if use_fisher and n_cats == 2:
        _, fisher_pval = fisher_exact(table)
        pval = float(fisher_pval)

    return chi2_stat, pval


class GenotypeFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Supervised, training-fold feature selector for discrete genotype predictors.

    Parameters
    ----------
    method:
        Feature ranking method: "chi2", "fisher", "elasticnet", or "none".
    top_k:
        Maximum number of top-ranked predictors to retain. If None, retains all features.
    l1_ratio:
        ElasticNet mixing parameter (only used when method="elasticnet").
    C:
        Inverse regularization strength (only used when method="elasticnet").
    random_state:
        Random seed used for ElasticNet optimization.
    """

    def __init__(
        self,
        method: str = FEATURE_SELECTION_METHOD,
        top_k: Optional[int] = FEATURE_SELECTION_K,
        l1_ratio: float = 0.5,
        C: float = 0.1,
        random_state: int = RANDOM_STATE,
    ):
        normalized_method = str(method).strip().lower()
        if normalized_method not in SUPPORTED_FEATURE_SELECTION_METHODS:
            raise ValueError(
                f"Unsupported feature selection method '{method}'. "
                f"Must be one of {sorted(SUPPORTED_FEATURE_SELECTION_METHODS)}."
            )

        if top_k is not None:
            if not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
                raise ValueError("top_k must be None or a positive integer >= 1.")
            top_k = int(top_k)

        self.method = normalized_method
        self.top_k = top_k
        self.l1_ratio = float(l1_ratio)
        self.C = float(C)
        self.random_state = int(random_state)

    def fit(
        self,
        X,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "GenotypeFeatureSelector":
        """Fit feature rankings strictly on the supplied training fold."""
        is_df = isinstance(X, pd.DataFrame)
        if is_df:
            in_names = list(X.columns) if feature_names is None else list(feature_names)
            X_arr = X.to_numpy(dtype=np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            if X_arr.ndim != 2:
                raise ValueError("X must be a two-dimensional array or DataFrame.")
            in_names = (
                [f"feature_{idx}" for idx in range(X_arr.shape[1])]
                if feature_names is None
                else list(feature_names)
            )

        n_samples, n_features = X_arr.shape
        if len(in_names) != n_features:
            raise ValueError(
                "Length of feature_names must match number of columns in X."
            )

        self.n_features_in_ = int(n_features)
        self.feature_names_in_ = in_names

        # Bypass selection when disabled or top_k covers all predictors
        if self.method == "none" or self.top_k is None or self.top_k >= n_features:
            all_idx = np.arange(n_features, dtype=int)
            self.scores_ = np.ones(n_features, dtype=np.float64)
            self.pvalues_ = None
            self.ranked_indices_ = all_idx
            self.selected_indices_ = all_idx
            self.selected_columns_ = list(in_names)
            self.is_fitted_ = True
            return self

        if y is None:
            raise ValueError(
                "Target labels y are required for supervised feature selection."
            )

        y_arr = np.asarray(y, dtype=int).ravel()
        if len(y_arr) != n_samples:
            raise ValueError("X and y must contain the same number of samples.")

        unique_targets = np.unique(y_arr)
        if not np.isin(unique_targets, [0, 1]).all() or len(unique_targets) != 2:
            raise ValueError(
                "Supervised genotype feature selection requires binary labels {0, 1} with both classes present."
            )

        if self.method in {"chi2", "fisher"}:
            use_fisher = self.method == "fisher"
            stats = np.zeros(n_features, dtype=np.float64)
            pvals = np.ones(n_features, dtype=np.float64)

            for j in range(n_features):
                table = _compute_contingency_table(X_arr[:, j], y_arr)
                stat, pval = _score_contingency_table(table, use_fisher=use_fisher)
                stats[j] = stat
                pvals[j] = pval

            self.scores_ = stats
            self.pvalues_ = pvals
            ranked = sorted(
                range(n_features),
                key=lambda idx: (pvals[idx], -stats[idx], idx),
            )
        else:
            # ElasticNet penalized logistic regression with fold-local scaling
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_arr)
            clf = LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=self.l1_ratio,
                C=self.C,
                class_weight="balanced",
                max_iter=500,
                random_state=self.random_state,
            )
            clf.fit(X_scaled, y_arr)
            abs_coefs = np.abs(clf.coef_.ravel()).astype(np.float64)

            self.scores_ = abs_coefs
            self.pvalues_ = None
            ranked = sorted(
                range(n_features),
                key=lambda idx: (-abs_coefs[idx], idx),
            )

        effective_k = min(self.top_k, n_features)
        self.ranked_indices_ = np.asarray(ranked, dtype=int)
        top_ranked = ranked[:effective_k]
        # Keep selected indices in ascending genomic column order
        self.selected_indices_ = np.asarray(sorted(top_ranked), dtype=int)
        self.selected_columns_ = [
            self.feature_names_in_[idx] for idx in self.selected_indices_
        ]
        self.is_fitted_ = True
        return self

    def transform(self, X) -> np.ndarray:
        """Reduce X to the predictors selected during fit()."""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError(
                "GenotypeFeatureSelector.fit() must be called before transform()."
            )

        if isinstance(X, pd.DataFrame):
            missing = [
                col for col in self.feature_names_in_ if col not in X.columns
            ]
            if missing:
                raise ValueError(
                    f"Input DataFrame is missing expected columns: {missing[:10]}"
                )
            X_arr = X[self.feature_names_in_].to_numpy(dtype=np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            if X_arr.ndim != 2:
                raise ValueError("X must be a two-dimensional array or DataFrame.")
            if X_arr.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features, received {X_arr.shape[1]}."
                )

        return X_arr[:, self.selected_indices_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return selected feature names in output order."""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError(
                "GenotypeFeatureSelector.fit() must be called before get_feature_names_out()."
            )
        return np.asarray(self.selected_columns_, dtype=object)


def compute_jaccard_stability(
    fold_feature_sets: Sequence[Sequence[str]],
) -> Dict[str, Any]:
    """
    Compute pairwise Jaccard selection stability across cross-validation folds:
        S(F_a, F_b) = |F_a ∩ F_b| / |F_a ∪ F_b|
    """
    n_folds = len(fold_feature_sets)
    if n_folds < 2:
        return {
            "num_folds": n_folds,
            "mean_jaccard": 1.0 if n_folds == 1 else 0.0,
            "min_jaccard": 1.0 if n_folds == 1 else 0.0,
            "max_jaccard": 1.0 if n_folds == 1 else 0.0,
            "pairwise_jaccard": [],
        }

    sets = [set(cols) for cols in fold_feature_sets]
    pairwise: List[float] = []

    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            union = sets[i] | sets[j]
            sim = (len(sets[i] & sets[j]) / len(union)) if union else 1.0
            pairwise.append(round(float(sim), 4))

    return {
        "num_folds": n_folds,
        "mean_jaccard": round(float(np.mean(pairwise)), 4),
        "min_jaccard": round(float(np.min(pairwise)), 4),
        "max_jaccard": round(float(np.max(pairwise)), 4),
        "pairwise_jaccard": pairwise,
    }


def prepare_fold_features(
    X_train_raw: pd.DataFrame,
    y_train_fold: np.ndarray,
    X_eval_raw: pd.DataFrame,
    feature_selection_method: str = FEATURE_SELECTION_METHOD,
    feature_selection_k: Optional[int] = FEATURE_SELECTION_K,
    encoding: str = "ordinal",
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, Any, GenotypeFeatureSelector]:
    """
    Fit genotype preprocessing and feature selection strictly on a training fold,
    then transform both the training fold and the corresponding evaluation fold.
    """
    from ml.preprocessing import GenotypePreprocessor

    fold_preprocessor = GenotypePreprocessor(encoding=encoding)
    fold_preprocessor.fit(X_train_raw)

    X_train_enc = fold_preprocessor.transform(X_train_raw)
    X_eval_enc = fold_preprocessor.transform(X_eval_raw)

    feature_names = (
        fold_preprocessor.retained_columns_
        if encoding == "ordinal"
        else fold_preprocessor.feature_names_out_
    )

    fold_selector = GenotypeFeatureSelector(
        method=feature_selection_method,
        top_k=feature_selection_k,
        random_state=random_state,
    )
    X_train_sel = fold_selector.fit_transform(
        X_train_enc,
        y_train_fold,
        feature_names=feature_names,
    )
    X_eval_sel = fold_selector.transform(X_eval_enc)

    if (
        encoding == "ordinal"
        and fold_selector.method != "none"
        and fold_selector.top_k is not None
    ):
        fold_preprocessor.apply_feature_selection(
            fold_selector.selected_columns_,
            metadata={
                "method": fold_selector.method,
                "top_k": fold_selector.top_k,
                "num_selected": len(fold_selector.selected_columns_),
            },
        )

    return X_train_sel, X_eval_sel, fold_preprocessor, fold_selector
