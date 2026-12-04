"""
Genetic Algorithm (GA) Hyperparameter Optimizer for Deep Neural Networks.

Preprocessing is fitted separately inside each cross-validation training
fold when the input is a pandas DataFrame. SMOTE is applied only to
training folds.
"""

import copy
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from config import (
    GA_SEARCH_SPACE,
    GA_DEFAULT_CONFIG,
    RANDOM_STATE,
    GA_SEARCH_HISTORY_PATH,
    IMBALANCE_STRATEGY,
    SUPPORTED_IMBALANCE_STRATEGIES,
    FEATURE_SELECTION_METHOD,
    FEATURE_SELECTION_K,
    SUPPORTED_FEATURE_SELECTION_METHODS,
)
from ml.model_builder import build_dnn_model, build_early_stopping, fit_dnn_model, set_seed
from ml.preprocessing import _build_missing_set, apply_imbalance_strategy
from ml.feature_selector import GenotypeFeatureSelector, prepare_fold_features


SUPPORTED_FITNESS_METRICS = {
    "weighted_f1",
    "roc_auc",
    "balanced_accuracy",
}


class GeneticAlgorithmOptimizer:
    """GA optimizer for tuning DNN hyperparameters."""

    def __init__(
        self,
        search_space: Optional[Dict[str, List[Any]]] = None,
        config: Optional[Dict[str, Any]] = None,
        random_state: int = RANDOM_STATE,
        fitness_metric: str = "weighted_f1",
        imbalance_strategy: str = IMBALANCE_STRATEGY,
        feature_selection_method: str = FEATURE_SELECTION_METHOD,
        feature_selection_k: Optional[int] = FEATURE_SELECTION_K,
        early_stopping_monitor: str = "val_loss",
        history_path: Optional[Path] = None,
        encoding: str = "ordinal",
    ):
        self.search_space = search_space or GA_SEARCH_SPACE
        self.config = {**GA_DEFAULT_CONFIG, **(config or {})}
        self.random_state = random_state
        self.fitness_metric = fitness_metric.lower().strip()
        self.imbalance_strategy = str(imbalance_strategy).lower().strip()
        self.feature_selection_method = str(feature_selection_method).lower().strip()
        self.feature_selection_k = (
            int(feature_selection_k) if feature_selection_k is not None else None
        )

        if self.fitness_metric not in SUPPORTED_FITNESS_METRICS:
            raise ValueError(
                f"fitness_metric must be one of "
                f"{sorted(SUPPORTED_FITNESS_METRICS)}"
            )

        if self.imbalance_strategy not in SUPPORTED_IMBALANCE_STRATEGIES:
            raise ValueError(
                f"imbalance_strategy must be one of "
                f"{sorted(SUPPORTED_IMBALANCE_STRATEGIES)}"
            )

        if self.feature_selection_method not in SUPPORTED_FEATURE_SELECTION_METHODS:
            raise ValueError(
                f"feature_selection_method must be one of "
                f"{sorted(SUPPORTED_FEATURE_SELECTION_METHODS)}"
            )

        self.early_stopping_monitor = early_stopping_monitor
        self.history_path = Path(history_path) if history_path is not None else GA_SEARCH_HISTORY_PATH
        self.encoding = encoding
        self.history: List[Dict[str, Any]] = []
        self.cache: Dict[str, float] = {}
        self._fold_data_cache: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        self.best_individual: Optional[Dict[str, Any]] = None
        self.best_fitness = -1.0

        self._reset_random_generators()

    def _reset_random_generators(self):
        """Initialize reproducible GA random generators."""
        self._random = random.Random(self.random_state)
        self._np_random = np.random.default_rng(self.random_state)

    def _sample_random_individual(self) -> Dict[str, Any]:
        """Create an individual with randomly sampled parameters."""
        num_layers = self._random.choice(
            self.search_space["num_hidden_layers"]
        )
        units_options = self.search_space["units_per_layer"]

        return {
            "hidden_layers": [
                self._random.choice(units_options)
                for _ in range(num_layers)
            ],
            "dropout_rate": self._random.choice(
                self.search_space["dropout_rate"]
            ),
            "learning_rate": self._random.choice(
                self.search_space["learning_rate"]
            ),
            "batch_size": self._random.choice(
                self.search_space["batch_size"]
            ),
            "activation": self._random.choice(
                self.search_space["activation"]
            ),
            "optimizer": self._random.choice(
                self.search_space["optimizer"]
            ),
        }

    @staticmethod
    def _individual_key(individual: Dict[str, Any]) -> str:
        """Create a stable representation of a chromosome."""
        return json.dumps(individual, sort_keys=True)

    def _calculate_fitness(
        self,
        y_true: np.ndarray,
        probabilities: np.ndarray,
    ) -> float:
        """Calculate the configured validation metric."""
        predictions = (probabilities >= 0.5).astype(int)

        if self.fitness_metric == "weighted_f1":
            return float(
                f1_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            )

        if self.fitness_metric == "balanced_accuracy":
            return float(
                balanced_accuracy_score(y_true, predictions)
            )

        return float(roc_auc_score(y_true, probabilities))

    @staticmethod
    def _compute_data_fingerprint(
        X,
        X_array: Optional[np.ndarray],
        y: np.ndarray,
        input_columns: Optional[List[Any]],
    ) -> str:
        """Compute a SHA-256 fingerprint of exact feature values, columns, shape, and targets."""
        hasher = hashlib.sha256()
        if isinstance(X, pd.DataFrame):
            row_hashes = pd.util.hash_pandas_object(X, index=True).to_numpy(dtype=np.uint64)
            hasher.update(np.ascontiguousarray(row_hashes).tobytes())
            hasher.update(json.dumps([str(c) for c in (input_columns or [])]).encode("utf-8"))
            hasher.update(json.dumps(list(X.shape)).encode("utf-8"))
        else:
            arr = np.ascontiguousarray(X_array)
            hasher.update(arr.tobytes())
            hasher.update(str(arr.dtype).encode("utf-8"))
            hasher.update(json.dumps(list(arr.shape)).encode("utf-8"))
        hasher.update(np.ascontiguousarray(y).tobytes())
        return hasher.hexdigest()

    def _build_fold_cache_key(
        self,
        data_fingerprint: str,
        n_splits: int,
        encoding: str = "ordinal",
        min_unique: int = 2,
        l1_ratio: float = 0.5,
        C: float = 0.1,
    ) -> str:
        """Build a SHA-256 cache key covering data, split, preprocessing, imputation, and selection settings."""
        key_payload = {
            "data_fingerprint": data_fingerprint,
            "n_splits": int(n_splits),
            "random_state": int(self.random_state),
            "encoding": encoding,
            "min_unique": int(min_unique),
            "missing_value_markers": sorted(_build_missing_set()),
            "allele_normalisation": "uppercase_strip_sort",
            "feature_selection_method": self.feature_selection_method,
            "feature_selection_k": self.feature_selection_k,
            "l1_ratio": float(l1_ratio),
            "C": float(C),
        }
        encoded = json.dumps(key_payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _get_or_build_folds(
        self,
        X,
        X_array: Optional[np.ndarray],
        y: np.ndarray,
        is_dataframe: bool,
        n_splits: int,
        data_fingerprint: str,
        encoding: str = "ordinal",
        min_unique: int = 2,
        l1_ratio: float = 0.5,
        C: float = 0.1,
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Return fold-isolated preprocessed arrays, caching per fold-cache key."""
        fold_key = self._build_fold_cache_key(
            data_fingerprint=data_fingerprint,
            n_splits=n_splits,
            encoding=encoding,
            min_unique=min_unique,
            l1_ratio=l1_ratio,
            C=C,
        )
        if fold_key not in self._fold_data_cache:
            splitter = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=self.random_state,
            )
            folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for fold, (train_idx, val_idx) in enumerate(
                splitter.split(np.zeros(len(y)), y)
            ):
                y_train_fold = y[train_idx]
                y_val_fold = y[val_idx]

                if is_dataframe:
                    X_train_raw = X.iloc[train_idx]
                    X_val_raw = X.iloc[val_idx]
                    # Fit preprocessing and feature selection strictly on this training fold.
                    X_train_fold, X_val_fold, _, _ = prepare_fold_features(
                        X_train_raw=X_train_raw,
                        y_train_fold=y_train_fold,
                        X_eval_raw=X_val_raw,
                        feature_selection_method=self.feature_selection_method,
                        feature_selection_k=self.feature_selection_k,
                        encoding=encoding,
                        random_state=self.random_state + fold,
                    )
                else:
                    fold_selector = GenotypeFeatureSelector(
                        method=self.feature_selection_method,
                        top_k=self.feature_selection_k,
                        l1_ratio=l1_ratio,
                        C=C,
                        random_state=self.random_state + fold,
                    )
                    X_train_fold = fold_selector.fit_transform(
                        X_array[train_idx],
                        y_train_fold,
                    )
                    X_val_fold = fold_selector.transform(X_array[val_idx])

                folds.append(
                    (
                        np.array(X_train_fold, copy=True),
                        np.array(y_train_fold, copy=True),
                        np.array(X_val_fold, copy=True),
                        np.array(y_val_fold, copy=True),
                    )
                )
            self._fold_data_cache[fold_key] = folds

        return [
            (
                X_tr.copy(),
                y_tr.copy(),
                X_va.copy(),
                y_va.copy(),
            )
            for X_tr, y_tr, X_va, y_va in self._fold_data_cache[fold_key]
        ]

    def evaluate_fitness(
        self,
        individual: Dict[str, Any],
        X,
        y: np.ndarray,
        n_splits: int = 3,
        epochs: int = 15,
    ) -> float:
        """
        Evaluate an individual using stratified cross-validation.

        DataFrame input:
            Preprocessing is fitted separately within each training fold.

        NumPy input:
            Data is assumed to have been transformed already.

        SMOTE is applied only to each training fold.
        """
        y = np.asarray(y).astype(int)

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")

        if len(np.unique(y)) != 2:
            raise ValueError(
                "GA fitness evaluation requires both target classes."
            )

        class_counts = np.bincount(y)
        present_counts = class_counts[class_counts > 0]

        if len(present_counts) < 2 or present_counts.min() < n_splits:
            raise ValueError(
                f"Each target class must contain at least {n_splits} "
                "samples for stratified cross-validation."
            )

        is_dataframe = isinstance(X, pd.DataFrame)

        if is_dataframe:
            input_columns = list(X.columns)
            X_array = None
        else:
            X_array = np.asarray(X)

            if X_array.ndim != 2:
                raise ValueError("X must be a two-dimensional array.")

            input_columns = None

        data_fingerprint = self._compute_data_fingerprint(
            X=X,
            X_array=X_array,
            y=y,
            input_columns=input_columns,
        )

        cache_context = {
            "chromosome": individual,
            "data_fingerprint": data_fingerprint,
            "sample_count": len(y),
            "target_counts": np.bincount(y, minlength=2).tolist(),
            "n_splits": n_splits,
            "epochs": epochs,
            "input_type": (
                "dataframe" if is_dataframe else "array"
            ),
            "columns": input_columns,
            "random_state": self.random_state,
            "fitness_metric": self.fitness_metric,
            "imbalance_strategy": self.imbalance_strategy,
            "feature_selection_method": self.feature_selection_method,
            "feature_selection_k": self.feature_selection_k,
            "encoding": self.encoding,
            "min_unique": 2,
            "missing_value_markers": sorted(_build_missing_set()),
            "early_stopping_monitor": self.early_stopping_monitor,
        }

        cache_key = json.dumps(cache_context, sort_keys=True)

        if cache_key in self.cache:
            return self.cache[cache_key]

        folds = self._get_or_build_folds(
            X=X,
            X_array=X_array,
            y=y,
            is_dataframe=is_dataframe,
            n_splits=n_splits,
            data_fingerprint=data_fingerprint,
            encoding=self.encoding,
            min_unique=2,
        )

        scores = []

        for fold, (X_train_fold, y_train_fold, X_val_fold, y_val_fold) in enumerate(folds):

            # Handle class imbalance strictly inside the training fold.
            X_train_fit, y_train_fit, fold_class_weights = apply_imbalance_strategy(
                X_train_fold,
                y_train_fold,
                strategy=self.imbalance_strategy,
                random_state=self.random_state + fold,
            )

            set_seed(self.random_state + fold)
            model = None

            try:
                model = build_dnn_model(
                    input_dim=X_train_fold.shape[1],
                    hidden_layers=individual["hidden_layers"],
                    dropout_rate=individual["dropout_rate"],
                    learning_rate=individual["learning_rate"],
                    activation=individual["activation"],
                    optimizer_name=individual["optimizer"],
                )

                early_stop = build_early_stopping(
                    monitor=self.early_stopping_monitor,
                    patience=int(self.config.get("early_stopping_patience", 5)),
                    restore_best_weights=True,
                )

                fit_dnn_model(
                    model,
                    X_train_fit,
                    y_train_fit,
                    validation_data=(
                        X_val_fold,
                        y_val_fold,
                    ),
                    epochs=epochs,
                    batch_size=individual["batch_size"],
                    callbacks_list=[early_stop],
                    class_weight=fold_class_weights,
                    verbose=0,
                )

                probabilities = model.predict(
                    X_val_fold,
                    verbose=0,
                ).ravel()

                if not np.all(np.isfinite(probabilities)):
                    raise ValueError(
                        "The model produced invalid probabilities."
                    )

                scores.append(
                    self._calculate_fitness(
                        y_val_fold,
                        probabilities,
                    )
                )

            finally:
                if model is not None:
                    del model

                tf.keras.backend.clear_session()

        if not scores:
            raise RuntimeError(
                "GA fitness evaluation produced no fold scores."
            )

        mean_score = float(np.mean(scores))
        self.cache[cache_key] = mean_score

        return mean_score

    def crossover(
        self,
        parent1: Dict[str, Any],
        parent2: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Perform uniform crossover between two chromosomes."""
        child1 = copy.deepcopy(parent1)
        child2 = copy.deepcopy(parent2)

        genes = [
            "hidden_layers",
            "dropout_rate",
            "learning_rate",
            "batch_size",
            "activation",
            "optimizer",
        ]

        for gene in genes:
            if self._random.random() < 0.5:
                child1[gene], child2[gene] = (
                    copy.deepcopy(parent2[gene]),
                    copy.deepcopy(parent1[gene]),
                )

        return child1, child2

    def mutate(
        self,
        individual: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Mutate chromosome genes within the configured search space."""
        ind = copy.deepcopy(individual)
        mutation_prob = self.config["mutation_prob"]

        if self._random.random() < mutation_prob:
            num_layers = self._random.choice(
                self.search_space["num_hidden_layers"]
            )
            ind["hidden_layers"] = [
                self._random.choice(
                    self.search_space["units_per_layer"]
                )
                for _ in range(num_layers)
            ]

        if self._random.random() < mutation_prob:
            ind["dropout_rate"] = self._random.choice(
                self.search_space["dropout_rate"]
            )

        if self._random.random() < mutation_prob:
            ind["learning_rate"] = self._random.choice(
                self.search_space["learning_rate"]
            )

        if self._random.random() < mutation_prob:
            ind["batch_size"] = self._random.choice(
                self.search_space["batch_size"]
            )

        if self._random.random() < mutation_prob:
            ind["activation"] = self._random.choice(
                self.search_space["activation"]
            )

        if self._random.random() < mutation_prob:
            ind["optimizer"] = self._random.choice(
                self.search_space["optimizer"]
            )

        return ind

    def run_optimization(
        self,
        X,
        y: np.ndarray,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Run GA optimization using the configured fitness metric."""
        y = np.asarray(y).astype(int)

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        if len(np.unique(y)) != 2:
            raise ValueError(
                "GA optimization requires both target classes."
            )

        pop_size = int(self.config["population_size"])
        generations = int(self.config["generations"])
        epochs_per_candidate = int(
            self.config["epochs_per_candidate"]
        )

        if pop_size < 2:
            raise ValueError(
                "GA population_size must be at least 2."
            )

        if generations < 1:
            raise ValueError(
                "GA generations must be at least 1."
            )

        self._reset_random_generators()

        population = [
            self._sample_random_individual()
            for _ in range(pop_size)
        ]

        self.history = []
        self.best_individual = None
        self.best_fitness = -1.0
        self.cache.clear()
        self._fold_data_cache.clear()

        for generation in range(1, generations + 1):
            fitness_scores = []

            for individual in population:
                fitness = self.evaluate_fitness(
                    individual,
                    X,
                    y,
                    epochs=epochs_per_candidate,
                )

                fitness_scores.append(fitness)

                if fitness > self.best_fitness:
                    self.best_fitness = fitness
                    self.best_individual = copy.deepcopy(individual)

            best_idx = int(np.argmax(fitness_scores))
            generation_best = float(fitness_scores[best_idx])
            generation_average = float(np.mean(fitness_scores))

            self.history.append(
                {
                    "generation": generation,
                    "best_fitness": generation_best,
                    "average_fitness": generation_average,
                    "fitness_metric": self.fitness_metric,
                    "best_individual": copy.deepcopy(
                        population[best_idx]
                    ),
                }
            )

            if verbose:
                print(
                    f"[GA] Generation {generation}/{generations} | "
                    f"Metric: {self.fitness_metric} | "
                    f"Best: {generation_best:.4f} | "
                    f"Mean: {generation_average:.4f}"
                )

            # Elitism: preserve the best chromosome found so far.
            new_population = [
                copy.deepcopy(self.best_individual)
            ]

            while len(new_population) < pop_size:
                tournament_size = min(
                    int(self.config["tournament_size"]),
                    pop_size,
                )

                if tournament_size < 1:
                    raise ValueError(
                        "GA tournament_size must be at least 1."
                    )

                tournament1 = self._random.sample(
                    range(pop_size),
                    tournament_size,
                )
                parent1_idx = max(
                    tournament1,
                    key=lambda idx: fitness_scores[idx],
                )
                parent1 = population[parent1_idx]

                tournament2 = self._random.sample(
                    range(pop_size),
                    tournament_size,
                )
                parent2_idx = max(
                    tournament2,
                    key=lambda idx: fitness_scores[idx],
                )
                parent2 = population[parent2_idx]

                if (
                    self._random.random()
                    < self.config["crossover_prob"]
                ):
                    child1, child2 = self.crossover(
                        parent1,
                        parent2,
                    )
                else:
                    child1 = copy.deepcopy(parent1)
                    child2 = copy.deepcopy(parent2)

                new_population.append(self.mutate(child1))

                if len(new_population) < pop_size:
                    new_population.append(self.mutate(child2))

            population = new_population[:pop_size]

        GA_SEARCH_HISTORY_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(
            self.history_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                {
                    "best_individual": self.best_individual,
                    "best_fitness": self.best_fitness,
                    "fitness_metric": self.fitness_metric,
                    "imbalance_strategy": self.imbalance_strategy,
                    "feature_selection_method": self.feature_selection_method,
                    "feature_selection_k": self.feature_selection_k,
                    "random_state": self.random_state,
                    "generations_history": self.history,
                },
                file,
                indent=2,
            )

        return {
            "best_individual": self.best_individual,
            "best_fitness": self.best_fitness,
            "fitness_metric": self.fitness_metric,
            "imbalance_strategy": self.imbalance_strategy,
            "feature_selection_method": self.feature_selection_method,
            "feature_selection_k": self.feature_selection_k,
            "history": self.history,
        }
