"""
System and Machine Learning Configuration for Hypertension Genetic Risk Prediction.
Optimizing Deep Neural Network Using Genetic Algorithm for Hypertension Risk Prediction on Mobile Apps.
(Array 31 (2026), Article 101105).
"""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

RESEARCH_DIR = BASE_DIR / "research"

# Expected Dataset Paths
DATASET_FILENAME = "4kdata (1).csv"
DATASET_PATH = RESEARCH_DIR / DATASET_FILENAME

# Model and Preprocessor Artifact Paths
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_dnn.keras"
GA_MODEL_PATH = MODELS_DIR / "ga_optimized_dnn.keras"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
FEATURE_SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
EVALUATION_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
GA_SEARCH_HISTORY_PATH = REPORTS_DIR / "ga_history.json"
DATASET_SUMMARY_PATH = REPORTS_DIR / "dataset_summary.json"

# Known Special Columns
TARGET_COLUMN_CANDIDATES = ["target", "label", "hypertension", "risk", "rs699_risk", "class"]
IDENTIFIER_CANDIDATES = ["rsid", "id", "sample_id", "patient_id", "user_id", "individual_id"]
LEAKAGE_COLUMNS = ["rs699", "RS699"]

# Known Genotype missing-value representations across OpenSNP/23andMe/Ancestry.
# IMPORTANT: "0" and "0.0" are intentionally EXCLUDED from this list.
#   In research/4kdata (1).csv, "0" is the binary class label for Control samples.
#   Treating it as NaN would silently destroy 635 ground-truth labels (verified).
#   "00" (double-zero) is retained: it is the 23andMe/OpenSNP "no-call" genotype
#   marker for SNP columns and is a genuinely missing genotype value.
MISSING_VALUE_MARKERS = ["--", "00", "NaN", "nan", "null", "?", "NA", "NC", "."]

# Random State for Reproducibility
RANDOM_STATE = 42

# Class Imbalance Handling Strategy for Training
# "class_weight": recommended default for discrete ordinal genotype values {0, 1, 2}
# "smote": legacy oversampling retained for comparative benchmarking
# "none": unweighted training
SUPPORTED_IMBALANCE_STRATEGIES = {"class_weight", "smote", "none"}
IMBALANCE_STRATEGY = "class_weight"

# Training-Fold Feature Selection Configuration (Phase 2)
# Filters high-dimensional SNP predictors inside training folds to prevent leakage.
# Set FEATURE_SELECTION_K = None or FEATURE_SELECTION_METHOD = "none" to roll back
# and retain all predictors.
SUPPORTED_FEATURE_SELECTION_METHODS = {"chi2", "fisher", "elasticnet", "none"}
FEATURE_SELECTION_METHOD = "chi2"
FEATURE_SELECTION_K = 300
FEATURE_SELECTION_CANDIDATES = [150, 300, 500, None]

# Symmetrical Final Training Protocol (Phase 3)
# True: Both Baseline DNN and GA-DNN train on 100% of X_train using CV-median optimal epochs
#       and select decision thresholds from 5-fold out-of-fold predictions.
# False: Legacy rollback path preserving historical asymmetric behavior.
HARMONIZE_TRAINING = True
FINAL_EPOCH_SAFETY_FACTOR = 0.9
MIN_FINAL_EPOCHS = 5

# Default GA Hyperparameter Bounded Search Space
# Documented as a defensible reproduction grid for the Deep Neural Network.
# dropout_rate=0.0 is excluded: with 4,585 input features a zero-dropout
# network overfits SMOTE-augmented training folds and fails at test time.
GA_SEARCH_SPACE = {
    "num_hidden_layers": [1, 2, 3, 4],
    "units_per_layer": [32, 64, 128, 256],
    "dropout_rate": [0.1, 0.2, 0.3, 0.4, 0.5],
    "learning_rate": [0.0001, 0.0005, 0.001, 0.005, 0.01],
    "batch_size": [16, 32, 64, 128],
    "activation": ["relu", "swish", "elu"],
    "optimizer": ["adam", "rmsprop"]
}

# Genetic Algorithm Execution Parameters.
# population_size and generations increased from 6×4 to 10×6 so the GA
# samples a larger region of the search space before converging.
# epochs_per_candidate raised from 10→15 to match the Step-4 validation
# budget, eliminating the epoch-count mismatch between search and evaluation.
GA_DEFAULT_CONFIG = {
    "population_size": 10,
    "generations": 6,
    "crossover_prob": 0.8,
    "mutation_prob": 0.2,
    "tournament_size": 3,
    "early_stopping_patience": 5,
    "epochs_per_candidate": 15
}

# Baseline DNN Default Architecture
BASELINE_CONFIG = {
    "hidden_layers": [64, 32],
    "dropout_rate": 0.2,
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 30,
    "activation": "relu",
    "optimizer": "adam"
}

# Controlled GA Improvement Experiment Configuration (Non-Destructive)
# Excludes degenerate under-training combinations (lr=0.0001, batch=128, dropout>=0.4, 4 layers)
# while preserving free GA search over 1..3 layers, 32..128 units, activations, and optimizers.
GA_IMPROVED_SEARCH_SPACE = {
    "num_hidden_layers": [1, 2, 3],
    "units_per_layer": [32, 64, 128],
    "dropout_rate": [0.1, 0.2, 0.3],
    "learning_rate": [0.0005, 0.001, 0.003],
    "batch_size": [16, 32, 64],
    "activation": ["relu", "swish", "elu"],
    "optimizer": ["adam", "rmsprop"],
}

GA_IMPROVED_CONFIG = {
    "population_size": 8,
    "generations": 5,
    "crossover_prob": 0.8,
    "mutation_prob": 0.25,
    "tournament_size": 3,
    "early_stopping_patience": 5,
    "epochs_per_candidate": 20,
}

# Isolated Experimental Output Paths (never overwrite production models or reports)
GA_EXP_MODEL_PATH = MODELS_DIR / "ga_optimized_dnn_experiment.keras"
GA_EXP_BASELINE_MODEL_PATH = MODELS_DIR / "baseline_dnn_experiment.keras"
GA_EXP_HISTORY_PATH = REPORTS_DIR / "ga_history_experiment.json"
GA_EXP_RESULTS_PATH = REPORTS_DIR / "ga_experiment_results.json"
