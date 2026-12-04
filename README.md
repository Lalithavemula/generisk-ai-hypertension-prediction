# Hypertension Genetic Risk Prediction Using a Genetic Algorithm-Optimized Deep Neural Network (DNN-GA)

Academic reproduction and research web application based on:
> **"Optimizing deep neural network using genetic algorithm for hypertension risk prediction on mobile apps"**, *Array* 31 (2026), Article 101105.  
> Authors: L. Muflikhah, W. K. Wardhana, T. N. Fatyanosa, R. S. Perdana, H. Ratnawati, N. Widodo, S. Solimun.

---

## 1. Important Scientific & Medical Notice

- **Genetic Risk vs. Clinical Diagnosis:** The target labels in this research cohort are derived mathematically from the `rs699` genotype (`TT` or `AA` = Normal Risk [0]; all other genotypes = Increased Risk [1]). They represent **genetic risk categorization** within the research dataset, **NOT** a medical diagnosis of hypertension.
- **Target Leakage Safeguard:** Because the target is derived from `rs699`, `rs699` is programmatically excluded from all predictor matrices to prevent 100% target leakage.

---

## 1.1 Preliminary Research Findings (`reports/ga_experiment_results.json`)

The following **preliminary research findings** were measured on the untouched **411-sample holdout test set** (`284` Case, `127` Control) using validation thresholds selected exclusively from **training-only 5-fold out-of-fold predictions** (`cv_oof_youden_j`), with no holdout leakage:

- **Matched Base-Paper-Mode Comparison (`one_hot` encoding, `chi2` top-500, fold-isolated `SMOTE`, `val_auc` early stopping):**
  - **GA-DNN (`threshold = 0.8701`):** **65.94%** holdout accuracy, **0.6194** ROC-AUC, **78.52%** Case recall, **0.7611** Case F1-score, and **37.80%** Control specificity.
  - **Matched Baseline Control:** **63.75%** holdout accuracy, **0.5926** ROC-AUC, **73.94%** Case recall, **0.7381** Case F1-score, and **40.94%** Control specificity.
- **Distinction from Older Saved Baseline:** The older saved baseline (`models/baseline_dnn.keras`, **64.23%** holdout accuracy, **0.6420** ROC-AUC) used `ordinal` encoding, `chi2` top-300, `class_weight`, and `val_loss` early stopping, so it is a **partially non-symmetrical** reference rather than a matched control.
- **Majority-Class Benchmark & Limitations:** Predicting the majority class (`Case`) for all 411 holdout samples yields **69.10%** accuracy (`284 / 411`). Both the GA-DNN (**65.94%**) and matched baseline (**63.75%**) remain **below the 69.10% majority-class accuracy benchmark**, and GA-DNN's **37.80%** Control specificity reflects high false-positive rates on Control samples. These results are preliminary research findings and are **not clinically reliable**.

---

## 2. Windows Environment Setup (Python 3.11)

### Using Conda Python 3.11 with Project Virtual Environment (`.venv311`)
```powershell
# Open terminal in d:\hypertension-genetic-risk
# Create .venv311 if not already present:
C:\Users\LALITHA\anaconda3\envs\hypertension311\python.exe -m venv .venv311

# Install requirements using the Python 3.11 environment:
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt --timeout 120 --retries 5
```

---

## 3. Automated Verification Tests

Verify the entire ML pipeline, authentication system, and web routes:

```powershell
.\.venv311\Scripts\python.exe tests/run_full_tests.py
```
Or via pytest:
```powershell
.\.venv311\Scripts\python.exe -m pytest -v
```

All 9 test suites verify:
1. Missing dataset handling (structured `missing` status without crashing)
2. Schema inspection and `rs699` leakage exclusion
3. Target derivation rule (`TT`/`AA` &rarr; Class 0 Normal, others &rarr; Class 1 Increased)
4. `GenotypePreprocessor` leak-free fit/transform with missing-value imputation
5. Training-partition-only SMOTE resampling
6. Deep Neural Network architecture compilation with sigmoid binary output
7. Metric arithmetic (accuracy, precision, recall, specificity, F1, ROC-AUC)
8. Genetic Algorithm chromosome crossover & mutation
9. Web routes: Public landing (`/`), secure Auth (`/login`, `/signup`, `/logout`), route protection, and all 5 authenticated sections

---

## 4. Placing Your Research Dataset & Training

1. Place your real research CSV in `data/hypertension_data.csv`.
2. Execute the complete training and GA optimization pipeline:
```powershell
.\.venv311\Scripts\python.exe ml/train_model.py
```

---

## 5. Launch the Web Application

```powershell
.\.venv311\Scripts\python.exe app.py
```

Open your browser at:
```
http://127.0.0.1:5000
```

### Application Navigation & Structure:
- **Public Landing Page (`/`):** Glowing cyan/teal animated DNA artwork, research overview, feature highlights, and medical disclaimers.
- **Authentication Pages (`/login`, `/signup`):** Clean white/light-blue cards, securely hashed passwords (PBKDF2/SHA256 via `werkzeug.security`), persistent user sessions.
- **Protected Research Workspace (Requires Sign-In):**
  1. **Dashboard (`/dashboard`):** System status, model readiness, cohort metrics, and assessment trigger.
  2. **Genetic Input (`/input`):** Genotype CSV upload and manual SNP entry for model-supported loci.
  3. **Prediction Results (`/results`):** Real model inference output, Sigmoid risk probability, and CSV export.
  4. **Model Performance (`/performance`):** Cross-validation metrics, ROC curves, and GA convergence history.
  5. **About the System (`/about`):** Summary of DNN-GA methodology, target-leakage prevention, and scientific limitations.

---

## 6. Project Architecture

```
hypertension-genetic-risk/
    app.py                          # Flask application: Landing, Auth, and 5 Core Sections
    auth.py                         # Secure user store (PBKDF2/SHA-256 password hashing)
    config.py                       # System configuration & hyperparameter bounds
    requirements.txt                # Python dependencies
    README.md                       # Windows setup & technical documentation
    data/                           # Place hypertension_data.csv & users.json
    ml/
        data_loader.py              # Schema inspection & leakage prevention
        model_builder.py            # Keras Deep Neural Network builder
        preprocessing.py            # Locus one-hot encoding & training-only SMOTE
        genetic_algorithm.py        # GA hyperparameter search
        evaluate_model.py           # Accuracy, sensitivity, specificity, ROC
        train_model.py              # Full training pipeline
        predict.py                  # Real model inference engine
    models/                         # Saved weights (.keras, .joblib, .json)
    reports/                        # Evaluation metrics & GA history
    static/
        css/style.css               # GeneRisk AI dark landing, light auth, & navy sidebar styling
        js/main.js                  # Mobile drawer toggle & UI interactions
    templates/
        landing.html                # Public Landing Page with glowing DNA illustration
        login.html                  # Light clean authentication login card
        signup.html                 # Light clean authentication registration card
        base.html                   # Master layout with user session badge & left sidebar
        dashboard.html              # Section 1: Dashboard
        genetic_input.html          # Section 2: Genetic Input
        prediction_results.html     # Section 3: Prediction Results
        model_performance.html      # Section 4: Model Performance
        about.html                  # Section 5: About the System
        404.html                    # Custom 404 error page
    tests/
        fixtures.py                 # Isolated unit test fixture
        test_data.py                # Pipeline tests
        test_model.py               # Model & metric tests
        test_routes.py              # Web route tests (Landing, Auth, Protected sections)
        run_full_tests.py           # Comprehensive runner
```
