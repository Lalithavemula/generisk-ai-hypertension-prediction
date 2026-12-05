
"""
Flask Application for GeneRisk AI - Hypertension Genetic Risk Prediction.
Features:
- Public landing page
- Authentication: login, signup, logout
- Protected dashboard, genetic input, prediction results,
  model performance, and about pages
- Persistent, user-filtered Recent Analyses history
- Genetic data quality checker for uploaded files
- Consistent saved evaluation metrics across result pages
- SMOTE vs class-weights comparison report
"""

import os
import json
import io
import sqlite3
import secrets
import hmac
from datetime import datetime
from pathlib import Path
from functools import wraps
from urllib.parse import urlparse

from flask import (
    Flask,
    abort,
    render_template,
    request,
    jsonify,
    send_file,
    flash,
    redirect,
    url_for,
    session,
)

import pandas as pd

from config import (
    DATASET_PATH,
    EVALUATION_METRICS_PATH,
    DATASET_SUMMARY_PATH,
    GA_SEARCH_HISTORY_PATH,
    FEATURE_SCHEMA_PATH,
)
from ml.data_loader import DatasetLoader
from ml.dataset_validator import DatasetValidator
from ml.predict import PredictionEngine
import auth


app = Flask(__name__)

# Enforce strong, non-predictable secret key in production
FLASK_ENV = os.environ.get("FLASK_ENV", "development").strip().lower()
_env_secret = os.environ.get("FLASK_SECRET_KEY")

if FLASK_ENV in ("production", "prod"):
    if (
        not _env_secret
        or len(_env_secret) < 32
        or _env_secret == "generisk-ai-secure-research-secret-2026"
    ):
        raise RuntimeError(
            "CRITICAL SECURITY CONFIGURATION ERROR: "
            "In production mode (FLASK_ENV=production), a strong, custom "
            "FLASK_SECRET_KEY environment variable (at least 32 characters) must be set. "
            "Predictable or default secrets are strictly prohibited."
        )
    app.secret_key = _env_secret
else:
    # Practical local development fallback
    app.secret_key = _env_secret or "generisk-ai-secure-research-secret-2026"

app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

LATEST_PREDICTION = None
HISTORY_DB = Path(app.root_path) / "assessment_history.db"
prediction_engine = PredictionEngine()


# =========================================================================
# ASSESSMENT HISTORY
# =========================================================================

def init_history_db():
    """Create the assessment history database and table."""
    with sqlite3.connect(HISTORY_DB) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS assessment_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                assessment_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_history_user_date
            ON assessment_history (user_email, created_at)
        """)


def save_assessment_history(
    user_email,
    assessment_type,
    status="Completed",
):
    """Save assessment metadata, not the uploaded genetic data."""
    with sqlite3.connect(HISTORY_DB) as connection:
        connection.execute("""
            INSERT INTO assessment_history (
                user_email,
                assessment_type,
                created_at,
                status
            )
            VALUES (?, ?, ?, ?)
        """, (
            user_email.strip().lower(),
            assessment_type,
            datetime.now().astimezone().isoformat(timespec="seconds"),
            status,
        ))


def get_user_assessment_history(user_email, limit=5):
    """Return recent assessment records for the signed-in user."""
    with sqlite3.connect(HISTORY_DB) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT id, assessment_type, created_at, status
            FROM assessment_history
            WHERE user_email = ?
            ORDER BY id DESC
            LIMIT ?
        """, (
            user_email.strip().lower(),
            limit,
        )).fetchall()

    return [dict(row) for row in rows]


init_history_db()


# =========================================================================
# REQUEST AND AUTHENTICATION HELPERS
# =========================================================================

@app.after_request
def add_header(response):
    """Disable browser caching during development."""
    response.headers["Cache-Control"] = (
        "no-cache, no-store, must-revalidate, public, max-age=0"
    )
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response


def login_required(view_function):
    """Require a logged-in user for protected routes."""

    @wraps(view_function)
    def decorated_function(*args, **kwargs):
        if "user" not in session:
            flash(
                "Please sign in to access the GeneRisk AI application.",
                "warning",
            )
            return redirect(url_for("login", next=request.path))

        return view_function(*args, **kwargs)

    return decorated_function


# -------------------------------------------------------------------------
# CSRF TOKEN GENERATION & VALIDATION
# -------------------------------------------------------------------------

def generate_csrf_token() -> str:
    """Generate or retrieve a cryptographically secure CSRF token for the session."""
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)
    return session["_csrf_token"]


def validate_csrf_token(token: str) -> bool:
    """Validate a submitted CSRF token against the session using constant-time comparison."""
    expected = session.get("_csrf_token")
    if not expected or not token or not isinstance(token, str):
        return False
    return hmac.compare_digest(expected, token.strip())


app.jinja_env.globals["csrf_token"] = generate_csrf_token


def admin_csrf_required(view_func):
    """Enforce CSRF token verification on administrative POST actions."""

    @wraps(view_func)
    def decorated_csrf(*args, **kwargs):
        if request.method == "POST":
            token = (
                request.form.get("csrf_token")
                or request.headers.get("X-CSRF-Token")
            )
            if not validate_csrf_token(token):
                if request.is_json or request.path.endswith((".json", "/ping")):
                    return jsonify({
                        "status": "error",
                        "message": "Invalid or missing CSRF security token.",
                    }), 400
                return render_template(
                    "400.html",
                    message="The requested administrative action was rejected due to a missing or invalid CSRF token.",
                ), 400
        return view_func(*args, **kwargs)

    return decorated_csrf


# -------------------------------------------------------------------------
# ADMIN AUTHORIZATION GUARD
# -------------------------------------------------------------------------

def admin_required(view_function):
    """
    Secure Admin Authorization Decorator.

    Requirements:
    - Check whether the user is logged in.
    - Retrieve email from the current Flask session.
    - Fetch latest account record directly from auth.py (never trust session-only role).
    - Verify account exists.
    - Verify is_active is True.
    - Verify role is exactly 'admin'.
    - If disabled or demoted: immediately deny access and clear/refresh affected session.
    """

    @wraps(view_function)
    def decorated_function(*args, **kwargs):
        if "user" not in session or not isinstance(session["user"], dict):
            flash(
                "Please sign in with administrator credentials to access this section.",
                "warning",
            )
            return redirect(url_for("login", next=request.path))

        user_email = session["user"].get("email")
        if not user_email:
            session.pop("user", None)
            flash("Session is invalid. Please sign in again.", "warning")
            return redirect(url_for("login", next=request.path))

        # Re-verify live status directly from disk on every protected request
        live_user = auth.get_user_by_email(user_email, sanitized=True)

        if not live_user:
            # Deleted account attempting access
            session.pop("user", None)
            flash(
                "Your account is no longer registered. Access revoked.",
                "danger",
            )
            return redirect(url_for("login"))

        if not live_user.get("is_active", True):
            # Disabled account attempting access
            session.pop("user", None)
            flash(
                "This account has been disabled. Access revoked.",
                "danger",
            )
            return redirect(url_for("login"))

        if live_user.get("role") != "admin":
            # Demoted or normal user attempting admin access: synchronize session
            current_user_sess = dict(session.get("user", {}))
            current_user_sess["role"] = live_user.get("role", "user")
            session["user"] = current_user_sess
            session.modified = True

            if request.is_json or request.path.endswith((".json", "/ping")):
                return jsonify({
                    "status": "forbidden",
                    "message": "Administrator privileges required.",
                }), 403
            return render_template("403.html"), 403

        # Keep verified role synchronized in session
        current_user_sess = dict(session.get("user", {}))
        current_user_sess["role"] = "admin"
        session["user"] = current_user_sess
        session.modified = True

        return view_function(*args, **kwargs)

    return decorated_function


def get_dataset_summary_data():
    """Load a saved dataset summary or inspect the dataset."""
    if DATASET_SUMMARY_PATH.is_file():
        try:
            with open(
                DATASET_SUMMARY_PATH,
                "r",
                encoding="utf-8",
            ) as file:
                return json.load(file)

        except (OSError, json.JSONDecodeError):
            pass

    loader = DatasetLoader()
    return loader.load_and_inspect()


def get_evaluation_metrics_data():
    """Load real evaluation metrics when available."""
    if EVALUATION_METRICS_PATH.is_file():
        try:
            with open(
                EVALUATION_METRICS_PATH,
                "r",
                encoding="utf-8",
            ) as file:
                return json.load(file)

        except (OSError, json.JSONDecodeError):
            app.logger.exception(
                "Could not load the saved evaluation metrics."
            )

    return None


def get_ga_history_data():
    """Load genetic algorithm history when available."""
    if GA_SEARCH_HISTORY_PATH.is_file():
        try:
            with open(
                GA_SEARCH_HISTORY_PATH,
                "r",
                encoding="utf-8",
            ) as file:
                return json.load(file)

        except (OSError, json.JSONDecodeError):
            app.logger.exception(
                "Could not load the genetic algorithm history."
            )

    return None


def get_schema_feature_count():
    """Return the number of features in the saved model schema."""
    if not FEATURE_SCHEMA_PATH.is_file():
        return 0

    try:
        with open(
            FEATURE_SCHEMA_PATH,
            "r",
            encoding="utf-8",
        ) as file:
            schema = json.load(file)

        return len(schema.get("feature_names_in", []))

    except (OSError, json.JSONDecodeError, TypeError):
        return 0


def get_sampling_comparison_data():
    """Load the saved SMOTE versus class-weights experiment."""
    comparison_path = (
        Path(app.root_path) / "reports" / "sampling_comparison.json"
    )

    if not comparison_path.is_file():
        return None

    try:
        with open(
            comparison_path,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        # Return data only when both expected experiment results exist.
        if (
            isinstance(data, dict)
            and isinstance(data.get("smote"), dict)
            and isinstance(data.get("class_weights"), dict)
        ):
            return data

        app.logger.warning(
            "Sampling comparison report has an unexpected format."
        )

    except (OSError, json.JSONDecodeError):
        app.logger.exception(
            "Could not load the sampling comparison report."
        )

    return None


# =========================================================================
# GENETIC DATA QUALITY CHECKER
# =========================================================================

def check_genetic_data_quality(df, expected_snps):
    """
    Check an uploaded genotype table for common data-quality issues.

    Missing expected SNP columns and missing genotype cells are reported
    as warnings because the prediction pipeline may handle them.

    Structural issues that prevent reliable inspection are reported
    as issues.
    """
    issues = []
    warnings = []

    if df.empty:
        issues.append(
            "The uploaded file contains no data rows."
        )

    if len(df.columns) == 0:
        issues.append(
            "The uploaded file has no columns."
        )

    if df.columns.duplicated().any():
        issues.append(
            "The uploaded file contains duplicate column names."
        )

    available_columns = set(df.columns)

    missing_snps = [
        snp
        for snp in expected_snps
        if snp not in available_columns
    ]

    if missing_snps:
        warnings.append(
            f"{len(missing_snps)} expected SNP columns are missing."
        )

    present_snps = [
        snp
        for snp in expected_snps
        if snp in available_columns
    ]

    if present_snps:
        genotype_values = df[present_snps]

        missing_mask = (
            genotype_values.isna()
            | genotype_values.astype(str).apply(
                lambda column: column.str.strip().eq("")
            )
        )

        missing_count = int(missing_mask.to_numpy().sum())

        if missing_count:
            warnings.append(
                f"{missing_count} missing or blank genotype "
                "values were found."
            )

    return {
        "valid": len(issues) == 0,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "issues": issues,
        "warnings": warnings,
    }


def is_safe_next_url(target):
    """Prevent redirects to external websites."""
    if not target:
        return False

    parsed = urlparse(target)

    return (
        not parsed.scheme
        and not parsed.netloc
        and target.startswith("/")
    )


# =========================================================================
# PUBLIC LANDING PAGE
# =========================================================================

@app.route("/", endpoint="landing")
def landing():
    """Render the public landing page."""
    return render_template(
        "landing.html",
        artifacts_ready=prediction_engine.artifacts_available(),
        dataset_summary=get_dataset_summary_data(),
    )


# Backward-compatible endpoint alias.
app.add_url_rule("/", endpoint="index", view_func=landing)


# =========================================================================
# AUTHENTICATION
# =========================================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing user."""
    if request.method == "GET" and "user" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        next_url = (
            request.form.get("next")
            or request.args.get("next")
            or url_for("dashboard")
        )

        if not email or not password:
            flash(
                "Please enter both email and password.",
                "danger",
            )
            return render_template(
                "login.html",
                email=email,
            )

        success, result = auth.authenticate_user(
            email,
            password,
        )

        if success:
            session.clear()
            session["user"] = {
                "email": result["email"],
                "name": result["name"],
                "role": result.get("role", "user"),
            }

            flash(
                f"Welcome back, {result['name']}!",
                "success",
            )

            if not is_safe_next_url(next_url):
                next_url = url_for("dashboard")

            return redirect(next_url)

        flash(result, "danger")

        return render_template(
            "login.html",
            email=email,
        )

    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    """Register a user and sign them in."""
    if request.method == "GET" and "user" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get(
            "confirm_password",
            "",
        )
        request_admin = request.form.get("request_admin") == "1"

        if not name or not email or not password:
            flash(
                "All fields are required.",
                "danger",
            )

            return render_template(
                "signup.html",
                name=name,
                email=email,
            )

        if len(password) < 6:
            flash(
                "Password must be at least 6 characters.",
                "danger",
            )

            return render_template(
                "signup.html",
                name=name,
                email=email,
            )

        if password != confirm_password:
            flash(
                "Passwords do not match.",
                "danger",
            )

            return render_template(
                "signup.html",
                name=name,
                email=email,
            )

        if request_admin:
            success, message = auth.request_admin_user(
                email,
                password,
                name,
            )
        else:
            success, message = auth.register_user(
                email,
                password,
                name,
            )

        if success:
            session.clear()
            session["user"] = {
                "email": email.lower(),
                "name": name,
                "role": "user",
            }

            if request_admin:
                flash(
                    "Your account was created and your Admin Access request is pending approval by an existing administrator.",
                    "info",
                )
            else:
                flash(
                    "Your GeneRisk AI research account has been created!",
                    "success",
                )

            return redirect(url_for("dashboard"))

        flash(message, "danger")

        return render_template(
            "signup.html",
            name=name,
            email=email,
        )

    return render_template("signup.html")


@app.route("/setup-admin", methods=["GET", "POST"])
def setup_initial_admin():
    """One-time initial-admin setup route, disabled unless INITIAL_ADMIN_SETUP_KEY is set and no active admin exists."""
    setup_key = os.environ.get("INITIAL_ADMIN_SETUP_KEY", "").strip()
    if len(setup_key) < 16 or auth.count_active_admins() > 0:
        abort(404)

    if request.method == "POST":
        if not validate_csrf_token(request.form.get("csrf_token", "")):
            abort(403)

        submitted_key = request.form.get("setup_key", "").strip()
        if not submitted_key or not secrets.compare_digest(submitted_key, setup_key):
            flash("Invalid setup key.", "danger")
            return render_template(
                "setup_admin.html",
                name=request.form.get("name", "").strip(),
                email=request.form.get("email", "").strip(),
            ), 403

        if auth.count_active_admins() > 0:
            abort(404)

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or len(password) < 6:
            flash("Valid name, email, and password (min 6 characters) are required.", "danger")
            return render_template("setup_admin.html", name=name, email=email), 400

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("setup_admin.html", name=name, email=email), 400

        success, message = auth.register_user(email=email, password=password, name=name, role="admin")
        if success:
            flash("Initial administrator account created. Remove INITIAL_ADMIN_SETUP_KEY from your environment.", "success")
            return redirect(url_for("login"))

        flash(message, "danger")
        return render_template("setup_admin.html", name=name, email=email), 400

    return render_template("setup_admin.html")


@app.route("/logout")
def logout():
    """Clear the session and return to the public landing page."""
    session.clear()

    flash(
        "You have been signed out.",
        "info",
    )

    return redirect(url_for("landing"))


# =========================================================================
# PROTECTED APPLICATION SECTIONS
# =========================================================================

@app.route("/dashboard")
@login_required
def dashboard():
    """Display the dashboard and the user's recent analyses."""
    user_email = session["user"]["email"]

    return render_template(
        "dashboard.html",
        dataset_present=DATASET_PATH.is_file(),
        dataset_summary=get_dataset_summary_data(),
        metrics=get_evaluation_metrics_data(),
        artifacts_ready=prediction_engine.artifacts_available(),
        schema_feature_count=get_schema_feature_count(),
        latest_prediction=LATEST_PREDICTION,
        current_user=session.get("user"),
        recent_analyses=get_user_assessment_history(
            user_email,
            limit=5,
        ),
    )


# =========================================================================
# GENETIC INPUT AND PREDICTION
# =========================================================================

@app.route("/input", methods=["GET", "POST"])
@login_required
def genetic_input():
    """Accept uploaded genotype files or manual genotype input."""
    global LATEST_PREDICTION

    artifacts_ready = prediction_engine.artifacts_available()
    expected_snps = []

    if prediction_engine.schema:
        expected_snps = prediction_engine.schema.get(
            "feature_names_in",
            [],
        )

    elif FEATURE_SCHEMA_PATH.is_file():
        try:
            with open(
                FEATURE_SCHEMA_PATH,
                "r",
                encoding="utf-8",
            ) as file:
                schema = json.load(file)

            expected_snps = schema.get(
                "feature_names_in",
                [],
            )

        except (OSError, json.JSONDecodeError):
            app.logger.exception(
                "Could not load the saved feature schema."
            )

    validation_error = None

    if request.method == "POST":

        if not artifacts_ready:
            flash(
                "Model artifacts are not yet trained. "
                "Run offline training before predicting.",
                "warning",
            )

            return redirect(url_for("genetic_input"))

        input_type = request.form.get(
            "input_type",
            "file",
        )

        # -------------------------------------------------------------
        # CSV, TXT, AND TSV FILE UPLOAD
        # -------------------------------------------------------------

        if input_type == "file":
            uploaded_file = request.files.get("file")

            if (
                uploaded_file is None
                or uploaded_file.filename == ""
            ):
                flash(
                    "Please choose a file to upload.",
                    "danger",
                )

                return redirect(url_for("genetic_input"))

            if not uploaded_file.filename.lower().endswith(
                (".csv", ".txt", ".tsv")
            ):
                flash(
                    "Invalid format. Please upload a valid CSV, TXT, or TSV file.",
                    "danger",
                )

                return redirect(url_for("genetic_input"))

            try:
                separator = (
                    "\t"
                    if uploaded_file.filename.lower().endswith(".tsv")
                    else ","
                )

                uploaded_df = pd.read_csv(
                    uploaded_file,
                    sep=separator,
                )

                quality_report = check_genetic_data_quality(
                    uploaded_df,
                    expected_snps,
                )

                if not quality_report["valid"]:
                    validation_error = "; ".join(
                        quality_report["issues"]
                    )

                else:
                    result = prediction_engine.predict_dataframe(
                        uploaded_df
                    )

                    if result.get("status") == "success":
                        LATEST_PREDICTION = result

                        save_assessment_history(
                            session["user"]["email"],
                            "Batch CSV Upload",
                        )

                        if quality_report["warnings"]:
                            flash(
                                "Data quality check completed with "
                                "warnings: "
                                + " ".join(
                                    quality_report["warnings"]
                                ),
                                "warning",
                            )

                        else:
                            flash(
                                "Data quality check passed: "
                                f"{quality_report['rows']} "
                                "rows inspected.",
                                "success",
                            )

                        return redirect(
                            url_for("prediction_results")
                        )

                    validation_error = result.get(
                        "message",
                        "Prediction could not be completed.",
                    )

            except Exception:
                app.logger.exception(
                    "CSV prediction failed"
                )

                validation_error = (
                    "Error reading or processing the input file. "
                    "Please check its format and try again."
                )

        # -------------------------------------------------------------
        # MANUAL GENOTYPE INPUT
        # -------------------------------------------------------------

        elif input_type == "manual":
            try:
                row_data = {}

                for snp in expected_snps:
                    value = request.form.get(
                        f"snp_{snp}",
                        "",
                    ).strip().upper()

                    row_data[snp] = value or "00"

                manual_df = pd.DataFrame([row_data])

                result = prediction_engine.predict_dataframe(
                    manual_df
                )

                if result.get("status") == "success":
                    LATEST_PREDICTION = result

                    save_assessment_history(
                        session["user"]["email"],
                        "Individual SNP Profile",
                    )

                    return redirect(
                        url_for("prediction_results")
                    )

                validation_error = result.get(
                    "message",
                    "Prediction could not be completed.",
                )

            except Exception:
                app.logger.exception(
                    "Manual prediction failed"
                )

                validation_error = (
                    "Error processing manual input. "
                    "Please check the genotype values and try again."
                )

    return render_template(
        "genetic_input.html",
        artifacts_ready=artifacts_ready,
        expected_snps=expected_snps,
        validation_error=validation_error,
        current_user=session.get("user"),
    )


# =========================================================================
# PREDICTION RESULTS
# =========================================================================

@app.route("/results")
@login_required
def prediction_results():
    """
    Display the latest prediction and the saved evaluation metrics.

    The metrics come from the same evaluation report used by the
    Model Performance page, keeping both pages consistent.
    """
    return render_template(
        "prediction_results.html",
        prediction=LATEST_PREDICTION,
        metrics=get_evaluation_metrics_data(),
        artifacts_ready=prediction_engine.artifacts_available(),
        current_user=session.get("user"),
    )


# =========================================================================
# DOWNLOAD PREDICTION RESULTS
# =========================================================================

@app.route("/results/download-csv")
@login_required
def download_prediction_csv():
    """Download the latest prediction results as CSV."""
    if (
        not LATEST_PREDICTION
        or "predictions" not in LATEST_PREDICTION
    ):
        flash(
            "No prediction data available to export.",
            "warning",
        )

        return redirect(
            url_for("prediction_results")
        )

    output = io.BytesIO()

    pd.DataFrame(
        LATEST_PREDICTION["predictions"]
    ).to_csv(
        output,
        index=False,
    )

    output.seek(0)

    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name=(
            "generisk_ai_hypertension_predictions.csv"
        ),
    )


# =========================================================================
# MODEL PERFORMANCE
# =========================================================================

@app.route("/performance")
@login_required
def model_performance():
    """Display model metrics, GA history, and sampling comparison."""
    return render_template(
        "model_performance.html",
        metrics=get_evaluation_metrics_data(),
        ga_history=get_ga_history_data(),
        sampling_comparison=get_sampling_comparison_data(),
        artifacts_ready=prediction_engine.artifacts_available(),
        current_user=session.get("user"),
    )


# =========================================================================
# ABOUT PAGE
# =========================================================================

@app.route("/about")
@login_required
def about():
    """Display information about the research system."""
    return render_template(
        "about.html",
        current_user=session.get("user"),
    )


# =========================================================================
# SYSTEM HEALTH API
# =========================================================================

@app.route("/api/health")
def api_health():
    """Return application health and model availability."""
    return jsonify({
        "status": "healthy",
        "dataset_present": DATASET_PATH.is_file(),
        "artifacts_available": prediction_engine.artifacts_available(),
    })


# =========================================================================
# ADMIN CONSOLE DASHBOARD
# =========================================================================

@app.route("/admin", methods=["GET"])
@app.route("/admin/dashboard", methods=["GET"])
@admin_required
def admin_dashboard():
    """Render the main administrative overview dashboard."""
    user_counts = auth.count_users()
    dataset_summary = get_dataset_summary_data()
    metrics = get_evaluation_metrics_data()
    artifacts_ready = prediction_engine.artifacts_available()

    return render_template(
        "admin/dashboard.html",
        user_counts=user_counts,
        dataset_present=DATASET_PATH.is_file(),
        dataset_summary=dataset_summary,
        metrics=metrics,
        artifacts_ready=artifacts_ready,
        current_user=session.get("user"),
    )


# =========================================================================
# ADMIN USER MANAGEMENT
# =========================================================================

@app.route("/admin/users", methods=["GET"])
@admin_required
def admin_users():
    """Render the user governance management panel with search and filtering."""
    query = request.args.get("q", "").strip()
    role_filter = request.args.get("role", "all").strip().lower()
    status_filter = request.args.get("status", "all").strip().lower()

    # Retrieve all users (strictly sanitized, zero password hashes)
    all_users = auth.get_all_users(sanitized=True)
    filtered = []

    for u in all_users:
        # Search query matching name or email
        if query:
            q_lower = query.lower()
            name_match = q_lower in u.get("name", "").lower()
            email_match = q_lower in u.get("email", "").lower()
            if not (name_match or email_match):
                continue

        # Role filter
        if role_filter in ("admin", "user"):
            if u.get("role") != role_filter:
                continue

        # Status filter
        if status_filter == "active":
            if not u.get("is_active", True):
                continue
        elif status_filter == "disabled":
            if u.get("is_active", True):
                continue

        filtered.append(u)

    user_counts = auth.count_users()

    return render_template(
        "admin/users.html",
        users=filtered,
        user_counts=user_counts,
        pending_admin_requests=auth.get_pending_admin_requests(),
        search_query=query,
        role_filter=role_filter,
        status_filter=status_filter,
        current_user=session.get("user"),
    )


@app.route("/admin/users/approve-admin", methods=["POST"])
@admin_required
@admin_csrf_required
def admin_approve_admin_request():
    """Approve a pending admin access request."""
    email = request.form.get("email", "").strip().lower()
    target_user = auth.get_user_by_email(email, sanitized=True)
    if not target_user:
        flash(f"User '{email}' not found.", "danger")
        return redirect(url_for("admin_users"))

    success, msg = auth.approve_admin_request(email)
    flash(msg, "success" if success else "danger")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/deny-admin", methods=["POST"])
@admin_required
@admin_csrf_required
def admin_deny_admin_request():
    """Deny a pending admin access request, keeping researcher role."""
    email = request.form.get("email", "").strip().lower()
    target_user = auth.get_user_by_email(email, sanitized=True)
    if not target_user:
        flash(f"User '{email}' not found.", "danger")
        return redirect(url_for("admin_users"))

    success, msg = auth.deny_admin_request(email)
    flash(msg, "info" if success else "danger")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/role", methods=["POST"])
@admin_required
@admin_csrf_required
def admin_update_user_role():
    """Promote a researcher to admin or demote an admin to researcher."""
    email = request.form.get("email", "").strip().lower()
    new_role = request.form.get("role", "").strip().lower()

    if new_role not in ("admin", "user"):
        flash("Invalid role specified. Must be 'admin' or 'user'.", "danger")
        return redirect(url_for("admin_users"))

    target_user = auth.get_user_by_email(email, sanitized=True)
    if not target_user:
        flash(f"User '{email}' not found.", "danger")
        return redirect(url_for("admin_users"))

    # Protect against demoting the last active administrator
    if target_user.get("role") == "admin" and new_role == "user":
        if target_user.get("is_active", True) and auth.count_active_admins() <= 1:
            flash(
                "Action rejected: Cannot demote the last remaining active administrator account.",
                "danger",
            )
            return redirect(url_for("admin_users"))

    success, msg = auth.set_user_role(email, new_role)
    if success:
        # If the currently logged-in admin just demoted themselves, update session
        current_admin = session.get("user", {}).get("email", "").lower()
        if email == current_admin and new_role != "admin":
            session["user"]["role"] = new_role
            session.modified = True
        flash(f"User role updated: {msg}", "success")
    else:
        flash(f"Failed to update user role: {msg}", "danger")

    return redirect(url_for("admin_users"))


@app.route("/admin/users/status", methods=["POST"])
@admin_required
@admin_csrf_required
def admin_update_user_status():
    """Enable or disable a user account."""
    email = request.form.get("email", "").strip().lower()
    status_str = request.form.get("status", "").strip().lower()

    if status_str not in ("active", "disabled"):
        flash("Invalid account status specified. Must be 'active' or 'disabled'.", "danger")
        return redirect(url_for("admin_users"))

    target_user = auth.get_user_by_email(email, sanitized=True)
    if not target_user:
        flash(f"User '{email}' not found.", "danger")
        return redirect(url_for("admin_users"))

    current_admin = session.get("user", {}).get("email", "").lower()

    # Prevent an administrator from disabling their own account
    if email == current_admin and status_str == "disabled":
        flash("Action rejected: Administrators cannot disable their own account.", "danger")
        return redirect(url_for("admin_users"))

    # Protect against disabling the last active administrator
    if (
        target_user.get("role") == "admin"
        and target_user.get("is_active", True)
        and status_str == "disabled"
    ):
        if auth.count_active_admins() <= 1:
            flash(
                "Action rejected: Cannot disable the last remaining active administrator account.",
                "danger",
            )
            return redirect(url_for("admin_users"))

    is_active = (status_str == "active")
    success, msg = auth.toggle_user_status(email, is_active)
    if success:
        flash(f"Account status updated: {msg}", "success")
    else:
        flash(f"Failed to update account status: {msg}", "danger")

    return redirect(url_for("admin_users"))


# =========================================================================
# ADMIN DATASET VALIDATION
# =========================================================================

@app.route("/admin/dataset", methods=["GET"])
@admin_required
def admin_dataset():
    """Render the Dataset Validation & Quality Audit governance panel."""
    validator = DatasetValidator()
    report = validator.validate()
    user_counts = auth.count_users()

    return render_template(
        "admin/dataset.html",
        dataset=report,
        user_counts=user_counts,
        current_user=session.get("user"),
    )


# =========================================================================
# ADMIN MODEL & WEIGHTS
# =========================================================================

@app.route("/admin/models", methods=["GET"])
@admin_required
def admin_models():
    """Render the dedicated Model & Weights administration page."""
    user_counts = auth.count_users()
    metrics = get_evaluation_metrics_data()
    artifacts_ready = prediction_engine.artifacts_available()
    schema_feature_count = get_schema_feature_count()

    return render_template(
        "admin/models.html",
        user_counts=user_counts,
        metrics=metrics,
        artifacts_ready=artifacts_ready,
        schema_feature_count=schema_feature_count,
        current_user=session.get("user"),
    )


# =========================================================================
# ADMIN PIPELINE STATUS
# =========================================================================

@app.route("/admin/pipeline", methods=["GET"])
@admin_required
def admin_pipeline():
    """Render the dedicated ML Pipeline Status monitoring page."""
    user_counts = auth.count_users()
    dataset_summary = get_dataset_summary_data()
    metrics = get_evaluation_metrics_data()
    artifacts_ready = prediction_engine.artifacts_available()

    return render_template(
        "admin/pipeline.html",
        user_counts=user_counts,
        dataset_summary=dataset_summary,
        metrics=metrics,
        artifacts_ready=artifacts_ready,
        current_user=session.get("user"),
    )


# =========================================================================
# ADMIN AUTHORIZATION VERIFICATION ENDPOINT
# =========================================================================

@app.route("/admin/ping", methods=["GET", "POST"])
@admin_required
@admin_csrf_required
def admin_ping():
    """Internal ping endpoint to verify admin authorization and CSRF validation."""
    return jsonify({
        "status": "authorized",
        "message": "Admin authorization and verification passed.",
        "user": session.get("user", {}).get("email"),
    })


# =========================================================================
# ERROR HANDLERS
# =========================================================================

@app.errorhandler(400)
def bad_request(error):
    """Render the custom bad request / CSRF error page."""
    return render_template("400.html"), 400


@app.errorhandler(403)
def access_forbidden(error):
    """Render the custom access forbidden page."""
    return render_template("403.html"), 403


@app.errorhandler(404)
def page_not_found(error):
    """Render the custom not-found page."""
    return render_template("404.html"), 404


# =========================================================================
# RUN APPLICATION
# =========================================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )
