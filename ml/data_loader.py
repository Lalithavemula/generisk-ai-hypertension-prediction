"""
Data loading and schema validation module.
Inspects CSV files, verifies sample count, checks missing values, detects identifiers and targets,
and enforces strict exclusion of rs699 to prevent target leakage.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd

from config import (
    DATASET_PATH,
    TARGET_COLUMN_CANDIDATES,
    IDENTIFIER_CANDIDATES,
    LEAKAGE_COLUMNS,
    MISSING_VALUE_MARKERS,
    RANDOM_STATE
)


class SchemaValidationError(Exception):
    """Raised when the uploaded or target dataset fails schema requirements."""
    pass


class DatasetLoader:
    def __init__(self, dataset_path: Optional[Path] = None):
        self.dataset_path = Path(dataset_path) if dataset_path else DATASET_PATH
        self.df: Optional[pd.DataFrame] = None
        self.target_column: Optional[str] = None
        self.id_column: Optional[str] = None
        self.predictor_columns: List[str] = []
        self.leakage_columns_found: List[str] = []

    def file_exists(self) -> bool:
        """Checks whether the dataset CSV file exists on disk."""
        return self.dataset_path.is_file()

    def load_and_inspect(self) -> Dict[str, Any]:
        """
        Loads the CSV and performs full schema inspection without modifying the original data.
        Returns a dictionary of validated metadata and summary statistics.
        """
        if not self.file_exists():
            return {
                "status": "missing",
                "message": f"Dataset file not found at {self.dataset_path}. Please place your research CSV in data/",
                "file_path": str(self.dataset_path)
            }

        # Build the genotype NA marker list (defence-in-depth: "0"/"0.0" excluded
        # even if accidentally re-added to MISSING_VALUE_MARKERS in config).
        genotype_na_markers = [m for m in MISSING_VALUE_MARKERS if str(m).strip() not in ("0", "0.0")]

        # Root-cause fix: use a per-column na_values dict instead of a global list.
        #
        # When a global na_values list is passed, pandas' C parser coerces each marker
        # to the dtype of the column being parsed.  The target column is inferred as
        # int64 (only "0" and "1").  The marker "00" coerces to integer 0, which equals
        # the binary label 0, so all 635 Control samples silently become NaN — even
        # though the string "0" is not in the markers list.
        #
        # Fix: read the column names first (a single fast header-only read with nrows=0),
        # then build a dict that passes the genotype marker list to every SNP column and
        # an EMPTY list to the target and identifier columns.  keep_default_na=True (the
        # default) is preserved so pandas' built-in empty-string handling still applies
        # to all columns; only the custom genotype markers are column-scoped.
        _header_cols = pd.read_csv(self.dataset_path, nrows=0).columns.tolist()

        _protected: set = set()
        for _cand in list(TARGET_COLUMN_CANDIDATES) + list(IDENTIFIER_CANDIDATES):
            for _col in _header_cols:
                if _col.lower() == _cand.lower():
                    _protected.add(_col)

        _na_dict = {
            col: ([] if col in _protected else genotype_na_markers)
            for col in _header_cols
        }
        self.df = pd.read_csv(self.dataset_path, na_values=_na_dict, low_memory=False)

        num_rows, num_cols = self.df.shape
        columns = list(self.df.columns)

        # 1. Identify Target Column
        detected_target = None
        for cand in TARGET_COLUMN_CANDIDATES:
            matches = [c for c in columns if c.lower() == cand.lower()]
            if matches:
                detected_target = matches[0]
                break

        # If not explicitly named 'target'/'risk', check if rs699 is present as the raw column
        rs699_candidates = [c for c in columns if c.lower() in [l.lower() for l in LEAKAGE_COLUMNS]]
        self.leakage_columns_found = rs699_candidates

        # 2. Identify Identifier Column
        detected_id = None
        for cand in IDENTIFIER_CANDIDATES:
            matches = [c for c in columns if c.lower() == cand.lower()]
            if matches:
                detected_id = matches[0]
                break

        self.target_column = detected_target
        self.id_column = detected_id

        # 3. Determine Predictor Columns (Exclude target, identifier, and rs699 leakage columns)
        excluded = set()
        if self.target_column:
            excluded.add(self.target_column)
        if self.id_column:
            excluded.add(self.id_column)
        for leak in self.leakage_columns_found:
            excluded.add(leak)

        self.predictor_columns = [c for c in columns if c not in excluded]

        # 4. Check Missingness and Duplicates
        # Compute isna() once (2051×4587 bool scan) and reuse the result.
        # Using .values.sum() (NumPy) is faster than chaining two pandas reductions.
        # The per-column breakdown is omitted: it was never placed in the returned
        # summary dict, so computing a 4,587-element dict on every load was wasted work.
        isna_mask = self.df.isna()
        total_missing_cells = int(isna_mask.values.sum())

        # Duplicate check: compare on the sample-identifier column only.
        # Hashing all 4,587 SNP columns per row is very expensive at this width.
        # Checking rsid uniqueness is the scientifically correct check (a sample
        # appears twice iff its identifier is duplicated).
        # Falls back to full-row comparison only when no identifier column is detected.
        if self.id_column and self.id_column in self.df.columns:
            duplicate_rows = int(self.df[self.id_column].duplicated().sum())
        else:
            duplicate_rows = int(self.df.duplicated().sum())

        # 5. Target Distribution if target exists
        target_distribution = {}
        if self.target_column and self.target_column in self.df.columns:
            target_distribution = self.df[self.target_column].value_counts(dropna=False).to_dict()
            # Convert keys to string for JSON serialization
            target_distribution = {str(k): int(v) for k, v in target_distribution.items()}

        summary = {
            "status": "loaded",
            "file_path": str(self.dataset_path),
            "num_samples": num_rows,
            "total_columns": num_cols,
            "num_predictors": len(self.predictor_columns),
            "target_column": self.target_column,
            "id_column": self.id_column,
            "leakage_columns_excluded": self.leakage_columns_found,
            "duplicate_rows": duplicate_rows,
            "total_missing_values": total_missing_cells,
            "target_distribution": target_distribution,
            "sample_columns_preview": columns[:15]
        }
        return summary

    def get_feature_matrix_and_target(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Extracts predictors X and target y, enforcing complete rs699 and ID exclusion.
        Raises SchemaValidationError if requirements are not met.
        """
        if self.df is None:
            self.load_and_inspect()

        if self.df is None or self.df.empty:
            raise SchemaValidationError("Dataset could not be loaded or is empty.")

        if not self.target_column:
            raise SchemaValidationError(
                "No explicit target column found in the dataset. "
                "The pipeline requires a validated ground-truth target column (e.g., 'target' with 0=Control, 1=Case). "
                "Heuristic derivation from rs699 is disabled to prevent target leakage and unverified labeling."
            )

        y = self.df[self.target_column].copy()

        # Enforce exclusion of rs699 and identifiers
        X = self.df[self.predictor_columns].copy()

        # Double check: Assert target and identifiers are NEVER in X
        if self.target_column in X.columns:
            raise SchemaValidationError(f"Target leakage violation: '{self.target_column}' found inside predictor matrix.")
        if self.id_column and self.id_column in X.columns:
            raise SchemaValidationError(f"Identifier leakage violation: '{self.id_column}' found inside predictor matrix.")

        # Double check: Assert rs699 is NEVER in X
        for col in X.columns:
            if col.lower() in [l.lower() for l in LEAKAGE_COLUMNS]:
                raise SchemaValidationError(f"Target leakage violation: {col} found inside predictor matrix.")

        return X, y

    def get_preview(self, page: int = 1, page_size: int = 20) -> Dict[str, Any]:
        """Returns paginated rows for the web interface."""
        if self.df is None:
            summary = self.load_and_inspect()
            if summary.get("status") == "missing":
                return {"status": "missing", "data": [], "total_pages": 0, "current_page": page}

        total_rows = len(self.df)
        total_pages = max(1, (total_rows + page_size - 1) // page_size)
        current_page = max(1, min(page, total_pages))
        start_idx = (current_page - 1) * page_size
        end_idx = min(start_idx + page_size, total_rows)

        preview_df = self.df.iloc[start_idx:end_idx].copy()
        # Convert NaN to None for JSON compatibility
        preview_df = preview_df.replace({np.nan: None})

        return {
            "status": "loaded",
            "data": preview_df.to_dict(orient="records"),
            "columns": list(self.df.columns),
            "total_rows": total_rows,
            "total_pages": total_pages,
            "current_page": current_page,
            "page_size": page_size
        }
