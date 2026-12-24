"""Raw-data validation.

Validates the ATLAS Higgs dataset before any modelling: schema, missing-value
pattern of the -999 sentinel, jet-integrity consistency with ``PRI_jet_num``,
target values, and physical value domains. Writes a JSON report to
``artifacts/validation_reports/validation_reports.json``.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

from programs.utils.config import as_config, default_config_path, project_path

logger = logging.getLogger(__name__)


class Validator:
    def __init__(self, config_or_path: Union[str, Path, Dict[str, Any]]):
        self.config = as_config(config_or_path)
        self.raw_path = project_path(self.config, self.config["paths"]["raw_data"])
        self.validation_dir = project_path(
            self.config, self.config["paths"]["validation_report"]
        )
        self.validation_dir.mkdir(parents=True, exist_ok=True)

        self.event = self.config["data"]["event"]
        self.target = self.config["data"]["target"]
        self.subleading = self.config["data"]["columns_with_subleading_jets"]
        self.leading = self.config["data"]["columns_with_leading_jets"]
        self.categorical = self.config["data"]["categorical_columns"]
        self.angular_cols = self.config["data"]["angular_features"]

    def compute_file_hash(self) -> str:
        sha256 = hashlib.sha256()
        with open(self.raw_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]

    def validate_csv_encoding(self) -> bool:
        try:
            pd.read_csv(self.raw_path, encoding="utf-8", nrows=5)
            return True
        except (UnicodeDecodeError, pd.errors.ParserError, OSError) as exc:
            logger.error(f"FAIL: could not read raw CSV: {exc}")
            return False

    def load_raw_data(self) -> pd.DataFrame:
        if not self.validate_csv_encoding():
            raise ValueError(f"Raw data failed encoding check: {self.raw_path}")
        return pd.read_csv(self.raw_path, encoding="utf-8").replace(-999, np.nan)

    def validate_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        return {
            "n_rows": len(df),
            "n_columns": len(df.columns),
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        }

    def validate_missing(self, df: pd.DataFrame) -> Dict[str, Any]:
        missing = df.isna().sum()
        missing_pct = (missing / len(df) * 100).round(1)
        return {
            "missing_total": int(missing.sum()),
            "columns_with_nan": missing.to_dict(),
            "columns_with_nan_above_60pct": missing_pct[missing_pct > 60].to_dict(),
            "columns_with_nan_under_60pct": missing_pct[
                (missing_pct < 60) & (missing_pct > 0)
            ].to_dict(),
        }

    def validate_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        counts = df.groupby(self.event)[self.target].size()
        return {
            "unique_event": int(df[self.event].nunique()),
            "total_rows": int(len(df)),
            "duplicated_events": int((counts > 1).sum()),
        }

    def validate_jets_integrity(self, df: pd.DataFrame) -> Dict[str, Any]:
        leading_missing = df[self.leading].isna()
        subleading_missing = df[self.subleading].isna()
        # Leading-jet features must be missing exactly when PRI_jet_num < 1;
        # subleading-jet features exactly when PRI_jet_num < 2.
        leading_ok = bool(
            (leading_missing.all(axis=1) == (df["PRI_jet_num"] < 1)).all()
        )
        subleading_ok = bool(
            (subleading_missing.all(axis=1) == (df["PRI_jet_num"] < 2)).all()
        )
        leading_counts = leading_missing.sum().to_dict()
        subleading_counts = subleading_missing.sum().to_dict()
        balanced = len(set(leading_counts.values())) == 1 and len(
            set(subleading_counts.values())
        ) == 1
        passed = leading_ok and subleading_ok
        return {
            "jets_integrity_status": (
                "PASS: jet features are missing exactly when the jet count "
                "does not provide them."
                if passed
                else "FAIL: inconsistent jet feature missingness."
            ),
            "jets_count_distribution": {
                str(k): int(v) for k, v in df["PRI_jet_num"].value_counts().sort_index().items()
            },
            "leading_missing_consistency": leading_ok,
            "subleading_missing_consistency": subleading_ok,
            "missing_total": {**leading_counts, **subleading_counts},
            "balanced_missing_rows": bool(balanced),
        }

    def validate_target(self, df: pd.DataFrame) -> Dict[str, Any]:
        if self.target not in df.columns:
            return {"ERROR": f"target column {self.target} not found"}
        value_counts = df[self.target].value_counts()
        return {
            "value_counts": {str(k): int(v) for k, v in value_counts.items()},
            "valid_labels": sorted(str(v) for v in value_counts.index),
            "missing_values": int(df[self.target].isnull().sum()),
        }

    def validate_non_angular_positivity(self, df: pd.DataFrame) -> Dict[str, Any]:
        valid = df.drop(columns=self.categorical + self.angular_cols, errors="ignore")
        numeric = valid.select_dtypes(include=[np.number])
        negative_counts = (numeric < 0).sum()
        return {"columns_with_negative_values": negative_counts[
            negative_counts > 0
        ].to_dict()}

    def run_all_validations(self) -> Dict[str, Any]:
        df = self.load_raw_data()
        reports = {
            "hash_digest": self.compute_file_hash(),
            "encoding_verification": self.validate_csv_encoding(),
            "schema": self.validate_schema(df),
            "missing_values_confirmation": self.validate_missing(df),
            "duplicates_verification": self.validate_duplicates(df),
            "jets_integrity_confirmation": self.validate_jets_integrity(df),
            "target_verification": self.validate_target(df),
            "values_domain_validation": self.validate_non_angular_positivity(df),
        }
        reports_path = self.validation_dir / "validation_reports.json"
        with open(reports_path, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2, default=str)
        logger.info(f"Validation report saved to: {reports_path}")
        return reports


if __name__ == "__main__":
    import sys

    from programs.utils.logging import setup_logging

    setup_logging()
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_config_path()
    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)
    report = Validator(config_path).run_all_validations()
    jets = report["jets_integrity_confirmation"]
    logger.info("\n=== VALIDATION SUMMARY ===")
    logger.info(f"File hash: {report['hash_digest']}")
    logger.info(f"Rows: {report['schema']['n_rows']}")
    logger.info(f"Columns: {report['schema']['n_columns']}")
    logger.info(f"Missing values: {report['missing_values_confirmation']['missing_total']}")
    logger.info(f"Unique events: {report['duplicates_verification']['unique_event']}")
    logger.info(f"Jets integrity: {jets['jets_integrity_status']}")
    logger.info(f"Jet distribution: {jets['jets_count_distribution']}")
    logger.info(f"Target distribution: {report['target_verification']['value_counts']}")
