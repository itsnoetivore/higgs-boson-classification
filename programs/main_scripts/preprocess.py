"""Feature separation and per-model pipeline construction.

Two responsibilities:

1. ``prepare_data`` / ``separate_features``: clean and featurize each split
   (stateless transforms), then split columns into the feature matrix ``X``,
   the target ``y``, and sidecar weights. Identity/provenance columns and
   both weight columns are excluded from ``X`` by construction and asserted
   absent, so they can never leak into a model.

2. ``build_pipeline``: wrap a model in a fitted-on-train preprocessing step.
   Booster families keep NaN natively (``imputation="native"``); an optional
   experiment imputes only ``DER_mass_MMC`` (median + missing indicator) for
   them. Random forest uses median imputation with indicators on all
   columns. Because preprocessing lives inside the sklearn ``Pipeline``,
   cross-validation refits it per fold and the saved artifact is complete.
"""

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .build import run_builder
from .clean import run_cleaner
from programs.utils.config import project_path

DER_MASS_MMC = "DER_mass_MMC"


def separate_features(df: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, Any]:
    """Split a cleaned/featurized frame into X, y, and sidecar weights."""
    data_cfg = config["data"]
    target = data_cfg["target"]
    non_features = set(data_cfg["non_feature_columns"])
    X = df.drop(columns=[c for c in non_features if c in df.columns]).copy()
    forbidden = set(X.columns) & (non_features - {target})
    if forbidden:
        raise ValueError(f"Non-feature columns leaked into X: {sorted(forbidden)}")
    return {
        "X": X,
        "y": df[target].astype(int),
        "sample_weight": df[data_cfg["weight_column"]].astype(float),
        "kaggle_weight": df[data_cfg["kaggle_weight_column"]].astype(float),
        "event_id": df[data_cfg["event"]],
    }


def build_pipeline(model, feature_columns: List[str], config: Dict[str, Any], imputation: str = "native"):
    """Wrap ``model`` with the preprocessing implied by ``imputation``.

    - ``"native"``: pass NaN through (default for boosters), optionally with
      ``DER_mass_MMC`` imputed (median + indicator) when
      ``training.impute_der_mass_mmc`` is true.
    - ``"median_indicator"``: median-impute every column and append
      missingness indicators (for models without native NaN support).
    """
    if imputation == "median_indicator":
        steps = [
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True),
            ),
            ("model", model),
        ]
        return Pipeline(steps)
    if imputation != "native":
        raise ValueError(f"Unknown imputation strategy: {imputation!r}")

    if config.get("training", {}).get("impute_der_mass_mmc", False) and DER_MASS_MMC in feature_columns:
        rest = [c for c in feature_columns if c != DER_MASS_MMC]
        preprocessor = ColumnTransformer(
            [
                (
                    "der_mass_mmc",
                    SimpleImputer(strategy="median", add_indicator=True),
                    [DER_MASS_MMC],
                ),
                ("rest", "passthrough", rest),
            ]
        )
        return Pipeline([("preprocessor", preprocessor), ("model", model)])
    return Pipeline([("model", model)])


def prepare_data(config: Dict[str, Any], train_path, val_path, test_path) -> Dict[str, Dict[str, Any]]:
    """Clean, featurize, and separate each split. No fitted statistics here."""
    prepared: Dict[str, Dict[str, Any]] = {}
    for name, path in [("train", train_path), ("val", val_path), ("test", test_path)]:
        df = pd.read_csv(path)
        df = run_cleaner(df, config)
        df = run_builder(df, config)
        prepared[name] = separate_features(df, config)
    return prepared


def prepare_data_from_config(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    split_dir = project_path(config, config["paths"]["splitted_data"])
    return prepare_data(
        config,
        split_dir / "train.csv",
        split_dir / "val.csv",
        split_dir / "test.csv",
    )
