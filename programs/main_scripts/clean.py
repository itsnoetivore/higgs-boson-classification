"""Stateless cleaning.

Responsibilities (all vectorized, no fitted statistics, identical for every
split so this stage cannot leak):

- convert the ``-999`` sentinel to ``NaN`` in exactly the configured sentinel
  columns (structurally absent jet kinematics),
- encode the target (``"s" -> 1``, ``"b" -> 0``),
- coerce remaining object columns to numeric,
- apply physics sanity rules (negative momenta/masses become ``NaN``),
- assert ``EventId`` uniqueness and drop the ``KaggleSet`` provenance column.

Weights and identifiers are left in the frame here; ``preprocess`` separates
them from the feature matrix explicitly.
"""

from typing import Any, Dict

import numpy as np
import pandas as pd

SENTINEL = -999.0


class Cleaner:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.target = config["data"]["target"]
        self.event = config["data"]["event"]
        self.unused = config["data"].get("unused", "KaggleSet")
        self.sentinel_columns = list(config["data"]["sentinel_columns"])

    def sentinel_to_nan(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        present = [c for c in self.sentinel_columns if c in df.columns]
        df[present] = df[present].replace(SENTINEL, np.nan)
        return df

    def convert_types(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[self.target] = (df[self.target] == "s").astype(int)
        for col in df.select_dtypes(include=["object", "str"]).columns:
            if col == self.unused:
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def physics_sanity_checks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Negative momenta/masses are unphysical and become NaN.

        Signed quantities (angles, pseudorapidities, centralities, eta
        differences) are legitimately negative and are not touched.
        """
        df = df.copy()
        candidates = [
            c
            for c in df.columns
            if c.endswith("_pt")
            or c.startswith("DER_mass")
            or c in ("PRI_met", "PRI_met_sumet", "PRI_jet_all_pt")
        ]
        for col in candidates:
            df.loc[df[col] < 0, col] = np.nan
        return df

    def remove_noises(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df[self.event].duplicated().any():
            raise ValueError("Duplicated EventId values found; refusing to drop rows silently.")
        return df.drop(columns=[self.unused], errors="ignore")

    def run_functions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.sentinel_to_nan(df)
        df = self.convert_types(df)
        df = self.physics_sanity_checks(df)
        df = self.remove_noises(df)
        return df


def run_cleaner(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    return Cleaner(config).run_functions(df)
