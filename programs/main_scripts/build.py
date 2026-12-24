"""Vectorized physics feature engineering (stateless).

All features are pure functions of columns already present, so applying this
stage identically to train/validation/test cannot leak statistics. Missing
jet kinematics propagate as NaN, which native tree models handle directly.

Feature notes:
- Every azimuthal difference uses the wrapped ``atan2(sin, cos)`` form, so
  angles near +/-pi are measured the short way around the circle.
- Divisions are guarded (zero denominators become NaN, never inf).
"""

from typing import Any, Dict

import numpy as np
import pandas as pd


def delta_phi(phi_a: pd.Series, phi_b: pd.Series) -> pd.Series:
    """Smallest absolute azimuthal angle between two directions, in [0, pi]."""
    return np.abs(np.arctan2(np.sin(phi_a - phi_b), np.cos(phi_a - phi_b)))


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


class Builder:
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def create_jet_system(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["has_leading_jet"] = (df["PRI_jet_num"] >= 1).astype(int)
        df["has_subleading_jet"] = (df["PRI_jet_num"] >= 2).astype(int)
        df["jet_ht"] = df["PRI_jet_leading_pt"] + df["PRI_jet_subleading_pt"]
        df["dphi_jets"] = delta_phi(df["PRI_jet_leading_phi"], df["PRI_jet_subleading_phi"])
        df["dr_dijet"] = np.sqrt(df["DER_deltaeta_jet_jet"] ** 2 + df["dphi_jets"] ** 2)
        mean_jet_eta = (df["PRI_jet_leading_eta"] + df["PRI_jet_subleading_eta"]) / 2
        df["zeppenfeld"] = _safe_divide(
            (df["PRI_lep_eta"] - mean_jet_eta).abs(), df["DER_deltaeta_jet_jet"]
        )
        return df

    def create_tau_lepton_kinematics(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["dphi_tau_lep"] = delta_phi(df["PRI_tau_phi"], df["PRI_lep_phi"])
        df["deta_tau_lep"] = (df["PRI_tau_eta"] - df["PRI_lep_eta"]).abs()
        df["pt_ratio_tau_lep"] = _safe_divide(df["PRI_tau_pt"], df["PRI_lep_pt"])
        return df

    def create_met_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["dphi_met_lep"] = delta_phi(df["PRI_met_phi"], df["PRI_lep_phi"])
        df["dphi_met_tau"] = delta_phi(df["PRI_met_phi"], df["PRI_tau_phi"])
        transverse_mass_sq = (
            2 * df["PRI_tau_pt"] * df["PRI_met"] * (1 - np.cos(df["dphi_met_tau"]))
        )
        df["DER_mass_transverse_met_tau"] = np.sqrt(transverse_mass_sq.clip(lower=0))
        df["met_significance"] = _safe_divide(
            df["PRI_met"], np.sqrt(df["PRI_met_sumet"].clip(lower=0))
        )
        df["ratio_met_sumet"] = _safe_divide(df["PRI_met"], df["PRI_met_sumet"])
        df["ratio_pth_met"] = _safe_divide(df["DER_pt_h"], df["PRI_met"])
        return df

    def run_functions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.create_jet_system(df)
        df = self.create_tau_lepton_kinematics(df)
        df = self.create_met_features(df)
        return df


def run_builder(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    return Builder(config).run_functions(df)
