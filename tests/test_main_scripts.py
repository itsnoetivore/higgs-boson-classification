"""Behavior tests for the revised pipeline stages (small synthetic frames)."""

import joblib
import numpy as np
import pandas as pd
import pytest

from programs.main_scripts import Builder, Cleaner, Splitter, separate_features
from programs.utils.config import default_config_path, load_config
from programs.main_scripts.preprocess import build_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier


@pytest.fixture(scope="module")
def config():
    return load_config(default_config_path())


def make_frame(n=60, seed=37):
    rng = np.random.default_rng(seed)
    label = np.where(rng.random(n) < 0.34, "s", "b")
    return pd.DataFrame(
        {
            "EventId": np.arange(n),
            "DER_mass_MMC": rng.normal(120, 30, n),
            "DER_mass_vis": rng.normal(80, 20, n),
            "DER_mass_transverse_met_lep": rng.normal(50, 20, n),
            "DER_pt_h": rng.normal(50, 15, n),
            "DER_deltaeta_jet_jet": rng.normal(1.0, 0.4, n),
            "DER_mass_jet_jet": rng.normal(60, 20, n),
            "DER_prodeta_jet_jet": rng.normal(0.5, 0.3, n),
            "DER_deltar_tau_lep": rng.normal(2.0, 0.5, n),
            "DER_pt_tot": rng.normal(50, 15, n),
            "DER_sum_pt": rng.normal(150, 40, n),
            "DER_pt_ratio_lep_tau": rng.normal(1.2, 0.3, n),
            "DER_met_phi_centrality": rng.normal(0.0, 0.4, n),
            "DER_lep_eta_centrality": rng.normal(0.5, 0.2, n),
            "PRI_tau_pt": rng.normal(40, 10, n),
            "PRI_tau_eta": rng.normal(0.0, 0.8, n),
            "PRI_tau_phi": rng.uniform(-np.pi, np.pi, n),
            "PRI_lep_pt": rng.normal(40, 10, n),
            "PRI_lep_eta": rng.normal(0.0, 0.8, n),
            "PRI_lep_phi": rng.uniform(-np.pi, np.pi, n),
            "PRI_met": rng.normal(40, 15, n),
            "PRI_met_phi": rng.uniform(-np.pi, np.pi, n),
            "PRI_met_sumet": rng.normal(150, 40, n),
            "PRI_jet_num": rng.integers(0, 4, n),
            "PRI_jet_leading_pt": rng.normal(60, 20, n),
            "PRI_jet_leading_eta": rng.normal(0.0, 1.0, n),
            "PRI_jet_leading_phi": rng.uniform(-np.pi, np.pi, n),
            "PRI_jet_subleading_pt": rng.normal(40, 15, n),
            "PRI_jet_subleading_eta": rng.normal(0.0, 1.0, n),
            "PRI_jet_subleading_phi": rng.uniform(-np.pi, np.pi, n),
            "PRI_jet_all_pt": rng.normal(90, 25, n),
            "Weight": rng.uniform(0.001, 0.01, n),
            "Label": label,
            "KaggleSet": "t",
            "KaggleWeight": rng.uniform(0.001, 0.01, n),
        }
    )


def test_cleaner_converts_sentinel_only_in_configured_columns(config):
    df = make_frame(20)
    df.loc[0, "PRI_jet_subleading_pt"] = -999.0
    df.loc[1, "DER_mass_MMC"] = -999.0
    df.loc[2, "PRI_tau_eta"] = -999.0  # not a sentinel column: must stay untouched
    cleaned = Cleaner(config).run_functions(df)
    assert pd.isna(cleaned.loc[0, "PRI_jet_subleading_pt"])
    assert pd.isna(cleaned.loc[1, "DER_mass_MMC"])
    assert cleaned.loc[2, "PRI_tau_eta"] == -999.0
    assert set(cleaned["Label"].unique()) <= {0, 1}
    assert "KaggleSet" not in cleaned.columns


def test_builder_wraps_delta_phi_and_flags_jets(config):
    df = make_frame(4)
    df.loc[0, ["PRI_tau_phi", "PRI_lep_phi"]] = [3.0, -3.0]
    df.loc[0, "PRI_jet_num"] = 1
    df.loc[1, "PRI_jet_num"] = 3
    built = Builder(config).run_functions(df)
    # +3.0 and -3.0 are 0.283 rad apart on the circle, not 6.0.
    assert built.loc[0, "dphi_tau_lep"] == pytest.approx(0.283, abs=0.01)
    assert built.loc[0, "has_subleading_jet"] == 0
    assert built.loc[1, "has_subleading_jet"] == 1
    for col in ("dr_dijet", "zeppenfeld", "DER_mass_transverse_met_tau"):
        assert np.isfinite(built[col].dropna()).all()


def test_splitter_is_stratified_and_disjoint(config):
    df = make_frame(2000, seed=7)
    # Force an exact 50/50 label balance so share checks are deterministic.
    df["Label"] = ["s"] * 1000 + ["b"] * 1000
    splitter = Splitter(config)
    train, val, test = splitter.split_data(df)
    for part in (train, val, test):
        share = (part["Label"] == "s").mean()
        assert share == pytest.approx(0.5, abs=0.03)
    ids = [set(p["EventId"]) for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(df)


def test_separate_features_excludes_non_features(config):
    df = Builder(config).run_functions(Cleaner(config).run_functions(make_frame(30)))
    split = separate_features(df, config)
    for col in ("EventId", "Label", "Weight", "KaggleWeight", "KaggleSet"):
        assert col not in split["X"].columns
    assert len(split["X"]) == len(split["y"]) == len(split["sample_weight"]) == 30


def test_native_pipeline_handles_nan_and_roundtrips(config, tmp_path):
    df = Builder(config).run_functions(Cleaner(config).run_functions(make_frame(200)))
    df.loc[df.index[:40], "PRI_jet_subleading_pt"] = np.nan
    split = separate_features(df, config)
    X, y = split["X"], split["y"]
    model = HistGradientBoostingClassifier(max_iter=20, random_state=37)
    pipeline = build_pipeline(model, list(X.columns), config, imputation="native")
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.isfinite(proba).all()
    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipeline, path)
    reloaded = joblib.load(path)
    np.testing.assert_allclose(reloaded.predict_proba(X)[:, 1], proba)


def test_setup_logging_writes_to_configured_file(config, tmp_path):
    import logging

    from programs.utils.logging import get_logger, setup_logging

    log_file = tmp_path / "pipeline.log"
    root = setup_logging(config, log_file=log_file)
    get_logger("tests").info("logging smoke message")
    for handler in root.handlers:
        handler.flush()
    assert "logging smoke message" in log_file.read_text(encoding="utf-8")
    # Avoid leaking handlers into other tests.
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root._higgs_pipeline_configured = False
    assert logging.getLogger().level is not None
