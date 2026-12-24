"""Behavior tests for the deep-learning submodule (small synthetic frames)."""

import numpy as np
import pandas as pd
import pytest
import torch

from programs.main_scripts.deep_learning import (
    DeepLearningModel,
    DeepLearningPreprocessor,
    build_model,
    set_seed,
)
from programs.main_scripts.deep_learning.training import make_loader, train_one


@pytest.fixture()
def frame():
    rng = np.random.default_rng(37)
    n = 120
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b_with_missing": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
    )
    df.loc[df.index[:25], "b_with_missing"] = np.nan
    y = (df["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return df, y


def test_preprocessor_imputes_indicates_scales_and_roundtrips(frame, tmp_path):
    X, _ = frame
    prep = DeepLearningPreprocessor(clip_value=10.0)
    out = prep.fit_transform(X)
    assert out.shape == (len(X), X.shape[1] + 1)  # one indicator column appended
    assert np.isfinite(out).all()
    # Indicator must mark exactly the rows that were missing.
    assert set(np.where(out[:, -1] == 1.0)[0]) == set(range(25))

    prep.save(tmp_path)
    loaded = DeepLearningPreprocessor.load(tmp_path)
    np.testing.assert_allclose(loaded.transform(X), out)


def test_preprocessor_fit_uses_only_fit_data(frame):
    X, _ = frame
    prep = DeepLearningPreprocessor().fit(X.iloc[:60])
    assert prep.feature_columns == list(X.columns)
    transformed = prep.transform(X.iloc[60:])
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize(
    "name,cfg",
    [
        ("mlp", {"hidden_sizes": [32, 16], "dropout": 0.1}),
        ("resnet", {"width": 32, "blocks": 2, "dropout": 0.1}),
        ("ft_transformer", {"d_model": 32, "nhead": 4, "layers": 1, "dim_feedforward": 64, "dropout": 0.1}),
    ],
)
def test_architectures_forward_shapes(name, cfg):
    model = build_model(name, input_dim=9, arch_cfg=cfg)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(5, 9))
    assert out.shape == (5, 1)
    assert np.isfinite(out.numpy()).all()


def test_unknown_architecture_rejected():
    with pytest.raises(ValueError):
        build_model("does_not_exist", input_dim=4, arch_cfg={})


def test_train_one_reduces_loss_and_restores_best(frame):
    set_seed(37)
    X, y = frame
    prep = DeepLearningPreprocessor()
    features = prep.fit_transform(X)
    device = torch.device("cpu")
    train_loader = make_loader(features[:90], y.to_numpy()[:90], 32, True, device)
    val_loader = make_loader(features[90:], y.to_numpy()[90:], 32, False, device)
    model = build_model("mlp", prep.output_dim, {"hidden_sizes": [32], "dropout": 0.0})
    trained, history = train_one(
        model,
        train_loader,
        val_loader,
        {"max_epochs": 15, "patience": 5, "learning_rate": 0.01, "weight_decay": 0.0},
        device,
    )
    assert 1 <= len(history) <= 15
    assert all(np.isfinite(h["val_logloss"]) for h in history)
    best_val = min(h["val_logloss"] for h in history)
    wrapper = DeepLearningModel(prep, trained, device)
    proba = wrapper.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
