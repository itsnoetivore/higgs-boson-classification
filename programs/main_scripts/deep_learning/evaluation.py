"""Deep-learning evaluation glue.

Wraps a trained PyTorch model behind the ``predict_proba`` interface the
shared ``Evaluator`` expects, optionally fits a temperature on validation
logits for calibration, and adds DL-specific reporting (unweighted metrics
for apples-to-apples comparison with the tree metadata, per-jet breakdown,
and a probability-averaging ensemble that is only kept when it wins on
validation). All weighted metrics, AMS threshold selection, and plots come
from ``programs.main_scripts.evaluate``.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from ..evaluate import Evaluator, ams_metric, best_ams_threshold, compute_metrics
from .models import build_model
from .preprocessing import DeepLearningPreprocessor
from .training import get_device

logger = logging.getLogger(__name__)


class DeepLearningModel:
    """Inference wrapper: DataFrame in, ``[P(background), P(signal)]`` out."""

    def __init__(self, preprocessor: DeepLearningPreprocessor, model: torch.nn.Module,
                 device, temperature: float = 1.0):
        self.preprocessor = preprocessor
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.temperature = float(temperature)

    @torch.no_grad()
    def predict_logits(self, X: pd.DataFrame, batch_size: int = 8192) -> np.ndarray:
        features = self.preprocessor.transform(X)
        logits = []
        for start in range(0, len(features), int(batch_size)):
            batch = torch.from_numpy(features[start:start + int(batch_size)]).to(self.device)
            logits.append(self.model(batch).cpu().numpy().ravel())
        return np.concatenate(logits) if logits else np.empty(0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        logits = self.predict_logits(X) / max(self.temperature, 1e-6)
        signal = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - signal, signal])


class AveragingEnsemble:
    """Soft-voting ensemble over DeepLearningModel wrappers."""

    def __init__(self, members: List[DeepLearningModel]):
        self.members = members

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.mean([member.predict_proba(X) for member in self.members], axis=0)
        return probs


def load_dl_models(config: Dict[str, Any], artifacts_dir, arch_names=None) -> Dict[str, DeepLearningModel]:
    artifacts_dir = Path(artifacts_dir)
    device = get_device(config)
    preprocessor = DeepLearningPreprocessor.load(artifacts_dir)
    dl_cfg = config.get("deep_learning", {})
    names = arch_names or dl_cfg.get("enabled_architectures", [])
    models: Dict[str, DeepLearningModel] = {}
    for arch in names:
        state_path = artifacts_dir / arch / "best_state.pt"
        if not state_path.exists():
            logger.warning(f"Skipping {arch}: no trained artifact at {state_path}")
            continue
        with open(artifacts_dir / arch / "model_config.json", encoding="utf-8") as f:
            meta = json.load(f)
        model = build_model(arch, int(meta["input_dim"]), dict(meta["model_params"]))
        state = torch.load(state_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()
        models[arch] = DeepLearningModel(preprocessor, model, device)
    if not models:
        raise FileNotFoundError(
            f"No trained deep-learning artifacts found under {artifacts_dir}. Run '--stage train' first."
        )
    return models


def fit_temperature(wrapper: DeepLearningModel, X_val: pd.DataFrame, y_val) -> float:
    logits = wrapper.predict_logits(X_val)
    labels = np.asarray(y_val, dtype=np.float64)

    def nll(temperature: float) -> float:
        scaled = logits / temperature
        # Numerically stable BCE on logits.
        return float(np.mean(np.logaddexp(0, scaled) - labels * scaled))

    result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    wrapper.temperature = float(result.x)
    return wrapper.temperature


def _jet_breakdown(wrapper, prepared_test, threshold: float, b_reg: float) -> Dict[str, Any]:
    X = prepared_test["X"]
    y = prepared_test["y"].to_numpy()
    weights = prepared_test["sample_weight"].to_numpy(dtype=float)
    proba = wrapper.predict_proba(X)[:, 1]
    breakdown = {}
    for jet_num in sorted(X["PRI_jet_num"].unique()):
        pos = np.where(X["PRI_jet_num"].to_numpy() == jet_num)[0]
        metrics = compute_metrics(y[pos], proba[pos], weights[pos], threshold)
        breakdown[str(int(jet_num))] = {
            "n_events": int(len(pos)),
            **metrics,
            "ams_threshold": ams_metric(y[pos], proba[pos], weights[pos], threshold, b_reg),
        }
    return breakdown


def evaluate_dl_models(config: Dict[str, Any], prepared: Dict[str, Any], artifacts_dir) -> Dict[str, Any]:
    artifacts_dir = Path(artifacts_dir)
    dl_cfg = config.get("deep_learning", {})
    b_reg = float(config.get("evaluation", {}).get("ams_b_reg", 10.0))
    wrappers = load_dl_models(config, artifacts_dir)

    calibrate = bool(dl_cfg.get("calibration", {}).get("temperature_scaling", True))
    temperatures = {}
    if calibrate:
        for name, wrapper in wrappers.items():
            temperatures[name] = fit_temperature(wrapper, prepared["val"]["X"], prepared["val"]["y"])
            logger.info(f"[{name}] temperature={temperatures[name]:.4f}")

    # Choose the ensemble candidate on validation weighted log-loss.
    val = prepared["val"]
    y_val = val["y"].to_numpy()
    w_val = val["sample_weight"].to_numpy(dtype=float)
    val_probs = {name: w.predict_proba(val["X"])[:, 1] for name, w in wrappers.items()}
    val_logloss = {
        name: compute_metrics(y_val, p, w_val, 0.5)["log_loss"] for name, p in val_probs.items()
    }
    best_single = min(val_logloss, key=val_logloss.get)

    ensemble = AveragingEnsemble(list(wrappers.values()))
    ensemble_val_logloss = compute_metrics(
        y_val, ensemble.predict_proba(val["X"])[:, 1], w_val, 0.5
    )["log_loss"]
    models_for_eval: Dict[str, Any] = dict(wrappers)
    ensemble_kept = len(wrappers) > 1 and ensemble_val_logloss <= val_logloss[best_single]
    if ensemble_kept:
        models_for_eval["ensemble_dl"] = ensemble
        best_name = "ensemble_dl"
    else:
        best_name = best_single
    logger.info(
        f"Best single by val weighted log-loss: {best_single} ({val_logloss[best_single]:.5f}); "
        f"ensemble val log-loss={ensemble_val_logloss:.5f} kept={ensemble_kept}"
    )

    evaluator = Evaluator(config, artifacts_dir=artifacts_dir)
    metrics = evaluator.evaluate(models_for_eval, prepared, best_name)

    # DL-specific extras, using unweighted metrics for comparison with tree metadata.
    ones_val = np.ones_like(w_val)
    test = prepared["test"]
    y_test = test["y"].to_numpy()
    w_test = test["sample_weight"].to_numpy(dtype=float)
    ones_test = np.ones_like(w_test)
    extras: Dict[str, Any] = {"temperatures": temperatures, "ensemble_kept": bool(ensemble_kept),
                              "best_single_by_val": best_single}
    for name, wrapper in models_for_eval.items():
        thr = metrics["models"][name]["validation"]["threshold"]
        extras[name] = {
            "unweighted_validation": compute_metrics(y_val, wrapper.predict_proba(val["X"])[:, 1], ones_val, thr),
            "unweighted_test": compute_metrics(y_test, wrapper.predict_proba(test["X"])[:, 1], ones_test, thr),
        }
    best_wrapper = models_for_eval[best_name]
    best_threshold = metrics["models"][best_name]["validation"]["threshold"]
    extras["jet_breakdown_test_best"] = _jet_breakdown(best_wrapper, test, best_threshold, b_reg)
    with open(artifacts_dir / "dl_metrics.json", "w", encoding="utf-8") as f:
        json.dump(extras, f, indent=2)
    logger.info(f"DL-specific metrics saved to {artifacts_dir / 'dl_metrics.json'}")
    return {**metrics, "dl_extras": extras}
