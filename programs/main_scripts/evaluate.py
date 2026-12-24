"""Evaluation of the selected top models.

Plots and metrics for the (at most five) persisted pipelines are written to
``artifacts/model_artifacts/plots/`` plus ``metrics.json`` in the same folder.

Protocol:
- Decision thresholds are chosen on validation data by maximising the
  weighted Approximate Median Significance (AMS) with the event ``Weight``.
- ROC/PR/calibration plots and the final metric table report the held-out
  test set at those validation-chosen thresholds. Test results never feed
  back into model or threshold selection.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from programs.utils.config import project_path

logger = logging.getLogger(__name__)


def ams_metric(y_true, proba, weights, threshold: float, b_reg: float = 10.0) -> float:
    """Weighted Approximate Median Significance at a probability threshold."""
    selected = proba >= threshold
    s = float(weights[selected & (y_true == 1)].sum())
    b = float(weights[selected & (y_true == 0)].sum())
    if s <= 0:
        return 0.0
    return float(np.sqrt(2 * ((s + b + b_reg) * np.log1p(s / (b + b_reg)) - s)))


def best_ams_threshold(y_true, proba, weights, b_reg: float = 10.0):
    thresholds = np.unique(np.quantile(proba, np.linspace(0.001, 0.999, 200)))
    scores = [ams_metric(y_true, proba, weights, t, b_reg) for t in thresholds]
    idx = int(np.argmax(scores))
    return float(thresholds[idx]), float(scores[idx]), thresholds, np.asarray(scores)


def compute_metrics(y_true, proba, weights, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    weights = np.asarray(weights, dtype=float)
    pred = (proba >= threshold).astype(int)
    return {
        "log_loss": float(log_loss(y_true, proba, sample_weight=weights)),
        "roc_auc": float(roc_auc_score(y_true, proba, sample_weight=weights)),
        "average_precision": float(
            average_precision_score(y_true, proba, sample_weight=weights)
        ),
        "accuracy_at_threshold": float(
            np.average(pred == y_true, weights=weights)
        ),
        "ams_at_threshold": ams_metric(y_true, proba, weights, threshold),
        "threshold": float(threshold),
    }


class Evaluator:
    def __init__(self, config: Dict[str, Any], artifacts_dir=None):
        self.config = config
        self.b_reg = float(config.get("evaluation", {}).get("ams_b_reg", 10.0))
        if artifacts_dir is None:
            self.artifacts_dir = project_path(config, config["paths"]["model_artifacts"])
        else:
            self.artifacts_dir = Path(artifacts_dir)
        self.plots_dir = self.artifacts_dir / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.metrics: Dict[str, Any] = {}

    # -- plots ------------------------------------------------------------------
    def _plot_curves(self, curves, xlabel, ylabel, title, filename):
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, (x, y) in curves.items():
            ax.plot(x, y, linewidth=1.5, label=name)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.plots_dir / filename, dpi=140)
        plt.close(fig)

    def _plot_calibration(self, predictions, y_test, weights):
        fig, ax = plt.subplots(figsize=(8, 6))
        bins = np.linspace(0, 1, 11)
        for name, proba in predictions.items():
            bin_idx = np.clip(np.digitize(proba, bins) - 1, 0, 9)
            observed, expected = [], []
            for b in range(10):
                mask = bin_idx == b
                if mask.sum() > 0:
                    observed.append(np.average(y_test[mask], weights=weights[mask]))
                    expected.append(np.average(proba[mask], weights=weights[mask]))
            ax.plot(expected, observed, marker="o", linewidth=1.2, label=name)
        ax.plot([0, 1], [0, 1], "--", color="black", linewidth=1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Weighted observed signal fraction")
        ax.set_title("Calibration on test set (weighted)")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.plots_dir / "calibration.png", dpi=140)
        plt.close(fig)

    def _plot_confusion(self, name, y_test, proba, weights, threshold):
        pred = (proba >= threshold).astype(int)
        cm = np.zeros((2, 2))
        for true_label in (0, 1):
            for pred_label in (0, 1):
                mask = (y_test == true_label) & (pred == pred_label)
                cm[true_label, pred_label] = weights[mask].sum()
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Predicted background", "Predicted signal"])
        ax.set_yticks([0, 1], labels=["Background", "Signal"])
        ax.set_title(f"Weighted confusion matrix — {name} (test)")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,.1f}", ha="center", va="center", fontsize=11)
        fig.colorbar(image, ax=ax, label="Sum of event weights")
        fig.tight_layout()
        fig.savefig(self.plots_dir / "confusion_matrix_best.png", dpi=140)
        plt.close(fig)

    # -- main entry -------------------------------------------------------------
    def evaluate(self, models: Dict[str, Any], prepared: Dict[str, Any], best_model_name: str):
        val, test = prepared["val"], prepared["test"]
        y_val = val["y"].to_numpy()
        w_val = val["sample_weight"].to_numpy(dtype=float)
        y_test = test["y"].to_numpy()
        w_test = test["sample_weight"].to_numpy(dtype=float)

        val_proba, test_proba, thresholds = {}, {}, {}
        for name, model in models.items():
            val_proba[name] = model.predict_proba(val["X"])[:, 1]
            test_proba[name] = model.predict_proba(test["X"])[:, 1]
            thr, val_ams, _, _ = best_ams_threshold(y_val, val_proba[name], w_val, self.b_reg)
            thresholds[name] = thr

        self.metrics = {
            "best_model": best_model_name,
            "weighting": "all metrics use sample_weight = Weight (event weights)",
            "threshold_selection": "maximum weighted AMS on validation",
            "models": {
                name: {
                    "validation": compute_metrics(y_val, val_proba[name], w_val, thresholds[name]),
                    "test": compute_metrics(y_test, test_proba[name], w_test, thresholds[name]),
                }
                for name in models
            },
        }

        self._plot_curves(
            {n: roc_curve(y_test, p)[:2] for n, p in test_proba.items()},
            "False positive rate", "True positive rate",
            "ROC curves on test set", "roc_curves.png",
        )
        self._plot_curves(
            {
                n: (precision_recall_curve(y_test, p)[:2][::-1])
                for n, p in test_proba.items()
            },
            "Recall", "Precision",
            "Precision-recall curves on test set", "pr_curves.png",
        )
        # AMS-vs-threshold uses validation (where thresholds are chosen).
        fig, ax = plt.subplots(figsize=(8, 6))
        grid = np.linspace(0.01, 0.99, 99)
        for name, proba in val_proba.items():
            curve = [ams_metric(y_val, proba, w_val, t, self.b_reg) for t in grid]
            ax.plot(grid, curve, linewidth=1.5, label=name)
        if best_model_name in thresholds:
            ax.axvline(
                thresholds[best_model_name], color="black", linestyle="--",
                label=f"chosen threshold ({best_model_name})",
            )
        ax.set_xlabel("Probability threshold")
        ax.set_ylabel("AMS (weighted, validation)")
        ax.set_title("Approximate Median Significance vs. threshold (validation)")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.plots_dir / "ams_vs_threshold.png", dpi=140)
        plt.close(fig)

        self._plot_calibration(test_proba, y_test, w_test)
        if best_model_name in test_proba:
            self._plot_confusion(
                best_model_name, y_test, test_proba[best_model_name],
                w_test, thresholds[best_model_name],
            )

        metrics_path = self.artifacts_dir / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)
        logger.info(f"Evaluation metrics saved to {metrics_path}")
        logger.info(f"Plots saved to {self.plots_dir}")
        return self.metrics
