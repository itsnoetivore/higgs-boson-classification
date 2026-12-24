"""Deep-learning training: screening, full refits, and artifact persistence.

Protocol (identical split roles to the tree track):
- Gradients flow only from the training split.
- Validation drives early stopping, configuration screening, and (later)
  threshold selection. The test split is never touched here.
- Screening runs on a stratified subsample of train; only the best variant
  per architecture is refit on the full training set and persisted.
  Screening models are discarded, not archived.
"""

import copy
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from .models import build_model, count_parameters
from .preprocessing import DeepLearningPreprocessor

logger = logging.getLogger(__name__)

TRAINING_KEYS = {
    "learning_rate",
    "weight_decay",
    "batch_size",
    "max_epochs",
    "patience",
    "grad_clip",
    "warmup_epochs",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config: Dict[str, Any]) -> torch.device:
    wanted = str(config.get("deep_learning", {}).get("device", "auto")).lower()
    if wanted == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(wanted)


def make_loader(features: np.ndarray, targets: np.ndarray, batch_size: int,
                shuffle: bool, device: torch.device) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(features, dtype=np.float32)),
        torch.from_numpy(np.asarray(targets, dtype=np.float32)).unsqueeze(1),
    )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        pin_memory=(device.type == "cuda"),
    )


@torch.no_grad()
def evaluate_loader(model: torch.nn.Module, loader: DataLoader, device) -> Tuple[float, float]:
    model.eval()
    all_probs, all_labels = [], []
    for xb, yb in loader:
        probs = torch.sigmoid(model(xb.to(device))).cpu().numpy().ravel()
        all_probs.append(probs)
        all_labels.append(yb.numpy().ravel())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    return float(log_loss(labels, probs)), float(roc_auc_score(labels, probs))


def train_one(model, train_loader, val_loader, train_cfg: Dict[str, Any], device):
    """Train one model with early stopping on validation log-loss.

    Returns ``(best_model, history)`` where ``best_model`` holds the weights
    of the best validation epoch (restored on ``device``).
    """
    model = model.to(device)
    max_epochs = int(train_cfg.get("max_epochs", 50))
    patience = int(train_cfg.get("patience", 10))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    warmup = int(train_cfg.get("warmup_epochs", 0))
    if warmup > 0:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            [
                torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs - warmup)),
            ],
            milestones=[warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = torch.nn.BCEWithLogitsLoss()
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    best_loss, best_state, epochs_without_improvement = float("inf"), None, 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            epoch_loss += float(loss.item()) * len(xb)
            seen += len(xb)
        scheduler.step()
        val_loss, val_auc = evaluate_loader(model, val_loader, device)
        history.append(
            {"epoch": epoch, "train_logloss": epoch_loss / max(seen, 1),
             "val_logloss": val_loss, "val_roc_auc": val_auc}
        )
        logger.info(
            f"epoch {epoch:3d} train_logloss={history[-1]['train_logloss']:.5f} "
            f"val_logloss={val_loss:.5f} val_auc={val_auc:.5f}"
        )
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.info(f"early stopping at epoch {epoch} (best val_logloss={best_loss:.5f})")
                break
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, history


def _subsample_indices(y: np.ndarray, size: int, seed: int) -> np.ndarray:
    if size >= len(y):
        return np.arange(len(y))
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=int(size), random_state=seed)
    indices, _ = next(splitter.split(np.zeros(len(y)), y))
    return indices


def _split_params(variant: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model_params = {k: v for k, v in variant.items() if k not in TRAINING_KEYS}
    train_params = {k: v for k, v in variant.items() if k in TRAINING_KEYS}
    return model_params, train_params


def train_dl(config: Dict[str, Any], prepared: Dict[str, Any], artifacts_dir) -> Dict[str, Any]:
    """Screen configurations, refit the best per architecture, persist artifacts."""
    dl_cfg = config.get("deep_learning", {})
    seed = int(dl_cfg.get("seed", config.get("training", {}).get("random_state", 37)))
    set_seed(seed)
    device = get_device(config)
    logger.info(f"Deep learning device: {device}")
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    prep_cfg = dl_cfg.get("preprocessing", {})
    preprocessor = DeepLearningPreprocessor(clip_value=prep_cfg.get("clip_value", 10.0))
    X_train_np = preprocessor.fit_transform(prepared["train"]["X"])
    X_val_np = preprocessor.transform(prepared["val"]["X"])
    preprocessor.save(artifacts_dir)
    input_dim = int(X_train_np.shape[1])
    y_train = prepared["train"]["y"].to_numpy(dtype=np.float32)
    y_val = prepared["val"]["y"].to_numpy(dtype=np.float32)
    logger.info(f"Preprocessed train {X_train_np.shape}, val {X_val_np.shape} (input_dim={input_dim})")

    train_cfg_base = dict(dl_cfg.get("training", {}))
    screen_cfg_base = dict(dl_cfg.get("screening", {}))
    sample_size = int(screen_cfg_base.get("sample_size", len(y_train)))
    screen_idx = _subsample_indices(y_train, sample_size, seed)
    X_screen, y_screen = X_train_np[screen_idx], y_train[screen_idx]

    enabled = dl_cfg.get("enabled_architectures", list(dl_cfg.get("architectures", {})))
    architectures_cfg: Dict[str, Any] = dl_cfg.get("architectures", {})
    variants_cfg: Dict[str, Any] = dl_cfg.get("variants", {})
    eval_batch = int(train_cfg_base.get("eval_batch_size", 8192))
    val_loader = make_loader(X_val_np, y_val, eval_batch, False, device)

    screening_summary: List[Dict[str, Any]] = []
    finalists: Dict[str, Dict[str, Any]] = {}
    for arch in enabled:
        arch_defaults = dict(architectures_cfg.get(arch, {}))
        variants = variants_cfg.get(arch) or [{}]
        best_record = None
        for variant_index, variant in enumerate(variants):
            model_params, variant_train = _split_params({**arch_defaults, **dict(variant)})
            screen_train_cfg = {**screen_cfg_base, **train_cfg_base, **variant_train}
            screen_train_cfg.pop("sample_size", None)
            batch_size = int(screen_train_cfg.pop("batch_size", train_cfg_base.get("batch_size", 1024)))
            screen_loader = make_loader(X_screen, y_screen, batch_size, True, device)
            model = build_model(arch, input_dim, model_params)
            logger.info(f"[{arch} screening {variant_index}] params={count_parameters(model):,} cfg={screen_train_cfg}")
            model, history = train_one(model, screen_loader, val_loader, screen_train_cfg, device)
            record = {
                "architecture": arch,
                "variant": variant_index,
                "model_params": model_params,
                "train_params": screen_train_cfg,
                "best_val_logloss": min(h["val_logloss"] for h in history),
                "epochs_run": len(history),
            }
            screening_summary.append(record)
            logger.info(f"[{arch} screening {variant_index}] best val_logloss={record['best_val_logloss']:.5f}")
            if best_record is None or record["best_val_logloss"] < best_record["best_val_logloss"]:
                best_record = record
        finalists[arch] = best_record

    fitted: Dict[str, Any] = {}
    for arch, record in finalists.items():
        model_params = record["model_params"]
        finalists_train_cfg = {**train_cfg_base, **_split_params({**record["train_params"]})[1]}
        finalists_train_cfg.pop("sample_size", None)
        finalists_train_cfg.pop("eval_batch_size", None)
        batch_size = int(finalists_train_cfg.pop("batch_size", train_cfg_base.get("batch_size", 1024)))
        full_loader = make_loader(X_train_np, y_train, batch_size, True, device)
        model = build_model(arch, input_dim, model_params)
        logger.info(f"[{arch} final] refitting best variant on full train ...")
        model, history = train_one(model, full_loader, val_loader, finalists_train_cfg, device)
        arch_dir = artifacts_dir / arch
        arch_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), arch_dir / "best_state.pt")
        arch_meta = {
            "architecture": arch,
            "model_params": model_params,
            "train_params": finalists_train_cfg,
            "input_dim": input_dim,
            "parameters": count_parameters(model),
            "screening_best_val_logloss": record["best_val_logloss"],
            "final_best_val_logloss": min(h["val_logloss"] for h in history),
            "epochs_run": len(history),
            "device_trained_on": str(device),
        }
        with open(arch_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(arch_meta, f, indent=2, default=str)
        with open(arch_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        fitted[arch] = {"model": model, "meta": arch_meta, "history": history}
        logger.info(f"[{arch} final] saved to {arch_dir} (best val logloss {arch_meta['final_best_val_logloss']:.5f})")

    summary = {
        "device": str(device),
        "input_dim": input_dim,
        "preprocessing": {
            "n_features": len(preprocessor.feature_columns),
            "n_indicator_columns": len(preprocessor.indicator_columns),
        },
        "screening": screening_summary,
        "finalists": {arch: fitted[arch]["meta"] for arch in fitted},
    }
    with open(artifacts_dir / "screening_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return {"models": fitted, "preprocessor": preprocessor, "summary": summary, "device": device}
