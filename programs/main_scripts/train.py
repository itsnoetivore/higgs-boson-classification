"""Model training with budgeted randomized search over tree families.

Protocol (fixed before any run):
- Search happens on train only (stratified subsample for screening, 3-fold CV,
  scoring = neg log-loss). Trial models are discarded after selection; only
  the top-5 selected pipelines are persisted by ``save_models``.
- The best ``candidates_per_family`` parameter sets per family form a pool;
  its top-k by CV score are refit on the full training set and kept.
- Validation metrics are reported for the selected models but never used to
  refit. The test set is not touched here at all.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, StratifiedShuffleSplit

from .preprocess import build_pipeline

logger = logging.getLogger(__name__)

MODEL_PREFIX = "model__"


class ModelTrainer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models_config = config["models"]
        self.training_config = config.get("training", {})
        self.random_state = int(self.training_config.get("random_state", 37))
        self.top_models: Dict[str, Any] = {}
        self.top_records: List[Dict[str, Any]] = []
        self.best_model_name: Optional[str] = None

    # -- estimator construction -------------------------------------------------
    def _make_estimator(self, family: str, params: Dict[str, Any]):
        fixed = dict(self.models_config[family].get("fixed", {}))
        merged = {**fixed, **params}
        if family == "hist_gradient_boosting":
            return HistGradientBoostingClassifier(
                random_state=self.random_state, **merged
            )
        if family == "lightgbm":
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                random_state=self.random_state, n_jobs=-1, **merged
            )
        if family == "xgboost":
            from xgboost import XGBClassifier

            return XGBClassifier(
                random_state=self.random_state, n_jobs=-1, **merged
            )
        if family == "random_forest":
            return RandomForestClassifier(
                random_state=self.random_state, n_jobs=-1, **merged
            )
        raise ValueError(f"Unknown model family: {family}")

    def _make_pipeline(self, family: str, params: Dict[str, Any], feature_columns: List[str]):
        estimator = self._make_estimator(family, params)
        imputation = self.models_config[family].get("imputation", "native")
        return build_pipeline(estimator, feature_columns, self.config, imputation)

    def build_default_models(self, feature_columns: List[str]) -> Dict[str, Any]:
        models = {}
        for family, family_cfg in self.models_config.items():
            models[family] = self._make_pipeline(
                family, dict(family_cfg.get("default", {})), feature_columns
            )
        return models

    # -- search + selection -----------------------------------------------------
    @staticmethod
    def _val_metrics(y_val, proba) -> Dict[str, float]:
        return {
            "log_loss": float(log_loss(y_val, proba)),
            "roc_auc": float(roc_auc_score(y_val, proba)),
            "average_precision": float(average_precision_score(y_val, proba)),
        }

    def tune_and_select(self, X_train, y_train, X_val, y_val) -> Dict[str, Any]:
        feature_columns = list(X_train.columns)
        cv = StratifiedKFold(
            n_splits=int(self.training_config.get("cv_folds", 3)),
            shuffle=True,
            random_state=self.random_state,
        )
        scoring = self.training_config.get("scoring", "neg_log_loss")
        per_family = int(self.training_config.get("candidates_per_family", 2))
        top_k = int(self.training_config.get("top_k", 5))

        # Screening subsample (stratified); refits below use the full train set.
        sample_size = self.training_config.get("search_sample_size")
        if sample_size and len(X_train) > int(sample_size):
            splitter = StratifiedShuffleSplit(
                n_splits=1, train_size=int(sample_size), random_state=self.random_state
            )
            search_idx, _ = next(splitter.split(X_train, y_train))
            X_search, y_search = X_train.iloc[search_idx], y_train.iloc[search_idx]
        else:
            X_search, y_search = X_train, y_train

        candidates: List[Dict[str, Any]] = []
        for family, family_cfg in self.models_config.items():
            template = self._make_pipeline(
                family, dict(family_cfg.get("default", {})), feature_columns
            )
            distributions = {
                f"{MODEL_PREFIX}{key}": values
                for key, values in family_cfg.get("search", {}).items()
            }
            search = RandomizedSearchCV(
                template,
                param_distributions=distributions,
                n_iter=int(family_cfg.get("n_iter", 10)),
                scoring=scoring,
                cv=cv,
                refit=False,
                n_jobs=1,
                random_state=self.random_state,
            )
            search.fit(X_search, y_search)
            order = np.argsort(search.cv_results_["mean_test_score"])[::-1]
            for rank in order[:per_family]:
                params = {
                    key[len(MODEL_PREFIX):]: value
                    for key, value in search.cv_results_["params"][rank].items()
                }
                candidates.append(
                    {
                        "family": family,
                        "params": params,
                        "cv_score": float(search.cv_results_["mean_test_score"][rank]),
                    }
                )
            logger.info(
                f"{family}: best CV {scoring} = "
                f"{search.cv_results_['mean_test_score'][order[0]]:.5f}"
            )
            del search  # trial models/results are intentionally not persisted

        # Rank the candidate pool by CV score and refit only the top-k on the
        # full training set. Other candidates are discarded without refitting.
        candidates.sort(key=lambda c: c["cv_score"], reverse=True)
        fitted: List[Dict[str, Any]] = []
        for cand in candidates[:top_k]:
            pipeline = self._make_pipeline(cand["family"], cand["params"], feature_columns)
            pipeline.fit(X_train, y_train)
            cand = {**cand, "val_metrics": self._val_metrics(y_val, pipeline.predict_proba(X_val)[:, 1])}
            fitted.append({**cand, "model": pipeline})

        self.top_models = {}
        self.top_records = []
        for rank, cand in enumerate(fitted[:top_k], start=1):
            name = f"top{rank}_{cand['family']}"
            cand["rank"] = rank
            cand["name"] = name
            self.top_models[name] = cand.pop("model")
            self.top_records.append(cand)
        self.best_model_name = self.top_records[0]["name"] if self.top_records else None
        logger.info(f"Selected top-{top_k}; best model: {self.best_model_name}")
        return self.top_models

    # -- persistence ------------------------------------------------------------
    def save_models(self, saved_dir) -> Path:
        saved_dir = Path(saved_dir)
        saved_dir.mkdir(parents=True, exist_ok=True)
        for record in self.top_records:
            filename = f"{record['name']}.joblib"
            record["file"] = filename
            joblib.dump(self.top_models[record["name"]], saved_dir / filename)
        metadata = {
            "best_model": self.best_model_name,
            "selection": "top-k by 3-fold CV neg_log_loss on train (screened on a stratified subsample)",
            "random_state": self.random_state,
            "impute_der_mass_mmc": bool(self.training_config.get("impute_der_mass_mmc", False)),
            "models": [
                {
                    "rank": r["rank"],
                    "name": r["name"],
                    "family": r["family"],
                    "file": r["file"],
                    "params": r["params"],
                    "cv_score": r["cv_score"],
                    "val_metrics": r["val_metrics"],
                }
                for r in self.top_records
            ],
        }
        metadata_path = saved_dir / "model_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.info(f"Saved {len(self.top_records)} model pipeline(s) to {saved_dir}")
        return metadata_path

    @classmethod
    def load_models(cls, saved_dir, config: Dict[str, Any]) -> "ModelTrainer":
        saved_dir = Path(saved_dir)
        trainer = cls(config)
        with open(saved_dir / "model_metadata.json", encoding="utf-8") as f:
            metadata = json.load(f)
        trainer.best_model_name = metadata["best_model"]
        trainer.top_records = metadata["models"]
        for record in trainer.top_records:
            trainer.top_models[record["name"]] = joblib.load(saved_dir / record["file"])
        return trainer
