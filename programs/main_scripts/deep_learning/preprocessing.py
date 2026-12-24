"""Deep-learning preprocessing: median imputation + missing indicators + robust scaling.

Fitted on the training split only. The sentinel ``-999`` never reaches this
module: the shared cleaning stage has already converted it to NaN. For neural
networks every NaN must become a number, so each column that contained NaN in
training gets (a) median imputation and (b) an explicit 0/1 missingness
indicator appended after the scaled features — missingness itself is
informative in this dataset (structurally absent jets; ``DER_mass_MMC``
reconstruction failures). Scaling uses median/IQR (robust to the heavy-tailed
momentum distributions) and values are clipped for stability.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class DeepLearningPreprocessor:
    def __init__(self, clip_value: float = 10.0):
        self.clip_value = float(clip_value)
        self.feature_columns: List[str] = []
        self.indicator_columns: List[str] = []
        self.medians_: Optional[np.ndarray] = None
        self.center_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    # -- fitting ----------------------------------------------------------------
    def fit(self, X: pd.DataFrame) -> "DeepLearningPreprocessor":
        self.feature_columns = list(X.columns)
        self.indicator_columns = [c for c in X.columns if X[c].isna().any()]
        filled = X[self.feature_columns].fillna(X[self.feature_columns].median())
        self.medians_ = X[self.feature_columns].median().to_numpy(dtype=np.float64)
        self.center_ = filled.median().to_numpy(dtype=np.float64)
        q75 = filled.quantile(0.75).to_numpy(dtype=np.float64)
        q25 = filled.quantile(0.25).to_numpy(dtype=np.float64)
        scale = q75 - q25
        scale[scale == 0] = 1.0
        self.scale_ = scale
        return self

    # -- transformation ---------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.medians_ is None or self.center_ is None or self.scale_ is None:
            raise ValueError("Preprocessor is not fitted. Call fit() first.")
        missing = [c for c in self.feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        frame = X[self.feature_columns]
        indicators = frame[self.indicator_columns].isna().to_numpy(dtype=np.float32)
        filled = frame.fillna(pd.Series(self.medians_, index=self.feature_columns))
        scaled = (filled.to_numpy(dtype=np.float64) - self.center_) / self.scale_
        scaled = np.clip(scaled, -self.clip_value, self.clip_value).astype(np.float32)
        if indicators.shape[1]:
            return np.concatenate([scaled, indicators], axis=1)
        return scaled

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def output_dim(self) -> int:
        return len(self.feature_columns) + len(self.indicator_columns)

    # -- persistence ------------------------------------------------------------
    def save(self, directory) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        npz_path = directory / "preprocessing.npz"
        np.savez(
            npz_path,
            feature_columns=np.asarray(self.feature_columns),
            indicator_columns=np.asarray(self.indicator_columns),
            medians=self.medians_,
            center=self.center_,
            scale=self.scale_,
        )
        meta = {"clip_value": self.clip_value, "output_dim": self.output_dim}
        with open(directory / "preprocessing.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return npz_path

    @classmethod
    def load(cls, directory) -> "DeepLearningPreprocessor":
        directory = Path(directory)
        data = np.load(directory / "preprocessing.npz", allow_pickle=False)
        with open(directory / "preprocessing.json", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(clip_value=meta["clip_value"])
        obj.feature_columns = [str(c) for c in data["feature_columns"].tolist()]
        obj.indicator_columns = [str(c) for c in data["indicator_columns"].tolist()]
        obj.medians_ = data["medians"]
        obj.center_ = data["center"]
        obj.scale_ = data["scale"]
        return obj
