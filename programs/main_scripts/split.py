"""Stratified train/validation/test splitting.

Events are independent (``EventId`` is unique), so the split is stratified by
the target label with a fixed seed. ``PRI_jet_num`` is a feature, not a group:
grouping by it would place entire jet multiplicities in single partitions and
distort every downstream metric. Label and jet-multiplicity distributions are
recorded per split as sanity checks, and ``EventId`` disjointness is asserted.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from programs.utils.config import as_config, default_config_path, project_path

logger = logging.getLogger(__name__)


class Splitter:
    def __init__(self, config_or_path: Union[str, Path, Dict[str, Any]]):
        self.config = as_config(config_or_path)
        self.splitted_dir = project_path(self.config, self.config["paths"]["splitted_data"])
        self.splitted_dir.mkdir(parents=True, exist_ok=True)
        self.event = self.config["data"]["event"]
        self.stratify_by = self.config["splitting"]["stratify_by"]
        self.val_size = float(self.config["splitting"]["val_size"])
        self.test_size = float(self.config["splitting"]["test_size"])
        self.random_state = int(self.config["splitting"]["random_state"])

    def load_data(self, raw_data: Union[str, Path]) -> pd.DataFrame:
        return pd.read_csv(raw_data, encoding="utf-8")

    def split_data(self, df: pd.DataFrame):
        """Two-stage stratified split: train | (validation, test)."""
        temp_size = self.val_size + self.test_size
        first = StratifiedShuffleSplit(
            n_splits=1, test_size=temp_size, random_state=self.random_state
        )
        train_idx, temp_idx = next(first.split(df, df[self.stratify_by]))
        temp_df = df.iloc[temp_idx]
        second = StratifiedShuffleSplit(
            n_splits=1,
            test_size=self.test_size / temp_size,
            random_state=self.random_state,
        )
        val_idx, test_idx = next(second.split(temp_df, temp_df[self.stratify_by]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = temp_df.iloc[val_idx].reset_index(drop=True)
        test_df = temp_df.iloc[test_idx].reset_index(drop=True)
        return train_df, val_df, test_df

    def verify_splits(self, df, train_df, val_df, test_df) -> Dict[str, Any]:
        id_sets = {
            name: set(part[self.event])
            for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
        }
        overlaps = {
            "train_val": id_sets["train"] & id_sets["val"],
            "train_test": id_sets["train"] & id_sets["test"],
            "val_test": id_sets["val"] & id_sets["test"],
        }
        for pair, overlap in overlaps.items():
            if overlap:
                raise AssertionError(f"EventId overlap between {pair}: {len(overlap)} events")

        def distribution(part, column):
            counts = part[column].value_counts(normalize=True).sort_index()
            return {str(k): round(100 * float(v), 2) for k, v in counts.items()}

        def weighted_signal_share(part) -> float:
            weight = self.config["data"]["weight_column"]
            total = part[weight].sum()
            signal = part.loc[part[self.stratify_by] == "s", weight].sum()
            return round(100 * float(signal / total), 3) if total else 0.0

        return {
            "total_rows": int(len(df)),
            "train_size": int(len(train_df)),
            "val_size": int(len(val_df)),
            "test_size": int(len(test_df)),
            "random_state": self.random_state,
            "event_id_disjoint": True,
            "target_distribution_pct": {
                name: distribution(part, self.stratify_by)
                for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
            },
            "jet_num_distribution_pct": {
                name: distribution(part, "PRI_jet_num")
                for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
            },
            "weighted_signal_share_pct": {
                name: weighted_signal_share(part)
                for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
            },
        }

    def save_splits(self, train_df, val_df, test_df, metadata) -> None:
        train_df.to_csv(self.splitted_dir / "train.csv", index=False)
        val_df.to_csv(self.splitted_dir / "val.csv", index=False)
        test_df.to_csv(self.splitted_dir / "test.csv", index=False)
        with open(self.splitted_dir / "split_info.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.info(f"Split files saved to {self.splitted_dir}")

    def run_splitter(self) -> Dict[str, Any]:
        raw_data = project_path(self.config, self.config["paths"]["raw_data"])
        df = self.load_data(raw_data)
        train_df, val_df, test_df = self.split_data(df)
        metadata = self.verify_splits(df, train_df, val_df, test_df)
        self.save_splits(train_df, val_df, test_df, metadata)
        logger.info("\n=== Split summary ===")
        for name in ("train", "val", "test"):
            logger.info(
                f"{name}: {metadata[f'{name}_size']:,} rows, "
                f"signal {metadata['target_distribution_pct'][name].get('s', 0.0)}%, "
                f"weighted signal {metadata['weighted_signal_share_pct'][name]}%"
            )
        return metadata


if __name__ == "__main__":
    import sys

    from programs.utils.logging import setup_logging

    setup_logging()
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_config_path()
    Splitter(config_path).run_splitter()
