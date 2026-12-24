#!/usr/bin/env python3
"""Deep-learning pipeline entry point (parallel track to the tree pipeline).

Install the deep-learning dependencies with the default PyTorch wheel for
your platform/GPU, then verify the setup:

    pip install -e ".[dl]"
    python -m programs.pipeline_scripts.check_dl_env

Stages:
    python -m programs.pipeline_scripts.run_dl --stage train
    python -m programs.pipeline_scripts.run_dl --stage eval
    python -m programs.pipeline_scripts.run_dl --stage all   (default)
"""

import argparse
import sys
from pathlib import Path

# Allow running as a plain script from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from programs.main_scripts.deep_learning import evaluate_dl_models, train_dl  # noqa: E402
from programs.main_scripts.preprocess import prepare_data_from_config  # noqa: E402
from programs.utils.config import default_config_path, load_config, project_path  # noqa: E402
from programs.utils.logging import get_logger, setup_logging  # noqa: E402


def _dl_artifacts_dir(config) -> Path:
    relative = config.get("deep_learning", {}).get("artifacts_dir", "artifacts/deep_learning")
    return project_path(config, relative)


def stage_train(config, logger):
    logger.info("[stage] dl-train")
    prepared = prepare_data_from_config(config)
    result = train_dl(config, prepared, _dl_artifacts_dir(config))
    for arch, fitted in result["models"].items():
        logger.info(
            f"[{arch}] best val log-loss={fitted['meta']['final_best_val_logloss']:.5f} "
            f"(screening best={fitted['meta']['screening_best_val_logloss']:.5f}, "
            f"epochs={fitted['meta']['epochs_run']})"
        )
    return result


def stage_eval(config, logger):
    logger.info("[stage] dl-eval")
    prepared = prepare_data_from_config(config)
    return evaluate_dl_models(config, prepared, _dl_artifacts_dir(config))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Higgs boson deep-learning pipeline")
    parser.add_argument(
        "--config",
        default=str(default_config_path()),
        help="Config file path (default: config/config.yaml under the project root)",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "train", "eval"],
        default="all",
        help="Pipeline stage to run",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    logger = get_logger("higgs_pipeline.dl")
    logger.info(f"Starting deep-learning stage '{args.stage}' (config: {args.config})")

    if args.stage == "all":
        stage_train(config, logger)
        stage_eval(config, logger)
    elif args.stage == "train":
        stage_train(config, logger)
    elif args.stage == "eval":
        stage_eval(config, logger)
    logger.info(f"Deep-learning stage '{args.stage}' completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
