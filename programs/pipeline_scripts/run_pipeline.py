#!/usr/bin/env python3
"""Pipeline entry point.

Stages: validate -> split -> train -> eval. Run a single stage with
``--stage`` or the whole pipeline with ``--stage all`` (default). Config
loading lives in ``programs.utils.config``; logging is configured from the
``logging`` section of the config (see ``programs.utils.logging``) and every
stage reports through it.

Examples (from the project root):
    python -m programs.pipeline_scripts.run_pipeline --stage validate
    python -m programs.pipeline_scripts.run_pipeline --stage train
    python -m programs.pipeline_scripts.run_pipeline --stage eval
    python -m programs.pipeline_scripts.run_pipeline --stage all
"""

import argparse
import sys
from pathlib import Path

# Allow running as a plain script from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from programs.main_scripts import (  # noqa: E402
    Evaluator,
    ModelTrainer,
    Splitter,
    Validator,
    prepare_data_from_config,
)
from programs.utils.config import default_config_path, load_config, project_path  # noqa: E402
from programs.utils.logging import get_logger, setup_logging  # noqa: E402


def stage_validate(config, logger):
    logger.info("[stage] validate")
    Validator(config).run_all_validations()


def stage_split(config, logger):
    logger.info("[stage] split")
    Splitter(config).run_splitter()


def stage_train(config, logger) -> ModelTrainer:
    logger.info("[stage] train")
    prepared = prepare_data_from_config(config)
    logger.info(
        "Prepared splits: "
        + ", ".join(f"{name} X={split['X'].shape}" for name, split in prepared.items())
    )
    trainer = ModelTrainer(config)
    trainer.tune_and_select(
        prepared["train"]["X"],
        prepared["train"]["y"],
        prepared["val"]["X"],
        prepared["val"]["y"],
    )
    artifacts_dir = project_path(config, config["paths"]["model_artifacts"])
    trainer.save_models(artifacts_dir)
    return trainer


def stage_eval(config, logger, trainer=None):
    logger.info("[stage] eval")
    artifacts_dir = project_path(config, config["paths"]["model_artifacts"])
    if trainer is None:
        metadata_path = artifacts_dir / "model_metadata.json"
        if not metadata_path.exists():
            logger.error(
                f"Model artifacts not found ({metadata_path}). "
                "Run '--stage train' first to produce the top-5 model pipelines."
            )
            raise SystemExit(1)
        trainer = ModelTrainer.load_models(artifacts_dir, config)
    prepared = prepare_data_from_config(config)
    return Evaluator(config).evaluate(
        trainer.top_models, prepared, trainer.best_model_name
    )


def run_all(config, logger):
    stage_validate(config, logger)
    stage_split(config, logger)
    trainer = stage_train(config, logger)
    return stage_eval(config, logger, trainer)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Higgs boson classification pipeline")
    parser.add_argument(
        "--config",
        default=str(default_config_path()),
        help="Config file path (default: config/config.yaml under the project root)",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "validate", "split", "train", "eval"],
        default="all",
        help="Pipeline stage to run",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    logger = get_logger("higgs_pipeline")
    logger.info(f"Starting pipeline stage '{args.stage}' (config: {args.config})")

    if args.stage == "all":
        run_all(config, logger)
    elif args.stage == "validate":
        stage_validate(config, logger)
    elif args.stage == "split":
        stage_split(config, logger)
    elif args.stage == "train":
        stage_train(config, logger)
    elif args.stage == "eval":
        stage_eval(config, logger)
    logger.info(f"Pipeline stage '{args.stage}' completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
