"""Logging setup for pipeline runs.

``setup_logging`` configures the root logger once (console plus an optional
file handler) from the ``logging`` section of the pipeline config. Modules
obtain their own logger with ``logging.getLogger(__name__)``; when the
pipeline runs through ``run_pipeline`` they all inherit this configuration.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

DEFAULT_NAME = "higgs_pipeline"
FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    config: Optional[Dict[str, Any]] = None,
    level: Optional[str] = None,
    log_file: Optional[Union[str, Path]] = None,
) -> logging.Logger:
    """Configure the root logger from ``config['logging']`` (idempotent)."""
    logging_cfg = (config or {}).get("logging", {}) if config else {}
    level_name = level or logging_cfg.get("level", "INFO")
    resolved_level = getattr(logging, str(level_name).upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(resolved_level)
    if getattr(root, "_higgs_pipeline_configured", False):
        return root

    formatter = logging.Formatter(FORMAT, datefmt=DATEFMT)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    file_value = log_file or logging_cfg.get("file")
    if file_value:
        path = Path(file_value)
        if config and not path.is_absolute():
            path = Path(config.get("_root", ".")) / path
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    root._higgs_pipeline_configured = True  # type: ignore[attr-defined]
    return root


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a module logger (child of the configured root logger)."""
    return logging.getLogger(name or DEFAULT_NAME)
