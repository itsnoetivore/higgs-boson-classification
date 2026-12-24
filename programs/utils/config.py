"""Configuration loading and path resolution.

Single home for config handling: ``run_pipeline`` (and every stage module)
loads the YAML through :func:`load_config` and passes the resulting dict
around. The dict carries ``_root`` (the project root) so the relative paths
in the YAML resolve from any working directory.
"""

from pathlib import Path
from typing import Any, Dict, Union

import yaml


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML config file and inject the project root under ``_root``."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["_root"] = str(path.resolve().parent.parent)
    return config


def as_config(config_or_path: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Accept either a config dict or a path to a YAML file; return the dict."""
    if isinstance(config_or_path, dict):
        config = dict(config_or_path)
        config.setdefault("_root", str(Path.cwd()))
        return config
    return load_config(config_or_path)


def project_path(config: Dict[str, Any], relative: str) -> Path:
    """Resolve a config-relative path against the project root."""
    return Path(config.get("_root", str(Path.cwd()))) / relative


def default_config_path() -> Path:
    """Default config location: ``config/config.yaml`` under the project root.

    This file lives in ``programs/utils/``, two levels below the root.
    """
    return Path(__file__).resolve().parents[2] / "config" / "config.yaml"
