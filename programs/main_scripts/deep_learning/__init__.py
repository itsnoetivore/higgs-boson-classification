"""Deep-learning track: preprocessing, architectures, training, evaluation.

Dependency direction is one-way: ``preprocessing`` and ``models`` are
independent leaves; ``training`` orchestrates both; ``evaluation`` wraps
trained models for the shared evaluator. Entry point:
``programs.pipeline_scripts.run_dl``.
"""

from .evaluation import DeepLearningModel, evaluate_dl_models, load_dl_models
from .models import FTTransformer, MLP, ResNetMLP, build_model, count_parameters
from .preprocessing import DeepLearningPreprocessor
from .training import get_device, set_seed, train_dl, train_one

__all__ = [
    "DeepLearningPreprocessor",
    "MLP",
    "ResNetMLP",
    "FTTransformer",
    "build_model",
    "count_parameters",
    "train_one",
    "train_dl",
    "get_device",
    "set_seed",
    "DeepLearningModel",
    "load_dl_models",
    "evaluate_dl_models",
]
