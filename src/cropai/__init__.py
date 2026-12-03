"""Pakistan crop disease classification (CS455 project).

Modules
  config     paths, constants and TrainConfig (all hyper-parameters of one run)
  data       manifest loading, Dataset, transforms, DataLoaders
  models     custom CNN, MobileNetV3, EfficientNet-B0
  losses     cross-entropy / class-weighted / focal loss
  reporting  metrics, confusion matrix, curves, results table
  engine     train(cfg) and evaluate(checkpoint, split)
"""
from .config import CROPS, MODEL_NAMES, PROJECT, RUNS, TrainConfig
from .engine import evaluate, train
from .reporting import load_results

__all__ = ["CROPS", "MODEL_NAMES", "PROJECT", "RUNS", "TrainConfig", "train", "evaluate", "load_results"]
