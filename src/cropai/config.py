"""Paths, constants and the configuration of one training run."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT / "data" / "final" / "manifest.csv"
RUNS = PROJECT / "runs"

CROPS = ["tomato", "maize", "cotton"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics, used for every model

# Per-model defaults. Anything set explicitly in TrainConfig overrides them.
MODEL_DEFAULTS = {
    "mobilenet_v3":    dict(epochs=30, lr=1e-3, freeze_epochs=2, batch_size=32),
    "efficientnet_b0": dict(epochs=30, lr=1e-3, freeze_epochs=2, batch_size=32),
    "cnn":             dict(epochs=60, lr=1e-3, freeze_epochs=0, batch_size=32),
}
MODEL_NAMES = list(MODEL_DEFAULTS)


@dataclass
class TrainConfig:
    crop: str
    model: str = "mobilenet_v3"
    epochs: int | None = None           # None -> MODEL_DEFAULTS
    lr: float | None = None             # head LR (whole-model LR for the custom CNN)
    freeze_epochs: int | None = None    # epochs that train only the new head (pretrained models)
    batch_size: int | None = None
    backbone_lr_mult: float = 0.1       # backbone LR = lr x this, after unfreezing
    img_size: int = 224
    aug: str = "light"                  # none | light | strong
    loss: str = "ce"                    # ce | weighted_ce | focal
    sampler: str = "none"               # none | balanced
    label_smoothing: float = 0.0
    weight_decay: float = 0.01
    patience: int = 8                   # early stopping on validation macro-F1
    seed: int = 42
    workers: int = 4                    # DataLoader processes; set 0 if workers cause trouble
    amp: bool = True                    # mixed precision on the GPU
    pretrained: bool = True
    name: str | None = None             # custom run folder name
    smoke: bool = False                 # 2 epochs on 8 images/class: pipeline check only

    def resolved(self) -> "TrainConfig":
        if self.crop not in CROPS:
            raise ValueError(f"crop must be one of {CROPS}")
        if self.model not in MODEL_DEFAULTS:
            raise ValueError(f"model must be one of {MODEL_NAMES}")
        cfg = replace(self, **{k: v for k, v in MODEL_DEFAULTS[self.model].items() if getattr(self, k) is None})
        if cfg.model == "cnn":
            cfg = replace(cfg, freeze_epochs=0)
        if cfg.smoke:
            cfg = replace(cfg, epochs=2, freeze_epochs=min(cfg.freeze_epochs, 1))
        return cfg

    @property
    def run_name(self) -> str:
        if self.name:
            return self.name
        return (f"{self.model}_lr{self.lr:g}_{self.aug}_{self.loss}"
                f"{'_bal' if self.sampler == 'balanced' else ''}_s{self.seed}{'_smoke' if self.smoke else ''}")

    @property
    def run_dir(self) -> Path:
        return RUNS / self.crop / self.run_name

    def to_dict(self) -> dict:
        return asdict(self)
