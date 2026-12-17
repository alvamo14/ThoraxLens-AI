"""Typed loading and validation of ``configs/config.yaml``."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

T = TypeVar("T")


@dataclass
class DataConfig:
    root: str = "data/nih"
    csv: str = "Data_Entry_2017.csv"
    train_val_list: str = "train_val_list.txt"
    test_list: str = "test_list.txt"
    sample_dir: str = "data/sample"
    val_fraction: float = 0.12
    fallback_fractions: list[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])
    seed: int = 42


@dataclass
class ModelConfig:
    backbone: str = "densenet121"
    pretrained: bool = True
    dropout: float = 0.3
    cam_layers: dict[str, str] = field(default_factory=dict)


@dataclass
class ClaheConfig:
    enabled: bool = False
    clip_limit: float = 2.0
    tile_grid: int = 8


@dataclass
class PreprocessConfig:
    img_size: int = 224
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    clahe: ClaheConfig = field(default_factory=ClaheConfig)


@dataclass
class AugmentConfig:
    rotation_deg: float = 7.0
    translate_frac: float = 0.05
    scale_range: float = 0.05
    brightness: float = 0.15
    contrast: float = 0.15
    hflip: bool = False


@dataclass
class TrainConfig:
    epochs: int = 12
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    patience: int = 4
    amp: bool = True
    num_workers: int = 4
    pin_memory: bool = True
    pos_weight_max: float = 30.0
    ema_decay: float = 0.999
    grad_clip: float = 1.0


@dataclass
class ExplainConfig:
    cam_threshold: float = 0.65
    min_area_frac: float = 0.01
    max_boxes: int = 3
    overlay_alpha: float = 0.45
    # Measured against NIH's annotated boxes (reports/localization.json). Classes outside both lists
    # have no annotations at all, so their localisation is simply unvalidated.
    localization_unreliable: list[str] = field(default_factory=list)
    localization_validated: list[str] = field(default_factory=list)


@dataclass
class InferenceConfig:
    mc_samples: int = 20
    default_threshold: float = 0.5
    risk_medium_ratio: float = 0.5
    min_cam_prob: float = 0.0
    operating_point: str = "spec90"


@dataclass
class PathsConfig:
    model: str = "models/ensemble.json"
    reports: str = "reports"
    metrics: str = "reports/metrics.json"
    roc_png: str = "reports/roc_curves.png"


@dataclass
class Config:
    classes: list[str]
    priority_classes: list[str] = field(default_factory=list)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def resolve(self, path: str | Path) -> Path:
        """Resolve a config-relative path against the project root."""
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def cam_layer(self) -> str:
        try:
            return self.model.cam_layers[self.model.backbone]
        except KeyError as exc:
            raise ValueError(f"No cam_layers entry for backbone '{self.model.backbone}'") from exc


def _build(cls: type[T], raw: dict[str, Any] | None) -> T:
    """Recursively instantiate a dataclass from a dict, rejecting unknown keys."""
    raw = raw or {}
    known = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"Unknown keys {sorted(unknown)} in section for {cls.__name__}")
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        factory = known[name].default_factory
        proto = factory() if factory is not MISSING else None
        if proto is not None and is_dataclass(proto):
            kwargs[name] = _build(type(proto), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)  # type: ignore[call-arg]


def validate(cfg: Config) -> None:
    """Raise ``ValueError`` on inconsistent settings."""
    if len(cfg.classes) != len(set(cfg.classes)) or not cfg.classes:
        raise ValueError("classes must be a non-empty list of unique names")
    missing = set(cfg.priority_classes) - set(cfg.classes)
    if missing:
        raise ValueError(f"priority_classes not in classes: {sorted(missing)}")
    if cfg.model.backbone not in {"densenet121", "convnext_tiny"}:
        raise ValueError(f"Unsupported backbone '{cfg.model.backbone}'")
    if cfg.model.backbone not in cfg.model.cam_layers:
        raise ValueError(f"cam_layers must define '{cfg.model.backbone}'")
    if not 0.0 < cfg.data.val_fraction < 0.5:
        raise ValueError("data.val_fraction must be in (0, 0.5)")
    if abs(sum(cfg.data.fallback_fractions) - 1.0) > 1e-6 or len(cfg.data.fallback_fractions) != 3:
        raise ValueError("data.fallback_fractions must be 3 values summing to 1")
    if cfg.preprocess.img_size < 32:
        raise ValueError("preprocess.img_size too small")
    if len(cfg.preprocess.mean) != 3 or len(cfg.preprocess.std) != 3:
        raise ValueError("preprocess.mean/std need 3 values")
    if not 0.0 < cfg.explain.cam_threshold < 1.0:
        raise ValueError("explain.cam_threshold must be in (0, 1)")
    unreliable, validated = set(cfg.explain.localization_unreliable), set(cfg.explain.localization_validated)
    if not (unreliable | validated) <= set(cfg.classes) or unreliable & validated:
        raise ValueError("explain.localization_* must list known classes and must not overlap")
    if not 0.0 <= cfg.model.dropout < 1.0:
        raise ValueError("model.dropout must be in [0, 1)")
    if not 0.0 <= cfg.train.ema_decay < 1.0:
        raise ValueError("train.ema_decay must be in [0, 1)")


def load_config(path: str | Path | None = None) -> Config:
    """Load, build and validate the YAML configuration."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = _build(Config, raw)
    validate(cfg)
    return cfg
