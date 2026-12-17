"""Multi-label chest X-ray classifier (DenseNet-121 / ConvNeXt-Tiny) with a Dropout head."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models

from .config import Config

log = logging.getLogger(__name__)

# Keys every checkpoint must carry for inference to be self-sufficient.
CHECKPOINT_VERSION = 1


class ThoraxNet(nn.Module):
    """Backbone feature extractor + global pooling + Dropout + linear multi-label head.

    The head Dropout doubles as the Monte-Carlo Dropout source at inference time. Because the
    backbone is deterministic, MC sampling only needs one backbone pass (see ``mc_predict``).
    """

    def __init__(
        self,
        backbone: str = "densenet121",
        num_classes: int = 14,
        dropout: float = 0.3,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        features, norm, act, dim = _make_backbone(backbone, pretrained)
        self.features = features
        self.act = act
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = norm
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, num_classes)
        nn.init.zeros_(self.fc.bias)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Image batch -> pooled feature vector ``(B, D)`` (deterministic)."""
        f = self.act(self.features(x))
        f = self.pool(f)
        f = self.norm(f)
        return torch.flatten(f, 1)

    def classify(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(emb))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits ``(B, num_classes)``."""
        return self.classify(self.embed(x))

    @torch.no_grad()
    def mc_predict(self, x: torch.Tensor, samples: int = 20) -> torch.Tensor:
        """Monte-Carlo Dropout: ``(samples, B, C)`` logits with dropout active, backbone run once."""
        was_training = self.training
        self.eval()
        emb = self.embed(x)
        self.dropout.train()
        out = torch.stack([self.classify(emb) for _ in range(samples)])
        self.train(was_training)
        return out


def _make_backbone(name: str, pretrained: bool) -> tuple[nn.Module, nn.Module, nn.Module, int]:
    """Return ``(features, post-pool norm, post-features activation, feature_dim)``."""
    if name == "densenet121":
        net = _load_torchvision(models.densenet121, models.DenseNet121_Weights.DEFAULT, pretrained)
        return net.features, nn.Identity(), nn.ReLU(inplace=False), net.classifier.in_features
    if name == "convnext_tiny":
        net = _load_torchvision(models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT, pretrained)
        layer_norm = net.classifier[0]  # LayerNorm2d, keeps its pretrained affine params
        return net.features, layer_norm, nn.Identity(), net.classifier[2].in_features
    raise ValueError(f"Unsupported backbone '{name}'")


def _load_torchvision(factory, weights, pretrained: bool) -> nn.Module:  # noqa: ANN001
    if not pretrained:
        return factory(weights=None)
    try:
        return factory(weights=weights)
    except Exception as exc:  # offline machine, blocked download, ...
        log.warning("Could not fetch pretrained weights (%s); using random init.", exc)
        return factory(weights=None)


def build_model(cfg: Config, pretrained: bool | None = None) -> ThoraxNet:
    """Instantiate the network described by the config."""
    return ThoraxNet(
        backbone=cfg.model.backbone,
        num_classes=cfg.num_classes,
        dropout=cfg.model.dropout,
        pretrained=cfg.model.pretrained if pretrained is None else pretrained,
    )


def get_cam_layer(model: ThoraxNet, layer_path: str) -> nn.Module:
    """Resolve a dotted layer path (e.g. ``features.denseblock4``) on the model."""
    return model.get_submodule(layer_path)


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(
    path: str | Path,
    model: ThoraxNet,
    cfg: Config,
    thresholds: list[float] | None = None,
    temperature: float = 1.0,
    metrics: dict[str, Any] | None = None,
    platt: dict[str, list[float]] | None = None,
    operating_points: dict[str, list[float]] | None = None,
) -> None:
    """Save a self-describing checkpoint made only of tensors and plain Python types."""
    state = {k.removeprefix("module."): v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "version": CHECKPOINT_VERSION,
        "state_dict": state,
        "backbone": model.backbone_name,
        "classes": list(cfg.classes),
        "dropout": float(cfg.model.dropout),
        "img_size": int(cfg.preprocess.img_size),
        "mean": list(cfg.preprocess.mean),
        "std": list(cfg.preprocess.std),
        "clahe": bool(cfg.preprocess.clahe.enabled),
        "thresholds": list(thresholds) if thresholds is not None else None,
        "temperature": float(temperature),
        "platt": {"a": list(platt["a"]), "b": list(platt["b"])} if platt else None,
        "operating_points": {k: [float(t) for t in v] for k, v in operating_points.items()}
        if operating_points
        else None,
        "metrics": metrics or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[ThoraxNet, dict[str, Any]]:
    """Load a checkpoint produced by ``save_checkpoint`` or ``notebooks/train_kaggle.py``.

    Returns the model in eval mode and the metadata dict (classes, thresholds, temperature, ...).
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ThoraxNet(
        backbone=ckpt["backbone"],
        num_classes=len(ckpt["classes"]),
        dropout=ckpt.get("dropout", 0.3),
        pretrained=False,
    )
    state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
