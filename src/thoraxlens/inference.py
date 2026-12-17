"""Unified inference: calibrated scores, Grad-CAM++, bounding boxes and MC-Dropout uncertainty.

A ``Predictor`` wraps one model or an ensemble. For an ensemble every member sees the image at its
own resolution; member logits are z-scored with validation statistics and averaged, then mapped to
scores with a per-class Platt fit (all fitted offline, see ``thoraxlens.ensemble``).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import Config, load_config
from .dataset import load_image, normalize_to_tensor, prepare_gray
from .explain import Box, GradCAMPlusPlus, extract_boxes, overlay_heatmap
from .model import ThoraxNet, build_model, get_cam_layer, load_checkpoint

RISK_LOW, RISK_MEDIUM, RISK_HIGH = "low", "medium", "high"


@dataclass
class ClassResult:
    name: str
    prob: float                 # model score (Platt-calibrated when the checkpoint provides it)
    threshold: float            # threshold of the chosen operating point (fitted on validation)
    risk: str                   # low | medium | high
    uncertainty: float | None   # std of MC-Dropout probabilities (None if not requested)
    positive: bool
    priority: bool


@dataclass
class Prediction:
    gray: np.ndarray                                  # uint8 image fed to the model (after CLAHE if used)
    results: list[ClassResult]
    heatmaps: dict[str, np.ndarray] = field(default_factory=dict)
    boxes: dict[str, list[Box]] = field(default_factory=dict)  # in ``gray`` coordinates

    def by_name(self, name: str) -> ClassResult:
        return next(r for r in self.results if r.name == name)

    def overlay(self, name: str, alpha: float = 0.45) -> np.ndarray:
        return overlay_heatmap(self.gray, self.heatmaps[name], self.boxes.get(name), alpha, label=name)


@dataclass
class Member:
    """One network of the ensemble with the statistics used to z-score its logits."""

    model: ThoraxNet
    backbone: str
    img_size: int
    mu: torch.Tensor          # (C,) validation mean of the logits (zeros for a single model)
    sd: torch.Tensor          # (C,) validation std (ones for a single model)
    name: str = ""

    def z(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits - self.mu.to(logits.device)) / self.sd.to(logits.device)


class Predictor:
    """Loads a checkpoint (or ensemble) once and serves predictions (CPU-friendly)."""

    def __init__(
        self,
        model: ThoraxNet | None,
        cfg: Config,
        classes: list[str],
        thresholds: list[float] | None = None,
        temperature: float = 1.0,
        device: str | torch.device = "cpu",
        trained: bool = True,
        platt: dict[str, list[float]] | None = None,
        operating_points: dict[str, list[float]] | None = None,
        members: list[Member] | None = None,
    ) -> None:
        self.device = torch.device(device)
        if members is None:
            assert model is not None, "pass either `model` or `members`"
            c = len(classes)
            members = [Member(model, cfg.model.backbone, cfg.preprocess.img_size, torch.zeros(c), torch.ones(c))]
        self.members = members
        for m in self.members:
            m.model.to(self.device).eval()
        self.model = self.members[0].model  # first member: legacy attribute / display reference
        self.cfg = cfg
        self.classes = classes
        self.thresholds = thresholds or [cfg.inference.default_threshold] * len(classes)
        # Named per-class operating points; older checkpoints only carry the Youden thresholds.
        self.operating_points: dict[str, list[float]] = {"youden": list(self.thresholds)}
        self.operating_points.update(operating_points or {})
        op = cfg.inference.operating_point
        self.default_operating_point = op if op in self.operating_points else "youden"
        self.temperature = temperature
        # Optional per-class Platt scaling (a, b); takes precedence over the global temperature.
        self.platt = (
            (torch.tensor(platt["a"], dtype=torch.float32), torch.tensor(platt["b"], dtype=torch.float32))
            if platt
            else None
        )
        self.trained = trained  # False => random weights (UI demo mode only)

    # construction ----------------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls, path: str | Path | None = None, cfg: Config | None = None, device: str = "cpu"
    ) -> Predictor:
        """Load a single-model ``.pt`` checkpoint, or an ensemble spec (``.json``)."""
        cfg = cfg or load_config()
        path = Path(path) if path else cfg.resolve(cfg.paths.model)
        if path.suffix == ".json":
            return cls.from_ensemble(path, cfg, device)
        model, meta = load_checkpoint(path, device)
        # The checkpoint is authoritative for architecture-related settings.
        cfg.model.backbone = meta["backbone"]
        cfg.preprocess.img_size = meta.get("img_size", cfg.preprocess.img_size)
        cfg.preprocess.mean = meta.get("mean", cfg.preprocess.mean)
        cfg.preprocess.std = meta.get("std", cfg.preprocess.std)
        cfg.preprocess.clahe.enabled = meta.get("clahe", cfg.preprocess.clahe.enabled)
        return cls(model, cfg, meta["classes"], meta.get("thresholds"), meta.get("temperature", 1.0),
                   device, trained=True, platt=meta.get("platt"), operating_points=meta.get("operating_points"))

    @classmethod
    def from_ensemble(cls, spec_path: str | Path, cfg: Config | None = None, device: str = "cpu") -> Predictor:
        cfg = cfg or load_config()
        spec_path = Path(spec_path)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if spec.get("format") != "thoraxlens-ensemble-v1":
            raise ValueError(f"{spec_path}: unsupported ensemble format {spec.get('format')!r}")
        members = []
        for e in spec["members"]:
            model, meta = load_checkpoint(spec_path.parent / e["checkpoint"], device)
            assert meta["classes"] == spec["classes"], f"{e['name']}: classes differ from the ensemble spec"
            members.append(Member(model, e["backbone"], int(e["img_size"]),
                                  torch.tensor(e["mu"], dtype=torch.float32),
                                  torch.tensor(e["sd"], dtype=torch.float32), e["name"]))
        cfg.model.backbone = members[0].backbone
        cfg.preprocess.img_size = members[0].img_size
        cfg.preprocess.mean = spec.get("mean", cfg.preprocess.mean)
        cfg.preprocess.std = spec.get("std", cfg.preprocess.std)
        cfg.preprocess.clahe.enabled = spec.get("clahe", cfg.preprocess.clahe.enabled)
        return cls(None, cfg, spec["classes"], spec.get("thresholds"), 1.0, device, trained=True,
                   platt=spec.get("platt"), operating_points=spec.get("operating_points"), members=members)

    @classmethod
    def untrained(cls, cfg: Config | None = None) -> Predictor:
        """Randomly initialised network — only for UI smoke tests, never for diagnosis."""
        cfg = cfg or load_config()
        return cls(build_model(cfg, pretrained=False), cfg, list(cfg.classes), trained=False)

    @property
    def description(self) -> str:
        """Short human-readable model description for the UI."""
        parts = [f"{m.backbone} {m.img_size}px" for m in self.members]
        return ("ensemble: " if len(parts) > 1 else "") + " + ".join(parts)

    # inference -------------------------------------------------------------------------
    def _prep(self, gray: np.ndarray, member: Member, use_clahe: bool) -> tuple[np.ndarray, torch.Tensor]:
        """Image as seen by one member (its own resolution), plus the normalised tensor."""
        pp = dataclasses.replace(self.cfg.preprocess, img_size=member.img_size)
        prepared = prepare_gray(gray, pp, use_clahe)
        return prepared, normalize_to_tensor(prepared, pp)

    def _risk(self, prob: float, thr: float) -> str:
        if prob >= thr:
            return RISK_HIGH
        return RISK_MEDIUM if prob >= self.cfg.inference.risk_medium_ratio * thr else RISK_LOW

    def _calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """Ensemble logit -> score: per-class Platt if available, else the global temperature."""
        if self.platt is not None:
            a, b = self.platt
            return torch.sigmoid(logits * a.to(logits.device) + b.to(logits.device))
        return torch.sigmoid(logits / self.temperature)

    def _ensemble_logit(self, per_member: list[torch.Tensor]) -> torch.Tensor:
        """Mean of z-scored member logits (the identity for a single un-normalised model)."""
        return torch.stack([m.z(z) for m, z in zip(self.members, per_member, strict=True)]).mean(0)

    def predict(
        self,
        image: np.ndarray | str | Path,
        use_clahe: bool = False,
        mc_samples: int = 0,
        cam_classes: list[str] | None = None,
        cam_top_k: int = 0,
        operating_point: str | None = None,
    ) -> Prediction:
        """Full pipeline for one radiograph.

        ``cam_classes`` lists pathologies to explain; ``cam_top_k`` adds the k most probable ones.
        ``mc_samples > 0`` enables MC-Dropout uncertainty. ``operating_point`` picks the per-class
        thresholds (``youden`` | ``f1`` | ``spec90``); default from ``config.inference.operating_point``.
        """
        gray = load_image(image) if isinstance(image, (str, Path)) else image
        preps = [self._prep(gray, m, use_clahe) for m in self.members]
        xs = [p[1][None].to(self.device) for p in preps]
        display = preps[0][0]  # uint8 image shown in the UI (first member's resolution)

        with torch.no_grad():
            member_logits = [m.model(x) for m, x in zip(self.members, xs, strict=True)]
            probs = self._calibrate(self._ensemble_logit(member_logits))[0].cpu().numpy()

            unc = None
            if mc_samples > 0:
                mc = [m.model.mc_predict(x, mc_samples) for m, x in zip(self.members, xs, strict=True)]  # (S,1,C)
                z = torch.stack([m.z(s) for m, s in zip(self.members, mc, strict=True)]).mean(0)
                unc = self._calibrate(z[:, 0]).std(0).cpu().numpy()

        thresholds = self.operating_points[operating_point or self.default_operating_point]
        priority = set(self.cfg.priority_classes)
        results = []
        for i, name in enumerate(self.classes):
            thr = float(thresholds[i])
            results.append(
                ClassResult(name, float(probs[i]), thr, self._risk(float(probs[i]), thr),
                            float(unc[i]) if unc is not None else None, bool(probs[i] >= thr),
                            name in priority)
            )

        wanted = list(dict.fromkeys((cam_classes or []) + [
            self.classes[i] for i in np.argsort(-probs)[:cam_top_k]]))
        pred = Prediction(display, results)
        if wanted:
            idx = [self.classes.index(n) for n in wanted]
            maps = self._heatmaps(xs, idx, display.shape)
            ex = self.cfg.explain
            for n, i in zip(wanted, idx, strict=True):
                pred.heatmaps[n] = maps[i]
                pred.boxes[n] = extract_boxes(maps[i], ex.cam_threshold, ex.min_area_frac, ex.max_boxes)
        return pred

    def _heatmaps(self, xs: list[torch.Tensor], idx: list[int], shape: tuple[int, int]) -> dict[int, np.ndarray]:
        """Grad-CAM++ per member, resized to the display resolution and averaged (min-max renormalised)."""
        per_member = []
        for m, x in zip(self.members, xs, strict=True):
            layer = get_cam_layer(m.model, self.cfg.model.cam_layers[m.backbone])
            with GradCAMPlusPlus(m.model, layer) as cam:
                per_member.append(cam(x, idx))
        out: dict[int, np.ndarray] = {}
        for c in idx:
            maps = [hm[c] if hm[c].shape == shape else cv2.resize(hm[c], (shape[1], shape[0]),
                                                                   interpolation=cv2.INTER_LINEAR)
                    for hm in per_member]
            avg = np.mean(maps, 0).astype(np.float32)
            if len(maps) > 1:  # averaging flattens the peak: restore the [0, 1] range
                avg = avg - avg.min()
                avg = avg / (avg.max() + 1e-8) if avg.max() > 0 else avg
            out[c] = avg
        return out
