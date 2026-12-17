"""Pure-PyTorch Grad-CAM++ (2D) and automatic bounding-box extraction from heat maps."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates of the image it refers to."""

    x: int
    y: int
    w: int
    h: int
    score: float  # mean heat-map intensity inside the box, in [0, 1]

    def scaled(self, sx: float, sy: float) -> Box:
        return Box(round(self.x * sx), round(self.y * sy), round(self.w * sx), round(self.h * sy), self.score)


class GradCAMPlusPlus:
    """Grad-CAM++ (Chattopadhay et al., 2018) via forward/backward hooks on one conv layer.

    For a logit ``S`` the closed-form weights (exponential trick) are::

        alpha = g² / (2 g² + Σ_hw(A) · g³)         w_k = Σ_hw alpha · ReLU(g)
        CAM   = ReLU(Σ_k w_k · A_k)                 (then min-max normalised to [0, 1])

    where ``A`` are the layer activations and ``g = ∂S/∂A``.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self._acts: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._on_forward)

    # hooks -----------------------------------------------------------------------------
    def _on_forward(self, _module: nn.Module, _inp: tuple, out: torch.Tensor) -> torch.Tensor:
        """Cut the autograd graph at the target layer.

        Grad-CAM++ only needs ``dS/dA`` for the activations ``A`` of this layer, so everything
        upstream runs without autograd (no stored activations: far less memory, no backward pass
        through the whole network) and only the tail after the layer is differentiated.
        The returned leaf replaces the layer output; the result is mathematically identical.
        """
        self._acts = out.detach().requires_grad_(True)
        return self._acts

    def close(self) -> None:
        self._handle.remove()

    def __enter__(self) -> GradCAMPlusPlus:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # core ------------------------------------------------------------------------------
    @staticmethod
    def _cam_from(acts: torch.Tensor, grads: torch.Tensor) -> torch.Tensor:
        g2, g3 = grads.pow(2), grads.pow(3)
        sum_a = acts.sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * g2 + sum_a * g3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = g2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        return F.relu((weights * acts).sum(dim=1, keepdim=True))  # (1, 1, h, w)

    def __call__(self, x: torch.Tensor, class_indices: list[int]) -> dict[int, np.ndarray]:
        """Heat maps (``(H, W)`` float32 in [0, 1], input resolution) for each requested class."""
        if x.ndim != 3 and not (x.ndim == 4 and x.shape[0] == 1):
            raise ValueError("Expected a single image tensor (3,H,W) or (1,3,H,W)")
        x = (x if x.ndim == 4 else x[None]).detach().clone()
        h, w = x.shape[-2:]
        was_training = self.model.training
        self.model.eval()
        # Freeze parameters so nothing upstream of the hook records a graph (restored in `finally`).
        params = list(self.model.parameters())
        saved = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(False)
        maps: dict[int, np.ndarray] = {}
        try:
            with torch.enable_grad():
                logits = self.model(x)
                if self._acts is None:
                    raise RuntimeError("Grad-CAM++ hook did not fire; check the target layer")
                acts = self._acts
                for k, c in enumerate(class_indices):
                    acts.grad = None
                    logits[0, c].backward(retain_graph=k < len(class_indices) - 1)
                    if acts.grad is None:
                        raise RuntimeError("No gradient reached the target layer")
                    cam = self._cam_from(acts.detach(), acts.grad.detach())
                    cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                    cam = cam - cam.min()
                    cam = cam / (cam.max() + 1e-8)
                    maps[c] = cam.cpu().numpy().astype(np.float32)
        finally:
            for p, flag in zip(params, saved, strict=True):
                p.requires_grad_(flag)
            self.model.train(was_training)
            self._acts = None
        return maps


def extract_boxes(
    heatmap: np.ndarray,
    threshold: float = 0.65,
    min_area_frac: float = 0.01,
    max_boxes: int = 3,
) -> list[Box]:
    """Bounding boxes around connected regions of ``heatmap >= threshold``.

    Regions smaller than ``min_area_frac`` of the image are discarded; the ``max_boxes`` regions
    with the largest (area × mean heat) are returned, strongest first.
    """
    binary = (heatmap >= threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * heatmap.shape[0] * heatmap.shape[1]
    found: list[tuple[float, Box]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, [cnt], -1, 1, thickness=-1)
        score = float(heatmap[mask.astype(bool)].mean())
        found.append((area * score, Box(x, y, w, h, score)))
    found.sort(key=lambda t: t[0], reverse=True)
    return [b for _, b in found[:max_boxes]]


def overlay_heatmap(
    gray: np.ndarray,
    heatmap: np.ndarray,
    boxes: list[Box] | None = None,
    alpha: float = 0.45,
    label: str | None = None,
    box_color: tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    """Blend a JET heat map over a grayscale image and draw boxes. Returns RGB uint8.

    ``boxes`` must already be in ``gray`` pixel coordinates (use ``Box.scaled`` if needed).
    """
    h, w = gray.shape
    hm = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    colour = cv2.cvtColor(cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    # Fade the overlay where the heat is low so healthy tissue stays readable.
    a = (alpha * hm)[..., None]
    out = (base * (1 - a) + colour * a).astype(np.uint8)
    thickness = max(2, round(min(h, w) / 200))
    for b in boxes or []:
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), box_color, thickness)
        if label:
            text = f"{label} {b.score:.2f}"
            scale = max(0.5, min(h, w) / 900)
            cv2.putText(out, text, (b.x, max(12, b.y - 6)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        box_color, max(1, thickness // 2), cv2.LINE_AA)
    return out
