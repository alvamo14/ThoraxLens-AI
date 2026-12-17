"""Training loop: AMP, weighted BCE, warm-up + cosine LR, EMA weights, early stopping.

Usage (any machine with the NIH data under ``data.root``)::

    python -m thoraxlens.train --config configs/config.yaml

For the full 112,120-image run use ``notebooks/train_kaggle.py`` (cached data pipeline).
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import Config, load_config
from .dataset import ChestXrayDataset, build_image_index, make_splits
from .evaluate import (
    apply_platt,
    compute_metrics,
    fit_operating_points,
    fit_platt,
    fit_temperature,
    operating_point_metrics,
    plot_roc_curves,
    predict_logits,
    save_metrics,
)
from .model import ThoraxNet, build_model, save_checkpoint

log = logging.getLogger("thoraxlens.train")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pos_weight(labels: np.ndarray, max_weight: float) -> torch.Tensor:
    """``neg / pos`` per class, clipped so ultra-rare classes (Hernia) do not destabilise training."""
    pos = labels.sum(0)
    neg = len(labels) - pos
    w = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
    return torch.from_numpy(np.clip(w, 1.0, max_weight)).float()


class EMA:
    """Exponential moving average of model weights (evaluated instead of the raw weights)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values(), strict=True):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                e.copy_(m)


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    aucs = [roc_auc_score(y[:, i], p[:, i]) for i in range(y.shape[1]) if y[:, i].min() != y[:, i].max()]
    return float(np.mean(aucs)) if aucs else 0.0


def build_loaders(cfg: Config, splits: dict, image_index: dict) -> dict[str, DataLoader]:
    t = cfg.train
    loaders = {}
    for name, frame in splits.items():
        train = name == "train"
        loaders[name] = DataLoader(
            ChestXrayDataset(frame, image_index, cfg, train=train),
            batch_size=t.batch_size,
            shuffle=train,
            drop_last=train,
            num_workers=t.num_workers,
            pin_memory=t.pin_memory and torch.cuda.is_available(),
            persistent_workers=False,
        )
    return loaders


def train(cfg: Config, splits: dict, image_index: dict, out_path: str | Path | None = None) -> dict:
    """Train, calibrate on validation, evaluate on test, and write checkpoint + reports."""
    set_seed(cfg.data.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = cfg.train
    loaders = build_loaders(cfg, splits, image_index)
    model: ThoraxNet = build_model(cfg).to(device)
    ema = EMA(model, t.ema_decay) if t.ema_decay > 0 else None

    pos_weight = compute_pos_weight(loaders["train"].dataset.labels, t.pos_weight_max).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    steps_per_epoch = len(loaders["train"])
    warm = max(1, t.warmup_epochs * steps_per_epoch)
    total = t.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.SequentialLR(
        optim,
        [
            torch.optim.lr_scheduler.LinearLR(optim, start_factor=0.01, total_iters=warm),
            torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, total - warm)),
        ],
        milestones=[warm],
    )
    use_amp = t.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_path = Path(out_path) if out_path else cfg.resolve(cfg.paths.model)
    best_auc, bad_epochs = -1.0, 0
    best_state = None
    for epoch in range(1, t.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
            scaler.step(optim)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            running += loss.item()
        eval_model = ema.module if ema else model
        logits, targets = predict_logits(eval_model, loaders["val"], device, use_amp)
        val_auc = macro_auc(targets, 1 / (1 + np.exp(-logits)))
        log.info(
            "epoch %02d/%d  loss %.4f  val macro-AUC %.4f  (%.0fs)",
            epoch,
            t.epochs,
            running / steps_per_epoch,
            val_auc,
            time.time() - t0,
        )
        if val_auc > best_auc:
            best_auc, bad_epochs = val_auc, 0
            best_state = copy.deepcopy(eval_model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= t.patience:
                log.info("early stopping (no val improvement for %d epochs)", t.patience)
                break

    assert best_state is not None
    final = build_model(cfg, pretrained=False).to(device)
    final.load_state_dict(best_state)

    # Calibration + thresholds are fitted on *validation*; test stays untouched until the end.
    v_logits, v_targets = predict_logits(final, loaders["val"], device, use_amp)
    temperature = fit_temperature(v_logits, v_targets)
    platt_a, platt_b = fit_platt(v_logits, v_targets)
    v_prob = apply_platt(v_logits, platt_a, platt_b)
    ops = fit_operating_points(v_targets, v_prob)
    thresholds = ops["youden"]
    te_logits, te_targets = predict_logits(final, loaders["test"], device, use_amp)
    te_prob = apply_platt(te_logits, platt_a, platt_b)
    metrics = compute_metrics(te_targets, te_prob, cfg.classes, thresholds)
    metrics.update(val_macro_auc=best_auc, temperature=temperature, backbone=cfg.model.backbone)
    metrics["operating_points"] = {k: operating_point_metrics(te_targets, te_prob, v) for k, v in ops.items()}

    save_checkpoint(
        out_path,
        final,
        cfg,
        thresholds,
        temperature,
        {"macro_auc": metrics["macro_auc"]},
        platt={"a": platt_a, "b": platt_b},
        operating_points=ops,
    )
    save_metrics(metrics, cfg.resolve(cfg.paths.metrics))
    plot_roc_curves(te_targets, te_prob, cfg.classes, cfg.resolve(cfg.paths.roc_png))
    log.info("TEST macro-AUC %.4f | checkpoint -> %s", metrics["macro_auc"], out_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ThoraxLens-AI on a local NIH ChestX-ray14 copy")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="checkpoint path (default: paths.model)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    splits = make_splits(cfg)
    index = build_image_index(cfg.resolve(cfg.data.root))
    log.info("train/val/test = %d/%d/%d images", *(len(splits[k]) for k in ("train", "val", "test")))
    train(cfg, splits, index, args.out)


if __name__ == "__main__":
    main()
