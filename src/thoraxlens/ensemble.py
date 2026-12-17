"""Build a calibrated ensemble from several trained checkpoints and their exported logits.

Members are combined by averaging per-class z-scored logits (statistics from VALIDATION), then a
per-class Platt map and the operating points are fitted on the averaged validation logit. Test is
used only to report metrics. Output: ``models/ensemble.json`` (+ member checkpoints next to it).

    python -m thoraxlens.ensemble \
        --member d320=out_d320/logits.npz,out_d320/best_model.pt \
        --member cnx=out_cnx/logits.npz,out_cnx/best_model.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .evaluate import (
    apply_platt,
    compute_metrics,
    fit_operating_points,
    fit_platt,
    operating_point_metrics,
    plot_roc_curves,
)

FORMAT = "thoraxlens-ensemble-v1"


def zscore_stats(val_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class mean / std of VALIDATION logits (std floored to avoid division by zero)."""
    v = val_logits.astype(np.float64)
    return v.mean(0), v.std(0) + 1e-6


def combine(per_member: list[np.ndarray], stats: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Average the z-scored logits of the members (the ensemble logit)."""
    return np.mean([(z.astype(np.float64) - mu) / sd for z, (mu, sd) in zip(per_member, stats, strict=True)], 0)


def convert_checkpoint(src: Path, dst: Path, half: bool) -> None:
    """Copy a checkpoint, optionally storing floating-point weights in fp16 (loaded back as fp32)."""
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    if half:
        ckpt["state_dict"] = {k: v.half() if v.dtype == torch.float32 else v for k, v in ckpt["state_dict"].items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst)


def build_ensemble(
    members: dict[str, tuple[Path, Path]],
    models_dir: Path,
    metrics_path: Path,
    logits_out: Path,
    roc_png: Path | None = None,
    half_above_mb: float = 90.0,
) -> dict[str, Any]:
    names = list(members)
    data = {n: np.load(members[n][0]) for n in names}
    ref = data[names[0]]
    classes = [str(c) for c in ref["classes"]]
    for n in names[1:]:
        for k in ("val_y", "test_y"):
            assert np.array_equal(data[n][k], ref[k]), f"{n}: {k} differs (different split?)"
        assert [str(c) for c in data[n]["classes"]] == classes, f"{n}: classes differ"
    v_y, t_y = ref["val_y"].astype(np.float64), ref["test_y"].astype(np.float64)

    stats = [zscore_stats(data[n]["val_logits"]) for n in names]
    v_z = combine([data[n]["val_logits"] for n in names], stats)
    t_z = combine([data[n]["test_logits"] for n in names], stats)

    a, b = fit_platt(v_z, v_y)
    ops = fit_operating_points(v_y, apply_platt(v_z, a, b))
    t_prob = apply_platt(t_z, a, b)

    base = compute_metrics(t_y, t_prob, classes, ops["youden"])
    v_auc = compute_metrics(v_y, apply_platt(v_z, a, b), classes, ops["youden"])["macro_auc"]
    metrics: dict[str, Any] = {
        "model": "ensemble",
        "members": names,
        "macro_auc": base["macro_auc"],
        "macro_f1": base["macro_f1"],
        "val_macro_auc": v_auc,
        "per_class": base["per_class"],
        "thresholds": ops["youden"],
        "n_samples": base["n_samples"],
        "calibration": "platt_per_class",
    }
    for c in classes:
        metrics["per_class"][c]["thresholds"] = {k: float(v[classes.index(c)]) for k, v in ops.items()}
    metrics["operating_points"] = {k: operating_point_metrics(t_y, t_prob, v) for k, v in ops.items()}

    entries = []
    models_dir.mkdir(parents=True, exist_ok=True)
    for n, (_, ckpt_path) in members.items():
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        fname = f"{meta['backbone']}_{meta['img_size']}.pt"
        half = ckpt_path.stat().st_size / 1e6 > half_above_mb
        convert_checkpoint(ckpt_path, models_dir / fname, half)
        mu, sd = stats[names.index(n)]
        entries.append({"name": n, "checkpoint": fname, "backbone": meta["backbone"], "img_size": int(meta["img_size"]),
                        "fp16": half, "mu": mu.tolist(), "sd": sd.tolist()})

    spec = {
        "format": FORMAT,
        "classes": classes,
        "members": entries,
        "platt": {"a": a, "b": b},
        "thresholds": ops["youden"],
        "operating_points": {k: [float(t) for t in v] for k, v in ops.items()},
        "mean": [float(x) for x in torch.load(members[names[0]][1], map_location="cpu", weights_only=True)["mean"]],
        "std": [float(x) for x in torch.load(members[names[0]][1], map_location="cpu", weights_only=True)["std"]],
        "clahe": False,
        "metrics": {"macro_auc": metrics["macro_auc"]},
    }
    (models_dir / "ensemble.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(logits_out, val_logits=v_z.astype(np.float32), val_y=ref["val_y"],
                        test_logits=t_z.astype(np.float32), test_y=ref["test_y"], classes=np.array(classes))
    if roc_png is not None:
        plot_roc_curves(t_y, t_prob, classes, roc_png)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--member", action="append", required=True, metavar="NAME=LOGITS.npz,CHECKPOINT.pt")
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    ap.add_argument("--logits-out", type=Path, default=Path("reports/logits.npz"))
    ap.add_argument("--roc", type=Path, default=Path("reports/roc_curves.png"))
    args = ap.parse_args()
    members = {}
    for spec in args.member:
        name, rest = spec.split("=", 1)
        logits, ckpt = rest.split(",", 1)
        members[name] = (Path(logits), Path(ckpt))
    m = build_ensemble(members, args.models_dir, args.metrics, args.logits_out, args.roc)
    print(f"ensemble of {m['members']}: test macro-AUC {m['macro_auc']:.4f}  (val {m['val_macro_auc']:.4f})")
    for k, v in m["operating_points"].items():
        print(f"{k:<7s} sens {v['macro_sensitivity']:.3f}  spec {v['macro_specificity']:.3f}  "
              f"F1 {v['macro_f1']:.3f}  alerts/normal image {v['alerts_per_normal_image']:.2f}")


if __name__ == "__main__":
    main()
