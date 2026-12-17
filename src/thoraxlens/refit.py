"""Re-fit calibration and operating points locally from exported logits (no dataset, no GPU).

The Kaggle recalibration run writes ``logits.npz`` (validation + test logits and labels). With it,
thresholds and Platt scaling can be changed here and written back into the checkpoint::

    python -m thoraxlens.refit --logits reports/logits.npz --checkpoint models/best_model.pt

Everything is fitted on VALIDATION; test is only used to report metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import apply_platt, compute_metrics, fit_operating_points, fit_platt, operating_point_metrics


def refit(logits_path: Path, ckpt_path: Path, metrics_path: Path | None) -> dict:
    d = np.load(logits_path)
    v_z, v_y = d["val_logits"].astype(np.float64), d["val_y"].astype(np.float64)
    t_z, t_y = d["test_logits"].astype(np.float64), d["test_y"].astype(np.float64)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    classes = list(ckpt["classes"])
    assert [str(c) for c in d["classes"]] == classes, "logits and checkpoint have different classes"

    a, b = fit_platt(v_z, v_y)
    ops = fit_operating_points(v_y, apply_platt(v_z, a, b))
    t_prob = apply_platt(t_z, a, b)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path and metrics_path.exists() else {}
    base = compute_metrics(t_y, t_prob, classes, ops["youden"])
    metrics.update(macro_auc=base["macro_auc"], macro_f1=base["macro_f1"], thresholds=ops["youden"])
    for c in classes:  # keep extra per-class keys (prevalence...) and refresh the Youden numbers
        metrics.setdefault("per_class", {}).setdefault(c, {}).update(base["per_class"][c])
        metrics["per_class"][c]["thresholds"] = {k: float(v[classes.index(c)]) for k, v in ops.items()}
    metrics["operating_points"] = {k: operating_point_metrics(t_y, t_prob, v) for k, v in ops.items()}
    metrics["calibration"] = "platt_per_class"

    ckpt.update(thresholds=ops["youden"], platt={"a": a, "b": b},
                operating_points={k: [float(t) for t in v] for k, v in ops.items()})
    torch.save(ckpt, ckpt_path)
    if metrics_path:
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logits", type=Path, default=Path("reports/logits.npz"))
    ap.add_argument("--checkpoint", type=Path, default=Path("models/best_model.pt"))
    ap.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    args = ap.parse_args()
    m = refit(args.logits, args.checkpoint, args.metrics)
    for k, v in m["operating_points"].items():
        print(f"{k:<7s} sens {v['macro_sensitivity']:.3f}  spec {v['macro_specificity']:.3f}  "
              f"F1 {v['macro_f1']:.3f}  alerts/normal image {v['alerts_per_normal_image']:.2f}")


if __name__ == "__main__":
    main()
