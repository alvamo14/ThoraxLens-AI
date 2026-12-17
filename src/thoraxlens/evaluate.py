"""Evaluation: Macro-AUC, per-pathology AUC, Youden-optimal thresholds, F1 and ROC curves."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


@torch.no_grad()
def predict_logits(
    model: nn.Module, loader: DataLoader, device: torch.device | str, amp: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a loader; return ``(logits, targets)`` as float32 arrays."""
    model.eval()
    logits, targets = [], []
    use_amp = amp and torch.device(device).type == "cuda"
    for x, y in loader:
        with torch.autocast(device_type=torch.device(device).type, enabled=use_amp):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        targets.append(y)
    return torch.cat(logits).numpy(), torch.cat(targets).numpy()


def _bce_np(z: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy of ``sigmoid(z)`` against ``y`` (numerically stable)."""
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Temperature scaling: scalar ``T`` minimising BCE of ``sigmoid(logits / T)``.

    Uses a bounded 1-D search over ``log T`` (no gradient optimiser that can silently stall at
    its starting point), so ``T == 1`` is only returned when it really is the optimum.
    """
    from scipy.optimize import minimize_scalar

    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    res = minimize_scalar(
        lambda lt: _bce_np(z / np.exp(lt), y),
        bounds=(np.log(0.25), np.log(10.0)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(np.exp(res.x))


def fit_platt(logits: np.ndarray, targets: np.ndarray) -> tuple[list[float], list[float]]:
    """Per-class Platt scaling: ``p_c = sigmoid(a_c * z_c + b_c)`` fitted on validation logits.

    Returns ``(a, b)`` lists with one entry per class. Classes with a single label value in the
    data keep the identity map ``(1, 0)``.
    """
    from scipy.optimize import minimize

    a_list, b_list = [], []
    for c in range(logits.shape[1]):
        z = np.asarray(logits[:, c], dtype=np.float64)
        y = np.asarray(targets[:, c], dtype=np.float64)
        if y.min() == y.max():
            a_list.append(1.0)
            b_list.append(0.0)
            continue

        def nll(w: np.ndarray, z: np.ndarray = z, y: np.ndarray = y) -> tuple[float, np.ndarray]:
            s = w[0] * z + w[1]
            p = 1.0 / (1.0 + np.exp(-s))
            loss = float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))
            g = p - y
            return loss, np.array([np.mean(g * z), np.mean(g)])

        w = minimize(nll, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B").x
        a_list.append(float(w[0]))
        b_list.append(float(w[1]))
    return a_list, b_list


def apply_platt(logits: np.ndarray, a: list[float], b: list[float]) -> np.ndarray:
    """Probabilities from logits using per-class Platt parameters."""
    z = logits * np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold maximising Youden's J = TPR - FPR."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    best = int(np.argmax(j))
    t = float(thr[best])
    return t if np.isfinite(t) else 1.0


def specificity_threshold(y_true: np.ndarray, y_prob: np.ndarray, specificity: float = 0.9) -> float:
    """Lowest threshold whose specificity on ``y_true`` negatives is at least ``specificity``."""
    neg = np.sort(y_prob[y_true == 0])
    if neg.size == 0:
        return 0.5
    k = min(int(np.ceil(specificity * neg.size)), neg.size - 1)
    return float(np.nextafter(neg[k - 1], np.inf)) if k > 0 else float(neg[0])


def f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold maximising F1 (precision/recall balance)."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))]) if thr.size else 0.5


# Named operating points (per-class thresholds fitted on validation). Order = UI order.
OPERATING_POINTS = ("youden", "f1", "spec90")


def fit_operating_points(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, list[float]]:
    """Per-class thresholds for every named operating point (fit on VALIDATION only)."""
    fns = {"youden": youden_threshold, "f1": f1_threshold, "spec90": specificity_threshold}
    out: dict[str, list[float]] = {}
    for name in OPERATING_POINTS:
        out[name] = [
            fns[name](y_true[:, i], y_prob[:, i]) if y_true[:, i].min() != y_true[:, i].max() else 0.5
            for i in range(y_true.shape[1])
        ]
    # "Specificity >= 90%": never looser than Youden (when Youden is already above 90% keep it).
    out["spec90"] = [max(s, y) for s, y in zip(out["spec90"], out["youden"], strict=True)]
    return out


def operating_point_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresholds: list[float]) -> dict[str, float]:
    """Macro sensitivity / specificity / F1 and mean positives per normal ('No Finding') image."""
    from sklearn.metrics import f1_score

    pred = y_prob >= np.asarray(thresholds)
    sens, spec, f1s = [], [], []
    for i in range(y_true.shape[1]):
        yt = y_true[:, i].astype(bool)
        if yt.all() or not yt.any():
            continue
        sens.append(float(pred[yt, i].mean()))
        spec.append(float((~pred[~yt, i]).mean()))
        f1s.append(float(f1_score(yt, pred[:, i], zero_division=0)))
    normal = y_true.sum(1) == 0
    return {
        "macro_sensitivity": float(np.mean(sens)),
        "macro_specificity": float(np.mean(spec)),
        "macro_f1": float(np.mean(f1s)),
        "alerts_per_normal_image": float(pred[normal].sum(1).mean()) if normal.any() else float("nan"),
    }


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """AUC per class + macro AUC. Thresholds default to Youden-optimal *on this data*.

    Pass thresholds fitted on the validation split when scoring the test split, otherwise the
    reported F1 is optimistically biased.
    """
    from sklearn.metrics import f1_score, roc_auc_score

    per_class: dict[str, dict[str, float | None]] = {}
    aucs: list[float] = []
    used: list[float] = []
    for i, name in enumerate(classes):
        yt, yp = y_true[:, i], y_prob[:, i]
        prevalence = float(yt.mean()) if len(yt) else 0.0
        if yt.min() == yt.max():  # AUC undefined with a single class present
            per_class[name] = {"auc": None, "threshold": None, "f1": None, "prevalence": prevalence}
            used.append(0.5)
            continue
        auc = float(roc_auc_score(yt, yp))
        thr = thresholds[i] if thresholds is not None else youden_threshold(yt, yp)
        f1 = float(f1_score(yt, yp >= thr, zero_division=0))
        per_class[name] = {"auc": auc, "threshold": float(thr), "f1": f1, "prevalence": prevalence}
        aucs.append(auc)
        used.append(float(thr))
    f1s = [v["f1"] for v in per_class.values() if v["f1"] is not None]
    return {
        "macro_auc": float(np.mean(aucs)) if aucs else None,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "per_class": per_class,
        "thresholds": used,
        "n_samples": int(len(y_true)),
    }


def plot_roc_curves(y_true: np.ndarray, y_prob: np.ndarray, classes: list[str], out_path: str | Path) -> None:
    """Save one ROC curve per pathology in a single figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve

    fig, ax = plt.subplots(figsize=(8, 7))
    for i, name in enumerate(classes):
        if y_true[:, i].min() == y_true[:, i].max():
            continue
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, lw=1.3, label=f"{name} ({auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves — test split")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_metrics(metrics: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
