"""Quantitative check of the Grad-CAM++ localisation against NIH's annotated boxes.

usage: python -m thoraxlens.localization --images DIR --annotations BBox_List_2017.csv
           [--model models/ensemble.json] [--out reports/localization.json] [--bootstrap 1000]

NIH released ``BBox_List_2017.csv``: 984 hand-drawn boxes on 880 radiographs (8 pathologies), all of
them inside the official ``test_list.txt``, so the model never saw them. Coordinates are in the
1024 x 1024 pixel space of the original images.

Protocol (fixed before looking at any result):
  * every annotated (image, pathology) pair is explained *whatever the model predicts*: this measures
    where the model looks for a given label, not its classification accuracy;
  * boxes come from ``config.explain`` (``cam_threshold``, ``min_area_frac``, ``max_boxes``) unchanged;
    other thresholds are reported as a descriptive sensitivity analysis, never used to pick one;
  * a NULL control pairs the same predicted boxes with the annotated boxes of another image of the
    same pathology, so IoU / pointing numbers can be read against chance;
  * intervals come from a patient-level bootstrap (images of one patient are resampled together).

Metrics per pair: ``iou_any`` (best IoU over predicted x annotated boxes, 0 if no box), ``iou_top``
(highest-scoring predicted box against its best annotated box), ``hit`` (heat-map maximum falls inside
an annotated box: the "pointing game"), ``energy`` (share of heat inside annotated boxes) against
``area`` (share of the image they cover: what a uniform map would obtain).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BoxT = tuple[float, float, float, float]  # x, y, w, h
NIH_TO_CLASS = {"Infiltrate": "Infiltration"}
IOU_THRESHOLDS = (0.1, 0.3, 0.5)


def read_annotations(csv_path: str | Path) -> pd.DataFrame:
    """``image, cls, x, y, w, h`` (class names mapped onto the 14 NIH labels; extra empty columns dropped)."""
    raw = pd.read_csv(csv_path)
    ann = pd.DataFrame({
        "image": raw.iloc[:, 0].astype(str),
        "cls": raw.iloc[:, 1].astype(str).replace(NIH_TO_CLASS),
        "x": raw.iloc[:, 2].astype(float), "y": raw.iloc[:, 3].astype(float),
        "w": raw.iloc[:, 4].astype(float), "h": raw.iloc[:, 5].astype(float),
    })
    ann["patient"] = ann["image"].str.split("_").str[0]
    return ann


def iou(a: BoxT, b: BoxT) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _inside(px: float, py: float, boxes: list[BoxT]) -> bool:
    return any(b[0] <= px <= b[0] + b[2] and b[1] <= py <= b[1] + b[3] for b in boxes)


def box_metrics(pred: list[tuple[BoxT, float]], gt: list[BoxT]) -> tuple[float, float]:
    """(iou_any, iou_top) for predicted ``(box, score)`` pairs against annotated boxes."""
    if not pred or not gt:
        return 0.0, 0.0
    iou_any = max(iou(p, g) for p, _ in pred for g in gt)
    top = max(pred, key=lambda t: t[1])[0]
    return float(iou_any), float(max(iou(top, g) for g in gt))


def heat_metrics(heat: np.ndarray, gt: list[BoxT], size: tuple[float, float]) -> tuple[bool, float, float]:
    """(hit, energy, area) with ``gt`` given in ``size`` = (width, height) pixel space of the image."""
    h, w = heat.shape
    sx, sy = w / size[0], h / size[1]
    mask = np.zeros((h, w), bool)
    for x, y, bw, bh in gt:
        mask[max(0, int(y * sy)):int(np.ceil((y + bh) * sy)), max(0, int(x * sx)):int(np.ceil((x + bw) * sx))] = True
    py, px = np.unravel_index(int(np.argmax(heat)), heat.shape)
    total = float(heat.sum())
    energy = float(heat[mask].sum() / total) if total > 0 else 0.0
    return bool(mask[py, px]) if total > 0 else False, energy, float(mask.mean())


def summarize(rows: pd.DataFrame, prefix: str = "") -> dict[str, float]:
    out = {f"{prefix}iou_any": float(rows[f"{prefix}iou_any"].mean()),
           f"{prefix}iou_top": float(rows[f"{prefix}iou_top"].mean())}
    for t in IOU_THRESHOLDS:
        out[f"{prefix}iou_any@{t}"] = float((rows[f"{prefix}iou_any"] >= t).mean())
    out[f"{prefix}hit"] = float(rows[f"{prefix}hit"].mean())
    return out


def aggregate(rows: pd.DataFrame) -> dict:
    """Overall + per-class means, real vs null, with the energy / area comparison."""
    def block(r: pd.DataFrame) -> dict:
        d = {"n": int(len(r)), **summarize(r), **summarize(r, "null_"),
             "energy": float(r["energy"].mean()), "area": float(r["area"].mean()),
             "no_box": float((r["n_boxes"] == 0).mean())}
        return d
    per_class = {c: block(g) for c, g in rows.groupby("cls")}
    macro = {k: float(np.mean([v[k] for v in per_class.values()])) for k in next(iter(per_class.values()))
             if k != "n"}
    return {"overall": block(rows), "macro_over_classes": macro, "per_class": per_class}


def patient_bootstrap(rows: pd.DataFrame, metrics: list[str], reps: int, seed: int) -> dict[str, list[float]]:
    """95 % percentile intervals of the overall means, resampling patients with all their pairs."""
    rng = np.random.default_rng(seed)
    groups = [g[metrics].to_numpy(float) for _, g in rows.groupby("patient")]
    sums = np.stack([g.sum(0) for g in groups])
    counts = np.array([len(g) for g in groups], float)
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(sums[pick].sum(0) / counts[pick].sum())
    q = np.percentile(np.stack(draws), [2.5, 97.5], axis=0)
    return {m: [float(q[0, i]), float(q[1, i])] for i, m in enumerate(metrics)}


def run(args: argparse.Namespace) -> dict:
    from .config import load_config
    from .dataset import build_image_index, load_image
    from .explain import extract_boxes
    from .inference import Predictor

    cfg = load_config(args.config)
    pred = Predictor.from_checkpoint(args.model, cfg)
    ex = cfg.explain
    ann = read_annotations(args.annotations)
    ann = ann[ann["cls"].isin(pred.classes)]
    if args.limit:
        ann = ann[ann["image"].isin(sorted(ann["image"].unique())[: args.limit])]
    sweep = (0.3, 0.4, 0.5, 0.65, 0.8)
    wanted = set(ann["image"])
    index = {n: p for n, p in build_image_index(args.images).items() if n in wanted}
    print(f"{len(index)}/{len(wanted)} annotated images found under {args.images}", flush=True)

    records, kept = [], {}
    images = sorted(ann["image"].unique())
    for k, name in enumerate(images, 1):
        if name not in index:
            continue
        gray = load_image(index[name])
        oh, ow = gray.shape
        sub = ann[ann["image"] == name]
        classes = sorted(sub["cls"].unique())
        res = pred.predict(gray, cam_classes=classes)
        dh, dw = res.gray.shape
        sx, sy = ow / dw, oh / dh
        for c in classes:
            gt = [tuple(r) for r in sub.loc[sub["cls"] == c, ["x", "y", "w", "h"]].to_numpy(float)]
            heat = res.heatmaps[c]
            # annotations live in the 1024-px space; rescale them to the image actually loaded
            gt_img = [(x * ow / 1024, y * oh / 1024, w * ow / 1024, h * oh / 1024) for x, y, w, h in gt]
            boxes = [((b.x * sx, b.y * sy, b.w * sx, b.h * sy), b.score) for b in res.boxes[c]]
            hit, energy, area = heat_metrics(heat, gt_img, (ow, oh))
            i_any, i_top = box_metrics(boxes, gt_img)
            rec = {"image": name, "patient": name.split("_")[0], "cls": c, "n_boxes": len(boxes),
                   "iou_any": i_any, "iou_top": i_top, "hit": float(hit), "energy": energy, "area": area}
            for t in sweep:
                bt = [((b.x * sx, b.y * sy, b.w * sx, b.h * sy), b.score)
                      for b in extract_boxes(heat, t, ex.min_area_frac, ex.max_boxes)]
                rec[f"sweep_{t}_iou_any"] = box_metrics(bt, gt_img)[0]
            kept[(name, c)] = (boxes, heat, gt_img, (ow, oh))
            records.append(rec)
        if k % 50 == 0:
            print(f"  {k}/{len(images)} images", flush=True)

    rows = pd.DataFrame(records)
    # null control: same prediction, annotation of ANOTHER image with the same pathology
    rng = np.random.default_rng(args.seed)
    by_cls: dict[str, list[tuple]] = {}
    for (name, c), v in kept.items():
        by_cls.setdefault(c, []).append((name, v[2], v[3]))
    null: dict[str, list[float]] = {k: [] for k in (
        "null_iou_any", "null_iou_top", "null_hit", *(f"null_iou_any@{t}" for t in IOU_THRESHOLDS))}
    for r in rows.itertuples():
        boxes, heat, _, _ = kept[(r.image, r.cls)]
        others = [o for o in by_cls[r.cls] if o[0] != r.image]
        a, t, h = [], [], []
        for j in rng.choice(len(others), size=min(20, len(others)), replace=False):
            _, g, size = others[j]
            ia, it = box_metrics(boxes, g)
            a.append(ia), t.append(it), h.append(heat_metrics(heat, g, size)[0])
        # a class with a single annotated image has no other image to borrow boxes from
        mean = (lambda v: float(np.mean(v))) if a else (lambda v: float("nan"))  # noqa: E731
        null["null_iou_any"].append(mean(a))
        null["null_iou_top"].append(mean(t))
        null["null_hit"].append(mean(h))
        for th in IOU_THRESHOLDS:
            null[f"null_iou_any@{th}"].append(mean(np.asarray(a) >= th))
    for k, v in null.items():
        rows[k] = v
    result = aggregate(rows)
    metrics = ["iou_any", "iou_top", "hit", "energy", "area", "null_iou_any", "null_iou_top", "null_hit"]
    result["ci95_overall"] = patient_bootstrap(rows, metrics, args.bootstrap, args.seed) if args.bootstrap else {}
    result["sensitivity_cam_threshold"] = {
        str(t): float(rows[f"sweep_{t}_iou_any"].mean()) for t in sweep}
    result["protocol"] = {
        "model": pred.description, "annotated_images": len(images), "pairs": len(rows),
        "cam_threshold": ex.cam_threshold, "min_area_frac": ex.min_area_frac, "max_boxes": ex.max_boxes,
        "bootstrap": {"resamples": args.bootstrap, "unit": "patient", "seed": args.seed},
        "note": "threshold fixed a priori from config; sensitivity table is descriptive only"}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True, help="dataset root (searched recursively for the PNGs)")
    ap.add_argument("--annotations", required=True, help="BBox_List_2017.csv")
    ap.add_argument("--model", default="models/ensemble.json")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--out", type=Path, default=Path("reports/localization.json"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    o, n = result["overall"], result["protocol"]["pairs"]
    print(f"\n{n} annotated pairs | hit {o['hit']:.3f} (null {o['null_hit']:.3f}) | IoU-any {o['iou_any']:.3f} "
          f"(null {o['null_iou_any']:.3f}) | IoU>=0.1 {o['iou_any@0.1']:.3f} | energy {o['energy']:.3f} "
          f"vs area {o['area']:.3f}\nwritten {args.out}")


if __name__ == "__main__":
    main()
