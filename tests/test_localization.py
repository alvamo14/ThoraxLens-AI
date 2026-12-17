"""Localisation metrics against hand-made cases (no dataset needed)."""

import numpy as np
import pandas as pd
import pytest

from thoraxlens.localization import (
    aggregate,
    box_metrics,
    heat_metrics,
    iou,
    patient_bootstrap,
    read_annotations,
)


def test_iou_identical_disjoint_and_half_overlap():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_box_metrics_any_vs_top():
    gt = [(0, 0, 10, 10)]
    pred = [((50, 50, 10, 10), 0.9), ((0, 0, 10, 10), 0.4)]  # best-scoring box misses, second one hits
    any_, top = box_metrics(pred, gt)
    assert any_ == pytest.approx(1.0) and top == 0.0
    assert box_metrics([], gt) == (0.0, 0.0)  # no box predicted counts as a miss


def test_heat_metrics_hit_energy_area_and_rescaling():
    heat = np.zeros((10, 10), np.float32)
    heat[2:4, 2:4] = 1.0
    hit, energy, area = heat_metrics(heat, [(200, 200, 200, 200)], (1000, 1000))  # = cells 2..4 of the map
    assert hit and energy == pytest.approx(1.0) and area == pytest.approx(0.04)
    miss = heat_metrics(heat, [(600, 600, 100, 100)], (1000, 1000))
    assert miss[0] is False and miss[1] == 0.0
    assert heat_metrics(np.zeros((10, 10), np.float32), [(0, 0, 500, 500)], (1000, 1000))[:2] == (False, 0.0)


def test_read_annotations_maps_infiltrate_and_drops_empty_columns(tmp_path):
    csv = tmp_path / "bbox.csv"
    csv.write_text("Image Index,Finding Label,Bbox [x,y,w,h],,,\n"
                   "00000001_000.png,Infiltrate,1.5,2.5,3.5,4.5\n", encoding="utf-8")
    ann = read_annotations(csv)
    assert list(ann.columns) == ["image", "cls", "x", "y", "w", "h", "patient"]
    assert ann.loc[0, "cls"] == "Infiltration" and ann.loc[0, "patient"] == "00000001"


def _rows(n=40, seed=0):
    rng = np.random.default_rng(seed)
    d = {"image": [f"{i:08d}_000.png" for i in range(n)], "patient": [f"{i // 2:08d}" for i in range(n)],
         "cls": ["Mass" if i % 2 else "Nodule" for i in range(n)], "n_boxes": rng.integers(0, 3, n),
         "iou_any": rng.random(n), "iou_top": rng.random(n), "hit": rng.integers(0, 2, n).astype(float),
         "energy": rng.random(n), "area": rng.random(n) * 0.1, "null_iou_any": rng.random(n) * 0.1,
         "null_iou_top": rng.random(n) * 0.1, "null_hit": rng.random(n) * 0.2}
    for t in (0.1, 0.3, 0.5):
        d[f"null_iou_any@{t}"] = rng.random(n) * 0.1
    return pd.DataFrame(d)


def test_aggregate_and_patient_bootstrap_cover_the_mean():
    rows = _rows()
    agg = aggregate(rows)
    assert agg["overall"]["n"] == 40 and set(agg["per_class"]) == {"Mass", "Nodule"}
    assert agg["overall"]["iou_any"] == pytest.approx(rows["iou_any"].mean())
    ci = patient_bootstrap(rows, ["iou_any", "hit"], 300, seed=1)
    for m in ("iou_any", "hit"):
        lo, hi = ci[m]
        assert lo <= rows[m].mean() <= hi


def test_config_localization_lists_are_consistent_with_the_report():
    """The app's reliability warning must agree with the measured report and with the class list."""
    import json
    from pathlib import Path

    from thoraxlens.config import load_config, validate

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/config.yaml")
    report = json.loads((root / "reports/localization.json").read_text(encoding="utf-8"))["per_class"]
    assert set(cfg.explain.localization_unreliable) == {"Nodule", "Pneumothorax"}
    for c in cfg.explain.localization_validated:  # every "validated" class clearly beats its null control
        assert report[c]["hit"] > report[c]["null_hit"] + 0.05 and report[c]["iou_any"] > report[c]["null_iou_any"], c
    for c in cfg.explain.localization_unreliable:  # unreliable ones are at / near the null baseline
        assert report[c]["hit"] < 0.25, c
    cfg.explain.localization_validated.append(cfg.explain.localization_unreliable[0])
    with pytest.raises(ValueError):
        validate(cfg)
