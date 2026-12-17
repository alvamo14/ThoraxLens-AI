"""End-to-end smoke test of the modular training pipeline on a tiny synthetic NIH-like dataset."""

import json

import cv2
import numpy as np
import pandas as pd

from thoraxlens.dataset import build_image_index, make_splits
from thoraxlens.inference import Predictor
from thoraxlens.train import compute_pos_weight, train


def make_fake_nih(root, classes, n_patients=60, seed=0):
    rng = np.random.default_rng(seed)
    (root / "images_001" / "images").mkdir(parents=True)
    rows = []
    for pid in range(1, n_patients + 1):
        for k in range(int(rng.integers(1, 4))):
            name = f"{pid:08d}_{k:03d}.png"
            labs = list(rng.choice(classes, int(rng.integers(0, 3)), replace=False))
            cv2.imwrite(str(root / "images_001" / "images" / name), rng.integers(0, 255, (96, 96), dtype=np.uint8))
            rows.append({"Image Index": name, "Finding Labels": "|".join(labs) or "No Finding", "Patient ID": pid})
    df = pd.DataFrame(rows)
    df.to_csv(root / "Data_Entry_2017.csv", index=False)
    test_mask = df["Patient ID"] > int(n_patients * 0.75)
    (root / "test_list.txt").write_text("\n".join(df.loc[test_mask, "Image Index"]))
    (root / "train_val_list.txt").write_text("\n".join(df.loc[~test_mask, "Image Index"]))


def test_pos_weight_is_clipped_and_ordered():
    y = np.zeros((1000, 3), np.float32)
    y[:500, 0], y[:10, 1] = 1, 1  # class 2 never positive
    w = compute_pos_weight(y, max_weight=30.0).numpy()
    assert w[0] == 1.0 and w[1] == 30.0 and w[2] == 1.0


def test_train_pipeline_runs_and_writes_usable_artifacts(cfg, tmp_path):
    root = tmp_path / "nih"
    make_fake_nih(root, cfg.classes)
    cfg.data.root = str(root)
    cfg.train.epochs, cfg.train.batch_size, cfg.train.num_workers = 1, 8, 0
    cfg.train.amp = cfg.train.pin_memory = False
    cfg.paths.metrics = str(tmp_path / "metrics.json")
    cfg.paths.roc_png = str(tmp_path / "roc.png")

    splits = make_splits(cfg)
    assert set(splits["train"]["patient_id"]).isdisjoint(splits["test"]["patient_id"])
    metrics = train(cfg, splits, build_image_index(root), tmp_path / "best_model.pt")

    assert (tmp_path / "best_model.pt").exists() and (tmp_path / "roc.png").exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["macro_auc"] == metrics["macro_auc"] and len(saved["thresholds"]) == cfg.num_classes
    pred = Predictor.from_checkpoint(tmp_path / "best_model.pt", cfg)
    out = pred.predict(np.zeros((80, 80), np.uint8), cam_top_k=1)
    assert len(out.results) == cfg.num_classes and len(out.heatmaps) == 1
