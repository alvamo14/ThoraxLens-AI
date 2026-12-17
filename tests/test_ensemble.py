"""Ensemble: offline fit (z-score + Platt + operating points) and the Predictor that applies it."""

import json

import numpy as np
import pytest
import torch

from thoraxlens.compare import _fast_macro_auc, bootstrap, macro_auc
from thoraxlens.ensemble import build_ensemble, combine, zscore_stats
from thoraxlens.evaluate import apply_platt
from thoraxlens.inference import Predictor
from thoraxlens.model import build_model, load_checkpoint, save_checkpoint


def synthetic_logits(path, classes, seed, n_val=400, n_test=500):
    """Logits weakly informative about the labels; labels identical for every seed."""
    lab = np.random.default_rng(123)
    val_y = (lab.random((n_val, len(classes))) < 0.2).astype(np.uint8)
    test_y = (lab.random((n_test, len(classes))) < 0.2).astype(np.uint8)
    rng = np.random.default_rng(seed)
    np.savez(path, val_logits=(2.0 * val_y - 1 + rng.normal(0, 1.5, val_y.shape)).astype(np.float32) * 3 + 5,
             val_y=val_y, test_logits=(2.0 * test_y - 1 + rng.normal(0, 1.5, test_y.shape)).astype(np.float32) * 3 + 5,
             test_y=test_y, classes=np.array(classes))
    return path


@pytest.fixture()
def built(cfg, tmp_path):
    """Two tiny members (DenseNet 64px, ConvNeXt 48px) + fitted ensemble in tmp_path."""
    members = {}
    for name, backbone, size, seed in (("dn", "densenet121", 64, 1), ("cx", "convnext_tiny", 48, 2)):
        cfg.model.backbone, cfg.preprocess.img_size = backbone, size
        torch.manual_seed(seed)
        ckpt = tmp_path / f"{name}_src.pt"
        save_checkpoint(ckpt, build_model(cfg).eval(), cfg, [0.5] * cfg.num_classes)
        members[name] = (synthetic_logits(tmp_path / f"{name}.npz", cfg.classes, seed), ckpt)
    out = tmp_path / "models"
    metrics = build_ensemble(members, out, tmp_path / "metrics.json", tmp_path / "logits.npz", tmp_path / "roc.png",
                             half_above_mb=50)  # ConvNeXt (~110 MB) is stored in fp16, DenseNet (~28 MB) is not
    return members, out, metrics, cfg


def test_build_writes_consistent_artifacts(built):
    members, out, metrics, cfg = built
    spec = json.loads((out / "ensemble.json").read_text())
    assert spec["format"] == "thoraxlens-ensemble-v1" and spec["classes"] == cfg.classes
    assert [m["fp16"] for m in spec["members"]] == [False, True]
    assert {m["img_size"] for m in spec["members"]} == {64, 48}
    for m in spec["members"]:
        assert (out / m["checkpoint"]).exists() and len(m["mu"]) == len(m["sd"]) == cfg.num_classes
    assert metrics["members"] == ["dn", "cx"] and 0.5 < metrics["macro_auc"] <= 1.0
    assert set(metrics["operating_points"]) == {"youden", "f1", "spec90"}
    assert (out.parent / "roc.png").exists() and (out.parent / "logits.npz").exists()


def test_zscore_uses_validation_statistics_only(built):
    members, out, _, cfg = built
    spec = json.loads((out / "ensemble.json").read_text())
    for entry, (logits, _) in zip(spec["members"], members.values(), strict=True):
        mu, sd = zscore_stats(np.load(logits)["val_logits"])
        assert np.allclose(entry["mu"], mu) and np.allclose(entry["sd"], sd)


def test_fp16_checkpoint_loads_as_fp32_with_negligible_change(built):
    members, out, _, cfg = built
    original, _ = load_checkpoint(members["cx"][1])
    stored, _ = load_checkpoint(out / "convnext_tiny_48.pt")
    assert next(stored.parameters()).dtype == torch.float32
    x = torch.randn(2, 3, 48, 48)
    assert (original.eval()(x) - stored.eval()(x)).abs().max() < 5e-2


def test_predictor_matches_the_offline_formula(built):
    """Score from the Predictor == Platt(mean of z-scored member logits), computed by hand."""
    _, out, _, cfg = built
    pred = Predictor.from_checkpoint(out / "ensemble.json", cfg)
    assert len(pred.members) == 2 and "ensemble" in pred.description
    gray = np.random.default_rng(0).integers(0, 255, (100, 90), dtype=np.uint8)
    result = pred.predict(gray)

    spec = json.loads((out / "ensemble.json").read_text())
    zs = []
    for entry, member in zip(spec["members"], pred.members, strict=True):
        _, x = pred._prep(gray, member, False)
        with torch.no_grad():
            logits = member.model(x[None]).double().numpy()
        zs.append((logits - np.array(entry["mu"])) / np.array(entry["sd"]))
    expected = apply_platt(np.mean(zs, 0), spec["platt"]["a"], spec["platt"]["b"])[0]
    assert np.allclose([r.prob for r in result.results], expected, atol=1e-5)


def test_predictor_members_use_their_own_resolution(built):
    _, out, _, cfg = built
    pred = Predictor.from_checkpoint(out / "ensemble.json", cfg)
    gray = np.zeros((120, 120), np.uint8)
    sizes = [pred._prep(gray, m, False)[0].shape for m in pred.members]
    assert sizes == [(64, 64), (48, 48)]


def test_ensemble_heatmaps_boxes_and_uncertainty(built):
    _, out, _, cfg = built
    pred = Predictor.from_checkpoint(out / "ensemble.json", cfg)
    gray = np.random.default_rng(1).integers(0, 255, (150, 150), dtype=np.uint8)
    res = pred.predict(gray, mc_samples=5, cam_classes=["Mass"], cam_top_k=1)
    assert res.gray.shape == (64, 64)  # display = first member's resolution
    for hm in res.heatmaps.values():
        assert hm.shape == (64, 64) and 0.0 <= hm.min() and hm.max() <= 1.0 + 1e-6
    assert all(r.uncertainty is not None and r.uncertainty >= 0 for r in res.results)
    for boxes in res.boxes.values():
        assert all(0 <= b.x and b.x + b.w <= 64 and 0 <= b.y and b.y + b.h <= 64 for b in boxes)


def test_build_rejects_mismatched_splits(cfg, tmp_path):
    a = synthetic_logits(tmp_path / "a.npz", cfg.classes, 1)
    d = dict(np.load(a))
    d["val_y"] = 1 - d["val_y"]
    np.savez(tmp_path / "b.npz", **d)
    ck = tmp_path / "m.pt"
    save_checkpoint(ck, build_model(cfg).eval(), cfg)
    with pytest.raises(AssertionError, match="differs"):
        build_ensemble({"a": (a, ck), "b": (tmp_path / "b.npz", ck)}, tmp_path / "o", tmp_path / "m.json",
                       tmp_path / "l.npz")


def test_combine_is_mean_of_zscores():
    rng = np.random.default_rng(0)
    a, b = rng.normal(3, 2, (50, 4)), rng.normal(-1, 0.5, (50, 4))
    stats = [zscore_stats(a), zscore_stats(b)]
    z = combine([a, b], stats)
    assert np.allclose(z.mean(0), 0, atol=1e-6)  # validation z-scores are centred
    assert np.allclose(z, ((a - stats[0][0]) / stats[0][1] + (b - stats[1][0]) / stats[1][1]) / 2)


def test_fast_auc_matches_sklearn_and_bootstrap_is_paired():
    rng = np.random.default_rng(0)
    y = (rng.random((300, 5)) < 0.3).astype(np.uint8)
    good, bad = y + rng.normal(0, 0.7, y.shape), rng.normal(0, 1, y.shape)
    assert _fast_macro_auc(y, good, np.arange(300)) == pytest.approx(macro_auc(y, good), abs=1e-9)
    boots = bootstrap(y, {"good": good, "bad": bad}, reps=30, seed=1)
    assert boots["good"].shape == (30,) and (boots["good"] - boots["bad"]).mean() > 0.2
