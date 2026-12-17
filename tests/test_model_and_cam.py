"""Forward pass, MC-Dropout, Grad-CAM++ 2D, bounding boxes, checkpoints and the Predictor."""

import numpy as np
import pytest
import torch

from thoraxlens.config import load_config
from thoraxlens.explain import GradCAMPlusPlus, extract_boxes, overlay_heatmap
from thoraxlens.inference import Predictor
from thoraxlens.model import build_model, get_cam_layer, load_checkpoint, save_checkpoint


@pytest.fixture(params=["densenet121", "convnext_tiny"])
def model_cfg(request, cfg):
    cfg.model.backbone = request.param
    return cfg


def test_config_loads_14_nih_classes():
    c = load_config()
    assert c.num_classes == 14
    assert len(c.priority_classes) == 6 and set(c.priority_classes) <= set(c.classes)


def test_forward_shape(model_cfg):
    m = build_model(model_cfg).eval()
    x = torch.randn(2, 3, 64, 64)
    assert tuple(m(x).shape) == (2, model_cfg.num_classes)


def test_mc_dropout_produces_variance_and_restores_mode(cfg):
    cfg.model.dropout = 0.5
    m = build_model(cfg).eval()
    x = torch.randn(1, 3, 64, 64)
    out = m.mc_predict(x, samples=8)
    assert tuple(out.shape) == (8, 1, cfg.num_classes)
    assert out.std(0).mean() > 0
    assert not m.training  # mode restored
    assert torch.equal(m(x), m(x))  # eval stays deterministic


def test_gradcam_pp_heatmaps(model_cfg):
    torch.manual_seed(0)  # random weights + input: without a seed the test is flaky
    m = build_model(model_cfg).eval()
    x = torch.randn(3, 64, 64)
    with GradCAMPlusPlus(m, get_cam_layer(m, model_cfg.cam_layer)) as cam:
        maps = cam(x, [0, 7, 13])
    assert set(maps) == {0, 7, 13}
    for hm in maps.values():
        assert hm.shape == (64, 64) and hm.dtype == np.float32
        assert 0.0 <= hm.min() and hm.max() <= 1.0 + 1e-6
        # min-max normalised, or all-zero when a class has no positive evidence (ReLU of CAM)
        assert hm.max() == 0.0 or hm.max() > 0.99
    assert any(hm.max() > 0.99 for hm in maps.values())
    assert not np.allclose(maps[0], maps[13]) or all(hm.max() == 0 for hm in maps.values())


def test_gradcam_leaves_model_clean(cfg):
    m = build_model(cfg).eval()
    layer = get_cam_layer(m, cfg.cam_layer)
    with GradCAMPlusPlus(m, layer) as cam:
        cam(torch.randn(3, 64, 64), [1])
    assert len(layer._forward_hooks) == 0
    assert not m.training


def test_gradcam_known_toy_case():
    """CAM of a 1-channel linear model must equal the (ReLU'd) activation map shape."""
    cam = GradCAMPlusPlus._cam_from(
        acts=torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]]), grads=torch.ones(1, 1, 2, 2)
    )
    out = cam[0, 0]
    assert out.shape == (2, 2)
    assert out.argmax().item() == 3 and out[0, 0] == 0  # monotone in activation


def gaussian_blob(size=64, cx=40, cy=20, sigma=6):
    yy, xx = np.mgrid[0:size, 0:size]
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)).astype(np.float32)


def test_extract_box_around_blob():
    boxes = extract_boxes(gaussian_blob(), threshold=0.65, min_area_frac=0.005, max_boxes=3)
    assert len(boxes) == 1
    b = boxes[0]
    assert b.x <= 40 <= b.x + b.w and b.y <= 20 <= b.y + b.h
    assert 0.65 <= b.score <= 1.0


def test_extract_boxes_two_regions_sorted_and_capped():
    hm = np.maximum(gaussian_blob(cx=15, cy=15, sigma=5), 0.9 * gaussian_blob(cx=48, cy=48, sigma=3))
    boxes = extract_boxes(hm, 0.65, 0.002, max_boxes=1)
    assert len(boxes) == 1 and boxes[0].x < 32  # bigger blob wins
    assert len(extract_boxes(hm, 0.65, 0.002, max_boxes=5)) == 2


def test_extract_boxes_ignores_tiny_noise_and_empty_maps():
    hm = np.zeros((64, 64), np.float32)
    hm[10, 10] = 1.0
    assert extract_boxes(hm, 0.65, 0.01) == []
    assert extract_boxes(np.zeros((64, 64), np.float32)) == []


def test_box_scaling_and_overlay_shape():
    gray = np.full((128, 128), 100, np.uint8)
    hm = gaussian_blob()
    boxes = [b.scaled(2, 2) for b in extract_boxes(hm, 0.65, 0.005)]
    img = overlay_heatmap(gray, hm, boxes, label="Mass")
    assert img.shape == (128, 128, 3) and img.dtype == np.uint8
    assert not np.array_equal(img[..., 0], img[..., 2])  # colour was added


def test_checkpoint_roundtrip_gives_identical_outputs(cfg, tmp_path):
    m = build_model(cfg).eval()
    thr = [0.3] * cfg.num_classes
    save_checkpoint(tmp_path / "m.pt", m, cfg, thr, temperature=1.7, metrics={"macro_auc": 0.8})
    m2, meta = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(2, 3, 64, 64)
    assert torch.allclose(m(x), m2(x), atol=1e-6)
    assert meta["classes"] == cfg.classes and meta["temperature"] == 1.7 and meta["thresholds"] == thr


def test_predictor_end_to_end(cfg, tmp_path):
    m = build_model(cfg).eval()
    save_checkpoint(tmp_path / "m.pt", m, cfg, [0.5] * cfg.num_classes, 1.0)
    pred = Predictor.from_checkpoint(tmp_path / "m.pt", cfg)
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 255, (200, 180), dtype=np.uint8)
    out = pred.predict(gray, use_clahe=True, mc_samples=6, cam_classes=["Mass"], cam_top_k=2)
    assert len(out.results) == cfg.num_classes
    assert all(0 <= r.prob <= 1 and r.uncertainty is not None for r in out.results)
    assert {r.risk for r in out.results} <= {"low", "medium", "high"}
    assert "Mass" in out.heatmaps and len(out.heatmaps) >= 2
    s = cfg.preprocess.img_size
    for boxes in out.boxes.values():
        for b in boxes:
            assert 0 <= b.x and b.x + b.w <= s and 0 <= b.y and b.y + b.h <= s
    assert out.overlay("Mass").shape == (s, s, 3)


def test_predictor_without_mc_has_no_uncertainty(cfg):
    pred = Predictor.untrained(cfg)
    out = pred.predict(np.zeros((64, 64), np.uint8))
    assert all(r.uncertainty is None for r in out.results) and out.heatmaps == {}


def test_predictor_uses_platt_and_named_operating_points(cfg, tmp_path):
    m = build_model(cfg).eval()
    n = cfg.num_classes
    ops = {"youden": [0.0] * n, "f1": [0.5] * n, "spec90": [1.0] * n}
    platt = {"a": [0.0] * n, "b": [0.0] * n}  # a=0, b=0 => every probability is exactly 0.5
    save_checkpoint(tmp_path / "m.pt", m, cfg, ops["youden"], 1.0, platt=platt, operating_points=ops)
    pred = Predictor.from_checkpoint(tmp_path / "m.pt", cfg)
    assert pred.default_operating_point == cfg.inference.operating_point == "spec90"
    gray = np.random.default_rng(0).integers(0, 255, (96, 96), dtype=np.uint8)
    res = {op: pred.predict(gray, operating_point=op).results for op in ops}
    assert all(abs(r.prob - 0.5) < 1e-6 for r in res["youden"])
    assert all(r.positive for r in res["youden"]) and not any(r.positive for r in res["spec90"])
    assert all(r.threshold == 1.0 for r in pred.predict(gray).results)  # config default = spec90


def test_old_checkpoint_falls_back_to_youden(cfg, tmp_path):
    m = build_model(cfg).eval()
    save_checkpoint(tmp_path / "m.pt", m, cfg, [0.3] * cfg.num_classes, 1.0)
    pred = Predictor.from_checkpoint(tmp_path / "m.pt", cfg)
    assert list(pred.operating_points) == ["youden"] and pred.default_operating_point == "youden"


def _reference_gradcam_pp(model, layer, x, classes):
    """Original full-graph implementation, kept here as the ground truth for the memory-lean one."""
    import torch.nn.functional as F

    store = {}

    def fwd(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = layer.register_forward_hook(fwd)
    model.eval()
    x = x[None].clone().requires_grad_(True)
    maps = {}
    with torch.enable_grad():
        logits = model(x)
        for k, c in enumerate(classes):
            model.zero_grad(set_to_none=True)
            logits[0, c].backward(retain_graph=k < len(classes) - 1)
            cam = GradCAMPlusPlus._cam_from(store["a"].detach(), store["g"].detach())
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            maps[c] = ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).detach().numpy()
    handle.remove()
    return maps


@pytest.mark.parametrize("layer", ["features.denseblock4", "features.denseblock3"])
def test_truncated_graph_gradcam_equals_full_graph_reference(cfg, layer):
    cfg.model.backbone = "densenet121"
    torch.manual_seed(0)
    m = build_model(cfg).eval()
    x = torch.randn(3, 96, 96)
    ref = _reference_gradcam_pp(m, get_cam_layer(m, layer), x, [0, 5, 9])
    with GradCAMPlusPlus(m, get_cam_layer(m, layer)) as cam:
        new = cam(x, [0, 5, 9])
    for c in ref:
        assert np.allclose(ref[c], new[c], atol=1e-6)
    assert all(p.requires_grad for p in m.parameters())  # parameter flags restored


def test_gradcam_builds_no_graph_upstream_of_target_layer(cfg):
    """Memory property: only the tail after the target layer is differentiated."""
    m = build_model(cfg).eval()
    seen = {}
    first = m.features[0]
    first.register_forward_hook(lambda _m, _i, out: seen.__setitem__("req", out.requires_grad))
    with GradCAMPlusPlus(m, get_cam_layer(m, cfg.cam_layer)) as cam:
        cam(torch.randn(3, 64, 64), [1])
    assert seen["req"] is False
