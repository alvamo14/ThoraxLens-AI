import numpy as np
import pytest

from thoraxlens.evaluate import apply_platt, compute_metrics, fit_platt, fit_temperature, youden_threshold


def test_perfect_and_random_predictions():
    rng = np.random.default_rng(0)
    y = (rng.random((2000, 3)) < 0.3).astype(np.float32)
    perfect = compute_metrics(y, y * 0.9 + 0.05, ["a", "b", "c"])
    assert perfect["macro_auc"] == pytest.approx(1.0)
    assert all(v["f1"] == pytest.approx(1.0) for v in perfect["per_class"].values())
    noise = compute_metrics(y, rng.random(y.shape), ["a", "b", "c"])
    assert 0.45 < noise["macro_auc"] < 0.55


def test_single_class_column_is_skipped():
    y = np.zeros((50, 2), np.float32)
    y[:25, 0] = 1
    m = compute_metrics(y, np.random.default_rng(1).random((50, 2)), ["x", "never_positive"])
    assert m["per_class"]["never_positive"]["auc"] is None
    assert m["macro_auc"] == m["per_class"]["x"]["auc"]


def test_youden_threshold_separates_classes():
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0.0, 0.4, 50), np.linspace(0.6, 1.0, 50)])
    assert 0.4 < youden_threshold(y, p) <= 0.6


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(2)
    true_logit = rng.normal(0, 1.5, (5000, 4))
    y = (rng.random(true_logit.shape) < 1 / (1 + np.exp(-true_logit))).astype(np.float32)
    t = fit_temperature((true_logit * 2.5).astype(np.float32), y)  # model 2.5x overconfident
    assert t == pytest.approx(2.5, rel=0.15)


def test_temperature_is_not_stuck_at_one_for_small_miscalibration():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(np.float32)
    t = fit_temperature((z * 1.3).astype(np.float32), y)  # 1.3x overconfident
    assert abs(t - 1.3) < 0.1


def test_platt_fixes_per_class_shift():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 2, (30000, 2))
    true_p = 1 / (1 + np.exp(-z))
    y = (rng.random(z.shape) < true_p).astype(np.float32)
    shifted = z.copy()
    shifted[:, 0] += 2.0  # class 0 systematically over-scored
    a, b = fit_platt(shifted.astype(np.float32), y)
    p = apply_platt(shifted, a, b)
    assert abs(p[:, 0].mean() - y[:, 0].mean()) < 0.02
    assert abs(p[:, 1].mean() - y[:, 1].mean()) < 0.02


def test_specificity_threshold_hits_target_on_negatives():
    from thoraxlens.evaluate import specificity_threshold

    rng = np.random.default_rng(3)
    y = (rng.random(5000) < 0.1).astype(int)
    p = np.clip(rng.normal(0.3 + 0.3 * y, 0.15), 0, 1)
    t = specificity_threshold(y, p, 0.9)
    spec = float((p[y == 0] < t).mean())
    assert 0.9 <= spec < 0.91


def test_operating_points_are_ordered_and_metrics_consistent():
    from thoraxlens.evaluate import fit_operating_points, operating_point_metrics

    rng = np.random.default_rng(4)
    y = (rng.random((8000, 3)) < [0.05, 0.1, 0.2]).astype(int)
    p = 1 / (1 + np.exp(-(rng.normal(0, 1, y.shape) + 1.5 * y - 2)))
    ops = fit_operating_points(y, p)
    m = {k: operating_point_metrics(y, p, v) for k, v in ops.items()}
    assert abs(m["spec90"]["macro_specificity"] - 0.9) < 0.01
    assert m["youden"]["alerts_per_normal_image"] > m["spec90"]["alerts_per_normal_image"]
    assert m["youden"]["macro_sensitivity"] > m["spec90"]["macro_sensitivity"]
