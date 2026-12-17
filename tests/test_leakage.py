"""Clinical rigour: no Patient ID may appear in more than one split."""

import numpy as np
import pandas as pd
import pytest

from thoraxlens.dataset import assert_no_leakage, patient_level_split


def make_nih_like(n_patients: int = 400, seed: int = 0):
    """Synthetic NIH-like metadata: several follow-up images per patient + official lists."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(1, n_patients + 1):
        for k in range(int(rng.integers(1, 8))):
            rows.append({"image": f"{pid:08d}_{k:03d}.png", "patient_id": pid})
    df = pd.DataFrame(rows)
    test_patients = set(rng.choice(np.arange(1, n_patients + 1), size=n_patients // 4, replace=False))
    is_test = df["patient_id"].isin(test_patients)
    return df, set(df.loc[~is_test, "image"]), set(df.loc[is_test, "image"])


def ids(splits):
    return {k: set(v["patient_id"]) for k, v in splits.items()}


def test_official_lists_zero_patient_overlap():
    df, trainval, test = make_nih_like()
    splits = patient_level_split(df, trainval, test, val_fraction=0.12, seed=1)
    p = ids(splits)
    assert p["train"] & p["val"] == set()
    assert p["train"] & p["test"] == set()
    assert p["val"] & p["test"] == set()
    assert_no_leakage(splits)


def test_fallback_grouped_split_zero_overlap_and_proportions():
    df, _, _ = make_nih_like(1000)
    splits = patient_level_split(df, fallback_fractions=(0.8, 0.1, 0.1), seed=3)
    p = ids(splits)
    assert p["train"] & p["val"] == p["train"] & p["test"] == p["val"] & p["test"] == set()
    n_patients = df["patient_id"].nunique()
    assert len(p["train"]) == pytest.approx(0.8 * n_patients, abs=2)
    assert len(p["val"]) == pytest.approx(0.1 * n_patients, abs=2)


def test_every_image_assigned_exactly_once():
    df, trainval, test = make_nih_like()
    splits = patient_level_split(df, trainval, test, seed=2)
    all_images = pd.concat([s["image"] for s in splits.values()])
    assert all_images.is_unique
    assert set(all_images) == set(df["image"])


def test_test_split_matches_official_list():
    df, trainval, test = make_nih_like()
    splits = patient_level_split(df, trainval, test)
    assert set(splits["test"]["image"]) == test


def test_malformed_official_lists_are_repaired():
    """A patient listed in both official files must never reach train/val."""
    df, trainval, test = make_nih_like()
    leaked_patient = int(df.loc[df["image"].isin(test), "patient_id"].iloc[0])
    extra = set(df.loc[df["patient_id"] == leaked_patient, "image"]) - test
    trainval_bad = trainval | extra | {df.loc[df["image"].isin(test), "image"].iloc[0]}
    splits = patient_level_split(df, trainval_bad, test, seed=4)
    p = ids(splits)
    assert leaked_patient not in p["train"] | p["val"]
    assert_no_leakage(splits)


def test_split_is_deterministic_and_seed_dependent():
    df, trainval, test = make_nih_like()
    a = patient_level_split(df, trainval, test, seed=7)
    b = patient_level_split(df, trainval, test, seed=7)
    c = patient_level_split(df, trainval, test, seed=8)
    assert ids(a) == ids(b)
    assert ids(a)["val"] != ids(c)["val"]


def test_assert_no_leakage_detects_overlap():
    a = pd.DataFrame({"patient_id": [1, 2], "image": ["a", "b"]})
    b = pd.DataFrame({"patient_id": [2, 3], "image": ["c", "d"]})
    with pytest.raises(AssertionError):
        assert_no_leakage({"train": a, "val": b})


def _load_kaggle_script():
    """Import ``notebooks/train_kaggle.py`` (it only runs training under ``__main__``)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "notebooks" / "train_kaggle.py"
    spec = importlib.util.spec_from_file_location("train_kaggle_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("with_lists", [True, False])
def test_split_identical_to_kaggle_script(tmp_path, with_lists):
    """The local split must be the one the Kaggle logits were produced on (convention 4)."""
    kaggle = _load_kaggle_script()
    df, trainval, test = make_nih_like(600, seed=5)
    classes = ["Atelectasis", "Mass"]
    df["finding_labels"] = np.where(df["patient_id"] % 3 == 0, "Mass", "No Finding")
    for c in classes:
        df[c] = (df["finding_labels"] == c).astype(np.float32)
    csv = tmp_path / "Data_Entry_2017.csv"
    pd.DataFrame({"Image Index": df["image"], "Patient ID": df["patient_id"],
                  "Finding Labels": df["finding_labels"]}).to_csv(csv, index=False)
    if with_lists:
        (tmp_path / "train_val_list.txt").write_text("\n".join(sorted(trainval)), encoding="utf-8")
        (tmp_path / "test_list.txt").write_text("\n".join(sorted(test)), encoding="utf-8")
    _, ref = kaggle.make_splits(tmp_path, csv, set(df["image"]), classes, 0.12, 42)
    mine = patient_level_split(df, trainval if with_lists else None, test if with_lists else None,
                               val_fraction=0.12, seed=42)
    for k in ("train", "val", "test"):
        assert mine[k]["image"].tolist() == ref[k]["image"].tolist(), k
