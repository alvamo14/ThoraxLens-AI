"""Demo-case selection: random, reproducible, test-only, one image per patient."""

import numpy as np
import pandas as pd

from thoraxlens.samples import select_samples

CLASSES = ["Mass", "Hernia", "Edema"]


def _test_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        labels = [c for c in CLASSES if rng.random() < 0.15]
        rows.append({"image": f"{i:08d}_000.png", "patient_id": i // 2,  # two images per patient
                     "finding_labels": "|".join(labels) if labels else "No Finding",
                     **{c: float(c in labels) for c in CLASSES}})
    return pd.DataFrame(rows)


def test_counts_groups_and_unique_patients():
    df = _test_df()
    out = select_samples(df, CLASSES, per_class=3, healthy=4, seed=1)
    healthy = out[out["group"] == "healthy"]
    assert len(healthy) == 4 and (healthy["finding_labels"] == "No Finding").all()
    for c in CLASSES:
        sub = out[out["group"] == c]
        assert len(sub) == 3 and all(c in s.split("|") for s in sub["finding_labels"])
    assert out["patient_id"].is_unique and out["image"].is_unique


def test_excluded_images_and_patients_are_never_picked():
    df = _test_df()
    first = select_samples(df, CLASSES, 3, 4, seed=1)
    second = select_samples(df, CLASSES, 3, 4, seed=2, exclude_images=set(first["image"]),
                            exclude_patients=set(first["patient_id"]))
    assert not set(first["image"]) & set(second["image"])
    assert not set(first["patient_id"]) & set(second["patient_id"])


def test_deterministic_for_a_seed_and_prefers_single_label():
    df = _test_df()
    a, b = select_samples(df, CLASSES, 3, 4, seed=5), select_samples(df, CLASSES, 3, 4, seed=5)
    assert a.equals(b)
    singles = df[df["finding_labels"] == "Mass"]
    assert len(singles) >= 3
    assert (a[a["group"] == "Mass"]["finding_labels"] == "Mass").all()


def test_scarce_class_returns_what_exists():
    rows = [{"image": f"{i:08d}_000.png", "patient_id": i, "finding_labels": "No Finding",
             **dict.fromkeys(CLASSES, 0.0)} for i in range(40)]
    for i in (10, 20):
        rows[i].update(finding_labels="Hernia", Hernia=1.0)
    out = select_samples(pd.DataFrame(rows), CLASSES, per_class=5, healthy=0, seed=3)
    assert len(out[out["group"] == "Hernia"]) == 2 and set(out["group"]) == {"Hernia"}
