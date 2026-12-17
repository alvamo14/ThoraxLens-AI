"""Pick extra demo radiographs from the OFFICIAL TEST split, at random and reproducibly.

usage: python -m thoraxlens.samples --root /kaggle/input/.../data --out new_samples
           [--existing data/sample/metadata.csv] [--per-class 4] [--healthy 5] [--size 512] [--seed 7]

Selection is independent of the model: for every pathology (and for "No Finding") images are drawn at
random from ``test_list.txt`` -- never from train/val, never chosen by looking at predictions -- so the
demo shows the model's hits AND its misses. Single-label images are preferred (clearer to read) and a
patient appears at most once, also with respect to the cases already in the demo set.
Images are written as ``size`` x ``size`` grayscale PNG next to a ``metadata_new.csv`` with the same
columns as ``data/sample/metadata.csv`` (image, finding_labels, patient_id, group).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NO_FINDING = "No Finding"


def select_samples(
    test_df: pd.DataFrame,
    classes: list[str],
    per_class: int,
    healthy: int,
    seed: int,
    exclude_images: set[str] = frozenset(),  # type: ignore[assignment]
    exclude_patients: set[int] = frozenset(),  # type: ignore[assignment]
) -> pd.DataFrame:
    """Random, patient-unique picks per class. ``test_df`` needs image, patient_id, finding_labels + class columns."""
    rng = np.random.default_rng(seed)
    used_patients = {int(p) for p in exclude_patients}
    used_images = set(exclude_images)
    rows = []

    def take(pool: pd.DataFrame, n: int, group: str) -> int:
        got = 0
        if n <= 0:
            return 0
        for i in rng.permutation(len(pool)):
            r = pool.iloc[int(i)]
            if r["image"] in used_images or int(r["patient_id"]) in used_patients:
                continue
            used_images.add(r["image"])
            used_patients.add(int(r["patient_id"]))
            rows.append({"image": r["image"], "finding_labels": r["finding_labels"],
                         "patient_id": int(r["patient_id"]), "group": group})
            got += 1
            if got == n:
                break
        return got

    take(test_df[test_df["finding_labels"] == NO_FINDING], healthy, "healthy")
    for c in classes:
        got = take(test_df[test_df["finding_labels"] == c], per_class, c)  # single-label first
        if got < per_class:
            take(test_df[test_df[c] == 1], per_class - got, c)
    return pd.DataFrame(rows, columns=["image", "finding_labels", "patient_id", "group"])


def main() -> None:
    import cv2

    from .config import load_config
    from .dataset import build_image_index, load_metadata, read_name_list

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="NIH dataset root (searched recursively)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--existing", type=Path, default=None, help="current data/sample/metadata.csv (to avoid repeats)")
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--healthy", type=int, default=5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(args.root)
    csv = next(root.rglob("Data_Entry_2017.csv"))
    test_names = read_name_list(next(root.rglob("test_list.txt")))
    df = load_metadata(csv, cfg.classes)
    test_df = df[df["image"].isin(test_names)].reset_index(drop=True)
    ex_img, ex_pat = set(), set()
    if args.existing and args.existing.exists():
        old = pd.read_csv(args.existing)
        ex_img, ex_pat = set(old["image"]), set(old["patient_id"].astype(int))
    picks = select_samples(test_df, cfg.classes, args.per_class, args.healthy, args.seed, ex_img, ex_pat)

    index = build_image_index(root)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in picks["image"]:
        img = cv2.imread(str(index[name]), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (args.size, args.size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(args.out / name), img)
    picks.to_csv(args.out / "metadata_new.csv", index=False)
    print(f"{len(picks)} new radiographs -> {args.out}\n{picks['group'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
