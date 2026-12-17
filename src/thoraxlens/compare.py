"""Compare models (and averaged ensembles) on VALIDATION macro-AUC from logits.npz files.

usage: python -m thoraxlens.compare name=path/to/logits.npz [name=path ...]
           [--bootstrap N] [--out reports/model_selection.json] [--baseline NAME] [--seed S]

The choice is made on validation only (best macro-AUC); test AUC is printed for reference.
All files must come from the same split (same seed), which the Kaggle script guarantees.

With ``--bootstrap`` it also reports 95% percentile intervals for every candidate and PAIRED
differences between the selected candidate and the others, on validation and test. By default the
unit resampled is the image; images of the same patient are correlated, so those intervals are
somewhat optimistic. With ``--meta-dir DIR`` (a folder holding NIH's ``Data_Entry_2017.csv``,
``train_val_list.txt`` and ``test_list.txt``) the split is rebuilt, checked label-by-label against
the one stored in the logits files, and the bootstrap resamples whole PATIENTS (cluster bootstrap).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[:, i], p[:, i]) for i in range(y.shape[1]) if 0 < y[:, i].mean() < 1]))


def zscore(v: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # standardise each model's logits with VALIDATION statistics so they can be averaged
    mu, sd = v.mean(0), v.std(0) + 1e-6
    return (v - mu) / sd, (t - mu) / sd


def _fast_macro_auc(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> float:
    """Rank-based macro-AUC on a (bootstrap) index sample."""
    aucs = []
    for c in range(y.shape[1]):
        yc = y[idx, c]
        pos = int(yc.sum())
        neg = len(yc) - pos
        if pos == 0 or neg == 0:
            continue
        r = rankdata(p[idx, c])
        aucs.append((r[yc == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
    return float(np.mean(aucs))


def bootstrap(y: np.ndarray, scores: dict[str, np.ndarray], reps: int, seed: int) -> dict[str, np.ndarray]:
    """Paired bootstrap: every candidate is scored on the SAME resampled images."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {k: [] for k in scores}
    for _ in range(reps):
        idx = rng.integers(0, len(y), len(y))
        for k, s in scores.items():
            out[k].append(_fast_macro_auc(y, s, idx))
    return {k: np.asarray(v) for k, v in out.items()}


def bootstrap_patients(
    y: np.ndarray, scores: dict[str, np.ndarray], groups: np.ndarray, reps: int, seed: int
) -> dict[str, np.ndarray]:
    """Paired CLUSTER bootstrap: patients are resampled with replacement, keeping all their images."""
    rng = np.random.default_rng(seed)
    order = np.argsort(groups, kind="stable")
    _, starts = np.unique(groups[order], return_index=True)
    per_patient = np.split(order, starts[1:])
    out: dict[str, list[float]] = {k: [] for k in scores}
    for _ in range(reps):
        pick = rng.integers(0, len(per_patient), len(per_patient))
        idx = np.concatenate([per_patient[i] for i in pick])
        for k, s in scores.items():
            out[k].append(_fast_macro_auc(y, s, idx))
    return {k: np.asarray(v) for k, v in out.items()}


def patient_groups(meta_dir: Path, classes: list[str], val_y: np.ndarray, test_y: np.ndarray,
                   val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild the val/test splits from NIH metadata and return the Patient ID of every logit row.

    Raises if the reconstructed labels differ from the ones stored with the logits, i.e. if the
    row order cannot be trusted.
    """
    from .dataset import load_metadata, patient_level_split, read_name_list

    df = load_metadata(meta_dir / "Data_Entry_2017.csv", classes)
    splits = patient_level_split(
        df, read_name_list(meta_dir / "train_val_list.txt"), read_name_list(meta_dir / "test_list.txt"),
        val_fraction, seed=seed)
    out = []
    for name, y in (("val", val_y), ("test", test_y)):
        part = splits[name]
        if len(part) != len(y) or not np.array_equal(part[classes].to_numpy(np.uint8), y.astype(np.uint8)):
            raise SystemExit(f"{name}: rebuilt split does not match the stored labels "
                             f"({len(part)} vs {len(y)} rows); refusing to guess the patient order")
        out.append(part["patient_id"].to_numpy())
    return out[0], out[1]


def _ci(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", metavar="NAME=LOGITS.npz")
    ap.add_argument("--bootstrap", type=int, default=0, help="number of bootstrap resamples (0 = skip)")
    ap.add_argument("--out", type=Path, default=None, help="write the full analysis as JSON")
    ap.add_argument("--baseline", default=None, help="model to compare against (default: first listed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--meta-dir", type=Path, default=None,
                    help="folder with Data_Entry_2017.csv + train_val_list.txt + test_list.txt: "
                         "resample patients instead of images")
    ap.add_argument("--val-fraction", type=float, default=0.12, help="validation share of train_val patients")
    ap.add_argument("--split-seed", type=int, default=42, help="seed of the patient split (Kaggle CFG seed)")
    args = ap.parse_args()

    data = {}
    for arg in args.models:
        name, path = arg.split("=", 1)
        data[name] = np.load(path)
    names = list(data)
    vy, ty = data[names[0]]["val_y"], data[names[0]]["test_y"]
    for n in names[1:]:
        same = np.array_equal(data[n]["val_y"], vy) and np.array_equal(data[n]["test_y"], ty)
        assert same, f"{n}: split mismatch"

    z = {n: zscore(data[n]["val_logits"].astype(np.float64), data[n]["test_logits"].astype(np.float64)) for n in names}
    combos: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k in range(1, len(names) + 1):
        for combo in itertools.combinations(names, k):
            combos[" + ".join(combo)] = (np.mean([z[n][0] for n in combo], 0), np.mean([z[n][1] for n in combo], 0))

    rows = sorted(((c, macro_auc(vy, v), macro_auc(ty, t)) for c, (v, t) in combos.items()), key=lambda r: -r[1])
    for name, va, te in rows:
        print(f"{name:<45s} val {va:.4f}   (test {te:.4f})")
    selected = rows[0][0]
    baseline = args.baseline or names[0]
    print(f"\nselected by validation macro-AUC: {selected}   | baseline: {baseline}")

    result: dict = {
        "rule": "best validation macro-AUC; test reported for reference only",
        "selected": selected,
        "baseline": baseline,
        "candidates": {c: {"val_auc": va, "test_auc": te} for c, va, te in rows},
    }
    if args.bootstrap:
        groups = None
        if args.meta_dir:
            classes = [str(c) for c in data[names[0]]["classes"]]
            groups = patient_groups(args.meta_dir, classes, vy, ty, args.val_fraction, args.split_seed)
            print(f"split rebuilt from {args.meta_dir}: labels match; patients val {len(set(groups[0]))}, "
                  f"test {len(set(groups[1]))}")
        for split, y, idx in (("val", vy, 0), ("test", ty, 1)):
            scores = {c: combos[c][idx] for c in combos}
            boots = (bootstrap_patients(y, scores, groups[idx], args.bootstrap, args.seed) if groups
                     else bootstrap(y, scores, args.bootstrap, args.seed))
            for c in combos:
                result["candidates"][c][f"{split}_auc_ci95"] = _ci(boots[c])
            result.setdefault("paired_differences", {})[split] = {}
            print(f"\n[{split}] paired differences vs selected '{selected}' ({args.bootstrap} resamples)")
            for c in combos:
                if c == selected:
                    continue
                d = boots[selected] - boots[c]
                result["paired_differences"][split][c] = {
                    "selected_minus_other": float(d.mean()), "ci95": _ci(d), "p_selected_better": float(np.mean(d > 0))}
                lo, hi = _ci(d)
                print(f"  {selected} - {c:<22s} {d.mean():+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]")
        result["bootstrap"] = {"resamples": args.bootstrap, "seed": args.seed,
                               "unit": "patient" if args.meta_dir else "image"}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
