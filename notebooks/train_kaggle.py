"""ThoraxLens-AI — self-contained Kaggle training script (NIH ChestX-ray14, 112,120 images).

HOW TO USE (Kaggle Notebook)
  1. Add the dataset "NIH Chest X-rays" (nih-chest-xrays/data) to the notebook.
  2. Settings -> Accelerator: GPU T4 x2 (or P100); Internet: ON (to download ImageNet weights).
  3. Paste this whole file into ONE code cell and run it.
  4. Download from /kaggle/working:  thoraxlens_artifacts.zip  (contains best_model.pt,
     metrics.json, roc_curves.png and sample_test/ with 15 real test radiographs).

What makes it fast / safe
  * Every radiograph is decoded ONCE (4 processes), resized to img_size and cached as a uint8
    array on a scratch disk (~5.6 GB at 224 px). Epochs never touch the 1024x1024 PNGs again.
    Measured on Kaggle: ~55 img/s while decoding => ~35 min one-off. If you add the output of a
    previous run as an input, the cache is found and re-used (after an integrity spot-check).
  * NO DataLoader / worker processes: the train split lives on the spare GPU (or is read through
    mmap), batches are built by plain indexing => tiny host-RAM footprint, no CPU bottleneck.
  * Augmentation (rotation, shift, scale, brightness/contrast) runs on the GPU in one batched op.
  * AMP (autocast + GradScaler), channels_last, AdamW, EMA weights (foreach), cosine LR + warm-up.
  * Training runs on ONE GPU (DataParallel is very slow with DenseNet); the log prints img/s
    after 50 steps -- if it is below ~100 img/s, stop the run and investigate.

Clinical rigour
  * Official train_val_list.txt / test_list.txt are respected; train_val is split into train/val
    BY PATIENT ID. The script asserts that no Patient ID is shared between the three splits.
  * Calibration (per-class Platt scaling) and the per-class operating points (Youden, max-F1,
    specificity >= 90%) are fitted on VALIDATION only; the test set is evaluated once at the end.

RECALIBRATION ONLY (no training): set RECALIBRATE_FROM at the bottom of this file to a checkpoint
attached as a Kaggle Model. It decodes only val+test, refits calibration + operating points and
also exports logits.npz (lets `python -m thoraxlens.refit` change thresholds locally).

The model definition below is state_dict-compatible with src/thoraxlens/model.py and the saved
checkpoint carries everything the Streamlit app needs (classes, thresholds, temperature, ...).
"""

import copy
import json
import math
import os
import random
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torchvision import models

# =============================================================================== CONFIG
# Mirrors configs/config.yaml. Environment overrides (TL_*) exist only for smoke tests.
CFG = dict(
    classes=[
        "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
        "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening",
        "Hernia",
    ],
    backbone="densenet121",          # densenet121 | convnext_tiny
    pretrained=True,
    dropout=0.3,
    img_size=224,
    use_clahe=False,                 # if True the app also applies CLAHE by default
    clahe_clip=2.0,
    clahe_grid=8,
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
    val_fraction=0.12,               # fraction of train_val PATIENTS used for validation
    seed=42,
    epochs=10,
    batch_size=64,
    lr=3e-4,
    weight_decay=1e-4,
    warmup_epochs=1,
    patience=4,
    amp=True,
    num_workers=4,                   # only used for the one-off PNG decoding pool
    data_parallel=False,             # DataParallel is slower than 1 GPU for DenseNet-121
    pos_weight_max=30.0,
    ema_decay=0.999,
    grad_clip=1.0,
    rotation_deg=7.0,
    translate_frac=0.05,
    scale_range=0.05,
    brightness=0.15,
    contrast=0.15,
    n_sample_healthy=3,
    sample_classes=[
        "Pneumothorax", "Pneumonia", "Effusion", "Edema", "Consolidation", "Mass",
        "Cardiomegaly", "Atelectasis", "Infiltration", "Nodule", "Emphysema", "Fibrosis",
    ],
    sample_size=512,
    input_root="/kaggle/input",
    output_dir="/kaggle/working",
    cache_dir="/kaggle/temp",
)
for _k, _t in (("TL_INPUT", str), ("TL_OUTPUT", str), ("TL_EPOCHS", int), ("TL_IMG", int),
               ("TL_BATCH", int), ("TL_WORKERS", int), ("TL_BACKBONE", str)):
    if _k in os.environ:
        CFG[{"TL_INPUT": "input_root", "TL_OUTPUT": "output_dir", "TL_EPOCHS": "epochs",
             "TL_IMG": "img_size", "TL_BATCH": "batch_size", "TL_WORKERS": "num_workers",
             "TL_BACKBONE": "backbone"}[_k]] = _t(os.environ[_k])
if "TL_PRETRAINED" in os.environ:
    CFG["pretrained"] = os.environ["TL_PRETRAINED"] == "1"

NO_FINDING = "No Finding"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ram():
    """'used/total GB' of host RAM (helps diagnose out-of-memory kills)."""
    try:
        import psutil
        m = psutil.virtual_memory()
        return f"RAM {(m.total - m.available) / 1e9:.1f}/{m.total / 1e9:.1f} GB"
    except Exception:  # noqa: BLE001
        return "RAM n/a"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================== DATA DISCOVERY
def find_dataset(root):
    """Locate Data_Entry_2017.csv and the images_*/images folders under ``root``."""
    root = Path(root)
    csvs = sorted(root.rglob("Data_Entry_2017*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"Data_Entry_2017.csv not found under {root}. Add the 'NIH Chest X-rays' dataset "
            "(nih-chest-xrays/data) to this notebook."
        )
    base = csvs[0].parent
    index = {}
    for folder in sorted(base.glob("images_*")):
        for p in (folder / "images").glob("*.png") if (folder / "images").is_dir() else folder.glob("*.png"):
            index[p.name] = str(p)
    if not index:  # fallback: any png below base
        index = {p.name: str(p) for p in base.rglob("*.png")}
    if not index:
        raise FileNotFoundError(f"No PNG radiographs found under {base}")
    return base, csvs[0], index


def read_list(path):
    return {ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()}


def encode_labels(finding, classes):
    v = np.zeros(len(classes), np.float32)
    ix = {c: i for i, c in enumerate(classes)}
    for tok in str(finding).split("|"):
        tok = tok.strip()
        if tok and tok != NO_FINDING and tok in ix:
            v[ix[tok]] = 1.0
    return v


def make_splits(base, csv_path, index, classes, val_fraction, seed):
    raw = pd.read_csv(csv_path)
    df = pd.DataFrame({"image": raw["Image Index"].astype(str),
                       "patient_id": raw["Patient ID"].astype(int),
                       "finding_labels": raw["Finding Labels"].astype(str)})
    df = df[df["image"].isin(index)].reset_index(drop=True)  # keep only images actually present
    lab = np.stack([encode_labels(s, classes) for s in df["finding_labels"]])
    for i, c in enumerate(classes):
        df[c] = lab[:, i]

    rng = np.random.default_rng(seed)
    tv_file, te_file = base / "train_val_list.txt", base / "test_list.txt"
    if tv_file.exists() and te_file.exists():
        tv_names, te_names = read_list(tv_file), read_list(te_file)
        test = df[df["image"].isin(te_names)]
        trainval = df[df["image"].isin(tv_names) & ~df["patient_id"].isin(test["patient_id"])]
        pats = rng.permutation(np.sort(trainval["patient_id"].unique()))
        n_val = int(round(len(pats) * val_fraction))
        val_p, train_p = set(pats[:n_val].tolist()), set(pats[n_val:].tolist())
        parts = {"train": trainval[trainval["patient_id"].isin(train_p)],
                 "val": trainval[trainval["patient_id"].isin(val_p)], "test": test}
    else:
        log("WARNING: official lists not found -> grouped 80/10/10 split by Patient ID")
        pats = rng.permutation(np.sort(df["patient_id"].unique()))
        a, b = int(0.8 * len(pats)), int(0.9 * len(pats))
        sets = [set(pats[:a].tolist()), set(pats[a:b].tolist()), set(pats[b:].tolist())]
        parts = {k: df[df["patient_id"].isin(s)] for k, s in zip(("train", "val", "test"), sets, strict=True)}
    parts = {k: v.reset_index(drop=True) for k, v in parts.items()}

    # ---- zero-leakage guarantee -------------------------------------------------------------
    p = {k: set(v["patient_id"]) for k, v in parts.items()}
    assert p["train"] & p["val"] == set(), "Patient leakage train/val"
    assert p["train"] & p["test"] == set(), "Patient leakage train/test"
    assert p["val"] & p["test"] == set(), "Patient leakage val/test"
    log("splits (images / patients): " + ", ".join(f"{k} {len(v)}/{len(p[k])}" for k, v in parts.items())
        + "  | patient-ID intersections = set() OK")
    return df, parts


# =============================================================================== IMAGE CACHE
def _read_resize(args):
    i, path, size, clahe_cfg = args
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return i, np.zeros((size, size), np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if clahe_cfg is not None:
        img = cv2.createCLAHE(clipLimit=clahe_cfg[0], tileGridSize=(clahe_cfg[1],) * 2).apply(img)
    return i, img


def cache_matches(arr, df, index, size, clahe_cfg, k=8):
    """Spot-check that a cache really belongs to ``df`` (same order, same preprocessing)."""
    if arr.shape != (len(df), size, size):
        return False
    for i in np.random.default_rng(0).choice(len(df), min(k, len(df)), replace=False):
        _, ref = _read_resize((int(i), index[df["image"].iloc[int(i)]], size, clahe_cfg))
        if np.abs(arr[int(i)].astype(np.int16) - ref.astype(np.int16)).mean() > 1.0:
            return False
    return True


def build_cache(df, index, cfg):
    """Decode every radiograph once -> uint8 array (N, S, S). Reused if already on disk."""
    size = cfg["img_size"]
    need = len(df) * size * size
    cache_dir = None
    for cand in (cfg["cache_dir"], "/tmp", cfg["output_dir"]):  # scratch disks first: keep /kaggle/working small
        if Path(cand).is_dir() and shutil.disk_usage(cand).free > need * 1.2:
            cache_dir = Path(cand)
            break
    if cache_dir is None:
        raise RuntimeError(f"Not enough free disk for the {need / 1e9:.1f} GB image cache")
    log(f"cache dir: {cache_dir}")
    tag = f"cache_{len(df)}_{size}_{int(cfg['use_clahe'])}"
    npy, done = cache_dir / f"{tag}.npy", cache_dir / f"{tag}.done"
    clahe_cfg = (cfg["clahe_clip"], cfg["clahe_grid"]) if cfg["use_clahe"] else None
    candidates = [npy] + sorted(Path(cfg["input_root"]).rglob(f"{tag}.npy"))  # also a previous run's output
    for cand in candidates:
        if cand.exists() and cand.with_suffix(".done").exists():
            arr = np.load(cand, mmap_mode="r")
            if cache_matches(arr, df, index, size, clahe_cfg):
                log(f"re-using verified cache {cand}")
                return arr
            log(f"cache {cand} failed the integrity check -> ignored")
    log(f"caching {len(df)} radiographs at {size}x{size} with {cfg['num_workers']} processes ...")
    arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(df), size, size))
    jobs = ((i, index[n], size, clahe_cfg) for i, n in enumerate(df["image"]))
    t0 = time.time()
    with Pool(max(1, cfg["num_workers"])) as pool:
        for k, (i, img) in enumerate(pool.imap_unordered(_read_resize, jobs, chunksize=64), 1):
            arr[i] = img
            if k % 10000 == 0:
                log(f"  cached {k}/{len(df)}  ({k / (time.time() - t0):.0f} img/s)")
    arr.flush()
    del arr
    done.write_text("ok")
    log(f"cache built in {time.time() - t0:.0f}s")
    return np.load(npy, mmap_mode="r")  # page cache is shared by workers and reclaimable (no RAM copy)


class Source:
    """Mini-batches from the cached uint8 array WITHOUT DataLoader or worker processes.

    If ``store_device`` is a CUDA device the split is copied there once (3.8 GB for train) and
    batches are gathered on-device; otherwise rows are read through the memory-mapped array.
    """

    def __init__(self, arr, labels, rows, batch_size, shuffle, store_device=None):
        self.arr, self.rows, self.bs, self.shuffle = arr, rows, batch_size, shuffle
        self.labels = torch.from_numpy(labels[rows])
        self.store = None
        if store_device is not None:
            try:
                st = torch.empty((len(rows), *arr.shape[1:]), dtype=torch.uint8, device=store_device)
                for a in range(0, len(rows), 4096):
                    chunk = np.ascontiguousarray(arr[rows[a:a + 4096]])
                    st[a:a + len(chunk)] = torch.from_numpy(chunk).to(store_device)
                self.store = st
                log(f"split of {len(rows)} images stored on {store_device} ({st.numel() / 1e9:.1f} GB)")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                log("not enough GPU memory to hold the split -> reading through mmap instead")

    def __len__(self):
        n = len(self.rows)
        return n // self.bs if self.shuffle else math.ceil(n / self.bs)

    def __iter__(self):
        n = len(self.rows)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for b in range(len(self)):
            idx = order[b * self.bs:(b + 1) * self.bs].sort().values  # order inside a batch is irrelevant
            if self.store is not None:
                x = self.store[idx.to(self.store.device)]
            else:
                x = torch.from_numpy(self.arr[self.rows[idx.numpy()]])
            yield x, self.labels[idx]


# =============================================================================== GPU PIPELINE
def gpu_prepare(x_u8, cfg, train):
    """uint8 (B,H,W) on GPU -> normalised float (B,3,H,W); optional radiograph-safe augmentation."""
    x = x_u8.to(DEVICE, non_blocking=True).float().div_(255.0).unsqueeze(1)
    if train:
        b = x.size(0)
        r = lambda: (torch.rand(b, device=x.device) * 2 - 1)  # noqa: E731  uniform [-1, 1]
        ang = r() * math.radians(cfg["rotation_deg"])
        sc = 1.0 + r() * cfg["scale_range"]
        tx, ty = r() * cfg["translate_frac"] * 2, r() * cfg["translate_frac"] * 2  # grid spans [-1, 1]
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        x = (x * (1 + r().view(b, 1, 1, 1) * cfg["contrast"])
             + r().view(b, 1, 1, 1) * cfg["brightness"]).clamp_(0, 1)
    mean = torch.tensor(cfg["mean"], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=x.device).view(1, 3, 1, 1)
    x = (x.expand(-1, 3, -1, -1) - mean) / std
    return x.contiguous(memory_format=torch.channels_last)


# =============================================================================== MODEL
class ThoraxNet(nn.Module):
    """Identical to src/thoraxlens/model.py::ThoraxNet (same state_dict keys)."""

    def __init__(self, backbone, num_classes, dropout, pretrained):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "densenet121":
            net = self._tv(models.densenet121, models.DenseNet121_Weights.DEFAULT, pretrained)
            self.features, self.norm, self.act = net.features, nn.Identity(), nn.ReLU()
            dim = net.classifier.in_features
        elif backbone == "convnext_tiny":
            net = self._tv(models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT, pretrained)
            self.features, self.norm, self.act = net.features, net.classifier[0], nn.Identity()
            dim = net.classifier[2].in_features
        else:
            raise ValueError(backbone)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, num_classes)
        nn.init.zeros_(self.fc.bias)

    @staticmethod
    def _tv(factory, weights, pretrained):
        if pretrained:
            try:
                return factory(weights=weights)
            except Exception as exc:  # no internet
                log(f"WARNING: could not download ImageNet weights ({exc}). Enable Internet in the "
                    "notebook settings for much better results. Falling back to random init.")
        return factory(weights=None)

    def forward(self, x):
        f = self.norm(self.pool(self.act(self.features(x))))
        return self.fc(self.dropout(torch.flatten(f, 1)))


class EMA:
    """Exponential moving average of the weights; one fused foreach op per step (not 700 tiny ones)."""

    def __init__(self, model, decay):
        self.decay, self.module = decay, copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        ms, es = model.state_dict(), self.module.state_dict()  # tensors share storage with the params
        fl = [k for k in ms if ms[k].dtype.is_floating_point]
        it = [k for k in ms if not ms[k].dtype.is_floating_point]
        self._m, self._e = [ms[k] for k in fl], [es[k] for k in fl]
        self._mi, self._ei = [ms[k] for k in it], [es[k] for k in it]

    @torch.no_grad()
    def update(self):
        torch._foreach_mul_(self._e, self.decay)
        torch._foreach_add_(self._e, self._m, alpha=1 - self.decay)
        for e, m in zip(self._ei, self._mi, strict=True):
            e.copy_(m)


# =============================================================================== EVALUATION
@torch.no_grad()
def predict(model, loader, cfg):
    model.eval()
    outs, ys = [], []
    for xb, yb in loader:
        with torch.autocast(device_type=DEVICE.type, enabled=cfg["amp"] and DEVICE.type == "cuda"):
            outs.append(model(gpu_prepare(xb, cfg, False)).float().cpu())
        ys.append(yb)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy()


def macro_auc(y, p):
    a = [roc_auc_score(y[:, i], p[:, i]) for i in range(y.shape[1]) if y[:, i].min() != y[:, i].max()]
    return float(np.mean(a)) if a else 0.0


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(logits, y):
    """Scalar T minimising BCE of sigmoid(z/T): bounded 1-D search (cannot stall at T=1)."""
    from scipy.optimize import minimize_scalar

    z, t = logits.astype(np.float64).ravel(), y.astype(np.float64).ravel()

    def bce(lt):
        zz = z / np.exp(lt)
        return float(np.mean(np.maximum(zz, 0) - zz * t + np.log1p(np.exp(-np.abs(zz)))))

    res = minimize_scalar(bce, bounds=(math.log(0.25), math.log(10.0)), method="bounded",
                          options={"xatol": 1e-6})
    return float(math.exp(res.x))


def fit_platt(logits, y):
    """Per-class Platt scaling p = sigmoid(a*z + b). Returns (a_list, b_list)."""
    from scipy.optimize import minimize

    a_l, b_l = [], []
    for c in range(logits.shape[1]):
        z, t = logits[:, c].astype(np.float64), y[:, c].astype(np.float64)
        if t.min() == t.max():
            a_l.append(1.0)
            b_l.append(0.0)
            continue

        def nll(w, z=z, t=t):
            s = w[0] * z + w[1]
            g = sigmoid(s) - t
            loss = float(np.mean(np.maximum(s, 0) - s * t + np.log1p(np.exp(-np.abs(s)))))
            return loss, np.array([np.mean(g * z), np.mean(g)])

        w = minimize(nll, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B").x
        a_l.append(float(w[0]))
        b_l.append(float(w[1]))
    return a_l, b_l


def apply_platt(logits, a, b):
    return sigmoid(logits * np.asarray(a) + np.asarray(b))


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    t = float(thr[int(np.argmax(tpr - fpr))])
    return t if np.isfinite(t) else 1.0


def spec_threshold(y, p, specificity=0.9):
    """Lowest threshold with specificity >= ``specificity`` on the negatives."""
    neg = np.sort(p[y == 0])
    if neg.size == 0:
        return 0.5
    k = min(int(np.ceil(specificity * neg.size)), neg.size - 1)
    return float(np.nextafter(neg[k - 1], np.inf)) if k > 0 else float(neg[0])


def f1_threshold(y, p):
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))]) if thr.size else 0.5


def fit_operating_points(y, p):
    """Per-class thresholds for each named operating point, fitted on VALIDATION."""
    fns = {"youden": youden, "f1": f1_threshold, "spec90": spec_threshold}
    ops = {k: [fn(y[:, i], p[:, i]) if y[:, i].min() != y[:, i].max() else 0.5 for i in range(y.shape[1])]
           for k, fn in fns.items()}
    ops["spec90"] = [max(s, t) for s, t in zip(ops["spec90"], ops["youden"], strict=True)]  # never looser
    return ops


def op_metrics(y, p, thr):
    pred = p >= np.asarray(thr)
    sens, spec, f1s = [], [], []
    for i in range(y.shape[1]):
        yt = y[:, i].astype(bool)
        if yt.all() or not yt.any():
            continue
        sens.append(float(pred[yt, i].mean()))
        spec.append(float((~pred[~yt, i]).mean()))
        f1s.append(float(f1_score(yt, pred[:, i], zero_division=0)))
    normal = y.sum(1) == 0
    return dict(macro_sensitivity=float(np.mean(sens)), macro_specificity=float(np.mean(spec)),
                macro_f1=float(np.mean(f1s)), alerts_per_normal_image=float(pred[normal].sum(1).mean()))


def full_metrics(y, p, classes, thresholds):
    per, aucs, f1s = {}, [], []
    for i, c in enumerate(classes):
        if y[:, i].min() == y[:, i].max():
            per[c] = dict(auc=None, threshold=None, f1=None, prevalence=float(y[:, i].mean()))
            continue
        auc = float(roc_auc_score(y[:, i], p[:, i]))
        f1 = float(f1_score(y[:, i], p[:, i] >= thresholds[i], zero_division=0))
        per[c] = dict(auc=auc, threshold=float(thresholds[i]), f1=f1, prevalence=float(y[:, i].mean()))
        aucs.append(auc)
        f1s.append(f1)
    return dict(macro_auc=float(np.mean(aucs)), macro_f1=float(np.mean(f1s)), per_class=per,
                thresholds=[float(t) for t in thresholds], n_samples=int(len(y)))


def plot_roc(y, p, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    for i, c in enumerate(classes):
        if y[:, i].min() == y[:, i].max():
            continue
        fpr, tpr, _ = roc_curve(y[:, i], p[:, i])
        ax.plot(fpr, tpr, lw=1.3, label=f"{c} ({roc_auc_score(y[:, i], p[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves — test split")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================== SAMPLE EXPORT
def export_samples(test_df, index, cfg, out_dir, probs=None):
    """15 real test radiographs: ``n_sample_healthy`` healthy + one per class in sample_classes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    chosen = []
    healthy = test_df[test_df["finding_labels"] == NO_FINDING]
    for _, r in healthy.sample(min(cfg["n_sample_healthy"], len(healthy)), random_state=cfg["seed"]).iterrows():
        chosen.append((r, "healthy"))
    used = set(r["image"] for r, _ in chosen)
    for c in cfg["sample_classes"]:
        single = test_df[(test_df["finding_labels"] == c) & ~test_df["image"].isin(used)]
        pool = single if len(single) else test_df[(test_df[c] == 1) & ~test_df["image"].isin(used)]
        if not len(pool):
            continue
        r = pool.iloc[int(rng.integers(len(pool)))]
        used.add(r["image"])
        chosen.append((r, c))
    rows = []
    for r, tag in chosen:
        img = cv2.imread(index[r["image"]], cv2.IMREAD_GRAYSCALE)
        s = cfg["sample_size"]
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / r["image"]), img)
        rows.append(dict(image=r["image"], finding_labels=r["finding_labels"],
                         patient_id=int(r["patient_id"]), group=tag))
    pd.DataFrame(rows).to_csv(out_dir / "metadata.csv", index=False)
    log(f"exported {len(rows)} sample radiographs -> {out_dir}")


# =============================================================================== MAIN
def main(cfg=CFG):
    set_seed(cfg["seed"])
    classes, out = cfg["classes"], Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log(f"device={DEVICE}  gpus={torch.cuda.device_count()}  torch={torch.__version__}  {ram()}")
    torch.backends.cudnn.benchmark = True

    base, csv_path, index = find_dataset(cfg["input_root"])
    log(f"dataset at {base}: {len(index)} PNG files")
    df, parts = make_splits(base, csv_path, index, classes, cfg["val_fraction"], cfg["seed"])

    # One cache for ALL images of the three splits; datasets just index into it.
    all_df = pd.concat([parts["train"], parts["val"], parts["test"]], ignore_index=True)
    cache = build_cache(all_df, index, cfg)
    labels = all_df[classes].to_numpy(np.float32)
    n_tr, n_va = len(parts["train"]), len(parts["val"])
    rows = {"train": np.arange(n_tr), "val": np.arange(n_tr, n_tr + n_va),
            "test": np.arange(n_tr + n_va, len(all_df))}

    n_gpu = torch.cuda.device_count()
    store_dev = (torch.device("cuda:1") if n_gpu > 1 and not cfg["data_parallel"] else DEVICE) \
        if DEVICE.type == "cuda" else None
    bs = cfg["batch_size"]
    train_dl = Source(cache, labels, rows["train"], bs, True, store_dev)
    val_dl = Source(cache, labels, rows["val"], bs * 2, False)
    test_dl = Source(cache, labels, rows["test"], bs * 2, False)

    model = ThoraxNet(cfg["backbone"], len(classes), cfg["dropout"], cfg["pretrained"]).to(DEVICE)
    model = model.to(memory_format=torch.channels_last)
    ema = EMA(model, cfg["ema_decay"]) if cfg["ema_decay"] > 0 else None
    par = nn.DataParallel(model) if cfg["data_parallel"] and n_gpu > 1 else model

    y_tr = labels[rows["train"]]
    pos = y_tr.sum(0)
    pw = np.clip(np.where(pos > 0, (len(y_tr) - pos) / np.maximum(pos, 1), 1.0), 1.0, cfg["pos_weight_max"])
    log("pos_weight: " + ", ".join(f"{c}={w:.1f}" for c, w in zip(classes, pw, strict=True)))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pw).float().to(DEVICE))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    spe = len(train_dl)
    warm = max(1, cfg["warmup_epochs"] * spe)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warm),
              torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["epochs"] * spe - warm))],
        milestones=[warm])
    use_amp = cfg["amp"] and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        par.train()
        t0, seen = time.time(), 0
        run = torch.zeros((), device=DEVICE)
        for step, (xb, yb) in enumerate(train_dl, 1):
            x, y = gpu_prepare(xb, cfg, True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=use_amp):
                loss = criterion(par(x).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update()
            run += loss.detach()
            seen += x.size(0)
            if epoch == 1 and step in (50, 300):
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                rate = seen / (time.time() - t0)
                log(f"  step {step}/{spe}: {rate:.0f} img/s -> ~{spe * bs / rate / 60:.1f} min/epoch  {ram()}")
        run = run.item()
        eval_model = ema.module if ema else model
        v_logits, v_y = predict(eval_model, val_dl, cfg)
        v_auc = macro_auc(v_y, sigmoid(v_logits))
        history.append(dict(epoch=epoch, train_loss=run / spe, val_macro_auc=v_auc))
        log(f"epoch {epoch:02d}/{cfg['epochs']}  loss {run / spe:.4f}  val macro-AUC {v_auc:.4f}  "
            f"({time.time() - t0:.0f}s)  {ram()}")
        if v_auc > best_auc:
            best_auc, bad, best_state = v_auc, 0, copy.deepcopy(eval_model.state_dict())
            torch.save({k: v.detach().cpu() for k, v in best_state.items()}, out / "best_raw_state.pt")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log(f"early stopping: no improvement for {cfg['patience']} epochs")
                break

    final = ThoraxNet(cfg["backbone"], len(classes), cfg["dropout"], False).to(DEVICE)
    final.load_state_dict(best_state)
    final = final.to(memory_format=torch.channels_last)

    # ---- calibration & thresholds on VALIDATION only --------------------------------------
    v_logits, v_y = predict(final, val_dl, cfg)
    temperature = fit_temperature(v_logits, v_y)
    platt_a, platt_b = fit_platt(v_logits, v_y)
    v_prob = apply_platt(v_logits, platt_a, platt_b)
    ops = fit_operating_points(v_y, v_prob)
    thresholds = ops["youden"]
    log(f"temperature T={temperature:.3f}")

    # ---- single, final evaluation on TEST -------------------------------------------------
    t_logits, t_y = predict(final, test_dl, cfg)
    t_prob = apply_platt(t_logits, platt_a, platt_b)
    metrics = full_metrics(t_y, t_prob, classes, thresholds)
    metrics.update(val_macro_auc=best_auc, temperature=temperature, backbone=cfg["backbone"],
                   img_size=cfg["img_size"], history=history,
                   splits={k: int(len(v)) for k, v in parts.items()})
    metrics["operating_points"] = {k: op_metrics(t_y, t_prob, v) for k, v in ops.items()}
    metrics["calibration"] = "platt_per_class"
    log(f"TEST macro-AUC = {metrics['macro_auc']:.4f}   macro-F1 = {metrics['macro_f1']:.4f}")
    for k, m in metrics["operating_points"].items():
        log(f"  operating point {k:<7s} sens {m['macro_sensitivity']:.3f}  spec {m['macro_specificity']:.3f}  "
            f"F1 {m['macro_f1']:.3f}  alerts/normal image {m['alerts_per_normal_image']:.2f}")
    for c in classes:
        a = metrics["per_class"][c]["auc"]
        log(f"   {c:<20s} AUC {a:.3f}" if a is not None else f"   {c:<20s} n/a")

    # ---- artifacts ------------------------------------------------------------------------
    ckpt = dict(
        version=1,
        state_dict={k: v.detach().cpu() for k, v in final.state_dict().items()},
        backbone=cfg["backbone"], classes=list(classes), dropout=float(cfg["dropout"]),
        img_size=int(cfg["img_size"]), mean=list(cfg["mean"]), std=list(cfg["std"]),
        clahe=bool(cfg["use_clahe"]), thresholds=[float(t) for t in thresholds],
        temperature=float(temperature), platt=dict(a=platt_a, b=platt_b), operating_points=ops,
        metrics={"macro_auc": metrics["macro_auc"]},
    )
    torch.save(ckpt, out / "best_model.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(out / "logits.npz", val_logits=v_logits.astype(np.float32), val_y=v_y.astype(np.uint8),
                        test_logits=t_logits.astype(np.float32), test_y=t_y.astype(np.uint8),
                        classes=np.array(classes))
    plot_roc(t_y, t_prob, classes, out / "roc_curves.png")
    export_samples(parts["test"], index, cfg, out / "sample_test")

    bundle = out / "bundle"
    bundle.mkdir(exist_ok=True)
    for name in ("best_model.pt", "metrics.json", "roc_curves.png", "logits.npz"):
        shutil.copy(out / name, bundle / name)
    shutil.copytree(out / "sample_test", bundle / "sample_test", dirs_exist_ok=True)
    zip_path = shutil.make_archive(str(out / "thoraxlens_artifacts"), "zip", bundle)
    shutil.rmtree(bundle)
    log(f"DONE. Download {zip_path} (best_model.pt {os.path.getsize(out / 'best_model.pt') / 1e6:.1f} MB)")
    return metrics


def recalibrate(cfg=CFG):
    """Re-fit calibration + thresholds on VALIDATION for an already trained checkpoint (no training).

    Set TL_RECALIBRATE=/path/to/best_model.pt (e.g. the output of the training run added as a
    notebook input). With the uint8 cache of that run also attached this takes a few minutes.
    Writes best_model.pt (with per-class Platt), metrics.json, roc_curves.png and the app bundle.
    """
    set_seed(cfg["seed"])
    classes, out = cfg["classes"], Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(os.environ["TL_RECALIBRATE"])
    if not ckpt_path.exists():  # mount point differs (e.g. script kernels): search every input
        found = sorted(Path(cfg["input_root"]).rglob("best_model.pt"))
        assert found, f"{ckpt_path} not found and no best_model.pt under {cfg['input_root']}"
        ckpt_path = found[0]
    if ckpt_path.is_dir():  # a Kaggle Model version folder: take the single .pt inside it
        found = sorted(ckpt_path.rglob("*.pt"))
        assert found, f"no .pt file under {ckpt_path}"
        ckpt_path = found[0]
    log(f"recalibrating checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert list(ckpt["classes"]) == list(classes) and ckpt["backbone"] == cfg["backbone"]
    base, csv_path, index = find_dataset(cfg["input_root"])
    df, parts = make_splits(base, csv_path, index, classes, cfg["val_fraction"], cfg["seed"])
    # Only val + test are needed (~36k images => ~5 min to decode instead of ~15 for all 112k).
    vt_df = pd.concat([parts["val"], parts["test"]], ignore_index=True)
    cache = build_cache(vt_df, index, cfg)  # re-uses a verified cache if one is attached
    labels = vt_df[classes].to_numpy(np.float32)
    n_va = len(parts["val"])
    val_dl = Source(cache, labels, np.arange(n_va), cfg["batch_size"] * 2, False)
    test_dl = Source(cache, labels, np.arange(n_va, len(vt_df)), cfg["batch_size"] * 2, False)

    model = ThoraxNet(cfg["backbone"], len(classes), cfg["dropout"], False).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(memory_format=torch.channels_last)

    v_logits, v_y = predict(model, val_dl, cfg)
    t_logits, t_y = predict(model, test_dl, cfg)
    temperature = fit_temperature(v_logits, v_y)
    platt_a, platt_b = fit_platt(v_logits, v_y)
    log(f"temperature T={temperature:.5f} (was {ckpt.get('temperature')})")
    log("Platt a: " + ", ".join(f"{c}={a:.2f}" for c, a in zip(classes, platt_a, strict=True)))
    log("Platt b: " + ", ".join(f"{c}={b:.2f}" for c, b in zip(classes, platt_b, strict=True)))
    v_prob = apply_platt(v_logits, platt_a, platt_b)
    ops = fit_operating_points(v_y, v_prob)
    thresholds = ops["youden"]
    t_prob = apply_platt(t_logits, platt_a, platt_b)
    metrics = full_metrics(t_y, t_prob, classes, thresholds)
    metrics["operating_points"] = {k: op_metrics(t_y, t_prob, v) for k, v in ops.items()}
    for k, m in metrics["operating_points"].items():
        log(f"  operating point {k:<7s} sens {m['macro_sensitivity']:.3f}  spec {m['macro_specificity']:.3f}  "
            f"F1 {m['macro_f1']:.3f}  alerts/normal image {m['alerts_per_normal_image']:.2f}")
    # Calibration quality on TEST (Brier score per class, before -> after).
    brier_raw = ((sigmoid(t_logits) - t_y) ** 2).mean(0)
    brier_cal = ((t_prob - t_y) ** 2).mean(0)
    metrics["brier"] = {c: dict(raw=float(r), platt=float(k))
                        for c, r, k in zip(classes, brier_raw, brier_cal, strict=True)}
    metrics.update(temperature=temperature, backbone=cfg["backbone"], img_size=cfg["img_size"],
                   splits={k: int(len(v)) for k, v in parts.items()}, calibration="platt_per_class")
    log(f"TEST macro-AUC = {metrics['macro_auc']:.4f}   macro-F1 = {metrics['macro_f1']:.4f}")

    ckpt.update(thresholds=[float(t) for t in thresholds], temperature=float(temperature),
                platt=dict(a=platt_a, b=platt_b), operating_points=ops,
                metrics={"macro_auc": metrics["macro_auc"]})
    torch.save(ckpt, out / "best_model.pt")
    # Raw logits + labels: lets thresholds/calibration be re-fitted locally without the dataset.
    np.savez_compressed(out / "logits.npz", val_logits=v_logits.astype(np.float32), val_y=v_y.astype(np.uint8),
                        test_logits=t_logits.astype(np.float32), test_y=t_y.astype(np.uint8),
                        classes=np.array(classes))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_roc(t_y, t_prob, classes, out / "roc_curves.png")
    export_samples(parts["test"], index, cfg, out / "sample_test")
    bundle = out / "bundle"
    bundle.mkdir(exist_ok=True)
    for name in ("best_model.pt", "metrics.json", "roc_curves.png", "logits.npz"):
        shutil.copy(out / name, bundle / name)
    shutil.copytree(out / "sample_test", bundle / "sample_test", dirs_exist_ok=True)
    zip_path = shutil.make_archive(str(out / "thoraxlens_recalibrated"), "zip", bundle)
    shutil.rmtree(bundle)
    log(f"DONE. Download {zip_path}")
    return metrics


# Kaggle Model holding the already trained checkpoint. Set to None to train from scratch instead.
RECALIBRATE_FROM = "/kaggle/input/models/lvaromorenoarribas/thoraxlens-ckpt/pytorch/default/1"

if __name__ == "__main__":  # also true when pasted into a Kaggle cell
    if RECALIBRATE_FROM and "TL_RECALIBRATE" not in os.environ:  # TL_RECALIBRATE="" forces training
        os.environ["TL_RECALIBRATE"] = RECALIBRATE_FROM
    recalibrate() if os.environ.get("TL_RECALIBRATE") else main()
