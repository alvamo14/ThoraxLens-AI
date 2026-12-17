"""Medical image I/O, preprocessing, augmentation and leakage-free patient-level splitting."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import AugmentConfig, ClaheConfig, Config, PreprocessConfig

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
DICOM_EXTS = {".dcm", ".dicom"}
NO_FINDING = "No Finding"


# --------------------------------------------------------------------------- image I/O
def _dicom_to_uint8(ds) -> np.ndarray:  # noqa: ANN001 (pydicom Dataset)
    """Convert a DICOM dataset to an 8-bit grayscale array (MONOCHROME2 convention)."""
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:  # multi-frame or RGB: take the first frame / channel mean
        arr = arr[0] if arr.shape[-1] not in (3, 4) else arr[..., :3].mean(-1)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept
    # Window: honour explicit WindowCenter/Width, otherwise robust percentile windowing.
    centre = getattr(ds, "WindowCenter", None)
    width = getattr(ds, "WindowWidth", None)
    if centre is not None and width is not None:
        c = float(centre[0] if hasattr(centre, "__len__") else centre)
        w = float(width[0] if hasattr(width, "__len__") else width)
        lo, hi = c - w / 2, c + w / 2
    else:
        lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        arr = 1.0 - arr
    return (arr * 255).astype(np.uint8)


def load_image(source: str | Path | BinaryIO | bytes, name: str | None = None) -> np.ndarray:
    """Load a PNG/JPG/DICOM radiograph as an ``(H, W)`` uint8 grayscale array.

    ``source`` may be a path, raw bytes or a file-like object (e.g. a Streamlit upload);
    in the latter two cases pass ``name`` so the extension can be detected.
    """
    if isinstance(source, (str, Path)):
        name = str(source)
        data = Path(source).read_bytes()
    elif isinstance(source, bytes):
        data = source
    else:
        data = source.read()
        name = name or getattr(source, "name", None)
    suffix = Path(name or "").suffix.lower()

    if suffix in DICOM_EXTS or (not suffix and data[128:132] == b"DICM"):
        import pydicom

        ds = pydicom.dcmread(io.BytesIO(data))
        return _dicom_to_uint8(ds)

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode image '{name}'")
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    return img


# --------------------------------------------------------------------------- preprocessing
def apply_clahe(gray: np.ndarray, cfg: ClaheConfig) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on a uint8 grayscale image."""
    clahe = cv2.createCLAHE(clipLimit=cfg.clip_limit, tileGridSize=(cfg.tile_grid, cfg.tile_grid))
    return clahe.apply(gray)


def resize_gray(gray: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def normalize_to_tensor(gray: np.ndarray, cfg: PreprocessConfig) -> torch.Tensor:
    """uint8 ``(H, W)`` -> ImageNet-normalised float tensor ``(3, H, W)``."""
    x = gray.astype(np.float32) / 255.0
    x = np.repeat(x[None], 3, axis=0)
    mean = np.asarray(cfg.mean, np.float32)[:, None, None]
    std = np.asarray(cfg.std, np.float32)[:, None, None]
    return torch.from_numpy((x - mean) / std)


def prepare_gray(gray: np.ndarray, cfg: PreprocessConfig, use_clahe: bool | None = None) -> np.ndarray:
    """Resize (+ optional CLAHE) and return the uint8 image the model will see."""
    out = resize_gray(gray, cfg.img_size)
    if cfg.clahe.enabled if use_clahe is None else use_clahe:
        out = apply_clahe(out, cfg.clahe)
    return out


def preprocess_image(gray: np.ndarray, cfg: PreprocessConfig, use_clahe: bool | None = None) -> torch.Tensor:
    """Full inference preprocessing: grayscale uint8 -> normalised ``(3, S, S)`` tensor."""
    return normalize_to_tensor(prepare_gray(gray, cfg, use_clahe), cfg)


def augment_gray(gray: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    """Radiograph-realistic augmentation: small affine jitter + brightness/contrast (+ optional flip)."""
    h, w = gray.shape
    angle = rng.uniform(-cfg.rotation_deg, cfg.rotation_deg)
    scale = 1.0 + rng.uniform(-cfg.scale_range, cfg.scale_range)
    tx = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * w
    ty = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * h
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    mat[:, 2] += (tx, ty)
    out = cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    alpha = 1.0 + rng.uniform(-cfg.contrast, cfg.contrast)
    beta = rng.uniform(-cfg.brightness, cfg.brightness) * 255
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if cfg.hflip and rng.random() < 0.5:
        out = np.ascontiguousarray(out[:, ::-1])
    return out


# --------------------------------------------------------------------------- labels & metadata
def encode_labels(finding_labels: str, classes: list[str]) -> np.ndarray:
    """``'Effusion|Mass'`` -> multi-hot vector aligned with ``classes``."""
    vec = np.zeros(len(classes), dtype=np.float32)
    index = {c: i for i, c in enumerate(classes)}
    for tok in str(finding_labels).split("|"):
        tok = tok.strip()
        if tok and tok != NO_FINDING and tok in index:
            vec[index[tok]] = 1.0
    return vec


def load_metadata(csv_path: str | Path, classes: list[str]) -> pd.DataFrame:
    """Read ``Data_Entry_2017.csv`` into a tidy frame with ``image``, ``patient_id`` and label columns."""
    raw = pd.read_csv(csv_path)
    df = pd.DataFrame(
        {
            "image": raw["Image Index"].astype(str),
            "patient_id": raw["Patient ID"].astype(int),
            "finding_labels": raw["Finding Labels"].astype(str),
        }
    )
    labels = np.stack([encode_labels(s, classes) for s in df["finding_labels"]])
    for i, c in enumerate(classes):
        df[c] = labels[:, i]
    return df


def read_name_list(path: str | Path) -> set[str]:
    with open(path, encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


# --------------------------------------------------------------------------- patient-level split
def patient_level_split(
    df: pd.DataFrame,
    train_val_names: set[str] | None = None,
    test_names: set[str] | None = None,
    val_fraction: float = 0.12,
    fallback_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split ``df`` into train/val/test with **no Patient ID shared between splits**.

    * With the official NIH lists: the test set is ``test_list.txt``; ``train_val_list.txt`` is
      divided by *patient* into train/val. Any patient that also shows up in the test list is
      removed from train/val so the guarantee holds even for malformed lists.
    * Without lists: a grouped random split over all patients using ``fallback_fractions``.

    The patient shuffle is bit-for-bit the one used by ``notebooks/train_kaggle.py`` (the first
    ``round(n * val_fraction)`` shuffled patients are validation), so a split rebuilt locally from
    ``Data_Entry_2017.csv`` is the very split the Kaggle logits were produced on
    (``tests/test_leakage.py`` pins the equivalence).
    """
    rng = np.random.default_rng(seed)
    if train_val_names is not None and test_names is not None:
        test = df[df["image"].isin(test_names)]
        trainval = df[df["image"].isin(train_val_names) & ~df["patient_id"].isin(test["patient_id"])]
        pats = rng.permutation(np.sort(trainval["patient_id"].unique()))
        n_val = int(round(len(pats) * val_fraction))
        val_p, train_p = set(pats[:n_val].tolist()), set(pats[n_val:].tolist())
        parts = {
            "train": trainval[trainval["patient_id"].isin(train_p)],
            "val": trainval[trainval["patient_id"].isin(val_p)],
            "test": test,
        }
    else:
        pats = rng.permutation(np.sort(df["patient_id"].unique()))
        a = int(fallback_fractions[0] * len(pats))
        b = int((fallback_fractions[0] + fallback_fractions[1]) * len(pats))
        groups = (set(pats[:a].tolist()), set(pats[a:b].tolist()), set(pats[b:].tolist()))
        parts = {k: df[df["patient_id"].isin(g)] for k, g in zip(("train", "val", "test"), groups, strict=True)}
    return {k: v.reset_index(drop=True) for k, v in parts.items()}


def assert_no_leakage(splits: dict[str, pd.DataFrame]) -> None:
    """Raise if any Patient ID (or image) is present in more than one split."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = set(splits[a]["patient_id"]) & set(splits[b]["patient_id"])
            if shared != set():
                raise AssertionError(f"Patient leakage between {a} and {b}: {len(shared)} patients")


def build_image_index(root: str | Path) -> dict[str, Path]:
    """Map file name -> path for NIH's ``images_*/images/*.png`` layout (or a flat folder)."""
    root = Path(root)
    return {p.name: p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS}


def make_splits(cfg: Config, csv_path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Build the three splits from the configured NIH files (official lists when present)."""
    root = cfg.resolve(cfg.data.root)
    csv_path = csv_path or root / cfg.data.csv
    df = load_metadata(csv_path, cfg.classes)
    tv_path, te_path = root / cfg.data.train_val_list, root / cfg.data.test_list
    tv = read_name_list(tv_path) if tv_path.exists() else None
    te = read_name_list(te_path) if te_path.exists() else None
    splits = patient_level_split(
        df,
        tv if (tv and te) else None,
        te if (tv and te) else None,
        cfg.data.val_fraction,
        tuple(cfg.data.fallback_fractions),  # type: ignore[arg-type]
        cfg.data.seed,
    )
    assert_no_leakage(splits)
    return splits


# --------------------------------------------------------------------------- torch dataset
class ChestXrayDataset(Dataset):
    """Multi-label chest X-ray dataset backed by a split frame and a file-name -> path index."""

    def __init__(
        self,
        frame: pd.DataFrame,
        image_index: dict[str, Path],
        cfg: Config,
        train: bool = False,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.index = image_index
        self.cfg = cfg
        self.train = train
        self.labels = self.frame[cfg.classes].to_numpy(np.float32)
        self._rng: np.random.Generator | None = None  # created lazily, one per DataLoader worker

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.index[self.frame.at[i, "image"]]
        gray = prepare_gray(load_image(path), self.cfg.preprocess)
        if self.train:
            if self._rng is None:  # torch.initial_seed() differs per worker and per epoch
                self._rng = np.random.default_rng(torch.initial_seed() % (2**32))
            gray = augment_gray(gray, self.cfg.augment, self._rng)
        return normalize_to_tensor(gray, self.cfg.preprocess), torch.from_numpy(self.labels[i])
