"""Image loading (grayscale / RGB / JPG / 16-bit / DICOM), CLAHE, normalisation, augmentation."""

import cv2
import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from thoraxlens.dataset import (
    apply_clahe,
    augment_gray,
    encode_labels,
    load_image,
    preprocess_image,
)


@pytest.fixture()
def phantom():
    """Gradient + disc 'radiograph' with some texture."""
    yy, xx = np.mgrid[0:128, 0:96]
    img = (60 + 0.6 * xx + 40 * np.exp(-((yy - 64) ** 2 + (xx - 48) ** 2) / 400)).astype(np.uint8)
    return img


def write_dicom(path, arr16, photometric="MONOCHROME2", slope=1.0, intercept=0.0):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.Rows, ds.Columns = arr16.shape
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    ds.PixelData = arr16.astype(np.uint16).tobytes()
    ds.save_as(path)


def test_load_grayscale_png(tmp_path, phantom):
    p = tmp_path / "g.png"
    cv2.imwrite(str(p), phantom)
    out = load_image(p)
    assert out.dtype == np.uint8 and out.shape == phantom.shape
    assert np.array_equal(out, phantom)


def test_load_rgb_png_and_jpg_become_grayscale(tmp_path, phantom):
    rgb = cv2.cvtColor(phantom, cv2.COLOR_GRAY2BGR)
    for ext in (".png", ".jpg"):
        p = tmp_path / f"c{ext}"
        cv2.imwrite(str(p), rgb)
        out = load_image(p)
        assert out.ndim == 2 and out.dtype == np.uint8
        assert np.abs(out.astype(int) - phantom.astype(int)).mean() < 3  # jpeg tolerance


def test_load_16bit_png(tmp_path, phantom):
    p = tmp_path / "w.png"
    cv2.imwrite(str(p), phantom.astype(np.uint16) * 257)
    assert np.abs(load_image(p).astype(int) - phantom.astype(int)).max() <= 1


def test_load_from_bytes_and_filelike(tmp_path, phantom):
    ok, buf = cv2.imencode(".png", phantom)
    assert np.array_equal(load_image(buf.tobytes(), name="x.png"), phantom)

    class Upload:  # mimics a Streamlit UploadedFile
        name = "x.png"

        def read(self):
            return buf.tobytes()

    assert np.array_equal(load_image(Upload()), phantom)


def test_load_dicom_monochrome2(tmp_path, phantom):
    p = tmp_path / "a.dcm"
    write_dicom(p, phantom.astype(np.uint16) * 16)
    assert pydicom.dcmread(p).Rows == phantom.shape[0]
    out = load_image(p)
    assert out.dtype == np.uint8 and out.shape == phantom.shape
    assert np.corrcoef(out.ravel(), phantom.ravel())[0, 1] > 0.99


def test_load_dicom_monochrome1_is_inverted(tmp_path, phantom):
    p2, p1 = tmp_path / "m2.dcm", tmp_path / "m1.dcm"
    raw = phantom.astype(np.uint16) * 16
    write_dicom(p2, raw, "MONOCHROME2")
    write_dicom(p1, raw, "MONOCHROME1")
    assert np.corrcoef(load_image(p2).ravel(), load_image(p1).ravel())[0, 1] < -0.99


def test_undecodable_image_raises():
    with pytest.raises(ValueError):
        load_image(b"not an image", name="bad.png")


def test_clahe_changes_contrast_but_keeps_type(cfg, phantom):
    out = apply_clahe(phantom, cfg.preprocess.clahe)
    assert out.dtype == np.uint8 and out.shape == phantom.shape
    assert not np.array_equal(out, phantom)
    assert out.std() > phantom.std() * 0.9


def test_preprocess_shape_and_normalisation(cfg, phantom):
    x = preprocess_image(phantom, cfg.preprocess, use_clahe=False)
    s = cfg.preprocess.img_size
    assert tuple(x.shape) == (3, s, s) and x.dtype.is_floating_point
    # all three channels carry the same image, differing only through mean/std
    assert abs(float(x[0].mean()) - (float(phantom.mean()) / 255 - 0.485) / 0.229) < 0.2
    x_clahe = preprocess_image(phantom, cfg.preprocess, use_clahe=True)
    assert not np.allclose(x.numpy(), x_clahe.numpy())


def test_augmentation_preserves_shape_and_is_bounded(cfg, phantom):
    rng = np.random.default_rng(0)
    for _ in range(10):
        out = augment_gray(phantom, cfg.augment, rng)
        assert out.shape == phantom.shape and out.dtype == np.uint8
        assert abs(float(out.mean()) - float(phantom.mean())) < 0.4 * 255


def test_hflip_disabled_by_default(cfg, phantom):
    assert cfg.augment.hflip is False


def test_encode_labels():
    classes = ["Atelectasis", "Effusion", "Mass"]
    assert encode_labels("Effusion|Mass", classes).tolist() == [0, 1, 1]
    assert encode_labels("No Finding", classes).tolist() == [0, 0, 0]
    assert encode_labels("Pneumonia", classes).tolist() == [0, 0, 0]  # unknown class ignored
