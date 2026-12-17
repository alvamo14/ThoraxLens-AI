import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thoraxlens.config import load_config  # noqa: E402


@pytest.fixture()
def cfg():
    """Default config shrunk for fast CPU tests (small images, no pretrained download)."""
    c = load_config()
    c.preprocess.img_size = 64
    c.model.pretrained = False
    return c
