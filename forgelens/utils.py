"""Small helpers that do not belong anywhere else."""
import io
import logging
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from forgelens import config

log = logging.getLogger("forgelens")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")


def set_seed(seed=42):
    """Fix the random seeds so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(prefer=None):
    """Pick 'cuda' when a GPU is around, otherwise 'cpu'."""
    if prefer:
        return prefer
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def project_path(p):
    """Turn a path from a CSV into a real path. Relative paths count from the repo root."""
    p = Path(p)
    return p if p.is_absolute() else config.ROOT / p


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def open_image(source):
    """Open an image from a path, raw bytes or a file-like object as RGB.

    The EXIF rotation is applied so phone photos are not sideways. Raises a
    ValueError with a readable message if the file is not a usable image.
    """
    try:
        if isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source))
        else:
            img = Image.open(source)
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Could not read this file as an image: {exc}") from exc


def pil_to_bgr(img):
    """PIL RGB image to an OpenCV BGR array."""
    return np.ascontiguousarray(np.asarray(img.convert("RGB"))[:, :, ::-1])


def limit_side(img, max_side):
    """Shrink an image so its longest side is at most max_side. Never enlarges it."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


class StageTimer:
    """Collects how long each pipeline stage takes, in milliseconds."""

    def __init__(self):
        self.ms = {}

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - start) * 1000.0

    @property
    def total(self):
        return sum(self.ms.values())
