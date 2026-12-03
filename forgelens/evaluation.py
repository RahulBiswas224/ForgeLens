"""Shared code for the experiment scripts (scoring a split, degradations, tables)."""
import io
import logging

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from forgelens import config
from forgelens.fusion import CLASSICAL_KEYS, classical_score, fuse
from forgelens.metrics import binary_metrics
from forgelens.utils import open_image, project_path

log = logging.getLogger("forgelens")


# ---------- degradations used by the robustness test ----------
def _jpeg(quality):
    def apply(img):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return apply


def _resize_half(img):
    """Halve the image, then bring it back, so the CNN still sees the same size."""
    w, h = img.size
    small = img.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def _blur(img):
    return img.filter(ImageFilter.GaussianBlur(radius=1.5))


def _noise(img):
    rng = np.random.default_rng(0)                     # fixed seed so runs are repeatable
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + rng.normal(0, 8, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


DEGRADATIONS = {
    "original": lambda img: img,
    "jpeg90": _jpeg(90),
    "jpeg70": _jpeg(70),
    "jpeg50": _jpeg(50),
    "jpeg30": _jpeg(30),
    "resize50": _resize_half,
    "blur": _blur,
    "noise": _noise,
}


# ---------- scoring a whole split ----------
def score_dataframe(csv_path, pipeline, degrade=None, limit=None):
    """Run every image of a split CSV through the pipeline.

    Returns a DataFrame with the label and one score column per module.
    Images that cannot be opened are skipped with a warning.
    """
    df = pd.read_csv(csv_path)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=0)
    degrade = degrade or (lambda img: img)

    rows = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        path = project_path(row.path)
        try:
            img = degrade(open_image(path))
            scores, _ = pipeline.score_image(img)
        except Exception as exc:
            log.warning("Skipping %s (%s)", row.path, exc)
            continue
        rows.append({"path": row.path, "label": int(row.label), **scores})
        if i % 25 == 0 or i == len(df):
            log.info("  scored %d / %d images", i, len(df))
    return pd.DataFrame(rows)


def add_fusion(df, w):
    out = df.copy()
    if out["cnn"].notna().all():
        out["fusion"] = [fuse(c, n, "fusion", w) for c, n in zip(out["classical"], out["cnn"])]
    else:
        out["fusion"] = out["classical"]
    return out


def _threshold(settings, name):
    return float(settings.get("thresholds", {}).get(name, config.DEFAULT_THRESHOLD))


def methods_table(df, settings):
    """Experiments E1 to E3: one row per method on the same test set."""
    methods = ["ela", "noise", "copy_move", "classical"]
    if df["cnn"].notna().all():
        methods += ["cnn", "fusion"]
    rows = []
    for name in methods:
        m = binary_metrics(df["label"], df[name], _threshold(settings, name))
        rows.append({"method": name, **m})
    return pd.DataFrame(rows)


def ablation_table(df, settings):
    """Experiment E4: drop one module at a time and see what changes.

    Reports AUC (needs no threshold) and F1 at the tuned fusion threshold.
    """
    if not df["cnn"].notna().all():
        return pd.DataFrame()
    w = settings.get("w_classical", config.DEFAULT_CLASSICAL_WEIGHT)
    t = _threshold(settings, "fusion")
    variants = {"full fusion": CLASSICAL_KEYS}
    for drop in CLASSICAL_KEYS:
        variants[f"without {drop}"] = tuple(k for k in CLASSICAL_KEYS if k != drop)
    rows = []
    for name, keys in variants.items():
        classical = df.apply(lambda r: classical_score(r, keys), axis=1)
        score = w * classical + (1 - w) * df["cnn"]
        m = binary_metrics(df["label"], score, t)
        rows.append({"variant": name, "auc": m["auc"], "f1": m["f1"]})
    rows.append({"variant": "cnn only", **{k: v for k, v in
                 binary_metrics(df["label"], df["cnn"], _threshold(settings, "cnn")).items()
                 if k in ("auc", "f1")}})
    return pd.DataFrame(rows)
