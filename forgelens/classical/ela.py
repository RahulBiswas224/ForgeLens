"""Error Level Analysis (ELA).

Idea: save the image again as a JPEG at a known quality and look at how much
each pixel changed. Regions that were pasted in or edited after the first
save tend to react differently from the rest of the picture.

ELA is a hint, not proof. It works best on JPEG files and gets unreliable
after heavy recompression or on PNG screenshots.
"""
import io

import cv2
import numpy as np
from PIL import Image

from forgelens import config


def ela_map(img, quality=config.ELA_QUALITY):
    """Return (visual, raw_error).

    visual:    PIL image, the error scaled so the strongest pixel is white.
    raw_error: float array (H, W), the real error in grey levels. The score
               and mask are computed from this one, not from the visual.
    """
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    a = np.asarray(rgb, dtype=np.int16)
    b = np.asarray(resaved, dtype=np.int16)
    diff = np.abs(a - b).astype(np.float32)          # (H, W, 3)
    raw = diff.mean(axis=2)

    peak = max(float(diff.max()), 1.0)
    visual = np.clip(diff * (255.0 / peak), 0, 255).astype(np.uint8)
    return Image.fromarray(visual), raw


def _block_means(raw, block):
    h, w = raw.shape
    h2, w2 = (h // block) * block, (w // block) * block
    if h2 == 0 or w2 == 0:
        return raw.reshape(1, -1).mean(axis=1, keepdims=True)
    cropped = raw[:h2, :w2]
    return cropped.reshape(h2 // block, block, w2 // block, block).mean(axis=(1, 3))


def ela_score(raw, block=16):
    """Turn the error map into a number between 0 and 1.

    We compare the strongest blocks with a typical block. If a few blocks
    stand out a lot, something there was treated differently. The tanh just
    squeezes the ratio into 0..1. The 3.0 is a rough scale I picked by eye;
    tune_fusion.py learns the real thresholds from the validation set.
    """
    blocks = _block_means(raw, block).ravel()
    typical = float(np.median(blocks))
    strong = float(np.percentile(blocks, 98))
    spread = (strong - typical) / (typical + 1e-3)
    return float(np.tanh(max(spread, 0.0) / 3.0))


def ela_mask(raw, block=16, k=3.0):
    """Rough tamper mask from ELA: blocks far above the typical error.

    Returns a uint8 mask (0 or 255) with the same size as the error map.
    Used only when there is no CNN to give a Grad-CAM mask.
    """
    h, w = raw.shape
    blocks = _block_means(raw, block)
    med = np.median(blocks)
    mad = np.median(np.abs(blocks - med)) * 1.4826 + 1e-3
    hot = (blocks > med + k * mad).astype(np.uint8) * 255
    mask = cv2.resize(hot, (blocks.shape[1] * block, blocks.shape[0] * block),
                      interpolation=cv2.INTER_NEAREST)
    full = np.zeros((h, w), dtype=np.uint8)
    full[:mask.shape[0], :mask.shape[1]] = mask[:h, :w]
    return full
