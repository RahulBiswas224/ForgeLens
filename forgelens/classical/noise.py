"""Noise residual analysis.

Every camera and every editing step leaves a faint noise pattern. If part
of an image came from somewhere else, its noise level often differs from
its surroundings. We take out the "content" with a median filter, keep what
is left (the noise) and look at how much that noise varies across blocks.
"""
import cv2
import numpy as np
from PIL import Image


def noise_residual(gray):
    """gray: uint8 (H, W). Returns the float residual (image minus its median-filtered copy)."""
    smooth = cv2.medianBlur(gray, 3)
    return gray.astype(np.float32) - smooth.astype(np.float32)


def block_noise_levels(residual, block=32):
    """Standard deviation of the residual inside each block, as a 2-D grid."""
    h, w = residual.shape
    h2, w2 = (h // block) * block, (w // block) * block
    if h2 == 0 or w2 == 0:
        return np.array([[residual.std()]], dtype=np.float32)
    cropped = residual[:h2, :w2]
    tiles = cropped.reshape(h2 // block, block, w2 // block, block)
    return tiles.std(axis=(1, 3))


def noise_score(residual, block=32):
    """0..1 score: how uneven the noise level is across the image.

    Uses the median and MAD so a few extreme blocks do not dominate. Natural
    photos are uneven too (sky versus texture), so this score is weak on its
    own and only becomes useful once fused with the others.
    """
    levels = block_noise_levels(residual, block).ravel()
    med = float(np.median(levels))
    mad = float(np.median(np.abs(levels - med))) * 1.4826
    variation = mad / (med + 1e-3)
    return float(np.tanh(variation))


def noise_visual(residual):
    """Display version of the residual: absolute value scaled to 0..255."""
    mag = np.abs(residual)
    top = max(float(np.percentile(mag, 99)), 1.0)
    return Image.fromarray(np.clip(mag * (255.0 / top), 0, 255).astype(np.uint8))
