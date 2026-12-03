import cv2
import numpy as np

from forgelens.classical.copy_move import detect_copy_move
from forgelens.classical.ela import ela_map, ela_mask, ela_score
from forgelens.classical.noise import noise_residual, noise_score, noise_visual


def test_ela_outputs_have_expected_shape_and_range(clean_image):
    visual, raw = ela_map(clean_image)
    assert visual.size == clean_image.size
    assert raw.shape == (256, 256)
    assert 0.0 <= ela_score(raw) <= 1.0
    mask = ela_mask(raw)
    assert mask.shape == raw.shape and set(np.unique(mask)) <= {0, 255}


def test_noise_score_is_between_zero_and_one(clean_image):
    gray = cv2.cvtColor(np.asarray(clean_image), cv2.COLOR_RGB2GRAY)
    residual = noise_residual(gray)
    assert 0.0 <= noise_score(residual) <= 1.0
    assert noise_visual(residual).size == clean_image.size


def test_copy_move_finds_a_duplicated_region(clean_image, copy_move_image):
    gray_fake = cv2.cvtColor(np.asarray(copy_move_image), cv2.COLOR_RGB2GRAY)
    gray_clean = cv2.cvtColor(np.asarray(clean_image), cv2.COLOR_RGB2GRAY)
    fake = detect_copy_move(gray_fake)
    clean = detect_copy_move(gray_clean)
    assert fake.inliers >= 8
    assert fake.score > clean.score
    assert fake.mask.shape == gray_fake.shape


def test_copy_move_handles_a_blank_image():
    blank = np.full((128, 128), 120, dtype=np.uint8)
    result = detect_copy_move(blank)
    assert result.score == 0.0 and result.inliers == 0
