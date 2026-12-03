"""Shared test fixtures. Everything here is built from images that ship with scikit-image,
so the tests run offline and need no datasets."""
import numpy as np
import pytest
from PIL import Image
from skimage import data as skdata


@pytest.fixture(scope="session")
def clean_image():
    """A 256 x 256 natural-looking RGB image."""
    arr = skdata.astronaut()[:256, :256]
    return Image.fromarray(arr)


@pytest.fixture(scope="session")
def copy_move_image(clean_image):
    """The same picture with one region duplicated elsewhere."""
    img = clean_image.copy()
    patch = img.crop((20, 30, 110, 120))
    img.paste(patch, (150, 140))
    return img
