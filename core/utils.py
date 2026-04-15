"""Image loading and pixel sampling helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_SAMPLE_SIZE = 200
RGB_CHANNEL_COUNT = 3


def load_image(source) -> Image.Image:
    """
    Load an image from a path or file-like object and return an RGB image.

    Args:
        source: A file path (`str` or `Path`) or file-like object.

    Returns:
        A Pillow RGB image.
    """

    if source is None:
        raise TypeError("source must be a file path or file-like object")

    try:
        if isinstance(source, (str, Path)):
            with Image.open(source) as image:
                return image.convert("RGB")
        if hasattr(source, "seek"):
            source.seek(0)
        if hasattr(source, "read"):
            with Image.open(source) as image:
                return image.convert("RGB")
    except OSError as exc:
        raise ValueError(f"Unable to open image source: {exc}") from exc

    raise TypeError("source must be a file path or file-like object")


def get_pixels(image: Image.Image, sample_size: int = DEFAULT_SAMPLE_SIZE) -> np.ndarray:
    """
    Resize image to (sample_size, sample_size) and return flattened RGB pixels.

    Args:
        image: Pillow RGB image.
        sample_size: Width and height for square downsampling.

    Returns:
        Float32 array with shape (sample_size * sample_size, 3).
    """

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    if not isinstance(sample_size, int):
        raise TypeError("sample_size must be an integer")
    if sample_size <= 0:
        raise ValueError("sample_size must be greater than zero")

    resized = image.resize((sample_size, sample_size), Image.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32).reshape(-1, RGB_CHANNEL_COUNT)
    return pixels


def sort_by_dominance(colors: list[tuple], counts: np.ndarray) -> list[tuple]:
    """
    Return RGB tuples sorted by descending pixel count.

    Args:
        colors: Color tuples in parallel with count entries.
        counts: Pixel counts for each color.

    Returns:
        Colors sorted from most dominant to least dominant.
    """

    if not isinstance(colors, list):
        raise TypeError("colors must be a list of tuples")
    if not isinstance(counts, np.ndarray):
        raise TypeError("counts must be a NumPy array")
    if counts.ndim != 1:
        raise ValueError("counts must be a one-dimensional array")
    if len(colors) != len(counts):
        raise ValueError("colors and counts must have the same length")

    order = np.argsort(counts)[::-1]
    sorted_colors = [colors[int(index)] for index in order]
    return [tuple(color) for color in sorted_colors]
