"""Average color computation."""

from __future__ import annotations

import numpy as np

from .colorspace import rgb_to_hex

RGB_CHANNELS = 3
RGB_MIN = 0
RGB_MAX = 255


def _validate_pixels(pixels: np.ndarray) -> np.ndarray:
    """Validate and normalize pixel input to a numeric (N, 3) array."""

    if not isinstance(pixels, np.ndarray):
        raise TypeError("pixels must be a NumPy array")
    if pixels.ndim != 2 or pixels.shape[1] != RGB_CHANNELS:
        raise ValueError("pixels must have shape (N, 3)")
    if pixels.shape[0] == 0:
        raise ValueError("pixels must contain at least one pixel")
    if not np.issubdtype(pixels.dtype, np.number):
        raise TypeError("pixels array must be numeric")
    return pixels.astype(np.float32, copy=False)


def average_color(pixels: np.ndarray) -> dict:
    """
    Compute the arithmetic mean color of all pixels.

    Args:
        pixels: Float RGB array with shape (N, 3).

    Returns:
        Dict containing the rounded average RGB tuple and uppercase hex string.
    """

    normalized = _validate_pixels(pixels)
    mean_channels = np.mean(normalized, axis=0)
    rgb = tuple(
        int(round(float(np.clip(channel, RGB_MIN, RGB_MAX))))
        for channel in mean_channels
    )
    return {"rgb": rgb, "hex": rgb_to_hex(rgb)}
