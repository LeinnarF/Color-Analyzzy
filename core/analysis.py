"""Color distribution analysis utilities."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .colorspace import pixels_to_hsv_array

DEFAULT_HUE_BINS = 36
RGB_CHANNELS = 3
LOW_THRESHOLD = 0.2
HIGH_THRESHOLD = 0.8
SATURATION_INDEX = 1
BRIGHTNESS_INDEX = 2
HUE_RANGE_MAX = 360.0


def _validate_pixels(pixels: np.ndarray) -> np.ndarray:
    """Validate pixel input as a numeric (N, 3) array."""

    if not isinstance(pixels, np.ndarray):
        raise TypeError("pixels must be a NumPy array")
    if pixels.ndim != 2 or pixels.shape[1] != RGB_CHANNELS:
        raise ValueError("pixels must have shape (N, 3)")
    if pixels.shape[0] == 0:
        raise ValueError("pixels must contain at least one pixel")
    if not np.issubdtype(pixels.dtype, np.number):
        raise TypeError("pixels array must be numeric")
    return pixels.astype(np.float32, copy=False)


def _validate_bins(bins: int) -> int:
    """Validate hue histogram bin count."""

    if not isinstance(bins, Integral):
        raise TypeError("bins must be an integer")
    normalized = int(bins)
    if normalized <= 0:
        raise ValueError("bins must be greater than zero")
    return normalized


def _channel_stats(channel_values: np.ndarray) -> dict:
    """Compute common channel summary statistics."""

    return {
        "mean": float(np.mean(channel_values)),
        "median": float(np.median(channel_values)),
        "std": float(np.std(channel_values)),
        "low_saturation_ratio": float(np.mean(channel_values < LOW_THRESHOLD)),
        "high_saturation_ratio": float(np.mean(channel_values > HIGH_THRESHOLD)),
    }


def hue_histogram(pixels: np.ndarray, bins: int = DEFAULT_HUE_BINS) -> dict:
    """
    Compute a hue frequency histogram from pixel data.

    Args:
        pixels: Float32 RGB array with shape (N, 3).
        bins: Number of hue bins across [0, 360).

    Returns:
        Dict with counts, frequencies, bin_edges, and bin_centers arrays.
    """

    normalized = _validate_pixels(pixels)
    n_bins = _validate_bins(bins)
    hsv = pixels_to_hsv_array(normalized)
    hues = np.mod(hsv[:, 0], HUE_RANGE_MAX)

    bin_edges = np.linspace(0.0, HUE_RANGE_MAX, n_bins + 1)
    counts, _ = np.histogram(hues, bins=bin_edges)
    frequencies = counts.astype(np.float64) / float(np.sum(counts))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    return {
        "counts": counts,
        "frequencies": frequencies,
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
    }


def saturation_stats(pixels: np.ndarray) -> dict:
    """
    Compute summary statistics for saturation values.

    Args:
        pixels: Float32 RGB array with shape (N, 3).

    Returns:
        Dict with mean, median, std, low_saturation_ratio, and high_saturation_ratio.
    """

    normalized = _validate_pixels(pixels)
    hsv = pixels_to_hsv_array(normalized)
    saturation = hsv[:, SATURATION_INDEX]
    return _channel_stats(saturation)


def brightness_stats(pixels: np.ndarray) -> dict:
    """
    Compute summary statistics for brightness values.

    Args:
        pixels: Float32 RGB array with shape (N, 3).

    Returns:
        Dict with mean, median, std, low_saturation_ratio, and high_saturation_ratio.
    """

    normalized = _validate_pixels(pixels)
    hsv = pixels_to_hsv_array(normalized)
    brightness = hsv[:, BRIGHTNESS_INDEX]
    return _channel_stats(brightness)
