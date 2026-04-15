"""Dominant color extraction with KMeans."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .colorspace import rgb_to_hex, rgb_to_lab

N_COLORS_MIN = 1
N_COLORS_MAX = 32
RGB_CHANNELS = 3
RGB_MIN = 0
RGB_MAX = 255
KMEANS_INIT = "k-means++"
KMEANS_N_INIT = 10
KMEANS_RANDOM_STATE = 42
EPSILON = 216 / 24389
KAPPA = 24389 / 27
D65_ILLUMINANT = (0.95047, 1.0, 1.08883)
XYZ_TO_SRGB_MATRIX = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


def _validate_pixels(pixels: np.ndarray) -> np.ndarray:
    """Validate and normalize pixel input to float32 (N, 3)."""

    if not isinstance(pixels, np.ndarray):
        raise TypeError("pixels must be a NumPy array")
    if pixels.ndim != 2 or pixels.shape[1] != RGB_CHANNELS:
        raise ValueError("pixels must have shape (N, 3)")
    if pixels.shape[0] == 0:
        raise ValueError("pixels must contain at least one pixel")
    if not np.issubdtype(pixels.dtype, np.number):
        raise TypeError("pixels array must be numeric")
    return pixels.astype(np.float32, copy=False)


def _to_rgb_tuple(values: np.ndarray | tuple[float, float, float]) -> tuple[int, int, int]:
    """Convert three numeric channels to a clipped RGB tuple."""

    if len(values) != RGB_CHANNELS:
        raise ValueError("values must contain exactly three channels")
    return tuple(
        int(round(float(np.clip(channel, RGB_MIN, RGB_MAX)))) for channel in values
    )


def _lab_f_inv(value: float) -> float:
    """Inverse CIE LAB helper function."""

    cube = value ** 3
    if cube > EPSILON:
        return cube
    return (116 * value - 16) / KAPPA


def _linear_to_srgb(channel: float) -> float:
    """Convert linear RGB channel to gamma-encoded sRGB channel."""

    if channel <= 0.0031308:
        return 12.92 * channel
    return 1.055 * (channel ** (1 / 2.4)) - 0.055


def _lab_to_rgb(lab: tuple[float, float, float]) -> tuple[int, int, int]:
    """Convert a LAB color (D65) to RGB."""

    lightness, a_channel, b_channel = lab
    fy = (lightness + 16) / 116
    fx = fy + (a_channel / 500)
    fz = fy - (b_channel / 200)

    x_n, y_n, z_n = D65_ILLUMINANT
    x = x_n * _lab_f_inv(fx)
    y = y_n * _lab_f_inv(fy)
    z = z_n * _lab_f_inv(fz)

    linear_rgb = np.matmul(np.array(XYZ_TO_SRGB_MATRIX), np.array([x, y, z]))
    srgb = np.array([_linear_to_srgb(float(channel)) for channel in linear_rgb])
    srgb = np.clip(srgb, 0.0, 1.0)
    return _to_rgb_tuple(srgb * RGB_MAX)


def _pixels_to_lab_array(pixels: np.ndarray) -> np.ndarray:
    """Convert an RGB pixel array to LAB via rgb_to_lab."""

    return np.asarray(
        [rgb_to_lab(_to_rgb_tuple(pixel)) for pixel in pixels], dtype=np.float32
    )


def extract_palette(
    pixels: np.ndarray,
    n_colors: int = 6,
    use_lab: bool = False,
) -> list[dict]:
    """
    Run KMeans on pixels and return dominant palette entries.

    Args:
        pixels: Float32 RGB array with shape (N, 3).
        n_colors: Number of clusters to extract, in the range 1-32.
        use_lab: Cluster in LAB space when True.

    Returns:
        Palette entries with rgb, hex, share, and count fields sorted by dominance.
    """

    if not isinstance(n_colors, Integral):
        raise TypeError("n_colors must be an integer")
    n_colors = int(n_colors)
    if n_colors < N_COLORS_MIN or n_colors > N_COLORS_MAX:
        raise ValueError("n_colors must be between 1 and 32")
    if not isinstance(use_lab, bool):
        raise TypeError("use_lab must be a boolean")

    normalized = _validate_pixels(pixels)
    total_pixels = int(normalized.shape[0])

    if n_colors == 1:
        mean_channels = np.mean(normalized, axis=0)
        rgb = _to_rgb_tuple(mean_channels)
        return [
            {
                "rgb": rgb,
                "hex": rgb_to_hex(rgb),
                "share": 1.0,
                "count": total_pixels,
            }
        ]

    data = _pixels_to_lab_array(normalized) if use_lab else normalized

    from sklearn.cluster import KMeans

    kmeans = KMeans(
        n_clusters=n_colors,
        init=KMEANS_INIT,
        n_init=KMEANS_N_INIT,
        random_state=KMEANS_RANDOM_STATE,
    )
    labels = kmeans.fit_predict(data)
    counts = np.bincount(labels, minlength=n_colors)
    order = np.argsort(counts)[::-1]

    centroids = kmeans.cluster_centers_
    rgb_centroids = [
        _lab_to_rgb((float(center[0]), float(center[1]), float(center[2])))
        if use_lab
        else _to_rgb_tuple(center)
        for center in centroids
    ]

    ordered_counts = counts[order].astype(np.int64)
    shares = ordered_counts.astype(np.float64) / float(total_pixels)
    if shares.size > 1:
        shares[-1] = 1.0 - float(np.sum(shares[:-1]))

    palette = []
    for index, cluster_index in enumerate(order):
        rgb = rgb_centroids[int(cluster_index)]
        count = int(ordered_counts[index])
        share = float(shares[index])
        palette.append(
            {
                "rgb": rgb,
                "hex": rgb_to_hex(rgb),
                "share": share,
                "count": count,
            }
        )
    return palette
