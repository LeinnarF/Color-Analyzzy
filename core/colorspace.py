"""Color space conversion utilities."""

from __future__ import annotations

import colorsys
from numbers import Integral, Real

import numpy as np

RGB_MIN = 0
RGB_MAX = 255
HEX_DIGITS = 6
HUE_MAX_DEGREES = 360.0
D65_ILLUMINANT = (0.95047, 1.0, 1.08883)
EPSILON = 216 / 24389
KAPPA = 24389 / 27
SRGB_TO_XYZ_MATRIX = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)


def _validate_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Validate an RGB tuple and return normalized integer channels."""

    if not isinstance(rgb, tuple) or len(rgb) != 3:
        raise TypeError("rgb must be a tuple of exactly three integer channels")
    if not all(isinstance(channel, Integral) for channel in rgb):
        raise TypeError("rgb channels must be integers")
    normalized = tuple(int(channel) for channel in rgb)
    if any(channel < RGB_MIN or channel > RGB_MAX for channel in normalized):
        raise ValueError("rgb channels must be between 0 and 255")
    return normalized


def _validate_hsv(hsv: tuple[float, float, float]) -> tuple[float, float, float]:
    """Validate an HSV tuple and return normalized float channels."""

    if not isinstance(hsv, tuple) or len(hsv) != 3:
        raise TypeError("hsv must be a tuple of exactly three numeric channels")
    if not all(isinstance(channel, Real) for channel in hsv):
        raise TypeError("hsv channels must be numeric")
    hue, saturation, value = (float(channel) for channel in hsv)
    if not 0.0 <= saturation <= 1.0:
        raise ValueError("saturation must be in the range [0, 1]")
    if not 0.0 <= value <= 1.0:
        raise ValueError("value must be in the range [0, 1]")
    return hue, saturation, value


def _srgb_to_linear(channel: float) -> float:
    """Convert one gamma-encoded sRGB channel to linear RGB."""

    if channel <= 0.04045:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4


def _f_xyz(value: float) -> float:
    """Apply the CIE LAB f(t) helper function."""

    if value > EPSILON:
        return value ** (1 / 3)
    return (KAPPA * value + 16) / 116


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """Return uppercase hex string e.g. '#A3F2C1'."""

    red, green, blue = _validate_rgb(rgb)
    return f"#{red:02X}{green:02X}{blue:02X}"


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Accept '#RRGGBB' or 'RRGGBB'. Return (R, G, B) ints 0–255."""

    if not isinstance(hex_color, str):
        raise TypeError("hex_color must be a string")
    normalized = hex_color.strip().removeprefix("#")
    if len(normalized) != HEX_DIGITS:
        raise ValueError("hex_color must contain exactly 6 hexadecimal digits")
    try:
        return (
            int(normalized[0:2], 16),
            int(normalized[2:4], 16),
            int(normalized[4:6], 16),
        )
    except ValueError as exc:
        raise ValueError("hex_color must contain valid hexadecimal digits") from exc


def rgb_to_hsv(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Return (H, S, V) where H ∈ [0, 360), S ∈ [0, 1], V ∈ [0, 1]."""

    red, green, blue = _validate_rgb(rgb)
    hue, saturation, value = colorsys.rgb_to_hsv(
        red / RGB_MAX, green / RGB_MAX, blue / RGB_MAX
    )
    return (hue * HUE_MAX_DEGREES) % HUE_MAX_DEGREES, saturation, value


def hsv_to_rgb(hsv: tuple[float, float, float]) -> tuple[int, int, int]:
    """Accept (H, S, V) as above. Return (R, G, B) ints 0–255."""

    hue, saturation, value = _validate_hsv(hsv)
    wrapped_hue = (hue % HUE_MAX_DEGREES) / HUE_MAX_DEGREES
    red, green, blue = colorsys.hsv_to_rgb(wrapped_hue, saturation, value)
    return (
        int(round(np.clip(red * RGB_MAX, RGB_MIN, RGB_MAX))),
        int(round(np.clip(green * RGB_MAX, RGB_MIN, RGB_MAX))),
        int(round(np.clip(blue * RGB_MAX, RGB_MIN, RGB_MAX))),
    )


def rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """
    Convert RGB → CIE LAB via XYZ with D65 illuminant.

    R, G, B are ints 0–255.
    Returns (L, a, b) as floats.
    """

    red, green, blue = _validate_rgb(rgb)
    rgb_norm = np.array([red, green, blue], dtype=np.float64) / RGB_MAX
    linear_rgb = np.array([_srgb_to_linear(float(value)) for value in rgb_norm])
    x, y, z = np.matmul(np.array(SRGB_TO_XYZ_MATRIX), linear_rgb)

    x_n, y_n, z_n = D65_ILLUMINANT
    fx = _f_xyz(x / x_n)
    fy = _f_xyz(y / y_n)
    fz = _f_xyz(z / z_n)

    lightness = 116 * fy - 16
    a_channel = 500 * (fx - fy)
    b_channel = 200 * (fy - fz)
    return float(lightness), float(a_channel), float(b_channel)


def pixels_to_hsv_array(pixels: np.ndarray) -> np.ndarray:
    """
    Convert an (N, 3) float32 RGB pixel array to an (N, 3) HSV array.

    H is in degrees [0, 360). S and V are in [0, 1].
    Use colorsys internally — do not use OpenCV.
    """

    if not isinstance(pixels, np.ndarray):
        raise TypeError("pixels must be a NumPy array")
    if pixels.ndim != 2 or pixels.shape[1] != 3:
        raise ValueError("pixels must have shape (N, 3)")
    if not np.issubdtype(pixels.dtype, np.number):
        raise TypeError("pixels array must contain numeric values")
    if pixels.shape[0] == 0:
        raise ValueError("pixels array must contain at least one pixel")

    normalized = np.clip(pixels.astype(np.float32, copy=False), RGB_MIN, RGB_MAX)
    hsv_rows = [
        colorsys.rgb_to_hsv(
            float(row[0]) / RGB_MAX,
            float(row[1]) / RGB_MAX,
            float(row[2]) / RGB_MAX,
        )
        for row in normalized
    ]
    hsv_array = np.asarray(hsv_rows, dtype=np.float32)
    hsv_array[:, 0] = (hsv_array[:, 0] * HUE_MAX_DEGREES) % HUE_MAX_DEGREES
    hsv_array[:, 1] = np.clip(hsv_array[:, 1], 0.0, 1.0)
    hsv_array[:, 2] = np.clip(hsv_array[:, 2], 0.0, 1.0)
    return hsv_array
