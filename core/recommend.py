"""Color theory recommendations based on hue rotation."""

from __future__ import annotations

from numbers import Real

from .colorspace import hsv_to_rgb, rgb_to_hsv

COMPLEMENTARY_ANGLE = 180.0
TRIADIC_ANGLE_A = 120.0
TRIADIC_ANGLE_B = 240.0
SPLIT_ANGLE_A = 150.0
SPLIT_ANGLE_B = 210.0
DEFAULT_ANALOGOUS_ANGLE = 30.0
HUE_MAX_DEGREES = 360.0


def _rotate_hue(rgb: tuple[int, int, int], angle: float) -> tuple[int, int, int]:
    """Rotate color hue while preserving saturation and value."""

    hue, saturation, value = rgb_to_hsv(rgb)
    return hsv_to_rgb(((hue + angle) % HUE_MAX_DEGREES, saturation, value))


def complementary(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the complementary color (hue + 180°)."""

    return _rotate_hue(rgb, COMPLEMENTARY_ANGLE)


def analogous(
    rgb: tuple[int, int, int],
    angle: float = DEFAULT_ANALOGOUS_ANGLE,
) -> list[tuple[int, int, int]]:
    """Return [color at hue-angle, color at hue+angle]. Two colors."""

    if not isinstance(angle, Real):
        raise TypeError("angle must be numeric")
    delta = float(angle)
    return [_rotate_hue(rgb, -delta), _rotate_hue(rgb, delta)]


def triadic(rgb: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    """Return [color at hue+120°, color at hue+240°]. Two colors."""

    return [_rotate_hue(rgb, TRIADIC_ANGLE_A), _rotate_hue(rgb, TRIADIC_ANGLE_B)]


def split_complementary(rgb: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    """Return [color at hue+150°, color at hue+210°]. Two colors."""

    return [_rotate_hue(rgb, SPLIT_ANGLE_A), _rotate_hue(rgb, SPLIT_ANGLE_B)]


def get_recommendations(rgb: tuple[int, int, int]) -> dict:
    """
    Generate complementary, analogous, triadic, and split-complementary colors.

    Args:
        rgb: Base RGB color tuple.

    Returns:
        Dict with recommendation color tuples grouped by color theory scheme.
    """

    return {
        "complementary": complementary(rgb),
        "analogous": analogous(rgb),
        "triadic": triadic(rgb),
        "split_complementary": split_complementary(rgb),
    }
