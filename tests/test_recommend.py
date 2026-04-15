"""Tests for core.recommend."""

from __future__ import annotations

import pytest

from core.colorspace import hsv_to_rgb, rgb_to_hsv
from core.recommend import analogous, complementary


def test_complementary_of_red_is_cyan() -> None:
    assert complementary((255, 0, 0)) == (0, 255, 255)


def test_analogous_uses_requested_angle() -> None:
    left, right = analogous((255, 0, 0), angle=30.0)
    left_hue = rgb_to_hsv(left)[0]
    right_hue = rgb_to_hsv(right)[0]
    assert left_hue == pytest.approx(330.0, abs=1.0)
    assert right_hue == pytest.approx(30.0, abs=1.0)


def test_hue_modulo_wrapping_is_applied() -> None:
    base = hsv_to_rgb((350.0, 1.0, 1.0))
    _, wrapped = analogous(base, angle=20.0)
    wrapped_hue = rgb_to_hsv(wrapped)[0]
    assert wrapped_hue == pytest.approx(10.0, abs=1.0)
