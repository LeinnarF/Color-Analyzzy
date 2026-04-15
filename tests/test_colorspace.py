"""Tests for core.colorspace."""

from __future__ import annotations

import numpy as np
import pytest

from core.colorspace import (
    hex_to_rgb,
    hsv_to_rgb,
    pixels_to_hsv_array,
    rgb_to_hex,
    rgb_to_hsv,
    rgb_to_lab,
)


def test_rgb_to_hex_zero_pads_and_uppercase() -> None:
    assert rgb_to_hex((5, 12, 255)) == "#050CFF"


def test_hex_to_rgb_accepts_hash_or_no_hash() -> None:
    assert hex_to_rgb("#A3F2C1") == (163, 242, 193)
    assert hex_to_rgb("A3F2C1") == (163, 242, 193)


def test_rgb_hex_rgb_round_trip() -> None:
    rgb = (31, 127, 245)
    assert hex_to_rgb(rgb_to_hex(rgb)) == rgb


def test_rgb_hsv_rgb_round_trip() -> None:
    rgb = (210, 80, 40)
    hsv = rgb_to_hsv(rgb)
    recovered = hsv_to_rgb(hsv)
    assert recovered == rgb


def test_rgb_to_lab_known_reference_for_white() -> None:
    l_value, a_value, b_value = rgb_to_lab((255, 255, 255))
    assert l_value == pytest.approx(100.0, abs=0.02)
    assert a_value == pytest.approx(0.0, abs=0.02)
    assert b_value == pytest.approx(0.0, abs=0.02)


def test_pixels_to_hsv_array_shape_and_range() -> None:
    pixels = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.float32)
    hsv = pixels_to_hsv_array(pixels)
    assert hsv.shape == (3, 3)
    assert np.all(hsv[:, 0] >= 0.0)
    assert np.all(hsv[:, 0] < 360.0)
    assert np.all(hsv[:, 1:] >= 0.0)
    assert np.all(hsv[:, 1:] <= 1.0)
