"""Tests for core.palette."""

from __future__ import annotations

import numpy as np
import pytest

from core.palette import extract_palette


def _sample_pixels() -> np.ndarray:
    red = np.tile(np.array([[255, 0, 0]], dtype=np.float32), (80, 1))
    green = np.tile(np.array([[0, 255, 0]], dtype=np.float32), (60, 1))
    blue = np.tile(np.array([[0, 0, 255]], dtype=np.float32), (40, 1))
    return np.vstack([red, green, blue])


def test_n_colors_one_shortcut_returns_single_entry() -> None:
    pixels = _sample_pixels()
    palette = extract_palette(pixels, n_colors=1)
    assert len(palette) == 1
    assert palette[0]["count"] == pixels.shape[0]
    assert palette[0]["share"] == pytest.approx(1.0, abs=1e-9)


def test_invalid_n_colors_raises_value_error() -> None:
    pixels = _sample_pixels()
    with pytest.raises(ValueError):
        extract_palette(pixels, n_colors=0)
    with pytest.raises(ValueError):
        extract_palette(pixels, n_colors=33)


def test_palette_reproducible_with_fixed_random_state() -> None:
    pixels = _sample_pixels()
    first = extract_palette(pixels, n_colors=3, use_lab=False)
    second = extract_palette(pixels, n_colors=3, use_lab=False)
    assert first == second
    assert sum(entry["share"] for entry in first) == pytest.approx(1.0, abs=0.001)


def test_palette_extracts_with_lab_space() -> None:
    pixels = _sample_pixels()
    palette = extract_palette(pixels, n_colors=3, use_lab=True)
    assert len(palette) == 3
    assert sum(entry["share"] for entry in palette) == pytest.approx(1.0, abs=0.001)
    for entry in palette:
        assert isinstance(entry["rgb"], tuple)
        assert entry["hex"].startswith("#")
