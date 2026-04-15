"""Tests for core.analysis."""

from __future__ import annotations

import numpy as np
import pytest

from core.analysis import brightness_stats, hue_histogram, saturation_stats


def _pixels() -> np.ndarray:
    return np.array(
        [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [0, 255, 255],
            [255, 0, 255],
        ],
        dtype=np.float32,
    )


def test_hue_histogram_has_expected_shapes() -> None:
    histogram = hue_histogram(_pixels(), bins=36)
    assert histogram["counts"].shape == (36,)
    assert histogram["frequencies"].shape == (36,)
    assert histogram["bin_edges"].shape == (37,)
    assert histogram["bin_centers"].shape == (36,)


def test_hue_histogram_frequencies_sum_to_one() -> None:
    histogram = hue_histogram(_pixels(), bins=36)
    assert float(np.sum(histogram["frequencies"])) == pytest.approx(1.0, abs=1e-9)


def test_saturation_and_brightness_stats_return_expected_keys() -> None:
    sat = saturation_stats(_pixels())
    val = brightness_stats(_pixels())
    expected = {"mean", "median", "std", "low_saturation_ratio", "high_saturation_ratio"}
    assert set(sat.keys()) == expected
    assert set(val.keys()) == expected
