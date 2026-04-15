"""Tests for core.average."""

from __future__ import annotations

import numpy as np

from core.average import average_color


def test_average_color_known_mean() -> None:
    pixels = np.array(
        [
            [10, 20, 30],
            [20, 30, 40],
            [30, 40, 50],
            [40, 50, 60],
        ],
        dtype=np.float32,
    )
    result = average_color(pixels)
    assert result["rgb"] == (25, 35, 45)
    assert result["hex"] == "#19232D"
