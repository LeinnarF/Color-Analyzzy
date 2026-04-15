"""Figure and image rendering for color analysis outputs."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from .colorspace import hsv_to_rgb, rgb_to_hex

DEFAULT_SWATCH_WIDTH = 80
DEFAULT_SWATCH_HEIGHT = 60
DEFAULT_BLOCK_WIDTH = 800
DEFAULT_BLOCK_HEIGHT = 80
DEFAULT_AVERAGE_SIZE = 120
DEFAULT_FIGURE_SIZE = (10.0, 3.5)
LABEL_LINES = 2
LINE_PADDING = 4
TEXT_VERTICAL_PADDING = 6
RGB_CHANNELS = 3
LUMINANCE_THRESHOLD = 128
LUMINANCE_RED_WEIGHT = 0.299
LUMINANCE_GREEN_WEIGHT = 0.587
LUMINANCE_BLUE_WEIGHT = 0.114
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
HUE_MAX_DEGREES = 360.0


def _validate_size(name: str, value: int) -> int:
    """Validate a positive integer image dimension."""

    if not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return normalized


def _normalize_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Validate and normalize RGB tuple values."""

    if not isinstance(rgb, tuple) or len(rgb) != RGB_CHANNELS:
        raise TypeError("palette color rgb value must be a 3-channel tuple")
    normalized = tuple(int(channel) for channel in rgb)
    if any(channel < 0 or channel > 255 for channel in normalized):
        raise ValueError("rgb channels must be in the range 0-255")
    return normalized


def _validate_palette(palette: list[dict]) -> list[dict]:
    """Validate palette entries and normalize required fields."""

    if not isinstance(palette, list):
        raise TypeError("palette must be a list of dict entries")
    if not palette:
        raise ValueError("palette must contain at least one color")

    normalized_entries = []
    for entry in palette:
        if not isinstance(entry, dict):
            raise TypeError("palette entries must be dictionaries")
        if "rgb" not in entry or "share" not in entry:
            raise ValueError("palette entries must include 'rgb' and 'share'")
        rgb = _normalize_rgb(entry["rgb"])
        share = float(entry["share"])
        if share < 0.0 or share > 1.0:
            raise ValueError("palette entry share must be in the range [0, 1]")
        hex_value = entry.get("hex", rgb_to_hex(rgb))
        normalized_entries.append({"rgb": rgb, "share": share, "hex": hex_value})
    return normalized_entries


def _luminance(rgb: tuple[int, int, int]) -> float:
    """Compute perceived luminance for text-contrast decisions."""

    red, green, blue = rgb
    return (
        LUMINANCE_RED_WEIGHT * red
        + LUMINANCE_GREEN_WEIGHT * green
        + LUMINANCE_BLUE_WEIGHT * blue
    )


def _text_color_for(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Choose black or white text for readability on the given color."""

    return BLACK if _luminance(rgb) > LUMINANCE_THRESHOLD else WHITE


def palette_swatches(
    palette: list[dict],
    swatch_width: int = DEFAULT_SWATCH_WIDTH,
    swatch_height: int = DEFAULT_SWATCH_HEIGHT,
) -> Image.Image:
    """
    Render a horizontal strip of color swatches with labels.

    Args:
        palette: Palette entries with rgb/hex/share values.
        swatch_width: Width of each swatch.
        swatch_height: Height of the color portion of each swatch.

    Returns:
        RGB Pillow image with swatches and labels.
    """

    entries = _validate_palette(palette)
    width = _validate_size("swatch_width", swatch_width)
    height = _validate_size("swatch_height", swatch_height)

    font = ImageFont.load_default()
    sample_bbox = font.getbbox("Ag")
    line_height = sample_bbox[3] - sample_bbox[1]
    label_height = (
        LABEL_LINES * line_height + (LABEL_LINES - 1) * LINE_PADDING
    ) + (2 * TEXT_VERTICAL_PADDING)

    total_width = width * len(entries)
    total_height = height + label_height
    image = Image.new("RGB", (total_width, total_height), BLACK)
    draw = ImageDraw.Draw(image)

    for index, entry in enumerate(entries):
        rgb = entry["rgb"]
        text_color = _text_color_for(rgb)
        x0 = index * width
        x1 = x0 + width
        draw.rectangle([x0, 0, x1 - 1, height - 1], fill=rgb)
        draw.rectangle([x0, height, x1 - 1, total_height - 1], fill=rgb)

        hex_text = entry["hex"]
        share_text = f"{entry['share'] * 100:.1f}%"
        hex_bbox = draw.textbbox((0, 0), hex_text, font=font)
        share_bbox = draw.textbbox((0, 0), share_text, font=font)
        hex_width = hex_bbox[2] - hex_bbox[0]
        share_width = share_bbox[2] - share_bbox[0]
        hex_x = x0 + max(0, (width - hex_width) // 2)
        share_x = x0 + max(0, (width - share_width) // 2)
        hex_y = height + TEXT_VERTICAL_PADDING
        share_y = hex_y + line_height + LINE_PADDING
        draw.text((hex_x, hex_y), hex_text, fill=text_color, font=font)
        draw.text((share_x, share_y), share_text, fill=text_color, font=font)

    return image.convert("RGB")


def color_blocks(
    palette: list[dict],
    width: int = DEFAULT_BLOCK_WIDTH,
    height: int = DEFAULT_BLOCK_HEIGHT,
) -> Image.Image:
    """
    Render a horizontal bar divided into blocks proportional to color shares.

    Args:
        palette: Palette entries with rgb/share values.
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        RGB Pillow image containing proportional color blocks.
    """

    entries = _validate_palette(palette)
    output_width = _validate_size("width", width)
    output_height = _validate_size("height", height)

    image = Image.new("RGB", (output_width, output_height), BLACK)
    draw = ImageDraw.Draw(image)
    x_cursor = 0
    for index, entry in enumerate(entries):
        block_width = (
            int(entry["share"] * output_width)
            if index < len(entries) - 1
            else output_width - x_cursor
        )
        if block_width <= 0:
            continue
        draw.rectangle(
            [x_cursor, 0, x_cursor + block_width - 1, output_height - 1],
            fill=entry["rgb"],
        )
        x_cursor += block_width
    if x_cursor < output_width:
        draw.rectangle(
            [x_cursor, 0, output_width - 1, output_height - 1],
            fill=entries[-1]["rgb"],
        )
    return image.convert("RGB")


def hue_histogram_figure(
    histogram: dict,
    figsize: tuple[float, float] = DEFAULT_FIGURE_SIZE,
) -> Figure:
    """
    Render a hue distribution bar chart.

    Args:
        histogram: Histogram dict with at least counts and bin_centers arrays.
        figsize: Matplotlib figure size in inches.

    Returns:
        Matplotlib Figure object.
    """

    if not isinstance(histogram, dict):
        raise TypeError("histogram must be a dictionary")
    if "counts" not in histogram or "bin_centers" not in histogram:
        raise ValueError("histogram must include 'counts' and 'bin_centers'")

    counts = np.asarray(histogram["counts"], dtype=np.float64)
    centers = np.asarray(histogram["bin_centers"], dtype=np.float64)
    if counts.ndim != 1 or centers.ndim != 1:
        raise ValueError("histogram arrays must be one-dimensional")
    if counts.size == 0 or centers.size == 0 or counts.size != centers.size:
        raise ValueError("histogram counts and bin_centers must have equal non-zero size")
    if (
        not isinstance(figsize, tuple)
        or len(figsize) != 2
        or any(float(v) <= 0 for v in figsize)
    ):
        raise ValueError("figsize must be a tuple of two positive numbers")

    bar_colors = [
        tuple(channel / 255 for channel in hsv_to_rgb((float(hue), 1.0, 1.0)))
        for hue in centers
    ]
    bar_width = (
        float(np.diff(centers).mean()) if centers.size > 1 else HUE_MAX_DEGREES / 36
    )

    figure, axis = plt.subplots(figsize=(float(figsize[0]), float(figsize[1])))
    axis.bar(
        centers,
        counts,
        width=bar_width,
        align="center",
        color=bar_colors,
        edgecolor="black",
        linewidth=0.2,
    )
    axis.set_xlim(0, HUE_MAX_DEGREES)
    axis.set_xlabel("Hue (degrees)")
    axis.set_ylabel("Pixel count")
    axis.set_title("Hue distribution")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure


def average_swatch(color: dict, size: int = DEFAULT_AVERAGE_SIZE) -> Image.Image:
    """
    Render a square swatch of one color with centered hex code text.

    Args:
        color: Dict containing at least an RGB tuple and optional hex string.
        size: Square output size in pixels.

    Returns:
        RGB Pillow image.
    """

    if not isinstance(color, dict):
        raise TypeError("color must be a dictionary")
    if "rgb" not in color:
        raise ValueError("color must include an 'rgb' value")

    dimension = _validate_size("size", size)
    rgb = _normalize_rgb(color["rgb"])
    hex_value = color.get("hex", rgb_to_hex(rgb))

    image = Image.new("RGB", (dimension, dimension), rgb)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    text_color = _text_color_for(rgb)

    bbox = draw.textbbox((0, 0), hex_value, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (dimension - text_width) // 2
    y = (dimension - text_height) // 2
    draw.text((x, y), hex_value, fill=text_color, font=font)
    return image.convert("RGB")
