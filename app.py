"""Streamlit application for ColorAnyzer."""

from __future__ import annotations

import io

import streamlit as st

from core.analysis import brightness_stats, hue_histogram, saturation_stats
from core.average import average_color
from core.colorspace import rgb_to_hex
from core.palette import extract_palette
from core.recommend import get_recommendations
from core.utils import get_pixels, load_image
from core.visualize import (
    average_swatch,
    color_blocks,
    hue_histogram_figure,
    palette_swatches,
)

APP_TITLE = "ColorAnyzer"
APP_SUBTITLE = "Analyze and visualize color usage in images"
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp"]
DEFAULT_N_COLORS = 6
MIN_N_COLORS = 1
MAX_N_COLORS = 16
SAMPLE_SIZE_OPTIONS = [100, 200, 400]
DEFAULT_SAMPLE_INDEX = 1
DEFAULT_HUE_BINS = 36
RECOMMENDATION_SWATCH_SIZE = 100
AVERAGE_SWATCH_SIZE = 120


@st.cache_data(show_spinner=False)
def analyze_image(
    image_bytes: bytes,
    filename: str,
    n_colors: int,
    use_lab: bool,
    sample_size: int,
) -> dict:
    """
    Load an image and compute all expensive analysis outputs.

    Args:
        image_bytes: Raw uploaded image bytes.
        filename: Uploaded filename used as part of cache key.
        n_colors: Number of dominant colors to extract.
        use_lab: Whether to cluster in LAB color space.
        sample_size: Downsample size before analysis.

    Returns:
        Computed image analysis payload.
    """

    if not isinstance(image_bytes, bytes) or len(image_bytes) == 0:
        raise ValueError("Uploaded file is empty or invalid")
    if not isinstance(filename, str) or not filename:
        raise ValueError("Uploaded filename is required")

    image = load_image(io.BytesIO(image_bytes))
    pixels = get_pixels(image, sample_size=sample_size)
    palette = extract_palette(pixels, n_colors=n_colors, use_lab=use_lab)
    avg_color = average_color(pixels)
    histogram = hue_histogram(pixels, bins=DEFAULT_HUE_BINS)
    saturation = saturation_stats(pixels)
    brightness = brightness_stats(pixels)
    recommendations = get_recommendations(palette[0]["rgb"])
    return {
        "palette": palette,
        "average": avg_color,
        "histogram": histogram,
        "saturation_stats": saturation,
        "brightness_stats": brightness,
        "recommendations": recommendations,
    }


def _render_recommendation_grid(recommendations: dict) -> None:
    """Render recommendation swatches for the dominant color."""

    groups = [
        ("Complementary", [recommendations["complementary"]]),
        ("Analogous", recommendations["analogous"]),
        ("Triadic", recommendations["triadic"]),
        ("Split complementary", recommendations["split_complementary"]),
    ]
    columns = st.columns(len(groups))
    for column, (title, colors) in zip(columns, groups):
        with column:
            st.markdown(f"**{title}**")
            for rgb in colors:
                color = {"rgb": rgb, "hex": rgb_to_hex(rgb)}
                st.image(
                    average_swatch(color, size=RECOMMENDATION_SWATCH_SIZE),
                    width=RECOMMENDATION_SWATCH_SIZE,
                )
                st.caption(color["hex"])


def main() -> None:
    """Run the Streamlit app."""

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    with st.sidebar:
        st.header("Controls")
        uploaded_file = st.file_uploader("Upload image", type=UPLOAD_TYPES)
        st.caption("Pick a JPG, PNG, or WEBP image to analyze.")

        n_colors = st.slider(
            "Dominant colors",
            min_value=MIN_N_COLORS,
            max_value=MAX_N_COLORS,
            value=DEFAULT_N_COLORS,
        )
        st.caption("Set how many dominant palette colors to extract.")

        use_lab = st.checkbox("Use LAB space", value=False)
        st.caption("Enable perceptual clustering by converting RGB pixels to LAB.")

        sample_size = st.selectbox(
            "Sample size",
            options=SAMPLE_SIZE_OPTIONS,
            index=DEFAULT_SAMPLE_INDEX,
        )
        st.caption("Increase sample size for more detail at a higher compute cost.")

    if uploaded_file is None:
        st.info("Upload an image from the sidebar to start analysis.")
        return

    try:
        image_bytes = uploaded_file.getvalue()
        uploaded_image = load_image(io.BytesIO(image_bytes))

        st.subheader("Uploaded image")
        st.image(uploaded_image, use_container_width=True)

        with st.spinner("Analyzing image..."):
            results = analyze_image(
                image_bytes=image_bytes,
                filename=uploaded_file.name,
                n_colors=n_colors,
                use_lab=use_lab,
                sample_size=sample_size,
            )

        st.subheader("Dominant palette")
        st.image(palette_swatches(results["palette"]))
        for entry in results["palette"]:
            st.caption(f"{entry['hex']} — {entry['share'] * 100:.1f}%")

        st.subheader("Color blocks")
        st.image(color_blocks(results["palette"]), use_container_width=True)

        st.subheader("Average color")
        st.image(
            average_swatch(results["average"], size=AVERAGE_SWATCH_SIZE),
            width=AVERAGE_SWATCH_SIZE,
        )
        st.caption(results["average"]["hex"])

        st.subheader("Hue distribution")
        st.pyplot(hue_histogram_figure(results["histogram"]), clear_figure=True)

        st.subheader("Color recommendations")
        _render_recommendation_grid(results["recommendations"])

    except Exception as exc:
        st.error(f"Analysis failed: {exc}")


if __name__ == "__main__":
    main()
