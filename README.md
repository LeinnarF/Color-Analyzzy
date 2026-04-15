# ColorAnyzer

ColorAnyzer is a Python + Streamlit app for analyzing image color composition.
It extracts dominant palettes, computes average color, visualizes hue distribution,
and generates color-theory recommendations.

## Features

- Dominant color extraction with KMeans
- Palette swatches and proportional color blocks
- Average color preview
- Hue histogram visualization
- Complementary, analogous, triadic, and split-complementary suggestions

## Project Structure

```text
ColorAnyzer/
├── app.py
├── requirements.txt
├── core/
│   ├── __init__.py
│   ├── analysis.py
│   ├── average.py
│   ├── colorspace.py
│   ├── palette.py
│   ├── recommend.py
│   ├── utils.py
│   └── visualize.py
└── tests/
```

## Requirements

- Python 3.11+

Install dependencies from `requirements.txt`.

## How to Run

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`) and upload an image.

## Run Tests

```bash
pytest -q
```
