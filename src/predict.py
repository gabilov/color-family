"""Name the color family of any hex code.

    python src/predict.py "#3b82f6" "#e11d48" "#a3a380"
"""

import sys
from pathlib import Path

import joblib
import numpy as np

from colors import build_model, features, hex_to_rgb, labelled, lab_space, load_colors

MODEL_PATH = Path(__file__).resolve().parents[1] / "model.joblib"


def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    data = labelled(load_colors())
    return build_model("CIELAB", 15).fit(features(data), data["family"])


def closest_names(rgb, n=3):
    """The n named xkcd colors that look most similar (smallest CIELAB distance)."""
    colors = load_colors()
    dist = np.linalg.norm(lab_space(features(colors)) - lab_space(np.array([rgb])), axis=1)
    return colors.iloc[np.argsort(dist)[:n]]["name"].tolist()


def describe(hex_code: str, model) -> str:
    rgb = hex_to_rgb(hex_code)
    proba = model.predict_proba(np.array([rgb]))[0]
    best = int(np.argmax(proba))
    swatch = f"\033[48;2;{rgb[0]};{rgb[1]};{rgb[2]}m      \033[0m"
    return (f"{swatch}  {hex_code}  →  {model.classes_[best]} ({proba[best]:.0%})"
            f"   looks like: {', '.join(closest_names(rgb))}")


def main(argv):
    if not argv:
        print(__doc__)
        return
    model = load_model()
    for code in argv:
        print(describe(code, model))


if __name__ == "__main__":
    main(sys.argv[1:])
