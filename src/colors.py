"""Color data, color-space conversions and the classifier.

Data: the xkcd color survey (Randall Munroe, 2010). Its final list has 954
common color names, each with a typical RGB value; matplotlib ships 949 of them,
so no download is needed.
"""

import colorsys

import numpy as np
import pandas as pd
from matplotlib._color_data import XKCD_COLORS
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

FAMILIES = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "neutral"]
# Only 2 xkcd names end in "white" and 2 in "black", too few to learn alone,
# so white, grey and black share one "neutral" family.
NEUTRAL_WORDS = {"grey", "gray", "white", "black"}


# ------------------------------------------------------------------ data
def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    h = hex_code.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected a 6-digit hex color like #3b82f6, got {hex_code!r}")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def family_from_name(name: str) -> str | None:
    """In English the last word of a color name is its base color:
    'dark pastel green' -> green, 'blue-gray' -> neutral, 'dust' -> None."""
    last = name.replace("-", " ").replace("/", " ").split()[-1]
    if last in NEUTRAL_WORDS:
        return "neutral"
    return last if last in FAMILIES else None


def load_colors() -> pd.DataFrame:
    """All 949 xkcd colors with RGB values and a family label (None if unclear)."""
    rows = []
    for key, hex_code in XKCD_COLORS.items():
        name = key.removeprefix("xkcd:")
        r, g, b = hex_to_rgb(hex_code)
        rows.append({"name": name, "hex": hex_code, "r": r, "g": g, "b": b, "family": family_from_name(name)})
    return pd.DataFrame(rows)


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["family"].notna()].reset_index(drop=True)


# ------------------------------------------------------------------ color spaces
def rgb_space(rgb: np.ndarray) -> np.ndarray:
    """Raw RGB scaled to 0-1."""
    return np.asarray(rgb, dtype=float) / 255.0


def hsv_space(rgb: np.ndarray) -> np.ndarray:
    """Hue is an angle (0 and 360 are both red), so it's stored as cos/sin."""
    out = []
    for r, g, b in rgb_space(rgb):
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        angle = 2 * np.pi * h
        out.append([s * np.cos(angle), s * np.sin(angle), v])
    return np.array(out)


def lab_space(rgb: np.ndarray) -> np.ndarray:
    """CIELAB: built so that equal distances look like equal differences to people.

    sRGB -> linear RGB -> XYZ (D65) -> L*a*b*, scaled to roughly 0-1.
    """
    c = rgb_space(rgb)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.c_[L / 100, a / 100, b / 100]


SPACES = {"RGB": rgb_space, "HSV": hsv_space, "CIELAB": lab_space}


# ------------------------------------------------------------------ model
def build_model(space: str = "CIELAB", k: int = 5) -> object:
    """k-nearest neighbours: a color gets the family most common among its k closest known colors."""
    return make_pipeline(
        FunctionTransformer(SPACES[space]),
        KNeighborsClassifier(n_neighbors=k, weights="distance"),
    )


def features(df: pd.DataFrame) -> np.ndarray:
    return df[["r", "g", "b"]].to_numpy()
