import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colors import build_model, family_from_name, features, hex_to_rgb, lab_space, labelled, load_colors  # noqa: E402


def test_hex_to_rgb():
    assert hex_to_rgb("#ff8000") == (255, 128, 0)
    with pytest.raises(ValueError):
        hex_to_rgb("#fff")


@pytest.mark.parametrize(
    "name, family",
    [("dark pastel green", "green"), ("greenish blue", "blue"), ("blue-gray", "neutral"), ("off white", "neutral"), ("dust", None)],
)
def test_family_from_name(name, family):
    assert family_from_name(name) == family


def test_lab_matches_reference_values():
    # sRGB red is L*=53.2, a*=80.1, b*=67.2 (scaled by 1/100 here)
    np.testing.assert_allclose(lab_space(np.array([[255, 0, 0]]))[0], [0.532, 0.801, 0.672], atol=0.002)
    np.testing.assert_allclose(lab_space(np.array([[255, 255, 255]]))[0], [1, 0, 0], atol=0.002)


def test_dataset():
    df = load_colors()
    assert len(df) == 949
    assert len(labelled(df)) == 569


def test_model_gets_pure_colors_right():
    data = labelled(load_colors())
    model = build_model("CIELAB", 15).fit(features(data), data["family"])
    pure = np.array([[230, 20, 20], [20, 60, 230], [30, 180, 40], [250, 230, 20], [128, 128, 128]])
    assert list(model.predict(pure)) == ["red", "blue", "green", "yellow", "neutral"]
