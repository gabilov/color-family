# color-family

Give it a hex color, it tells you which basic color family a person would put it in
(red, orange, yellow, green, blue, purple, pink, brown, or neutral for white/grey/black).

```
$ python src/predict.py "#3b82f6" "#e11d48" "#f5f5dc"
██████  #3b82f6  →  blue (100%)     looks like: dodger blue, clear blue, lightish blue
██████  #e11d48  →  red (71%)       looks like: cherry, red pink, lipstick
██████  #f5f5dc  →  neutral (47%)   looks like: off white, pale, eggshell
```

I mostly wanted to test one thing: does it matter whether the model sees colors as RGB, HSV or CIELAB?
CIELAB is supposed to match human perception better, so I expected it to win clearly.

## Data

The [xkcd color survey](https://blog.xkcd.com/2010/05/03/color-survey-results/) list: 954 common color names
with typical RGB values (matplotlib includes 949 of them, so there's nothing to download).

I made labels from the names. The last word is usually the base color: "dark pastel green" → green,
"greenish blue" → blue. Names like "dust" or "teal" don't tell you anything, so they stay unlabelled.
That leaves 569 colors. There are only 2 "...white" and 2 "...black" names, so I merged those with grey into "neutral".

<img src="figures/lab_space.png" width="440">

## Results

kNN, k picked with 5-fold CV on the training split:

| space | k | test acc. | 10×5-fold CV |
|---|---|---|---|
| RGB | 1 | 0.807 | 0.870 ± 0.030 |
| HSV | 9 | 0.833 | 0.884 ± 0.027 |
| CIELAB | 15 | 0.851 | 0.886 ± 0.026 |

CIELAB is best, but only by ~1.6 points over RGB, which is less than the fold-to-fold spread.
So with ~570 colors the color space matters a lot less than I expected.

<img src="figures/confusion_matrix.png" width="400">

Green, pink and blue are easy. Brown and neutral are hardest (F1 0.67). Brown sits between orange, red and
grey, which is where people disagree anyway.

## Unlabelled colors

<img src="figures/unlabelled_predictions.png" width="700">

Most of these look right to me. Teal → green is debatable (people split on that one). Beige → green is
just wrong; there aren't many labelled pale colors to learn from.

## Notes on the code

- CIELAB conversion is done by hand in `colors.py` (sRGB → linear → XYZ D65 → Lab). There's a test that
  checks pure red against the reference values.
- In HSV, hue is a circle (0° and 360° are both red), so I store it as cos/sin of the angle.
- kNN uses distance weighting.

## Run

```bash
git clone https://github.com/gabilov/color-family.git
cd color-family
pip install -r requirements.txt
python src/train.py
python src/predict.py "#ff7f50"
pytest
```

Color names: Randall Munroe, xkcd color survey (2010), CC0.
