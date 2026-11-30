# color-family

**What color is this, really?** A beginner machine learning project that sorts any color into the family
people would name it: red, orange, yellow, green, blue, purple, pink, brown or neutral.
It also tests whether the way you describe a color to a model (RGB, HSV or CIELAB) changes the answer.

```text
$ python src/predict.py "#3b82f6" "#e11d48" "#f5f5dc"
██████  #3b82f6  →  blue (100%)     looks like: dodger blue, clear blue, lightish blue
██████  #e11d48  →  red (71%)       looks like: cherry, red pink, lipstick
██████  #f5f5dc  →  neutral (47%)   looks like: off white, pale, eggshell
```

Built with scikit-learn (k-nearest neighbours) and numpy. Walkthrough: [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb).

## Why

Designers name colors all the time: in design tokens, accessibility labels, alt text and search filters
("show me blue shirts"). Doing it automatically needs a model that groups colors the way **people** do,
not the way screens store them.

## Data

The [xkcd color survey](https://blog.xkcd.com/2010/05/03/color-survey-results/) collected over five million
color names across about 222,500 sessions. Its result is a list of 954 common color names with their typical
RGB value. matplotlib ships 949 of them, so nothing needs downloading.

**Labels from names:** in English the last word is the base color:
- *dark pastel green* → green
- *greenish blue* → blue
- *dust*, *teal* → no label (the name doesn't say)

That gives **569 labelled colors**. White (2) and black (2) are too rare to learn alone, so they join grey as **neutral**.

<img src="figures/lab_space.png" width="460">

## Results

Same model (k-nearest neighbours), three ways to describe a color. k chosen by cross-validation on the training set.

| Color space | k | Test accuracy | 10×5-fold CV accuracy |
|---|---|---|---|
| RGB | 1 | 0.807 | 0.870 ± 0.030 |
| HSV | 9 | 0.833 | 0.884 ± 0.027 |
| **CIELAB** | 15 | **0.851** | **0.886 ± 0.026** |

**What this shows:** CIELAB, the space designed around human vision, scores best. But the gap
(about 1.6 points over RGB) is smaller than the variation between folds. With only ~570 colors, the
choice of color space matters **less than I expected**.

<img src="figures/confusion_matrix.png" width="420">

- Easiest: **green** (F1 0.93), **pink** (0.91), **blue** (0.87).
- Hardest: **brown** (0.67) and **neutral** (0.67). Brown sits between orange, red and grey, where people disagree too.

## Colors the model never saw labelled

<img src="figures/unlabelled_predictions.png" width="720">

Most answers match what a person would say. Two are debatable:
- **teal → green:** people genuinely split between blue and green.
- **beige → green:** a real mistake. There are few labelled pale colors to learn from.

## How it works

1. **Load** the 949 xkcd colors (`src/colors.py`).
2. **Label** each color by the last word of its name.
3. **Convert** RGB to the chosen space. CIELAB conversion is written by hand: sRGB → linear RGB → XYZ (D65) → L\*a\*b\*.
   HSV hue is stored as cos/sin, so 0° and 360° (both red) end up next to each other.
4. **Classify** with k-nearest neighbours: a color takes the family of its closest known colors, weighted by distance.
5. **Evaluate** on a stratified 20% test set plus 10×5-fold cross-validation.

## Run it

```bash
git clone https://github.com/gabilov/color-family.git
cd color-family
pip install -r requirements.txt
python src/train.py                  # compares spaces, saves model + figures
python src/predict.py "#ff7f50"      # classify any hex color
pytest                               # 9 tests
```

## Files

```
src/colors.py        data loading, labels, RGB/HSV/CIELAB conversion, model
src/train.py         comparison, figures, final model
src/predict.py       command line: hex → family + closest color names
notebooks/           walkthrough with charts
tests/               conversion and model checks
```

## Credits

Color names: Randall Munroe, xkcd color survey (2010), [CC0](https://xkcd.com/color/rgb/), via matplotlib.

Code: MIT © Kanan Gabilov
