"""Compare RGB, HSV and CIELAB, save results and figures, save the final model.

    python src/train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score, train_test_split

from colors import FAMILIES, SPACES, build_model, features, labelled, lab_space, load_colors

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SEED = 42


def main():
    FIG.mkdir(exist_ok=True)
    all_colors = load_colors()
    data = labelled(all_colors)
    X, y = features(data), data["family"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    # 1. For each color space: pick k on the training set, then score once on the test set.
    results, best = {}, {}
    repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    for space in SPACES:
        search = GridSearchCV(build_model(space), {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 15]}, cv=5)
        search.fit(X_train, y_train)
        k = search.best_params_["kneighborsclassifier__n_neighbors"]
        cv = cross_val_score(build_model(space, k), X, y, cv=repeated)
        results[space] = {
            "k": k,
            "test_accuracy": accuracy_score(y_test, search.predict(X_test)),
            "cv_accuracy_mean": cv.mean(),
            "cv_accuracy_std": cv.std(),
        }
        best[space] = search.best_estimator_

    table = pd.DataFrame(results).T
    print("\nColor space comparison (569 labelled colors)\n")
    print(table.round(3).to_string())

    # 2. Details for the CIELAB model
    lab = best["CIELAB"]
    print("\nCIELAB model, test set\n")
    print(classification_report(y_test, lab.predict(X_test), zero_division=0))

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ConfusionMatrixDisplay.from_estimator(
        lab, X_test, y_test, labels=FAMILIES, cmap="Blues", colorbar=False, ax=ax, xticks_rotation=45
    )
    ax.set_title("CIELAB + kNN — test set")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Where the families sit in CIELAB (a* = green..red, b* = blue..yellow)
    pts = lab_space(X)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(pts[:, 1] * 100, pts[:, 2] * 100, c=data["hex"], s=28, edgecolors="none")
    for fam in FAMILIES:
        m = (data["family"] == fam).to_numpy()
        cx, cy = np.median(pts[m, 1]) * 100, np.median(pts[m, 2]) * 100
        ax.annotate(fam, (cx, cy), ha="center", fontsize=9, weight="bold",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.8, "lw": 0})
    ax.set_xlabel("a*  (green ← → red)")
    ax.set_ylabel("b*  (blue ← → yellow)")
    ax.set_title("569 named colors in CIELAB space")
    ax.axhline(0, c="#ddd", lw=0.8, zorder=0)
    ax.axvline(0, c="#ddd", lw=0.8, zorder=0)
    fig.tight_layout()
    fig.savefig(FIG / "lab_space.png", dpi=150)
    plt.close(fig)

    # 4. Final model on all labelled data; use it on colors whose names give no family
    final = build_model("CIELAB", results["CIELAB"]["k"]).fit(X, y)
    joblib.dump(final, ROOT / "model.joblib")
    examples = ["teal", "lavender", "turquoise", "maroon", "beige", "lilac", "khaki",
                "salmon", "mustard", "navy", "cinnamon", "mauve"]
    unl = all_colors[all_colors["name"].isin(examples)].set_index("name").loc[examples]
    unl["predicted"] = final.predict(features(unl))
    print("\nColors whose names don't say their family:\n")
    print(unl[["hex", "predicted"]].to_string())

    fig, axes = plt.subplots(2, 6, figsize=(10, 3.6))
    for ax, (name, row) in zip(axes.flat, unl.iterrows(), strict=True):
        ax.add_patch(plt.Rectangle((0, 0.3), 1, 0.7, color=row["hex"]))
        ax.text(0.5, 0.15, f"{name}\n→ {row['predicted']}", ha="center", va="center", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    fig.suptitle("Predictions for colors the model never saw labelled", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "unlabelled_predictions.png", dpi=150)
    plt.close(fig)

    out = {"comparison": table.to_dict(orient="index"),
           "unlabelled_examples": unl["predicted"].to_dict()}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nSaved model.joblib, results.json and figures/")


if __name__ == "__main__":
    main()
