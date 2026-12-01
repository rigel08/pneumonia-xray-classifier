"""Draw the results figure at the top of the README from the recorded runs.

    python scripts/make_figure.py      # reads results/, writes results/headline.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1d", "#6b6a64", "#e4e3dd"
SEEDS = [42, 0, 1, 2, 3]
ABLATIONS = {"resnet18_size128": "128 px input", "efficientnet_b0": "EfficientNet-B0",
             "resnet18_noweight": "No class weighting", "resnet18_scratch": "No ImageNet pretraining"}


def main():
    runs = pd.read_csv(ROOT / "results/summary.csv").set_index("run")
    shortcut = [json.loads((ROOT / f"results/runs/resnet18_seed{s}/shortcut.json").read_text())["masking"]
                for s in SEEDS]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.05, 1]})

    # Left: test AUC, main setting (five seeds) against one-run ablations.
    rows = ["Main setting, 5 seeds"] + list(ABLATIONS.values())
    main_auc = runs.loc[[f"resnet18_seed{s}" for s in SEEDS], "test_auc"]
    left.axvspan(main_auc.min(), main_auc.max(), color=BLUE, alpha=0.10, lw=0)
    left.plot(main_auc, [0] * 5, "o", color=BLUE, ms=8, mec="white", mew=1)
    for y, run in enumerate(ABLATIONS, start=1):
        value = runs.loc[run, "test_auc"]
        left.plot(value, y, "o", color=BLUE, ms=8)
        left.annotate(f"{value:.3f}", (value, y), xytext=(0, 8), textcoords="offset points",
                      ha="center", fontsize=8.5, color=MUTED)
    left.annotate(f"mean {main_auc.mean():.3f}", (main_auc.mean(), 0), xytext=(0, 9),
                  textcoords="offset points", ha="center", fontsize=8.5, color=MUTED)
    left.set_yticks(range(len(rows)), rows)
    left.set_ylim(len(rows) - 0.5, -0.7)
    left.set_xlim(0.974, 0.997)
    left.set_xlabel("Test ROC-AUC (axis does not start at 0)")
    left.set_title("Scores look excellent ...", loc="left", fontsize=12, fontweight="bold")

    # Right: specificity with the image intact and with its border greyed out.
    x = range(len(SEEDS))
    for offset, key, color, label in [(-0.2, "base", BLUE, "full image"),
                                      (0.2, "border", ORANGE, "border greyed out")]:
        values = [m[key]["specificity"] for m in shortcut]
        right.bar([i + offset for i in x], values, width=0.36, color=color, label=label)
        for i, v in zip(x, values):
            right.text(i + offset, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    right.set_xticks(list(x), [f"seed {s}" for s in SEEDS])
    right.set_ylim(0, 1.18)
    right.set_yticks([0, 0.5, 1])
    right.set_ylabel("Specificity (healthy images cleared)")
    right.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    right.set_title("... until the image border is hidden", loc="left", fontsize=12, fontweight="bold")

    for ax, axis in [(left, "x"), (right, "y")]:
        ax.grid(axis=axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=3)
    fig.savefig(ROOT / "results/headline.png", dpi=160, facecolor="white")
    print("Saved results/headline.png")


if __name__ == "__main__":
    main()
