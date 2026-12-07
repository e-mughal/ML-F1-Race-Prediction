"""
plots.py

Runs the qualifying baseline and all four models (same evaluation and fixed seeds as model.py)
and saves the figures used in the report:

  figures/error_boxplot.png       signed error (predicted - actual) of every test prediction, one box per model
  figures/quali_correlation.png   qualifying position vs. actual finishing position (whole dataset)
  figures/baseline_vs_xgboost.png signed error vs. actual position, qualifying baseline next to the XGBoost ranker
  figures/test_predictions.csv    every test prediction, so the figures can be re-made or checked

Run from the repo root: python src/plots.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import model
from features import TARGET, load_data

FIGURE_DIR = "figures"
BASELINE = "Qualifying baseline"
MODEL_NAMES = ["Linear regression", "Decision tree", "Random forest", "XGBoost ranker"]

# one fixed color per model; the baseline is always gray
COLORS = {"Linear regression": "#257de0", "Decision tree": "#f47230",
          "Random forest": "#00b894", "XGBoost ranker": "#6a4ce2", BASELINE: "#8a8a8a"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def style(ax):
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, filename), dpi=200)
    plt.close(fig)


def error_boxplot(preds):
    # every single test prediction from all 5 splits (nothing averaged), one box per model
    errors = [preds[name] - preds[TARGET] for name in MODEL_NAMES]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    boxes = ax.boxplot(errors, widths=0.5, patch_artist=True, showmeans=True,
                       medianprops={"color": TEXT, "linewidth": 1.5},
                       meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": TEXT, "markersize": 5},
                       flierprops={"marker": "o", "markersize": 2, "alpha": 0.3, "markeredgecolor": TEXT_SECONDARY},
                       whiskerprops={"color": TEXT_SECONDARY}, capprops={"color": TEXT_SECONDARY})
    for box, name in zip(boxes["boxes"], MODEL_NAMES):
        box.set_facecolor(COLORS[name])
        box.set_alpha(0.75)
        box.set_edgecolor(TEXT_SECONDARY)

    # under each name: share of predictions too far forward / too far back
    labels = [f"{name}\n{(e < 0).mean():.0%} ahead, {(e > 0).mean():.0%} behind" for name, e in zip(MODEL_NAMES, errors)]

    ax.axhline(0, color=TEXT, linewidth=1, linestyle="--", zorder=0)
    ax.set_xticks(range(1, len(MODEL_NAMES) + 1), labels, color=TEXT, fontsize=8)
    ax.set_ylabel("Predicted - actual position\n(> 0: predicted too far back)", color=TEXT_SECONDARY)
    ax.set_title(f"Signed error of every test prediction ({len(preds):,} per model, {model.NUM_SPLITS} splits)",
                 loc="left", fontsize=10, color=TEXT)
    style(ax)
    ax.grid(axis="x", visible=False)
    save(fig, "error_boxplot.png")


def quali_correlation(df):
    # whole dataset: how well does the qualifying position alone predict the finish?
    start, finish = df["start"], df[TARGET]
    pearson = np.corrcoef(start, finish)[0, 1]
    spearman = start.rank().corr(finish.rank())

    # count how many drivers land on each (start, finish) pair and draw it as a heatmap
    counts = pd.crosstab(finish, start).reindex(index=range(1, 21), columns=range(1, 21), fill_value=0)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(counts.values, origin="lower", cmap="Blues", extent=(0.5, 20.5, 0.5, 20.5))
    ax.plot([0.5, 20.5], [0.5, 20.5], color=TEXT_SECONDARY, linestyle="--", linewidth=1)

    # average finishing position for each qualifying slot
    mean_finish = finish.groupby(start).mean().loc[1:20]
    ax.plot(mean_finish.index, mean_finish.values, color="#f47230", linewidth=2, marker="o", markersize=3,
            label="Average finish")
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Number of drivers", color=TEXT_SECONDARY)
    colorbar.outline.set_visible(False)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Qualifying position", color=TEXT_SECONDARY)
    ax.set_ylabel("Actual finishing position", color=TEXT_SECONDARY)
    ax.set_title(f"Qualifying vs. finish (Pearson r = {pearson:.2f}, Spearman = {spearman:.2f})",
                 loc="left", fontsize=9, color=TEXT)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "quali_correlation.png")
    return pearson, spearman


def baseline_vs_xgboost(preds):
    # signed error of every prediction against the actual position, baseline next to XGBoost
    rng = np.random.default_rng(0)  # small jitter so overlapping points stay visible
    names = [BASELINE, "XGBoost ranker"]
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2), sharey=True)
    for ax, name in zip(axes, names):
        error = preds[name] - preds[TARGET]
        x = preds[TARGET] + rng.uniform(-0.3, 0.3, len(preds))
        ax.scatter(x, error + rng.uniform(-0.3, 0.3, len(preds)), s=3, alpha=0.25,
                   color=COLORS[name], linewidths=0)
        # average error at each actual position
        mean_error = error.groupby(preds[TARGET]).mean().loc[1:20]
        ax.plot(mean_error.index, mean_error.values, color=TEXT, linewidth=1.5, label="Average error")
        ax.axhline(0, color=TEXT, linewidth=0.8, linestyle="--")
        ax.set_title(f"{name} (MAE {error.abs().mean():.2f})", loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Actual finishing position", color=TEXT_SECONDARY)
        ax.set_xticks([1, 5, 10, 15, 20])
        style(ax)
    axes[0].set_ylabel("Predicted - actual position", color=TEXT_SECONDARY)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    save(fig, "baseline_vs_xgboost.png")


def main():
    table, preds = model.run(list(model.MODELS.values()), return_predictions=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    preds.to_csv(os.path.join(FIGURE_DIR, "test_predictions.csv"), index=False)

    error_boxplot(preds)
    pearson, spearman = quali_correlation(load_data())
    baseline_vs_xgboost(preds)

    print(table.round(3).to_string())
    print(f"\nQualifying vs. finish: Pearson r = {pearson:.3f}, Spearman = {spearman:.3f}")
    print(f"Saved figures to {FIGURE_DIR}/")


if __name__ == "__main__":
    main()
