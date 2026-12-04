"""
plots.py

Runs all four models (same evaluation as model.py) and saves two bar charts
comparing them to the qualifying baseline: figures/rmse.png and figures/mae.png.

Run from the repo root: python src/plots.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model

FIGURE_DIR = "figures"

MODEL_COLOR = "#257de0"
BASELINE_COLOR = "#8a8a8a"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def bar_chart(table, metric, title, filename):
    # best model on top; the baseline stays gray so it reads as the reference
    table = table.sort_values(metric, ascending=False)
    names = list(table.index)
    values = table[metric].values
    colors = [BASELINE_COLOR if name == "Qualifying baseline" else MODEL_COLOR for name in names]

    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.barh(names, values, height=0.55, color=colors)

    # dashed line at the baseline value makes each model's gap easy to see
    baseline = table.loc["Qualifying baseline", metric]
    ax.axvline(baseline, color=BASELINE_COLOR, linestyle="--", linewidth=1, zorder=0)

    # values go inside the bar ends so the dashed line never crosses them
    for bar, value in zip(bars, values):
        ax.text(value - 0.06, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                ha="right", va="center", fontsize=9, color="white", fontweight="bold")

    ax.set_xlim(0, max(values) * 1.05)
    ax.set_xlabel(f"{metric} in finishing positions, averaged over {len(model.SEEDS)} random splits",
                  color=TEXT_SECONDARY)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.tick_params(axis="y", labelcolor=TEXT, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, filename), dpi=200)
    plt.close(fig)


def main():
    table = model.run(list(model.MODELS.values()))
    os.makedirs(FIGURE_DIR, exist_ok=True)

    bar_chart(table, "RMSE", "Test RMSE by model (lower is better)", "rmse.png")
    bar_chart(table, "MAE", "Test MAE by model (lower is better)", "mae.png")

    print(table.round(3).to_string())
    print(f"\nSaved {FIGURE_DIR}/rmse.png and {FIGURE_DIR}/mae.png")


if __name__ == "__main__":
    main()
