"""
model.py

Basic linear regression model (PyTorch) that predicts each driver's
finishing position from pre-race features.

The model outputs a raw score for every driver. Within each race the
drivers are then sorted by that score to get predicted positions 1, 2, 3, ...

Uses the dataset made by data_gen.py (data/f1_dataset.csv).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CSV_PATH = "data/f1_dataset.csv"

RACE_COLUMN = "race_id"
DRIVER_COLUMN = "driver"
TARGET_COLUMN = "race_position"

NUMERIC_FEATURES = [
    "grid_position",
    "quali_position",
    "quali_gap_to_pole_pct",
    "is_pit_lane_start",

    # Practice
    "fp1_rank",
    "fp1_gap_to_fastest",
    "fp1_laps",
    "fp2_rank",
    "fp2_gap_to_fastest",
    "fp2_laps",
    "fp3_rank",
    "fp3_gap_to_fastest",
    "fp3_laps",

    # Driver
    "driver_age",
    "driver_races_before",
    "driver_avg_finish_last5",
    "driver_avg_grid_last5",
    "driver_avg_points_last5",
    "driver_dnf_rate_last5",
    "driver_prev_finish_at_circuit",
    "driver_points_before",
    "driver_standing_before",

    # Team
    "team_points_before",
    "team_standing_before",

    # Non-linear
    "log_grid_position",
    "quali_rain_x_grid",
    "grid_penalty",
]

CATEGORICAL_FEATURES = ["circuit_id"]

LEARNING_RATE = 0.01
EPOCHS = 1000

# L2 regularization, picked using the validation set
WEIGHT_DECAY = 0.3

# Experiments / plots
FIGURE_DIR = "figures"
SEEDS = [0, 1, 2, 3, 4]
WEIGHT_DECAYS = [0, 0.001, 0.01, 0.1, 0.3, 1.0, 3.0]
NON_LINEAR_FEATURES = ["log_grid_position", "quali_rain_x_grid", "grid_penalty"]
MIN_DRIVER_RACES = 15

MODEL_COLOR = "#2a78d6"
BASELINE_COLOR = "#9a9893"
OTHER_COLOR = "#eb6834"
TEXT_COLOR = "#52514e"


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=[TARGET_COLUMN])

    df[RACE_COLUMN] = df["year"].astype(str) + "-" + df["round"].astype(str)

    # Grid places matter more at the front than at the back
    df["log_grid_position"] = np.log(df["grid_position"])

    # A wet qualifying session mixes up the grid, so grid position may mean less
    df["quali_rain_x_grid"] = df["quali_weather_rainfall"] * df["grid_position"]

    # Starting well behind your qualifying spot (e.g. a grid penalty) usually means gaining places
    df["grid_penalty"] = (df["grid_position"] - df["quali_position"] > 2).astype(float)

    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)

    df = pd.get_dummies(
        df,
        columns=CATEGORICAL_FEATURES,
        dtype=float
    )

    feature_columns = NUMERIC_FEATURES + [
        c
        for c in df.columns
        if any(
            c.startswith(cat + "_")
            for cat in CATEGORICAL_FEATURES
        )
    ]

    return df, feature_columns


def split_by_race(df, seed=0):
    """
    Randomly split races into train (70%), val (10%), and test (20%).

    We split by race instead of by row so every driver in a race ends up in
    the same set, which lets us rank them against each other.
    """

    races = df[RACE_COLUMN].unique()

    rng = np.random.default_rng(seed)
    rng.shuffle(races)

    n_train = int(0.7 * len(races))
    n_val = int(0.1 * len(races))

    train_races = races[:n_train]
    val_races = races[n_train:n_train + n_val]
    test_races = races[n_train + n_val:]

    train = df[df[RACE_COLUMN].isin(train_races)]
    val = df[df[RACE_COLUMN].isin(val_races)]
    test = df[df[RACE_COLUMN].isin(test_races)]

    return train, val, test


def to_tensors(df, feature_columns, mean, std):
    X = df[feature_columns].fillna(mean)

    X = (X - mean) / std

    X = torch.tensor(
        X.values,
        dtype=torch.float32
    )

    y = torch.tensor(
        df[TARGET_COLUMN].values,
        dtype=torch.float32
    ).unsqueeze(1)

    return X, y


def train_model(X_train, y_train, X_val, y_val, weight_decay=WEIGHT_DECAY, verbose=True):
    """
    Train with SGD. Returns the model and the train/val loss at every epoch.
    """

    model = nn.Linear(
        X_train.shape[1],
        1
    )

    loss_fn = nn.MSELoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=weight_decay
    )

    history = []

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        loss = loss_fn(
            model(X_train),
            y_train
        )

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            val_loss = loss_fn(
                model(X_val),
                y_val
            )

        history.append((loss.item(), val_loss.item()))

        if verbose and (epoch % 100 == 0 or epoch == EPOCHS - 1):
            print(
                f"epoch {epoch:4d} | "
                f"train loss {loss.item():.3f} | "
                f"val loss {val_loss.item():.3f}"
            )

    return model, history


def predict_positions(model, X, df):
    """
    Turn the model's raw scores into finishing positions within each race.
    """

    with torch.no_grad():
        scores = model(X).squeeze(1).numpy()

    results = df[
        [
            RACE_COLUMN,
            DRIVER_COLUMN,
            TARGET_COLUMN,
            "quali_position"
        ]
    ].copy()

    results["score"] = scores

    # Lowest score = predicted winner.
    results["predicted_position"] = (
        results
        .groupby(RACE_COLUMN)["score"]
        .rank(method="first")
    )

    results["baseline_position"] = (
        results
        .groupby(RACE_COLUMN)["quali_position"]
        .rank(
            method="first",
            na_option="bottom"
        )
    )

    return results


def rmse(predicted, actual):
    return np.sqrt(
        np.mean(
            (predicted - actual) ** 2
        )
    )


def mae(predicted, actual):
    return np.mean(
        np.abs(
            predicted - actual
        )
    )


def evaluate(results, name):
    model_rmse = rmse(
        results["predicted_position"],
        results[TARGET_COLUMN]
    )

    baseline_rmse = rmse(
        results["baseline_position"],
        results[TARGET_COLUMN]
    )

    print(
        f"\n{name} global RMSE: "
        f"{model_rmse:.3f} "
        f"(qualifying baseline: {baseline_rmse:.3f})"
    )

    model_mae = mae(
        results["predicted_position"],
        results[TARGET_COLUMN]
    )

    baseline_mae = mae(
        results["baseline_position"],
        results[TARGET_COLUMN]
    )

    print(
        f"{name} global MAE: "
        f"{model_mae:.3f} "
        f"(qualifying baseline: {baseline_mae:.3f})"
    )

    squared_error = (
        results["predicted_position"]
        - results[TARGET_COLUMN]
    ) ** 2

    driver_rmse = np.sqrt(
        squared_error
        .groupby(results[DRIVER_COLUMN])
        .mean()
    )

    print(f"{name} RMSE by driver:")
    print(
        driver_rmse
        .sort_values()
        .to_string()
    )


def main(path=CSV_PATH):
    torch.manual_seed(0)

    df, feature_columns = load_data(path)

    train, val, test = split_by_race(df)

    # Normalize using only the training set.
    mean = train[feature_columns].mean()

    std = (
        train[feature_columns]
        .std()
        .replace(0, 1)
        .fillna(1)
    )

    X_train, y_train = to_tensors(
        train,
        feature_columns,
        mean,
        std
    )

    X_val, y_val = to_tensors(
        val,
        feature_columns,
        mean,
        std
    )

    X_test, y_test = to_tensors(
        test,
        feature_columns,
        mean,
        std
    )

    model, history = train_model(
        X_train,
        y_train,
        X_val,
        y_val
    )

    evaluate(
        predict_positions(
            model,
            X_val,
            val
        ),
        "Validation"
    )

    evaluate(
        predict_positions(
            model,
            X_test,
            test
        ),
        "Test"
    )

    run_experiments(df, feature_columns, history)


def fit(df, feature_columns, seed, weight_decay=WEIGHT_DECAY):
    """
    Split, normalize, and train quietly. Returns predictions on val and test.
    """

    torch.manual_seed(seed)

    train, val, test = split_by_race(df, seed)

    mean = train[feature_columns].mean()
    std = train[feature_columns].std().replace(0, 1).fillna(1)

    X_train, y_train = to_tensors(train, feature_columns, mean, std)
    X_val, y_val = to_tensors(val, feature_columns, mean, std)
    X_test, _ = to_tensors(test, feature_columns, mean, std)

    model, _ = train_model(X_train, y_train, X_val, y_val, weight_decay, verbose=False)

    return predict_positions(model, X_val, val), predict_positions(model, X_test, test)


def scores(results, column):
    return {
        "RMSE": rmse(results[column], results[TARGET_COLUMN]),
        "MAE": mae(results[column], results[TARGET_COLUMN]),
    }


def run_experiments(df, feature_columns, history):
    """
    Dev-set hyperparameter search and test-set comparison, averaged over SEEDS.
    Saves the plots to FIGURE_DIR.
    """

    os.makedirs(FIGURE_DIR, exist_ok=True)

    # 1. Pick weight decay using the validation set
    rows = []
    for wd in WEIGHT_DECAYS:
        for seed in SEEDS:
            val_results, _ = fit(df, feature_columns, seed, wd)
            rows.append({"weight_decay": wd, **scores(val_results, "predicted_position")})
    sweep = pd.DataFrame(rows).groupby("weight_decay")["RMSE"].agg(["mean", "std"])

    print("\nWeight decay search (validation RMSE):")
    print(sweep.round(3).to_string())

    # 2. Compare methods on the test set
    linear_columns = [c for c in feature_columns if c not in NON_LINEAR_FEATURES]
    methods = {
        "Qualifying baseline": [],
        "Linear (no non-linear features)": [],
        "Linear + non-linear features": [],
    }
    final_tests = []
    for seed in SEEDS:
        _, test = fit(df, linear_columns, seed, weight_decay=0)
        methods["Linear (no non-linear features)"].append(scores(test, "predicted_position"))

        _, test = fit(df, feature_columns, seed)
        methods["Linear + non-linear features"].append(scores(test, "predicted_position"))
        methods["Qualifying baseline"].append(scores(test, "baseline_position"))
        final_tests.append(test)

    comparison = pd.DataFrame({
        name: pd.DataFrame(runs).agg(["mean", "std"]).stack()
        for name, runs in methods.items()
    }).T

    print("\nTest set results (mean and std over seeds):")
    print(comparison.round(3).to_string())

    plot_training_curve(history)
    plot_weight_decay(sweep)
    plot_comparison(comparison)
    plot_driver_rmse(pd.concat(final_tests))

    print(f"\nSaved plots to {FIGURE_DIR}/")


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color="#0b0b0b")
    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#c3c2b7")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, name), dpi=200)
    plt.close(fig)


def plot_training_curve(history):
    train_loss, val_loss = zip(*history)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(train_loss, color=MODEL_COLOR, linewidth=2, label="Train")
    ax.plot(val_loss, color=OTHER_COLOR, linewidth=2, label="Validation")
    ax.set_ylim(0, 40)
    ax.legend(frameon=False)
    style_axes(ax, "Training curve (seed 0)", "Epoch", "MSE loss")
    save(fig, "training_curve.png")


def plot_weight_decay(sweep):
    # evenly spaced x positions, since the values span several orders of magnitude
    x = np.arange(len(sweep))
    best = sweep["mean"].values.argmin()

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.errorbar(x, sweep["mean"], yerr=sweep["std"], color=MODEL_COLOR,
                linewidth=2, marker="o", markersize=7, capsize=4)
    ax.plot(x[best], sweep["mean"].iloc[best], marker="o", markersize=12,
            markerfacecolor="none", markeredgecolor="#0b0b0b", markeredgewidth=1.5)
    ax.annotate(f"chosen: {sweep.index[best]}", (x[best], sweep["mean"].iloc[best]),
                textcoords="offset points", xytext=(0, -22), ha="center", color=TEXT_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels([str(wd) for wd in sweep.index])
    style_axes(ax, "Weight decay search on the validation set",
               "Weight decay (L2)", f"Validation RMSE (mean ± std, {len(SEEDS)} seeds)")
    save(fig, "weight_decay_search.png")


def plot_comparison(comparison):
    metrics = ["RMSE", "MAE"]
    colors = [BASELINE_COLOR, OTHER_COLOR, MODEL_COLOR]
    width = 0.26
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (name, row) in enumerate(comparison.iterrows()):
        means = [row[("mean", m)] for m in metrics]
        stds = [row[("std", m)] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, means, width - 0.02, yerr=stds, capsize=3,
                      color=colors[i], label=name, error_kw={"ecolor": TEXT_COLOR})
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in means], padding=8,
                     fontsize=8, color=TEXT_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 6.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style_axes(ax, "Test set error by method", "",
               f"Positions off (mean ± std, {len(SEEDS)} seeds)")
    save(fig, "method_comparison.png")


def plot_driver_rmse(results):
    errors = results.assign(
        model=(results["predicted_position"] - results[TARGET_COLUMN]) ** 2,
        baseline=(results["baseline_position"] - results[TARGET_COLUMN]) ** 2,
    ).groupby(DRIVER_COLUMN)
    counts = errors.size()
    by_driver = np.sqrt(errors[["model", "baseline"]].mean())
    by_driver = by_driver[counts >= MIN_DRIVER_RACES].sort_values("model")

    y = np.arange(len(by_driver))
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(by_driver) + 1.2))
    ax.hlines(y, by_driver["model"], by_driver["baseline"], color="#c3c2b7", linewidth=1.5)
    ax.plot(by_driver["baseline"], y, "o", color=BASELINE_COLOR, markersize=7, label="Qualifying baseline")
    ax.plot(by_driver["model"], y, "o", color=MODEL_COLOR, markersize=7, label="Linear model")
    ax.set_yticks(y)
    ax.set_yticklabels(by_driver.index, fontsize=8)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style_axes(ax, f"Test RMSE by driver (pooled over {len(SEEDS)} splits)", "RMSE (positions)", "")
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    save(fig, "driver_rmse.png")


if __name__ == "__main__":
    main()