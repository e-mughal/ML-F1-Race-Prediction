"""
model.py

Basic linear regression model (PyTorch) that predicts each driver's
finishing position from pre-race features.

The model outputs a raw score for every driver. Within each race the
drivers are then sorted by that score to get predicted positions 1, 2, 3, ...

Uses the dataset made by data_gen.py (data/f1_dataset.csv).
"""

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
]

CATEGORICAL_FEATURES = ["circuit_id"]

LEARNING_RATE = 0.01
EPOCHS = 1000


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=[TARGET_COLUMN])

    df[RACE_COLUMN] = df["year"].astype(str) + "-" + df["round"].astype(str)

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


def train_model(X_train, y_train, X_val, y_val):
    model = nn.Linear(
        X_train.shape[1],
        1
    )

    loss_fn = nn.MSELoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        loss = loss_fn(
            model(X_train),
            y_train
        )

        loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == EPOCHS - 1:
            with torch.no_grad():
                val_loss = loss_fn(
                    model(X_val),
                    y_val
                )

            print(
                f"epoch {epoch:4d} | "
                f"train loss {loss.item():.3f} | "
                f"val loss {val_loss.item():.3f}"
            )

    return model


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

    model = train_model(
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


if __name__ == "__main__":
    main()