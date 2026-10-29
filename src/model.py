"""
model.py

Linear regression model (PyTorch) that predicts each driver's finishing
position from pre-race features.

The model outputs a score for every driver. Within each race the drivers
are sorted by that score to get predicted positions 1, 2, 3, ...
It is compared against the qualifying baseline (finish = quali position).

Uses the dataset made by data_gen.py (data/f1_dataset.csv).
"""

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CSV_PATH = "data/f1_dataset.csv"

RACE_COLUMN = "race_id"
DRIVER_COLUMN = "driver"
TARGET_COLUMN = "race_position"

# Practice (fp1_*, fp2_*, fp3_*) and weather (*_weather_*) columns are left
# out for now because ~90% of rows are empty. Add them here once filled in.
#
# Features that are the same for every driver in a race (circuit, weather,
# year) don't change the ranking on their own, so the circuit one-hot was
# removed. Most features below are relative to the rest of the field instead.
FEATURES = [
    "grid_position",
    "quali_position",
    "quali_gap_to_pole_pct",
    "quali_gap_to_teammate",
    "is_pit_lane_start",
    "driver_age",
    "driver_races_before",
    "driver_avg_finish_last5",
    "driver_avg_grid_last5",
    "driver_avg_points_last5",
    "driver_dnf_rate_last5",
    "driver_prev_finish_at_circuit",
    "driver_points_before",
    "driver_standing_before",
    "team_points_before",
    "team_standing_before",
    "team_avg_finish_last5",
    "driver_avg_finish_last5_rank",
    "driver_avg_points_last5_rank",
    "team_avg_finish_last5_rank",
]

# Teams that were renamed are treated as the same team for team form
TEAM_RENAMES = {
    "force_india": "aston_martin",
    "racing_point": "aston_martin",
    "renault": "alpine",
    "toro_rosso": "rb",
    "alphatauri": "rb",
    "alfa": "sauber",
}

EPOCHS = 500
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-3
SEEDS = [0, 1, 2, 3, 4]

# (name, train only on drivers who finished the race)
EXPERIMENTS = [
    ("linear", False),
    ("linear (no DNF train)", True),
]


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=[TARGET_COLUMN])
    df[RACE_COLUMN] = df["year"].astype(str) + "-" + df["round"].astype(str)
    df["team"] = df["team_id"].replace(TEAM_RENAMES)
    df = add_features(df)
    df[FEATURES] = df[FEATURES].astype(float)
    return df


def add_features(df):
    """Add teammate, team form, and within-race rank features."""
    # qualifying gap to the teammate (negative = faster than teammate)
    by_team = df.groupby([RACE_COLUMN, "team"])["quali_gap_to_pole_pct"]
    teammate = (by_team.transform("sum") - df["quali_gap_to_pole_pct"]) / (by_team.transform("count") - 1)
    df["quali_gap_to_teammate"] = df["quali_gap_to_pole_pct"] - teammate.replace([np.inf, -np.inf], np.nan)

    # team's average finish over its last 5 races (shift so the current race isn't included)
    team_races = df.groupby(["year", "round", "team"], as_index=False)[TARGET_COLUMN].mean()
    team_races = team_races.sort_values(["year", "round"])
    team_races["team_avg_finish_last5"] = team_races.groupby("team")[TARGET_COLUMN].transform(
        lambda s: s.shift().rolling(5, min_periods=1).mean()
    )
    df = df.merge(team_races.drop(columns=TARGET_COLUMN), on=["year", "round", "team"], how="left")

    # how each driver's recent form compares to the rest of this race's field
    by_race = df.groupby(RACE_COLUMN)
    df["driver_avg_finish_last5_rank"] = by_race["driver_avg_finish_last5"].rank()
    df["driver_avg_points_last5_rank"] = by_race["driver_avg_points_last5"].rank(ascending=False)
    df["team_avg_finish_last5_rank"] = by_race["team_avg_finish_last5"].rank()
    return df


def random_split(df, seed):
    """Randomly split races into train (70%), val (10%), and test (20%).

    We split by race instead of by row so every driver in a race ends up in
    the same set, which lets us rank them against each other.
    """
    races = df[RACE_COLUMN].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(races)

    n_train = int(0.7 * len(races))
    n_val = int(0.1 * len(races))
    train = df[df[RACE_COLUMN].isin(races[:n_train])]
    val = df[df[RACE_COLUMN].isin(races[n_train:n_train + n_val])]
    test = df[df[RACE_COLUMN].isin(races[n_train + n_val:])]
    return train, val, test


def time_split(df):
    """Train on older seasons, test on the newest ones (closer to predicting 2026)."""
    train = df[df["year"] <= 2022]
    val = df[df["year"] == 2023]
    test = df[df["year"] >= 2024]
    return train, val, test


def to_tensors(df, mean, std):
    # missing values are filled with the training mean, then everything is standardized
    X = (df[FEATURES].fillna(mean) - mean) / std
    X = torch.tensor(X.values, dtype=torch.float32)
    y = torch.tensor(df[TARGET_COLUMN].values, dtype=torch.float32).unsqueeze(1)
    return X, y


def train_model(train, val, seed):
    """Train a model and keep the weights from the epoch with the lowest val loss."""
    torch.manual_seed(seed)

    # normalize using only the training set
    mean = train[FEATURES].mean()
    std = train[FEATURES].std().replace(0, 1).fillna(1)
    X_train, y_train = to_tensors(train, mean, std)
    X_val, y_val = to_tensors(val, mean, std)

    model = nn.Linear(len(FEATURES), 1)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_weights = None
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model, mean, std


def predict_scores(model, df, mean, std):
    X, _ = to_tensors(df, mean, std)
    with torch.no_grad():
        return model(X).squeeze(1).numpy()


def rank_in_race(df, column):
    """Turn scores into positions 1, 2, 3, ... within each race (lowest score = 1st)."""
    return df.groupby(RACE_COLUMN)[column].rank(method="first", na_option="bottom")


def rmse(predicted, actual):
    return np.sqrt(np.mean((predicted - actual) ** 2))


def mae(predicted, actual):
    return np.mean(np.abs(predicted - actual))


def evaluate(df, scores):
    """Compute all metrics for one set of scores. Returns (metrics dict, per-row results)."""
    results = df[[RACE_COLUMN, DRIVER_COLUMN, TARGET_COLUMN, "race_is_classified"]].copy()
    results["score"] = scores
    results["predicted"] = rank_in_race(results, "score")

    # same thing but only for drivers who finished, re-ranked among themselves,
    # since crashes and failures can't be predicted before the race
    finishers = results[results["race_is_classified"]].copy()
    finishers["predicted"] = rank_in_race(finishers, "score")
    finishers["actual"] = rank_in_race(finishers, TARGET_COLUMN)

    actual_top3 = results[TARGET_COLUMN] <= 3
    predicted_top3 = results["predicted"] <= 3
    podium_hits = (actual_top3 & predicted_top3).groupby(results[RACE_COLUMN]).sum()
    winners = results[results[TARGET_COLUMN] == 1]

    metrics = {
        "RMSE": rmse(results["predicted"], results[TARGET_COLUMN]),
        "MAE": mae(results["predicted"], results[TARGET_COLUMN]),
        "RMSE finishers": rmse(finishers["predicted"], finishers["actual"]),
        "MAE finishers": mae(finishers["predicted"], finishers["actual"]),
        "winner %": 100 * (winners["predicted"] == 1).mean(),
        "podium hits": podium_hits.mean(),
    }
    return metrics, results


def run_experiments(train, val, test, seed):
    """Evaluate the baseline and every model on one train/val/test split."""
    rows = []
    all_results = {}

    metrics, results = evaluate(test, test["quali_position"].values)
    rows.append({"model": "qualifying baseline", **metrics})
    all_results["qualifying baseline"] = results

    for name, finishers_only in EXPERIMENTS:
        train_set, val_set = train, val
        if finishers_only:
            train_set = train[train["race_is_classified"]]
            val_set = val[val["race_is_classified"]]

        model, mean, std = train_model(train_set, val_set, seed)
        metrics, results = evaluate(test, predict_scores(model, test, mean, std))
        rows.append({"model": name, **metrics})
        all_results[name] = results

    return rows, all_results


def driver_rmse(results):
    squared_error = (results["predicted"] - results[TARGET_COLUMN]) ** 2
    return np.sqrt(squared_error.groupby(results[DRIVER_COLUMN]).mean()).sort_values()


def main(path=CSV_PATH):
    df = load_data(path)
    pd.set_option("display.width", 200)
    order = ["qualifying baseline"] + [name for name, _ in EXPERIMENTS]

    rows = []
    for seed in SEEDS:
        seed_rows, _ = run_experiments(*random_split(df, seed), seed)
        rows += [{"seed": seed, **row} for row in seed_rows]
    table = pd.DataFrame(rows).drop(columns="seed").groupby("model").agg(["mean", "std"]).loc[order]
    print(f"=== Random race split, test set, averaged over {len(SEEDS)} seeds ===")
    print(table.round(2).to_string())

    rows, results = run_experiments(*time_split(df), seed=0)
    table = pd.DataFrame(rows).set_index("model").loc[order]
    print("\n=== Time split: train 2018-2022, val 2023, test 2024-2025 ===")
    print(table.round(2).to_string())

    print("\nTest RMSE by driver (time split):")
    by_driver = pd.DataFrame({
        "baseline": driver_rmse(results["qualifying baseline"]),
        "linear": driver_rmse(results["linear"]),
    }).sort_values("linear")
    print(by_driver.round(2).to_string())


if __name__ == "__main__":
    main()
