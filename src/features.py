"""
features.py

Loads the dataset made by data_gen.py and builds the features for the ranker.
Every feature only uses information from before the race.
"""

import numpy as np
import pandas as pd

CSV_PATH = "data/f1_dataset.csv"
RACE = "race_id"
TARGET = "race_position"

# Tendencies are shrunk toward 0, as if every driver/team had K extra races with no gain
K = 5

# Finishing 2+ places ahead of / behind your qualifying spot counts as better / worse
CLASS_GAP = 2

BASE_FEATURES = [
    # Qualifying and grid
    "grid_position",
    "quali_position",
    "quali_gap_to_pole_pct",
    "is_pit_lane_start",
    "log_grid_position",
    "quali_rain_x_grid",
    "grid_penalty",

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

# How drivers usually finish compared to where they qualified ("gain" = places gained)
TENDENCY_FEATURES = [
    "expected_gain",
    "driver_gain",
    "driver_gain_last10",
    "driver_better_rate",
    "driver_worse_rate",
    "driver_gain_at_circuit",
    "driver_gain_vs_expected",
    "driver_gain_vs_expected_last10",
    "team_gain_last10",
    "team_gain_season",
    "team_gain_vs_expected_season",
    "team_gain_vs_expected_last10",
    "circuit_shuffle",
    "quali_x_shuffle",
]

FEATURES = BASE_FEATURES + TENDENCY_FEATURES


def load_data(path=CSV_PATH):
    df = pd.read_csv(path)
    df = df.dropna(subset=[TARGET])
    df[RACE] = df["year"].astype(str) + "-" + df["round"].astype(str)

    # Grid places matter more at the front than at the back
    df["log_grid_position"] = np.log(df["grid_position"])

    # A wet qualifying session mixes up the grid, so grid position may mean less
    df["quali_rain_x_grid"] = df["quali_weather_rainfall"] * df["grid_position"]

    # Starting well behind your qualifying spot (e.g. a grid penalty) usually means gaining places
    df["grid_penalty"] = (df["grid_position"] - df["quali_position"] > 2).astype(float)

    df[BASE_FEATURES] = df[BASE_FEATURES].astype(float)
    return add_tendency_features(df)


def running_total(x, window=None):
    # sum over the previous `window` rows (or all previous rows); shift(1) leaves out the current race
    x = x.shift(1)
    return x.rolling(window, min_periods=1).sum() if window else x.expanding().sum()


def past_mean(df, key, column, window=None):
    """Average of `column` over each driver's earlier races, shrunk toward 0 by K."""

    sums = df.groupby(key)[column].transform(lambda x: running_total(x, window))
    counts = df[column].notna().astype(float).groupby([df[k] for k in np.atleast_1d(key)])
    counts = counts.transform(lambda x: running_total(x, window))
    return sums / (counts + K)


def past_team_mean(df, key, column, window=None):
    """
    Same as past_mean, but for teams. Each team's two drivers are added up per race
    first, so a driver never sees their teammate's result from the same race.
    """

    keys = list(np.atleast_1d(key))
    races = df.groupby(keys + ["race_order"])[column].agg(["sum", "count"]).reset_index()

    sums = races.groupby(keys)["sum"].transform(lambda x: running_total(x, window))
    counts = races.groupby(keys)["count"].transform(lambda x: running_total(x, window))
    races["value"] = sums / (counts + K)

    return df[keys + ["race_order"]].merge(races, on=keys + ["race_order"], how="left")["value"].values


def add_tendency_features(df):
    df = df.sort_values(["year", "round"]).reset_index(drop=True)
    df["race_order"] = df.groupby(["year", "round"]).ngroup()

    df["start"] = df["quali_position"].fillna(df["grid_position"])
    df["gain"] = df["start"] - df[TARGET]

    # DNFs are mostly bad luck, so tendencies only use races the driver finished
    finished = df["race_is_classified"] == 1
    df["gain_finished"] = df["gain"].where(finished)
    df["better"] = (df["gain_finished"] >= CLASS_GAP).astype(float).where(finished)
    df["worse"] = (df["gain_finished"] <= -CLASS_GAP).astype(float).where(finished)

    # Expected gain for each qualifying slot (e.g. P1 can only lose places), from earlier races
    df["slot"] = df["start"].clip(upper=20)
    slots = df.groupby(["slot", "race_order"])["gain_finished"].agg(["sum", "count"]).reset_index()
    by_slot = slots.groupby("slot")
    slots["expected_gain"] = (
        by_slot["sum"].transform(lambda x: x.shift(1).cumsum())
        / by_slot["count"].transform(lambda x: x.shift(1).cumsum())
    )
    df = df.merge(slots[["slot", "race_order", "expected_gain"]], on=["slot", "race_order"], how="left")
    df["expected_gain"] = df["expected_gain"].fillna(0)
    df["gain_vs_expected"] = df["gain_finished"] - df["expected_gain"]

    df["driver_gain"] = past_mean(df, "driver_id", "gain_finished")
    df["driver_gain_last10"] = past_mean(df, "driver_id", "gain_finished", 10)
    df["driver_better_rate"] = past_mean(df, "driver_id", "better")
    df["driver_worse_rate"] = past_mean(df, "driver_id", "worse")
    df["driver_gain_at_circuit"] = past_mean(df, ["driver_id", "circuit_id"], "gain_finished")
    df["driver_gain_vs_expected"] = past_mean(df, "driver_id", "gain_vs_expected")
    df["driver_gain_vs_expected_last10"] = past_mean(df, "driver_id", "gain_vs_expected", 10)

    # Some cars are better in the race than in qualifying
    df["team_gain_last10"] = past_team_mean(df, "team_id", "gain_finished", 10)
    df["team_gain_season"] = past_team_mean(df, ["team_id", "year"], "gain_finished")
    df["team_gain_vs_expected_season"] = past_team_mean(df, ["team_id", "year"], "gain_vs_expected")
    df["team_gain_vs_expected_last10"] = past_team_mean(df, "team_id", "gain_vs_expected", 10)

    # How many places drivers usually move from their qualifying spot at this circuit
    df["abs_gain"] = df["gain_finished"].abs()
    circuits = df.groupby(["circuit_id", "race_order"])["abs_gain"].mean().reset_index()
    circuits["circuit_shuffle"] = circuits.groupby("circuit_id")["abs_gain"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    df = df.merge(circuits[["circuit_id", "race_order", "circuit_shuffle"]], on=["circuit_id", "race_order"], how="left")
    df["circuit_shuffle"] = df["circuit_shuffle"].fillna(df["circuit_shuffle"].mean())
    df["quali_x_shuffle"] = df["start"] * df["circuit_shuffle"]

    return df
