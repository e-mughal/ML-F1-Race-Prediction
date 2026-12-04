"""
feature_engineering.py

Extra features on top of the tendency features (tendency.py), in groups:
  - dnf: how often the team / driver / circuit has had retirements before
  - pace: car pace this weekend (team's best qualifying gap, practice ranks)
  - form: last finish, weighted recent form, team recent finishes
  - wet: driver's past gain vs expected in rainy races
  - relative: rank of the form features within the race
  - slot: expected finish for the qualifying slot

Each group is added to the XGB ranker from tendency.py on its own and
compared to the ranker without it. Small differences are hard to see with
5 splits, so this uses 20 splits and compares on the same splits (paired).

Run from the repo root: python src/feature_engineering.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import model as linear
import tendency
from random_forest import errors, get_features

RACE = linear.RACE_COLUMN
TARGET = linear.TARGET_COLUMN

SPLITS = range(20)

CRASH_STATUSES = ["Collision", "Accident", "Collision damage", "Spun off", "Damage"]

FEATURE_GROUPS = {
    "dnf": ["team_dnf_rate_last10", "team_dnf_rate_season", "driver_dnf_rate_career",
            "driver_crash_rate_career", "circuit_dnf_rate", "season_dnf_rate"],
    "pace": ["team_quali_gap", "teammate_quali_diff", "fp_mean_rank", "team_fp_rank", "team_quali_rank"],
    "form": ["driver_last_finish", "driver_ewm_finish", "driver_last_gain", "team_avg_finish_last6",
             "driver_races_with_team"],
    "wet": ["driver_wet_skill", "wet_skill_x_rain", "rain_x_start"],
    "relative": ["driver_avg_points_last5_rank", "team_points_before_rank", "driver_points_before_rank",
                 "driver_avg_finish_last5_rank", "points_share_of_leader"],
    "slot": ["expected_finish"],
}


def past_rate(df, key, column, window=None, k=5, prior=None):
    """
    Average of `column` over earlier races for each group (driver, team, ...),
    shrunk toward `prior` (default: overall average) as if there were k extra races.
    Rows are added up per race first, so teammates never see each other's result.
    """

    keys = list(np.atleast_1d(key))
    races = df.groupby(keys + ["race_order"])[column].agg(["sum", "count"]).reset_index()

    def total(x):
        x = x.shift(1)
        return x.rolling(window, min_periods=1).sum() if window else x.expanding().sum()

    sums = races.groupby(keys)["sum"].transform(total).fillna(0)
    counts = races.groupby(keys)["count"].transform(total).fillna(0)
    if prior is None:
        prior = df[column].mean()
    races["value"] = (sums + k * prior) / (counts + k)

    return df[keys + ["race_order"]].merge(races, on=keys + ["race_order"], how="left")["value"].values


def add_extra_features(df):
    """df must already have the tendency features."""

    df = df.sort_values("race_order").reset_index(drop=True)

    # dnf
    df["dnf"] = (df["race_is_classified"] == 0).astype(float)
    df["crash"] = df["race_status"].isin(CRASH_STATUSES).astype(float)
    df["team_dnf_rate_last10"] = past_rate(df, "team_id", "dnf", 10)
    df["team_dnf_rate_season"] = past_rate(df, ["team_id", "year"], "dnf")
    df["driver_dnf_rate_career"] = past_rate(df, "driver_id", "dnf", k=10)
    df["driver_crash_rate_career"] = past_rate(df, "driver_id", "crash", k=10)
    df["circuit_dnf_rate"] = past_rate(df, "circuit_id", "dnf", k=20)
    df["season_dnf_rate"] = past_rate(df, "year", "dnf", k=20)

    # pace (all from this weekend's qualifying / practice, so known before the race)
    team = df.groupby([RACE, "team_id"])
    df["team_quali_gap"] = team["quali_gap_to_pole_pct"].transform("min")
    df["teammate_quali_diff"] = df["quali_gap_to_pole_pct"] - team["quali_gap_to_pole_pct"].transform("max")
    df["fp_mean_rank"] = df[["fp1_rank", "fp2_rank", "fp3_rank"]].mean(axis=1)
    df["team_fp_rank"] = df.groupby([RACE, "team_id"])["fp_mean_rank"].transform("min")
    df["team_quali_rank"] = df.groupby(RACE)["team_quali_gap"].rank(method="dense")

    # form
    finishes = df.groupby("driver_id")[TARGET]
    df["driver_last_finish"] = finishes.shift(1)
    df["driver_ewm_finish"] = finishes.transform(lambda x: x.shift(1).ewm(alpha=0.3).mean())
    df["driver_last_gain"] = df.groupby("driver_id")["gain"].shift(1)
    df["team_avg_finish_last6"] = past_rate(df, "team_id", TARGET, 6, k=0)
    df["driver_races_with_team"] = df.groupby(["driver_id", "team_id"]).cumcount()

    # wet
    rain = df["race_weather_rainfall"]
    df["gain_vs_expected_wet"] = df["gain_vs_expected"].where(rain == 1)
    df["driver_wet_skill"] = past_rate(df, "driver_id", "gain_vs_expected_wet", prior=0)
    df["wet_skill_x_rain"] = df["driver_wet_skill"] * rain
    df["rain_x_start"] = rain * df["start"]

    # relative to the other drivers in the race
    for column in ["driver_avg_points_last5", "team_points_before", "driver_points_before", "driver_avg_finish_last5"]:
        df[column + "_rank"] = df.groupby(RACE)[column].rank(ascending=column == "driver_avg_finish_last5")
    leader = df.groupby(RACE)["driver_points_before"].transform("max").replace(0, np.nan)
    df["points_share_of_leader"] = df["driver_points_before"] / leader

    # slot
    df["expected_finish"] = df["start"] - df["expected_gain"]

    all_new = sum(FEATURE_GROUPS.values(), [])
    df[all_new] = df[all_new].astype(float)
    return df


def build_data():
    df, feature_columns = linear.load_data(linear.CSV_PATH)
    df = tendency.add_tendency_features(df)
    df = add_extra_features(df)
    base = get_features(feature_columns) + tendency.TENDENCY_FEATURES
    return df, feature_columns, base


def paired_table(rows, reference):
    """
    rows: list of {"split", "method", "RMSE", "MAE"}.
    Mean error per method, plus the average difference to `reference` on the
    same splits, its standard error, and how many splits the method won.
    """

    rows = pd.DataFrame(rows)
    rmse = rows.pivot(index="split", columns="method", values="RMSE")
    mae = rows.pivot(index="split", columns="method", values="MAE")
    diff = rmse.sub(rmse[reference], axis=0)

    table = pd.DataFrame({
        "RMSE": rmse.mean(),
        "MAE": mae.mean(),
        f"RMSE diff vs {reference}": diff.mean(),
        "std error": diff.std() / np.sqrt(len(rmse)),
        "splits won": rmse.lt(rmse[reference], axis=0).sum(),
    })
    return table.sort_values("RMSE")


def main():
    df, _, base = build_data()

    configs = {"ranker (tendency features)": base}
    for group, columns in FEATURE_GROUPS.items():
        configs[f"+ {group}"] = base + columns
    configs["+ all groups"] = base + sum(FEATURE_GROUPS.values(), [])

    rows = {"val": [], "test": []}
    for split in SPLITS:
        train, val, test = linear.split_by_race(df, split)
        train = train[train["race_is_classified"] == 1]
        for name, columns in configs.items():
            for which, d in [("val", val), ("test", test)]:
                scores, _ = tendency.xgb_ranker(train, d, columns, split)
                rows[which].append({"split": split, "method": name, **errors(d, scores)})

    for which in ["val", "test"]:
        print(f"\n{which} ({len(SPLITS)} splits):")
        print(paired_table(rows[which], "ranker (tendency features)").round(3).to_string())


if __name__ == "__main__":
    main()
