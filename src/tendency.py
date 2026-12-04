"""
tendency.py

Qualifying is already a strong predictor, so instead of predicting the
finishing position from scratch we look at how drivers finish compared to
where they qualified ("gain" = quali position - finish position, so
positive = gained places).

From earlier races only, we build tendency features:
  - expected gain for each qualifying slot (e.g. P1 can only lose places)
  - each driver's / team's average gain and how often they gain or lose 2+ places
  - the same, but relative to the expected gain for their slot
  - how much the order usually gets shuffled at each circuit

Then we try a few models:
  - rule: quali - expected gain - driver tendency - team tendency (no training)
  - ridge regression that predicts the gain
  - classifier for better / same / worse than qualifying
  - XGBoost ranker with all features

Run from the repo root: python src/tendency.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression, Ridge

import model as linear
from random_forest import errors, get_features, results_table

RACE = linear.RACE_COLUMN
TARGET = linear.TARGET_COLUMN

# shrink tendencies toward 0 for drivers with few races (acts like K extra races with gain 0)
K = 5

# finishing 2+ places better/worse than qualifying counts as "better"/"worse"
CLASS_GAP = 2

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


def past_mean(df, key, column, window=None):
    """
    Average of `column` over the earlier rows of each group (shift(1) so the
    current race is never included), shrunk toward 0 by K.
    """

    def total(x):
        x = x.shift(1)
        return x.rolling(window, min_periods=1).sum() if window else x.expanding().sum()

    groups = df.groupby(key)[column]
    sums = groups.transform(total)
    counts = df[column].notna().astype(float).groupby([df[k] for k in np.atleast_1d(key)]).transform(total)
    return sums / (counts + K)


def past_team_mean(df, key, column, window=None):
    """
    Same as past_mean, but for teams: there are two drivers per race, so add up
    each team's race first, then shift by whole races (so a driver never sees
    their teammate's result from the same race).
    """

    keys = list(np.atleast_1d(key))
    races = df.groupby(keys + ["race_order"])[column].agg(["sum", "count"]).reset_index()

    def total(x):
        x = x.shift(1)
        return x.rolling(window, min_periods=1).sum() if window else x.expanding().sum()

    sums = races.groupby(keys)["sum"].transform(total)
    counts = races.groupby(keys)["count"].transform(total)
    races["value"] = sums / (counts + K)

    return df[keys + ["race_order"]].merge(races, on=keys + ["race_order"], how="left")["value"].values


def add_tendency_features(df):
    df["circuit_id"] = pd.read_csv(linear.CSV_PATH).loc[df.index, "circuit_id"]
    df = df.sort_values(["year", "round"]).reset_index(drop=True)
    df["race_order"] = df.groupby(["year", "round"]).ngroup()

    df["start"] = df["quali_position"].fillna(df["grid_position"])
    df["gain"] = df["start"] - df[TARGET]

    # DNFs are mostly bad luck, so tendencies only use races the driver finished
    finished = df["race_is_classified"] == 1
    df["gain_finished"] = df["gain"].where(finished)
    df["better"] = (df["gain_finished"] >= CLASS_GAP).astype(float).where(finished)
    df["worse"] = (df["gain_finished"] <= -CLASS_GAP).astype(float).where(finished)

    # expected gain for each qualifying slot, using earlier races only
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

    # driver tendencies
    df["driver_gain"] = past_mean(df, "driver_id", "gain_finished")
    df["driver_gain_last10"] = past_mean(df, "driver_id", "gain_finished", 10)
    df["driver_better_rate"] = past_mean(df, "driver_id", "better")
    df["driver_worse_rate"] = past_mean(df, "driver_id", "worse")
    df["driver_gain_at_circuit"] = past_mean(df, ["driver_id", "circuit_id"], "gain_finished")
    df["driver_gain_vs_expected"] = past_mean(df, "driver_id", "gain_vs_expected")
    df["driver_gain_vs_expected_last10"] = past_mean(df, "driver_id", "gain_vs_expected", 10)

    # team tendencies (some cars are better in the race than in qualifying)
    df["team_gain_last10"] = past_team_mean(df, "team_id", "gain_finished", 10)
    df["team_gain_season"] = past_team_mean(df, ["team_id", "year"], "gain_finished")
    df["team_gain_vs_expected_season"] = past_team_mean(df, ["team_id", "year"], "gain_vs_expected")
    df["team_gain_vs_expected_last10"] = past_team_mean(df, "team_id", "gain_vs_expected", 10)

    # circuit: how many places drivers usually move from their qualifying spot
    df["abs_gain"] = df["gain_finished"].abs()
    circuits = df.groupby(["circuit_id", "race_order"])["abs_gain"].mean().reset_index()
    circuits["circuit_shuffle"] = circuits.groupby("circuit_id")["abs_gain"].transform(lambda x: x.shift(1).expanding().mean())
    df = df.merge(circuits[["circuit_id", "race_order", "circuit_shuffle"]], on=["circuit_id", "race_order"], how="left")
    df["circuit_shuffle"] = df["circuit_shuffle"].fillna(df["circuit_shuffle"].mean())
    df["quali_x_shuffle"] = df["start"] * df["circuit_shuffle"]

    return df


def standardize(train, other, columns):
    mean = train[columns].mean()
    std = train[columns].std().replace(0, 1).fillna(1)
    return (
        (train[columns].fillna(mean) - mean) / std,
        (other[columns].fillna(mean) - mean) / std,
    )


def rule(d):
    return d["start"] - d["expected_gain"] - d["driver_gain_vs_expected"].fillna(0) - d["team_gain_vs_expected_season"].fillna(0)


def ridge_gain(train, d, columns):
    X_train, X = standardize(train, d, columns)
    model = Ridge(alpha=10).fit(X_train, train["gain"])
    return d["start"] - model.predict(X)


def better_same_worse(train, d, columns):
    X_train, X = standardize(train, d, columns)
    y = np.where(train["gain"] >= CLASS_GAP, 2, np.where(train["gain"] <= -CLASS_GAP, 0, 1))
    model = LogisticRegression(C=0.1, max_iter=2000).fit(X_train, y)

    # expected gain = sum over classes of P(class) * average gain in that class
    class_gain = np.array([train["gain"][y == c].mean() for c in [0, 1, 2]])
    return d["start"] - model.predict_proba(X) @ class_gain


def xgb_ranker(train, d, columns, seed):
    train = train.sort_values(RACE)
    mean = train[columns].mean()
    model = xgb.XGBRanker(
        objective="rank:pairwise",
        learning_rate=0.02,
        n_estimators=300,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
    )
    relevance = (21 - train[TARGET]).clip(lower=0)
    model.fit(train[columns].fillna(mean), relevance, group=train.groupby(RACE, sort=False).size().values)
    return -model.predict(d[columns].fillna(mean)), model


def main():
    df, feature_columns = linear.load_data(linear.CSV_PATH)
    df = add_tendency_features(df)

    finished = df[df["race_is_classified"] == 1]
    print("Correlation with gain (finished races):")
    print(finished[TENDENCY_FEATURES].corrwith(finished["gain"]).round(3).to_string())

    only_tendency = ["start", "grid_position"] + TENDENCY_FEATURES
    everything = get_features(feature_columns) + TENDENCY_FEATURES

    results = {"val": {}, "test": {}}
    importances = []

    for seed in linear.SEEDS:
        train, val, test = linear.split_by_race(df, seed)
        train = train[train["race_is_classified"] == 1]
        linear_val, linear_test = linear.fit(df, feature_columns, seed)

        for split, d, lin in [("val", val, linear_val), ("test", test, linear_test)]:
            ranker_scores, ranker = xgb_ranker(train, d, everything, seed)
            methods = {
                "Qualifying baseline": d["start"],
                "Linear (current)": lin["score"].values,
                "Rule: quali - tendencies": rule(d),
                "Ridge gain [tendency]": ridge_gain(train, d, only_tendency),
                "Better/same/worse [tendency]": better_same_worse(train, d, only_tendency),
                "XGB ranker [tendency]": xgb_ranker(train, d, only_tendency, seed)[0],
                "Ridge gain [all]": ridge_gain(train, d, everything),
                "Better/same/worse [all]": better_same_worse(train, d, everything),
                "XGB ranker [all]": ranker_scores,
            }
            for name, scores in methods.items():
                results[split].setdefault(name, []).append(errors(d, np.asarray(scores)))

            if split == "test":
                importances.append(ranker.feature_importances_)

    for split in ["val", "test"]:
        print(f"\n{split} results (mean and std over seeds):")
        print(results_table(results[split]).round(3).to_string())

    print("\nTest RMSE per seed:")
    keep = ["Qualifying baseline", "Linear (current)", "XGB ranker [all]"]
    print(pd.DataFrame({k: [r["RMSE"] for r in results["test"][k]] for k in keep}, index=linear.SEEDS).round(3).to_string())

    print("\nTop 10 features for XGB ranker [all]:")
    importance = pd.Series(np.mean(importances, axis=0), index=everything)
    print(importance.sort_values(ascending=False).head(10).round(3).to_string())


if __name__ == "__main__":
    main()
