"""
season_eval.py

Evaluate every model season by season:
  1. each season's races are shuffled and split 70/10/20 into train/dev/test
  2. every model tries a few settings: trained on the train races, scored on
     the dev races; the setting with the lowest dev RMSE is kept
  3. only then, each model is trained with its chosen setting and scored on
     the test races, once
Results are computed for each season, then averaged over the seasons.

Each season only has ~4-5 test races, so every season is split 5 times
(SEEDS, a different shuffle each time) and the results averaged.

By default one model is trained on the train races of all seasons together.
With --separate, each season gets its own model trained on its own train races.

Run from the repo root: python src/season_eval.py [--separate]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools
import sys

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

import model as linear
from feature_engineering import build_data
from random_forest import errors, get_features

RACE = linear.RACE_COLUMN
TARGET = linear.TARGET_COLUMN
SEEDS = linear.SEEDS


def grid(**options):
    return [dict(zip(options, values)) for values in itertools.product(*options.values())]


# settings each model tries on the dev set
GRIDS = {
    "Qualifying baseline": [{}],
    "Linear (original)": grid(weight_decay=[0, 0.01, 0.1, 0.3, 1.0, 3.0]),
    "Decision tree": grid(max_depth=[2, 3, 4, 5, 6, 8], min_samples_leaf=[20, 50, 100]),
    "Random forest": grid(max_depth=[4, 6, 8, None], min_samples_leaf=[5, 20]),
    "HistGradientBoosting": grid(learning_rate=[0.02, 0.05], max_iter=[100, 300], max_depth=[2, 3]),
    "XGB ranker": grid(learning_rate=[0.02, 0.05], n_estimators=[100, 300], max_depth=[2, 3]),
    "XGB ranker (tendency)": grid(learning_rate=[0.02, 0.05], n_estimators=[100, 300], max_depth=[2, 3]),
}
METHODS = list(GRIDS)


def split_season(season, seed):
    """Shuffle the season's races: 70% train, 10% dev, 20% test (rounded to whole races)."""

    races = season[RACE].unique()
    np.random.default_rng(seed).shuffle(races)

    n_test = round(0.2 * len(races))
    n_dev = round(0.1 * len(races))
    n_train = len(races) - n_dev - n_test

    train = season[season[RACE].isin(races[:n_train])]
    dev = season[season[RACE].isin(races[n_train:n_train + n_dev])]
    test = season[season[RACE].isin(races[n_train + n_dev:])]
    return train, dev, test


def train_model(method, params, train, feature_columns, columns, seed):
    """Train one model. Returns a function that scores a DataFrame (lower = better finish)."""

    if method == "Qualifying baseline":
        return lambda d: d["start"].values

    # a single season can have a column with no values at all
    # (e.g. 2018 has no earlier races at each circuit), so drop those
    feature_columns = [c for c in feature_columns if train[c].notna().any()]
    columns = [c for c in columns if train[c].notna().any()]

    if method == "Linear (original)":
        # the original linear model trains on every row, including DNFs
        torch.manual_seed(seed)
        mean = train[feature_columns].mean()
        std = train[feature_columns].std().replace(0, 1).fillna(1)
        X, y = linear.to_tensors(train, feature_columns, mean, std)
        model, _ = linear.train_model(X, y, X, y, params["weight_decay"], verbose=False)

        def predict(d):
            X_d, _ = linear.to_tensors(d, feature_columns, mean, std)
            with torch.no_grad():
                return model(X_d).squeeze(1).numpy()
        return predict

    # the other models only learn from drivers who finished (DNFs are mostly random)
    train = train[train["race_is_classified"] == 1]
    cols = columns if method == "XGB ranker (tendency)" else get_features(feature_columns)
    mean = train[cols].mean()

    if method in ("XGB ranker", "XGB ranker (tendency)"):
        train = train.sort_values(RACE)
        model = xgb.XGBRanker(objective="rank:pairwise", subsample=0.8, colsample_bytree=0.8,
                              random_state=seed, **params)
        relevance = (21 - train[TARGET]).clip(lower=0)
        model.fit(train[cols].fillna(mean), relevance, group=train.groupby(RACE, sort=False).size().values)
        return lambda d: -model.predict(d[cols].fillna(mean))

    if method == "Decision tree":
        model = DecisionTreeRegressor(random_state=seed, **params)
    elif method == "Random forest":
        model = RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=seed, n_jobs=-1, **params)
    else:
        model = HistGradientBoostingRegressor(min_samples_leaf=40, random_state=seed, **params)

    model.fit(train[cols].fillna(mean), train[TARGET])
    return lambda d: model.predict(d[cols].fillna(mean))


def evaluate(df, feature_columns, columns, method, params, part, separate):
    """
    Train `method` with `params` on the train races and score it on `part`
    ("dev" or "test") for every season and seed.
    """

    years = sorted(df["year"].unique())
    rows = []
    for seed in SEEDS:
        splits = {year: split_season(df[df["year"] == year], seed) for year in years}

        if separate:
            groups = [[year] for year in years]
        else:
            groups = [years]

        for group in groups:
            train = pd.concat([splits[year][0] for year in group])
            predict = train_model(method, params, train, feature_columns, columns, seed)

            for year in group:
                d = splits[year][1] if part == "dev" else splits[year][2]
                rows.append({"year": year, "seed": seed, "method": method, **errors(d, predict(d))})

    return pd.DataFrame(rows)


def main(separate=False):
    df, feature_columns, columns = build_data()

    mode = "a separate model for each season" if separate else "one model for all seasons (pooled)"
    print(f"Training: {mode}, {len(SEEDS)} random splits per season")
    for year, season in df.groupby("year"):
        train, dev, test = split_season(season, 0)
        print(f"  {year}: {season[RACE].nunique()} races -> train {train[RACE].nunique()}, "
              f"dev {dev[RACE].nunique()}, test {test[RACE].nunique()}")

    # 1. Training + validation: pick each model's setting using only the dev races
    print("\nChosen settings (lowest average dev RMSE):")
    chosen, dev_results = {}, []
    for method in METHODS:
        best = None
        for params in GRIDS[method]:
            result = evaluate(df, feature_columns, columns, method, params, "dev", separate)
            dev_rmse = result.groupby("year")["RMSE"].mean().mean()
            if best is None or dev_rmse < best[0]:
                best = (dev_rmse, params, result)
        chosen[method] = best[1]
        dev_results.append(best[2])
        print(f"  {method:24s} dev RMSE {best[0]:.3f}  {best[1]}")

    # 2. Testing: each model once, with its chosen setting
    test_results = pd.concat([
        evaluate(df, feature_columns, columns, method, chosen[method], "test", separate)
        for method in METHODS
    ])

    per_season = test_results.groupby(["year", "method"])[["RMSE", "MAE"]].mean()
    print()
    for metric in ["RMSE", "MAE"]:
        table = per_season[metric].unstack("method")[METHODS]
        table.loc["Average"] = table.mean()
        print(f"Test {metric} by season:")
        print(table.round(3).T.to_string())
        print()

    dev_per_season = pd.concat(dev_results).groupby(["year", "method"])[["RMSE", "MAE"]].mean()
    average = pd.DataFrame({
        "test RMSE": per_season["RMSE"].groupby("method").mean(),
        "test MAE": per_season["MAE"].groupby("method").mean(),
        "dev RMSE": dev_per_season["RMSE"].groupby("method").mean(),
        "dev MAE": dev_per_season["MAE"].groupby("method").mean(),
    }).loc[METHODS]
    baseline = average.loc["Qualifying baseline"]
    average["test RMSE vs qualifying %"] = (average["test RMSE"] / baseline["test RMSE"] - 1) * 100
    average["test MAE vs qualifying %"] = (average["test MAE"] / baseline["test MAE"] - 1) * 100
    print("Average over seasons:")
    print(average.round(3).to_string())

    rmse = per_season["RMSE"].unstack("method")
    print("\nSeasons where each method beats qualifying (test RMSE):")
    print(rmse.lt(rmse["Qualifying baseline"], axis=0).sum()[METHODS].to_string())

    # best model = lowest average dev RMSE, so the choice doesn't look at the test set
    dev_rmse = average["dev RMSE"].drop("Qualifying baseline")
    best = dev_rmse.idxmin()
    table = pd.DataFrame({
        "Qualifying RMSE": rmse["Qualifying baseline"],
        f"{best} RMSE": rmse[best],
        "Qualifying MAE": per_season["MAE"].unstack("method")["Qualifying baseline"],
        f"{best} MAE": per_season["MAE"].unstack("method")[best],
    })
    table.loc["Average"] = table.mean()
    table["RMSE change %"] = (table[f"{best} RMSE"] / table["Qualifying RMSE"] - 1) * 100
    table["MAE change %"] = (table[f"{best} MAE"] / table["Qualifying MAE"] - 1) * 100
    print(f"\nBest model on dev: {best}, test results compared to qualifying:")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main(separate="--separate" in sys.argv)
