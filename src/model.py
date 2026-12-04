"""
model.py

Trains and tests the models against the qualifying-order baseline.

  1. each season's races are shuffled and split 70/10/20 into train/dev/test;
     the seasons are then combined into one train, dev and test set
  2. each model's settings are picked on the dev set
  3. each model is trained with those settings and scored once on the test set

Repeated for 5 random splits (NUM_SPLITS) and averaged; the splits are new on every run.
Run from the repo root: python src/model.py [--model xgboost|linear|tree|forest]  (default: all)
"""

import os

# torch and xgboost each load their own OpenMP library, which can crash on macOS; one thread avoids it
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys

import numpy as np
import pandas as pd

import decision_tree
import linear
import random_forest
import xgboost_ranker
from features import RACE, TARGET, load_data

MODELS = {"xgboost": xgboost_ranker, "linear": linear, "tree": decision_tree, "forest": random_forest}
NUM_SPLITS = 5


def split_season(season, seed):
    races = season[RACE].unique()
    np.random.default_rng(seed).shuffle(races)

    n_test = round(0.2 * len(races))
    n_dev = round(0.1 * len(races))
    n_train = len(races) - n_dev - n_test

    train = season[season[RACE].isin(races[:n_train])]
    dev = season[season[RACE].isin(races[n_train:n_train + n_dev])]
    test = season[season[RACE].isin(races[n_train + n_dev:])]
    return train, dev, test


def make_splits(df, seed):
    """Split every season 70/10/20, then combine the seasons into one train, dev and test set."""

    parts = [split_season(season, seed) for _, season in df.groupby("year")]
    return [pd.concat(part) for part in zip(*parts)]


def errors(d, scores):
    """Rank drivers by score within each race and compare to the real finishing positions."""

    predicted = d.assign(score=scores).groupby(RACE)["score"].rank(method="first")
    actual = d[TARGET]
    return {
        "RMSE": np.sqrt(np.mean((predicted - actual) ** 2)),
        "MAE": np.mean(np.abs(predicted - actual)),
    }


def pick_settings(model, splits):
    """Try every setting in model.SETTINGS and keep the one with the lowest average dev RMSE."""

    dev_rmse = []
    for settings in model.SETTINGS:
        rmse = [errors(dev, model.train(train, settings, seed)(dev))["RMSE"]
                for seed, (train, dev, _) in splits.items()]
        dev_rmse.append(np.mean(rmse))
    return model.SETTINGS[int(np.argmin(dev_rmse))]


def run(models):
    """Tune and test each model. Returns a table of test RMSE/MAE (averaged over the splits) vs. the baseline."""

    df = load_data()
    # New random seeds every run, so every season gets a different 70/10/20 split each time.
    # They're printed so a run can be repeated by hand if needed.
    seeds = [int(seed) for seed in np.random.default_rng().integers(0, 1_000_000, NUM_SPLITS)]
    print(f"Split seeds this run: {seeds}")
    splits = {seed: make_splits(df, seed) for seed in seeds}
    train, dev, test = splits[seeds[0]]
    print(f"Races: train {train[RACE].nunique()}, dev {dev[RACE].nunique()}, test {test[RACE].nunique()}")

    results = {"Qualifying baseline": [errors(test, test["start"].values) for train, dev, test in splits.values()]}
    for model in models:
        best = pick_settings(model, splits)
        print(f"{model.NAME}: settings picked on dev {best}")
        results[model.NAME] = [errors(test, model.train(train, best, seed)(test))
                               for seed, (train, _, test) in splits.items()]

    table = pd.DataFrame({name: pd.DataFrame(runs).mean() for name, runs in results.items()}).T
    baseline = table.loc["Qualifying baseline"]
    table["RMSE vs baseline %"] = (table["RMSE"] / baseline["RMSE"] - 1) * 100
    table["MAE vs baseline %"] = (table["MAE"] / baseline["MAE"] - 1) * 100
    return table


def main():
    chosen = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "all"
    models = list(MODELS.values()) if chosen == "all" else [MODELS[chosen]]

    table = run(models)
    print(f"\nTest results, averaged over {NUM_SPLITS} random splits:")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
