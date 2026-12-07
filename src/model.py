"""
model.py

Trains and tests the models against the qualifying-order baseline.

  1. each season's races are shuffled and split 70/10/20 into train/dev/test;
     the seasons are then combined into one train, dev and test set
  2. each model's settings are picked on the dev set
  3. each model is trained with those settings and scored once on the test set

Repeated for 5 splits and averaged. The split seeds are fixed (SEEDS) so every run gives the same results.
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
# Five hand-picked split seeds, fixed so every run gives the same splits and results
SEEDS = [7, 42, 123, 2024, 31415]
NUM_SPLITS = len(SEEDS)


def split_season(season, seed):
    races = np.array(season[RACE].unique())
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


def predict_positions(d, scores):
    """Rank drivers by score within each race (1 = predicted winner)."""

    return d.assign(score=scores).groupby(RACE)["score"].rank(method="first")


def errors(d, scores):
    """Rank drivers by score within each race and compare to the real finishing positions."""

    predicted = predict_positions(d, scores)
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


def run(models, return_predictions=False):
    """Tune and test each model. Returns a table of test RMSE/MAE (averaged over the splits) vs. the baseline.
    With return_predictions=True, also returns every test prediction (one row per driver, race and split)."""

    df = load_data()
    print(f"Split seeds: {SEEDS}")
    splits = {seed: make_splits(df, seed) for seed in SEEDS}
    train, dev, test = splits[SEEDS[0]]
    print(f"Races: train {train[RACE].nunique()}, dev {dev[RACE].nunique()}, test {test[RACE].nunique()}")

    # one table per split with the actual and predicted position of every test driver
    predictions = {seed: test[[RACE, "driver", TARGET, "race_is_classified"]].assign(seed=seed)
                   for seed, (_, _, test) in splits.items()}
    for seed, (_, _, test) in splits.items():
        predictions[seed]["Qualifying baseline"] = predict_positions(test, test["start"].values)

    results = {"Qualifying baseline": [errors(test, test["start"].values) for train, dev, test in splits.values()]}
    for model in models:
        best = pick_settings(model, splits)
        print(f"{model.NAME}: settings picked on dev {best}")
        results[model.NAME] = []
        for seed, (train, _, test) in splits.items():
            scores = model.train(train, best, seed)(test)
            results[model.NAME].append(errors(test, scores))
            predictions[seed][model.NAME] = predict_positions(test, scores)

    table = pd.DataFrame({name: pd.DataFrame(runs).mean() for name, runs in results.items()}).T
    baseline = table.loc["Qualifying baseline"]
    table["RMSE vs baseline %"] = (table["RMSE"] / baseline["RMSE"] - 1) * 100
    table["MAE vs baseline %"] = (table["MAE"] / baseline["MAE"] - 1) * 100
    if return_predictions:
        return table, pd.concat(predictions.values(), ignore_index=True)
    return table


def main():
    chosen = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "all"
    models = list(MODELS.values()) if chosen == "all" else [MODELS[chosen]]

    table = run(models)
    print(f"\nTest results, averaged over {NUM_SPLITS} splits (seeds {SEEDS}):")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
