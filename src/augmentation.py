"""
augmentation.py

Three ways to get more training data out of the races we have:
  - sprints: sprint races are short races with their own grid and result,
    so each one is added as an extra training race
  - noise: extra copies of each training race with a little Gaussian noise
    added to the continuous features
  - pairs: every pair of drivers in a race becomes one example
    ("did A finish ahead of B?", features = A's features - B's features),
    which turns ~2,400 rows into ~45,000 pairs for a logistic regression

Augmented rows only go into training; val/test are the normal races.

Run from the repo root: python src/augmentation.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

import model as linear
import tendency
from feature_engineering import SPLITS, build_data, paired_table
from random_forest import errors

RACE = linear.RACE_COLUMN
TARGET = linear.TARGET_COLUMN

NOISE_COPIES = 2
NOISE_SCALE = 0.1  # fraction of each feature's std
PAIRWISE_C = 0.001  # picked on the validation set


def sprint_copies(train):
    sprints = train[train["is_sprint_weekend"] & train["sprint_position"].notna()].copy()

    # sprint grid of 0 means a pit lane start
    grid = sprints["sprint_grid"].replace(0, 20).astype(float)
    sprints["is_pit_lane_start"] = (sprints["sprint_grid"] == 0).astype(float)
    sprints["grid_position"] = grid
    sprints["quali_position"] = grid
    sprints["start"] = grid
    sprints["log_grid_position"] = np.log(grid)
    sprints["grid_penalty"] = 0.0
    sprints["quali_rain_x_grid"] = sprints["quali_weather_rainfall"] * grid
    sprints["quali_x_shuffle"] = grid * sprints["circuit_shuffle"]

    sprints[TARGET] = sprints["sprint_position"]
    sprints[RACE] = sprints[RACE] + "-sprint"
    return sprints


def noise_copies(train, columns, seed):
    rng = np.random.default_rng(seed)
    continuous = [c for c in columns if train[c].nunique() > 2]
    std = train[continuous].std().values

    copies = []
    for i in range(NOISE_COPIES):
        copy = train.copy()
        noise = rng.normal(0, 1, copy[continuous].shape) * NOISE_SCALE * std
        copy[continuous] = copy[continuous] + noise
        copy[RACE] = copy[RACE] + f"-noise{i}"
        copies.append(copy)
    return pd.concat(copies)


def ridge(train, d, columns):
    mean = train[columns].mean()
    std = train[columns].std().replace(0, 1).fillna(1)
    model = Ridge(alpha=10).fit((train[columns].fillna(mean) - mean) / std, train[TARGET])
    return model.predict((d[columns].fillna(mean) - mean) / std)


def pairwise_linear(train, d, columns):
    mean = train[columns].mean()
    std = train[columns].std().replace(0, 1).fillna(1)
    Z = ((train[columns].fillna(mean) - mean) / std).values
    position = train[TARGET].values

    X, y = [], []
    for rows in train.groupby(RACE).indices.values():
        a, b = np.triu_indices(len(rows), 1)
        a, b = rows[a], rows[b]
        a_ahead = (position[a] < position[b]).astype(int)

        # add each pair both ways round so the classes are balanced
        X += [Z[a] - Z[b], Z[b] - Z[a]]
        y += [a_ahead, 1 - a_ahead]

    model = LogisticRegression(C=PAIRWISE_C, fit_intercept=False, max_iter=2000)
    model.fit(np.vstack(X), np.concatenate(y))

    # higher w.x = more likely to finish ahead, so flip the sign (lower score = better)
    return -((d[columns].fillna(mean) - mean) / std).values @ model.coef_[0]


def ranker(train, d, columns, seed):
    return tendency.xgb_ranker(train, d, columns, seed)[0]


def main():
    df, _, columns = build_data()

    rows = {"val": [], "test": []}
    for split in SPLITS:
        train, val, test = linear.split_by_race(df, split)
        train = train[train["race_is_classified"] == 1]
        with_sprints = pd.concat([train, sprint_copies(train)])
        with_noise = pd.concat([train, noise_copies(train, columns, split)])

        for which, d in [("val", val), ("test", test)]:
            methods = {
                "XGB ranker": ranker(train, d, columns, split),
                "XGB ranker + sprints": ranker(with_sprints, d, columns, split),
                "XGB ranker + noise": ranker(with_noise, d, columns, split),
                "Ridge": ridge(train, d, columns),
                "Ridge + sprints": ridge(with_sprints, d, columns),
                "Ridge + noise": ridge(with_noise, d, columns),
                "Pairwise logistic (pairs)": pairwise_linear(train, d, columns),
            }
            for name, scores in methods.items():
                rows[which].append({"split": split, "method": name, **errors(d, scores)})

    for which in ["val", "test"]:
        print(f"\n{which} ({len(SPLITS)} splits):")
        print(paired_table(rows[which], "XGB ranker").round(3).to_string())


if __name__ == "__main__":
    main()
