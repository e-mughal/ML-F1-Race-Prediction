"""
boosted_trees.py

Gradient boosted trees for finishing position:
  - HistGradientBoostingRegressor (sklearn): predicts the position directly
  - XGBRanker (xgboost): learns to order drivers within a race (pairwise ranking loss)

Compared against the qualifying baseline, the linear model and the random
forest on the same 5 race splits.

Run from the repo root: python src/boosted_trees.py
"""

import os

# torch and xgboost each ship their own OpenMP, which can crash on macOS when both run threads
os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools

import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor

import model as linear
from random_forest import errors, fit_forest, get_features, rank_scores, results_table

LEARNING_RATES = [0.02, 0.05]
N_ROUNDS = [100, 300]
DEPTHS = [2, 3]


def make_model(name, learning_rate, n_rounds, depth, seed):
    if name == "hgb":
        return HistGradientBoostingRegressor(
            learning_rate=learning_rate,
            max_iter=n_rounds,
            max_depth=depth,
            min_samples_leaf=40,
            random_state=seed,
        )
    return xgb.XGBRanker(
        objective="rank:pairwise",
        learning_rate=learning_rate,
        n_estimators=n_rounds,
        max_depth=depth,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
    )


def fit_boosted(df, features, seed, name, learning_rate, n_rounds, depth):
    """
    Train on one split. Returns scores on val and test (lower = better finish).
    """

    train, val, test = linear.split_by_race(df, seed)

    # only learn from drivers who finished (DNFs are mostly random)
    train = train[train["race_is_classified"] == 1]

    # the ranker needs each race's rows next to each other
    train = train.sort_values(linear.RACE_COLUMN)
    mean = train[features].mean()
    X_train = train[features].fillna(mean)

    model = make_model(name, learning_rate, n_rounds, depth, seed)

    if name == "hgb":
        model.fit(X_train, train[linear.TARGET_COLUMN])
        sign = 1
    else:
        # ranker wants "higher label = better", so P1 gets 20, P20 gets 1
        relevance = (21 - train[linear.TARGET_COLUMN]).clip(lower=0)
        race_sizes = train.groupby(linear.RACE_COLUMN, sort=False).size().values
        model.fit(X_train, relevance, group=race_sizes)
        sign = -1

    val_scores = sign * model.predict(val[features].fillna(mean))
    test_scores = sign * model.predict(test[features].fillna(mean))

    return val_scores, test_scores


def search(df, features, name):
    rows = []
    for lr, n, depth in itertools.product(LEARNING_RATES, N_ROUNDS, DEPTHS):
        for seed in linear.SEEDS:
            _, val, _ = linear.split_by_race(df, seed)
            val_scores, _ = fit_boosted(df, features, seed, name, lr, n, depth)
            rows.append({"learning_rate": lr, "rounds": n, "depth": depth, **errors(val, val_scores)})

    table = pd.DataFrame(rows).groupby(["learning_rate", "rounds", "depth"])[["RMSE", "MAE"]].mean()
    print(f"\n{name} search (validation, mean over seeds):")
    print(table.round(3).to_string())

    best = table["RMSE"].idxmin()
    print(f"Chosen: learning_rate={best[0]}, rounds={best[1]}, depth={best[2]}")
    return best


def main():
    df, feature_columns = linear.load_data(linear.CSV_PATH)
    features = get_features(feature_columns)

    best_hgb = search(df, features, "hgb")
    best_xgb = search(df, features, "xgb")

    results = {}
    for seed in linear.SEEDS:
        _, _, test = linear.split_by_race(df, seed)

        _, linear_test = linear.fit(df, feature_columns, seed)
        _, forest_test, _ = fit_forest(df, features, seed)
        _, hgb_test = fit_boosted(df, features, seed, "hgb", *best_hgb)
        _, xgb_test = fit_boosted(df, features, seed, "xgb", *best_xgb)

        methods = {
            "Qualifying baseline": test["quali_position"].values,
            "Linear": linear_test["score"].values,
            "Random forest": forest_test,
            "HistGradientBoosting": hgb_test,
            "XGBoost ranker": xgb_test,
        }

        # average each driver's predicted position from the four models
        # (positions instead of raw scores, since the ranker's scores are on a different scale)
        positions = [rank_scores(test, methods[m]) for m in ["Linear", "Random forest", "HistGradientBoosting", "XGBoost ranker"]]
        methods["Average of 4 models"] = sum(positions).values / 4

        for name, scores in methods.items():
            results.setdefault(name, []).append(errors(test, scores))

    print("\nTest results (mean and std over seeds):")
    print(results_table(results).round(3).to_string())

    print("\nTest RMSE per seed:")
    per_seed = pd.DataFrame({name: [r["RMSE"] for r in runs] for name, runs in results.items()}, index=linear.SEEDS)
    print(per_seed.round(3).to_string())


if __name__ == "__main__":
    main()
