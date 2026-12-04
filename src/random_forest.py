"""
random_forest.py

Random forest version of the finishing-position model, compared against
the linear model from model.py on the same 5 race splits.

Run from the repo root: python src/random_forest.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import model as linear

N_TREES = 300
MAX_FEATURES = 0.33

# Picked using the validation set
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 5

DEPTHS = [4, 6, 8, None]
LEAF_SIZES = [5, 20, 50]


def get_features(feature_columns):
    # circuit one-hots are the same for every driver in a race, so they can't change the ranking
    return [c for c in feature_columns if not c.startswith("circuit_id_")]


def rank_scores(df, scores):
    return df.assign(score=scores).groupby(linear.RACE_COLUMN)["score"].rank(method="first")


def errors(df, scores):
    predicted = rank_scores(df, scores)
    return {
        "RMSE": linear.rmse(predicted, df[linear.TARGET_COLUMN]),
        "MAE": linear.mae(predicted, df[linear.TARGET_COLUMN]),
    }


def results_table(results):
    return pd.DataFrame({
        name: pd.DataFrame(runs).agg(["mean", "std"]).stack()
        for name, runs in results.items()
    }).T


def fit_forest(df, features, seed, max_depth=MAX_DEPTH, min_samples_leaf=MIN_SAMPLES_LEAF):
    """
    Train a forest on one split. Returns raw scores on val and test.
    """

    train, val, test = linear.split_by_race(df, seed)

    # DNFs are mostly random (crashes, engine failures), so only learn from drivers who finished
    train = train[train["race_is_classified"] == 1]

    mean = train[features].mean()

    forest = RandomForestRegressor(
        n_estimators=N_TREES,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=MAX_FEATURES,
        random_state=seed,
        n_jobs=-1,
    )
    forest.fit(train[features].fillna(mean), train[linear.TARGET_COLUMN])

    val_scores = forest.predict(val[features].fillna(mean))
    test_scores = forest.predict(test[features].fillna(mean))

    return val_scores, test_scores, forest


def search(df, features):
    rows = []
    for depth in DEPTHS:
        for leaf in LEAF_SIZES:
            for seed in linear.SEEDS:
                _, val, _ = linear.split_by_race(df, seed)
                val_scores, _, _ = fit_forest(df, features, seed, depth, leaf)
                rows.append({"max_depth": str(depth), "min_samples_leaf": leaf, **errors(val, val_scores)})

    table = pd.DataFrame(rows).groupby(["max_depth", "min_samples_leaf"])[["RMSE", "MAE"]].mean()
    print("Random forest search (validation, mean over seeds):")
    print(table.round(3).to_string())


def main():
    df, feature_columns = linear.load_data(linear.CSV_PATH)
    features = get_features(feature_columns)

    search(df, features)

    results = {"val": {}, "test": {}}
    importances = []

    for seed in linear.SEEDS:
        _, val, test = linear.split_by_race(df, seed)

        linear_val, linear_test = linear.fit(df, feature_columns, seed)
        forest_val, forest_test, forest = fit_forest(df, features, seed)
        importances.append(forest.feature_importances_)

        for split, d, lin, rf in [("val", val, linear_val, forest_val), ("test", test, linear_test, forest_test)]:
            methods = {
                "Qualifying baseline": d["quali_position"].values,
                "Linear": lin["score"].values,
                "Random forest": rf,
                # average the two models' scores
                "Linear + forest average": 0.5 * lin["score"].values + 0.5 * rf,
            }
            for name, scores in methods.items():
                results[split].setdefault(name, []).append(errors(d, scores))

    for split in ["val", "test"]:
        print(f"\n{split} results (mean and std over seeds):")
        print(results_table(results[split]).round(3).to_string())

    print("\nTest RMSE per seed:")
    per_seed = pd.DataFrame({name: [r["RMSE"] for r in runs] for name, runs in results["test"].items()}, index=linear.SEEDS)
    print(per_seed.round(3).to_string())

    print("\nTop 10 forest features:")
    importance = pd.Series(np.mean(importances, axis=0), index=features)
    print(importance.sort_values(ascending=False).head(10).round(3).to_string())


if __name__ == "__main__":
    main()
