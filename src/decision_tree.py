"""
decision_tree.py

Single decision tree for finishing position, compared against the
qualifying baseline and the linear model on the same 5 race splits.

Run from the repo root: python src/decision_tree.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, plot_tree

import model as linear
from random_forest import errors, get_features, results_table

DEPTHS = [2, 3, 4, 5, 6, 8]
LEAF_SIZES = [20, 50, 100]


def fit_tree(df, features, seed, max_depth, min_samples_leaf):
    train, val, test = linear.split_by_race(df, seed)

    # only learn from drivers who finished (DNFs are mostly random)
    train = train[train["race_is_classified"] == 1]
    mean = train[features].mean()

    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=seed)
    tree.fit(train[features].fillna(mean), train[linear.TARGET_COLUMN])

    return tree.predict(val[features].fillna(mean)), tree.predict(test[features].fillna(mean)), tree


def main():
    df, feature_columns = linear.load_data(linear.CSV_PATH)
    features = get_features(feature_columns)

    # 1. Pick depth and leaf size on the validation set
    rows = []
    for depth in DEPTHS:
        for leaf in LEAF_SIZES:
            for seed in linear.SEEDS:
                _, val, _ = linear.split_by_race(df, seed)
                val_scores, _, _ = fit_tree(df, features, seed, depth, leaf)
                rows.append({"max_depth": depth, "min_samples_leaf": leaf, **errors(val, val_scores)})

    search = pd.DataFrame(rows).groupby(["max_depth", "min_samples_leaf"])[["RMSE", "MAE"]].mean()
    print("Decision tree search (validation, mean over seeds):")
    print(search.round(3).to_string())

    best_depth, best_leaf = search["RMSE"].idxmin()
    print(f"\nChosen: max_depth={best_depth}, min_samples_leaf={best_leaf}")

    # 2. Compare on the test set
    results = {"Qualifying baseline": [], "Linear": [], "Decision tree": []}
    for seed in linear.SEEDS:
        _, _, test = linear.split_by_race(df, seed)
        _, linear_test = linear.fit(df, feature_columns, seed)
        _, tree_test, _ = fit_tree(df, features, seed, best_depth, best_leaf)

        results["Qualifying baseline"].append(errors(test, test["quali_position"].values))
        results["Linear"].append(errors(test, linear_test["score"].values))
        results["Decision tree"].append(errors(test, tree_test))

    print("\nTest results (mean and std over seeds):")
    print(results_table(results).round(3).to_string())

    plot_small_tree(df, features)
    print(f"\nSaved {linear.FIGURE_DIR}/decision_tree.png")


def plot_small_tree(df, features):
    # depth-3 tree on seed 0, just to see what the splits look like
    _, _, tree = fit_tree(df, features, 0, 3, 50)

    os.makedirs(linear.FIGURE_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(tree, feature_names=features, filled=True, rounded=True, impurity=False,
              precision=1, fontsize=8, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(linear.FIGURE_DIR, "decision_tree.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
