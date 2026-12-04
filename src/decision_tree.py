"""
decision_tree.py

Single decision tree that predicts each driver's finishing position.
"""

import itertools

from sklearn.tree import DecisionTreeRegressor

from features import FEATURES, TARGET

NAME = "Decision tree"

SETTINGS = [
    {"max_depth": depth, "min_samples_leaf": leaf}
    for depth, leaf in itertools.product([2, 3, 4, 5, 6, 8], [20, 50, 100])
]


def train(train_df, settings, seed):
    """Returns a function that scores drivers (lower = better finish)."""

    # DNFs are mostly random (crashes, engine failures), so only learn from drivers who finished
    train_df = train_df[train_df["race_is_classified"] == 1]
    mean = train_df[FEATURES].mean()

    model = DecisionTreeRegressor(random_state=seed, **settings)
    model.fit(train_df[FEATURES].fillna(mean), train_df[TARGET])

    return lambda d: model.predict(d[FEATURES].fillna(mean))
