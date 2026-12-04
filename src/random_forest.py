"""
random_forest.py

Random forest (many decision trees, averaged) that predicts each driver's finishing position.
"""

import itertools

from sklearn.ensemble import RandomForestRegressor

from features import FEATURES, TARGET

NAME = "Random forest"

SETTINGS = [
    {"max_depth": depth, "min_samples_leaf": leaf}
    for depth, leaf in itertools.product([4, 6, 8, None], [5, 20])
]


def train(train_df, settings, seed):
    """Returns a function that scores drivers (lower = better finish)."""

    # DNFs are mostly random (crashes, engine failures), so only learn from drivers who finished
    train_df = train_df[train_df["race_is_classified"] == 1]
    mean = train_df[FEATURES].mean()

    model = RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=seed, n_jobs=-1, **settings)
    model.fit(train_df[FEATURES].fillna(mean), train_df[TARGET])

    return lambda d: model.predict(d[FEATURES].fillna(mean))
