"""
xgboost_ranker.py

XGBoost ranker: learns which driver in each race should finish ahead of which.
"""

import itertools

import xgboost as xgb

from features import FEATURES, RACE, TARGET

NAME = "XGBoost ranker"

SETTINGS = [
    {"learning_rate": lr, "n_estimators": n, "max_depth": depth}
    for lr, n, depth in itertools.product([0.02, 0.05], [100, 300], [2, 3])
]


def train(train_df, settings, seed):
    """Returns a function that scores drivers (lower = better finish)."""

    # DNFs are mostly random (crashes, engine failures), so only learn from drivers who finished
    train_df = train_df[train_df["race_is_classified"] == 1].sort_values(RACE)
    mean = train_df[FEATURES].mean()

    # Higher label = better finish (P1 = 20); the ranker needs each race's rows grouped together
    relevance = (21 - train_df[TARGET]).clip(lower=0)
    race_sizes = train_df.groupby(RACE, sort=False).size().values

    model = xgb.XGBRanker(objective="rank:pairwise", subsample=0.8, colsample_bytree=0.8,
                          random_state=seed, **settings)
    model.fit(train_df[FEATURES].fillna(mean), relevance, group=race_sizes)

    score = lambda d: -model.predict(d[FEATURES].fillna(mean))
    score.model = model  # kept so analysis.py can read the feature importances
    return score
