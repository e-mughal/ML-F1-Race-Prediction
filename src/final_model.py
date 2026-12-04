"""
final_model.py

Best model we found: average the predicted positions of 4 models
(picked using the validation splits):
  - XGB ranker with the tendency features
  - XGB ranker with tendency + form features, trained with noise copies
  - random forest with the tendency features
  - ridge regression with the tendency features

Compared against the qualifying baseline and the original linear model on
20 race splits. Also shows how much of the error comes from DNFs.

Run from the repo root: python src/final_model.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import model as linear
import tendency
from augmentation import noise_copies, ridge
from feature_engineering import FEATURE_GROUPS, SPLITS, build_data, paired_table
from random_forest import errors, rank_scores

RACE = linear.RACE_COLUMN
TARGET = linear.TARGET_COLUMN


def forest(train, d, columns, seed):
    mean = train[columns].mean()
    model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, max_features=0.33,
                                  random_state=seed, n_jobs=-1)
    model.fit(train[columns].fillna(mean), train[TARGET])
    return model.predict(d[columns].fillna(mean))


def ensemble(train, d, columns, seed):
    with_form = columns + FEATURE_GROUPS["form"]
    with_noise = pd.concat([train, noise_copies(train, with_form, seed)])

    scores = [
        tendency.xgb_ranker(train, d, columns, seed)[0],
        tendency.xgb_ranker(with_noise, d, with_form, seed)[0],
        forest(train, d, columns, seed),
        ridge(train, d, columns),
    ]
    # average positions, not raw scores, since each model's scores are on a different scale
    return sum(rank_scores(d, s).values for s in scores) / len(scores)


def dnf_breakdown(d, scores):
    predicted = rank_scores(d, scores)
    squared_error = (predicted - d[TARGET]) ** 2
    dnf = d["race_is_classified"] == 0

    # if we somehow knew who would retire: put them at the back in their real order
    oracle = d.assign(score=np.where(dnf, 1000 + d[TARGET], scores))
    oracle_positions = oracle.groupby(RACE)["score"].rank(method="first")

    return {
        "DNF share of rows": dnf.mean(),
        "DNF share of squared error": squared_error[dnf].sum() / squared_error.sum(),
        "RMSE": np.sqrt(squared_error.mean()),
        "RMSE if DNFs were known": linear.rmse(oracle_positions, d[TARGET]),
    }


def main():
    df, feature_columns, columns = build_data()

    rows = {"val": [], "test": []}
    breakdown = []
    for split in SPLITS:
        train, val, test = linear.split_by_race(df, split)
        finished = train[train["race_is_classified"] == 1]
        linear_val, linear_test = linear.fit(df, feature_columns, split)

        for which, d, lin in [("val", val, linear_val), ("test", test, linear_test)]:
            final = ensemble(finished, d, columns, split)
            methods = {
                "Qualifying baseline": d["start"].values,
                "Linear (original)": lin["score"].values,
                "XGB ranker (tendency)": tendency.xgb_ranker(finished, d, columns, split)[0],
                "Final ensemble": final,
            }
            for name, scores in methods.items():
                rows[which].append({"split": split, "method": name, **errors(d, scores)})
            if which == "test":
                breakdown.append(dnf_breakdown(d, final))

    for which in ["val", "test"]:
        print(f"\n{which} ({len(SPLITS)} splits), compared to qualifying:")
        print(paired_table(rows[which], "Qualifying baseline").round(3).to_string())

    print("\nTest, compared to the original linear model:")
    print(paired_table(rows["test"], "Linear (original)").round(3).to_string())

    print("\nWhere the final model's test error comes from:")
    print(pd.DataFrame(breakdown).mean().round(3).to_string())


if __name__ == "__main__":
    main()
