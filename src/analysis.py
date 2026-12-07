"""
analysis.py

Prints the extra numbers used in the report, with the same fixed seeds as model.py:
  1. dev-set results for every setting of every model (hyperparameter tuning)
  2. extra test metrics: std over splits, finisher / DNF errors, winner accuracy, DNF share of squared error
  3. XGBoost feature importance (share of total gain, averaged over the splits)
  4. where XGBoost beats the qualifying baseline (by starting position and by season)
  5. a random sample of 40 large dev-set errors of XGBoost, grouped by likely cause

Run from the repo root after src/plots.py: python src/analysis.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import model
import xgboost_ranker
from features import FEATURES, RACE, TARGET, TENDENCY_FEATURES, load_data

PREDICTIONS = "figures/test_predictions.csv"


def dev_tuning(splits):
    print("\n1. Dev results (average over splits)")
    for m in model.MODELS.values():
        rows = []
        for settings in m.SETTINGS:
            errs = [model.errors(dev, m.train(train, settings, seed)(dev)) for seed, (train, dev, _) in splits.items()]
            rows.append({**settings, **pd.DataFrame(errs).mean().to_dict()})
        table = pd.DataFrame(rows)
        print(f"\n{m.NAME}:")
        print(table.round(3).to_string(index=False))
    baseline = [model.errors(dev, dev["start"].values) for _, dev, _ in splits.values()]
    print(f"\nQualifying baseline dev: {pd.DataFrame(baseline).mean().round(3).to_dict()}")


def test_details(preds):
    print("\n2. Test details (pooled predictions from all splits)")
    names = [c for c in preds.columns if c not in (RACE, "driver", TARGET, "race_is_classified", "seed")]
    finished = preds["race_is_classified"] == 1
    rows = {}
    for name in names:
        e = preds[name] - preds[TARGET]
        per_split = preds.assign(e=e).groupby("seed")["e"]
        winners = preds[preds[name] == 1]
        rows[name] = {
            "RMSE std": per_split.apply(lambda x: np.sqrt((x ** 2).mean())).std(),
            "MAE std": per_split.apply(lambda x: x.abs().mean()).std(),
            "Fin RMSE": np.sqrt((e[finished] ** 2).mean()),
            "Fin MAE": e[finished].abs().mean(),
            "DNF MAE": e[~finished].abs().mean(),
            "Win %": 100 * (winners[TARGET] == 1).mean(),
            "DNF share of sq. error %": 100 * (e[~finished] ** 2).sum() / (e ** 2).sum(),
            "median error": e.median(),
            "predicted ahead %": 100 * (e < 0).mean(),
            "predicted behind %": 100 * (e > 0).mean(),
            "|error| >= 10 %": 100 * (e.abs() >= 10).mean(),
        }
    print(pd.DataFrame(rows).T.round(3).to_string())
    print(f"Test rows per method: {len(preds)}, DNF rate {100 * (~finished).mean():.1f}%")


def feature_importance(splits, settings):
    print("\n3. XGBoost feature importance (share of total gain)")
    shares = []
    for seed, (train, _, _) in splits.items():
        booster = xgboost_ranker.train(train, settings, seed).model.get_booster()
        gain = pd.Series(booster.get_score(importance_type="total_gain")).reindex(FEATURES).fillna(0)
        shares.append(gain / gain.sum())
    share = pd.concat(shares, axis=1).mean(axis=1).sort_values(ascending=False)
    print((100 * share.head(10)).round(1).to_string())
    print(f"Tendency features in total: {100 * share[TENDENCY_FEATURES].sum():.1f}%")
    print(f"Practice ranks: {(100 * share[['fp1_rank', 'fp2_rank', 'fp3_rank']]).round(1).to_dict()}")


def where_it_helps(preds, df):
    print("\n4. Where XGBoost beats the baseline (test)")
    start = df.set_index([RACE, "driver"])["start"]
    preds = preds.join(start, on=[RACE, "driver"])
    base = (preds["Qualifying baseline"] - preds[TARGET]).abs()
    xgb = (preds["XGBoost ranker"] - preds[TARGET]).abs()
    changed = preds["Qualifying baseline"] != preds["XGBoost ranker"]
    print(f"XGBoost changes the qualifying order for {100 * changed.mean():.0f}% of rows; "
          f"closer {100 * (xgb < base)[changed].mean():.0f}%, further {100 * (xgb > base)[changed].mean():.0f}%")
    finished = preds["race_is_classified"] == 1
    buckets = pd.cut(preds["start"], [0, 3, 10, 15, 30], labels=["1-3", "4-10", "11-15", "16+"])
    table = pd.DataFrame({"baseline MAE": base, "XGBoost MAE": xgb})[finished].groupby(buckets[finished]).mean()
    print("Finishers by starting position:\n" + table.round(2).to_string())
    year = preds[RACE].str[:4]
    table = pd.DataFrame({"baseline MAE": base, "XGBoost MAE": xgb}).groupby(year).mean()
    print("All drivers by season:\n" + table.round(2).to_string())


def error_sample(splits, settings):
    print("\n5. Sample of 40 large dev errors (XGBoost, |error| >= 3)")
    rows = []
    for seed, (train, dev, _) in splits.items():
        scores = xgboost_ranker.train(train, settings, seed)(dev)
        rows.append(dev.assign(pred=model.predict_positions(dev, scores), seed=seed))
    dev = pd.concat(rows, ignore_index=True)
    dev["error"] = dev["pred"] - dev[TARGET]
    dnf = dev["race_is_classified"] == 0
    print(f"Pooled dev rows: {len(dev)} from {dev[RACE].nunique()} races; DNF share {100 * dnf.mean():.1f}%, "
          f"DNF share of squared error {100 * (dev['error'] ** 2)[dnf].sum() / (dev['error'] ** 2).sum():.1f}%")

    def cause(r):
        # checked in this order: retirement, retirements ahead, rain, otherwise pace/strategy
        if r["race_is_classified"] == 0:
            return "retired"
        race = dev[(dev[RACE] == r[RACE]) & (dev["seed"] == r["seed"])]
        dnf_ahead = ((race["pred"] < r["pred"]) & (race["race_is_classified"] == 0)).sum()
        if r["error"] > 0 and dnf_ahead >= 2:
            return "gained from retirements ahead"
        if r["quali_weather_rainfall"] > 0 or r["race_weather_rainfall"] > 0:
            return "wet or mixed weekend"
        return "dry race pace / strategy"

    big = dev[dev["error"].abs() >= 3].sample(40, random_state=0)
    print(big.apply(cause, axis=1).value_counts().to_string())


def main():
    df = load_data()
    splits = {seed: model.make_splits(df, seed) for seed in model.SEEDS}
    preds = pd.read_csv(PREDICTIONS)
    best = model.pick_settings(xgboost_ranker, splits)

    dev_tuning(splits)
    test_details(preds)
    feature_importance(splits, best)
    where_it_helps(preds, df)
    error_sample(splits, best)


if __name__ == "__main__":
    main()
