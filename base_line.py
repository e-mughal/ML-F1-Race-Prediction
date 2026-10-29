"""Qualifying baseline for F1 finishing-order prediction.

Non-ML baseline from the project proposal: predict each driver's finishing
position by copying their qualifying position. Evaluated with global RMSE and
driver-specific RMSE, the same metrics the ML models will be scored on.

Reads the project dataset CSV (one row per driver per race). Only the columns
in REQUIRED_COLUMNS are used; any other feature columns are ignored.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

RACE_KEY = ["year", "round"]
REQUIRED_COLUMNS = [*RACE_KEY, "driver", "quali_position", "race_position"]
NUMERIC_COLUMNS = ["quali_position", "race_position"]

logger = logging.getLogger(__name__)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the columns the baseline needs from the dataset CSV.

    Rows without a race position cannot be scored and are dropped. A missing
    qualifying position is kept as NaN.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset {path} is missing required columns: {missing}")

    rows = data[REQUIRED_COLUMNS].astype({column: float for column in NUMERIC_COLUMNS})
    scored = rows.dropna(subset=["race_position"])
    dropped = len(rows) - len(scored)
    if dropped:
        logger.warning("Dropped %d rows without a race_position", dropped)
    return scored.reset_index(drop=True)


def predict_from_qualifying(rows: pd.DataFrame) -> pd.DataFrame:
    """Predict finishing order by copying qualifying order within each race.

    Qualifying positions are re-ranked to 1..N among the drivers in the race,
    so a non-starter does not leave a gap. Drivers without a qualifying
    position are placed at the back.
    """
    predicted = rows.groupby(RACE_KEY)["quali_position"].rank(
        method="first", na_option="bottom"
    )
    return rows.assign(predicted_position=predicted.astype(int))


def global_rmse(rows: pd.DataFrame) -> float:
    """RMSE between predicted and actual finishing positions over all rows."""
    errors = rows["predicted_position"] - rows["race_position"]
    return float(np.sqrt(np.mean(np.square(errors))))


def driver_rmse(rows: pd.DataFrame) -> pd.DataFrame:
    """RMSE per driver, with race count, sorted from best to worst."""
    squared_errors = rows.assign(
        squared_error=np.square(rows["predicted_position"] - rows["race_position"])
    )
    per_driver = squared_errors.groupby("driver").agg(
        rmse=("squared_error", lambda s: float(np.sqrt(s.mean()))),
        races=("squared_error", "size"),
    )
    return per_driver.sort_values("rmse").reset_index()


def report(rows: pd.DataFrame) -> None:
    """Log the baseline's global and driver-specific RMSE."""
    races = rows[RACE_KEY].drop_duplicates().shape[0]
    logger.info("Evaluated %d races, %d driver results", races, len(rows))
    logger.info("Global RMSE (qualifying baseline): %.3f positions", global_rmse(rows))
    logger.info("Driver-specific RMSE:\n%s", driver_rmse(rows).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="Dataset CSV, one row per driver per race")
    parser.add_argument("--output", type=Path, help="Optional CSV path for per-driver predictions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    predictions = predict_from_qualifying(load_dataset(args.data))
    report(predictions)
    if args.output:
        predictions.to_csv(args.output, index=False)
        logger.info("Wrote predictions to %s", args.output)


if __name__ == "__main__":
    main()
