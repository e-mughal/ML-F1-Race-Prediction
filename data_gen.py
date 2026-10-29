"""Build the F1 race-prediction dataset with the FastF1 API.

One row per driver per race. Columns are features known before the race
starts, plus target columns (prefixed ``race_``) describing the result:

* Race context: season, round, circuit, location, sprint weekend flag.
* Driver/team: code, name, nationality, age, team.
* Qualifying: position, Q1/Q2/Q3 times, gap to pole, starting grid.
* Sprint (sprint weekends only; it runs before the Grand Prix).
* Free practice FP1-FP3: best-lap rank, gap to fastest, laps run.
* Weather: qualifying conditions, and race-day conditions as a stand-in for
  the race-day forecast.
* Form: championship points/standing before the weekend for driver and
  team, rolling results over recent races, last result at this circuit.

Results come from FastF1's Ergast (Jolpica) interface. Practice laps and
weather come from F1 live timing, which requires an F1 account: set
F1_USERNAME and F1_PASSWORD in the environment or in a .env file,
otherwise those columns are left empty.

Each finished season is checkpointed to ``--checkpoint-dir`` and the output
CSV is rewritten after every season, so an interrupted run keeps its
progress and a rerun resumes from the first unfinished season.
"""

import argparse
import logging
import os
import time
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastf1.ergast import Ergast
from fastf1.exceptions import RateLimitExceededError

DEFAULT_START_YEAR = 2018
DEFAULT_END_YEAR = 2025
DEFAULT_OUTPUT = Path("data/f1_dataset.csv")
DEFAULT_CACHE_DIR = Path(".fastf1_cache")
DEFAULT_CHECKPOINT_DIR = Path("data/seasons")
ERGAST_PAGE_LIMIT = 100
PRACTICE_SESSIONS = ("FP1", "FP2", "FP3")
FORM_WINDOW = 5
DAYS_PER_YEAR = 365.25
RATE_LIMIT_WAIT_SECONDS = 300
RATE_LIMIT_RETRIES = 15  # enough to outlast FastF1's one-hour window
CREDENTIAL_ENV_VARS = ("F1_USERNAME", "F1_PASSWORD")
WEATHER_COLUMNS = {
    "AirTemp": "air_temp",
    "TrackTemp": "track_temp",
    "Humidity": "humidity",
    "Pressure": "pressure",
    "WindSpeed": "wind_speed",
}
RACE_KEY = ["year", "round"]

logger = logging.getLogger(__name__)


def to_seconds(values: pd.Series) -> pd.Series:
    """Convert a Series of timedeltas (or NaT) to float seconds."""
    return pd.to_timedelta(values).dt.total_seconds()


def is_classified(status: pd.Series) -> pd.Series:
    """True when a race status means the driver was running at the finish."""
    text = status.fillna("").astype(str)
    return text.eq("Finished") | text.str.startswith("+") | text.eq("Lapped")


def next_page(response):
    """The following Ergast result page, or None after the last one."""
    try:
        return response.get_next_result_page()
    except ValueError:  # FastF1 signals the last page this way
        return None


def flatten_response(response) -> pd.DataFrame:
    """Join every page of an Ergast multi-response into one flat frame.

    Each page has a ``description`` frame (one row per race) and a matching
    ``content`` list (one results frame per race). Race fields are copied
    onto every result row.
    """
    frames = []
    while response is not None:
        for (_, race), results in zip(response.description.iterrows(), response.content):
            frames.append(results.assign(**race.to_dict()))
        response = next_page(response)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def retry_on_rate_limit(fetch, description: str):
    """Call ``fetch()``, waiting out FastF1's hourly rate limit between attempts.

    Raises RateLimitExceededError if the limit outlasts every retry.
    """
    for attempt in range(1, RATE_LIMIT_RETRIES + 1):
        try:
            return fetch()
        except RateLimitExceededError as error:
            if attempt == RATE_LIMIT_RETRIES:
                raise
            logger.info(
                "Rate limit hit (%s) while fetching %s, waiting %ds (attempt %d/%d)",
                error, description, RATE_LIMIT_WAIT_SECONDS, attempt, RATE_LIMIT_RETRIES,
            )
            time.sleep(RATE_LIMIT_WAIT_SECONDS)


def fetch_season_results(ergast: Ergast, year: int) -> dict:
    """Fetch race, qualifying and sprint results for every round of a season."""
    requests = {
        "race": ergast.get_race_results,
        "quali": ergast.get_qualifying_results,
        "sprint": ergast.get_sprint_results,
    }
    return {
        kind: retry_on_rate_limit(
            lambda get=get: flatten_response(get(season=year)), f"{year} {kind} results"
        )
        for kind, get in requests.items()
    }


def race_rows(race: pd.DataFrame) -> pd.DataFrame:
    """Race context, driver, grid and target columns from race results."""
    race_date = pd.to_datetime(race["raceDate"])
    field_size = race.groupby(["season", "round"])["driverId"].transform("size")
    is_pit_lane_start = race["grid"].eq(0)
    return pd.DataFrame({
        "year": race["season"].astype(int),
        "round": race["round"].astype(int),
        "event_name": race["raceName"],
        "race_date": race_date.dt.date,
        "circuit_id": race["circuitId"],
        "circuit_name": race["circuitName"],
        "locality": race["locality"],
        "country": race["country"],
        "circuit_lat": race["lat"],
        "circuit_long": race["long"],
        "driver": race["driverCode"].fillna(race["driverId"]),
        "driver_id": race["driverId"],
        "driver_number": race["number"],
        "driver_name": race["givenName"] + " " + race["familyName"],
        "driver_nationality": race["driverNationality"],
        "driver_age": (race_date - pd.to_datetime(race["dateOfBirth"])).dt.days / DAYS_PER_YEAR,
        "team": race["constructorName"],
        "team_id": race["constructorId"],
        "grid_position": race["grid"].where(~is_pit_lane_start, field_size),
        "is_pit_lane_start": is_pit_lane_start,
        "race_position": race["position"],
        "race_points": race["points"],
        "race_status": race["status"],
        "race_is_classified": is_classified(race["status"]),
    })


def quali_rows(quali: pd.DataFrame) -> pd.DataFrame:
    """Qualifying position, session times and gap to pole per driver."""
    if quali.empty:
        return pd.DataFrame(columns=[*RACE_KEY, "driver_id"]).astype({"year": int, "round": int})
    times = {f"q{n}_time": to_seconds(quali[f"Q{n}"]) for n in (1, 2, 3)}
    best = pd.DataFrame(times).min(axis=1)
    frame = pd.DataFrame({
        "year": quali["season"].astype(int),
        "round": quali["round"].astype(int),
        "driver_id": quali["driverId"],
        "quali_position": quali["position"],
        **times,
        "quali_best_time": best,
    })
    pole = frame.groupby(RACE_KEY)["quali_best_time"].transform("min")
    return frame.assign(
        quali_gap_to_pole=frame["quali_best_time"] - pole,
        quali_gap_to_pole_pct=(frame["quali_best_time"] / pole - 1) * 100,
    )


def sprint_rows(sprint: pd.DataFrame) -> pd.DataFrame:
    """Sprint grid, finishing position and points per driver."""
    if sprint.empty:
        columns = [*RACE_KEY, "driver_id", "sprint_grid", "sprint_position", "sprint_points"]
        return pd.DataFrame(columns=columns).astype({"year": int, "round": int})
    return pd.DataFrame({
        "year": sprint["season"].astype(int),
        "round": sprint["round"].astype(int),
        "driver_id": sprint["driverId"],
        "sprint_grid": sprint["grid"],
        "sprint_position": sprint["position"],
        "sprint_points": sprint["points"],
    })


def build_results_frame(results: dict) -> pd.DataFrame:
    """Merge race, qualifying and sprint results into one row per driver-race."""
    sprint = sprint_rows(results["sprint"])
    sprint_rounds = set(zip(sprint["year"], sprint["round"]))
    rows = (
        race_rows(results["race"])
        .merge(quali_rows(results["quali"]), on=[*RACE_KEY, "driver_id"], how="left")
        .merge(sprint, on=[*RACE_KEY, "driver_id"], how="left")
    )
    is_sprint = [(y, r) in sprint_rounds for y, r in zip(rows["year"], rows["round"])]
    return rows.assign(
        is_sprint_weekend=is_sprint,
        sprint_points=pd.to_numeric(rows["sprint_points"]).fillna(0.0),
    )


def standings_before(rows: pd.DataFrame, entity: str, prefix: str) -> pd.DataFrame:
    """Season points and standing for ``entity`` before each race weekend.

    Points include races and sprints from earlier rounds of the same season.
    Returns one row per (year, round, entity).
    """
    weekend = (
        rows.assign(weekend_points=rows["race_points"] + rows["sprint_points"])
        .groupby([*RACE_KEY, entity], as_index=False)["weekend_points"].sum()
        .sort_values([*RACE_KEY, entity])
    )
    season_total = weekend.groupby(["year", entity])["weekend_points"].cumsum()
    points_before = season_total - weekend["weekend_points"]
    standing = (
        weekend.assign(points_before=points_before)
        .groupby(RACE_KEY)["points_before"].rank(method="min", ascending=False)
    )
    return pd.DataFrame({
        "year": weekend["year"],
        "round": weekend["round"],
        entity: weekend[entity],
        f"{prefix}_points_before": points_before,
        f"{prefix}_standing_before": standing,
    })


def rolling_form(rows: pd.DataFrame) -> pd.DataFrame:
    """Driver form from earlier races only (shifted so the current race is excluded)."""
    ordered = rows.sort_values([*RACE_KEY]).reset_index(drop=True)
    history = ordered.assign(is_dnf=(~ordered["race_is_classified"]).astype(float))
    by_driver = history.groupby("driver_id")

    def recent_mean(column: str) -> pd.Series:
        return by_driver[column].transform(
            lambda s: s.shift().rolling(FORM_WINDOW, min_periods=1).mean()
        )

    at_circuit = history.groupby(["driver_id", "circuit_id"])["race_position"]
    return ordered.assign(
        driver_races_before=by_driver.cumcount(),
        driver_avg_finish_last5=recent_mean("race_position"),
        driver_avg_grid_last5=recent_mean("grid_position"),
        driver_avg_points_last5=recent_mean("race_points"),
        driver_dnf_rate_last5=recent_mean("is_dnf"),
        driver_prev_finish_at_circuit=at_circuit.shift(),
    )


def add_form_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Add championship standings and rolling form computed from prior races."""
    return (
        rolling_form(rows)
        .merge(standings_before(rows, "driver_id", "driver"), on=[*RACE_KEY, "driver_id"])
        .merge(standings_before(rows, "team_id", "team"), on=[*RACE_KEY, "team_id"])
        .sort_values([*RACE_KEY, "grid_position"])
        .reset_index(drop=True)
    )


def practice_features(laps: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Best-lap rank, gap to fastest and lap count per driver for one session.

    Laps deleted by race control (e.g. for track limits) are not counted.
    """
    is_deleted = laps.get("Deleted", pd.Series(False, index=laps.index)).eq(True)
    timed = laps[~is_deleted].dropna(subset=["LapTime"])
    if timed.empty:
        return pd.DataFrame(columns=["driver"])
    best = timed.groupby("Driver")["LapTime"].min().pipe(to_seconds)
    return pd.DataFrame({
        "driver": best.index,
        f"{prefix}_rank": best.rank(method="min").to_numpy(),
        f"{prefix}_best_time": best.to_numpy(),
        f"{prefix}_gap_to_fastest": (best - best.min()).to_numpy(),
        f"{prefix}_laps": laps.groupby("Driver").size().reindex(best.index).to_numpy(),
    })


def weather_features(weather: pd.DataFrame, prefix: str) -> dict:
    """Mean session conditions and whether any rain fell."""
    if weather is None or weather.empty:
        return {}
    means = {f"{prefix}_{name}": weather[col].mean() for col, name in WEATHER_COLUMNS.items()}
    return {**means, f"{prefix}_rainfall": float(weather["Rainfall"].astype(bool).any())}


def load_session(year: int, round_number: int, identifier: str, *, laps: bool):
    """Load a live-timing session, or return None when it is unavailable.

    Race control messages are loaded with laps so deleted laps are flagged.
    FastF1 allows 500 requests per rolling hour; when that limit is hit,
    wait and retry rather than leaving the session's columns empty.
    """
    def fetch():
        session = fastf1.get_session(year, round_number, identifier)
        session.load(laps=laps, telemetry=False, weather=True, messages=laps)
        return session

    try:
        return retry_on_rate_limit(fetch, f"{identifier} {year} round {round_number}")
    except RateLimitExceededError:
        logger.warning("Gave up on %s %s round %s after rate-limit retries", identifier, year, round_number)
        return None
    except (ValueError, KeyError) as error:
        logger.debug("No %s session for %s round %s: %s", identifier, year, round_number, error)
        return None
    except Exception as error:  # FastF1 raises many types for missing feeds
        logger.warning("Failed to load %s %s round %s: %s", identifier, year, round_number, error)
        return None


def session_frame(session, attribute: str) -> pd.DataFrame:
    """Return a loaded session property, or an empty frame if it failed to load."""
    try:
        return getattr(session, attribute)
    except fastf1.exceptions.DataNotLoadedError:
        return pd.DataFrame()


def live_timing_rows(year: int, round_number: int) -> pd.DataFrame:
    """Practice and weather features for one race weekend (one row per driver)."""
    rows = pd.DataFrame(columns=["driver"])
    for identifier in PRACTICE_SESSIONS:
        session = load_session(year, round_number, identifier, laps=True)
        laps = session_frame(session, "laps") if session else pd.DataFrame()
        if not laps.empty:
            rows = rows.merge(practice_features(laps, identifier.lower()), on="driver", how="outer")

    weather = {}
    for identifier, prefix in (("Q", "quali_weather"), ("R", "race_weather")):
        session = load_session(year, round_number, identifier, laps=False)
        if session:
            weather.update(weather_features(session_frame(session, "weather_data"), prefix))
    return rows.assign(year=year, round=round_number, **weather)


def add_live_timing(rows: pd.DataFrame) -> pd.DataFrame:
    """Merge practice and weather features for every race in ``rows``."""
    races = rows[RACE_KEY].drop_duplicates().itertuples(index=False)
    timing = [live_timing_rows(int(year), int(rnd)) for year, rnd in races]
    timing_frame = pd.concat(timing, ignore_index=True) if timing else pd.DataFrame()
    if timing_frame.empty:
        return rows
    return rows.merge(timing_frame, on=[*RACE_KEY, "driver"], how="left")


def has_live_timing_credentials() -> bool:
    """F1 live timing (practice laps, weather) needs an F1 account login."""
    return all(os.environ.get(name) for name in CREDENTIAL_ENV_VARS)


def checkpoint_path(checkpoint_dir: Path, year: int, include_live_timing: bool) -> Path:
    """Where a finished season is saved; runs with and without live timing differ."""
    suffix = "_live" if include_live_timing else ""
    return checkpoint_dir / f"{year}{suffix}.pkl"


def build_season(ergast: Ergast, year: int, *, include_live_timing: bool) -> pd.DataFrame:
    """Fetch one season's results, plus practice and weather when requested."""
    logger.info("Fetching %d results", year)
    season = build_results_frame(fetch_season_results(ergast, year))
    if include_live_timing:
        logger.info("Fetching %d practice and weather data", year)
        season = add_live_timing(season)
    return season


def load_or_build_season(
    ergast: Ergast, year: int, *, include_live_timing: bool, checkpoint_dir: Path, fresh: bool
) -> pd.DataFrame:
    """Reuse a season's checkpoint if one exists, otherwise build and save it."""
    path = checkpoint_path(checkpoint_dir, year, include_live_timing)
    if path.exists() and not fresh:
        logger.info("Using checkpoint %s", path)
        return pd.read_pickle(path)
    season = build_season(ergast, year, include_live_timing=include_live_timing)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    season.to_pickle(path)
    return season


def build_dataset(
    start_year: int,
    end_year: int,
    *,
    include_live_timing: bool,
    checkpoint_dir: Path,
    output: Path,
    fresh: bool = False,
) -> pd.DataFrame:
    """Build the full dataset for seasons ``start_year``..``end_year`` inclusive.

    The CSV at ``output`` is rewritten after each season so it always holds
    every season finished so far.
    """
    ergast = Ergast(result_type="pandas", auto_cast=True, limit=ERGAST_PAGE_LIMIT)
    output.parent.mkdir(parents=True, exist_ok=True)
    seasons = []
    for year in range(start_year, end_year + 1):
        season = load_or_build_season(
            ergast, year, include_live_timing=include_live_timing,
            checkpoint_dir=checkpoint_dir, fresh=fresh,
        )
        seasons = [*seasons, season]
        dataset = add_form_features(pd.concat(seasons, ignore_index=True))
        dataset.to_csv(output, index=False)
        logger.info("Saved seasons %d-%d to %s", start_year, year, output)
    return dataset


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=int, default=DEFAULT_START_YEAR, help="first season")
    parser.add_argument("--end", type=int, default=DEFAULT_END_YEAR, help="last season")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="CSV path")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR,
        help="where finished seasons are saved so an interrupted run can resume",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="rebuild every season instead of reusing saved checkpoints",
    )
    parser.add_argument(
        "--skip-live-timing", action="store_true",
        help="skip practice and weather data even if F1 credentials are set",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="use only data already in the cache; uncached sessions are left empty",
    )
    args = parser.parse_args(argv)
    if args.start > args.end:
        parser.error(f"--start ({args.start}) must not be after --end ({args.end})")
    return args


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    load_dotenv()
    fastf1.set_log_level("WARNING")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(args.cache_dir))
    fastf1.Cache.offline_mode(args.offline)

    include_live_timing = not args.skip_live_timing and has_live_timing_credentials()
    if not args.skip_live_timing and not include_live_timing:
        logger.warning(
            "F1_USERNAME/F1_PASSWORD not set: practice and weather columns will be skipped"
        )

    dataset = build_dataset(
        args.start, args.end, include_live_timing=include_live_timing,
        checkpoint_dir=args.checkpoint_dir, output=args.output, fresh=args.fresh,
    )
    logger.info("Wrote %d rows x %d columns to %s", *dataset.shape, args.output)


if __name__ == "__main__":
    main()
