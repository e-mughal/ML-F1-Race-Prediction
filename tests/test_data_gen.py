import pandas as pd
import pytest
from fastf1.exceptions import RateLimitExceededError

import data_gen
from data_gen import (
    add_form_features,
    build_dataset,
    build_results_frame,
    fetch_season_results,
    flatten_response,
    is_classified,
    load_session,
    parse_args,
    practice_features,
    quali_rows,
    standings_before,
    weather_features,
)


class FakePage:
    """Stand-in for an Ergast multi-response page."""

    def __init__(self, description, content, next_page=None):
        self.description = description
        self.content = content
        self.next_page = next_page

    def get_next_result_page(self):
        if self.next_page is None:
            raise ValueError("No more data after this response.")
        return self.next_page


def race_result(round_number, driver, position, points, grid, status="Finished"):
    return {
        "season": 2024, "round": round_number, "raceName": f"GP {round_number}",
        "raceDate": f"2024-0{round_number}-10", "circuitId": f"c{round_number}",
        "circuitName": "Circuit", "locality": "Town", "country": "Land",
        "lat": 1.0, "long": 2.0, "driverCode": driver.upper()[:3], "driverId": driver,
        "number": 1, "givenName": "First", "familyName": driver.title(),
        "driverNationality": "X", "dateOfBirth": "2000-01-10",
        "constructorName": f"Team {driver}", "constructorId": f"team_{driver}",
        "grid": grid, "position": position, "points": points, "status": status,
    }


def quali_result(round_number, driver, position, q1, q2=None, q3=None):
    return {
        "season": 2024, "round": round_number, "driverId": driver, "position": position,
        "Q1": pd.to_timedelta(q1, unit="s"),
        "Q2": pd.to_timedelta(q2, unit="s") if q2 else pd.NaT,
        "Q3": pd.to_timedelta(q3, unit="s") if q3 else pd.NaT,
    }


def two_round_results(sprint=None):
    race = pd.DataFrame([
        race_result(1, "alpha", 1, 25.0, 2),
        race_result(1, "bravo", 2, 18.0, 1),
        race_result(2, "alpha", 2, 18.0, 0, status="Retired"),
        race_result(2, "bravo", 1, 25.0, 1),
    ])
    quali = pd.DataFrame([
        quali_result(1, "alpha", 2, 81.0, 80.5, 80.2),
        quali_result(1, "bravo", 1, 81.0, 80.4, 80.0),
        quali_result(2, "alpha", 2, 90.0),
        quali_result(2, "bravo", 1, 89.0),
    ])
    return {"race": race, "quali": quali, "sprint": sprint if sprint is not None else pd.DataFrame()}


def test_flatten_response_joins_race_fields_across_pages():
    # Arrange: round 1 split over two pages
    desc = pd.DataFrame({"season": [2024], "round": [1]})
    last = FakePage(desc, [pd.DataFrame({"driverId": ["b"]})])
    first = FakePage(desc, [pd.DataFrame({"driverId": ["a"]})], next_page=last)

    # Act
    flat = flatten_response(first)

    # Assert
    assert flat["driverId"].tolist() == ["a", "b"]
    assert flat["round"].tolist() == [1, 1]


def test_is_classified_counts_lapped_finishers_but_not_retirements():
    status = pd.Series(["Finished", "+1 Lap", "Lapped", "Retired", None])
    assert is_classified(status).tolist() == [True, True, True, False, False]


def test_quali_rows_uses_best_session_time_for_gap_to_pole():
    rows = quali_rows(pd.DataFrame([
        quali_result(1, "alpha", 2, 81.0, 80.5, 80.2),
        quali_result(1, "bravo", 1, 81.0, 80.4, 80.0),
    ]))

    assert rows["quali_best_time"].tolist() == [80.2, 80.0]
    assert rows["quali_gap_to_pole"].tolist() == pytest.approx([0.2, 0.0])


def test_build_results_frame_merges_quali_and_flags_pit_lane_start():
    rows = build_results_frame(two_round_results())

    alpha_r2 = rows[(rows["driver_id"] == "alpha") & (rows["round"] == 2)].iloc[0]
    assert alpha_r2["quali_position"] == 2
    assert alpha_r2["is_pit_lane_start"]
    assert alpha_r2["grid_position"] == 2  # moved to the back of a 2-car field
    assert not alpha_r2["race_is_classified"]
    assert not rows["is_sprint_weekend"].any()
    assert rows["sprint_points"].eq(0).all()


def test_build_results_frame_adds_sprint_results_to_sprint_weekends():
    sprint = pd.DataFrame([{
        "season": 2024, "round": 2, "driverId": "alpha", "grid": 1, "position": 1, "points": 8.0,
    }])

    rows = build_results_frame(two_round_results(sprint))

    round_two = rows[rows["round"] == 2].set_index("driver_id")
    assert round_two["is_sprint_weekend"].all()
    assert round_two.loc["alpha", "sprint_points"] == 8.0
    assert round_two.loc["bravo", "sprint_points"] == 0.0
    assert not rows[rows["round"] == 1]["is_sprint_weekend"].any()


def test_standings_before_only_counts_earlier_rounds():
    rows = build_results_frame(two_round_results())

    standings = standings_before(rows, "driver_id", "driver").set_index(["round", "driver_id"])

    assert standings.loc[(1, "alpha"), "driver_points_before"] == 0
    assert standings.loc[(2, "alpha"), "driver_points_before"] == 25
    assert standings.loc[(2, "alpha"), "driver_standing_before"] == 1
    assert standings.loc[(2, "bravo"), "driver_standing_before"] == 2


def test_add_form_features_excludes_the_current_race():
    rows = add_form_features(build_results_frame(two_round_results()))

    alpha = rows[rows["driver_id"] == "alpha"].set_index("round")
    assert pd.isna(alpha.loc[1, "driver_avg_finish_last5"])
    assert alpha.loc[2, "driver_avg_finish_last5"] == 1
    assert alpha.loc[2, "driver_dnf_rate_last5"] == 0
    assert alpha.loc[2, "driver_races_before"] == 1
    assert alpha.loc[2, "team_points_before"] == 25


def test_practice_features_rank_by_best_lap_and_ignore_untimed_laps():
    laps = pd.DataFrame({
        "Driver": ["AAA", "AAA", "BBB", "BBB"],
        "LapTime": pd.to_timedelta([91.0, 90.0, 89.5, None], unit="s"),
    })

    features = practice_features(laps, "fp1").set_index("driver")

    assert features.loc["BBB", "fp1_rank"] == 1
    assert features.loc["AAA", "fp1_gap_to_fastest"] == pytest.approx(0.5)
    assert features.loc["BBB", "fp1_laps"] == 2


def test_practice_features_skip_laps_deleted_by_race_control():
    laps = pd.DataFrame({
        "Driver": ["AAA", "AAA", "BBB"],
        "LapTime": pd.to_timedelta([88.0, 90.0, 89.0], unit="s"),
        "Deleted": [True, False, False],
    })

    features = practice_features(laps, "fp2").set_index("driver")

    assert features.loc["AAA", "fp2_best_time"] == 90.0
    assert features.loc["BBB", "fp2_rank"] == 1


def test_weather_features_average_conditions_and_flag_rain():
    weather = pd.DataFrame({
        "AirTemp": [20.0, 22.0], "TrackTemp": [30.0, 34.0], "Humidity": [50.0, 60.0],
        "Pressure": [1010.0, 1012.0], "WindSpeed": [1.0, 3.0], "Rainfall": [False, True],
    })

    features = weather_features(weather, "race_weather")

    assert features["race_weather_air_temp"] == 21.0
    assert features["race_weather_rainfall"] == 1.0
    assert weather_features(pd.DataFrame(), "race_weather") == {}


def test_parse_args_rejects_reversed_year_range():
    with pytest.raises(SystemExit):
        parse_args(["--start", "2025", "--end", "2020"])


class FakeSession:
    def load(self, **kwargs):
        self.loaded_with = kwargs


def test_load_session_waits_and_retries_after_rate_limit(monkeypatch):
    # Arrange: first call hits FastF1's hourly limit, second succeeds
    outcomes = [RateLimitExceededError("any API: 500 calls/h"), FakeSession()]

    def fake_get_session(*args):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    sleeps = []
    monkeypatch.setattr(data_gen.fastf1, "get_session", fake_get_session)
    monkeypatch.setattr(data_gen.time, "sleep", sleeps.append)

    # Act
    session = load_session(2024, 1, "FP1", laps=True)

    # Assert
    assert isinstance(session, FakeSession)
    assert session.loaded_with["messages"] is True
    assert sleeps == [data_gen.RATE_LIMIT_WAIT_SECONDS]


def test_load_session_returns_none_for_missing_session(monkeypatch):
    def fake_get_session(*args):
        raise ValueError("no FP2 on sprint weekends")

    monkeypatch.setattr(data_gen.fastf1, "get_session", fake_get_session)

    assert load_session(2024, 5, "FP2", laps=True) is None


def test_load_session_gives_up_after_rate_limit_retries(monkeypatch):
    def fake_get_session(*args):
        raise RateLimitExceededError("any API: 500 calls/h")

    sleeps = []
    monkeypatch.setattr(data_gen.fastf1, "get_session", fake_get_session)
    monkeypatch.setattr(data_gen.time, "sleep", sleeps.append)

    assert load_session(2024, 1, "FP1", laps=True) is None
    assert len(sleeps) == data_gen.RATE_LIMIT_RETRIES - 1  # no wait after the last try


class FakeErgast:
    """Ergast stand-in whose race results call hits the rate limit once."""

    def __init__(self):
        self.race_calls = 0

    def get_race_results(self, season):
        self.race_calls += 1
        if self.race_calls == 1:
            raise RateLimitExceededError("*.jolpi.ca: 200 calls/h")
        return self._page(season)

    def get_qualifying_results(self, season):
        return self._page(season)

    def get_sprint_results(self, season):
        return self._page(season)

    @staticmethod
    def _page(season):
        desc = pd.DataFrame({"season": [season], "round": [1]})
        return FakePage(desc, [pd.DataFrame({"driverId": ["a"]})])


def test_fetch_season_results_waits_and_retries_after_rate_limit(monkeypatch):
    sleeps = []
    monkeypatch.setattr(data_gen.time, "sleep", sleeps.append)
    ergast = FakeErgast()

    results = fetch_season_results(ergast, 2024)

    assert ergast.race_calls == 2
    assert results["race"]["driverId"].tolist() == ["a"]
    assert sleeps == [data_gen.RATE_LIMIT_WAIT_SECONDS]


def fake_season_fetch(failing_years):
    def fetch(ergast, year):
        if year in failing_years:
            raise RuntimeError(f"network down for {year}")
        results = two_round_results()
        return {kind: frame.assign(season=year) for kind, frame in results.items()}
    return fetch


def test_build_dataset_writes_completed_seasons_before_a_crash(monkeypatch, tmp_path):
    # Arrange: 2024 succeeds, 2025 fails partway through the run
    monkeypatch.setattr(data_gen, "fetch_season_results", fake_season_fetch({2025}))
    output = tmp_path / "dataset.csv"

    # Act
    with pytest.raises(RuntimeError):
        build_dataset(2024, 2025, include_live_timing=False,
                      checkpoint_dir=tmp_path / "seasons", output=output)

    # Assert
    written = pd.read_csv(output)
    assert set(written["year"]) == {2024}
    assert "driver_points_before" in written.columns


def test_build_dataset_resumes_from_season_checkpoints(monkeypatch, tmp_path):
    # Arrange: a first run checkpoints 2024, then the network goes down
    checkpoint_dir = tmp_path / "seasons"
    output = tmp_path / "dataset.csv"
    monkeypatch.setattr(data_gen, "fetch_season_results", fake_season_fetch({2025}))
    with pytest.raises(RuntimeError):
        build_dataset(2024, 2025, include_live_timing=False,
                      checkpoint_dir=checkpoint_dir, output=output)
    monkeypatch.setattr(data_gen, "fetch_season_results", fake_season_fetch({2024}))

    # Act: 2024 must come from the checkpoint, not the (failing) API
    dataset = build_dataset(2024, 2025, include_live_timing=False,
                            checkpoint_dir=checkpoint_dir, output=output)

    # Assert
    assert set(dataset["year"]) == {2024, 2025}
    assert set(pd.read_csv(output)["year"]) == {2024, 2025}


def test_build_dataset_keeps_live_timing_checkpoints_separate(monkeypatch, tmp_path):
    checkpoint_dir = tmp_path / "seasons"
    monkeypatch.setattr(data_gen, "fetch_season_results", fake_season_fetch(set()))
    build_dataset(2024, 2024, include_live_timing=False,
                  checkpoint_dir=checkpoint_dir, output=tmp_path / "a.csv")
    monkeypatch.setattr(data_gen, "fetch_season_results", fake_season_fetch({2024}))

    with pytest.raises(RuntimeError):
        build_dataset(2024, 2024, include_live_timing=True,
                      checkpoint_dir=checkpoint_dir, output=tmp_path / "b.csv")


def test_build_dataset_fresh_ignores_existing_checkpoints(monkeypatch, tmp_path):
    checkpoint_dir = tmp_path / "seasons"
    monkeypatch.setattr(data_gen, "fetch_season_results", fake_season_fetch(set()))
    build_dataset(2024, 2024, include_live_timing=False,
                  checkpoint_dir=checkpoint_dir, output=tmp_path / "a.csv")
    monkeypatch.setattr(data_gen, "fetch_season_results", fake_season_fetch({2024}))

    with pytest.raises(RuntimeError):
        build_dataset(2024, 2024, include_live_timing=False,
                      checkpoint_dir=checkpoint_dir, output=tmp_path / "a.csv", fresh=True)
