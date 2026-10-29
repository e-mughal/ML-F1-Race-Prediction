import math

import pandas as pd
import pytest

from base_line import (
    driver_rmse,
    global_rmse,
    load_dataset,
    predict_from_qualifying,
)


def write_csv(tmp_path, frame):
    path = tmp_path / "dataset.csv"
    frame.to_csv(path, index=False)
    return path


def test_load_dataset_keeps_only_required_columns(tmp_path):
    # Arrange: proposal features the baseline does not use are ignored
    path = write_csv(tmp_path, pd.DataFrame({
        "year": [2024], "round": [7], "track": ["Imola"], "driver": ["VER"],
        "quali_position": [1], "fp1_rank": [3], "race_position": [1],
    }))

    # Act
    rows = load_dataset(path)

    # Assert
    assert list(rows.columns) == ["year", "round", "driver", "quali_position", "race_position"]


def test_load_dataset_raises_when_required_column_missing(tmp_path):
    # Arrange
    path = write_csv(tmp_path, pd.DataFrame({
        "year": [2024], "round": [7], "driver": ["VER"], "race_position": [1],
    }))

    # Act / Assert
    with pytest.raises(ValueError, match="quali_position"):
        load_dataset(path)


def test_load_dataset_raises_when_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_load_dataset_drops_rows_without_race_position(tmp_path):
    # Arrange
    path = write_csv(tmp_path, pd.DataFrame({
        "year": [2024, 2024], "round": [1, 1], "driver": ["VER", "SAI"],
        "quali_position": [1, 2], "race_position": [1, None],
    }))

    # Act
    rows = load_dataset(path)

    # Assert
    assert list(rows["driver"]) == ["VER"]


def test_load_dataset_keeps_missing_quali_position_as_nan(tmp_path):
    # Arrange
    path = write_csv(tmp_path, pd.DataFrame({
        "year": [2024, 2024], "round": [1, 1], "driver": ["VER", "BEA"],
        "quali_position": [1, None], "race_position": [1, 2],
    }))

    # Act
    rows = load_dataset(path).set_index("driver")

    # Assert
    assert math.isnan(rows.loc["BEA", "quali_position"])


def test_predict_from_qualifying_reranks_within_each_race():
    # Arrange: P3 qualifier did not start, so the remaining drivers close the gap
    rows = pd.DataFrame({
        "year": [2024, 2024, 2024],
        "round": [1, 1, 1],
        "driver": ["A", "B", "C"],
        "quali_position": [1.0, 2.0, 4.0],
        "race_position": [1.0, 2.0, 3.0],
    })

    # Act
    predicted = predict_from_qualifying(rows)

    # Assert
    assert list(predicted["predicted_position"]) == [1, 2, 3]
    assert "predicted_position" not in rows.columns


def test_predict_from_qualifying_ranks_races_independently():
    # Arrange
    rows = pd.DataFrame({
        "year": [2024, 2024, 2024, 2024],
        "round": [1, 1, 2, 2],
        "driver": ["A", "B", "A", "B"],
        "quali_position": [2.0, 1.0, 1.0, 2.0],
        "race_position": [1.0, 2.0, 1.0, 2.0],
    })

    # Act
    predicted = predict_from_qualifying(rows)

    # Assert
    assert list(predicted["predicted_position"]) == [2, 1, 1, 2]


def test_predict_from_qualifying_puts_missing_qualifiers_last():
    # Arrange
    rows = pd.DataFrame({
        "year": [2024, 2024, 2024],
        "round": [1, 1, 1],
        "driver": ["A", "B", "C"],
        "quali_position": [float("nan"), 1.0, 2.0],
        "race_position": [3.0, 1.0, 2.0],
    })

    # Act
    predicted = predict_from_qualifying(rows).set_index("driver")

    # Assert
    assert predicted.loc["A", "predicted_position"] == 3


def test_global_rmse_is_zero_for_perfect_predictions():
    # Arrange
    rows = pd.DataFrame({"predicted_position": [1, 2], "race_position": [1, 2]})

    # Act / Assert
    assert global_rmse(rows) == 0.0


def test_global_rmse_matches_hand_computation():
    # Arrange: errors of 2 and 0 -> sqrt((4 + 0) / 2)
    rows = pd.DataFrame({"predicted_position": [1, 2], "race_position": [3, 2]})

    # Act / Assert
    assert global_rmse(rows) == pytest.approx(math.sqrt(2))


def test_driver_rmse_reports_each_driver_sorted_best_first():
    # Arrange
    rows = pd.DataFrame({
        "driver": ["A", "A", "B", "B"],
        "predicted_position": [1, 1, 2, 2],
        "race_position": [1, 1, 5, 3],
    })

    # Act
    per_driver = driver_rmse(rows)

    # Assert
    assert list(per_driver["driver"]) == ["A", "B"]
    assert per_driver.set_index("driver").loc["A", "rmse"] == 0.0
    assert per_driver.set_index("driver").loc["B", "rmse"] == pytest.approx(math.sqrt(5))
    assert per_driver.set_index("driver").loc["B", "races"] == 2
