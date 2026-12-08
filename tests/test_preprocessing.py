
import pandas as pd
import pytest

from src import preprocessing


@pytest.fixture
def sample_raw_data():
    """Small sample resembling the original Excel Report sheet."""
    return pd.DataFrame({
        "Timestamp": [
            "01-01-2024 02:00:00",
            "01-01-2024 00:00:00",
            "01-01-2024 01:00:00",
            "Minimum",
        ],
        "Demand (MW)": [102000, 100000, 101000, 0],
        "Wind (MW)": [20000, 19000, 19500, 0],
        "Solar (MW)": [5000, 0, 3000, 0],
        "Total Generation (MW)": [127000, 119000, 123500, 0],
    })


def test_preprocess_removes_metadata_and_saves_file(
    tmp_path, monkeypatch, sample_raw_data
):
    output_dir = tmp_path / "processed"
    output_dir.mkdir(parents=True)
    monkeypatch.setattr(
        preprocessing,
        "OUTPUT_DIR",
        output_dir
    )

    monkeypatch.setattr(
        preprocessing.pd,
        "read_excel",
        lambda *args, **kwargs: sample_raw_data.copy()
    )

    result = preprocessing.preprocess_data()

    assert len(result) == 3
    assert result["Timestamp"].is_monotonic_increasing
    assert result["Timestamp"].notna().all()

    assert result["Demand (MW)"].dtype.kind in "fi"

    output_file = output_dir / "grid_demand_clean.csv"
    assert output_file.exists()

    saved_data = pd.read_csv(output_file)
    assert len(saved_data) == 3


def test_preprocess_detects_duplicate_timestamps(
    tmp_path, monkeypatch
):
    duplicate_data = pd.DataFrame({
        "Timestamp": [
            "01-01-2024 00:00:00",
            "01-01-2024 00:00:00",
        ],
        "Demand (MW)": [100000, 101000],
        "Wind (MW)": [20000, 21000],
        "Solar (MW)": [5000, 6000],
        "Total Generation (MW)": [125000, 128000],
    })

    monkeypatch.setattr(
        preprocessing,
        "OUTPUT_DIR",
        tmp_path / "processed"
    )

    monkeypatch.setattr(
        preprocessing.pd,
        "read_excel",
        lambda *args, **kwargs: duplicate_data.copy()
    )

    with pytest.raises(ValueError, match="Duplicate timestamps"):
        preprocessing.preprocess_data()


def test_preprocess_detects_missing_hourly_timestamps(
    tmp_path, monkeypatch
):
    incomplete_data = pd.DataFrame({
        "Timestamp": [
            "01-01-2024 00:00:00",
            "01-01-2024 02:00:00",
        ],
        "Demand (MW)": [100000, 102000],
        "Wind (MW)": [20000, 21000],
        "Solar (MW)": [5000, 6000],
        "Total Generation (MW)": [125000, 129000],
    })

    output_dir = tmp_path / "processed"
    output_dir.mkdir(parents=True)
    monkeypatch.setattr(
        preprocessing,
        "OUTPUT_DIR",
        output_dir
    )

    monkeypatch.setattr(
        preprocessing.pd,
        "read_excel",
        lambda *args, **kwargs: incomplete_data.copy()
    )

    with pytest.raises(ValueError, match="Missing hourly timestamps"):
        preprocessing.preprocess_data()

    assert (output_dir / "missing_timestamps.csv").exists()


def test_preprocess_rejects_invalid_numeric_values(
    tmp_path, monkeypatch
):
    invalid_data = pd.DataFrame({
        "Timestamp": ["01-01-2024 00:00:00"],
        "Demand (MW)": ["invalid"],
        "Wind (MW)": [20000],
        "Solar (MW)": [5000],
        "Total Generation (MW)": [125000],
    })

    monkeypatch.setattr(
        preprocessing,
        "OUTPUT_DIR",
        tmp_path / "processed"
    )

    monkeypatch.setattr(
        preprocessing.pd,
        "read_excel",
        lambda *args, **kwargs: invalid_data.copy()
    )

    with pytest.raises(ValueError, match="Invalid measurements"):
        preprocessing.preprocess_data()
