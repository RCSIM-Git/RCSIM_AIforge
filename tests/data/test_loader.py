import pytest
import os
import json
import pandas as pd
from src.data.loader import SingleSessionDataset

def test_single_session_dataset_csv_init(tmp_path):
    """Test initializing SingleSessionDataset with a telemetry.csv file."""
    # Create a dummy telemetry.csv
    csv_file = tmp_path / "telemetry.csv"
    df = pd.DataFrame({
        "angle": [0.0, 0.1],
        "throttle": [0.5, 0.6],
        "image_path": ["img1.png", "img2.png"]
    })
    df.to_csv(csv_file, index=False)

    # Initialize the dataset
    dataset = SingleSessionDataset(directory=str(tmp_path))

    # Verify initialization
    assert not dataset.is_json_format
    assert len(dataset) == 2
    assert "angle" in dataset.data.columns
    assert "throttle" in dataset.data.columns
    assert "image_path" in dataset.data.columns

def test_single_session_dataset_json_init(tmp_path):
    """Test initializing SingleSessionDataset with JSON record files."""
    # Create dummy record JSON files
    record1 = tmp_path / "record_1.json"
    record1.write_text(json.dumps({
        "user/angle": 0.0,
        "user/throttle": 0.5,
        "cam/image_array": "img1.png"
    }))

    record2 = tmp_path / "record_2.json"
    record2.write_text(json.dumps({
        "user/angle": 0.1,
        "user/throttle": 0.6,
        "cam/image_array": "img2.png"
    }))

    # Initialize the dataset
    dataset = SingleSessionDataset(directory=str(tmp_path))

    # Verify initialization
    assert dataset.is_json_format
    assert len(dataset) == 2
    assert len(dataset.records) == 2
    # Ensure records are sorted correctly
    assert "record_1.json" in dataset.records[0]
    assert "record_2.json" in dataset.records[1]

def test_single_session_dataset_empty_dir(tmp_path):
    """Test that initializing with an empty directory raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Nie znaleziono danych"):
        SingleSessionDataset(directory=str(tmp_path))
