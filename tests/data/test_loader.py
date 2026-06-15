import pytest
import pandas as pd
from torch.utils.data import ConcatDataset
from src.data.loader import MonacoForgeDataset, SingleSessionDataset


def create_mock_session(path, num_records=2):
    """Pomocnicza funkcja tworząca mock telemetry.csv"""
    path.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        'angle': [0.1] * num_records,
        'throttle': [0.5] * num_records,
        'image_path': [f'img_{i}.jpg' for i in range(num_records)]
    })
    df.to_csv(path / 'telemetry.csv', index=False)
    # create images directory
    (path / 'images').mkdir(parents=True, exist_ok=True)
    return path


def test_monaco_forge_dataset_single(tmp_path):
    session_dir = tmp_path / "session_1"
    create_mock_session(session_dir)

    dataset = MonacoForgeDataset(str(session_dir))

    assert isinstance(dataset, ConcatDataset)
    assert len(dataset.datasets) == 1
    assert isinstance(dataset.datasets[0], SingleSessionDataset)
    assert len(dataset) == 2


def test_monaco_forge_dataset_multiple(tmp_path):
    session_1 = tmp_path / "session_1"
    session_2 = tmp_path / "session_2"

    create_mock_session(session_1, num_records=2)
    create_mock_session(session_2, num_records=3)

    dataset = MonacoForgeDataset([str(session_1), str(session_2)])

    assert isinstance(dataset, ConcatDataset)
    assert len(dataset.datasets) == 2
    assert len(dataset) == 5


def test_monaco_forge_dataset_skip_invalid(tmp_path):
    session_1 = tmp_path / "valid_session"
    session_2 = tmp_path / "invalid_session"

    create_mock_session(session_1, num_records=2)
    # create empty dir for invalid session
    session_2.mkdir()

    dataset = MonacoForgeDataset([str(session_1), str(session_2)])

    assert isinstance(dataset, ConcatDataset)
    assert len(dataset.datasets) == 1
    assert len(dataset) == 2


def test_monaco_forge_dataset_raises_value_error(tmp_path):
    session_1 = tmp_path / "invalid_1"
    session_2 = tmp_path / "invalid_2"
    session_1.mkdir()
    session_2.mkdir()

    with pytest.raises(ValueError, match="Nie udało się"):
        MonacoForgeDataset(
            [str(session_1), str(session_2)]
        )
