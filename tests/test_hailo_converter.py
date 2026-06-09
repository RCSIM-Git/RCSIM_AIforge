import os
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from src.hailo_converter import convert

@patch('src.hailo_converter.ClientRunner', None)
@patch('src.hailo_converter.console.print')
def test_convert_missing_clientrunner(mock_print):
    """Test conversion fails gracefully if ClientRunner is not installed."""
    result = convert('dummy.onnx', 'hailo8l')
    assert result is False
    mock_print.assert_called_once()
    assert 'ERROR' in mock_print.call_args[0][0]

@patch('src.hailo_converter.ClientRunner')
@patch('src.hailo_converter.os.makedirs')
def test_convert_success_no_calibration(mock_makedirs, MockClientRunner, tmp_path):
    """Test successful conversion without calibration."""
    mock_runner = MagicMock()
    MockClientRunner.return_value = mock_runner
    mock_runner.compile.return_value = b"fake_hef_data"

    onnx_path = str(tmp_path / "model.onnx")

    # We patch open here directly so we can inspect what was passed to write
    with patch('builtins.open') as mock_open:
        with patch('src.hailo_converter.os.path.exists', return_value=False):
            result = convert(onnx_path, 'hailo8')

        assert result is True
        MockClientRunner.assert_called_once_with(hw_arch='hailo8')
        mock_runner.translate_onnx_model.assert_called_once_with(onnx_path, "model")
        mock_runner.load_model_script.assert_called_once_with("performance_param(compiler_optimization_level=max)")
        mock_runner.optimize_full_precision.assert_called_once()
        mock_runner.compile.assert_called_once()

        mock_makedirs.assert_called_with("models", exist_ok=True)
        mock_open.assert_called_with(os.path.join("models", "model.hef"), "wb")

        # Verify the write call on the file object returned by open
        mock_file = mock_open.return_value.__enter__.return_value
        mock_file.write.assert_called_with(b"fake_hef_data")

@patch('src.hailo_converter.ClientRunner')
@patch('src.hailo_converter.os.makedirs')
def test_convert_success_with_calibration(mock_makedirs, MockClientRunner, tmp_path):
    """Test successful conversion with calibration."""
    mock_runner = MagicMock()
    MockClientRunner.return_value = mock_runner
    mock_runner.compile.return_value = b"fake_hef_data"

    # Setup mock input layers
    layer1 = MagicMock()
    layer1.name = "input_img"
    layer2 = MagicMock()
    layer2.name = "input_sensors"
    mock_runner.get_hn_model().get_input_layers.return_value = [layer1, layer2]

    onnx_path = str(tmp_path / "model.onnx")
    calib_path = str(tmp_path / "calib.npz")

    # Create fake calibration data (NCHW format to test transpose)
    fake_img = np.zeros((1, 3, 224, 224))
    fake_sensors = np.zeros((1, 10))
    np.savez(calib_path, input_img=fake_img, input_sensors=fake_sensors)

    # We need exists to return True for the calib file but False for the .alls script
    def mock_exists(path):
        if path == calib_path:
            return True
        return False

    # Do not mock builtins.open globally because np.load uses it internally to read the zip!
    # Instead, we just mock the write operation by wrapping it if possible,
    # or by patching a specific part of the code if it's cleanly isolated.
    # We can patch 'builtins.open' with a side_effect that falls back to the original open
    # except when opening the .hef file.

    original_open = open
    def conditional_open(file, mode='r', *args, **kwargs):
        if "model.hef" in str(file):
            return MagicMock()
        return original_open(file, mode, *args, **kwargs)

    with patch('builtins.open', side_effect=conditional_open):
        with patch('src.hailo_converter.os.path.exists', side_effect=mock_exists):
            result = convert(onnx_path, 'hailo8l', calib_path=calib_path)

        assert result is True

        # Assert optimization was called with correct mapped & transposed data
        mock_runner.optimize.assert_called_once()
        called_calib = mock_runner.optimize.call_args[0][0]

        assert "input_img" in called_calib
        assert "input_sensors" in called_calib

        # Check transpose: NCHW (1,3,224,224) -> NHWC (1,224,224,3)
        assert called_calib["input_img"].shape == (1, 224, 224, 3)
        assert called_calib["input_sensors"].shape == (1, 10)

        # Assert full precision was NOT called
        mock_runner.optimize_full_precision.assert_not_called()

@patch('src.hailo_converter.ClientRunner')
def test_convert_failure(MockClientRunner, tmp_path):
    """Test conversion handles compilation exceptions gracefully."""
    mock_runner = MagicMock()
    MockClientRunner.return_value = mock_runner
    mock_runner.compile.side_effect = Exception("Compilation failed")

    onnx_path = str(tmp_path / "model.onnx")

    with patch('src.hailo_converter.console.print') as mock_print:
        with patch('src.hailo_converter.os.path.exists', return_value=False):
            result = convert(onnx_path, 'hailo8')

        assert result is False
        mock_runner.compile.assert_called_once()

        # Check error message was printed inside a Panel
        # the error print looks like console.print(Panel(...))
        panel_found = False
        for call in mock_print.mock_calls:
            if call.args and type(call.args[0]).__name__ == 'Panel':
                if "ERROR" in str(call.args[0].renderable):
                    panel_found = True
                    break
        assert panel_found, "Error message Panel not printed"
