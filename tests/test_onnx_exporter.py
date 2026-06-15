import pytest
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import onnx

from src.export.onnx_exporter import export_to_onnx

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Simple conv to test the Hailo hotfix path
        self.conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.fc_steering = nn.Linear(16 * 120 * 160 + 60 + 5, 1)
        self.fc_throttle = nn.Linear(16 * 120 * 160 + 60 + 5, 1)

    def forward(self, img, lidar, sensors):
        x = self.conv(img)
        x = x.view(x.size(0), -1)  # Flatten

        # Concatenate with lidar and sensors
        combined = torch.cat((x, lidar, sensors), dim=1)

        steering_out = self.fc_steering(combined)
        throttle_out = self.fc_throttle(combined)

        return steering_out, throttle_out

@pytest.fixture
def dummy_config():
    return {
        "img_res": "160x120",
        "lidar_beams": 60,
        "sensor_len": 5
    }

def test_export_to_onnx_no_calibration(tmp_path, dummy_config):
    model = DummyModel()
    output_path = tmp_path / "test_model.onnx"

    returned_path = export_to_onnx(
        model=model,
        config=dummy_config,
        output_path=output_path,
        calibration_data=None
    )

    assert returned_path == output_path
    assert output_path.exists()

    # Check that it's a valid ONNX model
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    # Verify input names
    input_names = [inp.name for inp in onnx_model.graph.input]
    assert "input_img" in input_names
    assert "input_lidar" in input_names
    assert "input_sensors" in input_names

    # Verify output names
    output_names = [out.name for out in onnx_model.graph.output]
    assert "steering_out" in output_names
    assert "throttle_out" in output_names

    # Verify npz was NOT created
    assert not output_path.with_suffix(".npz").exists()


def test_export_to_onnx_with_calibration(tmp_path, dummy_config):
    model = DummyModel()
    output_path = tmp_path / "test_model_calib.onnx"

    calib_data = {
        "input_img": np.random.randn(10, 3, 120, 160).astype(np.float32),
        "input_lidar": np.random.randn(10, 60).astype(np.float32),
        "input_sensors": np.random.randn(10, 5).astype(np.float32)
    }

    returned_path = export_to_onnx(
        model=model,
        config=dummy_config,
        output_path=output_path,
        calibration_data=calib_data
    )

    assert returned_path == output_path
    assert output_path.exists()

    calib_path = output_path.with_suffix(".npz")
    assert calib_path.exists()

    # Verify npz contents
    loaded_calib = np.load(calib_path)
    assert "input_img" in loaded_calib.files
    assert "input_lidar" in loaded_calib.files
    assert "input_sensors" in loaded_calib.files
    np.testing.assert_array_equal(loaded_calib["input_sensors"], calib_data["input_sensors"])
