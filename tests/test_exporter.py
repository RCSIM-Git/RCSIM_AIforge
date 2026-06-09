import pytest
import torch
import torch.nn as nn
from pathlib import Path
from src.export.onnx_exporter import export_to_onnx

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, kernel_size=3)
        self.fc = nn.Linear(64*118*158, 2)
    def forward(self, img, lidar, sensors):
        x = self.conv(img)
        x = x.view(x.size(0), -1)
        return self.fc(x), self.fc(x)

def test_export(tmp_path):
    model = DummyModel()
    config = {"img_res": "160x120", "lidar_beams": 60, "sensor_len": 5}
    output_path = tmp_path / "test_output.onnx"
    export_to_onnx(model, config, str(output_path))
    assert output_path.exists()
