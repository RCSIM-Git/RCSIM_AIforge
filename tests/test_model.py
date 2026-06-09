import torch
import pytest
from src.training.model import ForgePilotNet

def test_forge_pilot_net_forward():
    # Arrange
    config = {
        "lidar_beams": 12,
        "sensor_len": 1
    }
    model = ForgePilotNet(config)

    # Create dummy input tensors
    batch_size = 4
    channels = 3
    height, width = 64, 64

    img = torch.randn(batch_size, channels, height, width)
    lidar = torch.randn(batch_size, config["lidar_beams"])
    sensors = torch.randn(batch_size, config["sensor_len"])

    # Act
    steering, throttle = model(img, lidar, sensors)

    # Assert
    assert isinstance(steering, torch.Tensor)
    assert isinstance(throttle, torch.Tensor)
    assert steering.shape == (batch_size, 1)
    assert throttle.shape == (batch_size, 1)

    # Check activation ranges
    # steering is generated using torch.tanh, so it should be in [-1, 1]
    assert torch.all(steering >= -1.0) and torch.all(steering <= 1.0)

    # throttle is generated using torch.sigmoid, so it should be in [0, 1]
    assert torch.all(throttle >= 0.0) and torch.all(throttle <= 1.0)
