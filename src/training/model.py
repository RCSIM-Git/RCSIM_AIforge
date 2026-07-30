"""
RCSIM AI Forge - Professional Model Architectures
Copyright (c) 2026 RCSIM Team. All rights reserved.
License: GNU GPLv3 (GNU General Public License v3.0 or later)
"""

from typing import Tuple, Dict, Any
import torch
import torch.nn as nn

class ForgePilotNet(nn.Module):
    """
    Zaawansowana architektura multimodalna (V40.1).
    Zoptymalizowana pod Hailo-8L, w pełni agnostyczna względem rozdzielczości wejściowej.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        
        # Pobieranie parametrów z konfiguracji
        self.lidar_len = int(config.get("lidar_beams", 12))
        self.sensor_len = int(config.get("sensor_len", 1))
        
        # QAT Stubs
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

        # 1. Koder Wizyjny (Vision Encoder)
        # Niezależny od rozdzielczości dzięki AdaptiveAvgPool2d
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(24),
            nn.Conv2d(24, 36, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(36),
            nn.Conv2d(36, 48, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(48),
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.AdaptiveAvgPool2d((1, 1)), # Sprowadza dowolną rozdzielczość do (64, 1, 1)
        )

        # 2. Koder Sensoryczny (Sensor Encoder)
        self.sensor_encoder = nn.Sequential(
            nn.Conv2d(self.lidar_len + self.sensor_len, 64, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=1),
            nn.ReLU(),
        )

        # 3. Fuzja i Głowica Wyjściowa
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1),
            nn.ReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(),
        )

        self.output_head = nn.Conv2d(64, 2, kernel_size=1)

    def forward(self, img: torch.Tensor, lidar: torch.Tensor, sensors: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Quantize inputs
        img = self.quant(img)
        
        # Sensory -> format 4D dla Hailo (N, C, 1, 1)
        s_combined = torch.cat([lidar, sensors], dim=1).unsqueeze(-1).unsqueeze(-1)
        s_combined = self.quant(s_combined)

        # Vision Path
        img_feats = self.image_encoder(img)
        
        # Sensor Path
        sensor_feats = self.sensor_encoder(s_combined)

        # Fusion Path
        combined = torch.cat([img_feats, sensor_feats], dim=1)
        fusion_out = self.fusion(combined)

        # Output Path (2 kanały: Steering, Throttle)
        raw_out = self.output_head(fusion_out)
        raw_out = self.dequant(raw_out)
        
        steering = torch.tanh(raw_out[:, 0, 0, 0])
        throttle = torch.sigmoid(raw_out[:, 1, 0, 0])

        return steering.unsqueeze(-1), throttle.unsqueeze(-1)
