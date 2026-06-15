"""
RCSIM AI Forge - Multi-Session Fusion Loader (V5)
Copyright (c) 2026 RCSIM Team. All rights reserved.
License: RCSIM Proprietary

Moduł obsługujący zarówno format CSV (RCSIM Standard) jak i format JSON Record (Donkey Car Legacy).
Module supporting both CSV (RCSIM Standard) and JSON Record (Donkey Car Legacy) formats.
"""

import os
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset
from PIL import Image, ImageEnhance
import logging
import random
from glob import glob

logger = logging.getLogger(__name__)

class SingleSessionDataset(Dataset):
    """Obsługa pojedynczej sesji (CSV lub JSON Records)."""
    def __init__(self, directory, transform=None, augment=False, config=None):
        self.directory = directory
        self.transform = transform
        self.augment = augment
        self.config = config or {}
        
        self.img_res = self.config.get("img_res", (160, 120))
        self.lidar_beams = self.config.get("lidar_beams", 12)
        self.sensor_len = self.config.get("sensor_len", 1)
        
        self.is_json_format = False
        self.records = []
        
        # 1. Sprawdź format / Check format
        tel_path = os.path.join(directory, "telemetry.csv")
        if os.path.exists(tel_path):
            self.data = pd.read_csv(tel_path)
            self._normalize_columns()
            self.is_json_format = False
        else:
            # Szukaj plików record_*.json / Look for record_*.json
            json_files = glob(os.path.join(directory, "record_*.json"))
            if not json_files:
                raise FileNotFoundError(f"Nie znaleziono danych (telemetry.csv lub record_*.json) w {directory}")
            
            # Sortuj numerycznie / Sort numerically
            json_files.sort(key=lambda x: int(os.path.basename(x).split('_')[1].split('.')[0]))
            self.records = json_files
            self.is_json_format = True
            self._parsed_cache = [None] * len(self.records)
            
        self.img_dir = os.path.join(directory, "images")
        # Jeśli images nie istnieje, szukaj w głównym katalogu (częste w formacie Donkey)
        if not os.path.exists(self.img_dir):
            self.img_dir = directory

    def _normalize_columns(self):
        mapping = {
            'user/angle': 'angle', 
            'steering': 'angle', 
            'user/throttle': 'throttle', 
            'throttle': 'throttle', 
            'image': 'image_path', 
            'cam/image_array': 'image_path'
        }
        for old, new in mapping.items():
            if old in self.data.columns:
                self.data[new] = self.data[old]

    def __len__(self):
        return len(self.records) if self.is_json_format else len(self.data)

    def __getitem__(self, idx):
        if self.is_json_format:
            if self._parsed_cache[idx] is None:
                with open(self.records[idx], 'r') as f:
                    row = json.load(f)
                angle = float(row.get('user/angle', 0.0))
                throttle = float(row.get('user/throttle', 0.0))
                img_filename = row.get('cam/image_array', "")

                # LiDAR (Donkey style: 360 values usually)
                lidar_raw = row.get('lidar/raw', [])
                if isinstance(lidar_raw, list) and len(lidar_raw) > 0:
                    # Downsample do lidar_beams
                    lidar = np.array(lidar_raw, dtype=np.float32)
                    # Prosty resampling (średnia z okien)
                    chunk_size = len(lidar) // self.lidar_beams
                    if chunk_size > 0:
                        lidar = lidar[:chunk_size * self.lidar_beams].reshape(self.lidar_beams, chunk_size).mean(axis=1)
                    else:
                        lidar = np.pad(lidar, (0, max(0, self.lidar_beams - len(lidar))))[:self.lidar_beams]
                else:
                    lidar = np.zeros(self.lidar_beams, dtype=np.float32)

                # Sensors (Speed)
                speed = float(row.get('telemetry/speed', 0.0))
                sensors = np.array([speed], dtype=np.float32)

                lidar_tensor = torch.tensor(lidar, dtype=torch.float32)
                sensors_tensor = torch.tensor(sensors[:self.sensor_len], dtype=torch.float32)

                self._parsed_cache[idx] = (angle, throttle, img_filename, lidar_tensor, sensors_tensor)

            angle, throttle, img_filename, lidar_tensor, sensors_tensor = self._parsed_cache[idx]
            
        else:
            row = self.data.iloc[idx]
            angle = float(row.get('angle', 0.0))
            throttle = float(row.get('throttle', 0.0))
            img_filename = str(row.get('image_path', ""))
            
            lidar_cols = [c for c in self.data.columns if "lidar_zone" in c]
            lidar = row[lidar_cols].values.astype(np.float32) / 5.0 if lidar_cols else np.zeros(self.lidar_beams)
            if len(lidar) < self.lidar_beams:
                lidar = np.pad(lidar, (0, self.lidar_beams - len(lidar)))
            lidar = lidar[:self.lidar_beams]
            
            sensor_cols = [c for c in ['speed'] if c in self.data.columns]
            sensors = row[sensor_cols].values.astype(np.float32) if sensor_cols else np.zeros(self.sensor_len)

            lidar_tensor = torch.tensor(lidar, dtype=torch.float32)
            sensors_tensor = torch.tensor(sensors[:self.sensor_len], dtype=torch.float32)

        # Image loading
        img_path = os.path.join(self.img_dir, img_filename)
        try:
            image = Image.open(img_path).convert('RGB').resize(self.img_res)
        except:
            image = Image.new('RGB', self.img_res)

        if self.augment:
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                angle = -angle
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))

        if self.transform:
            image = self.transform(image)

        return (
            image, 
            lidar_tensor,
            sensors_tensor,
            torch.tensor([angle, throttle], dtype=torch.float32)
        )

def MonacoForgeDataset(directories, **kwargs):
    """Fabryka datasetu obsługująca jeden lub wiele folderów."""
    if isinstance(directories, str):
        directories = [directories]
    
    datasets = []
    for d in directories:
        try:
            datasets.append(SingleSessionDataset(d, **kwargs))
            logger.info(f"Loaded session: {d} (Size: {len(datasets[-1])})")
        except Exception as e:
            logger.warning(f"Skipping {d}: {e}")
            
    if not datasets:
        raise ValueError("Nie udało się załadować żadnej sesji!")
        
    return ConcatDataset(datasets)
