"""
RCSIM AI Forge - ONNX Export Module
Copyright (c) 2026 RCSIM Team. All rights reserved.
License: RCSIM Proprietary

Moduł odpowiedzialny za eksport modeli PyTorch do formatu ONNX z poprawkami dla Hailo-8L.
Module responsible for exporting PyTorch models to ONNX format with Hailo-8L fixes.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Any, Tuple

import io
import numpy as np
import onnx
import torch
import torch.nn as nn

logger = logging.getLogger("ForgeExporter")

def export_to_onnx(
    model: nn.Module, 
    config: Dict[str, Any], 
    output_path: str | Path,
    calibration_data: Dict[str, np.ndarray] = None
) -> Path:
    """
    Eksportuje model do ONNX i aplikuje poprawki dla Hailo.
    Exports model to ONNX and applies Hailo-specific fixes.

    Args:
        model (nn.Module): Model do eksportu. / Model to export.
        config (Dict[str, Any]): Konfiguracja (img_res, sensory). / Configuration.
        output_path (str | Path): Ścieżka docelowa pliku .onnx. / Destination path.
        calibration_data (Dict[str, np.ndarray], optional): Dane do kalibracji NPU. / NPU calibration data.

    Returns:
        Path: Ścieżka do wyeksportowanego modelu. / Path to exported model.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    model.to("cpu")

    # 1. Przygotowanie danych wejściowych (Dummy inputs)
    res_raw = config.get("img_res", "160x120")
    if isinstance(res_raw, str):
        res = res_raw.split("x")
        w, h = int(res[0]), int(res[1])
    else:
        w, h = res_raw[0], res_raw[1]
    
    dummy_img = torch.randn(1, 3, h, w)
    
    lidar_len = int(config.get("lidar_beams", 60))
    sensor_len = int(config.get("sensor_len", 5))
    dummy_lidar = torch.randn(1, lidar_len)
    dummy_sensors = torch.randn(1, sensor_len)

    logger.info("Exporting to ONNX: %s", output_path)

    # 2. Eksport bazowy / Base export - zoptymalizowane przez bufor pamięci / optimized with memory buffer
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        (dummy_img, dummy_lidar, dummy_sensors),
        buffer,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input_img", "input_lidar", "input_sensors"],
        output_names=["steering_out", "throttle_out"],
        keep_initializers_as_inputs=False,
        verbose=False
    )

    # 3. Hailo Hotfix: Przywracanie kernel_shape dla Conv
    # Niektóre wersje PyTorch/ONNX gubią kernel_shape w atrybutach Conv, co blokuje kompilator Hailo.
    try:
        buffer.seek(0)
        onnx_model = onnx.load(buffer)
        initializers = {i.name: i for i in onnx_model.graph.initializer}
        fixed_nodes = 0

        for node in onnx_model.graph.node:
            if node.op_type == "Conv":
                # Sprawdź czy posiada atrybut kernel_shape
                has_kernel = any(attr.name == "kernel_shape" for attr in node.attribute)
                if not has_kernel and len(node.input) > 1 and node.input[1] in initializers:
                    weights = initializers[node.input[1]]
                    # Obsługa 1D, 2D, 3D Conv
                    if len(weights.dims) >= 3:
                        shape = list(weights.dims[2:])
                        attr = onnx.helper.make_attribute("kernel_shape", shape)
                        node.attribute.append(attr)
                        fixed_nodes += 1

        if fixed_nodes > 0:
            logger.info("Hailo Hotfix: Restored kernel_shape in %d nodes", fixed_nodes)
        
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX Check passed.")
    except Exception as e:
        logger.warning("Hailo Hotfix or check failed: %s", e)

    # Zapis finalnego modelu na dysk (⚡ Bolt performance fix)
    try:
        if 'onnx_model' in locals() and onnx_model is not None:
            onnx.save(onnx_model, str(output_path))
        else:
            with open(str(output_path), "wb") as f:
                f.write(buffer.getvalue())
    except Exception as e:
        logger.error("Failed to save final ONNX model to disk: %s", e)
        raise e

    # 4. Zapis danych kalibracyjnych jeśli podano
    if calibration_data is not None:
        calib_path = output_path.with_suffix(".npy")
        np.save(calib_path, calibration_data)
        logger.info("Calibration data saved to %s", calib_path)

    return output_path
