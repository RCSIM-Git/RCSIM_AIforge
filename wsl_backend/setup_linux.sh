#!/bin/bash
# Copyright (c) 2026 RCSIM Team. All rights reserved.
# License: GNU GPLv3 (GNU General Public License v3.0 or later)
# 
# RCSIM AI Forge - Linux Setup Script (V9.6 BILINGUAL)
# Sets up Miniconda and Hailo DFC v3.33.0

set -e

echo "============================================================"
echo "      RCSIM AI FORGE - LINUX BACKEND SETUP"
echo "============================================================"

# 1. Update system packages
echo "[1/5] Updating system packages..."
apt-get update && apt-get install -y wget curl git build-essential libpython3-dev python3-dev graphviz libgraphviz-dev pkg-config

# 2. Install Miniconda (if not present)
if [ ! -d "/root/miniconda3" ]; then
    echo "[2/5] Installing Miniconda..."
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
    bash miniconda.sh -b -p /root/miniconda3
    rm miniconda.sh
    echo "[+] Miniconda installed."
else
    echo "[2/5] Miniconda already installed. Skipping."
fi

CONDA_PATH="/root/miniconda3/bin/conda"

# Accept ToS if needed
echo "[*] Ensuring Conda ToS are accepted..."
$CONDA_PATH tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
$CONDA_PATH tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# 3. Create Conda Environment
echo "[3/5] Creating Conda environment: hailo_env (Python 3.10)..."
if ! $CONDA_PATH info --envs | grep -q "hailo_env"; then
    $CONDA_PATH create -n hailo_env python=3.10 -y
else
    echo "[+] Environment hailo_env already exists."
fi

# 4. Install Dependencies
echo "[4/5] Installing PyTorch and requirements..."
/root/miniconda3/envs/hailo_env/bin/pip install torch torchvision torchaudio numpy==1.23.5 rich

# 5. Install Hailo DFC
echo "[5/5] Installing Hailo Dataflow Compiler..."
DFC_WHL="hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl"
if [ -f "$DFC_WHL" ]; then
    /root/miniconda3/envs/hailo_env/bin/pip install "$DFC_WHL"
    echo "[+] Hailo DFC installed successfully."
else
    echo "[!] Warning: $DFC_WHL not found. Skipping DFC installation."
fi

echo "============================================================"
echo "[SUCCESS] Hailo Converter Configuration Finished!"
echo "============================================================"
