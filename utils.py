"""Reproducibility helpers, directory setup, and environment recording."""

import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Dict, Any

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch
import torchvision

import config


def ensure_directories() -> None:
    """Create required project output directories if they do not exist."""
    for directory in (
        config.DATA_DIR,
        config.MODELS_DIR,
        config.RESULTS_DIR,
        config.PLOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = config.SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collect_environment_info(device: torch.device = config.DEVICE) -> Dict[str, Any]:
    """Capture hardware and software environment metadata for reproducibility."""
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "processor": platform.processor() or "Unknown",
        "cpu_count_logical": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "device_used": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
        "pandas_version": pd.__version__,
        "random_seed": config.SEED,
    }
    return info


def save_environment_info(
    info: Dict[str, Any], path: Path = config.ENV_INFO_PATH
) -> None:
    """Save environment metadata to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
