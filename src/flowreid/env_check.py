"""Ortam kontrolü: iki makinede aynı sürümlerin ve GPU'nun görüldüğünü doğrular."""

from __future__ import annotations

import importlib.metadata as md
import platform
import sys
from typing import Any

_PACKAGES = [
    "torch",
    "torchvision",
    "rfdetr",
    "supervision",
    "opencv-python",
    "av",
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic",
]


def collect_env() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {},
    }
    for pkg in _PACKAGES:
        try:
            env["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            env["packages"][pkg] = None
    try:
        import torch

        env["cuda_available"] = torch.cuda.is_available()
        env["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env["gpu"] = props.name
            env["gpu_vram_gb"] = round(props.total_memory / 1024**3, 1)
            env["cudnn"] = torch.backends.cudnn.version()
    except Exception as exc:  # torch kurulumu bozuksa bile raporu üret
        env["torch_error"] = repr(exc)
    return env


def format_env(env: dict[str, Any]) -> str:
    lines = [
        f"Python     : {env['python']}",
        f"Platform   : {env['platform']}",
        f"CUDA       : {'var' if env.get('cuda_available') else 'YOK'}"
        f" (torch CUDA {env.get('torch_cuda')}, cuDNN {env.get('cudnn')})",
        f"GPU        : {env.get('gpu', '-')} ({env.get('gpu_vram_gb', '-')} GB)",
        "Paketler   : " + ", ".join(f"{k} {v}" for k, v in env["packages"].items()),
    ]
    if "torch_error" in env:
        lines.append(f"torch hatası: {env['torch_error']}")
    return "\n".join(lines)
