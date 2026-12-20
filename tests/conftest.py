from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

SYNTH_FPS = 10.0
SYNTH_FRAMES = 40
SYNTH_SIZE = (160, 120)  # (w, h)


def write_synthetic_video(path: Path, frames: int = SYNTH_FRAMES, fps: float = SYNTH_FPS) -> Path:
    """Soldan sağa yürüyen beyaz bir dikdörtgen: 'kişi' yerine geçer, konumu her karede bilinir."""
    w, h = SYNTH_SIZE
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        x = 5 + i * 3
        cv2.rectangle(img, (x, 40), (x + 20, 100), (255, 255, 255), -1)
        writer.write(img)
    writer.release()
    return path


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    return write_synthetic_video(tmp_path / "synthetic.mp4")


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    """Gerçek configs/ klasörünü kopyalayan geçici proje kökü (runs/ testte kirlenmesin)."""
    real_root = Path(__file__).resolve().parents[1]
    root = tmp_path / "proj"
    (root / "configs" / "machines").mkdir(parents=True)
    (root / "configs" / "default.yaml").write_text(
        (real_root / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    for f in (real_root / "configs" / "machines").glob("*.yaml"):
        (root / "configs" / "machines" / f.name).write_text(
            f.read_text(encoding="utf-8"), encoding="utf-8"
        )
    return root
