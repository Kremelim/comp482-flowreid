"""Altın klip regresyonu. Yerel veri ve GPU gerektirir:  uv run pytest -m golden"""

from __future__ import annotations

import pytest

from flowreid import golden
from flowreid.config import DetectorConfig, find_project_root

ROOT = find_project_root()
ENTRIES = golden.load_manifest(ROOT)


def test_compare_logic() -> None:
    entry = {
        "expected": {"mean_persons_per_frame": 10.0, "frames_with_person_ratio": 1.0},
        "tolerance": golden.DEFAULT_TOLERANCE,
    }
    assert (
        golden.compare(entry, {"mean_persons_per_frame": 10.5, "frames_with_person_ratio": 0.97})
        == []
    )
    assert (
        len(golden.compare(entry, {"mean_persons_per_frame": 8.0, "frames_with_person_ratio": 0.8}))
        == 2
    )


@pytest.mark.golden
@pytest.mark.parametrize("entry", ENTRIES, ids=[e["name"] for e in ENTRIES])
def test_golden_clip(entry: dict) -> None:
    from flowreid.detect.rfdetr_detector import RFDETRDetector

    clip = ROOT / entry["clip"]
    if not clip.is_file():
        pytest.skip(f"klip yerelde yok: {entry['clip']} (flowreid samples ile indir)")
    assert golden.sha256_file(clip) == entry["sha256"], "klip dosyası manifesttekiyle aynı değil"
    detector = RFDETRDetector(DetectorConfig(**entry["detector"]))
    measured = golden.measure_clip(clip, detector, entry["frames"])
    assert golden.compare(entry, measured) == []
