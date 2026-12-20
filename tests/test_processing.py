from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from flowreid.config import GateConfig, SceneConfig, ZoneConfig, load_config
from flowreid.detect import bright_blob_detector
from flowreid.pipeline import run_pipeline
from flowreid.sources import FileSource

# Sentetik videoda parlak dikdörtgen x = 5 + 3i ile sağa yürüyor (bkz. conftest).
GATE = GateConfig(name="kapi", p1=(60, 0), p2=(60, 120), in_point=(150, 60))


def _cfg(project_root: Path, **output):
    return load_config(
        root=project_root,
        overrides={
            "tracker": {"min_consecutive_frames": 1},
            "output": {"save_video": False, **output},
        },
    )


def test_ignore_zone_hides_walker_and_its_crossing(
    synthetic_video: Path, project_root: Path
) -> None:
    # Bölge kapının etrafını kaplıyor: kutu oradayken takipçiye hiç verilmez, geçiş sayılmaz.
    zone = ZoneConfig(name="tabela", polygon=[(40, 0), (90, 0), (90, 120), (40, 120)])
    for zones, expected in (([], {"in": 1, "out": 0}), ([zone], {"in": 0, "out": 0})):
        scene = SceneConfig(gates=[GATE], zones=zones, band_px=5, debounce_s=1.0)
        result = run_pipeline(
            str(synthetic_video),
            _cfg(project_root),
            detector=bright_blob_detector(),
            root=project_root,
            run_name=f"bolge-{len(zones)}",
            scene=scene,
        )
        assert result.summary["gate_counts"] == {"kapi": expected}
        assert (result.summary["zone_ignored"] > 0) == bool(zones)


def test_events_are_logged_live_as_jsonl(synthetic_video: Path, project_root: Path) -> None:
    scene = SceneConfig(gates=[GATE], band_px=5, debounce_s=1.0)
    result = run_pipeline(
        str(synthetic_video),
        _cfg(project_root),
        detector=bright_blob_detector(),
        root=project_root,
        run_name="jsonl",
        scene=scene,
    )
    lines = (result.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["direction"] for r in rows] == ["in"]
    assert rows[0]["gate"] == "kapi" and "wall_time" in rows[0]


def _textured_walk_video(path: Path, frames: int = 30) -> Path:
    """Dokulu sabit arka plan (duvar, yol) üstünde yürüyen koyu bir kutu."""
    from flowreid.outputs import RawVideoWriter

    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (24, 32), dtype=np.uint8)
    background = cv2.cvtColor(cv2.resize(noise, (320, 240), interpolation=cv2.INTER_CUBIC),
                              cv2.COLOR_GRAY2BGR)  # fmt: skip
    writer = RawVideoWriter(path)
    for i in range(frames):
        frame = background.copy()
        cv2.rectangle(frame, (20 + 8 * i, 100), (50 + 8 * i, 180), (10, 10, 10), -1)
        writer.write(frame, i / 10)
    writer.close()
    return path


def test_camera_shift_is_reported_against_reference(tmp_path: Path, project_root: Path) -> None:
    video = _textured_walk_video(tmp_path / "doku.mp4")
    first = next(iter(FileSource(video))).image
    moved = cv2.warpAffine(
        first, np.float32([[1, 0, 25], [0, 1, 0]]), first.shape[1::-1],
        borderMode=cv2.BORDER_REFLECT,
    )  # fmt: skip
    cfg = load_config(
        root=project_root,
        overrides={
            "output": {"save_video": False},
            "monitor": {"shift_check_s": 0.2, "shift_confirm_checks": 2},
        },
    )
    for reference, alarmed in ((first, False), (moved, True)):
        result = run_pipeline(
            str(video),
            cfg,
            detector=bright_blob_detector(),
            root=project_root,
            run_name=f"kayma-{alarmed}",
            scene=SceneConfig(),
            reference=reference,
        )
        shift = result.summary["camera_shift"]
        assert (shift["alarms"] > 0) == alarmed, shift
        if alarmed:
            assert 20 <= shift["max_px"] <= 30, shift
        else:
            assert shift["max_px"] < 5, shift  # yürüyen kişi kayma sayılmıyor


def test_realtime_replay_reports_processing_latency(
    synthetic_video: Path, project_root: Path
) -> None:
    cfg = load_config(
        root=project_root,
        overrides={"source": {"realtime": True}, "output": {"save_video": False}},
    )
    result = run_pipeline(
        str(synthetic_video), cfg, detector=bright_blob_detector(), root=project_root,
        run_name="gecikme",
    )  # fmt: skip
    latency = result.summary["stages"]["latency"]
    assert latency["n"] > 0 and 0 <= latency["p50_ms"] < 500
