from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from flowreid.config import load_config
from flowreid.detect import bright_blob_detector, empty_detections
from flowreid.outputs import DetectionTable, read_detections
from flowreid.pipeline import run_detection
from flowreid.profiling import StageTimer
from flowreid.sources.base import Frame

from conftest import SYNTH_FRAMES


def test_pipeline_with_fake_detector(synthetic_video: Path, project_root: Path) -> None:
    cfg = load_config(
        root=project_root, overrides={"warmup_frames": 2, "tracker": {"kind": "none"}}
    )
    result = run_detection(
        str(synthetic_video),
        cfg,
        detector=bright_blob_detector(),
        root=project_root,
        run_name="test",
    )
    s = result.summary
    assert s["frames_processed"] == SYNTH_FRAMES
    assert s["mean_persons_per_frame"] == 1.0
    assert s["frames_with_person_ratio"] == 1.0
    assert s["stages"]["detect"]["n"] == SYNTH_FRAMES - 2  # ısınma kareleri hariç
    assert (result.run_dir / "annotated.mp4").stat().st_size > 0
    assert (
        json.loads((result.run_dir / "summary.json").read_text(encoding="utf-8"))["detector"]
        == "fake"
    )

    df, meta = read_detections(result.run_dir / "detections.parquet")
    assert len(df) == SYNTH_FRAMES
    assert meta["config_hash"] == s["config_hash"]
    # Dikdörtgen her karede 3 px sağa kayıyor: x1 = 5 + 3i
    expected_x1 = 5 + 3 * np.arange(SYNTH_FRAMES)
    np.testing.assert_allclose(df["x1"].to_numpy(), expected_x1, atol=1.0)
    assert df["t"].is_monotonic_increasing


def test_run_dir_is_never_overwritten(synthetic_video: Path, project_root: Path) -> None:
    cfg = load_config(root=project_root)
    run_detection(
        str(synthetic_video),
        cfg,
        detector=bright_blob_detector(),
        root=project_root,
        run_name="ayni",
        max_frames=3,
    )
    with pytest.raises(FileExistsError):
        run_detection(
            str(synthetic_video),
            cfg,
            detector=bright_blob_detector(),
            root=project_root,
            run_name="ayni",
            max_frames=3,
        )


def test_empty_detection_table_writes_valid_parquet(tmp_path: Path) -> None:
    table = DetectionTable()
    table.add(Frame(np.zeros((2, 2, 3), np.uint8), 0.0, 0, "s"), empty_detections())
    table.write(tmp_path / "bos.parquet", metadata={"x": 1})
    df, meta = read_detections(tmp_path / "bos.parquet")
    assert len(df) == 0 and meta == {"x": 1}


def test_stage_timer_percentiles_and_warmup() -> None:
    timer = StageTimer(warmup=1)
    timer.add("detect", 1000.0)  # ısınma: sayılmaz
    for ms in range(1, 101):
        timer.add("detect", float(ms))
    s = timer.summary()["detect"]
    assert s["n"] == 100
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["mean_ms"] == pytest.approx(50.5)


def test_duration_limits_file_source_by_media_time(
    synthetic_video: Path, project_root: Path
) -> None:
    cfg = load_config(root=project_root, overrides={"output": {"save_video": False}})
    result = run_detection(
        str(synthetic_video),
        cfg,
        detector=bright_blob_detector(),
        root=project_root,
        run_name="sure",
        duration_s=1.0,
    )
    assert result.summary["frames_processed"] == 10  # 10 FPS video, t = 0.0 … 0.9


def test_annotated_video_is_downscaled(synthetic_video: Path, project_root: Path) -> None:
    import cv2

    cfg = load_config(root=project_root, overrides={"output": {"video_max_side": 80}})
    result = run_detection(
        str(synthetic_video),
        cfg,
        detector=bright_blob_detector(),
        root=project_root,
        run_name="kucuk",
    )
    cap = cv2.VideoCapture(str(result.run_dir / "annotated.mp4"))
    ok, img = cap.read()
    cap.release()
    assert ok and img.shape[:2] == (60, 80)


def test_realtime_replay_reports_dropped_frames(synthetic_video: Path, project_root: Path) -> None:
    import time

    from flowreid.detect import FakeDetector

    def slow_boxes(img):  # ~4 FPS işleyen yavaş tespit edici
        time.sleep(0.25)
        return []

    cfg = load_config(root=project_root, overrides={"source": {"realtime": True}})
    result = run_detection(
        str(synthetic_video),
        cfg,
        detector=FakeDetector(slow_boxes),
        root=project_root,
        run_name="gercek-zaman",
        duration_s=2.0,
    )
    source = result.summary["source"]
    assert source["realtime_replay"] is True
    assert source["frames_dropped"] > 0
    assert result.summary["frames_processed"] < 20


def test_progress_callback_reports_start_and_ticks(
    synthetic_video: Path, project_root: Path
) -> None:
    events = []
    cfg = load_config(root=project_root, overrides={"output": {"save_video": False}})
    run_detection(
        str(synthetic_video),
        cfg,
        detector=bright_blob_detector(),
        root=project_root,
        run_name="ilerleme",
        progress=events.append,
        progress_every_s=0.0,  # her karede rapor
    )
    assert events[0]["event"] == "start"
    assert all(e["event"] == "tick" for e in events[1:])
    assert events[-1]["frames"] == SYNTH_FRAMES
    assert all(e["dropped"] == 0 for e in events)  # dosya kaynağında kare düşmez


def test_setup_logging_is_safe_to_call_twice() -> None:
    from flowreid.logs import setup_logging

    setup_logging()
    setup_logging(verbose=True)


def test_save_raw_records_live_frames_unrotated(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Canlı kaynak sahte VideoCapture ile; ham kayıt döndürmeden önceki kareyi saklamalı.
    import flowreid.pipeline as pipeline_mod
    from flowreid.sources import FileSource, LiveSource

    class Capture:
        def __init__(self) -> None:
            self.left = 40

        def isOpened(self) -> bool:  # noqa: N802 - OpenCV adı
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.left <= 0:
                return False, None
            self.left -= 1
            return True, np.full((60, 80, 3), 128, dtype=np.uint8)

        def get(self, prop: int) -> float:
            return 25.0

        def release(self) -> None:
            pass

    def fake_open(spec, cfg, max_frames=None, duration_s=None):
        return LiveSource("rtsp://sahte", capture_factory=lambda t: Capture(), max_frames=10)

    monkeypatch.setattr(pipeline_mod, "open_source", fake_open)
    cfg = load_config(
        root=project_root,
        overrides={"tracker": {"kind": "none"}, "output": {"save_raw": True, "save_video": False}},
    )
    result = run_detection(
        "rtsp://sahte",
        cfg,
        detector=bright_blob_detector(),
        root=project_root,
        run_name="ham-kayit",
        rotate_deg=90,
    )
    raw = result.run_dir / "raw.mp4"
    assert result.summary["raw_video"] == str(raw)
    frames = list(FileSource(raw))
    assert len(frames) == result.summary["frames_processed"]
    assert frames[0].image.shape == (60, 80, 3)  # döndürülmemiş
