"""Arayüzün arkasındaki parçalar: akış gruplama, geri sarma tamponu, geçiş vurgusu, dönüştürme."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from flowreid.config import CameraSpec, load_config
from flowreid.detect import bright_blob_detector
from flowreid.live import Engine
from flowreid.ui.activity import build_feed
from flowreid.viz import draw_crossings


def _act(seq, kind, cam, time_, direction="in", gate="kapi", level="info"):
    return {
        "seq": seq, "kind": kind, "camera": cam, "time": time_, "text": "x", "level": level,
        "gate": gate, "direction": direction, "track_id": seq,
    }  # fmt: skip


def test_feed_groups_crossings_per_camera_gate_minute() -> None:
    items = [  # en yeni üstte
        _act(6, "gecis", "a", "10:01:05", "out"),
        _act(5, "uyari", "a", "10:01:04", level="alarm"),
        _act(4, "gecis", "b", "10:01:03"),
        _act(3, "gecis", "a", "10:01:02"),
        _act(2, "gecis", "a", "10:00:59"),
        _act(1, "sistem", "a", "10:00:50"),
    ]
    rows = build_feed(items, {"gecis", "uyari", "sistem"})
    kinds = [(r["type"], r.get("camera"), r.get("minute")) for r in rows]
    assert kinds == [
        ("group", "a", "10:01"),
        ("single", "a", None),
        ("group", "b", "10:01"),
        ("group", "a", "10:00"),
        ("single", "a", None),
    ]
    assert (rows[0]["in"], rows[0]["out"]) == (1, 1)  # 10:01'de a/kapi: 1 giriş, 1 çıkış
    only_alerts = build_feed(items, {"uyari"})
    assert [r["level"] for r in only_alerts] == ["alarm"]
    assert len(build_feed(items, {"gecis"}, camera="b")) == 1
    assert len(build_feed(items, {"gecis"}, grouped=False)) == 4


def test_crossing_highlight_marks_only_recent_tracks() -> None:
    image = np.zeros((120, 160, 3), np.uint8)
    tracks = sv.Detections(
        xyxy=np.array([[20, 40, 50, 100], [100, 40, 130, 100]], float),
        confidence=np.array([0.9, 0.9]),
        tracker_id=np.array([7, 8]),
    )
    out = draw_crossings(image.copy(), tracks, {7: "in"})
    assert out[40:100, 10:60].any() and not out[40:100, 95:140].any()


def _engine(project_root: Path, **ui) -> Engine:
    cfg = load_config(root=project_root, overrides={"ui": ui} if ui else None)
    engine = Engine(cfg, root=project_root, detector_factory=lambda c: bright_blob_detector())
    engine.load_model(background=False)
    return engine


def test_dvr_buffer_keeps_recent_frames(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root, preview_fps=20, dvr_seconds=1.0)
    engine.add_camera(CameraSpec(id="k", source=str(synthetic_video)))
    engine.start("k")
    worker = engine.workers["k"]
    end = time.monotonic() + 20
    while worker.running and time.monotonic() < end:
        time.sleep(0.05)
    first, last, t_first, t_last = worker.dvr_bounds()
    assert last - first + 1 <= 20  # 1 sn × 20 FPS: eskiler atıldı
    assert t_last >= t_first
    seq, _, jpeg = worker.dvr_frame(first - 100)  # tampon dışı: en yakın uç
    assert seq == first
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) is not None
    assert (
        worker.preview_jpeg(engine.cfg.ui.preview_max_side, engine.cfg.ui.jpeg_quality)
        == (worker.dvr_frame(last)[2])
    )
    assert engine.snapshot("k")["is_live"] is False


def test_model_reload_requires_stopped_cameras(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root)
    engine.add_camera(CameraSpec(id="k", source=str(synthetic_video)))
    engine.start("k")
    with pytest.raises(RuntimeError, match="durdur"):
        engine.reload_model()
    engine.stop("k")
    engine.apply_settings({"detector.resolution": 768})
    assert engine.model_outdated()
    engine.reload_model()
    end = time.monotonic() + 10
    while engine.detector is None and time.monotonic() < end:
        time.sleep(0.05)
    assert engine.detector is not None and not engine.model_outdated()


def test_old_mp4v_video_is_transcoded_for_browser(tmp_path: Path) -> None:
    from flowreid.outputs import AnnotatedVideoWriter
    from flowreid.sessions import WEB_VIDEO, needs_transcode, read_session, transcode_for_browser
    from flowreid.sources import FileSource

    run = tmp_path / "eski"
    run.mkdir()
    writer = AnnotatedVideoWriter(run / "annotated.mp4", 10.0, "mp4v")
    for i in range(20):
        writer.write(np.full((64, 96, 3), 10 * i, np.uint8), i / 10)
    writer.close()
    (run / "summary.json").write_text("{}", encoding="utf-8")
    assert needs_transcode(run) and read_session(run).videos == []
    transcode_for_browser(run)
    assert not needs_transcode(run)
    assert read_session(run).videos == [WEB_VIDEO]
    times = [f.t for f in FileSource(run / WEB_VIDEO)]
    assert len(times) == 20 and abs(times[-1] - 1.9) < 0.01
