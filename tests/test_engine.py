from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from flowreid.config import CameraSpec, GateConfig, SceneConfig, load_cameras, load_config
from flowreid.detect import bright_blob_detector
from flowreid.live import Engine


def _engine(project_root: Path, **ui) -> Engine:
    cfg = load_config(
        root=project_root,
        overrides={"tracker": {"min_consecutive_frames": 1}, "ui": ui}
        if ui
        else {"tracker": {"min_consecutive_frames": 1}},
    )
    engine = Engine(cfg, root=project_root, detector_factory=lambda c: bright_blob_detector())
    engine.load_model(background=False)
    assert engine.model_status == "hazır"
    return engine


def _wait(predicate, timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("zaman aşımı")


def test_cameras_are_saved_and_loaded(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root)
    engine.add_camera(CameraSpec(id="kapi", source=str(synthetic_video)))
    cams = load_cameras(project_root)
    assert [c.id for c in cams] == ["kapi"]
    assert cams[0].scene == "configs/scenes/kapi.local.yaml"  # varsayılan sahne yolu
    assert Engine(engine.cfg, root=project_root).cameras.keys() == {"kapi"}
    engine.remove_camera("kapi")
    assert load_cameras(project_root) == []


def test_worker_counts_and_writes_outputs(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root)
    engine.add_camera(CameraSpec(id="kapi", source=str(synthetic_video), realtime=False))
    gate = GateConfig(name="kapi", p1=(60, 0), p2=(60, 120), in_point=(150, 60))
    frame = engine.grab_frame("kapi")  # çalışmıyorken kaynağı açıp tek kare okur
    assert frame.shape == (120, 160, 3)
    path = engine.save_scene("kapi", SceneConfig(gates=[gate], band_px=5, debounce_s=1), frame)
    assert path.is_file() and (path.parent / "kapi.local.ref.jpg").is_file()

    engine.start("kapi")
    worker = engine.workers["kapi"]
    _wait(lambda: not worker.running)
    snap = engine.snapshot("kapi")
    assert snap["status"] == "bitti", snap
    assert snap["counts"] == {"kapi": {"in": 1, "out": 0}}
    assert [e["direction"] for e in snap["events"]] == ["in"]
    run_dir = Path(snap["run_dir"])
    assert (run_dir / "events.jsonl").is_file() and (run_dir / "summary.json").is_file()
    # Referans kare kaydedildiği için kayma izleme açık (davranışı test_processing.py'de).
    assert worker.summary["camera_shift"] is not None
    jpeg = worker.preview_jpeg(max_side=96, quality=70)
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert max(image.shape[:2]) == 96
    assert worker.preview_jpeg(96, 70) is jpeg  # aynı kare: yeniden kodlanmaz


def test_stop_interrupts_a_running_camera(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root)
    # Dosya varsayılan olarak gerçek hızında oynar (canlı gibi): 40 kare ~4 sn
    engine.add_camera(CameraSpec(id="yavas", source=str(synthetic_video)))
    engine.start("yavas")
    worker = engine.workers["yavas"]
    _wait(lambda: worker.snapshot()["frames"] > 2)
    engine.stop("yavas")
    assert not worker.running
    snap = worker.snapshot()
    assert snap["status"] == "durdu" and worker.summary["interrupted"]
    assert snap["frames"] < 40


def test_two_cameras_share_one_model_sequentially(
    project_root: Path, synthetic_video: Path
) -> None:
    inside = []
    lock = threading.Lock()
    base = bright_blob_detector()

    class CountingDetector:
        name = "sayan"

        def detect(self, image):
            with lock:
                inside.append(1)
                concurrent = len(inside)
            time.sleep(0.002)
            with lock:
                inside.pop()
            assert concurrent == 1, "iki kamera aynı anda modele girdi"
            return base.detect(image)

    cfg = load_config(root=project_root)
    engine = Engine(cfg, root=project_root, detector_factory=lambda c: CountingDetector())
    engine.load_model(background=False)
    for cam in ("a", "b"):
        engine.add_camera(CameraSpec(id=cam, source=str(synthetic_video), realtime=False))
        engine.start(cam)
    _wait(lambda: not any(w.running for w in engine.workers.values()))
    assert all(engine.snapshot(c)["status"] == "bitti" for c in ("a", "b"))


def test_bad_source_shows_error_instead_of_crashing(project_root: Path) -> None:
    engine = _engine(project_root)
    engine.add_camera(CameraSpec(id="yok", source=str(project_root / "olmayan.mp4")))
    engine.start("yok")
    _wait(lambda: not engine.workers["yok"].running)
    snap = engine.snapshot("yok")
    assert snap["status"] == "hata" and snap["error"]
