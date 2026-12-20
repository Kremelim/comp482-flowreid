"""Takip + kapı sayımının hat içinde uçtan uca testi (model yok, sentetik video)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from flowreid.config import GateConfig, SceneConfig, load_config
from flowreid.detect import bright_blob_detector
from flowreid.pipeline import run_pipeline

from conftest import SYNTH_FRAMES


def test_walking_box_is_tracked_and_counted_once(synthetic_video: Path, project_root: Path) -> None:
    # Sentetik videoda dikdörtgen x = 5 + 3i ile sağa yürüyor; kapı x = 60'ta, içerisi sağ taraf.
    scene = SceneConfig(
        gates=[GateConfig(name="kapi", p1=(60, 0), p2=(60, 120), in_point=(150, 60))],
        band_px=5,
        debounce_s=1.0,
    )
    for kind in ("bytetrack", "ocsort", "botsort"):
        cfg = load_config(
            root=project_root,
            overrides={
                "tracker": {"kind": kind, "min_consecutive_frames": 1},
                "output": {"save_video": True},
            },
        )
        result = run_pipeline(
            str(synthetic_video),
            cfg,
            detector=bright_blob_detector(),
            root=project_root,
            run_name=f"takip-{kind}",
            scene=scene,
        )
        s = result.summary
        assert s["tracker"] == kind
        assert s["unique_tracks"] == 1, kind
        assert s["gate_counts"] == {"kapi": {"in": 1, "out": 0}}, kind
        events = pd.read_parquet(result.run_dir / "events.parquet")
        assert events.direction.tolist() == ["in"]
        tracks = pd.read_parquet(result.run_dir / "detections.parquet")
        assert tracks.track_id.nunique() == 1 and (tracks.track_id >= 0).all()
        assert len(tracks) >= SYNTH_FRAMES - 2  # ilk kareler onay bekleyebilir


def test_rotation_is_applied_before_detection_and_saved(
    synthetic_video: Path, project_root: Path
) -> None:
    import pytest
    import yaml

    from flowreid.detect.fake import FakeDetector
    from flowreid.pipeline import resolve_rotation

    from conftest import SYNTH_SIZE

    shapes = []
    detector = FakeDetector(lambda img: shapes.append(img.shape[:2]) or [])
    scene = SceneConfig(
        rotate=90, gates=[GateConfig(name="k", p1=(0, 80), p2=(120, 80), in_point=(60, 150))]
    )
    cfg = load_config(root=project_root, overrides={"output": {"save_video": False}})
    result = run_pipeline(
        str(synthetic_video),
        cfg,
        detector=detector,
        root=project_root,
        run_name="dondurme",
        scene=scene,
        max_frames=5,
    )
    w, h = SYNTH_SIZE
    assert set(shapes) == {(w, h)}  # 90° sonra yükseklik = özgün genişlik
    assert result.summary["rotate"] == 90
    saved = yaml.safe_load((result.run_dir / "scene.yaml").read_text(encoding="utf-8"))
    assert saved["rotate"] == 90
    assert resolve_rotation(None, None) == 0
    assert resolve_rotation(None, 180) == 180
    assert resolve_rotation(scene, None) == 90
    with pytest.raises(ValueError, match="çelişki"):
        resolve_rotation(scene, 0)
