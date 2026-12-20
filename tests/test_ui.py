"""Arayüzün tarayıcısız testi: NiceGUI'nin kullanıcı benzetimi (sayfayı Python'da kurar)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from flowreid.config import CameraSpec, GateConfig, SceneConfig, load_cameras, load_config
from flowreid.detect import bright_blob_detector
from flowreid.live import Engine
from flowreid.ui.app import create_root

NAME_FIELD = "Ad (küçük harf, rakam, - _)"


def _engine(project_root: Path) -> Engine:
    cfg = load_config(root=project_root, overrides={"tracker": {"min_consecutive_frames": 1}})
    engine = Engine(cfg, root=project_root, detector_factory=lambda c: bright_blob_detector())
    engine.load_model(background=False)
    return engine


def test_live_page_adds_a_camera(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root)

    async def scenario() -> None:
        async with user_simulation(root=create_root(engine)) as user:
            await user.open("/")
            await user.should_see("Henüz kamera yok")
            user.find("Kamera ekle").click()
            user.find(NAME_FIELD).type("kapi")
            user.find("Kaynak").type(str(synthetic_video))
            user.find("Ekle").click()
            await user.should_see("'kapi' eklendi")
            await user.should_see("Başlat")

    asyncio.run(scenario())
    assert [c.id for c in load_cameras(project_root)] == ["kapi"]


def test_invalid_camera_name_is_rejected(project_root: Path) -> None:
    engine = _engine(project_root)

    async def scenario() -> None:
        async with user_simulation(root=create_root(engine)) as user:
            await user.open("/kameralar")
            user.find("Kamera ekle").click()
            user.find(NAME_FIELD).type("Büyük Harf")
            user.find("Kaynak").type("webcam:0")
            user.find("Ekle").click()
            await user.should_see("Kaydedilemedi")

    asyncio.run(scenario())
    assert engine.cameras == {}


def test_every_page_opens(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root)
    engine.add_camera(CameraSpec(id="kapi", source=str(synthetic_video), realtime=False))

    async def scenario() -> None:
        async with user_simulation(root=create_root(engine)) as user:
            for path, text in (
                ("/kameralar", "Kamera listesi"),
                ("/kamera/kapi", "Sayaçlar"),
                ("/analitik", "Geçişler"),
                ("/kayitlar", "Henüz kayıt yok"),
                ("/gecikme", "Uçtan uca gecikme testi"),
                ("/ayarlar", "Yeni iz eşiği"),
            ):
                await user.open(path)
                await user.should_see(text)
            await user.open("/sahne/kapi")
            await user.should_see("Hazır. Görüntünün üstüne tıkla.", retries=50)

    asyncio.run(scenario())


def test_finished_session_shows_its_crossings(project_root: Path, synthetic_video: Path) -> None:
    engine = _engine(project_root)
    engine.add_camera(
        CameraSpec(id="kapi", source=str(synthetic_video), realtime=False, save_video=True)
    )
    gate = GateConfig(name="kapi", p1=(60, 0), p2=(60, 120), in_point=(150, 60))
    frame = engine.grab_frame("kapi")
    engine.save_scene("kapi", SceneConfig(gates=[gate], band_px=5, debounce_s=1), frame)
    engine.start("kapi")
    end = time.monotonic() + 20
    while engine.workers["kapi"].running and time.monotonic() < end:
        time.sleep(0.05)
    engine.poll_status()  # bekçinin bir turu: "Kamera bitti" etkinliği
    run_name = Path(engine.snapshot("kapi")["run_dir"]).name

    async def scenario() -> None:
        async with user_simulation(root=create_root(engine)) as user:
            await user.open("/kayitlar")
            await user.should_see("Oturumlar")
            table = user.find(ui.table).elements.pop()
            assert table.rows[0]["name"] == run_name and table.rows[0]["camera"] == "kapi"
            assert table.rows[0]["in"] == 1
            await user.open(f"/kayitlar/{run_name}")
            await user.should_see("Geçişler (1)")
            await user.should_see("Açıklamalı video")  # H.264: tarayıcıda oynar
            await user.open("/")
            # sağ paneldeki etkinlik akışı: aynı dakikadaki geçişler tek grup satırında
            await user.should_see(" giriş  #")

    asyncio.run(scenario())


def test_settings_are_saved_to_local_file_and_reset(project_root: Path) -> None:
    from flowreid.config import read_local_settings

    engine = _engine(project_root)
    assert engine.cfg.tracker.activation_threshold == 0.5
    engine.apply_settings({"tracker.activation_threshold": 0.4, "ui.dvr_seconds": 30})
    assert engine.cfg.tracker.activation_threshold == 0.4
    local = read_local_settings(None, project_root)
    assert local == {"tracker": {"activation_threshold": 0.4}, "ui": {"dvr_seconds": 30}}
    assert engine.default_cfg().tracker.activation_threshold == 0.5  # varsayılan değişmedi
    try:
        engine.apply_settings({"tracker.activation_threshold": 7})  # geçersiz: dosyaya yazılmaz
    except Exception:
        pass
    assert read_local_settings(None, project_root)["tracker"]["activation_threshold"] == 0.4
    engine.reset_settings(["tracker.activation_threshold"])
    assert read_local_settings(None, project_root) == {"ui": {"dvr_seconds": 30}}
    assert engine.cfg.tracker.activation_threshold == 0.5
    # Bir sonraki açılışta da geçerli: load_config yerel dosyayı okur.
    assert load_config(root=project_root).ui.dvr_seconds == 30


def test_settings_metadata_matches_config() -> None:
    from flowreid.config import RunConfig, SceneConfig, get_dotted
    from flowreid.ui.settings_meta import SCENE_SETTINGS, SETTINGS

    run = RunConfig().model_dump()
    for s in SETTINGS:
        assert get_dotted(run, s.key, default="YOK") != "YOK", s.key
        assert s.what and s.plus and s.minus, s.key
    scene = SceneConfig().model_dump()
    for s in SCENE_SETTINGS:
        assert s.key in scene, s.key


def test_cli_values_stay_locked_and_win(project_root: Path) -> None:
    cfg = load_config(root=project_root, overrides={"detector": {"resolution": 768}})
    engine = Engine(
        cfg,
        root=project_root,
        detector_factory=lambda c: bright_blob_detector(),
        cli_overrides={"detector": {"resolution": 768}},
    )
    engine.apply_settings({"detector.resolution": 640, "tracker.lost_buffer_s": 2.0})
    assert engine.cfg.detector.resolution == 768  # komut satırı önceliklidir
    assert engine.cfg.tracker.lost_buffer_s == 2.0
    assert engine.default_cfg().detector.resolution == 768
