from __future__ import annotations

import cv2
import numpy as np
import pytest

from flowreid.config import GateConfig, SceneConfig
from flowreid.ui.scene_draft import SceneDraft, rotate_point_cw


def test_three_clicks_make_a_gate_and_names_are_unique() -> None:
    d = SceneDraft(SceneConfig(), raw_size=(640, 480))
    assert "ikinci" in d.click(10, 10)
    assert "içeri" in d.click(200, 10)
    assert "eklendi" in d.click(100, 80)
    for x, y in ((10, 300), (200, 300), (100, 350)):
        d.click(x, y)
    assert [g.name for g in d.gates] == ["kapi", "kapi2"]
    assert d.gates[0].in_point == (100.0, 80.0)
    assert d.points == []


def test_zone_needs_three_points_and_undo_works() -> None:
    d = SceneDraft(SceneConfig(), raw_size=(640, 480))
    d.set_mode("zone")
    d.click(0, 0)
    d.click(50, 0)
    assert "en az 3" in d.finish_zone()
    d.click(50, 50)
    d.undo()
    assert len(d.points) == 2
    d.click(50, 50)
    assert "eklendi" in d.finish_zone()
    assert d.zones[0].polygon == [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)]
    d.undo()  # bekleyen nokta yok: son bölge silinir
    assert d.zones == []


def test_too_short_gate_is_rejected() -> None:
    d = SceneDraft(SceneConfig(), raw_size=(640, 480))
    d.click(10, 10)
    d.click(12, 11)
    assert "çok yakın" in d.click(50, 50)
    assert d.gates == []


def test_rotation_moves_geometry_with_the_image() -> None:
    # Bir pikseli cv2.rotate ile döndürüp aynı yere düştüğünü doğrula.
    img = np.zeros((480, 640), np.uint8)
    img[30, 200] = 255  # (x=200, y=30)
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    y_new, x_new = np.argwhere(rotated == 255)[0]
    assert rotate_point_cw(200, 30, height=480) == (float(x_new), float(y_new))

    gate = GateConfig(name="kapi", p1=(200, 30), p2=(400, 30), in_point=(300, 100))
    d = SceneDraft(SceneConfig(gates=[gate]), raw_size=(640, 480))
    d.rotate_cw()
    assert d.rotate == 90 and d.size == (480, 640)
    assert d.gates[0].p1 == (449.0, 200.0)
    for _ in range(3):
        d.rotate_cw()
    assert d.rotate == 0 and d.gates[0].p1 == (200.0, 30.0)  # dört dönüş: başa


def test_scene_keeps_other_settings_and_svg_has_shapes() -> None:
    base = SceneConfig(band_px=20, debounce_s=3)
    d = SceneDraft(base, raw_size=(640, 480))
    for x, y in ((10, 10), (200, 10), (100, 80)):
        d.click(x, y)
    d.set_mode("zone")
    for x, y in ((300, 300), (400, 300), (400, 400)):
        d.click(x, y)
    d.finish_zone()
    scene = d.scene()
    assert scene.band_px == 20 and scene.debounce_s == 3
    assert len(scene.gates) == 1 and len(scene.zones) == 1
    svg = d.svg()
    assert svg.count("<polygon") == 1 and "kapi" in svg and "yoksay: bolge" in svg
    with pytest.raises(ValueError):
        d.set_mode("ucgen")
