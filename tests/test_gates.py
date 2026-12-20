from __future__ import annotations

import numpy as np
import pytest

from flowreid.analytics import GateCounter, SceneCounter, anchor_points, signed_distance
from flowreid.config import GateConfig, SceneConfig

# Dikey kapı x = 100, y 0..200; "içeri" sağ taraf.
GATE = GateConfig(name="kapi", p1=(100, 0), p2=(100, 200), in_point=(200, 100))


def walk(counter: GateCounter, xs: list[float], y: float = 100.0, tid: int = 1, dt: float = 0.1):
    events = []
    for i, x in enumerate(xs):
        e = counter.update(tid, np.array([x, y]), i * dt, i)
        if e is not None:
            events.append(e)
    return events


def test_signed_distance_and_projection() -> None:
    s, tau = signed_distance(np.array([0.0, 0]), np.array([10.0, 0]), np.array([5.0, 3]))
    assert s == pytest.approx(3.0) and tau == pytest.approx(0.5)


def test_crossing_left_to_right_is_in_and_back_is_out() -> None:
    c = GateCounter(GATE, band_px=10, debounce_s=0)
    events = walk(c, [50, 70, 90, 110, 130, 150])
    assert [e.direction for e in events] == ["in"]
    events = walk(c, [150, 120, 95, 80, 60], tid=1)
    assert [e.direction for e in events] == ["out"]
    assert c.counts == {"in": 1, "out": 1}


def test_jitter_inside_band_does_not_double_count() -> None:
    """Ayak noktası çizgi üstünde titrerse (histerezis şeridi) tek geçiş sayılır."""
    c = GateCounter(GATE, band_px=10, debounce_s=0)
    xs = [60, 80, 95, 104, 97, 105, 98, 103, 130, 150]
    assert len(walk(c, xs)) == 1


def test_without_band_jitter_would_double_count() -> None:
    c = GateCounter(GATE, band_px=0, debounce_s=0)
    xs = [60, 80, 95, 104, 97, 105, 98, 103, 130, 150]
    assert len(walk(c, xs)) > 1  # neden histerezis gerektiğinin kanıtı


def test_walking_around_the_end_of_the_gate_is_not_counted() -> None:
    c = GateCounter(GATE, band_px=10, debounce_s=0)
    assert walk(c, [50, 80, 120, 150], y=260) == []  # kapının ucunun altından dolaşıyor


def test_debounce_blocks_repeated_same_direction() -> None:
    c = GateCounter(GATE, band_px=5, debounce_s=10)
    # in, out, in: ikinci "in" 10 sn içinde geldiği için sayılmaz
    events = walk(c, [50, 150, 50, 150], dt=1.0)
    assert [e.direction for e in events] == ["in", "out"]


def test_first_observation_only_sets_side() -> None:
    c = GateCounter(GATE, band_px=5, debounce_s=0)
    assert walk(c, [150, 160]) == []  # iz kapının içinde doğdu: geçiş yok


def test_invalid_gates_rejected() -> None:
    with pytest.raises(ValueError):
        GateCounter(GateConfig(name="x", p1=(1, 1), p2=(1, 1), in_point=(5, 5)), 5, 0)
    with pytest.raises(ValueError):
        GateCounter(GateConfig(name="x", p1=(0, 0), p2=(0, 10), in_point=(0, 5)), 5, 0)


def test_scene_counter_uses_foot_points_and_ignores_unconfirmed() -> None:
    scene = SceneConfig(gates=[GATE], band_px=5, debounce_s=0)
    sc = SceneCounter(scene)
    for i, x in enumerate([60, 80, 120, 140]):
        boxes = np.array([[x - 10, 50, x + 10, 100], [x - 10, 50, x + 10, 100]], dtype=float)
        sc.update(np.array([7, -1]), boxes, i * 0.1, i)
    assert sc.counts() == {"kapi": {"in": 1, "out": 0}}
    pts = anchor_points(np.array([[0.0, 0, 10, 20]]), "bottom_center")
    np.testing.assert_allclose(pts, [[5, 20]])


def test_gate_picker_saves_and_replaces_gate(tmp_path) -> None:
    from flowreid.config import load_scene
    from flowreid.gate_picker import save_gate

    path = tmp_path / "sahne.local.yaml"
    save_gate(path, GateConfig(name="a", p1=(0, 0), p2=(10, 0), in_point=(5, 5)))
    save_gate(path, GateConfig(name="b", p1=(0, 0), p2=(0, 10), in_point=(5, 5)))
    save_gate(path, GateConfig(name="a", p1=(1, 1), p2=(11, 1), in_point=(5, 6)))
    scene = load_scene(path)
    assert [g.name for g in scene.gates] == ["b", "a"]
    assert scene.gates[1].p1 == (1.0, 1.0)


def test_gate_picker_stores_rotation_and_rejects_mixed(tmp_path) -> None:
    import pytest

    from flowreid.config import GateConfig, load_scene
    from flowreid.gate_picker import save_gate

    path = tmp_path / "s.yaml"
    save_gate(path, GateConfig(name="a", p1=(0, 0), p2=(10, 0), in_point=(5, 5)), rotate_deg=90)
    assert load_scene(path).rotate == 90
    # Aynı kapıyı başka döndürmeyle yeniden çizmek serbest (tek kapı, tutarlı kalır).
    save_gate(path, GateConfig(name="a", p1=(1, 1), p2=(11, 1), in_point=(5, 6)), rotate_deg=0)
    assert load_scene(path).rotate == 0
    save_gate(path, GateConfig(name="b", p1=(0, 0), p2=(0, 10), in_point=(5, 5)), rotate_deg=0)
    with pytest.raises(ValueError, match="döndürme"):
        save_gate(path, GateConfig(name="c", p1=(0, 0), p2=(0, 9), in_point=(4, 4)), rotate_deg=90)


def test_box_swallowing_shadow_is_not_counted_twice() -> None:
    # v0.2 gece testi: kutu tek karede gölgeyi de alıp iki katına uzadı, ayak noktası
    # çizginin öbür yanına sıçradı ve geri döndü. Filtresiz: çıkış + sahte giriş.
    gate = GateConfig(name="kapi", p1=(0, 150), p2=(400, 150), in_point=(200, 50))
    # Kapı yatay (y = 150), içerisi yukarısı. Kutuyu yukarıdan aşağı yürütmek için ayak y'si
    # değişmeli; bu yüzden kutuları doğrudan veriyoruz: (ayak_y, yükseklik).
    frames = [
        (120, 60),
        (125, 62),
        (128, 60),
        (130, 61),
        (200, 130),
        (131, 62),
        (205, 132),
        (133, 63),
        (140, 66),
        (148, 65),
        (170, 66),
        (180, 64),
        (190, 65),
    ]

    def run(scene: SceneConfig) -> list[str]:
        sc = SceneCounter(scene)
        for i, (foot_y, h) in enumerate(frames):
            box = np.array([[190, foot_y - h, 210, foot_y]], dtype=float)
            sc.update(np.array([7]), box, i * 0.05, i)
        return [e.direction for e in sc.events]

    base = {"gates": [gate], "band_px": 15, "debounce_s": 2.0}
    assert run(SceneConfig(**base, size_jump_ratio=None)) == ["out", "in"]  # eski hata
    assert run(SceneConfig(**base)) == ["out"]  # filtreyle yalnızca gerçek çıkış
    sc = SceneCounter(SceneConfig(**base))
    for i, (foot_y, h) in enumerate(frames):
        sc.update(np.array([7]), np.array([[190, foot_y - h, 210, foot_y]], float), i * 0.05, i)
    assert sc.events[0].t == pytest.approx(10 * 0.05)  # gerçek geçiş anı: ayak y = 170
    assert sc.size_filter.rejected == 2


def test_size_jump_filter_accepts_lasting_change() -> None:
    from flowreid.analytics import SizeJumpFilter

    f = SizeJumpFilter(ratio=1.5, window=5, recover_s=0.5)
    assert all(f.accept(1, 60.0, i * 0.1) for i in range(4))
    assert not f.accept(1, 130.0, 0.4)  # ani sıçrama
    assert not f.accept(1, 130.0, 0.8)  # 0,4 sn sürdü: hâlâ şüpheli
    assert f.accept(1, 130.0, 0.95)  # 0,55 sn: kalıcı değişim, yeni boy esas
    assert f.accept(1, 128.0, 1.0)
    assert f.accept(2, 300.0, 0.0)  # izler birbirinden bağımsız
    assert SizeJumpFilter(None, 5, 0.5).accept(1, 1e6, 0.0)  # kapalı
