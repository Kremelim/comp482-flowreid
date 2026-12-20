from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from flowreid.analytics.camera_shift import ShiftMonitor
from flowreid.analytics.zones import ZoneFilter, points_in_polygon
from flowreid.config import MonitorConfig, ZoneConfig


def test_points_in_polygon_square_and_concave() -> None:
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    pts = np.array([[5, 5], [15, 5], [-1, 5], [5, 11]], dtype=float)
    assert points_in_polygon(pts, square).tolist() == [True, False, False, False]
    # "U" biçimli içbükey çokgen: ortadaki çukur dışarıda sayılmalı
    u_shape = np.array([[0, 0], [3, 0], [3, 7], [7, 7], [7, 0], [10, 0], [10, 10], [0, 10]], float)
    pts = np.array([[1, 5], [5, 3], [5, 9], [9, 5]], dtype=float)
    assert points_in_polygon(pts, u_shape).tolist() == [True, False, True, True]


def test_zone_filter_removes_detections_by_foot_point() -> None:
    # Tabela bölgesi: x 100–200, y 0–100. Ayak noktası (alt orta) bölgedeyse elenir.
    zone = ZoneConfig(name="tabela", polygon=[(100, 0), (200, 0), (200, 100), (100, 100)])
    zf = ZoneFilter([zone], anchor="bottom_center")
    dets = sv.Detections(
        xyxy=np.array([[140, 20, 160, 80], [140, 60, 160, 180], [10, 10, 30, 50]], dtype=float),
        confidence=np.array([0.4, 0.9, 0.8]),
        class_id=np.array([1, 1, 1]),
    )
    kept = zf.apply(dets)
    # 1. kutunun ayağı (150, 80) bölgede; 2. kutu bölgeden başlıyor ama ayağı (150, 180) dışarıda
    assert kept.confidence.tolist() == [0.9, 0.8]
    assert zf.removed == 1
    assert not ZoneFilter([], "bottom_center")


def _texture(h: int = 360, w: int = 640, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (h // 8, w // 8), dtype=np.uint8)
    gray = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)  # duvar/yol gibi düşük frekans
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _shift(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, m, image.shape[1::-1], borderMode=cv2.BORDER_REFLECT)


def test_shift_monitor_measures_shift_and_needs_confirmation() -> None:
    ref = _texture()
    cfg = MonitorConfig(shift_check_s=1.0, shift_warn_px=15, shift_confirm_checks=3)
    mon = ShiftMonitor(ref, cfg)
    s = mon.update(_shift(ref, 3, -2), t=0.0)
    assert s is not None and abs(s.dx - 3) < 1.5 and abs(s.dy + 2) < 1.5 and not s.alarm
    assert mon.update(ref, t=0.5) is None  # kontrol aralığı dolmadı
    moved = _shift(ref, 8, -32)  # ilk sokak testindeki kayma
    statuses = [mon.update(moved, t=float(t)) for t in (1, 2, 3)]
    assert [s.alarm for s in statuses] == [False, False, True]  # 3. kontrolde uyarı
    assert abs(statuses[-1].magnitude - np.hypot(8, 32)) < 2.0
    assert mon.alarms == 1
    assert mon.update(ref, t=4.0).alarm is False  # kamera geri gelince uyarı kapanır
    assert mon.update(cv2.resize(ref, (320, 180)), t=5.0) is None  # farklı boyut: kıyas yok


def test_shift_monitor_ignores_a_single_passing_object() -> None:
    ref = _texture(seed=1)
    mon = ShiftMonitor(ref, MonitorConfig())
    frame = ref.copy()
    cv2.rectangle(frame, (300, 100), (360, 260), (0, 0, 0), -1)  # kadraja giren bir kişi
    s = mon.update(frame, t=0.0)
    assert s is not None and s.magnitude < 2.0 and not s.alarm
