"""Çokgen bölgeler: yoksay bölgesindeki tespitleri takipçiye vermeden ele.

Neden (v0.2 gece testi): Engelli park tabelası defalarca 0,37–0,47 skorla "kişi" bulundu. Yeni
iz eşiği 0,5 olduğu için iz olmadı. Ama aynı skor aralığında karanlıkta kalan gerçek kişiler de
var. Sabit yanlış pozitif kaynağını bir bölgeyle dışarıda bırakmak, eşiği düşürmenin önündeki
engeli kaldırıyor (K-026).

Nokta-çokgen testi ışın atma (ray casting) yöntemiyle yapılır: noktadan sağa doğru yatay bir
ışın çizilir. Işın çokgenin kenarlarını tek sayıda keserse nokta içeridedir.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from flowreid.analytics.gates import anchor_points
from flowreid.config import ZoneConfig


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """(N, 2) noktalardan hangilerinin (M, 2) çokgenin içinde olduğu (bool, N)."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x1, y1 = polygon[:, 0][None, :], polygon[:, 1][None, :]
    x2, y2 = np.roll(polygon[:, 0], -1)[None, :], np.roll(polygon[:, 1], -1)[None, :]
    # Kenar, noktanın yatay doğrusunu kesiyor mu? (uçlardan biri üstte, biri altta)
    straddles = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    crossings = straddles & (x < x_cross)
    return crossings.sum(axis=1) % 2 == 1


class ZoneFilter:
    """Çapa noktası yoksay bölgelerinden birinde kalan tespitleri çıkarır."""

    def __init__(self, zones: list[ZoneConfig], anchor: str) -> None:
        self.polygons = [
            np.asarray(z.polygon, dtype=np.float64) for z in zones if z.kind == "ignore"
        ]
        self.anchor = anchor
        self.removed = 0  # bugüne kadar elenen kutu sayısı (özete yazılır)

    def __bool__(self) -> bool:
        return bool(self.polygons)

    def apply(self, detections: sv.Detections) -> sv.Detections:
        if not self.polygons or len(detections) == 0:
            return detections
        points = anchor_points(detections.xyxy, self.anchor)
        inside = np.zeros(len(detections), dtype=bool)
        for polygon in self.polygons:
            inside |= points_in_polygon(points, polygon)
        self.removed += int(inside.sum())
        return detections[~inside]
