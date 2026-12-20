"""Sahne düzenleyicinin mantığı: tıklamalardan kapı ve bölge üretir, SVG çizimini hazırlar.

Arayüzden bağımsızdır (NiceGUI içermez); bu yüzden doğrudan test edilir. Arayüz yalnızca
tıklamayı ``click`` ile iletir ve ``svg()`` çıktısını görüntünün üstüne koyar.

Koordinatlar her zaman **döndürülmüş, tam boyutlu** karede piksel. ``gate-pick`` ile aynı
sözleşme; iki araç aynı sahne dosyasını yazar.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from flowreid.config import GateConfig, SceneConfig, ZoneConfig


def rotate_point_cw(x: float, y: float, height: int) -> tuple[float, float]:
    """Görüntü 90° saat yönünde dönünce (x, y) pikselinin yeni yeri.

    ``height``: dönmeden önceki görüntünün yüksekliği. ``cv2.rotate(ROTATE_90_CLOCKWISE)`` ile
    birebir aynı eşleme: sol üst köşe (0, 0) sağ üst köşeye (height − 1, 0) gider.
    """
    return float(height - 1 - y), float(x)


@dataclass
class SceneDraft:
    base: SceneConfig
    raw_size: tuple[int, int]  # (genişlik, yükseklik): kaynağın döndürülmemiş karesi
    mode: str = "gate"  # "gate" | "zone"
    points: list[tuple[float, float]] = field(default_factory=list)  # tamamlanmamış tıklamalar

    def __post_init__(self) -> None:
        self.rotate = self.base.rotate
        self.gates: list[GateConfig] = list(self.base.gates)
        self.zones: list[ZoneConfig] = list(self.base.zones)

    @property
    def size(self) -> tuple[int, int]:
        """Döndürülmüş karenin (genişlik, yükseklik)."""
        w, h = self.raw_size
        return (h, w) if self.rotate in (90, 270) else (w, h)

    # ------------------------------------------------------------ düzenleme
    def set_mode(self, mode: str) -> None:
        if mode not in ("gate", "zone"):
            raise ValueError(mode)
        self.mode, self.points = mode, []

    def click(self, x: float, y: float) -> str:
        """Bir tıklamayı işler; arayüzde gösterilecek kısa mesajı döndürür."""
        # 0,1 px hassasiyet yeter; sahne dosyası okunur kalsın
        self.points.append((round(float(x), 1), round(float(y), 1)))
        if self.mode == "gate":
            if len(self.points) == 1:
                return "Kapının ikinci ucuna tıkla."
            if len(self.points) == 2:
                return 'Şimdi "içeri" saymak istediğin tarafta bir noktaya tıkla.'
            p1, p2, inside = self.points
            if np.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 5:
                self.points = []
                return "Kapının iki ucu çok yakın; baştan çiz."
            name = self._free_name("kapi", {g.name for g in self.gates})
            self.gates.append(GateConfig(name=name, p1=p1, p2=p2, in_point=inside))
            self.points = []
            return f"'{name}' kapısı eklendi."
        return f"Bölgede {len(self.points)} nokta. Bitirmek için 'Bölgeyi bitir'."

    def finish_zone(self) -> str:
        if len(self.points) < 3:
            return "Bölge için en az 3 nokta gerekli."
        name = self._free_name("bolge", {z.name for z in self.zones})
        self.zones.append(ZoneConfig(name=name, polygon=list(self.points)))
        self.points = []
        return f"'{name}' yoksay bölgesi eklendi."

    def undo(self) -> None:
        """Son tıklamayı geri alır; bekleyen tıklama yoksa son eklenen öğeyi siler."""
        if self.points:
            self.points.pop()
        elif self.mode == "zone" and self.zones:
            self.zones.pop()
        elif self.gates:
            self.gates.pop()

    def remove(self, kind: str, name: str) -> None:
        if kind == "gate":
            self.gates = [g for g in self.gates if g.name != name]
        else:
            self.zones = [z for z in self.zones if z.name != name]

    def rotate_cw(self) -> None:
        """Görüntüyü 90° döndürür; çizilmiş kapı ve bölgeler de birlikte döner.

        Kapı zemindeki fiziksel bir çizgidir; görüntüyü döndürmek onu taşımamalı.
        """
        height = self.size[1]

        def turn(p: tuple[float, float]) -> tuple[float, float]:
            return rotate_point_cw(p[0], p[1], height)

        self.gates = [
            g.model_copy(update={"p1": turn(g.p1), "p2": turn(g.p2), "in_point": turn(g.in_point)})
            for g in self.gates
        ]
        self.zones = [
            z.model_copy(update={"polygon": [turn(p) for p in z.polygon]}) for z in self.zones
        ]
        self.points = []
        self.rotate = (self.rotate + 90) % 360

    def scene(self) -> SceneConfig:
        return self.base.model_copy(
            update={"rotate": self.rotate, "gates": self.gates, "zones": self.zones}
        )

    @staticmethod
    def _free_name(prefix: str, taken: set[str]) -> str:
        if prefix not in taken:
            return prefix
        i = 2
        while f"{prefix}{i}" in taken:
            i += 1
        return f"{prefix}{i}"

    # ---------------------------------------------------------------- çizim
    def svg(self) -> str:
        """Görüntünün üstüne konacak SVG (koordinatlar görüntü pikseli)."""
        w = max(self.size)
        stroke = max(2, round(w / 400))  # büyük görüntüde çizgiler kaybolmasın
        font = max(14, round(w / 60))
        parts: list[str] = []
        for z in self.zones:
            pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in z.polygon)
            parts.append(
                f'<polygon points="{pts}" fill="gray" fill-opacity="0.35" stroke="white" '
                f'stroke-width="{stroke}" />'
            )
            x, y = z.polygon[0]
            parts.append(_text(x, y - 6, f"yoksay: {z.name}", "white", font))
        for g in self.gates:
            (x1, y1), (x2, y2) = g.p1, g.p2
            parts.append(
                f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="red" '
                f'stroke-width="{stroke * 2}" />'
            )
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ix, iy = g.in_point
            parts.append(
                f'<line x1="{mx:.0f}" y1="{my:.0f}" x2="{ix:.0f}" y2="{iy:.0f}" stroke="lime" '
                f'stroke-width="{stroke}" stroke-dasharray="{stroke * 4}" />'
            )
            parts.append(_circle(ix, iy, stroke * 3, "lime"))
            parts.append(_text(x1 + 6, y1 - 6, g.name, "red", font))
        color = "yellow"
        for x, y in self.points:
            parts.append(_circle(x, y, stroke * 3, color))
        if len(self.points) >= 2:
            pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in self.points)
            parts.append(
                f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{stroke}" />'
            )
        return "".join(parts)


def _circle(x: float, y: float, r: float, color: str) -> str:
    return f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill="{color}" />'


def _text(x: float, y: float, text: str, color: str, size: int) -> str:
    return (
        f'<text x="{x:.0f}" y="{y:.0f}" fill="{color}" font-size="{size}" '
        f'stroke="black" stroke-width="0.6">{text}</text>'
    )
