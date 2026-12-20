"""Histerezisli, yönlü sanal kapı sayacı.

Kapı, görüntüde P1→P2 doğru parçasıdır. Her izin bir "çapa noktası" (varsayılan: kutunun alt
orta noktası, yani ayakların yeri) vardır. Bu noktanın kapıya göre hangi tarafta olduğu işaretli
uzaklıkla bulunur:

    s(p) = ((P2 − P1) × (p − P1)) / ‖P2 − P1‖      (2B çapraz çarpım; işaret = taraf)
    τ(p) = ((p − P1) · (P2 − P1)) / ‖P2 − P1‖²     (nokta parçanın neresinin hizasında; 0..1)

Kurallar:
- ``|s| < band`` iken (çizginin hemen yanındaki şerit) taraf DEĞİŞMEZ. Ayak noktası çizgi
  üstünde titrese bile çift sayım olmaz; buna histerezis denir.
- Taraf değişimi yalnızca nokta parçanın hizasındaysa (0 ≤ τ ≤ 1) sayılır. Kapının ucundan
  dolaşan kişi sayılmaz.
- Yön, ``in_point``'in bulunduğu tarafa geçişse "in", tersi "out".
- Aynı iz aynı yönde ``debounce_s`` saniye içinde ikinci kez sayılmaz.
- Kutu boyu bir anda çok değişirse (``SizeJumpFilter``) o karede ayak noktası kullanılmaz.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from flowreid.config import GateConfig, SceneConfig


@dataclass(frozen=True)
class CrossingEvent:
    t: float
    frame_index: int
    gate: str
    track_id: int
    direction: str  # "in" | "out"


def signed_distance(p1: np.ndarray, p2: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(s, τ): işaretli uzaklık (piksel) ve parça üzerindeki konum (0 = P1, 1 = P2)."""
    d = p2 - p1
    length = float(np.hypot(*d))
    v = p - p1
    s = float(d[0] * v[1] - d[1] * v[0]) / length
    tau = float(d @ v) / (length * length)
    return s, tau


@dataclass
class _TrackState:
    side: int = 0  # -1 / +1; 0 = henüz bilinmiyor
    last_event_t: dict[str, float] = field(default_factory=dict)


class GateCounter:
    def __init__(self, gate: GateConfig, band_px: float, debounce_s: float) -> None:
        self.gate = gate
        self.p1 = np.asarray(gate.p1, dtype=np.float64)
        self.p2 = np.asarray(gate.p2, dtype=np.float64)
        if np.allclose(self.p1, self.p2):
            raise ValueError(f"Kapı '{gate.name}': p1 ve p2 aynı nokta olamaz")
        s_in, _ = signed_distance(self.p1, self.p2, np.asarray(gate.in_point, dtype=np.float64))
        if abs(s_in) < 1e-6:
            raise ValueError(f"Kapı '{gate.name}': in_point kapı çizgisinin üstünde olamaz")
        self.in_side = 1 if s_in > 0 else -1
        self.band = band_px
        self.debounce_s = debounce_s
        self._tracks: dict[int, _TrackState] = {}
        self.counts = {"in": 0, "out": 0}

    def update(self, track_id: int, point: np.ndarray, t: float, frame_index: int):
        s, tau = signed_distance(self.p1, self.p2, np.asarray(point, dtype=np.float64))
        state = self._tracks.setdefault(track_id, _TrackState())
        if abs(s) < self.band:
            return None  # histerezis şeridi: tarafı güncelleme
        side = 1 if s > 0 else -1
        previous, state.side = state.side, side
        if previous == 0 or previous == side or not (0.0 <= tau <= 1.0):
            return None
        direction = "in" if side == self.in_side else "out"
        last = state.last_event_t.get(direction)
        if last is not None and t - last < self.debounce_s:
            return None
        state.last_event_t[direction] = t
        self.counts[direction] += 1
        return CrossingEvent(t, frame_index, self.gate.name, int(track_id), direction)


class SizeJumpFilter:
    """Kutu yüksekliği bir anda çok değişen karelerde çapa noktasını güvenilmez sayar.

    Gerekçe (v0.2 gece testi): Bir kişinin kutusu tek karede gölgesini de içine alıp 66 px'ten
    136 px'e uzadı. Ayak noktası 70 px sıçrayıp çizgiyi geçti ("çıkış"), kutu eski boyuna
    dönünce geri geçti ("giriş"). Gerçek bir insanın boyu 1/20 saniyede iki katına çıkamaz;
    böyle bir sıçrama tespit hatasıdır (gölge, yanındaki kişiyle birleşme, kısa kapanma).

    Ölçü: izin son ``window`` kabul edilmiş yüksekliğinin medyanı. Yeni yükseklik
    medyan × ``ratio``'dan büyük ya da medyan / ``ratio``'dan küçükse kare atlanır. Değişim
    ``recover_s`` saniyeden uzun sürerse gerçek kabul edilir (kişi eğildi, kamera yakınlaştı)
    ve geçmiş sıfırlanır; böylece iz sonsuza kadar kilitli kalmaz.
    """

    def __init__(self, ratio: float | None, window: int, recover_s: float) -> None:
        self.ratio = ratio
        self.window = window
        self.recover_s = recover_s
        self._heights: dict[int, deque[float]] = {}
        self._bad_since: dict[int, float] = {}
        self.rejected = 0

    def accept(self, track_id: int, height: float, t: float) -> bool:
        if self.ratio is None:
            return True
        hist = self._heights.setdefault(track_id, deque(maxlen=self.window))
        if len(hist) >= 3:  # az örnekle medyan anlamsız; izin ilk kareleri hep kabul
            med = float(np.median(hist))
            if not (med / self.ratio <= height <= med * self.ratio):
                start = self._bad_since.setdefault(track_id, t)
                if t - start < self.recover_s:
                    self.rejected += 1
                    return False
                hist.clear()  # değişim kalıcı: yeni boy esas alınır
        self._bad_since.pop(track_id, None)
        hist.append(height)
        return True


def anchor_points(xyxy: np.ndarray, anchor: str) -> np.ndarray:
    """Kutulardan çapa noktaları: ayak (alt orta) ya da merkez."""
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2
    y = xyxy[:, 3] if anchor == "bottom_center" else (xyxy[:, 1] + xyxy[:, 3]) / 2
    return np.stack([cx, y], axis=1)


class SceneCounter:
    """Bir sahnedeki bütün kapıları birlikte yürütür."""

    def __init__(self, scene: SceneConfig) -> None:
        self.scene = scene
        self.gates = [GateCounter(g, scene.band_px, scene.debounce_s) for g in scene.gates]
        self.size_filter = SizeJumpFilter(
            scene.size_jump_ratio, scene.size_jump_window, scene.size_jump_recover_s
        )
        self.events: list[CrossingEvent] = []

    def update(self, track_ids: np.ndarray, xyxy: np.ndarray, t: float, frame_index: int):
        new: list[CrossingEvent] = []
        if len(track_ids) == 0 or not self.gates:
            return new
        points = anchor_points(xyxy, self.scene.anchor)
        heights = xyxy[:, 3] - xyxy[:, 1]
        for tid, point, height in zip(track_ids, points, heights, strict=True):
            if tid < 0:
                continue  # onaylanmamış iz
            if not self.size_filter.accept(int(tid), float(height), t):
                continue  # kutu bir anda büyüdü/küçüldü: ayak noktası güvenilmez
            for gate in self.gates:
                event = gate.update(int(tid), point, t, frame_index)
                if event is not None:
                    new.append(event)
        self.events.extend(new)
        return new

    def counts(self) -> dict[str, dict[str, int]]:
        return {g.gate.name: dict(g.counts) for g in self.gates}
