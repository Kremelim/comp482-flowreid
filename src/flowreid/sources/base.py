"""Tüm video kaynaklarının ortak arayüzü.

Hattın geri kalanı kaynağın dosya mı, telefon akışı mı, webcam mi olduğunu bilmez;
yalnızca ``Frame`` nesneleri görür. Böylece aynı kod hem deneylerde (dosya) hem canlı
demoda (akış) çalışır.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class Frame:
    image: np.ndarray  # BGR, (H, W, 3), uint8
    t: float  # saniye; dosyada PTS'den, canlıda karenin alındığı andan (kaynak başlangıcına göre)
    index: int  # kaynağın ürettiği kare sırası (atlanan kareler dahil sayılır)
    source_id: str
    # Kare bu bilgisayara ulaştığı an (time.perf_counter). Yalnız canlı ve "sahte canlı"
    # kaynakta dolu; işleme gecikmesi (tamponda bekleme + işleme) bununla ölçülür.
    wall: float | None = None


@dataclass
class SourceStats:
    frames_produced: int = 0  # kaynağın okuduğu kare sayısı
    frames_dropped: int = 0  # işlenmeye yetişilemeden üzerine yazılan kareler (yalnız canlı)
    reconnects: int = 0
    last_error: str | None = None
    extra: dict[str, object] = field(default_factory=dict)


class FrameSource(ABC):
    source_id: str
    is_live: bool

    def __init__(self) -> None:
        self.stats = SourceStats()

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]: ...

    def close(self) -> None:  # noqa: B027 - alt sınıflar gerekirse ezer
        pass

    @property
    def fps_hint(self) -> float | None:
        """Kaynağın bildirdiği nominal kare hızı; bilinmiyorsa None."""
        return None

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class LatestFrameBuffer:
    """Tek yerlik tampon: yeni kare gelince eskisinin üzerine yazılır.

    Canlı yayında işleme kameradan yavaşsa kareler kuyrukta birikir ve gecikme durmadan
    büyür. Bunu önlemek için kuyruk yerine tek yer tutarız: tüketici her zaman EN SON
    kareyi alır, arada kaçırılanlar ``dropped`` olarak sayılır.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._closed = False
        self.dropped = 0

    def put(self, frame: Frame) -> None:
        with self._cond:
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame
            self._cond.notify()

    def get(self, timeout: float | None = None) -> Frame | None:
        """Yeni kare gelene kadar bekler. Tampon kapandıysa ve boşsa None döner."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None or self._closed, timeout)
            frame, self._frame = self._frame, None
            return frame

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed
