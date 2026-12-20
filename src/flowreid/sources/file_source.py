"""Video dosyası kaynağı (PyAV).

Zaman damgası kare sırasından (i / fps) değil, dosyadaki PTS'den (presentation timestamp)
hesaplanır: t = pts · time_base. Telefonlar çoğu zaman değişken kare hızıyla (VFR) kayıt
yapar; i / fps varsayımı orada saniyeler mertebesinde kayar ve kameralar arası geçiş
sürelerini bozar.

``realtime=True`` ile dosya canlı yayın gibi oynatılır ("sahte canlı"): kareler gerçek
zaman hızında tampona yazılır, işleme yetişemezse aradaki kareler düşer. Canlı hattı
telefon olmadan, tekrarlanabilir biçimde test etmek için kullanılır.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import av

from flowreid.sources.base import Frame, FrameSource, LatestFrameBuffer


class FileSource(FrameSource):
    is_live = False

    def __init__(
        self,
        path: str | Path,
        source_id: str | None = None,
        realtime: bool = False,
        max_frames: int | None = None,
    ) -> None:
        super().__init__()
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Video bulunamadı: {self.path}")
        self.source_id = source_id or self.path.stem
        self.realtime = realtime
        self.max_frames = max_frames
        self._stop = threading.Event()
        self._fps_hint, self._size = self._probe()

    def _probe(self) -> tuple[float | None, tuple[int, int] | None]:
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate
            fps = float(rate) if rate else None
            size = (stream.codec_context.width, stream.codec_context.height)
        return fps, size

    @property
    def fps_hint(self) -> float | None:
        return self._fps_hint

    @property
    def size(self) -> tuple[int, int] | None:
        return self._size

    def _decode(self) -> Iterator[Frame]:
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            time_base: Fraction = stream.time_base or Fraction(1, 1)
            fallback_dt = 1.0 / (self._fps_hint or 30.0)
            t0: float | None = None
            last_t = -1.0
            for i, vf in enumerate(container.decode(stream)):
                if self._stop.is_set() or (self.max_frames is not None and i >= self.max_frames):
                    break
                if vf.pts is not None:
                    t_abs = float(vf.pts * time_base)
                else:  # PTS yoksa (nadir) sabit kare hızı varsayımına düş
                    t_abs = i * fallback_dt
                if t0 is None:
                    t0 = t_abs
                t = t_abs - t0
                if t <= last_t:  # bozuk/tekrarlı PTS: zamanı monoton tut
                    t = last_t + 1e-6
                last_t = t
                self.stats.frames_produced += 1
                yield Frame(vf.to_ndarray(format="bgr24"), t, i, self.source_id)

    def __iter__(self) -> Iterator[Frame]:
        self._stop.clear()
        if not self.realtime:
            yield from self._decode()
            return
        yield from self._iter_realtime()

    def _iter_realtime(self) -> Iterator[Frame]:
        buffer = LatestFrameBuffer()

        def producer() -> None:
            wall_start = time.perf_counter()
            try:
                for frame in self._decode():
                    delay = wall_start + frame.t - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    buffer.put(dataclasses.replace(frame, wall=time.perf_counter()))
            except Exception as exc:  # hatayı tüketiciye görünür kıl
                self.stats.last_error = repr(exc)
            finally:
                buffer.close()

        thread = threading.Thread(target=producer, name=f"replay-{self.source_id}", daemon=True)
        thread.start()
        try:
            while True:
                frame = buffer.get()
                if frame is None:
                    break
                yield frame
        finally:
            self._stop.set()
            buffer.close()
            thread.join(timeout=2.0)
            self.stats.frames_dropped = buffer.dropped

    def close(self) -> None:
        self._stop.set()
