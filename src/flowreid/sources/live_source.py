"""Canlı kaynak: telefon akışı (RTSP/HTTP) veya webcam (OpenCV).

Arka planda bir iş parçacığı kameradan durmadan okur ve ``LatestFrameBuffer``'a yazar;
hat her döngüde en son kareyi alır. Bağlantı koparsa üstel bekleme (1 sn, 2 sn, 4 sn, …
en fazla ``max_reconnect_delay_s``) ile yeniden bağlanır.

Zaman damgası: karenin bu bilgisayara ulaştığı an (``time.perf_counter``), kaynak açıldığında
sıfırlanır. İki telefon aynı bilgisayara bağlıyken ortak saat budur; ağ gecikmesi
(~0,1–0,5 sn) kameralar arası geçiş süresi tahmininde tolere edilir.

``time.monotonic`` kullanılmaz: Windows'ta ~15,6 ms adımla ilerler. Ağdan art arda (paket
halinde) gelen iki kare aynı damgayı alıyordu; takipçi "duplicate timestamp" uyarısı verip o
adımda hareket tahminini atlıyordu (v0.2 canlı testinde bulundu). ``perf_counter`` mikrosaniye
altı çözünürlüklüdür.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import cv2

from flowreid.sources.base import Frame, FrameSource, LatestFrameBuffer

CaptureFactory = Callable[[str | int], Any]


def _redact(url: str) -> str:
    from flowreid.sources import redact_url  # döngüsel içe aktarmayı önlemek için geç yükleme

    return redact_url(url)


def make_opencv_capture(
    target: str | int, open_timeout_s: float = 10.0, rtsp_transport: str = "tcp"
) -> cv2.VideoCapture:
    if isinstance(target, int):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        return cv2.VideoCapture(target, backend)
    # FFmpeg arka ucuna RTSP taşıma protokolünü söyle (Wi-Fi'da tcp daha kararlı).
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{rtsp_transport}"
    timeout_ms = int(open_timeout_s * 1000)
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        timeout_ms,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        timeout_ms,
    ]
    return cv2.VideoCapture(target, cv2.CAP_FFMPEG, params)


class LiveSource(FrameSource):
    is_live = True

    def __init__(
        self,
        target: str | int,
        source_id: str | None = None,
        capture_factory: CaptureFactory | None = None,
        reconnect_delay_s: float = 1.0,
        max_reconnect_delay_s: float = 10.0,
        max_frames: int | None = None,
        duration_s: float | None = None,
        get_timeout_s: float = 0.5,
    ) -> None:
        super().__init__()
        self.target = target
        # Loglarda/özette parolayı göstermemek için gizlenmiş adres.
        self._display_target = target if isinstance(target, int) else _redact(target)
        self.source_id = source_id or (f"webcam{target}" if isinstance(target, int) else "stream")
        self._factory = capture_factory or make_opencv_capture
        self.reconnect_delay_s = reconnect_delay_s
        self.max_reconnect_delay_s = max_reconnect_delay_s
        self.max_frames = max_frames
        self.duration_s = duration_s
        self.get_timeout_s = get_timeout_s
        self._stop = threading.Event()
        self._buffer = LatestFrameBuffer()
        self._thread: threading.Thread | None = None
        self._t_start = 0.0
        self._fps_hint: float | None = None
        self.connected = False

    @property
    def fps_hint(self) -> float | None:
        return self._fps_hint

    def _reader(self) -> None:
        delay = self.reconnect_delay_s
        index = 0
        first_attempt = True
        while not self._stop.is_set():
            if not first_attempt:
                self.stats.reconnects += 1
            first_attempt = False
            cap = self._factory(self.target)
            try:
                if cap is None or not cap.isOpened():
                    self.stats.last_error = f"açılamadı: {self._display_target}"
                    self._stop.wait(delay)
                    delay = min(delay * 2, self.max_reconnect_delay_s)
                    continue
                self.connected = True
                delay = self.reconnect_delay_s
                fps = cap.get(cv2.CAP_PROP_FPS) if hasattr(cap, "get") else 0
                if fps and fps > 0:
                    self._fps_hint = float(fps)
                while not self._stop.is_set():
                    ok, image = cap.read()
                    if not ok or image is None:
                        self.stats.last_error = "okuma başarısız (bağlantı koptu?)"
                        break
                    now = time.perf_counter()
                    t = now - self._t_start
                    self._buffer.put(Frame(image, t, index, self.source_id, wall=now))
                    index += 1
                    self.stats.frames_produced += 1
            finally:
                self.connected = False
                if cap is not None:
                    cap.release()
            if not self._stop.is_set():
                self._stop.wait(delay)
                delay = min(delay * 2, self.max_reconnect_delay_s)
        self._buffer.close()

    def __iter__(self) -> Iterator[Frame]:
        self._stop.clear()
        self._t_start = time.perf_counter()
        self._thread = threading.Thread(
            target=self._reader, name=f"live-{self.source_id}", daemon=True
        )
        self._thread.start()
        yielded = 0
        try:
            while not self._stop.is_set():
                if self.max_frames is not None and yielded >= self.max_frames:
                    break
                if (
                    self.duration_s is not None
                    and time.perf_counter() - self._t_start >= self.duration_s
                ):
                    break
                frame = self._buffer.get(timeout=self.get_timeout_s)
                if frame is None:
                    if self._buffer.closed:
                        break
                    continue  # henüz kare yok (bağlanıyor ya da yeniden bağlanıyor)
                yielded += 1
                yield frame
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        self._buffer.close()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        self.stats.frames_dropped = self._buffer.dropped
