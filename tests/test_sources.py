from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from flowreid.sources import FileSource, LatestFrameBuffer, LiveSource, open_source
from flowreid.sources.base import Frame

from conftest import SYNTH_FPS, SYNTH_FRAMES, SYNTH_SIZE


def test_file_source_reads_all_frames_with_pts_timestamps(synthetic_video: Path) -> None:
    src = FileSource(synthetic_video)
    frames = list(src)
    assert len(frames) == SYNTH_FRAMES
    assert frames[0].image.shape == (SYNTH_SIZE[1], SYNTH_SIZE[0], 3)
    assert frames[0].t == 0.0
    for i, f in enumerate(frames):
        assert f.index == i
        assert f.t == pytest.approx(i / SYNTH_FPS, abs=1e-3)
    assert src.fps_hint == pytest.approx(SYNTH_FPS)
    assert src.stats.frames_produced == SYNTH_FRAMES


def test_file_source_max_frames(synthetic_video: Path) -> None:
    assert len(list(FileSource(synthetic_video, max_frames=7))) == 7


def test_realtime_replay_drops_frames_for_slow_consumer(synthetic_video: Path) -> None:
    src = FileSource(synthetic_video, realtime=True)
    got = []
    for frame in src:
        got.append(frame)
        time.sleep(0.25)  # 10 FPS kaynağa karşı ~4 FPS tüketici
    assert 0 < len(got) < SYNTH_FRAMES
    assert src.stats.frames_dropped > 0
    assert all(b.t > a.t for a, b in zip(got, got[1:], strict=False))


def test_latest_frame_buffer_overwrites_and_counts_drops() -> None:
    buf = LatestFrameBuffer()
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    for i in range(3):
        buf.put(Frame(img, float(i), i, "s"))
    frame = buf.get(timeout=0.1)
    assert frame is not None and frame.index == 2
    assert buf.dropped == 2
    assert buf.get(timeout=0.05) is None  # yeni kare yok
    buf.close()
    assert buf.get() is None


class FakeCapture:
    """Önceden yazılmış bir senaryoya göre davranan sahte VideoCapture."""

    def __init__(self, opened: bool, n_frames: int) -> None:
        self._opened = opened
        self._left = n_frames
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV adı
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._left <= 0:
            return False, None
        self._left -= 1
        time.sleep(0.005)
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def get(self, prop: int) -> float:
        return 25.0

    def release(self) -> None:
        self.released = True


def test_live_source_reconnects_after_failures() -> None:
    # 1. deneme açılamaz, 2. deneme 5 kare verip kopar, 3. deneme sürekli kare verir.
    script = [FakeCapture(False, 0), FakeCapture(True, 5), FakeCapture(True, 10_000)]
    calls = []
    lock = threading.Lock()

    def factory(target: str | int) -> FakeCapture:
        with lock:
            calls.append(target)
            return script[min(len(calls) - 1, len(script) - 1)]

    src = LiveSource(
        "rtsp://sahte",
        capture_factory=factory,
        reconnect_delay_s=0.01,
        max_reconnect_delay_s=0.02,
        max_frames=30,
    )
    frames = list(src)
    assert len(frames) == 30
    assert src.stats.reconnects >= 2
    assert all(b.t >= a.t for a, b in zip(frames, frames[1:], strict=False))
    assert script[1].released


def test_live_source_stops_on_duration() -> None:
    src = LiveSource(0, capture_factory=lambda t: FakeCapture(True, 10_000), duration_s=0.3)
    start = time.monotonic()
    frames = list(src)
    assert frames
    assert time.monotonic() - start < 2.0


def test_open_source_dispatch(synthetic_video: Path) -> None:
    assert isinstance(open_source(str(synthetic_video)), FileSource)
    live = open_source("rtsp://192.168.1.20:8080/h264_ulaw.sdp")
    assert isinstance(live, LiveSource) and live.source_id == "192-168-1-20"
    cam = open_source("webcam:1")
    assert isinstance(cam, LiveSource) and cam.target == 1
    with pytest.raises(FileNotFoundError):
        open_source("olmayan_video.mp4")


def test_redact_url_hides_credentials() -> None:
    from flowreid.sources import redact_url

    assert (
        redact_url("rtsp://ali:gizli123@192.168.111.2:8080/h264_ulaw.sdp")
        == "rtsp://***:***@192.168.111.2:8080/h264_ulaw.sdp"
    )
    assert redact_url("http://192.168.111.2:8080/video") == "http://192.168.111.2:8080/video"
    assert redact_url("data/samples/a.mp4") == "data/samples/a.mp4"


def test_env_credentials_injected_only_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from flowreid.sources import PASSWORD_ENV, USER_ENV, with_env_credentials

    monkeypatch.setenv(USER_ENV, "ali")
    monkeypatch.setenv(PASSWORD_ENV, "gizli")
    assert with_env_credentials("rtsp://10.0.0.5:8080/x") == "rtsp://ali:gizli@10.0.0.5:8080/x"
    assert with_env_credentials("rtsp://veli:p@10.0.0.5:8080/x") == "rtsp://veli:p@10.0.0.5:8080/x"


def test_live_error_message_does_not_leak_password() -> None:
    src = LiveSource(
        "rtsp://ali:gizli123@10.0.0.5:8080/x",
        capture_factory=lambda t: FakeCapture(False, 0),
        reconnect_delay_s=0.01,
        max_reconnect_delay_s=0.01,
        duration_s=0.2,
    )
    list(src)
    assert src.stats.last_error is not None
    assert "gizli123" not in src.stats.last_error


def test_live_timestamps_strictly_increase_for_burst_frames() -> None:
    # Ağdan paket halinde gelen kareler: aralarında bekleme yok. Windows'ta time.monotonic
    # ~15,6 ms adımla ilerlediği için bu kareler aynı damgayı alıyordu (v0.2 canlı testi).
    class BurstCapture(FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._left <= 0:
                return False, None
            self._left -= 1
            return True, np.zeros((4, 4, 3), dtype=np.uint8)

    src = LiveSource(
        "rtsp://sahte", capture_factory=lambda t: BurstCapture(True, 10_000), max_frames=50
    )
    frames = list(src)
    assert len(frames) == 50
    assert all(b.t > a.t for a, b in zip(frames, frames[1:], strict=False))
