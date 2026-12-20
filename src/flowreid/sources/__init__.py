"""Video kaynakları: dosya, telefon akışı, webcam — hepsi aynı ``Frame`` akışını üretir.

Kaynak tanımı (``spec``) biçimleri:
    data/samples/video.mp4          -> FileSource (PyAV, PTS zaman damgası)
    data/datasets/MOT17/train/MOT17-04  -> ImageSequenceSource (seqinfo.ini + img1/)
    rtsp://192.168.1.20:8080/h264_ulaw.sdp,  http://..., https://...  -> LiveSource (akış)
    webcam:0                        -> LiveSource (bilgisayarın 0 numaralı kamerası)
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse, urlsplit, urlunsplit

from flowreid.config import SourceConfig
from flowreid.sources.base import Frame, FrameSource, LatestFrameBuffer, SourceStats
from flowreid.sources.file_source import FileSource
from flowreid.sources.image_sequence import ImageSequenceSource
from flowreid.sources.live_source import LiveSource, make_opencv_capture

__all__ = [
    "Frame",
    "FrameSource",
    "FileSource",
    "ImageSequenceSource",
    "LatestFrameBuffer",
    "LiveSource",
    "SourceStats",
    "open_source",
    "redact_url",
    "with_env_credentials",
]

_STREAM_SCHEMES = ("rtsp", "rtsps", "http", "https", "rtmp", "udp", "tcp")

USER_ENV = "FLOWREID_STREAM_USER"
PASSWORD_ENV = "FLOWREID_STREAM_PASSWORD"


def redact_url(spec: str) -> str:
    """Adresteki kullanıcı adı/parolayı gizler; çıktı dosyalarına ve loglara bu yazılır."""
    parts = urlsplit(spec)
    if not parts.scheme or (parts.username is None and parts.password is None):
        return spec
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit(parts._replace(netloc=f"***:***@{host}"))


def with_env_credentials(spec: str) -> str:
    """Adreste parola yoksa ve ortam değişkenleri tanımlıysa kimlik bilgisini adrese ekler.

    Parolayı komut satırına yazmamak için (komut geçmişinde kalmasın):
        $env:FLOWREID_STREAM_USER = "kullanici"; $env:FLOWREID_STREAM_PASSWORD = "parola"
    """
    parts = urlsplit(spec)
    user, password = os.environ.get(USER_ENV), os.environ.get(PASSWORD_ENV)
    if parts.username or not (user and password):
        return spec
    return urlunsplit(parts._replace(netloc=f"{user}:{password}@{parts.netloc}"))


def open_source(
    spec: str,
    cfg: SourceConfig | None = None,
    source_id: str | None = None,
    max_frames: int | None = None,
    duration_s: float | None = None,
) -> FrameSource:
    cfg = cfg or SourceConfig()
    if spec.startswith("webcam:"):
        index = int(spec.split(":", 1)[1] or 0)
        return LiveSource(
            index,
            source_id=source_id,
            capture_factory=lambda t: make_opencv_capture(t, cfg.open_timeout_s),
            reconnect_delay_s=cfg.reconnect_delay_s,
            max_reconnect_delay_s=cfg.max_reconnect_delay_s,
            max_frames=max_frames,
            duration_s=duration_s,
        )
    parsed = urlparse(spec)
    if parsed.scheme.lower() in _STREAM_SCHEMES:
        return LiveSource(
            with_env_credentials(spec),
            source_id=source_id or (parsed.hostname or "stream").replace(".", "-"),
            capture_factory=lambda t: make_opencv_capture(
                t, cfg.open_timeout_s, cfg.rtsp_transport
            ),
            reconnect_delay_s=cfg.reconnect_delay_s,
            max_reconnect_delay_s=cfg.max_reconnect_delay_s,
            max_frames=max_frames,
            duration_s=duration_s,
        )
    path = Path(spec)
    if path.is_dir() and (path / "seqinfo.ini").is_file():
        return ImageSequenceSource(path, source_id=source_id, max_frames=max_frames)
    if not path.is_file():
        raise FileNotFoundError(
            f"Kaynak bulunamadı: {spec!r}. Dosya yolu, rtsp://… / http://… adresi "
            "ya da webcam:0 bekleniyordu."
        )
    return FileSource(path, source_id=source_id, realtime=cfg.realtime, max_frames=max_frames)
