"""Geçmiş oturumlar: ``runs/`` altındaki koşuları ve geçişlerini okur (arayüzdeki Kayıtlar ve
Analitik sayfaları).

Her koşu bir klasördür. Koşu bitince ``summary.json`` yazılır. Geçişler ise koşu sürerken
``events.jsonl``'e eklenir. Bu yüzden henüz bitmemiş (canlı) bir oturumun geçişleri de buradan
okunabilir ve tek veri kaynağı dosyalar olur.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from flowreid.config import RunConfig, find_project_root


@dataclass
class Session:
    name: str
    path: Path
    started_at: datetime
    finished: bool  # summary.json var mı
    source_id: str = ""
    is_live: bool = False
    duration_s: float | None = None
    frames: int | None = None
    fps: float | None = None
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    first_frame_t: float | None = None
    interrupted: bool = False
    size_bytes: int = 0
    videos: list[str] = field(default_factory=list)  # tarayıcıda oynayan videolar

    @property
    def total_in(self) -> int:
        return sum(c.get("in", 0) for c in self.counts.values())

    @property
    def total_out(self) -> int:
        return sum(c.get("out", 0) for c in self.counts.values())


def _started_at(path: Path, summary: dict[str, Any]) -> datetime:
    if summary.get("started_at"):
        return datetime.fromisoformat(summary["started_at"])
    try:  # eski koşular: klasör adı 20261018-195146_...
        return datetime.strptime(path.name[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        pass
    # Adlı koşu (ör. v02_laptop_mot17-09): özet koşu bitince yazılır; başlangıç = yazılma −
    # süre. Klasörün kendi zamanı kullanılmaz: klasöre dosya eklenince (ör. dönüştürülen
    # video) değişir.
    summary_file = path / "summary.json"
    if summary_file.is_file():
        end = summary_file.stat().st_mtime
        return datetime.fromtimestamp(end - float(summary.get("wall_time_s") or 0))
    return datetime.fromtimestamp(path.stat().st_mtime)


def _browser_video(path: Path) -> bool:
    """Tarayıcı yalnızca H.264'ü oynatır; eski koşuların annotated.mp4'ü mp4v."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        import av

        with av.open(str(path)) as c:
            return c.streams.video[0].codec_context.name == "h264"
    except Exception:
        return False


def read_session(path: Path) -> Session | None:
    summary_path = path / "summary.json"
    has_events = (path / "events.jsonl").is_file()
    if not summary_path.is_file() and not has_events:
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    src = summary.get("source", {})
    session = Session(
        name=path.name,
        path=path,
        started_at=_started_at(path, summary),
        finished=summary_path.is_file(),
        source_id=summary.get("camera") or src.get("source_id", ""),
        is_live=bool(src.get("is_live", False)),
        duration_s=summary.get("wall_time_s"),
        frames=summary.get("frames_processed"),
        fps=summary.get("throughput_fps"),
        counts=summary.get("gate_counts", {}),
        first_frame_t=summary.get("first_frame_t"),
        interrupted=bool(summary.get("interrupted", False)),
    )
    if not session.counts and has_events:  # bitmemiş oturum: sayaçları olaylardan çıkar
        for e in load_events(path):
            c = session.counts.setdefault(e["gate"], {"in": 0, "out": 0})
            c[e["direction"]] += 1
    if session.finished:
        session.videos = [
            name for name in ("annotated.mp4", WEB_VIDEO, "raw.mp4") if _browser_video(path / name)
        ]
    session.size_bytes = sum(f.stat().st_size for f in path.iterdir() if f.is_file())
    return session


def list_sessions(root: Path | None = None, cfg: RunConfig | None = None) -> list[Session]:
    root = root or find_project_root()
    runs = root / (cfg.output.root if cfg else "runs")
    if not runs.is_dir():
        return []
    sessions = [read_session(p) for p in runs.iterdir() if p.is_dir()]
    return sorted((s for s in sessions if s), key=lambda s: s.started_at, reverse=True)


def load_events(run_dir: Path) -> list[dict[str, Any]]:
    """Bir oturumun geçişleri (eskiden yeniye). events.jsonl yoksa events.parquet."""
    jsonl = run_dir / "events.jsonl"
    if jsonl.is_file():
        rows = []
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
    parquet = run_dir / "events.parquet"
    if parquet.is_file():
        return pd.read_parquet(parquet).to_dict("records")
    return []


def events_since(root: Path, since: datetime, cfg: RunConfig | None = None) -> pd.DataFrame:
    """``since``'ten sonraki bütün geçişler (bitmiş ve süren oturumlar), duvar saatiyle."""
    rows = []
    runs = root / (cfg.output.root if cfg else "runs")
    if runs.is_dir():
        for path in runs.iterdir():
            jsonl, parquet = path / "events.jsonl", path / "events.parquet"
            log_file = jsonl if jsonl.is_file() else parquet
            if not log_file.is_file() or datetime.fromtimestamp(log_file.stat().st_mtime) < since:
                continue
            start = None
            for e in load_events(path):
                if not e.get("wall_time"):
                    # Eski koşu (yalnız events.parquet): duvar saati = başlangıç + olayın saniyesi.
                    if start is None:
                        summary_path = path / "summary.json"
                        summary = (
                            json.loads(summary_path.read_text(encoding="utf-8"))
                            if summary_path.is_file()
                            else {}
                        )
                        start = _started_at(path, summary)
                    e = {**e, "wall_time": (start + timedelta(seconds=float(e["t"]))).isoformat()}
                rows.append({**e, "session": path.name})
    df = pd.DataFrame(rows, columns=["wall_time", "source_id", "gate", "direction", "session"])
    if df.empty:
        return df
    df["wall_time"] = pd.to_datetime(df["wall_time"])
    return df[df["wall_time"] >= since].sort_values("wall_time")


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


WEB_VIDEO = "annotated_web.mp4"  # eski (mp4v) açıklamalı videonun tarayıcıda oynayan kopyası


def needs_transcode(run_dir: Path) -> bool:
    """Açıklamalı video var ama tarayıcı oynatamıyor (eski mp4v) ve kopyası da yok."""
    video = run_dir / "annotated.mp4"
    return video.is_file() and not _browser_video(video) and not (run_dir / WEB_VIDEO).is_file()


def transcode_for_browser(run_dir: Path) -> Path:
    """Eski açıklamalı videoyu H.264'e çevirir; kare zamanları korunur (``annotated_web.mp4``)."""
    import av

    from flowreid.outputs import TimestampedVideoWriter

    out = run_dir / WEB_VIDEO
    tmp = run_dir / f".{WEB_VIDEO}"  # yarıda kalırsa oynatıcı bozuk dosya görmesin
    writer = TimestampedVideoWriter(tmp)
    with av.open(str(run_dir / "annotated.mp4")) as container:
        stream = container.streams.video[0]
        for i, frame in enumerate(container.decode(stream)):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else i / 30.0
            writer.write(frame.to_ndarray(format="bgr24"), t)
    writer.close()
    tmp.replace(out)
    return out
