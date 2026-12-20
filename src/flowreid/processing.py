"""Kare işleme çekirdeği: bir kaynağın karelerini tek tek işler, sonunda çıktıları yazar.

Bir karenin yolculuğu (``FrameProcessor.process``):

    ham kayıt (isteğe bağlı) → döndürme → tespit → yoksay bölgeleri → takip → kapı sayımı
    → kamera kayması kontrolü → çizim → açıklamalı video

Komut satırı (``pipeline.run_detection``) ve tarayıcı arayüzü (``live.engine``) bu sınıfı
aynen kullanır; ikisi arasındaki tek fark kareleri kimin getirdiği ve sonucu nereye
gösterdiğidir. Böylece arayüzde gördüğün sayım, komut satırında ölçtüğümüz sayımın aynısıdır.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import supervision as sv
import yaml

from flowreid import __version__
from flowreid.analytics import CrossingEvent, SceneCounter
from flowreid.analytics.camera_shift import ShiftMonitor, ShiftStatus
from flowreid.analytics.zones import ZoneFilter
from flowreid.config import RunConfig, SceneConfig, config_hash
from flowreid.detect import Detector
from flowreid.env_check import collect_env
from flowreid.imaging import downscale, rotate
from flowreid.outputs import (
    AnnotatedVideoWriter,
    DetectionTable,
    EventLog,
    RawVideoWriter,
    TimestampedVideoWriter,
    write_events,
)
from flowreid.profiling import StageTimer
from flowreid.sources.base import Frame
from flowreid.track import build_tracker
from flowreid.viz import (
    draw_crossings,
    draw_detections,
    draw_gates,
    draw_hud,
    draw_tracks,
    draw_zones,
)


@dataclass
class FrameResult:
    frame: Frame  # döndürülmüş kare
    detections: sv.Detections  # takip açıksa onaylanmış izler (tracker_id dolu)
    events: list[CrossingEvent]  # bu karede gerçekleşen kapı geçişleri
    vis: np.ndarray | None  # çizilmiş görüntü (``draw`` ya da video kaydı açıksa)
    shift: ShiftStatus | None  # bu karede kayma kontrolü yapıldıysa sonucu


class FrameProcessor:
    def __init__(
        self,
        cfg: RunConfig,
        detector: Detector,
        run_dir: Path,
        *,
        source_id: str,
        is_live: bool,
        fps_hint: float | None,
        scene: SceneConfig | None = None,
        rotation: int = 0,
        reference: np.ndarray | None = None,
        draw: bool = False,
        video_fps: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        self.run_dir = run_dir
        self.source_id = source_id
        self.is_live = is_live
        self.scene = scene
        self.rotation = rotation
        self.started_at = datetime.now()

        fps_ref = fps_hint or cfg.output.live_video_fps
        tracking = cfg.tracker.kind != "none"
        self.tracker = build_tracker(cfg.tracker, fps_ref) if tracking else None
        self.counter = SceneCounter(scene) if scene is not None and scene.gates else None
        self.zones = ZoneFilter(scene.zones if scene else [], scene.anchor if scene else "")
        # Referans kare yalnızca aynı boyuttaki (aynı döndürmeli) karelerle kıyaslanır.
        self.shift = ShiftMonitor(reference, cfg.monitor) if reference is not None else None
        self.last_shift: ShiftStatus | None = None

        self.timer = StageTimer(warmup=cfg.warmup_frames)
        self.table = DetectionTable()
        self.writer: AnnotatedVideoWriter | TimestampedVideoWriter | None = None
        if cfg.output.save_video:
            path = run_dir / "annotated.mp4"
            if cfg.output.video_codec == "h264":
                self.writer = TimestampedVideoWriter(path)
            else:
                fps = video_fps or cfg.output.live_video_fps
                self.writer = AnnotatedVideoWriter(path, fps, cfg.output.video_codec)
        # Dosya kaynağı zaten bir kayıt; ham kayıt yalnız canlıda anlamlı (K-022).
        self.raw_writer = None
        if cfg.output.save_raw and is_live:
            self.raw_writer = RawVideoWriter(run_dir / "raw.mp4", crf=cfg.output.raw_crf)
        # Geçişler oluştukları anda da yazılır: uzun canlı oturum çökse bile kaybolmaz.
        self.event_log = EventLog(run_dir / "events.jsonl") if self.counter is not None else None
        self.draw = draw or self.writer is not None

        self.frames = 0
        self.first_frame_t: float | None = None  # videoların 0. saniyesi bu kaynak zamanı
        self.persons_total = 0
        self.frames_with_person = 0
        self.track_ids_seen: set[int] = set()
        self.fps = 0.0  # hareketli ortalama (kareler arası duvar saati süresinden)
        self._last_call: float | None = None
        self._closed = False
        # Son geçişler: iz kimliği -> (yön, kaynak zamanı); çizimde kısa süre vurgulanır.
        self._recent_crossings: dict[int, tuple[str, float]] = {}

    # ------------------------------------------------------------------ kare
    def process(self, frame: Frame) -> FrameResult:
        now = time.perf_counter()
        if self._last_call is not None:
            dt = max(now - self._last_call, 1e-6)
            self.fps = 1.0 / dt if self.frames == 1 else 0.9 * self.fps + 0.1 / dt
        self._last_call = now
        if self.first_frame_t is None:
            self.first_frame_t = frame.t
        timer = self.timer

        if self.raw_writer is not None:
            with timer.measure("raw"):
                self.raw_writer.write(frame.image, frame.t)  # döndürmeden önce: kaynağın aynısı
        if self.rotation:
            with timer.measure("rotate"):
                frame = dataclasses.replace(frame, image=rotate(frame.image, self.rotation))

        with timer.measure("detect"):
            detections = self.detector.detect(frame.image)
        # Skor eşiği burada da uygulanır: arayüzde model düşük bir taban eşikle yüklenir,
        # eşik değişince model yeniden yüklenmeden yeni oturumda geçerli olur. Komut
        # satırında model zaten bu eşikle çalıştığı için bu satır hiçbir şeyi değiştirmez.
        floor = self.cfg.tracker.input_threshold if self.tracker else self.cfg.detector.threshold
        if len(detections) and detections.confidence is not None:
            detections = detections[detections.confidence >= floor]
        if self.zones:
            detections = self.zones.apply(detections)

        events: list[CrossingEvent] = []
        if self.tracker is not None:
            with timer.measure("track"):
                image = frame.image if self.cfg.tracker.cmc else None
                tracked = self.tracker.update(detections, frame=image, timestamp=frame.t)
                if len(tracked) and tracked.tracker_id is not None:
                    tracked = tracked[tracked.tracker_id >= 0]  # onaylanmış izler
                detections = tracked
                if detections.tracker_id is not None:
                    self.track_ids_seen.update(int(i) for i in detections.tracker_id)
            if self.counter is not None and len(detections):
                events = self.counter.update(
                    detections.tracker_id, detections.xyxy, frame.t, frame.index
                )
                for event in events:
                    self.event_log.write(event, self.source_id)
                    self._recent_crossings[event.track_id] = (event.direction, frame.t)

        shift = None
        if self.shift is not None:
            with timer.measure("shift"):
                shift = self.shift.update(frame.image, frame.t)
            if shift is not None:
                self.last_shift = shift

        self.table.add(frame, detections)
        n = len(detections)
        self.persons_total += n
        self.frames_with_person += int(n > 0)
        self.frames += 1

        vis = None
        if self.draw:
            with timer.measure("draw"):
                vis = self._draw(frame, detections)
            if self.writer is not None:
                with timer.measure("write"):
                    self.writer.write(vis, frame.t)
        if frame.wall is not None:
            # Kare bu bilgisayara ulaştığından beri geçen süre: tamponda bekleme + işleme.
            timer.add("latency", (time.perf_counter() - frame.wall) * 1000.0)
        return FrameResult(frame, detections, events, vis, shift)

    def _draw(self, frame: Frame, detections: sv.Detections) -> np.ndarray:
        canvas, scale = downscale(frame.image, self.cfg.output.video_max_side)
        if self.zones and self.scene is not None:
            draw_zones(canvas, self.scene.zones, scale=scale)
        if self.tracker is not None:
            vis = draw_tracks(canvas, detections, scale=scale)
            keep = self.cfg.output.crossing_highlight_s
            self._recent_crossings = {
                tid: (d, t) for tid, (d, t) in self._recent_crossings.items() if frame.t - t <= keep
            }
            recent = {tid: d for tid, (d, _) in self._recent_crossings.items()}
            draw_crossings(vis, detections, recent, scale=scale)
        else:
            vis = draw_detections(canvas, detections, scale=scale)
        hud = [
            f"{frame.source_id}  t={frame.t:7.2f}s  kare={frame.index}",
            f"{self.detector.name}  kisi={len(detections)}  {self.fps:5.1f} FPS",
        ]
        if self.counter is not None:
            draw_gates(vis, self.counter, scale=scale)
            hud += [f"{g}: giris {c['in']}  cikis {c['out']}" for g, c in self.counts().items()]
        if self.last_shift is not None and self.last_shift.alarm:
            hud.append(f"UYARI: KAMERA KAYDI {self.last_shift.magnitude:.0f} px")
        return draw_hud(vis, hud)

    def counts(self) -> dict[str, dict[str, int]]:
        return self.counter.counts() if self.counter is not None else {}

    # ------------------------------------------------------------- kapanış
    def close(self) -> None:
        """Video dosyalarını kapatır (birden çok kez çağrılabilir)."""
        if self._closed:
            return
        self._closed = True
        for writer in (self.writer, self.raw_writer, self.event_log):
            if writer is not None:
                writer.close()

    def finalize(self, source: dict[str, Any], wall_s: float, interrupted: bool) -> dict[str, Any]:
        """Özeti üretir ve bütün çıktıları ``run_dir`` altına yazar."""
        self.close()
        cfg, frames = self.cfg, self.frames
        summary: dict[str, Any] = {
            "flowreid_version": __version__,
            "run_dir": str(self.run_dir),
            "config_hash": config_hash(cfg),
            "machine": cfg.machine,
            "camera": self.source_id,  # arayüzde kameranın adı (kaynak dosyanın adı değil)
            "detector": self.detector.name,
            "detector_resolution": getattr(self.detector, "resolution", None),
            "rotate": self.rotation,
            "raw_video": str(self.raw_writer.path) if self.raw_writer is not None else None,
            "tracker": cfg.tracker.kind,
            "unique_tracks": len(self.track_ids_seen),
            "gate_counts": self.counts(),
            "crossing_events": len(self.counter.events) if self.counter is not None else 0,
            # ani boy değişimi yüzünden sayıma katılmayan kutu sayısı (K-023)
            "size_jump_rejected": self.counter.size_filter.rejected if self.counter else 0,
            "zone_ignored": self.zones.removed,  # yoksay bölgesinde elenen kutu (K-026)
            "camera_shift": None
            if self.shift is None
            else {
                "max_px": round(self.shift.max_magnitude, 1),
                "alarms": self.shift.alarms,
                "last_px": round(self.last_shift.magnitude, 1) if self.last_shift else None,
            },
            "source": source,
            "frames_processed": frames,
            # Olay zamanı (t) − first_frame_t = videodaki saniye (annotated.mp4, raw.mp4)
            "first_frame_t": self.first_frame_t,
            "interrupted": interrupted,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "wall_time_s": round(wall_s, 3),
            "throughput_fps": round(frames / wall_s, 2) if wall_s > 0 else 0.0,
            "persons_total": self.persons_total,
            "mean_persons_per_frame": round(self.persons_total / frames, 3) if frames else 0.0,
            "frames_with_person_ratio": round(self.frames_with_person / frames, 3)
            if frames
            else 0.0,
            "stages": self.timer.summary(),
            "warmup_frames_excluded": cfg.warmup_frames,
            "env": collect_env(),
        }
        run_dir = self.run_dir
        if cfg.output.save_parquet:
            self.table.write(
                run_dir / "detections.parquet",
                metadata={
                    "config_hash": summary["config_hash"],
                    "source_id": self.source_id,
                    "detector": self.detector.name,
                    "flowreid_version": __version__,
                },
            )
        if self.counter is not None:
            write_events(self.counter.events, run_dir / "events.parquet", self.source_id)
        if self.scene is not None:
            # Kapılar config.yaml'da yok; koşuyu tekrar üretebilmek için sahne de saklanır.
            _write_yaml(run_dir / "scene.yaml", self.scene.model_dump(mode="json"))
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_yaml(run_dir / "config.yaml", cfg.model_dump(mode="json"))
        return summary


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n"
    )
