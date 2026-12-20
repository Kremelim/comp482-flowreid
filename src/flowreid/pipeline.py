"""Komut satırı hattı: kaynak -> FrameProcessor (tespit, takip, sayım, çizim) -> çıktılar.

Karenin kendisiyle ne yapıldığı ``processing.FrameProcessor``'da; burada yalnızca kareleri
kaynaktan çekme, pencerede gösterme ve konsola ilerleme bildirme var. Tarayıcı arayüzü
(``live.engine``) aynı çekirdeği kendi döngüsüyle kullanır.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from flowreid.config import RunConfig, SceneConfig, config_hash, find_project_root
from flowreid.detect import Detector, build_detector
from flowreid.processing import FrameProcessor
from flowreid.sources import FrameSource, open_source, redact_url
from flowreid.viz import close_windows, show


@dataclass
class DetectRunResult:
    run_dir: Path
    summary: dict[str, Any]


def resolve_rotation(scene: SceneConfig | None, requested: int | None) -> int:
    """Sahne varsa döndürme sahneden gelir; komut satırındaki değer onunla çelişemez.

    Kapılar döndürülmüş görüntüde çizildi. Başka bir döndürmeyle çalışmak kapıları sessizce
    yanlış yere taşırdı, bu yüzden çelişki hata verir.
    """
    if scene is None:
        return requested or 0
    if requested is not None and requested != scene.rotate:
        raise ValueError(
            f"Döndürme çelişkisi: komutta {requested}, sahne dosyasında {scene.rotate} derece. "
            "Kapılar sahnedeki döndürmeyle çizildi; komuttaki değeri kaldır ya da kapıyı "
            "yeniden çiz (gate-pick)."
        )
    return scene.rotate


def make_run_dir(
    root: Path, cfg: RunConfig, source_id: str, detector_name: str, name: str | None
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = name or f"{stamp}_{source_id}_{detector_name}_{config_hash(cfg)}"
    run_dir = root / cfg.output.root / folder
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def build_run_detector(cfg: RunConfig) -> Detector:
    det_cfg = cfg.detector
    if cfg.tracker.kind != "none":
        # Takipçi düşük skorlu kutuları da kullanır (ByteTrack 2. tur); modele daha düşük
        # eşik verilir, "kişi" kararını takipçi verir.
        low = min(cfg.detector.threshold, cfg.tracker.input_threshold)
        det_cfg = det_cfg.model_copy(update={"threshold": low})
    return build_detector(det_cfg)


def source_summary(source: FrameSource, spec: str, cfg: RunConfig) -> dict[str, Any]:
    return {
        "spec": redact_url(spec),
        "source_id": source.source_id,
        "is_live": source.is_live,
        "realtime_replay": cfg.source.realtime and not source.is_live,
        "fps_hint": source.fps_hint,
        "frames_produced": source.stats.frames_produced,
        "frames_dropped": source.stats.frames_dropped,
        "reconnects": source.stats.reconnects,
        "last_error": source.stats.last_error,
    }


def run_detection(
    source_spec: str,
    cfg: RunConfig,
    detector: Detector | None = None,
    max_frames: int | None = None,
    duration_s: float | None = None,
    display: bool = False,
    run_name: str | None = None,
    root: Path | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    progress_every_s: float = 5.0,
    scene: SceneConfig | None = None,
    rotate_deg: int | None = None,
    reference: np.ndarray | None = None,
) -> DetectRunResult:
    root = root or find_project_root()
    rotation = resolve_rotation(scene, rotate_deg)
    source = open_source(source_spec, cfg.source, max_frames=max_frames, duration_s=duration_s)
    detector = detector or build_run_detector(cfg)
    run_dir = make_run_dir(root, cfg, source.source_id, detector.name, run_name)
    # Dosyayı kendi hızında işlerken video kendi FPS'iyle; canlıda zaman çizelgesiyle yazılır.
    offline = not source.is_live and not cfg.source.realtime
    processor = FrameProcessor(
        cfg,
        detector,
        run_dir,
        source_id=source.source_id,
        is_live=source.is_live,
        fps_hint=source.fps_hint,
        scene=scene,
        rotation=rotation,
        reference=reference,
        draw=display,
        video_fps=source.fps_hint if offline else None,
    )
    timer = processor.timer

    if display:
        import cv2

    interrupted = False
    shift_alarm = False
    wall_start = time.perf_counter()
    last_report = wall_start
    iterator = iter(source)
    try:
        while True:
            loop_start = time.perf_counter()
            frame = next(iterator, None)
            if frame is None:
                break
            if duration_s is not None and frame.t >= duration_s:
                break  # kaynak zamanıyla ilk N saniye (dosyada PTS, canlıda alınma anı)
            timer.add("read", (time.perf_counter() - loop_start) * 1000.0)
            result = processor.process(frame)

            if display and result.vis is not None:
                show(f"flowreid - {frame.source_id} (cikis: q)", result.vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    interrupted = True
                    break
            timer.add("total", (time.perf_counter() - loop_start) * 1000.0)

            now = time.perf_counter()
            shift = result.shift
            alarm_changed = shift is not None and shift.alarm != shift_alarm
            if alarm_changed:
                shift_alarm = shift.alarm
            frames = processor.frames
            due = frames == 1 or now - last_report >= progress_every_s
            if progress is not None and (due or alarm_changed):
                last_report = now if due else last_report
                progress(
                    {
                        "event": "start" if frames == 1 else "tick",
                        "wall_s": now - wall_start,
                        "source_t": frame.t,
                        "frames": frames,
                        "fps": processor.fps,
                        "persons": len(result.detections),
                        # canlıda: kaynağın okuduğu ama işlenemeden üzerine yazılan kareler
                        "dropped": max(0, source.stats.frames_produced - frames - 1)
                        if (source.is_live or cfg.source.realtime)
                        else 0,
                        "source_id": frame.source_id,
                        "is_live": source.is_live,
                        "shift": None
                        if processor.last_shift is None
                        else {
                            "px": processor.last_shift.magnitude,
                            "alarm": processor.last_shift.alarm,
                        },
                    }
                )
    except KeyboardInterrupt:
        interrupted = True
    finally:
        # Üreteci açıkça kapat: kaynağın finally bloğu çalışsın, düşen kare sayısı yazılsın.
        close_iterator = getattr(iterator, "close", None)
        if close_iterator is not None:
            close_iterator()
        source.close()
        processor.close()
        if display:
            close_windows()

    wall_s = time.perf_counter() - wall_start
    summary = processor.finalize(source_summary(source, source_spec, cfg), wall_s, interrupted)
    return DetectRunResult(run_dir=run_dir, summary=summary)


run_pipeline = run_detection  # v0.2'den itibaren hat tespit + takip + sayım yapıyor
