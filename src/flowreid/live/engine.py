"""Canlı çalışma motoru: arayüzün arkasında kameraları yöneten kısım.

Yapı (K-024):

    Engine ── model (bir kez yüklenir, SharedDetector ile paylaşılır)
       ├── CameraWorker "kapi"  ── iş parçacığı: kaynak → FrameProcessor → anlık durum
       └── CameraWorker "koridor" ── ...

- **Model bir kez yüklenir.** Komut satırında her komut modeli baştan yüklüyordu (~10 sn).
  Arayüz açık kaldıkça model bellekte durur; kamera başlatmak anında olur.
- **Kamera başına bir iş parçacığı.** Her kamera kendi döngüsünde kare okur ve işler. Arayüz
  (NiceGUI, ana iş parçacığı) yalnızca anlık durumu okur; işlemeyi hiç beklemez.
- **GPU'ya sırayla.** İki kamera aynı modeli kullanır; ``SharedDetector`` bir kilitle aynı
  anda tek tespit çalıştırır. GPU zaten işleri sıraya koyardı; kilit bunu açık ve
  öngörülebilir yapar. Bedeli: iki kamera, tek kameranın hızını paylaşır.
- **Aynı çekirdek.** Kare işleme ``processing.FrameProcessor``; komut satırıyla aynı sınıf.
- **Etkinlik akışı.** Geçişler, uyarılar ve sistem olayları tek listede toplanır; arayüzün
  sağ paneli bunu gösterir. Uyarıları saniyede bir çalışan bir "bekçi" üretir: kameraların
  durumunu bir önceki saniyeyle kıyaslar.
- **Geri sarma tamponu.** Her kamera son ``ui.dvr_seconds`` saniyenin çizilmiş karelerini
  (önizleme boyutunda JPEG) bellekte tutar. Arayüz canlı görüntüyü duraklatıp geri sarabilir;
  işleme ve sayım bundan etkilenmez, arka planda sürer.
- **Ayarlar.** Arayüzden değiştirilen ayarlar ``configs/machines/<makine>.local.yaml``'a
  yazılır. Her koşu yine kendi ``config.yaml``'ını saklar.
"""

from __future__ import annotations

import collections
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from flowreid.config import (
    CameraSpec,
    RunConfig,
    SceneConfig,
    del_dotted,
    find_project_root,
    load_cameras,
    load_config,
    load_scene,
    read_local_settings,
    reference_path,
    save_cameras,
    save_scene,
    set_dotted,
    write_local_settings,
)
from flowreid.detect import Detector, build_detector
from flowreid.imaging import downscale, load_reference, rotate
from flowreid.logs import log
from flowreid.pipeline import make_run_dir, source_summary
from flowreid.processing import FrameProcessor
from flowreid.sources import FrameSource, open_source, redact_url

# Arayüzdeki "takipçiye giren en düşük skor" ayarının alt sınırı. Model bundan düşük skorlu
# kutuyu hiç üretmez; eşiğin kendisini işleme çekirdeği uygular. Böylece eşik değişince model
# yeniden yüklenmez, kamerayı yeniden başlatmak yeter.
MODEL_SCORE_FLOOR = 0.05
MODEL_KEYS = ("detector.model", "detector.resolution", "detector.optimize")


def build_engine_detector(cfg: RunConfig) -> Detector:
    floor = min(cfg.detector.threshold, cfg.tracker.input_threshold, MODEL_SCORE_FLOOR)
    return build_detector(cfg.detector.model_copy(update={"threshold": floor}))


def is_live_source(spec: str) -> bool:
    return spec.startswith(("rtsp://", "rtsps://", "http://", "https://", "webcam:"))


class SharedDetector:
    """Birden çok kameranın aynı modeli kullanması için kilitli sarmalayıcı."""

    def __init__(self, detector: Detector) -> None:
        self._detector = detector
        self._lock = threading.Lock()
        self.name = detector.name
        self.resolution = getattr(detector, "resolution", None)
        self.device = getattr(detector, "device", None)

    def detect(self, image: np.ndarray):
        with self._lock:
            return self._detector.detect(image)


class CameraWorker:
    """Bir kameranın döngüsü. Arayüz ``snapshot()``, önizleme ve geri sarma tamponunu okur."""

    def __init__(
        self,
        spec: CameraSpec,
        cfg: RunConfig,
        detector: SharedDetector,
        root: Path,
        scene_path: Path | None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.spec = spec
        self.on_event = on_event
        self.cfg = cfg
        self.detector = detector
        self.root = root
        self.scene_path = scene_path
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.source: FrameSource | None = None
        self.processor: FrameProcessor | None = None
        self.status = "durdu"  # durdu | açılıyor | çalışıyor | bitti | hata
        self.error: str | None = None
        self.summary: dict[str, Any] | None = None
        self.events: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=cfg.ui.recent_events
        )
        self._vis: np.ndarray | None = None
        self._vis_index = -1
        self._raw: np.ndarray | None = None  # son ham kare (döndürülmemiş): sahne düzenleyici için
        self._jpeg: tuple[tuple[int, int, int], bytes] | None = None  # (kare, boy, kalite)
        self._dvr: collections.deque[tuple[int, float, bytes]] = collections.deque(maxlen=1)
        self._dvr_seq = 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self.error, self.summary, self.status = None, None, "açılıyor"
        self.events.clear()
        ui_cfg = self.cfg.ui
        self._dvr = collections.deque(maxlen=max(1, int(ui_cfg.dvr_seconds * ui_cfg.preview_fps)))
        name = f"kamera-{self.spec.id}"
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 15.0) -> None:
        self._stop.set()
        if self.source is not None:
            self.source.close()  # canlı kaynağın bekleyen okumasını da bırakır
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        source = processor = None
        cfg = self.cfg
        wall_start = time.perf_counter()
        next_dvr = 0.0
        try:
            scene = load_scene(self.scene_path) if self._has_scene() else None
            reference = load_reference(self.scene_path, scene.reference_image) if scene else None
            spec = self.spec
            cfg = self.cfg.model_copy(
                update={
                    "output": self.cfg.output.model_copy(
                        update={"save_video": spec.save_video, "save_raw": spec.save_raw}
                    ),
                    "source": self.cfg.source.model_copy(update={"realtime": spec.realtime}),
                }
            )
            source = self.source = open_source(self.spec.source, cfg.source)
            run_dir = make_run_dir(self.root, cfg, self.spec.id, self.detector.name, None)
            offline = not source.is_live and not cfg.source.realtime
            processor = self.processor = FrameProcessor(
                cfg,
                self.detector,
                run_dir,
                source_id=self.spec.id,
                is_live=source.is_live,
                fps_hint=source.fps_hint,
                scene=scene,
                rotation=scene.rotate if scene else 0,
                reference=reference,
                draw=True,
                video_fps=source.fps_hint if offline else None,
            )
            for frame in source:
                if self._stop.is_set():
                    break
                result = processor.process(frame)
                for event in result.events:
                    row = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "gate": event.gate,
                        "direction": event.direction,
                        "track_id": event.track_id,
                    }
                    self.events.appendleft(row)
                    if self.on_event is not None:
                        self.on_event(self.spec.id, row)
                with self._lock:
                    self._raw = frame.image
                    self._vis = result.vis
                    self._vis_index = processor.frames
                now = time.monotonic()
                if result.vis is not None and now >= next_dvr:
                    # Önizleme hızında bir kare tampona: canlı önizleme de buradan okur.
                    next_dvr = now + 1.0 / cfg.ui.preview_fps
                    self._push_dvr(result.vis, cfg)
                self.status = "çalışıyor"
        except Exception as exc:  # arayüzde göster; iş parçacığı sessizce ölmesin
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception(f"Kamera {self.spec.id} hata verdi")
        finally:
            if source is not None:
                source.close()
            if processor is not None:
                summary = processor.finalize(
                    source_summary(source, self.spec.source, cfg),
                    time.perf_counter() - wall_start,
                    interrupted=self._stop.is_set(),
                )
                self.summary = summary
            self.status = "hata" if self.error else ("durdu" if self._stop.is_set() else "bitti")

    def _push_dvr(self, vis: np.ndarray, cfg: RunConfig) -> None:
        small, _ = downscale(vis, cfg.ui.preview_max_side)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, cfg.ui.jpeg_quality])
        if ok:
            with self._lock:
                self._dvr_seq += 1
                self._dvr.append((self._dvr_seq, time.time(), buf.tobytes()))

    def _has_scene(self) -> bool:
        return self.scene_path is not None and self.scene_path.is_file()

    # ------------------------------------------------------- arayüz okumaları
    def snapshot(self) -> dict[str, Any]:
        """Arayüzün gösterdiği anlık durum (kopya; iş parçacığı yazarken okunabilir)."""
        p, src = self.processor, self.source
        latency = p.timer.summary().get("latency") if p is not None and p.frames > 5 else None
        live_down = src is not None and src.is_live and self.running and not src.connected
        shift = p.last_shift if p is not None else None
        return {
            "id": self.spec.id,
            "source": redact_url(self.spec.source),
            "is_live": src.is_live if src is not None else is_live_source(self.spec.source),
            "status": "bağlantı bekleniyor" if live_down else self.status,
            "error": self.error,
            "running": self.running,
            "frames": p.frames if p is not None else 0,
            "fps": round(p.fps, 1) if p is not None else 0.0,
            "counts": p.counts() if p is not None else {},
            "events": list(self.events),
            "dropped": max(0, src.stats.frames_produced - p.frames) if p and src else 0,
            "reconnects": src.stats.reconnects if src is not None else 0,
            "last_error": src.stats.last_error if src is not None else None,
            "latency_p50": round(latency["p50_ms"]) if latency else None,
            "latency_p95": round(latency["p95_ms"]) if latency else None,
            "shift_px": round(shift.magnitude, 1) if shift else None,
            "shift_alarm": bool(shift and shift.alarm),
            "run_dir": str(p.run_dir) if p is not None else None,
        }

    def preview_jpeg(self, max_side: int, quality: int) -> bytes | None:
        """Son çizilmiş karenin JPEG'i. Önizleme boyutundaysa tampondaki hazır kare döner."""
        ui_cfg = self.cfg.ui
        if (max_side, quality) == (ui_cfg.preview_max_side, ui_cfg.jpeg_quality):
            with self._lock:
                if self._dvr:
                    return self._dvr[-1][2]
        with self._lock:
            vis, index = self._vis, self._vis_index
        if vis is None:
            return None
        key = (index, max_side, quality)
        if self._jpeg is not None and self._jpeg[0] == key:
            return self._jpeg[1]
        small, _ = downscale(vis, max_side)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        self._jpeg = (key, buf.tobytes())
        return self._jpeg[1]

    def dvr_bounds(self) -> tuple[int, int, float, float] | None:
        """(ilk sıra, son sıra, ilk zaman, son zaman); tampon boşsa None."""
        with self._lock:
            if not self._dvr:
                return None
            first, last = self._dvr[0], self._dvr[-1]
        return first[0], last[0], first[1], last[1]

    def dvr_frame(self, seq: int) -> tuple[int, float, bytes] | None:
        """Sırası ``seq`` olan kare; tamponun dışındaysa en yakın uçtaki kare."""
        with self._lock:
            if not self._dvr:
                return None
            first = self._dvr[0][0]
            i = min(max(seq - first, 0), len(self._dvr) - 1)
            return self._dvr[i]

    def latest_raw(self) -> np.ndarray | None:
        with self._lock:
            return self._raw


ALERT_STATUSES = ("bağlantı bekleniyor", "hata")


class Engine:
    """Uygulama boyunca tek: model, ayarlar, kamera listesi ve çalışan kameralar."""

    def __init__(
        self,
        cfg: RunConfig,
        root: Path | None = None,
        detector_factory: Callable[[RunConfig], Detector] = build_engine_detector,
        cli_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.root = root or find_project_root()
        self.machine = None if cfg.machine == "default" else cfg.machine
        self.cli_overrides = cli_overrides or {}
        self._factory = detector_factory
        self.detector: SharedDetector | None = None
        self.loaded_detector_cfg: dict[str, Any] | None = None
        self.model_status = "yüklenmedi"
        self.cameras: dict[str, CameraSpec] = {c.id: c for c in load_cameras(self.root)}
        self.workers: dict[str, CameraWorker] = {}
        self.grid_columns = 2  # canlı izleme ızgarası (1, 2 ya da 3 sütun)
        self.gpu: str | None = None
        self.disk_bytes: int | None = None
        # Etkinlik akışı. ``seq`` arayüzün yalnız yenileri çekmesi için artar.
        self.activity: collections.deque[dict[str, Any]] = collections.deque(maxlen=500)
        self._seq = 0
        self._activity_lock = threading.Lock()
        self._last_state: dict[str, dict[str, Any]] = {}
        self._watcher: threading.Thread | None = None

    # ---------------------------------------------------------------- model
    def load_model(self, background: bool = True) -> None:
        cfg = self.cfg

        def work() -> None:
            self.model_status = "yükleniyor"
            try:
                self.detector = SharedDetector(self._factory(cfg))
                self.loaded_detector_cfg = self._detector_key(cfg)
                self.model_status = "hazır"
                self.gpu = self._gpu_name()
                log.info(f"Model hazır: {self.model_info()}")
            except Exception as exc:
                self.model_status = f"hata: {exc}"
                log.exception("Model yüklenemedi")

        if background:
            threading.Thread(target=work, name="model-yukle", daemon=True).start()
        else:
            work()

    @staticmethod
    def _detector_key(cfg: RunConfig) -> dict[str, Any]:
        d = cfg.detector
        return {"model": d.model, "resolution": d.resolution, "optimize": d.optimize}

    def model_outdated(self) -> bool:
        """Ayarlardaki model, yüklü olandan farklı mı (yeniden yükleme gerekir mi)?"""
        return (
            self.loaded_detector_cfg is not None
            and self.loaded_detector_cfg != self._detector_key(self.cfg)
        )

    def reload_model(self) -> None:
        """Modeli geçerli ayarlarla yeniden yükler; kameralar durmuş olmalı."""
        if any(w.running for w in self.workers.values()):
            raise RuntimeError("Önce bütün kameraları durdur; model çalışırken değişmez.")
        self.detector = None
        self.workers.clear()  # eski modeli tutan kamera nesneleri bırakılır
        self.load_model(background=True)

    @staticmethod
    def _gpu_name() -> str | None:
        try:
            import torch

            return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        except Exception:
            return None

    def model_info(self) -> str:
        d = self.detector
        if d is None:
            return f"model {self.model_status}"
        return f"{d.name} {d.resolution}px ({d.device})"

    # --------------------------------------------------------------- ayarlar
    def default_cfg(self) -> RunConfig:
        """Yerel ayar dosyası yokmuş gibi: makine profili + komut satırı."""
        return load_config(self.machine, self.cli_overrides, self.root, include_local=False)

    def apply_settings(self, changes: dict[str, Any]) -> RunConfig:
        """Ayarları doğrulayıp yerel dosyaya yazar. Hatalı değer dosyaya hiç yazılmaz."""
        local = read_local_settings(self.machine, self.root)
        for key, value in changes.items():
            set_dotted(local, key, value)
        new_cfg = load_config(self.machine, self.cli_overrides, self.root, local=local)
        write_local_settings(self.machine, local, self.root)
        self.cfg = new_cfg
        return new_cfg

    def reset_settings(self, keys: list[str]) -> RunConfig:
        """Verilen ayarları yerel dosyadan siler: makine profilindeki değerlere döner."""
        local = read_local_settings(self.machine, self.root)
        for key in keys:
            del_dotted(local, key)
        new_cfg = load_config(self.machine, self.cli_overrides, self.root, local=local)
        write_local_settings(self.machine, local, self.root)
        self.cfg = new_cfg
        return new_cfg

    # ------------------------------------------------------------ kameralar
    def add_camera(self, spec: CameraSpec) -> None:
        if spec.id in self.cameras:
            raise ValueError(f"'{spec.id}' adlı kamera zaten var")
        if spec.scene is None:
            spec = spec.model_copy(update={"scene": f"configs/scenes/{spec.id}.local.yaml"})
        self.cameras[spec.id] = spec
        save_cameras(list(self.cameras.values()), self.root)

    def update_camera(self, spec: CameraSpec) -> None:
        """Kamera ayarlarını değiştirir; çalışıyorsa önce durdurulmalı."""
        worker = self.workers.get(spec.id)
        if worker is not None and worker.running:
            raise RuntimeError("Kamera çalışıyor; önce durdur.")
        if spec.scene is None:
            spec = spec.model_copy(update={"scene": self.cameras[spec.id].scene})
        self.cameras[spec.id] = spec
        save_cameras(list(self.cameras.values()), self.root)

    def remove_camera(self, cam_id: str) -> None:
        worker = self.workers.pop(cam_id, None)
        if worker is not None:
            worker.stop()
        self.cameras.pop(cam_id, None)
        save_cameras(list(self.cameras.values()), self.root)

    def scene_path(self, cam_id: str) -> Path:
        spec = self.cameras[cam_id]
        return self.root / (spec.scene or f"configs/scenes/{cam_id}.local.yaml")

    def scene(self, cam_id: str) -> SceneConfig:
        path = self.scene_path(cam_id)
        return load_scene(path) if path.is_file() else SceneConfig()

    def start(self, cam_id: str) -> None:
        if self.detector is None:
            raise RuntimeError(f"Model hazır değil ({self.model_status})")
        worker = self.workers.get(cam_id)
        if worker is None or worker.spec != self.cameras[cam_id]:
            worker = CameraWorker(
                self.cameras[cam_id],
                self.cfg,
                self.detector,
                self.root,
                self.scene_path(cam_id),
                on_event=self._on_crossing,
            )
            self.workers[cam_id] = worker
        if not worker.running:
            worker.cfg = self.cfg  # ayarlar değiştiyse yeni oturum yeni ayarlarla başlar
        worker.start()

    def stop(self, cam_id: str) -> None:
        worker = self.workers.get(cam_id)
        if worker is not None:
            worker.stop()

    def stop_all(self) -> None:
        for worker in self.workers.values():
            worker.stop()

    def start_all(self) -> None:
        for cam_id in self.cameras:
            self.start(cam_id)

    # ------------------------------------------------- etkinlik ve uyarılar
    def add_activity(
        self, kind: str, cam_id: str, text: str, level: str = "info", **meta: Any
    ) -> None:
        """kind: gecis | uyari | sistem; level: info | ok | warning | alarm."""
        with self._activity_lock:
            self._seq += 1
            self.activity.appendleft(
                {
                    "seq": self._seq,
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "kind": kind,
                    "camera": cam_id,
                    "text": text,
                    "level": level,
                    **meta,
                }
            )

    def _on_crossing(self, cam_id: str, row: dict[str, Any]) -> None:
        direction = "giriş" if row["direction"] == "in" else "çıkış"
        level = "ok" if row["direction"] == "in" else "info"
        text = f"{row['gate']}: {direction} · #{row['track_id']}"
        self.add_activity(
            "gecis", cam_id, text, level,
            gate=row["gate"], direction=row["direction"], track_id=row["track_id"],
        )  # fmt: skip

    def poll_status(self) -> None:
        """Kameraların durumunu bir önceki yoklamayla kıyaslayıp uyarı/sistem olayı üretir."""
        for cam_id in list(self.cameras):
            s = self.snapshot(cam_id)
            prev = self._last_state.get(cam_id, {"status": "durdu", "shift_alarm": False})
            status, before = s["status"], prev["status"]
            if status != before:
                if status == "bağlantı bekleniyor":
                    text = "Bağlantı koptu; yeniden deneniyor"
                    self.add_activity("uyari", cam_id, text, "warning")
                elif before == "bağlantı bekleniyor" and status == "çalışıyor":
                    self.add_activity("sistem", cam_id, "Bağlantı geri geldi", "ok")
                elif status == "hata":
                    self.add_activity("uyari", cam_id, f"Hata: {s.get('error')}", "alarm")
                elif status == "çalışıyor" and before in ("açılıyor", "durdu", "bitti"):
                    self.add_activity("sistem", cam_id, "Kamera başladı", "info")
                elif status in ("durdu", "bitti") and before != "durdu":
                    self.add_activity("sistem", cam_id, f"Kamera {status}", "info")
            if s.get("shift_alarm") and not prev["shift_alarm"]:
                px = s.get("shift_px") or 0
                self.add_activity("uyari", cam_id, f"Kamera ~{px:.0f} px kaydı", "alarm")
            elif prev["shift_alarm"] and not s.get("shift_alarm") and s.get("running"):
                self.add_activity("sistem", cam_id, "Kamera referans konumuna döndü", "ok")
            self._last_state[cam_id] = {"status": status, "shift_alarm": bool(s.get("shift_alarm"))}

    def active_alert_details(self) -> list[dict[str, str]]:
        """Şu an süren uyarılar: kamera, açıklama, seviye (sağ paneldeki sabit bölüm)."""
        out = []
        for cam_id in self.cameras:
            s = self.snapshot(cam_id)
            if s["status"] == "hata":
                out.append({"camera": cam_id, "text": s.get("error") or "hata", "level": "alarm"})
            elif s["status"] == "bağlantı bekleniyor":
                text = "Bağlantı yok; yeniden deneniyor"
                out.append({"camera": cam_id, "text": text, "level": "warning"})
            if s.get("shift_alarm"):
                text = f"Kamera ~{s.get('shift_px') or 0:.0f} px kaydı"
                out.append({"camera": cam_id, "text": text, "level": "alarm"})
        return out

    def active_alerts(self) -> list[str]:
        """Şu an uyarı durumundaki kameralar (çerçeve parlaması ve üst çubuk rozeti için)."""
        return sorted({a["camera"] for a in self.active_alert_details()})

    def start_watcher(self, interval_s: float = 1.0, disk_every_s: float = 60.0) -> None:
        """Arka planda durum bekçisi ve disk kullanımı ölçümü."""
        if self._watcher is not None:
            return
        from flowreid.sessions import dir_size

        def loop() -> None:
            last_disk = 0.0
            while True:
                try:
                    self.poll_status()
                    if time.monotonic() - last_disk > disk_every_s:
                        last_disk = time.monotonic()
                        self.disk_bytes = dir_size(self.root / self.cfg.output.root)
                except Exception:
                    log.exception("Durum bekçisi hata verdi")
                time.sleep(interval_s)

        self._watcher = threading.Thread(target=loop, name="bekci", daemon=True)
        self._watcher.start()

    def overview(self) -> dict[str, Any]:
        """Üstteki durum kartları için özet (son/süren oturumların toplamı)."""
        snaps = [self.snapshot(c) for c in self.cameras]
        running = [s for s in snaps if s.get("running")]
        counts = [c for s in snaps for c in s.get("counts", {}).values()]
        latencies = [s["latency_p95"] for s in running if s.get("latency_p95") is not None]
        return {
            "cameras": len(snaps),
            "online": sum(1 for s in running if s["status"] == "çalışıyor"),
            "in": sum(c["in"] for c in counts),
            "out": sum(c["out"] for c in counts),
            "alerts": len(self.active_alerts()),
            "fps": round(sum(s.get("fps", 0) for s in running) / len(running), 1)
            if running
            else None,
            "latency_p95": max(latencies) if latencies else None,
            "disk_bytes": self.disk_bytes,
            "gpu": self.gpu,
        }

    def snapshot(self, cam_id: str) -> dict[str, Any]:
        worker = self.workers.get(cam_id)
        if worker is not None:
            return worker.snapshot()
        spec = self.cameras[cam_id]
        scene = self.scene(cam_id)  # durmuş kamerada da sahnedeki kapılar görünsün
        return {
            "id": cam_id,
            "source": redact_url(spec.source),
            "is_live": is_live_source(spec.source),
            "status": "durdu",
            "running": False,
            "counts": {g.name: {"in": 0, "out": 0} for g in scene.gates},
            "events": [],
        }

    # ---------------------------------------------------- sahne düzenleme
    def grab_frame(self, cam_id: str, timeout_s: float = 15.0) -> np.ndarray:
        """Sahne çizimi için ham (döndürülmemiş) kare: çalışıyorsa son kare, değilse açıp okur."""
        worker = self.workers.get(cam_id)
        if worker is not None and worker.running and worker.latest_raw() is not None:
            return worker.latest_raw()
        spec = self.cameras[cam_id]
        source = open_source(spec.source, self.cfg.source, max_frames=1, duration_s=timeout_s)
        try:
            for frame in source:
                return frame.image
        finally:
            source.close()
        raise RuntimeError(f"Kaynaktan kare alınamadı: {redact_url(spec.source)}")

    def save_scene(self, cam_id: str, scene: SceneConfig, raw_frame: np.ndarray) -> Path:
        """Sahneyi ve referans kareyi (döndürülmüş) yazar; kamera yeniden başlayınca geçerli."""
        path = self.scene_path(cam_id)
        ref = reference_path(path)
        ref.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ref), rotate(raw_frame, scene.rotate))
        return save_scene(path, scene.model_copy(update={"reference_image": ref.name}))
