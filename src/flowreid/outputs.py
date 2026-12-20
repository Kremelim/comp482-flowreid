"""Koşu çıktıları: tespit tablosu (Parquet) ve açıklamalı video.

Parquet sütun tabanlı, sıkıştırılmış bir tablo biçimidir; pandas/polars/DuckDB ile doğrudan
okunur. Her satır bir kutudur. Kutusu olmayan kareler tabloda satır üretmez; kare sayısı
``summary.json`` içindedir.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import supervision as sv

from flowreid.sources.base import Frame

DETECTION_COLUMNS = [
    "source_id",
    "frame_index",
    "t",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "score",
    "class_id",
]


class DetectionTable:
    def __init__(self) -> None:
        self._chunks: list[pd.DataFrame] = []

    def add(self, frame: Frame, detections: sv.Detections) -> None:
        n = len(detections)
        if n == 0:
            return
        xyxy = detections.xyxy.astype(np.float32)
        conf = (
            detections.confidence.astype(np.float32)
            if detections.confidence is not None
            else np.ones(n, dtype=np.float32)
        )
        class_id = (
            detections.class_id.astype(np.int32)
            if detections.class_id is not None
            else np.full(n, -1, dtype=np.int32)
        )
        track_id = (
            detections.tracker_id.astype(np.int64)
            if detections.tracker_id is not None
            else np.full(n, -1, dtype=np.int64)
        )
        self._chunks.append(
            pd.DataFrame(
                {
                    "source_id": frame.source_id,
                    "frame_index": np.full(n, frame.index, dtype=np.int64),
                    "t": np.full(n, frame.t, dtype=np.float64),
                    "track_id": track_id,
                    "x1": xyxy[:, 0],
                    "y1": xyxy[:, 1],
                    "x2": xyxy[:, 2],
                    "y2": xyxy[:, 3],
                    "score": conf,
                    "class_id": class_id,
                }
            )
        )

    def to_frame(self) -> pd.DataFrame:
        if not self._chunks:
            return pd.DataFrame({c: pd.Series(dtype="float64") for c in DETECTION_COLUMNS})
        return pd.concat(self._chunks, ignore_index=True)[DETECTION_COLUMNS]

    def write(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        table = pa.Table.from_pandas(self.to_frame(), preserve_index=False)
        if metadata:
            meta = dict(table.schema.metadata or {})
            meta[b"flowreid"] = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
            table = table.replace_schema_metadata(meta)
        pq.write_table(table, path)


def read_detections(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    table = pq.read_table(path)
    raw = (table.schema.metadata or {}).get(b"flowreid")
    return table.to_pandas(), (json.loads(raw) if raw else {})


class AnnotatedVideoWriter:
    """Açıklamalı videoyu, kareleri zaman damgasına göre yerleştirerek yazar.

    Sabit kare hızlı (``fps``) bir zaman çizelgesi kurulur; ``t`` anındaki kare
    ``round(t · fps)`` sırasına yazılır. İşleme kameradan yavaşsa (canlıda kare düşünce)
    son kare boşluğu dolduracak kadar tekrarlanır, hızlıysa fazlası atlanır. Böylece video
    her durumda gerçek süresinde oynar. Bağlantı kopması gibi uzun boşluklar en fazla
    ``max_gap_s`` saniye doldurulur.

    İlk kare geldiğinde boyutu öğrenip dosyayı açar (canlı kaynakta boyut önceden bilinmez).
    """

    def __init__(
        self, path: Path, fps: float, codec: str = "mp4v", max_gap_s: float = 10.0
    ) -> None:
        self.path = path
        self.fps = fps
        self.codec = codec
        self.max_gap_frames = int(max_gap_s * fps)
        self._writer: cv2.VideoWriter | None = None
        self._t0: float | None = None
        self.frames_written = 0

    def _open(self, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h))
        if not self._writer.isOpened():
            raise RuntimeError(f"Video yazıcı açılamadı: {self.path} ({self.codec})")

    def write(self, image: np.ndarray, t: float | None = None) -> None:
        if self._writer is None:
            self._open(image)
        if t is None:  # zaman bilgisi yoksa her kareyi bir kez yaz
            self._writer.write(image)
            self.frames_written += 1
            return
        if self._t0 is None:
            self._t0 = t
        target = round((t - self._t0) * self.fps)  # bu karenin zaman çizelgesindeki sırası
        if target < self.frames_written:
            return  # bu zaman dilimine zaten bir kare yazıldı
        target = min(target, self.frames_written - 1 + self.max_gap_frames)  # en fazla N kopya
        while self.frames_written <= target:
            self._writer.write(image)
            self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class TimestampedVideoWriter:
    """Kareleri kendi zaman damgalarıyla H.264 olarak yazar (değişken kare hızı).

    Kareler sabit aralıkla değil kendi ``t`` değerleriyle yazılır; videonun 0. saniyesi ilk
    karedir. H.264 tarayıcıda doğrudan oynar: arayüzdeki kayıt oynatıcı bunu kullanır.
    """

    def __init__(self, path: Path, crf: int = 23, preset: str = "veryfast") -> None:
        self.path = path
        self.crf = crf
        self.preset = preset
        self._container: Any = None
        self._stream: Any = None
        self._t0: float | None = None
        self._last_pts = -1
        self.frames_written = 0

    def _open(self, width: int, height: int) -> None:
        from fractions import Fraction

        import av

        self._container = av.open(str(self.path), mode="w")
        # bf=0: B-kare yok. Kareler sırayla kodlanır; 1 ms arayla gelen kareler sıralamayı bozmaz.
        options = {"crf": str(self.crf), "preset": self.preset, "bf": "0"}
        stream = self._container.add_stream("libx264", options=options)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        # Milisaniye zaman tabanı: zaman damgası bu hassasiyette saklanır. Kodlayıcınınki de
        # aynı olmalı; yoksa varsayılan 1/24 sn'ye yuvarlanır ve yakın kareler çakışır.
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        self._stream = stream

    def write(self, image: np.ndarray, t: float) -> None:
        import av

        h, w = image.shape[:2]
        image = image[: h - h % 2, : w - w % 2]  # yuv420p çift kenar ister
        if self._container is None:
            self._open(image.shape[1], image.shape[0])
            self._t0 = t
        pts = round((t - self._t0) * 1000)
        if pts <= self._last_pts:
            pts = self._last_pts + 1  # PTS kesin artmalı (aynı ms'ye düşen iki kare)
        self._last_pts = pts
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="bgr24")
        frame.pts = pts
        # Akışın kendi zaman tabanı değil: MP4 yazıcısı ilk paketten sonra onu 1/16000'e
        # çeviriyor ve kareler yanlış ölçekle kodlanıyordu. Kodlayıcının tabanı sabit kalır.
        frame.time_base = self._stream.codec_context.time_base
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self.frames_written += 1

    def close(self) -> None:
        if self._container is not None:
            for packet in self._stream.encode():  # kodlayıcıda bekleyen kareler
                self._container.mux(packet)
            self._container.close()
            self._container = None


class RawVideoWriter(TimestampedVideoWriter):
    """Canlı kaynağın işlenen karelerini, alındıkları zaman damgasıyla kaydeder (K-022).

    Neden: canlı denemeyi sonradan farklı ayarlarla (çözünürlük, eşik, takipçi) yeniden
    çalıştırıp sonuçları karşılaştırabilmek. Açıklamalı video bunun için uygun değil;
    üstünde kutular, yazılar var ve yeniden sıkıştırılmış.

    Dosyadan okurken ``FileSource`` aynı zamanları PTS olarak geri verir. Yalnızca hattın
    işlediği kareler yazıldığı için tekrar oynatmada hat canlıda gördüğü kare dizisinin
    aynısını görür. Görüntü döndürülmeden yazılır; sahne dosyasındaki ``rotate`` yine geçerlidir.
    Kalite yüksek tutulur (CRF 18): küçük kişiler sıkıştırmada bozulmasın.
    """

    def __init__(self, path: Path, crf: int = 18, preset: str = "veryfast") -> None:
        super().__init__(path, crf=crf, preset=preset)


def write_events(events: list, path: Path, source_id: str) -> None:
    """Kapı geçiş olayları: her satır bir geçiş (t, kare, kapı, iz kimliği, yön)."""
    df = pd.DataFrame(
        [
            {
                "source_id": source_id,
                "t": e.t,
                "frame_index": e.frame_index,
                "gate": e.gate,
                "track_id": e.track_id,
                "direction": e.direction,
            }
            for e in events
        ],
        columns=["source_id", "t", "frame_index", "gate", "track_id", "direction"],
    )
    df.to_parquet(path, index=False)


class EventLog:
    """Geçişleri oluştukları anda ``events.jsonl``'e ekler (her satır bir JSON).

    ``events.parquet`` koşu sonunda yazılır. Saatlerce açık kalan canlı oturum yarıda kesilirse
    (elektrik, çökme) o ana kadarki geçişler bu dosyada durur. ``wall_time``: geçişin işlendiği
    an (bilgisayarın saati); arayüzdeki listede bu saat görünür.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = path.open("a", encoding="utf-8")

    def write(self, event: Any, source_id: str) -> dict[str, Any]:
        row = {
            "source_id": source_id,
            "t": round(float(event.t), 3),
            "frame_index": int(event.frame_index),
            "gate": event.gate,
            "track_id": int(event.track_id),
            "direction": event.direction,
            "wall_time": datetime.now().isoformat(timespec="seconds"),
        }
        self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._file.flush()
        return row

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
