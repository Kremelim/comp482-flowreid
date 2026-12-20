"""Görüntü dizisi kaynağı (MOT biçimi: ``seqinfo.ini`` + ``img1/000001.jpg …``).

Not: Burada zaman ``(kare_no − 1) / frameRate`` ile hesaplanıyor. Bu, CLAUDE.md'deki
"asla i/fps" kuralının bilinçli istisnası: görüntü dizilerinde PTS yoktur; veri seti kareleri
sabit hızda tanımlar ve hızı ``seqinfo.ini`` içinde verir.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2

from flowreid.datasets.mot17 import read_sequence
from flowreid.sources.base import Frame, FrameSource


class ImageSequenceSource(FrameSource):
    is_live = False

    def __init__(
        self, seq_dir: str | Path, source_id: str | None = None, max_frames: int | None = None
    ) -> None:
        super().__init__()
        self.seq = read_sequence(seq_dir)
        self.source_id = source_id or self.seq.name
        self.max_frames = max_frames

    @property
    def fps_hint(self) -> float | None:
        return self.seq.fps

    @property
    def size(self) -> tuple[int, int]:
        return (self.seq.width, self.seq.height)

    def __iter__(self) -> Iterator[Frame]:
        n = self.seq.length if self.max_frames is None else min(self.seq.length, self.max_frames)
        for frame_no in range(1, n + 1):
            image = cv2.imread(str(self.seq.image_path(frame_no)))
            if image is None:
                raise FileNotFoundError(f"Kare okunamadı: {self.seq.image_path(frame_no)}")
            self.stats.frames_produced += 1
            yield Frame(image, (frame_no - 1) / self.seq.fps, frame_no - 1, self.source_id)
