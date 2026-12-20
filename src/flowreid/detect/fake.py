"""Testler için model gerektirmeyen tespit edici.

GPU ya da ağırlık indirmeden hattın geri kalanını (kaynak, çıktı, ölçüm) sınamayı sağlar.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import supervision as sv

from flowreid.detect.base import empty_detections

BoxFn = Callable[[np.ndarray], list[tuple[float, float, float, float, float]]]


class FakeDetector:
    name = "fake"

    def __init__(self, box_fn: BoxFn | None = None, person_class_id: int = 1) -> None:
        self.box_fn = box_fn or (lambda img: [])
        self.person_class_id = person_class_id

    def detect(self, image_bgr: np.ndarray) -> sv.Detections:
        boxes = self.box_fn(image_bgr)
        if not boxes:
            return empty_detections()
        arr = np.asarray(boxes, dtype=np.float32)
        return sv.Detections(
            xyxy=arr[:, :4],
            confidence=arr[:, 4],
            class_id=np.full(len(arr), self.person_class_id, dtype=int),
        )


def bright_blob_detector(threshold: int = 200) -> FakeDetector:
    """Görüntüdeki parlak bölgenin sınırlayıcı kutusunu 'kişi' sayar (sentetik videolar için)."""

    def box_fn(img: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        mask = img.max(axis=2) >= threshold
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return []
        return [(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1), 0.99)]

    return FakeDetector(box_fn)
