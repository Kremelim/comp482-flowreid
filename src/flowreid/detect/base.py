"""Tespit edici arayüzü.

Hattın geri kalanı yalnızca ``detect(image_bgr) -> sv.Detections`` sözleşmesini bilir.
Model değiştirmek (RF-DETR -> D-FINE vb.) bu dosyadaki sözleşmeyi bozmadan yapılır.

``sv.Detections`` (supervision, MIT) ortak veri tipimiz: ``xyxy`` (N,4 piksel),
``confidence`` (N,), ``class_id`` (N,). v0.2'deki takipçi de aynı tipi tüketiyor.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import supervision as sv


class Detector(Protocol):
    name: str

    def detect(self, image_bgr: np.ndarray) -> sv.Detections: ...


def empty_detections() -> sv.Detections:
    return sv.Detections(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        confidence=np.zeros((0,), dtype=np.float32),
        class_id=np.zeros((0,), dtype=int),
    )
