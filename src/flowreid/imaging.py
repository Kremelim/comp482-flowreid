"""Küçük görüntü yardımcıları."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate(image: np.ndarray, degrees: int) -> np.ndarray:
    """Görüntüyü saat yönünde 0/90/180/270 derece döndürür.

    Telefon dik tutulduğunda IP Webcam akışı sensörün yatay yönünde gelir ve kişiler yan
    yatmış görünür. COCO ile eğitilmiş tespit edici ayakta duran insan görmeye alışık; bu
    yüzden kare tespitten önce düzeltilir. 90'ın katı döndürme piksel kopyalamadır
    (enterpolasyon yok), 720p karede ~1 ms.
    """
    if degrees % 360 == 0:
        return image
    if degrees not in _ROTATE_CODES:
        raise ValueError(f"döndürme 0, 90, 180 ya da 270 olmalı (verilen: {degrees})")
    return cv2.rotate(image, _ROTATE_CODES[degrees])


def downscale(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Uzun kenarı ``max_side`` pikselden büyükse en-boy oranını koruyarak küçültür.

    (görüntü, ölçek) döndürür; küçültülmüş görüntüdeki bir koordinat / ölçek = özgün koordinat.
    ``max_side <= 0`` ya da görüntü zaten küçükse görüntünün kendisi ve 1.0 döner.
    """
    h, w = image.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return image, 1.0
    scale = max_side / max(h, w)
    size = (round(w * scale), round(h * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def load_reference(scene_path: str | Path, reference_image: str | None) -> np.ndarray | None:
    """Sahnenin referans karesini okur (yol sahne dosyasına göre göreli); yoksa None."""
    if not reference_image:
        return None
    path = Path(scene_path).parent / reference_image
    image = cv2.imread(str(path))
    return image  # dosya silinmişse None: kayma kontrolü yapılmaz
