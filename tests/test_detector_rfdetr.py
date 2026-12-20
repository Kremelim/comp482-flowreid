"""Gerçek RF-DETR modeliyle testler. GPU/ağırlık gerektirdiği için varsayılan koşuda atlanır:
uv run pytest -m gpu
"""

from __future__ import annotations

import numpy as np
import pytest

from flowreid.config import DetectorConfig, find_project_root

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def nano():
    from flowreid.detect.rfdetr_detector import RFDETRDetector

    return RFDETRDetector(DetectorConfig(model="nano", device="auto"))


def test_blank_image_has_no_person(nano) -> None:
    assert nano.resolution == 384
    assert len(nano.detect(np.zeros((480, 640, 3), dtype=np.uint8))) == 0


def test_crowd_image_has_people(nano) -> None:
    """Sınıf eşlemesi bozulursa (v0.1'deki COCO numarası hatası) burada 0 kişi çıkar."""
    import cv2

    from flowreid.samples import download_sample_image

    image = cv2.imread(str(download_sample_image(find_project_root() / "data" / "samples")))
    detections = nano.detect(image)
    assert len(detections) >= 5
    assert set(detections.class_id.tolist()) == {nano.person_class_id}
