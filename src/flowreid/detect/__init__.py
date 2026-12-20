from flowreid.detect.base import Detector, empty_detections
from flowreid.detect.fake import FakeDetector, bright_blob_detector

__all__ = ["Detector", "FakeDetector", "bright_blob_detector", "empty_detections", "build_detector"]


def build_detector(cfg):  # noqa: ANN001, ANN201 - torch/rfdetr'yi ancak gerektiğinde içe aktar
    from flowreid.detect.rfdetr_detector import RFDETRDetector

    return RFDETRDetector(cfg)
