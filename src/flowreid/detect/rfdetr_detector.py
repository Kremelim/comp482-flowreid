"""RF-DETR kişi tespiti (Roboflow, Apache-2.0 — Nano/Small/Medium/Large).

RF-DETR, DETR ailesinden gerçek zamanlı bir tespit edicidir: DINOv2 tabanlı omurga
görüntüden öznitelik çıkarır, çözücüdeki sabit sayıda "sorgu" (query) her biri en fazla bir
nesneye karşılık gelecek şekilde kutu + sınıf olasılığı üretir. Eğitimde birebir eşleme
yapıldığı için çıkarımda NMS (örtüşen kutuları eleme) adımı yoktur.

Bu sarmalayıcı dört şey yapar: büyük kareleri önceden küçültür, BGR -> RGB çevirir,
güven eşiği uygular ve (isteğe bağlı) yalnızca "person" sınıfını bırakır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv

from flowreid.config import DetectorConfig, find_project_root
from flowreid.imaging import downscale
from flowreid.logs import log

# Model girdiyi zaten 384–576 piksele indiriyor. 1920 piksellik kareyi olduğu gibi vermek
# yalnızca GPU'ya taşınan veriyi ve yeniden boyutlandırma maliyetini artırır. Laptopta 1080p
# kare için ~11 ms kazandırdı, kişi sayısı değişmedi (bkz. docs/moduller/tespit.md).
downscale_for_detection = downscale


_MODEL_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda istendi ama CUDA kullanılamıyor (flowreid check ile bakın)")
    return requested


class RFDETRDetector:
    def __init__(self, cfg: DetectorConfig, root: Path | None = None) -> None:
        import rfdetr
        import torch

        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        root = root or find_project_root()
        weights_dir = (root / cfg.weights_dir).resolve()
        weights_dir.mkdir(parents=True, exist_ok=True)
        model_cls = getattr(rfdetr, _MODEL_CLASSES[cfg.model])
        weights = weights_dir / f"rf-detr-{cfg.model}.pth"
        if not weights.is_file():
            # Ağırlık dosyası yoksa resmi Roboflow deposundan bir kez indirilir (MD5 doğrulamalı).
            log.info(f"Model ağırlığı ilk kez indiriliyor: {weights.name} (yüzlerce MB, bir kez)")
        log.info(f"Model yükleniyor: rfdetr-{cfg.model} ({self.device})")
        extra = {"resolution": cfg.resolution} if cfg.resolution else {}
        self.model = model_cls(pretrain_weights=str(weights), device=self.device, **extra)
        if cfg.optimize:
            # torch.jit.trace ile derleme + GPU'da FP16 (Tensor Core). İlk açılış birkaç sn uzar.
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model.inference(compile=True, dtype=dtype)
        self.name = f"rfdetr-{cfg.model}"
        self.resolution = int(self.model.model_config.resolution)
        self.person_class_id = self._find_person_id()

    def _find_person_id(self) -> int:
        # Dikkat (v0.1'de yaşandı): COCO ön-eğitimli ağırlıkta tahminler COCO KATEGORİ
        # numarasıyla gelir (1'den başlar, 91'lik boşluklu uzay; person = 1). Oysa
        # ``model.class_names`` 0'dan başlayan 80'lik isim listesidir (person = 0). Listeyi
        # kullanmak tüm kişileri filtreler. Kendi verimizle eğitilmiş modelde isimler
        # ağırlığın içinde gelir; o durumda listedeki sıra kullanılır.
        custom_names = getattr(self.model.model, "class_names", None)
        if custom_names is None:
            from rfdetr.assets.coco_classes import COCO_CLASSES

            mapping = dict(COCO_CLASSES)
        else:
            mapping = dict(enumerate(custom_names))
        for class_id, name in mapping.items():
            if str(name).lower() == "person":
                return int(class_id)
        raise RuntimeError("Modelin sınıf listesinde 'person' bulunamadı")

    def detect(self, image_bgr: np.ndarray) -> sv.Detections:
        small, scale = downscale_for_detection(image_bgr, self.cfg.max_input_side)
        rgb = np.ascontiguousarray(small[:, :, ::-1])
        detections = self.model.predict(
            rgb, threshold=self.cfg.threshold, include_source_image=False
        )
        if self.cfg.person_only and len(detections) > 0:
            detections = detections[detections.class_id == self.person_class_id]
        if scale != 1.0 and len(detections) > 0:
            detections.xyxy = detections.xyxy / scale  # kutuları özgün kare boyutuna geri taşı
        return detections
