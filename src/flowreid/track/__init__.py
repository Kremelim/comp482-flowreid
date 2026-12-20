"""Tek kamera takibi: kare kare tespitleri kalıcı kimliklere (``tracker_id``) bağlar.

Kütüphane: roboflow/trackers (Apache-2.0). Takipçinin içinde her iz için bir Kalman filtresi
var: izin bir sonraki karede nerede olacağını tahmin eder; tahmin edilen kutular ile yeni
tespitler arasında IoU (örtüşme oranı) hesaplanır ve Macar algoritmasıyla eşlenir.

ByteTrack'in farkı iki turlu eşleştirmedir:
1. tur: yüksek skorlu (>= ``high_conf_threshold``) tespitler izlerle eşlenir.
2. tur: eşleşmeyen izler, düşük skorlu tespitlerle (kapanma altındaki kişiler genelde düşük
   skor alır) bir kez daha eşlenir. Böylece kısa kapanmalarda iz kopmaz.
"""

from __future__ import annotations

from typing import Any

from flowreid.config import TrackerConfig


def build_tracker(cfg: TrackerConfig, fps: float) -> Any:
    """Ayarlara göre bir takipçi kurar. ``kind == "none"`` ise None döner."""
    if cfg.kind == "none":
        return None
    import trackers

    lost_frames = max(1, round(cfg.lost_buffer_s * fps))
    common = {
        "lost_track_buffer": lost_frames,
        "frame_rate": fps,
        "minimum_consecutive_frames": cfg.min_consecutive_frames,
        "high_conf_det_threshold": cfg.high_conf_threshold,
    }
    if cfg.kind == "bytetrack":
        return trackers.ByteTrackTracker(
            **common,
            track_activation_threshold=cfg.activation_threshold,
            minimum_iou_threshold=cfg.min_iou,
        )
    if cfg.kind == "ocsort":
        return trackers.OCSORTTracker(**common, minimum_iou_threshold=cfg.min_iou)
    if cfg.kind == "botsort":
        return trackers.BoTSORTTracker(
            **common,
            track_activation_threshold=cfg.activation_threshold,
            minimum_iou_threshold_first_assoc=cfg.min_iou,
            enable_cmc=cfg.cmc,
        )
    raise ValueError(f"Bilinmeyen takipçi: {cfg.kind}")
