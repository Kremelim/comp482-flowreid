"""Sayım ölçümü: tahmin edilen kapı geçişlerini doğru cevaplı (GT) geçişlerle karşılaştırma.

GT geçişleri, GT izlerinin (veri setindeki doğru kimlikli kutular) aynı kapı mantığından
geçirilmesiyle üretilir. Böylece ölçülen fark tamamen tespit + takip hatasından gelir; kapı
mantığının kendisi ayrıca birim testlerle sınanır.

Olay eşleştirme: aynı kapı ve aynı yöndeki bir tahmin ile bir GT geçişi, zaman farkı
``tol_s`` saniyeyi geçmiyorsa eşleşir (her olay en fazla bir kez, en yakın zamanla).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from flowreid.analytics import CrossingEvent, SceneCounter
from flowreid.config import SceneConfig


def events_from_tracks(tracks: pd.DataFrame, scene: SceneConfig, fps: float) -> list[CrossingEvent]:
    """``tracks``: frame (1'den), id, x1, y1, x2, y2 sütunlu iz tablosu."""
    counter = SceneCounter(scene)
    for frame, group in tracks.sort_values("frame").groupby("frame", sort=True):
        xyxy = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        counter.update(group["id"].to_numpy(), xyxy, (int(frame) - 1) / fps, int(frame) - 1)
    return counter.events


def match_events(
    pred: Iterable[CrossingEvent], gt: Iterable[CrossingEvent], tol_s: float = 1.0
) -> pd.DataFrame:
    """Kapı ve yön başına TP/FP/FN, kesinlik, duyarlılık ve sayım hatası tablosu."""
    pred, gt = list(pred), list(gt)
    keys = sorted({(e.gate, e.direction) for e in pred + gt})
    rows = []
    for gate, direction in keys:
        p = sorted(e.t for e in pred if e.gate == gate and e.direction == direction)
        g = sorted(e.t for e in gt if e.gate == gate and e.direction == direction)
        used = [False] * len(g)
        tp = 0
        for t in p:
            best, best_dt = -1, tol_s
            for j, tg in enumerate(g):
                if not used[j] and abs(tg - t) <= best_dt:
                    best, best_dt = j, abs(tg - t)
            if best >= 0:
                used[best] = True
                tp += 1
        fp, fn = len(p) - tp, len(g) - tp
        rows.append(
            {
                "gate": gate,
                "direction": direction,
                "gt_count": len(g),
                "pred_count": len(p),
                "count_error": len(p) - len(g),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / len(p) if p else 1.0,
                "recall": tp / len(g) if g else 1.0,
            }
        )
    return pd.DataFrame(rows)
