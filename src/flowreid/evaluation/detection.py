"""Tespit ölçümü: kesinlik (precision), duyarlılık (recall) ve eşik seçimi.

Her karede tespitler skora göre sıralanır ve IoU ≥ 0,5 olan, henüz eşlenmemiş en iyi GT
kutusuna bağlanır (Pascal VOC usulü):
- GT ile eşleşen tespit → doğru pozitif (TP)
- "yok sayılacak" bir kutuyla (duran kişi, yansıma …) örtüşen tespit → sayılmaz
- hiçbiriyle eşleşmeyen tespit → yanlış pozitif (FP)
- eşleşmeyen GT kişisi → kaçırılan (FN)

    kesinlik  = TP / (TP + FP)   "bulduğumuz kişilerin ne kadarı gerçekten kişi?"
    duyarlılık = TP / (TP + FN)  "gerçek kişilerin ne kadarını bulduk?"
    F1 = 2·K·D / (K + D)         ikisinin dengesi

Skorlar bir kez toplanır; her eşik için yeniden çalıştırmak gerekmez, çünkü eşiği yükseltmek
yalnızca listenin altından tespit atmak demektir.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TP, FP, IGNORED = 1, 0, -1


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xyxy kutular arası IoU, şekil (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def label_frame(
    det_xyxy: np.ndarray,
    det_scores: np.ndarray,
    gt_xyxy: np.ndarray,
    ignore_xyxy: np.ndarray,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Bir karedeki her tespite TP / FP / IGNORED etiketi verir (girdi sırasıyla)."""
    labels = np.full(len(det_xyxy), FP, dtype=np.int8)
    if len(det_xyxy) == 0:
        return labels
    order = np.argsort(-det_scores, kind="stable")
    ious = iou_matrix(det_xyxy, gt_xyxy)
    taken = np.zeros(len(gt_xyxy), dtype=bool)
    for i in order:
        if len(gt_xyxy):
            cand = np.where(~taken, ious[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_threshold:
                taken[j] = True
                labels[i] = TP
                continue
        if len(ignore_xyxy) and iou_matrix(det_xyxy[i : i + 1], ignore_xyxy).max() >= iou_threshold:
            labels[i] = IGNORED
    return labels


@dataclass
class PRCurve:
    thresholds: np.ndarray
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    ap: float  # ortalama kesinlik (eğrinin altındaki alan)
    n_gt: int

    def best_f1(self) -> tuple[float, float, float, float]:
        """(eşik, kesinlik, duyarlılık, F1): F1'i en yüksek yapan eşik."""
        i = int(np.argmax(self.f1))
        return (
            float(self.thresholds[i]),
            float(self.precision[i]),
            float(self.recall[i]),
            float(self.f1[i]),
        )


def pr_curve(scores: np.ndarray, labels: np.ndarray, n_gt: int, thresholds: np.ndarray) -> PRCurve:
    keep = labels != IGNORED
    scores, labels = scores[keep], labels[keep]
    order = np.argsort(-scores, kind="stable")
    s, is_tp = scores[order], (labels[order] == TP)
    cum_tp, cum_fp = np.cumsum(is_tp), np.cumsum(~is_tp)
    # Her eşik için: skoru eşiğe eşit ya da büyük olan tespit sayısı
    k = np.searchsorted(-s, -thresholds, side="right")
    tp = np.where(k > 0, cum_tp[np.maximum(k - 1, 0)], 0)
    fp = np.where(k > 0, cum_fp[np.maximum(k - 1, 0)], 0)
    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    recall = tp / max(n_gt, 1)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall + 1e-12), 0)
    # AP: tüm noktalardan, kesinliği sağdan sola monotonlaştırarak (VOC 2010+)
    rec_all = cum_tp / max(n_gt, 1)
    prec_all = cum_tp / np.maximum(cum_tp + cum_fp, 1)
    prec_env = np.maximum.accumulate(prec_all[::-1])[::-1] if len(prec_all) else prec_all
    ap = float(np.sum(np.diff(np.concatenate([[0.0], rec_all])) * prec_env)) if len(s) else 0.0
    return PRCurve(thresholds, precision, recall, f1, ap, n_gt)
