"""MOT17 üzerinde uçtan uca ölçüm.

Akış:
1. ``cache_detections``: her dizide tespit edici bir kez çalışır (GPU), düşük eşikle (0,05)
   bütün kutular Parquet'e yazılır.
2. ``detection_pr``: önbellekten kesinlik/duyarlılık eğrisi → tespit eşiği seçimi.
3. ``run_tracker`` + ``evaluate_tracking``: takipçi önbellekteki tespitlerle (GPU'suz,
   saniyeler içinde) çalışır; sonuç MOT biçiminde yazılıp HOTA/IDF1/MOTA hesaplanır.
4. Sayım: ``evaluation.counting`` GT izleriyle tahmin izlerinin kapı geçişlerini karşılaştırır.

Önbellek sayesinde onlarca takipçi ayarı dakikalar içinde denenebilir.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import supervision as sv

from flowreid.config import TrackerConfig
from flowreid.datasets.mot17 import MotSequence, load_gt, split_gt
from flowreid.evaluation.detection import PRCurve, label_frame, pr_curve
from flowreid.sources.image_sequence import ImageSequenceSource
from flowreid.track import build_tracker

CACHE_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "score"]


def cache_detections(seq: MotSequence, detector: Any, out_path: Path) -> dict[str, float]:
    rows: list[np.ndarray] = []
    times: list[float] = []
    for frame in ImageSequenceSource(seq.root):
        start = time.perf_counter()
        dets = detector.detect(frame.image)
        times.append((time.perf_counter() - start) * 1000)
        if len(dets):
            block = np.column_stack(
                [np.full(len(dets), frame.index + 1), dets.xyxy, dets.confidence]
            )
            rows.append(block)
    data = np.concatenate(rows) if rows else np.zeros((0, 6))
    df = pd.DataFrame(data, columns=CACHE_COLUMNS).astype({"frame": int})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return {"frames": seq.length, "boxes": len(df), "detect_ms_p50": float(np.median(times))}


def load_cache(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    df = pd.read_parquet(path)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for frame, g in df.groupby("frame"):
        out[int(frame)] = (
            g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
            g["score"].to_numpy(np.float32),
        )
    return out


def _gt_boxes(df: pd.DataFrame) -> dict[int, np.ndarray]:
    xyxy = df[["x", "y", "w", "h"]].to_numpy(np.float64)
    xyxy[:, 2] += xyxy[:, 0]
    xyxy[:, 3] += xyxy[:, 1]
    frames = df["frame"].to_numpy()
    return {int(f): xyxy[frames == f] for f in np.unique(frames)}


def detection_pr(
    seqs: list[MotSequence], cache_dir: Path, thresholds: np.ndarray
) -> tuple[PRCurve, dict[str, PRCurve]]:
    all_scores, all_labels, total_gt = [], [], 0
    per_seq: dict[str, PRCurve] = {}
    empty = np.zeros((0, 4))
    for seq in seqs:
        cache = load_cache(cache_dir / f"{seq.name}.parquet")
        peds, ignore = split_gt(load_gt(seq))
        gt_by_frame, ign_by_frame = _gt_boxes(peds), _gt_boxes(ignore)
        scores, labels = [], []
        for f in range(1, seq.length + 1):
            xyxy, sc = cache.get(f, (empty, np.zeros(0)))
            lab = label_frame(xyxy, sc, gt_by_frame.get(f, empty), ign_by_frame.get(f, empty))
            scores.append(sc)
            labels.append(lab)
        s, lab = np.concatenate(scores), np.concatenate(labels)
        per_seq[seq.name] = pr_curve(s, lab, len(peds), thresholds)
        all_scores.append(s)
        all_labels.append(lab)
        total_gt += len(peds)
    overall = pr_curve(np.concatenate(all_scores), np.concatenate(all_labels), total_gt, thresholds)
    return overall, per_seq


def run_tracker(seq: MotSequence, cache_path: Path, cfg: TrackerConfig) -> pd.DataFrame:
    """Önbellekteki tespitlerle takipçiyi çalıştırır; (frame, id, x1, y1, x2, y2, score) tablosu."""
    tracker = build_tracker(cfg, seq.fps)
    cache = load_cache(cache_path)
    needs_frames = cfg.kind == "botsort" and cfg.cmc
    rows = []
    empty = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    for f in range(1, seq.length + 1):
        xyxy, sc = cache.get(f, empty)
        keep = sc >= cfg.input_threshold
        dets = sv.Detections(
            xyxy=xyxy[keep], confidence=sc[keep], class_id=np.zeros(int(keep.sum()), dtype=int)
        )
        image = None
        if needs_frames:
            import cv2

            image = cv2.imread(str(seq.image_path(f)))
        out = tracker.update(dets, frame=image, timestamp=(f - 1) / seq.fps)
        if len(out) and out.tracker_id is not None:
            ok = out.tracker_id >= 0
            for (x1, y1, x2, y2), tid, s in zip(
                out.xyxy[ok], out.tracker_id[ok], out.confidence[ok], strict=True
            ):
                rows.append((f, int(tid), x1, y1, x2, y2, float(s)))
    return pd.DataFrame(rows, columns=["frame", "id", "x1", "y1", "x2", "y2", "score"])


def write_mot(tracks: pd.DataFrame, path: Path) -> None:
    """MOTChallenge biçimi: kare, kimlik, x, y, w, h, skor, -1, -1, -1."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in tracks.itertuples(index=False):
            w, h = r.x2 - r.x1, r.y2 - r.y1
            fh.write(
                f"{r.frame},{r.id},{r.x1:.2f},{r.y1:.2f},{w:.2f},{h:.2f},{r.score:.4f},-1,-1,-1\n"
            )


def evaluate_tracking(gt_root: Path, tracker_dir: Path) -> pd.DataFrame:
    """Bütün dizilerde HOTA, DetA, AssA, IDF1, MOTA, kimlik değişimi (IDSW) tablosu."""
    from trackers.eval import evaluate_mot_sequences

    result = evaluate_mot_sequences(
        gt_dir=gt_root, tracker_dir=tracker_dir, metrics=["CLEAR", "HOTA", "Identity"]
    )
    rows = []
    items = list(result.sequences.items()) + [("COMBINED", result.aggregate)]
    for name, r in items:
        rows.append(
            {
                "sequence": name,
                "HOTA": 100 * r.HOTA.HOTA,
                "DetA": 100 * r.HOTA.DetA,
                "AssA": 100 * r.HOTA.AssA,
                "IDF1": 100 * r.Identity.IDF1,
                "MOTA": 100 * r.CLEAR.MOTA,
                "IDSW": int(r.CLEAR.IDSW),
            }
        )
    return pd.DataFrame(rows)
