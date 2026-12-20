from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flowreid.analytics import CrossingEvent
from flowreid.config import GateConfig, SceneConfig
from flowreid.evaluation.counting import events_from_tracks, match_events
from flowreid.evaluation.detection import FP, IGNORED, TP, iou_matrix, label_frame, pr_curve


def test_iou_matrix() -> None:
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])


def test_label_frame_tp_fp_ignored_and_no_double_match() -> None:
    gt = np.array([[0, 0, 10, 20]], float)
    ignore = np.array([[50, 0, 60, 20]], float)
    dets = np.array([[0, 0, 10, 20], [1, 0, 11, 20], [50, 0, 60, 20], [100, 100, 110, 120]], float)
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    labels = label_frame(dets, scores, gt, ignore)
    # 2. kutu aynı kişiye ikinci kez çizildi -> FP; 3. kutu yok sayılacak bölgede -> sayılmaz
    assert labels.tolist() == [TP, FP, IGNORED, FP]


def test_pr_curve_numbers() -> None:
    scores = np.array([0.9, 0.8, 0.6, 0.3])
    labels = np.array([TP, FP, TP, TP])
    c = pr_curve(scores, labels, n_gt=4, thresholds=np.array([0.5, 0.25]))
    # eşik 0,5: 3 tespit (2 TP, 1 FP) -> K = 2/3, D = 2/4
    assert c.precision[0] == pytest.approx(2 / 3)
    assert c.recall[0] == pytest.approx(0.5)
    assert c.recall[1] == pytest.approx(0.75)
    assert c.best_f1()[0] == 0.25


def _ev(t: float, d: str = "in") -> CrossingEvent:
    return CrossingEvent(t, int(t * 10), "kapi", 1, d)


def test_match_events_counts_and_tolerance() -> None:
    gt = [_ev(1.0), _ev(5.0), _ev(9.0, "out")]
    pred = [_ev(1.4), _ev(7.5), _ev(9.2, "out"), _ev(9.3, "out")]
    df = match_events(pred, gt, tol_s=1.0).set_index("direction")
    assert df.loc["in", "tp"] == 1 and df.loc["in", "fn"] == 1 and df.loc["in", "fp"] == 1
    assert df.loc["out", "tp"] == 1 and df.loc["out", "fp"] == 1  # çift sayım
    assert df.loc["out", "count_error"] == 1


def test_events_from_tracks_on_synthetic_walk() -> None:
    scene = SceneConfig(
        gates=[GateConfig(name="kapi", p1=(100, 0), p2=(100, 200), in_point=(200, 100))],
        band_px=5,
        debounce_s=0,
    )
    xs = np.arange(40, 170, 10)
    tracks = pd.DataFrame(
        {
            "frame": np.arange(1, len(xs) + 1),
            "id": 3,
            "x1": xs - 10,
            "y1": 50.0,
            "x2": xs + 10,
            "y2": 100.0,
        }
    )
    events = events_from_tracks(tracks, scene, fps=10)
    assert [(e.direction, e.track_id) for e in events] == [("in", 3)]


def test_image_sequence_source(tmp_path: Path) -> None:
    import cv2

    from flowreid.sources import ImageSequenceSource, open_source

    seq = tmp_path / "SEQ-01"
    (seq / "img1").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=SEQ-01\nimDir=img1\nframeRate=10\nseqLength=3\n"
        "imWidth=32\nimHeight=24\nimExt=.jpg\n",
        encoding="utf-8",
    )
    for i in range(1, 4):
        cv2.imwrite(str(seq / "img1" / f"{i:06d}.jpg"), np.full((24, 32, 3), i * 50, np.uint8))
    src = open_source(str(seq))
    assert isinstance(src, ImageSequenceSource)
    frames = list(src)
    assert [f.index for f in frames] == [0, 1, 2]
    assert [f.t for f in frames] == pytest.approx([0.0, 0.1, 0.2])
    assert frames[0].image.shape == (24, 32, 3)
