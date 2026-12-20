"""``flowreid mot17 …`` komutları. Sonuçlar ``runs/mot17/`` altına CSV olarak da yazılır."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from flowreid.config import DetectorConfig, RunConfig, find_project_root, load_config, load_scene
from flowreid.datasets.mot17 import STATIC_SEQUENCES, list_sequences, load_gt, split_gt
from flowreid.evaluation import mot17_runner as runner
from flowreid.evaluation.counting import events_from_tracks, match_events

CACHE_THRESHOLD = 0.05  # önbelleğe her şey girsin; eşikler sonradan uygulanır
PR_THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def cache_dir(root: Path, det: DetectorConfig) -> Path:
    precision = "fp16" if det.optimize else "fp32"
    res = f"_r{det.resolution}" if det.resolution else ""  # varsayılan çözünürlükte ek yok
    return root / "runs/mot17/cache" / f"{det.model}{res}_t005_s{det.max_input_side}_{precision}"


def _config(args: argparse.Namespace, root: Path) -> RunConfig:
    over: dict = {"detector": {"model": args.model}}
    if getattr(args, "resolution", None):
        over["detector"]["resolution"] = args.resolution
    trk: dict = {}
    for arg, key in [
        ("tracker", "kind"),
        ("high_conf", "high_conf_threshold"),
        ("activation", "activation_threshold"),
        ("input_threshold", "input_threshold"),
        ("lost_buffer", "lost_buffer_s"),
    ]:
        value = getattr(args, arg, None)
        if value is not None:
            trk[key] = value
    if trk:
        over["tracker"] = trk
    return load_config(args.machine, over, root=root)


def _print(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(df.round(3).to_string(index=False))
    print(f"\nKaydedildi: {path}")


def _model_tag(det: DetectorConfig) -> str:
    # Çözünürlük dosya adına girmezse 768 px ölçümü 512 px sonuçlarının üzerine yazar.
    return f"{det.model}-r{det.resolution}" if det.resolution else det.model


def _tracker_tag(cfg: RunConfig, tag: str) -> str:
    t = cfg.tracker
    base = (
        f"{_model_tag(cfg.detector)}_{t.kind}_in{t.input_threshold}_hc{t.high_conf_threshold}"
        f"_act{t.activation_threshold}_lb{t.lost_buffer_s}"
    )
    return f"{base}_{tag}" if tag else base


def main(args: argparse.Namespace) -> int:
    root = find_project_root()
    data_root = (root / args.root).resolve()
    cfg = _config(args, root)
    cdir = cache_dir(root, cfg.detector)

    if args.mot17_cmd == "cache":
        from flowreid.detect.rfdetr_detector import RFDETRDetector

        det_cfg = cfg.detector.model_copy(update={"threshold": CACHE_THRESHOLD})
        detector = RFDETRDetector(det_cfg, root=root)
        for seq in list_sequences(data_root):
            info = runner.cache_detections(seq, detector, cdir / f"{seq.name}.parquet")
            print(
                f"{seq.name}: {info['frames']} kare, {info['boxes']} kutu, "
                f"tespit p50 {info['detect_ms_p50']:.1f} ms"
            )
        print(f"Önbellek: {cdir}")
        return 0

    if not cdir.is_dir():
        print(f"Önce önbellek gerekli: uv run flowreid mot17 cache --model {cfg.detector.model}")
        return 1
    seqs = list_sequences(data_root)

    if args.mot17_cmd == "det-pr":
        overall, per_seq = runner.detection_pr(seqs, cdir, PR_THRESHOLDS)
        df = pd.DataFrame(
            {
                "threshold": overall.thresholds,
                "precision": overall.precision,
                "recall": overall.recall,
                "f1": overall.f1,
            }
        )
        _print(df, root / f"runs/mot17/det_pr_{_model_tag(cfg.detector)}.csv")
        thr, p, r, f1 = overall.best_f1()
        print(
            f"\nEn iyi F1: eşik {thr:.2f} -> kesinlik {p:.3f}, duyarlılık {r:.3f}, F1 {f1:.3f} | "
            f"AP {overall.ap:.3f} ({overall.n_gt} GT kutusu)"
        )
        for name, c in per_seq.items():
            t, p, r, f = c.best_f1()
            print(f"  {name}: AP {c.ap:.3f}, en iyi F1 {f:.3f} @ {t:.2f}")
        return 0

    tag = _tracker_tag(cfg, args.tag)
    out_dir = root / "runs/mot17/track" / tag
    if args.mot17_cmd == "track":
        for seq in seqs:
            tracks = runner.run_tracker(seq, cdir / f"{seq.name}.parquet", cfg.tracker)
            runner.write_mot(tracks, out_dir / f"{seq.name}.txt")
        _print(runner.evaluate_tracking(data_root, out_dir), out_dir / "metrics.csv")
        return 0

    if args.mot17_cmd == "count":
        rows = []
        for seq in [s for s in seqs if s.name in STATIC_SEQUENCES]:
            scene = load_scene(root / f"configs/scenes/{seq.name.lower()}.yaml")
            peds, _ = split_gt(load_gt(seq))
            gt_tracks = peds.assign(x1=peds.x, y1=peds.y, x2=peds.x + peds.w, y2=peds.y + peds.h)
            # GT kutuları elle çizildi, sıçramaz; doğru cevap filtresiz üretilir.
            gt_scene = scene.model_copy(update={"size_jump_ratio": None})
            gt_events = events_from_tracks(gt_tracks, gt_scene, seq.fps)
            if getattr(args, "size_jump", None) is not None:
                ratio = args.size_jump if args.size_jump > 1 else None  # 0 = kapalı
                scene = scene.model_copy(update={"size_jump_ratio": ratio})
            pred_tracks = runner.run_tracker(seq, cdir / f"{seq.name}.parquet", cfg.tracker)
            pred_events = events_from_tracks(pred_tracks, scene, seq.fps)
            table = match_events(pred_events, gt_events, tol_s=1.0)
            rows.append(table.assign(sequence=seq.name))
        df = pd.concat(rows, ignore_index=True)
        cols = [
            "sequence",
            "gate",
            "direction",
            "gt_count",
            "pred_count",
            "count_error",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
        ]
        df = df[cols]
        total = df[["gt_count", "pred_count", "tp", "fp", "fn"]].sum()
        _print(df, out_dir / "counting.csv")
        print(
            f"\nTOPLAM: GT {total.gt_count} geçiş, tahmin {total.pred_count} | "
            f"kesinlik {total.tp / max(total.pred_count, 1):.3f}, "
            f"duyarlılık {total.tp / max(total.gt_count, 1):.3f} | "
            f"mutlak sayım hatası {abs(df.count_error).sum()} "
            f"(%{100 * abs(df.count_error).sum() / max(total.gt_count, 1):.1f})"
        )
        return 0
    raise ValueError(args.mot17_cmd)
