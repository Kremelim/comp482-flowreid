"""Komut satırı: ``uv run flowreid <komut>`` ya da ``.venv\\Scripts\\flowreid <komut>``.

Komutlar:
    check      ortamı, GPU'yu ve (isteğe bağlı) bir videoyu / modeli sınar
    samples    geliştirme için örnek videoları data/samples/ altına indirir
    ui         tarayıcı arayüzü: kameralar, canlı sayım, sahne çizimi, gecikme testi
    run        tespit + takip + (sahne verilirse) kapı sayımı; çıktılar runs/ altına
    detect     yalnızca tespit (takipsiz); v0.1 davranışı
    gate-pick  bir videonun karesine fareyle kapı çizip sahne dosyası (YAML) yazar
    mot17      MOT17 ölçümleri: cache, det-pr, track, count
    golden     altın klip ekler (add) ya da tüm altın klipleri yeniden ölçer (check)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from flowreid import __version__
from flowreid.config import config_hash, find_project_root, load_config
from flowreid.env_check import collect_env, format_env
from flowreid.logs import setup_logging
from flowreid.profiling import format_stage_table


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def _detector_overrides(args: argparse.Namespace) -> dict[str, Any]:
    det: dict[str, Any] = {}
    for key in ("model", "threshold", "device", "resolution"):
        value = getattr(args, key, None)
        if value is not None:
            det[key] = value
    if getattr(args, "optimize", False):
        det["optimize"] = True
    return {"detector": det} if det else {}


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.machine, _detector_overrides(args))
    env = collect_env()
    print(f"flowreid {__version__}  |  makine profili: {cfg.machine}  |  config {config_hash(cfg)}")
    print(format_env(env))
    ok = True
    if cfg.detector.device != "cpu" and not env.get("cuda_available"):
        print("UYARI: CUDA görünmüyor. NVIDIA sürücüsünü kontrol et ya da --machine cpu kullan.")
        ok = False
    if args.sample:
        from flowreid.sources import FileSource

        src = FileSource(args.sample, max_frames=30)
        stamps = [f.t for f in src]
        print(
            f"Video      : {args.sample} | {src.size} | nominal {src.fps_hint} FPS | "
            f"ilk 30 kare okundu, t = {stamps[0]:.3f} … {stamps[-1]:.3f} sn"
        )
        if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
            print("HATA: zaman damgaları monoton artmıyor")
            ok = False
        from flowreid.sources.timing import timing_report

        r = timing_report(args.sample)
        idx = f"{r.duration_index_s:.2f}" if r.duration_index_s is not None else "?"
        print(
            f"Zamanlama  : {r.frames} kare | PTS'ye göre {r.duration_pts_s:.2f} sn, "
            f"kare_no/fps'ye göre {idx} sn | kare aralığı min/medyan/maks "
            f"{r.dt_min_ms:.1f}/{r.dt_median_ms:.1f}/{r.dt_max_ms:.1f} ms"
        )
        print(
            f"             i/fps varsayımının en büyük hatası {r.max_drift_s:.3f} sn | "
            f"değişken kare hızı (VFR): {'EVET' if r.is_vfr else 'hayır'}"
        )
    if args.detector:
        import cv2

        from flowreid.detect import build_detector
        from flowreid.samples import download_sample_image

        start = time.perf_counter()
        det = build_detector(cfg.detector)
        load_s = time.perf_counter() - start
        image = cv2.imread(str(download_sample_image(find_project_root() / "data" / "samples")))
        det.detect(image)  # ısınma
        start = time.perf_counter()
        persons = len(det.detect(image))
        infer_ms = 1000 * (time.perf_counter() - start)
        print(
            f"Model      : {det.name} ({det.device}, {det.resolution}px) yüklendi {load_s:.1f} sn, "
            f"örnek fotoğrafta {persons} kişi, çıkarım {infer_ms:.0f} ms"
        )
        if persons == 0:
            print("HATA: örnek kalabalık fotoğrafında hiç kişi bulunamadı (sınıf eşlemesi?)")
            ok = False
    print("SONUÇ      : " + ("tamam" if ok else "sorun var (yukarıya bak)"))
    return 0 if ok else 1


def cmd_samples(args: argparse.Namespace) -> int:
    from flowreid.samples import download_samples

    target = find_project_root() / "data" / "samples"
    for path in download_samples(args.names, target):
        print(f"hazır: {path}")
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    args.tracker = "none"
    args.scene = None
    return cmd_run(args)


def cmd_run(args: argparse.Namespace) -> int:
    overrides = _detector_overrides(args)
    if getattr(args, "tracker", None):
        overrides.setdefault("tracker", {})["kind"] = args.tracker
    if args.realtime:
        overrides.setdefault("source", {})["realtime"] = True
    if args.no_video:
        overrides.setdefault("output", {})["save_video"] = False
    if args.save_raw:
        overrides.setdefault("output", {})["save_raw"] = True
    cfg = load_config(args.machine, overrides)

    from flowreid.config import load_scene
    from flowreid.imaging import load_reference
    from flowreid.pipeline import resolve_rotation, run_pipeline

    scene = load_scene(args.scene) if getattr(args, "scene", None) else None
    try:
        rotation = resolve_rotation(scene, args.rotate)
    except ValueError as exc:
        print(f"HATA: {exc}")
        return 2
    reference = load_reference(args.scene, scene.reference_image) if scene else None
    shift_state = {"alarm": False}

    def show(p: dict[str, Any]) -> None:
        shift = p.get("shift")
        if shift is not None and shift["alarm"] != shift_state["alarm"]:
            shift_state["alarm"] = shift["alarm"]
            if shift["alarm"]:
                print(
                    f"UYARI   : kamera ~{shift['px']:.0f} px kaydı; kapı çizgisi zemine göre "
                    "yer değiştirdi. Telefonu sabitle, gerekirse kapıyı yeniden çiz.",
                    flush=True,
                )
            else:
                print("Bilgi   : kamera referans konumuna döndü.", flush=True)
            if p["event"] == "tick" and p["frames"] > 1:
                return
        if p["event"] == "start":
            stop = "pencerede q ya da" if args.display else ""
            print(
                f"Başladı : {p['source_id']} ({'canlı' if p['is_live'] else 'dosya'}) "
                f"| durdurmak için {stop} Ctrl+C".replace("  ", " "),
                flush=True,
            )
            if args.display:
                print(
                    "Görüntü : pencere açıldı (en önde). Görmüyorsan görev çubuğuna bak.",
                    flush=True,
                )
            return
        dropped = f" | düşen {p['dropped']}" if p["dropped"] else ""
        print(
            f"  [{p['wall_s']:6.1f} sn] kare {p['frames']:>6} | {p['fps']:5.1f} FPS "
            f"| bu karede {p['persons']} kişi{dropped}",
            flush=True,
        )

    result = run_pipeline(
        args.source,
        cfg,
        max_frames=args.max_frames,
        duration_s=args.duration,
        display=args.display,
        run_name=args.name,
        progress=show,
        scene=scene,
        rotate_deg=rotation,
        reference=reference,
    )
    s = result.summary
    kind = "canlı" if s["source"]["is_live"] else "dosya"
    turned = f" | döndürme {s['rotate']}°" if s["rotate"] else ""
    print(
        f"\nKaynak   : {s['source']['source_id']} ({kind}){turned}"
        f" | model {s['detector']} {s['detector_resolution']}px | config {s['config_hash']}"
    )
    print(format_stage_table(s["stages"]))
    dropped = s["source"]["frames_dropped"]
    print(
        f"İşlenen  : {s['frames_processed']} kare, {s['wall_time_s']} sn -> "
        f"{s['throughput_fps']} FPS" + (f" | düşen kare: {dropped}" if dropped else "")
    )
    print(
        f"Tespit   : kare başına ort. {s['mean_persons_per_frame']} kişi, "
        f"kişi görülen kare oranı {s['frames_with_person_ratio']}"
    )
    if s["tracker"] != "none":
        print(f"Takip    : {s['tracker']}, farklı iz sayısı {s['unique_tracks']}")
    for gate, c in s["gate_counts"].items():
        print(f"Sayım    : {gate}: giriş {c['in']}, çıkış {c['out']}")
    if s["zone_ignored"]:
        print(f"Bölge    : yoksay bölgelerinde {s['zone_ignored']} kutu elendi")
    if s["camera_shift"] is not None:
        cs = s["camera_shift"]
        note = f", {cs['alarms']} kez uyarı" if cs["alarms"] else ""
        print(f"Kamera   : referansa göre en büyük kayma {cs['max_px']} px{note}")
    if s["size_jump_rejected"]:
        n = s["size_jump_rejected"]
        print(f"Filtre   : ani boy değişimi yüzünden {n} kutu sayıma katılmadı")
    if s["source"]["reconnects"] or s["source"]["last_error"]:
        print(
            f"Bağlantı : yeniden bağlanma {s['source']['reconnects']}, "
            f"son hata: {s['source']['last_error']}"
        )
    if s["raw_video"]:
        print(f"Ham kayıt: {s['raw_video']} (tekrar oynatmak için --source olarak ver)")
    print(f"Çıktılar : {result.run_dir}")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    overrides = _detector_overrides(args)
    ui_over = {k: v for k, v in (("port", args.port), ("host", args.host)) if v is not None}
    if ui_over:
        overrides["ui"] = ui_over
    cfg = load_config(args.machine, overrides)
    local = cfg.ui.host in ("127.0.0.1", "localhost")
    if not local:
        print(
            "UYARI  : arayüz ağa açık; aynı ağdaki herkes kamera görüntüsünü görebilir. "
            "Yalnız güvendiğin ağda kullan."
        )
    address = f"http://{'localhost' if local else cfg.ui.host}:{cfg.ui.port}"
    print(f"Arayüz : {address}  (tarayıcı kendiliğinden açılır; kapatmak için Ctrl+C)")
    print("Model  : arka planda yükleniyor; sayfanın sağ üstünde 'hazır' görünce başlat.")
    from flowreid.ui.app import run_app

    run_app(cfg, show=not args.no_browser, cli_overrides=overrides)
    return 0


def cmd_gate_pick(args: argparse.Namespace) -> int:
    from flowreid.gate_picker import pick_gate

    try:
        path = pick_gate(
            args.source, Path(args.out), args.name, frame_no=args.frame, rotate_deg=args.rotate
        )
    except ValueError as exc:
        print(f"HATA: {exc}")
        return 2
    if path is None:
        print("İptal edildi; dosya yazılmadı.")
        return 1
    print(f"Sahne dosyası yazıldı: {path}")
    print(f"Kullanım: uv run flowreid run --source {args.source} --scene {path}")
    return 0


def cmd_mot17(args: argparse.Namespace) -> int:
    from flowreid.evaluation import mot17_cli

    return mot17_cli.main(args)


def cmd_golden(args: argparse.Namespace) -> int:
    from flowreid import golden
    from flowreid.detect import build_detector

    root = find_project_root()
    if args.golden_cmd == "add":
        cfg = load_config(args.machine, _detector_overrides(args))
        clip = Path(args.clip)
        entry = golden.make_entry(
            args.name,
            clip,
            args.frames,
            cfg.detector,
            build_detector(cfg.detector),
            root=root,
            note=args.note,
        )
        entries = [e for e in golden.load_manifest(root) if e["name"] != args.name] + [entry]
        path = golden.save_manifest(entries, root)
        print(json.dumps(entry, indent=2, ensure_ascii=False))
        print(f"manifest güncellendi: {path}")
        return 0

    failures = 0
    for entry in golden.load_manifest(root):
        clip = root / entry["clip"]
        if not clip.is_file():
            hint = " -> önce: uv run flowreid samples" if "samples/" in entry["clip"] else ""
            print(f"ATLANDI  {entry['name']}: klip yok ({entry['clip']}){hint}")
            continue
        if golden.sha256_file(clip) != entry["sha256"]:
            print(f"HATA     {entry['name']}: klibin SHA-256 özeti farklı (başka dosya?)")
            failures += 1
            continue
        det_over = {"detector": entry["detector"]}
        cfg = load_config(args.machine, det_over)
        measured = golden.measure_clip(clip, build_detector(cfg.detector), entry["frames"])
        errors = golden.compare(entry, measured)
        status = "GEÇTİ " if not errors else "KALDI "
        print(f"{status}  {entry['name']}: {measured}" + ("" if not errors else f" -> {errors}"))
        failures += bool(errors)
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flowreid", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"flowreid {__version__}")
    parser.add_argument(
        "--verbose", action="store_true", help="kütüphanelerin tüm uyarı ve loglarını göster"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--machine", help="configs/machines/<ad>.yaml profili (laptop, pc, cpu)")
        p.add_argument("--model", choices=["nano", "small", "medium", "large"])
        p.add_argument("--threshold", type=float, help="güven eşiği (0-1)")
        p.add_argument("--device", choices=["auto", "cuda", "cpu"])
        p.add_argument(
            "--resolution", type=int, help="model girdi kenarı, 32'nin katı (small: 512)"
        )
        p.add_argument(
            "--optimize", action="store_true", help="rfdetr optimize_for_inference (FP16)"
        )

    p = sub.add_parser("check", help="ortam / GPU / video / model kontrolü")
    add_model_args(p)
    p.add_argument("--sample", help="okuma testi için bir video dosyası")
    p.add_argument("--detector", action="store_true", help="modeli yükleyip tek çıkarım yap")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("samples", help="örnek videoları indir")
    p.add_argument(
        "names",
        nargs="*",
        default=["people-walking", "subway"],
        help="people-walking subway grocery-store market-square",
    )
    p.set_defaults(func=cmd_samples)

    def add_source_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--source",
            required=True,
            help="video yolu | MOT dizi klasörü | rtsp://ip:port/yol | http://... | webcam:0",
        )
        p.add_argument("--max-frames", type=int, help="en fazla bu kadar kare işle")
        p.add_argument("--duration", type=float, help="kaynağın ilk N saniyesi")
        p.add_argument("--realtime", action="store_true", help="dosyayı canlı gibi oynat")
        p.add_argument("--display", action="store_true", help="pencerede göster (q ile çık)")
        p.add_argument(
            "--rotate",
            type=int,
            choices=[0, 90, 180, 270],
            help="kareyi saat yönünde döndür (sahne verilirse sahnedeki değer kullanılır)",
        )
        p.add_argument("--no-video", action="store_true", help="açıklamalı video yazma")
        p.add_argument(
            "--save-raw", action="store_true", help="canlıda ham kareleri raw.mp4'e kaydet"
        )
        p.add_argument("--name", help="runs/ altındaki klasör adı")

    p = sub.add_parser("ui", help="tarayıcı arayüzü (kameralar, canlı sayım, sahne çizimi)")
    add_model_args(p)
    p.add_argument("--port", type=int, help="varsayılan 8080")
    p.add_argument(
        "--host", help="127.0.0.1 (varsayılan: yalnız bu bilgisayar) | 0.0.0.0 (ağdaki herkes)"
    )
    p.add_argument("--no-browser", action="store_true", help="tarayıcıyı kendiliğinden açma")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("run", help="tespit + takip + kapı sayımı")
    add_model_args(p)
    add_source_args(p)
    p.add_argument("--tracker", choices=["bytetrack", "ocsort", "botsort", "none"])
    p.add_argument("--scene", help="kapıları tanımlayan sahne dosyası (configs/scenes/*.yaml)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("gate-pick", help="fareyle kapı çiz, sahne dosyası yaz")
    p.add_argument("--source", required=True, help="video dosyası, MOT klasörü ya da akış adresi")
    p.add_argument("--out", required=True, help="yazılacak YAML (ör. configs/scenes/koridor.yaml)")
    p.add_argument("--name", default="kapi", help="kapının adı")
    p.add_argument("--frame", type=int, default=0, help="kaçıncı kare gösterilsin")
    p.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        help="başlangıç döndürmesi; pencerede d tuşu da 90° döndürür",
    )
    p.set_defaults(func=cmd_gate_pick)

    p = sub.add_parser("mot17", help="MOT17 ölçümleri")
    msub = p.add_subparsers(dest="mot17_cmd", required=True)
    for name, help_text in [
        ("cache", "tespitleri önbelleğe al (GPU)"),
        ("det-pr", "tespit kesinlik/duyarlılık eğrisi ve eşik seçimi"),
        ("track", "takipçiyi çalıştır, HOTA/IDF1/MOTA hesapla"),
        ("count", "kapı sayımını GT geçişleriyle karşılaştır"),
    ]:
        mp = msub.add_parser(name, help=help_text)
        mp.add_argument("--machine")
        mp.add_argument("--model", choices=["nano", "small", "medium", "large"], default="small")
        mp.add_argument("--resolution", type=int, help="model girdi kenarı (32'nin katı)")
        mp.add_argument("--root", default="data/datasets/MOT17/train")
        if name in ("track", "count"):
            mp.add_argument("--tracker", choices=["bytetrack", "ocsort", "botsort"])
            mp.add_argument("--high-conf", type=float, help="ByteTrack 1. tur eşiği")
            mp.add_argument("--activation", type=float, help="yeni iz başlatma eşiği")
            mp.add_argument("--input-threshold", type=float, help="takipçiye giren en düşük skor")
            mp.add_argument("--lost-buffer", type=float, help="kaybolan izi hatırlama süresi (sn)")
            mp.add_argument("--tag", default="", help="sonuç klasörüne eklenecek etiket")
        if name == "count":
            mp.add_argument(
                "--size-jump", type=float, help="ani boy değişimi oranı (0 = kapalı), sahneyi ezer"
            )
    p.set_defaults(func=cmd_mot17)

    p = sub.add_parser("detect", help="yalnızca kişi tespiti (takipsiz)")
    add_model_args(p)
    add_source_args(p)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("golden", help="altın klip regresyon seti")
    gsub = p.add_subparsers(dest="golden_cmd", required=True)
    pa = gsub.add_parser("add", help="klibi ölç ve manifeste dondur")
    add_model_args(pa)
    pa.add_argument("--clip", required=True)
    pa.add_argument("--name", required=True)
    pa.add_argument("--frames", type=int, default=150)
    pa.add_argument("--note", default="")
    pc = gsub.add_parser("check", help="manifestteki tüm klipleri yeniden ölç")
    pc.add_argument("--machine")
    p.set_defaults(func=cmd_golden)
    return parser


def main(argv: list[str] | None = None) -> None:
    _utf8_console()
    args = build_parser().parse_args(argv)
    setup_logging(verbose=args.verbose)
    raise SystemExit(args.func(args))
