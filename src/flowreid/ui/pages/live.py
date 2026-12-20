"""Canlı izleme: durum kartları, kamera ızgarası (1 / 2×2 / 3×3) ve tek kamera görünümü."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from nicegui import ui

from flowreid.live import Engine
from flowreid.live.engine import is_live_source
from flowreid.ui.theme import COLORS, STATUS_STYLE, human_bytes, metric_card


def live_page(engine: Engine, shell) -> None:
    from flowreid.ui.pages.cameras import camera_dialog

    shell.page("Canlı izleme", "/")
    with ui.element("div").classes("fr-metrics"):
        m_cam = metric_card("Kameralar", "videocam")
        m_in = metric_card("Giriş", "login")
        m_out = metric_card("Çıkış", "logout")
        m_net = metric_card("Net", "groups")
        m_alert = metric_card("Uyarı", "warning")
        m_sys = metric_card("İşleme", "speed")
        m_disk = metric_card("Kayıtlar", "storage")

    def refresh_metrics() -> None:
        o = engine.overview()
        offline = o["cameras"] - o["online"]
        m_cam[0].set_text(f"{o['online']} / {o['cameras']}")
        m_cam[1].set_text("çevrimiçi" + (f" · {offline} kapalı" if offline else ""))
        m_in[0].set_text(str(o["in"]))
        m_in[0].style(f"color: {COLORS['ok']}")
        m_in[1].set_text("son oturumların toplamı")
        m_out[0].set_text(str(o["out"]))
        m_out[0].style(f"color: {COLORS['info']}")
        m_out[1].set_text("son oturumların toplamı")
        m_net[0].set_text(f"{o['in'] - o['out']:+d}")
        m_net[1].set_text("giriş − çıkış")
        m_alert[0].set_text(str(o["alerts"]))
        m_alert[0].style(f"color: {COLORS['alarm'] if o['alerts'] else COLORS['text']}")
        m_alert[1].set_text("kayma, bağlantı, hata" if o["alerts"] else "sorun yok")
        m_sys[0].set_text(f"{o['fps']} FPS" if o["fps"] is not None else "–")
        lat = f"gecikme p95 {o['latency_p95']} ms · " if o["latency_p95"] is not None else ""
        gpu = (o["gpu"] or engine.model_status).replace("NVIDIA GeForce ", "")
        m_sys[1].set_text(lat + gpu)
        m_disk[0].set_text(human_bytes(o["disk_bytes"]))
        m_disk[1].set_text(f"{engine.cfg.output.root}/ klasörü")

    refresh_metrics()
    ui.timer(1.0, refresh_metrics)

    with ui.row().classes("w-full items-center gap-2 mt-4"):
        layout = ui.toggle({1: "1", 2: "2×2", 3: "3×3"}, value=engine.grid_columns).props(
            "dense no-caps"
        )
        ui.label("kısayol: 1 · 2 · 3").classes("text-xs fr-muted")
        ui.space()
        ui.button("Hepsini başlat", icon="play_arrow", on_click=lambda: _start_all(engine)).props(
            "flat no-caps"
        )
        ui.button("Hepsini durdur", icon="stop", on_click=engine.stop_all).props("flat no-caps")
        ui.button(
            "Kamera ekle", icon="add",
            on_click=lambda: camera_dialog(engine, on_saved=lambda: tiles.refresh()),
        ).props("unelevated no-caps")  # fmt: skip
    layout.on_value_change(lambda e: setattr(engine, "grid_columns", e.value))

    grid = ui.element("div").classes("cam-grid mt-3")

    @ui.refreshable
    def tiles() -> None:
        if not engine.cameras:
            with ui.element("div").classes("fr-card w-full text-center py-12"):
                ui.icon("videocam_off", size="48px").classes("fr-muted")
                ui.label("Henüz kamera yok").classes("fr-title mt-2")
                ui.label(
                    "Telefonu IP Webcam ile başlat ve 'Kamera ekle' ile adresini gir."
                ).classes("fr-muted")
            return
        for cam_id in list(engine.cameras):
            camera_tile(engine, cam_id)

    with grid:
        tiles()
    seen = {"cams": tuple(engine.cameras), "cols": None}

    def sync_grid() -> None:
        cols = engine.grid_columns
        if seen["cols"] != cols:
            seen["cols"] = cols
            grid.style(f"grid-template-columns: repeat({cols}, minmax(0, 1fr))")
            layout.set_value(cols)
        if tuple(engine.cameras) != seen["cams"]:
            seen["cams"] = tuple(engine.cameras)
            tiles.refresh()

    sync_grid()
    ui.timer(0.5, sync_grid)


def _start_all(engine: Engine) -> None:
    try:
        engine.start_all()
    except Exception as exc:
        ui.notify(str(exc), type="warning")


def _blur() -> None:
    # Tıklanan düğme odakta kalırsa boşluk tuşu onu tekrar "tıklar": kamera durup baştan
    # başlıyordu (v0.3 testi). Odak düğmeden alınır.
    ui.run_javascript("document.activeElement && document.activeElement.blur()")


def toggle_camera(engine: Engine, cam_id: str) -> None:
    _blur()
    worker = engine.workers.get(cam_id)
    if worker is not None and worker.running:
        engine.stop(cam_id)
        if worker.summary:
            ui.notify(f"{cam_id} durdu. Kayıt: {worker.summary['run_dir']}", type="info")
        return
    try:
        engine.start(cam_id)
    except Exception as exc:
        ui.notify(str(exc), type="warning")


def snapshot(engine: Engine, cam_id: str) -> None:
    worker = engine.workers.get(cam_id)
    data = worker.preview_jpeg(4096, 92) if worker is not None else None
    if data is None:
        ui.notify("Henüz görüntü yok", type="warning")
        return
    name = f"{cam_id}_{datetime.now():%Y%m%d-%H%M%S}.jpg"
    ui.download.content(data, name, "image/jpeg")


def status_text(s: dict[str, Any]) -> tuple[str, str]:
    """(renk, etiket). Kayıtlı video oynatılırken 'CANLI' değil 'DOSYA' yazar."""
    color, text = STATUS_STYLE.get(s["status"], (COLORS["muted"], s["status"].upper()))
    if s["status"] == "çalışıyor" and not s.get("is_live", True):
        text = "DOSYA"
    return color, text


def camera_tile(
    engine: Engine, cam_id: str, big: bool = False, view: dict[str, Any] | None = None
) -> ui.interactive_image:
    """Bir kamera kutusu: görüntü, üst ve alt bilgi şeritleri, üzerine gelince araçlar.

    ``view``: büyük görünümde geri sarma durumu; ``view["mode"] != "live"`` iken kutu
    görüntüyü kendisi güncellemez (görüntüyü geri sarma çubuğu seçer).
    """
    with ui.element("div").classes("tile offline" + (" big" if big else "")) as tile:
        image = ui.interactive_image().classes("fr-video")
        with ui.element("div").classes("tile-center") as center:
            ui.icon("videocam_off", size="40px")
            center_label = ui.label("Kamera durdu")
            start = ui.button(
                "Başlat", icon="play_arrow", on_click=lambda: toggle_camera(engine, cam_id)
            )
            start.props("unelevated dense no-caps")
        with ui.element("div").classes("tile-bar tile-top"):
            dot = ui.element("span").classes("live-dot")
            status = ui.label().classes("font-bold text-xs")
            if not is_live_source(engine.cameras[cam_id].source):
                status.tooltip(
                    "Kayıtlı video canlı gibi oynatılıyor; durdurup başlatınca baştan başlar."
                )
            ui.label(cam_id).classes("font-bold")
            ui.space()
            stats = ui.label().classes("font-mono fr-muted")
        with ui.element("div").classes("tile-bar tile-bottom") as bottom:
            counts = ui.row().classes("gap-4 items-center")
            ui.space()
            shift = ui.label().classes("font-bold").style(f"color: {COLORS['alarm']}")
        with ui.element("div").classes("tile-tools"):
            toggle = ui.button(on_click=lambda: toggle_camera(engine, cam_id)).props(
                "round dense unelevated"
            )
            ui.button(icon="photo_camera", on_click=lambda: snapshot(engine, cam_id)).props(
                "round dense flat color=white"
            ).tooltip("Anlık görüntü indir")
            if not big:
                ui.button(
                    icon="open_in_full", on_click=lambda: ui.navigate.to(f"/kamera/{cam_id}")
                ).props("round dense flat color=white").tooltip("Büyüt (geri sarma burada)")
            ui.button(icon="edit", on_click=lambda: ui.navigate.to(f"/sahne/{cam_id}")).props(
                "round dense flat color=white"
            ).tooltip("Sahneyi düzenle (kapı, bölge)")

    last: dict[str, Any] = {"counts": None, "class": None}

    def refresh() -> None:
        if cam_id not in engine.cameras:
            return
        s = engine.snapshot(cam_id)
        running = s["running"]
        color, text = status_text(s)
        status.set_text(text)
        status.style(f"color: {color}")
        dot.style(f"background: {color}")
        if running:
            dot.classes(add="on")
        else:
            dot.classes(remove="on")
        parts = []
        if running and s.get("fps"):
            parts.append(f"{s['fps']} FPS")
        if s.get("latency_p50") is not None:
            parts.append(f"{s['latency_p50']} ms")
        stats.set_text(" · ".join(parts))
        if s.get("shift_alarm") or s["status"] == "hata":
            state = "alarm"
        elif s["status"] == "bağlantı bekleniyor":
            state = "warn"
        else:
            state = None
        cls = ("offline" if not running else "") + (f" {state}" if state else "")
        if cls != last["class"]:
            last["class"] = cls
            tile.classes(remove="offline alarm warn")
            if cls.strip():
                tile.classes(add=cls.strip())
        center.set_visibility(not running)
        center_label.set_text(
            s.get("error") or ("Kamera durdu" if s["status"] != "bitti" else "Bitti")
        )
        start.set_enabled(engine.detector is not None)
        start.set_text("Başlat" if engine.detector is not None else "Model yükleniyor…")
        toggle.props(f"icon={'stop' if running else 'play_arrow'}")
        toggle.props(f"color={'negative' if running else 'positive'}")
        shift.set_text(f"KAMERA KAYDI ~{s['shift_px']:.0f} px" if s.get("shift_alarm") else "")
        if s["counts"] != last["counts"]:
            last["counts"] = s["counts"]
            counts.clear()
            with counts:
                if not s["counts"]:
                    ui.label("kapı yok").classes("fr-muted")
                for gate, c in s["counts"].items():
                    with ui.row().classes("items-center gap-1 no-wrap"):
                        ui.label(gate).classes("fr-muted")
                        ui.icon("login", size="16px").style(f"color: {COLORS['ok']}")
                        ui.label(str(c["in"])).classes("font-bold")
                        ui.icon("logout", size="16px").style(f"color: {COLORS['info']}")
                        ui.label(str(c["out"])).classes("font-bold")
        bottom.set_visibility(bool(s["counts"]) or bool(s.get("shift_alarm")) or running)

    def refresh_image() -> None:
        if view is not None and view["mode"] != "live":
            return
        worker = engine.workers.get(cam_id)
        if worker is not None and worker.running:
            image.set_source(f"/onizleme/{cam_id}?t={time.time():.3f}")

    refresh()
    ui.timer(1.0, refresh)
    ui.timer(1.0 / engine.cfg.ui.preview_fps, refresh_image)
    return image


def camera_page(engine: Engine, shell, cam_id: str) -> None:
    """Tek kamera: büyük görüntü, geri sarma çubuğu; yanında sayaçlar, durum, sahne, geçişler."""
    if cam_id not in engine.cameras:
        ui.label(f"'{cam_id}' adlı kamera yok.")
        return
    shell.page(f"Kamera: {cam_id}", None)
    fps = engine.cfg.ui.preview_fps
    view: dict[str, Any] = {"mode": "live", "seq": None}  # live | play | paused
    with ui.row().classes("w-full gap-4 items-start no-wrap"):
        with ui.column().classes("min-w-0 gap-2").style("flex: 3 1 0%"):
            image = camera_tile(engine, cam_id, big=True, view=view)
            with ui.row().classes("fr-card w-full items-center no-wrap gap-2 py-2"):
                badge = ui.label("CANLI").classes("font-bold text-xs px-2 py-1 rounded w-24")
                pause = ui.button(icon="pause", on_click=lambda: toggle_pause()).props(
                    "flat round dense"
                )
                pause.tooltip("Duraklat / kaldığı yerden devam (boşluk)")
                ui.button(icon="replay_5", on_click=lambda: jump(-5)).props(
                    "flat round dense"
                ).tooltip("5 sn geri (←)")
                ui.button(icon="forward_5", on_click=lambda: jump(5)).props(
                    "flat round dense"
                ).tooltip("5 sn ileri (→)")
                slider = ui.slider(min=0, max=1, step=1, value=1).classes("flex-1 mx-2")
                position = ui.label("").classes("font-mono text-xs w-20 text-right")
                ui.button("Canlıya dön", icon="live_tv", on_click=lambda: go_live()).props(
                    "flat dense no-caps"
                ).tooltip("L")
            ui.label(
                f"Son {engine.cfg.ui.dvr_seconds:.0f} sn geri sarılabilir. Geri sarma yalnızca "
                "görüntüdür; tespit ve sayım arka planda sürer. Kısayol: boşluk · ← → · L"
            ).classes("text-xs fr-muted")
            with ui.row().classes("gap-2"):
                ui.button(
                    "Canlı izlemeye dön", icon="arrow_back", on_click=lambda: ui.navigate.to("/")
                ).props("no-caps")
                ui.button(
                    "Sahneyi düzenle", icon="edit",
                    on_click=lambda: ui.navigate.to(f"/sahne/{cam_id}"),
                ).props("flat no-caps")  # fmt: skip
        with ui.column().classes("gap-3").style("flex: 1 1 0%; min-width: 260px"):
            with ui.element("div").classes("fr-card w-full"):
                ui.label("Sayaçlar").classes("fr-metric-label")
                gates = ui.column().classes("w-full gap-1 mt-1")
            with ui.element("div").classes("fr-card w-full"):
                ui.label("Durum").classes("fr-metric-label")
                info = ui.column().classes("w-full gap-0 mt-1 text-sm")
            with ui.element("div").classes("fr-card w-full"):
                ui.label("Sahne").classes("fr-metric-label")
                scene = engine.scene(cam_id)
                ui.label(
                    f"{len(scene.gates)} kapı · {len(scene.zones)} yoksay bölgesi · "
                    f"döndürme {scene.rotate}°"
                ).classes("text-sm mt-1")
                ref = "var" if scene.reference_image else "yok (kayma izlenmez)"
                ui.label(f"referans kare: {ref}").classes("text-xs fr-muted")
            with ui.element("div").classes("fr-card w-full"):
                ui.label("Son geçişler").classes("fr-metric-label")
                events = ui.column().classes("w-full gap-0 mt-1 font-mono text-sm")

    # ---------------------------------------------------------- geri sarma
    def bounds():
        worker = engine.workers.get(cam_id)
        return worker.dvr_bounds() if worker is not None else None

    def show(seq: int) -> None:
        worker = engine.workers.get(cam_id)
        item = worker.dvr_frame(seq) if worker is not None else None
        if item is not None:
            view["seq"] = item[0]
            image.set_source(f"/onizleme/{cam_id}?seq={item[0]}&t={time.time():.3f}")

    def go_live() -> None:
        _blur()
        view["mode"], view["seq"] = "live", None

    def toggle_pause() -> None:
        _blur()
        b = bounds()
        if b is None:
            return
        if view["mode"] == "paused":
            view["mode"] = "play"  # kaldığı yerden devam
        else:
            if view["mode"] == "live":
                view["seq"] = b[1]
            view["mode"] = "paused"

    def jump(seconds: float) -> None:
        _blur()
        b = bounds()
        if b is None:
            return
        current = view["seq"] if view["mode"] != "live" else b[1]
        target = int(current + seconds * fps)
        if target >= b[1]:
            go_live()
            return
        view["mode"] = "paused" if view["mode"] == "paused" else "play"
        show(max(b[0], target))

    def seek(value: Any) -> None:
        b = bounds()
        if b is None:
            return
        if int(value) >= b[1]:
            go_live()
            return
        view["mode"] = "paused" if view["mode"] == "paused" else "play"
        show(int(value))

    slider.on("change", lambda e: seek(e.args))

    def tick() -> None:
        b = bounds()
        live_word = "CANLI" if engine.snapshot(cam_id).get("is_live", True) else "DOSYA"
        if b is None:
            badge.set_text(live_word)
            position.set_text("")
            return
        first, last, _, t_last = b
        slider.props(f"min={first} max={last}")
        if view["mode"] == "play":
            if view["seq"] is None or view["seq"] + 1 >= last:
                go_live()
            else:
                show(view["seq"] + 1)
        if view["mode"] == "live":
            slider.set_value(last)
            badge.set_text(live_word)
            badge.style(f"background: {COLORS['ok']}; color: #0F172A")
            position.set_text("")
            pause.props("icon=pause")
        else:
            slider.set_value(view["seq"])
            item = engine.workers[cam_id].dvr_frame(view["seq"])
            behind = t_last - item[1] if item is not None else 0
            paused = view["mode"] == "paused"
            badge.set_text("DURAKLATILDI" if paused else "GERİDE")
            badge.style(f"background: {COLORS['warn']}; color: #0F172A")
            position.set_text(f"−{behind:4.1f} sn")
            pause.props(f"icon={'play_arrow' if paused else 'pause'}")

    def on_key(e) -> None:
        if not e.action.keydown:
            return
        if e.key.space:
            toggle_pause()
        elif e.key.arrow_left:
            jump(-5)
        elif e.key.arrow_right:
            jump(5)
        elif e.key.name in ("l", "L"):
            go_live()

    ui.keyboard(on_key=on_key)
    ui.timer(1.0 / fps, tick)

    # ------------------------------------------------------ yan kartlar
    last: dict[str, Any] = {"counts": None, "events": None}

    def refresh() -> None:
        s = engine.snapshot(cam_id)
        if s["counts"] != last["counts"]:
            last["counts"] = s["counts"]
            gates.clear()
            with gates:
                for gate, c in s["counts"].items():
                    with ui.row().classes("w-full items-baseline"):
                        ui.label(gate).classes("fr-muted")
                        ui.space()
                        ui.label(str(c["in"])).classes("fr-metric-value").style(
                            f"color: {COLORS['ok']}"
                        )
                        ui.label("/").classes("fr-muted")
                        ui.label(str(c["out"])).classes("fr-metric-value").style(
                            f"color: {COLORS['info']}"
                        )
                if not s["counts"]:
                    ui.label("Kapı yok: sahneyi düzenle.").classes("fr-muted text-sm")
        info.clear()
        with info:
            rows = [
                ("Durum", s["status"]),
                ("Kaynak türü", "canlı akış" if s.get("is_live", True) else "kayıtlı video"),
                ("FPS", s.get("fps")),
                ("İşlenen kare", s.get("frames")),
                ("Düşen kare", s.get("dropped")),
                ("Gecikme p50 / p95", _pair(s.get("latency_p50"), s.get("latency_p95"), "ms")),
                ("Yeniden bağlanma", s.get("reconnects")),
                ("Kamera kayması", _px(s.get("shift_px"))),
                ("Kaynak", s["source"]),
            ]
            for k, v in rows:
                if v not in (None, ""):
                    with ui.row().classes("w-full no-wrap"):
                        ui.label(k).classes("fr-muted")
                        ui.space()
                        ui.label(str(v)).classes("truncate max-w-[180px]")
        if s["events"] != last["events"]:
            last["events"] = s["events"]
            events.clear()
            with events:
                if not s["events"]:
                    ui.label("Henüz geçiş yok.").classes("fr-muted")
                for e in s["events"][:12]:
                    arrow = "giriş" if e["direction"] == "in" else "çıkış"
                    ui.label(f"{e['time']}  {e['gate']}  {arrow}  #{e['track_id']}")

    refresh()
    ui.timer(1.0, refresh)


def _pair(a, b, unit: str) -> str | None:
    return None if a is None else f"{a} / {b} {unit}"


def _px(value) -> str | None:
    return None if value is None else f"{value} px"
