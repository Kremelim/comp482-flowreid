"""Kayıtlar: geçmiş oturumların listesi ve bir oturumun olay işaretli oynatıcısı.

Oynatıcıda zaman çizelgesi, geçişleri renkli noktalarla gösterir: giriş yeşil, çıkış mavi.
Bir noktaya ya da listedeki olaya tıklayınca video o anın 2 saniye öncesine atlar; yanlış
sayılan bir anı bulmak böylece saniyeler sürer.

Video zamanı = olayın kaynak zamanı (t) − ilk karenin zamanı (``first_frame_t``), çünkü
videolar ilk kareden başlar.
"""

from __future__ import annotations

from nicegui import run, ui

from flowreid.live import Engine
from flowreid.sessions import (
    WEB_VIDEO,
    list_sessions,
    load_events,
    needs_transcode,
    read_session,
    transcode_for_browser,
)
from flowreid.ui.app import MEDIA_URL
from flowreid.ui.pages.analytics import chart_base
from flowreid.ui.theme import COLORS, human_bytes, metric_card


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def sessions_page(engine: Engine, shell) -> None:
    shell.page("Kayıtlar", "/kayitlar")
    sessions = list_sessions(engine.root, engine.cfg)[:100]
    with ui.row().classes("w-full items-center"):
        ui.label("Oturumlar").classes("fr-title")
        ui.space()
        ui.label(f"{len(sessions)} kayıt · {engine.cfg.output.root}/").classes("fr-muted text-sm")
    if not sessions:
        ui.label("Henüz kayıt yok. Bir kamera çalışıp durunca burada görünür.").classes("fr-muted")
        return
    columns = [
        {"name": "start", "label": "Başlangıç", "field": "start", "align": "left"},
        {"name": "camera", "label": "Kamera", "field": "camera", "align": "left"},
        {"name": "duration", "label": "Süre", "field": "duration"},
        {"name": "fps", "label": "FPS", "field": "fps"},
        {"name": "in", "label": "Giriş", "field": "in"},
        {"name": "out", "label": "Çıkış", "field": "out"},
        {"name": "video", "label": "Video", "field": "video"},
        {"name": "size", "label": "Boyut", "field": "size"},
        {"name": "state", "label": "Durum", "field": "state"},
    ]
    rows = [
        {
            "name": s.name,
            "start": s.started_at.strftime("%d.%m.%Y %H:%M:%S"),
            "camera": s.source_id or s.name,
            "duration": _duration(s.duration_s),
            "fps": f"{s.fps:.1f}" if s.fps else "–",
            "in": s.total_in,
            "out": s.total_out,
            "video": ", ".join("ham" if v == "raw.mp4" else "açıklamalı" for v in s.videos) or "–",
            "size": human_bytes(s.size_bytes),
            "state": "sürüyor" if not s.finished else ("yarıda" if s.interrupted else "bitti"),
        }
        for s in sessions
    ]
    table = ui.table(columns=columns, rows=rows, row_key="name").classes("w-full mt-3")
    table.props("flat dense separator=horizontal")
    table.add_slot(
        "body-cell-in",
        f'<q-td :props="props"><b style="color: {COLORS["ok"]}">{{{{ props.value }}}}</b></q-td>',
    )
    table.add_slot(
        "body-cell-out",
        f'<q-td :props="props"><b style="color: {COLORS["info"]}">{{{{ props.value }}}}</b></q-td>',
    )
    table.on("rowClick", lambda e: ui.navigate.to(f"/kayitlar/{e.args[1]['name']}"))
    ui.label("Bir satıra tıkla: video ve olay zaman çizelgesi açılır.").classes(
        "fr-muted text-xs mt-1"
    )


def session_page(engine: Engine, shell, name: str) -> None:
    path = engine.root / engine.cfg.output.root / name
    s = read_session(path) if path.is_dir() else None
    if s is None:
        ui.label(f"'{name}' adlı kayıt yok.")
        return
    shell.page(f"Kayıt: {s.source_id or name}", "/kayitlar")
    with ui.row().classes("w-full items-center"):
        ui.button(icon="arrow_back", on_click=lambda: ui.navigate.to("/kayitlar")).props(
            "flat round"
        )
        ui.label(s.started_at.strftime("%d.%m.%Y %H:%M:%S")).classes("fr-title")
        ui.label(name).classes("fr-muted text-sm")
    with ui.element("div").classes("fr-metrics mt-2"):
        for label, icon, value in (
            ("Süre", "schedule", _duration(s.duration_s)),
            ("Kare / FPS", "speed", f"{s.frames or '–'} / {s.fps or '–'}"),
            ("Giriş", "login", str(s.total_in)),
            ("Çıkış", "logout", str(s.total_out)),
            ("Boyut", "storage", human_bytes(s.size_bytes)),
        ):
            v, _ = metric_card(label, icon)
            v.set_text(value)

    events = load_events(path)
    first_t = s.first_frame_t or 0.0
    labels = {
        "annotated.mp4": "Açıklamalı video",
        WEB_VIDEO: "Açıklamalı video",
        "raw.mp4": "Ham kayıt (kutusuz)",
    }
    with ui.row().classes("w-full gap-4 items-start no-wrap mt-3"):
        with ui.column().classes("min-w-0 gap-2").style("flex: 3 1 0%"):
            selected = ui.label("").classes("text-sm font-bold")
            if s.videos:
                choice = ui.toggle({v: labels[v] for v in s.videos}, value=s.videos[0])
                choice.props("no-caps dense")
                video = ui.video(f"{MEDIA_URL}/{name}/{s.videos[0]}").classes("w-full rounded-lg")
                choice.on_value_change(lambda e: video.set_source(f"{MEDIA_URL}/{name}/{e.value}"))
            else:
                video = None
                with ui.element("div").classes("fr-card w-full"):
                    if needs_transcode(path):
                        ui.label(
                            "Bu kaydın videosu eski biçimde (mp4v); tarayıcı oynatamıyor. "
                            "Dönüştürünce oynatıcı ve olaya atlama çalışır."
                        ).classes("fr-muted")

                        async def convert() -> None:
                            button.disable()
                            button.set_text("Dönüştürülüyor…")
                            await run.io_bound(transcode_for_browser, path)
                            ui.navigate.reload()

                        button = ui.button(
                            "Tarayıcıda oynatılabilir yap", icon="movie", on_click=convert
                        ).props("unelevated no-caps")
                    else:
                        ui.label(
                            "Bu kayıtta video yok: kamera eklenirken 'Açıklamalı video kaydet' "
                            "seçili değildi. Kameralar → ⚙ ile açılabilir."
                        ).classes("fr-muted")

            def seek(e: dict) -> None:
                direction = "GİRİŞ" if e["direction"] == "in" else "ÇIKIŞ"
                color = COLORS["ok"] if e["direction"] == "in" else COLORS["info"]
                selected.set_text(
                    f"▶ {_duration(e['t'] - first_t)} · {e['gate']} · {direction} · "
                    f"#{e['track_id']}   (kutusu videoda bu renkte ve etiketli)"
                )
                selected.style(f"color: {color}")
                if video is not None:
                    video.seek(max(0.0, e["t"] - first_t - 2.0))
                    video.play()

            def nearest(x: float) -> dict | None:
                return min(events, key=lambda e: abs(e["t"] - first_t - x), default=None)

            gates = sorted({e["gate"] for e in events}) or ["-"]
            opts = chart_base("Zaman çizelgesi (noktaya tıkla: videoda o ana git)")
            opts["tooltip"] = {"trigger": "item"}
            opts["xAxis"] = {**opts["xAxis"], "type": "value", "name": "sn", "min": 0}
            opts["yAxis"] = {**opts["yAxis"], "type": "category", "data": gates}
            opts["grid"]["left"] = 70
            opts["series"] = [
                {
                    "name": label,
                    "type": "scatter",
                    "symbolSize": 12,
                    "itemStyle": {"color": color},
                    "data": [
                        [round(e["t"] - first_t, 2), e["gate"]]
                        for e in events
                        if e["direction"] == direction
                    ],
                }
                for direction, label, color in (
                    ("in", "giriş", COLORS["ok"]),
                    ("out", "çıkış", COLORS["info"]),
                )
            ]

            def on_point(e) -> None:
                event = nearest(float(e.value[0]))
                if event is not None:
                    seek(event)

            with ui.element("div").classes("fr-card w-full"):
                ui.echart(opts, on_point_click=on_point).classes("w-full h-44")
        with ui.column().classes("gap-3").style("flex: 1 1 0%; min-width: 260px"):
            with ui.element("div").classes("fr-card w-full"):
                ui.label(f"Geçişler ({len(events)})").classes("fr-metric-label")
                with ui.column().classes("w-full gap-0 mt-1 max-h-[520px] overflow-y-auto"):
                    if not events:
                        ui.label("Bu oturumda geçiş yok.").classes("fr-muted text-sm")
                    for e in events:
                        direction = "giriş" if e["direction"] == "in" else "çıkış"
                        color = COLORS["ok"] if e["direction"] == "in" else COLORS["info"]
                        with ui.row().classes("w-full items-center no-wrap gap-2"):
                            ui.button(icon="play_arrow", on_click=lambda _, ev=e: seek(ev)).props(
                                "flat round dense size=sm"
                            ).set_enabled(video is not None)
                            ui.label(_duration(e["t"] - first_t)).classes("font-mono text-sm w-14")
                            ui.label(e["gate"]).classes("text-sm")
                            ui.label(direction).classes("text-sm font-bold").style(
                                f"color: {color}"
                            )
                            ui.space()
                            ui.label(f"#{e['track_id']}").classes("fr-muted text-xs")
