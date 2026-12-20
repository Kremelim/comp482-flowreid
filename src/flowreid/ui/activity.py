"""Sağ paneldeki etkinlik akışı: filtreleme, gruplama ve çizim.

Geçişler sık gelir; her biri ayrı satır olunca uyarılar arada kaybolur (v0.3 testi). Bu
yüzden aynı kameranın aynı kapısındaki aynı dakikadaki geçişler tek satırda toplanır
("orta ↓4 ↑3"). Satıra tıklayınca tek tek geçişler açılır. Uyarılar ve sistem olayları hep
ayrı satırdır. Süren uyarılar ayrıca en üstte sabit durur.
"""

from __future__ import annotations

from typing import Any

from nicegui import ui

from flowreid.live import Engine
from flowreid.ui.theme import COLORS, LEVEL_COLORS

KINDS = {"uyari": "Uyarı", "gecis": "Geçiş", "sistem": "Sistem"}
ICONS = {"uyari": "warning", "gecis": "swap_vert", "sistem": "info"}
ALERT_BG = "rgba(248,113,113,.12)"  # süren uyarı kartının zemini (soluk kırmızı)


def build_feed(
    items: list[dict[str, Any]],
    kinds: set[str],
    camera: str | None = None,
    grouped: bool = True,
    limit: int = 80,
) -> list[dict[str, Any]]:
    """Akış satırları (en yeni üstte). Gruplu modda geçişler (kamera, kapı, dakika) başına
    tek satırda toplanır; grup, en yeni geçişinin yerinde durur."""
    rows: list[dict[str, Any]] = []
    groups: dict[tuple, dict[str, Any]] = {}
    for a in items:
        if a["kind"] not in kinds or (camera is not None and a["camera"] != camera):
            continue
        if grouped and a["kind"] == "gecis":
            key = (a["camera"], a.get("gate"), a["time"][:5])
            group = groups.get(key)
            if group is None:
                if len(rows) >= limit:
                    break
                group = {
                    "type": "group", "camera": a["camera"], "gate": a.get("gate"),
                    "minute": a["time"][:5], "in": 0, "out": 0, "items": [],
                }  # fmt: skip
                groups[key] = group
                rows.append(group)
            group[a.get("direction", "in")] += 1
            group["items"].append(a)
        else:
            if len(rows) >= limit:
                break
            rows.append({"type": "single", **a})
    return rows


def activity_feed(engine: Engine) -> None:
    """Sağ panelin tamamı."""
    with ui.row().classes("w-full items-center no-wrap"):
        ui.label("Etkinlik").classes("fr-title text-base")
        ui.space()
        grouped = ui.switch("Grupla", value=True).props("dense size=xs").classes("text-xs")
    pinned = ui.column().classes("w-full gap-1 mt-1")
    with ui.row().classes("w-full items-center gap-1 mt-1 no-wrap"):
        chips = {
            kind: ui.chip(label, selectable=True, selected=True).props("dense outline size=sm")
            for kind, label in KINDS.items()
        }
    camera = ui.select({"*": "Tüm kameralar"}, value="*").props("dense options-dense outlined")
    camera.classes("w-full mt-1")
    feed = ui.column().classes("w-full gap-0 mt-2")
    state: dict[str, Any] = {"key": None, "alerts": None}

    def render(force: bool = False) -> None:
        # Süren uyarılar (en üstte sabit)
        alerts = engine.active_alert_details()
        if alerts != state["alerts"]:
            state["alerts"] = alerts
            pinned.clear()
            with pinned:
                for al in alerts:
                    color = LEVEL_COLORS[al["level"]]
                    with (
                        ui.row()
                        .classes("w-full items-center no-wrap gap-2 px-2 py-1 rounded")
                        .style(f"background: {ALERT_BG}; border: 1px solid {color}")
                    ):
                        ui.icon("error", size="18px").style(f"color: {color}")
                        with ui.column().classes("gap-0 min-w-0"):
                            ui.label(al["camera"]).classes("font-bold text-sm")
                            ui.label(al["text"]).classes("text-xs")
                        ui.space()
                        ui.button(
                            icon="open_in_new",
                            on_click=lambda _, c=al["camera"]: ui.navigate.to(f"/kamera/{c}"),
                        ).props("flat round dense size=sm").tooltip("Kamerayı aç")
        options = {"*": "Tüm kameralar", **{c: c for c in engine.cameras}}
        if camera.options != options:
            camera.set_options(options, value=camera.value if camera.value in options else "*")
        items = list(engine.activity)
        kinds = {k for k, chip in chips.items() if chip.selected}
        cam = None if camera.value == "*" else camera.value
        key = (items[0]["seq"] if items else 0, tuple(sorted(kinds)), cam, grouped.value)
        if not force and key == state["key"]:
            return
        state["key"] = key
        for kind, chip in chips.items():
            n = sum(1 for a in items if a["kind"] == kind and (cam is None or a["camera"] == cam))
            chip.set_text(f"{KINDS[kind]} {n}")
        rows = build_feed(items, kinds, cam, grouped.value)
        feed.clear()
        with feed:
            if not rows:
                ui.label("Etkinlik yok. Kamera başlayınca geçişler burada akar.").classes(
                    "fr-muted text-sm"
                )
            for row in rows:
                if row["type"] == "group":
                    _group_row(row)
                else:
                    _single_row(row)

    for chip in chips.values():
        chip.on_selection_change(lambda _: render(True))
    camera.on_value_change(lambda _: render(True))
    grouped.on_value_change(lambda _: render(True))
    render(True)
    ui.timer(1.0, render)


def _single_row(a: dict[str, Any]) -> None:
    color = LEVEL_COLORS[a["level"]]
    with (
        ui.row()
        .classes("fr-feed-item w-full items-center no-wrap gap-2")
        .style(f"border-left-color: {color}")
    ):
        ui.icon(ICONS[a["kind"]], size="16px").style(f"color: {color}")
        ui.label(a["camera"]).classes("font-bold shrink-0")
        ui.label(a["text"]).classes("truncate")
        ui.space()
        ui.label(a["time"]).classes("fr-muted text-xs font-mono shrink-0")


def _group_row(g: dict[str, Any]) -> None:
    color = COLORS["ok"] if g["in"] >= g["out"] else COLORS["info"]
    with ui.element("div").classes("fr-feed-item w-full").style(f"border-left-color: {color}"):
        with ui.expansion().classes("w-full").props("dense dense-toggle") as exp:
            with exp.add_slot("header"):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    ui.icon("swap_vert", size="16px").style(f"color: {color}")
                    ui.label(g["camera"]).classes("font-bold shrink-0")
                    ui.label(g["gate"] or "").classes("fr-muted truncate")
                    ui.icon("login", size="14px").style(f"color: {COLORS['ok']}")
                    ui.label(str(g["in"])).classes("font-bold")
                    ui.icon("logout", size="14px").style(f"color: {COLORS['info']}")
                    ui.label(str(g["out"])).classes("font-bold")
                    ui.space()
                    ui.label(g["minute"]).classes("fr-muted text-xs font-mono shrink-0")
            for a in g["items"]:
                arrow = "giriş" if a.get("direction") == "in" else "çıkış"
                ui.label(f"{a['time']}  {arrow}  #{a.get('track_id')}").classes(
                    "text-xs font-mono fr-muted"
                )
