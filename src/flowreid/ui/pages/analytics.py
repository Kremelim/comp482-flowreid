"""Analitik: seçilen aralıkta giriş/çıkış zaman serisi, net akış ve kapı başına toplamlar.

Veri, ``runs/`` altındaki ``events.jsonl`` dosyalarından okunur (bitmiş ve süren oturumlar).
Tek veri kaynağı dosyalar olduğu için arayüz kapatılıp açılsa da grafik kaybolmaz.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from nicegui import ui

from flowreid.live import Engine
from flowreid.sessions import events_since
from flowreid.ui.theme import COLORS, metric_card

RANGES = {  # anahtar: (etiket, geriye süre ya da None = bugün, kova, eksen biçimi)
    "1h": ("Son 1 saat", timedelta(hours=1), "1min", "%H:%M"),
    "today": ("Bugün", None, "15min", "%H:%M"),
    "7d": ("Son 7 gün", timedelta(days=7), "1h", "%d.%m %H:00"),
}


def chart_base(title: str) -> dict[str, Any]:
    axis = {
        "axisLine": {"lineStyle": {"color": COLORS["border"]}},
        "axisLabel": {"color": COLORS["muted"]},
        "splitLine": {"lineStyle": {"color": "rgba(148,163,184,.12)"}},
    }
    return {
        "backgroundColor": "transparent",
        "title": {"text": title, "textStyle": {"color": COLORS["text"], "fontSize": 13}},
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0, "right": 0, "textStyle": {"color": COLORS["muted"]}},
        "grid": {"left": 40, "right": 16, "top": 36, "bottom": 28},
        "xAxis": {"type": "category", "data": [], **axis},
        "yAxis": {"type": "value", "minInterval": 1, **axis},
        "series": [],
    }


def analytics_page(engine: Engine, shell) -> None:
    shell.page("Analitik", "/analitik")
    with ui.row().classes("w-full items-center"):
        ui.label("Geçişler").classes("fr-title")
        ui.space()
        choice = ui.toggle({k: v[0] for k, v in RANGES.items()}, value="today").props("no-caps")
    with ui.element("div").classes("fr-metrics mt-2"):
        m_in = metric_card("Giriş", "login")
        m_out = metric_card("Çıkış", "logout")
        m_net = metric_card("Net", "groups")
        m_peak = metric_card("En yoğun dilim", "trending_up")

    with ui.element("div").classes("fr-card w-full mt-3"):
        flow = ui.echart(chart_base("Giriş / çıkış")).classes("w-full h-64")
    with ui.row().classes("w-full gap-3 mt-3 no-wrap"):
        with ui.element("div").classes("fr-card flex-1 min-w-0"):
            net = ui.echart(chart_base("Net akış (birikimli giriş − çıkış)")).classes("w-full h-60")
        with ui.element("div").classes("fr-card flex-1 min-w-0"):
            per_gate = ui.echart(chart_base("Kamera ve kapı başına")).classes("w-full h-60")
    empty = ui.label("Bu aralıkta geçiş yok. Bir kamera çalışıp kapıdan geçiş oldukça dolar.")
    empty.classes("fr-muted mt-2")

    def refresh() -> None:
        label, back, freq, fmt = RANGES[choice.value]
        now = datetime.now()
        since = (
            now.replace(hour=0, minute=0, second=0, microsecond=0) if back is None else now - back
        )
        df = events_since(engine.root, since, engine.cfg)
        empty.set_visibility(df.empty)
        index = pd.date_range(
            pd.Timestamp(since).floor(freq), pd.Timestamp(now).floor(freq), freq=freq
        )
        if df.empty:
            table = pd.DataFrame(0, index=index, columns=["in", "out"])
        else:
            table = (
                df.groupby([pd.Grouper(key="wall_time", freq=freq), "direction"])
                .size()
                .unstack(fill_value=0)
                .reindex(index, fill_value=0)
            )
            for col in ("in", "out"):
                if col not in table:
                    table[col] = 0
        labels = [t.strftime(fmt) for t in table.index]
        total_in, total_out = int(table["in"].sum()), int(table["out"].sum())
        m_in[0].set_text(str(total_in))
        m_in[0].style(f"color: {COLORS['ok']}")
        m_out[0].set_text(str(total_out))
        m_out[0].style(f"color: {COLORS['info']}")
        m_net[0].set_text(f"{total_in - total_out:+d}")
        busiest = (table["in"] + table["out"]).idxmax() if total_in + total_out else None
        m_peak[0].set_text(busiest.strftime(fmt) if busiest is not None else "–")
        m_peak[1].set_text(
            f"{int((table['in'] + table['out']).max())} geçiş" if busiest is not None else ""
        )
        for card, text in ((m_in, label), (m_out, label), (m_net, "giriş − çıkış")):
            card[1].set_text(text)

        flow.options["xAxis"]["data"] = labels
        flow.options["series"] = [
            {"name": "giriş", "type": "bar", "data": table["in"].tolist(),
             "itemStyle": {"color": COLORS["ok"]}},
            {"name": "çıkış", "type": "bar", "data": table["out"].tolist(),
             "itemStyle": {"color": COLORS["info"]}},
        ]  # fmt: skip
        flow.update()
        cumulative = (table["in"] - table["out"]).cumsum().tolist()
        net.options["xAxis"]["data"] = labels
        net.options["series"] = [
            {"name": "net", "type": "line", "data": cumulative, "smooth": True, "showSymbol": False,
             "areaStyle": {"opacity": 0.15}, "itemStyle": {"color": COLORS["warn"]}},
        ]  # fmt: skip
        net.update()
        if df.empty:
            by_gate = pd.DataFrame(columns=["in", "out"])
        else:
            df = df.assign(key=df["source_id"] + " · " + df["gate"])
            by_gate = df.groupby(["key", "direction"]).size().unstack(fill_value=0)
        keys = list(by_gate.index)

        def column(direction: str) -> list[int]:
            values = by_gate[direction] if direction in by_gate else {}
            return [int(values.get(k, 0)) for k in keys]

        per_gate.options["xAxis"]["data"] = keys
        per_gate.options["series"] = [
            {"name": "giriş", "type": "bar", "data": column("in"),
             "itemStyle": {"color": COLORS["ok"]}},
            {"name": "çıkış", "type": "bar", "data": column("out"),
             "itemStyle": {"color": COLORS["info"]}},
        ]  # fmt: skip
        per_gate.update()

    choice.on_value_change(refresh)
    refresh()
    ui.timer(5.0, refresh)
