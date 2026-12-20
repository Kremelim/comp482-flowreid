"""Ortak arayüz parçaları: ayar satırı (etiket, açıklama, değer, varsayılan, sıfırla)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import ui

from flowreid.ui.settings_meta import Setting
from flowreid.ui.theme import COLORS


def help_icon(text: str) -> None:
    """Fareyle üstüne gelince açıklama gösteren "?" simgesi."""
    with ui.icon("help_outline", size="18px").classes("fr-muted cursor-help"):
        ui.tooltip(text).classes(
            "text-sm max-w-sm whitespace-pre-line bg-slate-700 text-slate-100"
        ).props("max-width=360px")


def format_value(setting: Setting, value: Any) -> str:
    if setting.kind == "toggle":
        return "açık" if value else "kapalı"
    if setting.options is not None:
        return setting.options.get(value, str(value))
    return f"{value:g}" if isinstance(value, float) else str(value)


def setting_row(
    setting: Setting,
    value: Any,
    default: Any,
    on_change: Callable[[str, Any], None],
    on_reset: Callable[[str], None] | None = None,
    locked: bool = False,
) -> None:
    """Bir ayar satırı. Değer varsayılandan farklıysa sarı işaret ve 'sıfırla' düğmesi çıkar."""
    changed = value != default
    with ui.row().classes("w-full items-center no-wrap gap-2 py-1"):
        with ui.row().classes("items-center no-wrap gap-1 w-56 shrink-0"):
            ui.label(setting.label).classes("text-sm")
            help_icon(setting.help())
        if setting.kind == "toggle":
            control = ui.switch(
                value=bool(value), on_change=lambda e: on_change(setting.key, e.value)
            )
        elif setting.kind == "select":
            control = ui.select(
                setting.options, value=value, on_change=lambda e: on_change(setting.key, e.value)
            ).props("dense outlined options-dense")
            control.classes("w-44")
        else:
            control = ui.number(
                value=value, min=setting.min, max=setting.max, step=setting.step,
                on_change=lambda e: on_change(setting.key, e.value),
            ).props("dense outlined").classes("w-28")  # fmt: skip
        if locked:
            control.disable()
            ui.label("komut satırından verildi").classes("text-xs fr-muted")
        ui.space()
        ui.label(f"varsayılan: {format_value(setting, default)}").classes("text-xs fr-muted")
        if changed and on_reset is not None and not locked:
            ui.icon("circle", size="8px").style(f"color: {COLORS['warn']}").tooltip("değiştirildi")
            ui.button(icon="restart_alt", on_click=lambda: on_reset(setting.key)).props(
                "flat round dense size=sm"
            ).tooltip("Varsayılana döndür")
