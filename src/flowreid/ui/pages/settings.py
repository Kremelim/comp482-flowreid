"""Ayarlar: değiştirilebilir ayarlar (açıklamalı), varsayılana dönüş, model yeniden yükleme.

Değişiklikler ``configs/machines/<makine>.local.yaml``'a yazılır. "Varsayılan", makine
profilindeki değerdir (o dosya yokmuş gibi). Her koşu yine kendi ``config.yaml``'ını saklar;
hangi ayarla ölçüldüğü kaybolmaz.
"""

from __future__ import annotations

from typing import Any

from nicegui import ui

from flowreid import __version__
from flowreid.config import config_hash, get_dotted, local_settings_path
from flowreid.live import Engine
from flowreid.ui.settings_meta import APPLY_TEXT, SETTINGS
from flowreid.ui.theme import COLORS, human_bytes
from flowreid.ui.widgets import setting_row


def _values(engine: Engine) -> tuple[dict[str, Any], dict[str, Any]]:
    current = engine.cfg.model_dump(mode="python")
    default = engine.default_cfg().model_dump(mode="python")
    return current, default


def save_settings(engine: Engine, changes: dict[str, Any]) -> bool:
    """Değişiklikleri uygular ve neyin ne zaman geçerli olacağını bildirir."""
    if not changes:
        ui.notify("Değişiklik yok.")
        return False
    try:
        engine.apply_settings(changes)
    except Exception as exc:
        ui.notify(f"Kaydedilemedi: {exc}", type="negative", multi_line=True)
        return False
    applies = {s.apply for s in SETTINGS if s.key in changes}
    notes = [APPLY_TEXT[a] for a in ("model", "restart", "reload") if a in applies]
    ui.notify("Kaydedildi. " + " ".join(notes), type="positive", timeout=7000, multi_line=True)
    return True


def reload_model(engine: Engine) -> None:
    try:
        engine.reload_model()
    except Exception as exc:
        ui.notify(str(exc), type="warning")
        return
    ui.notify("Model yeniden yükleniyor (~20–30 sn). Üst çubukta adı görününce hazır.")


def model_dialog(engine: Engine) -> None:
    """Üst çubuktaki model adına tıklayınca: model ayarları ve yeniden yükleme."""
    current, default = _values(engine)
    pending: dict[str, Any] = {}
    model_settings = [s for s in SETTINGS if s.group == "Model"]
    with ui.dialog() as dialog, ui.card().classes("min-w-[620px]"):
        ui.label("Model").classes("fr-title")
        ui.label(f"Yüklü: {engine.model_info()}").classes("fr-muted text-sm")
        for s in model_settings:
            setting_row(
                s, get_dotted(current, s.key), get_dotted(default, s.key),
                on_change=lambda k, v: pending.__setitem__(k, v),
                locked=get_dotted(engine.cli_overrides, s.key) is not None,
            )  # fmt: skip
        running = any(w.running for w in engine.workers.values())
        if running:
            ui.label("Kameralar çalışıyor: model ancak hepsi durunca değişir.").style(
                f"color: {COLORS['warn']}"
            )

        def apply() -> None:
            if pending and not save_settings(engine, pending):
                return
            if engine.model_outdated():
                reload_model(engine)
            dialog.close()

        with ui.row().classes("w-full justify-end"):
            ui.button("Kapat", on_click=dialog.close).props("flat no-caps")
            ui.button("Kaydet ve yeniden yükle", icon="refresh", on_click=apply).props(
                "unelevated no-caps"
            ).set_enabled(not running)
    dialog.open()


def settings_page(engine: Engine, shell) -> None:
    shell.page("Ayarlar", "/ayarlar")
    pending: dict[str, Any] = {}

    @ui.refreshable
    def body() -> None:
        current, default = _values(engine)
        pending.clear()
        with ui.row().classes("w-full items-center"):
            ui.label("Ayarlar").classes("fr-title")
            ui.space()
            ui.button(
                "Tümünü varsayılana döndür", icon="restart_alt", on_click=confirm_reset_all
            ).props("flat no-caps")
            ui.button("Kaydet", icon="save", on_click=save).props("unelevated no-caps")
        path = local_settings_path(engine.machine, engine.root)
        ui.label(
            f"Değişiklikler {path.relative_to(engine.root)} dosyasına yazılır (git'e girmez). "
            "Her kaydın kendi config.yaml'ı ayrıca saklanır. ? simgesinin üstüne gelince ayarın "
            "ne yaptığı, artısı ve eksisi görünür."
        ).classes("fr-muted text-sm")
        if engine.model_outdated():
            with (
                ui.row()
                .classes("fr-card w-full items-center mt-2")
                .style(f"border: 1px solid {COLORS['warn']}")
            ):
                ui.icon("info").style(f"color: {COLORS['warn']}")
                ui.label("Model ayarları değişti; yeni ayar model yeniden yüklenince geçerli.")
                ui.space()
                ui.button("Modeli yeniden yükle", icon="refresh",
                          on_click=lambda: (reload_model(engine), body.refresh())).props(
                    "unelevated no-caps"
                )  # fmt: skip

        groups: dict[str, list] = {}
        for s in SETTINGS:
            groups.setdefault(s.group, []).append(s)
        with (
            ui.element("div")
            .classes("w-full mt-3 grid gap-3")
            .style("grid-template-columns: repeat(auto-fit, minmax(560px, 1fr))")
        ):
            for group, settings in groups.items():
                with ui.element("div").classes("fr-card"):
                    ui.label(group).classes("fr-metric-label")
                    for s in settings:
                        setting_row(
                            s, get_dotted(current, s.key), get_dotted(default, s.key),
                            on_change=lambda k, v: pending.__setitem__(k, v),
                            on_reset=reset_one,
                            locked=get_dotted(engine.cli_overrides, s.key) is not None,
                        )  # fmt: skip

        cfg = engine.cfg
        with ui.element("div").classes("fr-card w-full mt-3"):
            ui.label("Bilgi").classes("fr-metric-label")
            info = [
                ("Makine profili", cfg.machine),
                ("Yüklü model", f"{engine.model_info()} · {engine.gpu or ''}"),
                ("Kayıt klasörü", engine.root / cfg.output.root),
                ("Kayıtların boyutu", human_bytes(engine.disk_bytes)),
                ("Arayüz adresi", f"{cfg.ui.host}:{cfg.ui.port}"),
                ("Sürüm / config", f"flowreid {__version__} · {config_hash(cfg)}"),
            ]  # fmt: skip
            for k, v in info:
                with ui.row().classes("w-full no-wrap text-sm mt-1"):
                    ui.label(k).classes("fr-muted w-40")
                    ui.label(str(v)).classes("break-all")
        with ui.element("div").classes("fr-card w-full mt-3"):
            ui.label("Gizlilik").classes("fr-metric-label")
            ui.markdown(
                "- Arayüz varsayılan olarak **yalnızca bu bilgisayardan** açılır. Ağa açmak için "
                "`--host 0.0.0.0` gerekir; o zaman aynı ağdaki herkes görüntüyü ve kayıtları "
                "görebilir.\n"
                "- Yüz tanıma, yaş/cinsiyet gibi kişisel nitelik çıkarımı **yoktur**; sistem "
                "kişiyi yalnızca bir kutu ve geçici bir numara olarak izler.\n"
                "- Kayıtlar (`runs/`), kamera listesi ve sahne dosyaları bu bilgisayarda kalır; "
                "git'e ve buluta gönderilmez. Gönüllü olmayan kişilerin kayıtlarını analizden "
                "sonra sil."
            ).classes("text-sm")

    def save() -> None:
        if save_settings(engine, dict(pending)):
            body.refresh()

    def reset_one(key: str) -> None:
        engine.reset_settings([key])
        ui.notify("Varsayılana döndü.")
        body.refresh()

    def confirm_reset_all() -> None:
        with ui.dialog() as d, ui.card():
            ui.label("Bütün ayarlar varsayılana dönsün mü?").classes("font-bold")
            ui.label("Arayüzden yaptığın değişiklikler yerel ayar dosyasından silinir.").classes(
                "text-sm fr-muted"
            )
            with ui.row().classes("w-full justify-end"):
                ui.button("Vazgeç", on_click=d.close).props("flat no-caps")

                def do() -> None:
                    engine.reset_settings([s.key for s in SETTINGS])
                    d.close()
                    ui.notify("Bütün ayarlar varsayılana döndü.")
                    body.refresh()

                ui.button("Varsayılana döndür", on_click=do).props(
                    "unelevated color=warning no-caps"
                )
        d.open()

    body()
