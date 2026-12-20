"""Kameralar: cihaz listesi; ekleme, düzenleme, silme; sahne özeti ve durum."""

from __future__ import annotations

from collections.abc import Callable

from nicegui import ui

from flowreid.config import CameraSpec
from flowreid.live import Engine
from flowreid.sources import redact_url
from flowreid.ui.theme import COLORS, STATUS_STYLE

SOURCE_HINT = "rtsp://192.168.1.23:8080/h264_ulaw.sdp | webcam:0 | data/samples/x.mp4"


def camera_dialog(
    engine: Engine, spec: CameraSpec | None = None, on_saved: Callable[[], None] | None = None
) -> None:
    """Kamera ekleme (spec yok) ya da düzenleme penceresi."""
    editing = spec is not None
    with ui.dialog() as dialog, ui.card().classes("min-w-[520px] gap-2"):
        ui.label("Kamerayı düzenle" if editing else "Kamera ekle").classes("fr-title")
        cam_id = ui.input("Ad (küçük harf, rakam, - _)", placeholder="kapi").classes("w-64")
        source = ui.input("Kaynak", placeholder=SOURCE_HINT).classes("w-full")
        ui.label(
            "Parolayı adrese yazma: FLOWREID_STREAM_USER / FLOWREID_STREAM_PASSWORD ortam "
            "değişkenleri kullanılır. Liste configs/cameras.local.yaml'a yazılır (git'e girmez)."
        ).classes("text-xs fr-muted")
        save_raw = ui.checkbox("Ham kayıt (sonradan tekrar oynatmak için)")
        save_video = ui.checkbox("Açıklamalı video kaydet (Kayıtlar sayfasında izlenir)")
        realtime = ui.checkbox("Dosyaysa gerçek hızında oynat (canlı gibi)", value=True)
        if editing:
            cam_id.value, cam_id.enabled = spec.id, False
            source.value = spec.source
            save_raw.value, save_video.value = spec.save_raw, spec.save_video
            realtime.value = spec.realtime

        def save() -> None:
            try:
                new = CameraSpec(
                    id=(cam_id.value or "").strip(),
                    source=(source.value or "").strip(),
                    scene=spec.scene if editing else None,
                    save_raw=save_raw.value,
                    save_video=save_video.value,
                    realtime=realtime.value,
                )
                engine.update_camera(new) if editing else engine.add_camera(new)
            except Exception as exc:
                ui.notify(f"Kaydedilemedi: {exc}", type="negative")
                return
            if not editing:
                ui.notify(
                    f"'{new.id}' eklendi. Şimdi sahneyi düzenleyip kapı çiz.", type="positive"
                )
            dialog.close()
            if on_saved is not None:
                on_saved()

        with ui.row().classes("w-full justify-end mt-2"):
            ui.button("Vazgeç", on_click=dialog.close).props("flat no-caps")
            ui.button("Kaydet" if editing else "Ekle", icon="check", on_click=save).props(
                "unelevated no-caps"
            )
    dialog.open()


def cameras_page(engine: Engine, shell) -> None:
    shell.page("Kameralar", "/kameralar")
    with ui.row().classes("w-full items-center"):
        ui.label("Kamera listesi").classes("fr-title")
        ui.space()
        ui.button(
            "Kamera ekle", icon="add",
            on_click=lambda: camera_dialog(engine, on_saved=rows.refresh),
        ).props("unelevated no-caps")  # fmt: skip

    @ui.refreshable
    def rows() -> None:
        if not engine.cameras:
            ui.label("Henüz kamera yok. Sağ üstten ekle.").classes("fr-muted mt-4")
            return
        columns = [
            ("KAMERA", "w-32 shrink-0"),
            ("KAYNAK", "flex-1 min-w-[60px]"),
            ("SAHNE", "w-44 shrink-0"),
            ("SEÇENEKLER", "w-32 shrink-0"),
            ("DURUM", "w-28 shrink-0"),
            ("", "w-44 shrink-0"),
        ]
        with ui.row().classes("w-full px-4 mt-3 text-xs fr-muted no-wrap"):
            for title, width in columns:
                ui.label(title).classes(width)
        for cam_id, spec in list(engine.cameras.items()):
            camera_row(engine, cam_id, spec, rows.refresh)

    rows()


def camera_row(engine: Engine, cam_id: str, spec: CameraSpec, refresh: Callable[[], None]) -> None:
    scene = engine.scene(cam_id)
    with ui.row().classes("fr-row w-full items-center no-wrap mt-2"):
        with ui.row().classes("w-32 shrink-0 items-center no-wrap gap-2"):
            ui.icon("videocam").classes("fr-muted")
            ui.label(cam_id).classes("font-bold")
        ui.label(redact_url(spec.source)).classes("flex-1 min-w-[60px] truncate fr-muted text-sm")
        ui.label(
            f"{len(scene.gates)} kapı · {len(scene.zones)} bölge · {scene.rotate}°"
            + ("" if scene.gates else "  (kapı çiz!)")
        ).classes("w-44 shrink-0 text-sm").style("" if scene.gates else f"color: {COLORS['warn']}")
        with ui.row().classes("w-32 shrink-0 gap-1"):
            for on, label in ((spec.save_raw, "ham kayıt"), (spec.save_video, "video")):
                if on:
                    ui.badge(label, color="grey-8")
            if not (spec.save_raw or spec.save_video):
                ui.label("–").classes("fr-muted")
        status = ui.label().classes("w-28 shrink-0 font-bold text-xs")
        with ui.row().classes("w-44 shrink-0 justify-end gap-0 no-wrap"):
            run = ui.button(on_click=lambda: _toggle(engine, cam_id)).props("dense flat")
            ui.button(
                icon="edit_location_alt", on_click=lambda: ui.navigate.to(f"/sahne/{cam_id}")
            ).props("dense flat").tooltip("Sahne: kapı ve bölge çiz")
            ui.button(
                icon="settings", on_click=lambda: camera_dialog(engine, spec, on_saved=refresh)
            ).props("dense flat").tooltip("Ayarlar")

            def confirm_delete() -> None:
                with ui.dialog() as d, ui.card():
                    ui.label(f"'{cam_id}' silinsin mi?").classes("font-bold")
                    ui.label(
                        "Sahne dosyası ve kayıtlar silinmez; yalnızca listeden çıkar."
                    ).classes("text-sm fr-muted")
                    with ui.row().classes("justify-end w-full"):
                        ui.button("Vazgeç", on_click=d.close).props("flat no-caps")

                        def do() -> None:
                            engine.remove_camera(cam_id)
                            d.close()
                            refresh()

                        ui.button("Sil", on_click=do).props("unelevated color=negative no-caps")
                d.open()

            ui.button(icon="delete", on_click=confirm_delete).props("dense flat color=negative")

    def update() -> None:
        if cam_id not in engine.cameras:
            return
        s = engine.snapshot(cam_id)
        color, text = STATUS_STYLE.get(s["status"], (COLORS["muted"], s["status"].upper()))
        status.set_text(text)
        status.style(f"color: {color}")
        run.props(f"icon={'stop' if s['running'] else 'play_arrow'}")
        run.set_enabled(engine.detector is not None)

    update()
    ui.timer(1.0, update)


def _toggle(engine: Engine, cam_id: str) -> None:
    from flowreid.ui.pages.live import toggle_camera

    toggle_camera(engine, cam_id)
