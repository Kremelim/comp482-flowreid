"""Sahne düzenleyici: kare al, döndür, kapı ve yoksay bölgesi çiz, kaydet.

Tıklama mantığı ``ui.scene_draft.SceneDraft``'ta (arayüzden bağımsız, testli); bu sayfa
yalnızca düğmeleri, görüntüyü ve SVG çizimini bağlar.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
from nicegui import run, ui

from flowreid.config import SceneConfig
from flowreid.imaging import rotate
from flowreid.live import Engine
from flowreid.ui.scene_draft import SceneDraft
from flowreid.ui.settings_meta import SCENE_SETTINGS
from flowreid.ui.theme import COLORS
from flowreid.ui.widgets import setting_row


def _data_url(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def scene_page(engine: Engine, shell, cam_id: str) -> None:
    if cam_id not in engine.cameras:
        ui.label(f"'{cam_id}' adlı kamera yok.")
        return
    shell.page(f"Sahne: {cam_id}", None)
    state: dict = {"raw": None, "draft": None}

    with ui.row().classes("w-full gap-4 items-start no-wrap"):
        with ui.column().classes("min-w-0 gap-2").style("flex: 3 1 0%"):
            with ui.row().classes("items-center gap-2"):
                ui.button("Kare al", icon="photo_camera", on_click=lambda: grab()).props("no-caps")
                ui.button("Döndür 90°", icon="rotate_right", on_click=lambda: turn()).props(
                    "flat no-caps"
                )
                mode = ui.toggle({"gate": "Kapı çiz", "zone": "Yoksay bölgesi çiz"}, value="gate")
                mode.props("no-caps")
                ui.button("Bölgeyi bitir", on_click=lambda: finish()).props("flat no-caps")
                ui.button("Geri al", icon="undo", on_click=lambda: undo()).props("flat no-caps")
                ui.space()
                ui.button("Kaydet", icon="save", on_click=lambda: save()).props(
                    "unelevated color=positive no-caps"
                )
            msg = ui.label("Kare alınıyor…").style(f"color: {COLORS['info']}")
            image = ui.interactive_image(
                on_mouse=lambda e: click(e.image_x, e.image_y), events=["click"], cross="yellow"
            ).classes("w-full rounded-lg")
            with ui.element("div").classes("fr-card w-full"):
                ui.label("Sayım ayarları (bu kamera)").classes("fr-metric-label")
                ui.label(
                    "Kaydet'e basınca sahne dosyasına yazılır; kamera yeniden başlayınca geçerli."
                ).classes("text-xs fr-muted")
                scene_box = ui.column().classes("w-full gap-0 mt-1")
        with ui.column().classes("gap-3").style("flex: 1 1 0%; min-width: 260px"):
            with ui.element("div").classes("fr-card w-full"):
                ui.label("Nasıl çizilir?").classes("fr-metric-label")
                ui.markdown(
                    "- **Kapı:** üç tıkla: iki uç, sonra *içeri* saymak istediğin taraf.\n"
                    "- Çizgiyi kişilerin **ayaklarının** geçeceği zemine çiz.\n"
                    "- **Yoksay bölgesi:** tabela, poster, ayna gibi insan sanılan şeylerin "
                    "çevresine tıkla, sonra *Bölgeyi bitir*.\n"
                    "- Görüntü yan geliyorsa önce **Döndür**; çizilenler de döner.\n"
                    "- *Kaydet* o anki kareyi referans olarak da saklar: kamera kayarsa uyarı "
                    "buna göre verilir."
                ).classes("text-sm")
            with ui.element("div").classes("fr-card w-full"):
                ui.label("Bu sahnede").classes("fr-metric-label")
                items_box = ui.column().classes("w-full gap-1 mt-1")
            ui.button(
                "Canlı izlemeye dön", icon="arrow_back", on_click=lambda: ui.navigate.to("/")
            ).props("flat no-caps")

    def items() -> None:
        d: SceneDraft | None = state["draft"]
        items_box.clear()
        if d is None:
            return
        with items_box:
            ui.label(f"Döndürme: {d.rotate}°").classes("text-sm fr-muted")
            if not d.gates and not d.zones:
                ui.label("Henüz kapı ya da bölge yok.").classes("text-sm fr-muted")
            for g in d.gates:
                ui.chip(
                    f"kapı: {g.name}", icon="horizontal_rule", removable=True, color="red-4"
                ).on("remove", lambda _, n=g.name: (d.remove("gate", n), draw()))
            for z in d.zones:
                ui.chip(f"yoksay: {z.name}", icon="block", removable=True, color="grey-6").on(
                    "remove", lambda _, n=z.name: (d.remove("zone", n), draw())
                )

    def draw(full: bool = False) -> None:
        d: SceneDraft = state["draft"]
        if full:
            image.set_source(_data_url(rotate(state["raw"], d.rotate)))
        image.content = d.svg()
        items()

    def ready() -> bool:
        if state["draft"] is None:
            ui.notify("Önce 'Kare al'.", type="warning")
        return state["draft"] is not None

    async def grab() -> None:
        msg.set_text("Kare alınıyor… (canlı akışta birkaç saniye sürebilir)")
        try:
            raw = await run.io_bound(engine.grab_frame, cam_id)
        except Exception as exc:
            msg.set_text(f"Kare alınamadı: {exc}")
            return
        h, w = raw.shape[:2]
        previous: SceneDraft | None = state["draft"]
        state["raw"] = raw
        state["draft"] = (
            previous
            if previous is not None and previous.raw_size == (w, h)
            else SceneDraft(engine.scene(cam_id), raw_size=(w, h))
        )
        state["draft"].set_mode(mode.value)
        draw(full=True)
        msg.set_text("Hazır. Görüntünün üstüne tıkla.")

    scene_pending: dict = {}

    def scene_settings() -> None:
        d: SceneDraft | None = state["draft"]
        base = d.base if d is not None else engine.scene(cam_id)
        defaults = SceneConfig()
        scene_box.clear()
        with scene_box:
            for s in SCENE_SETTINGS:
                setting_row(
                    s, scene_pending.get(s.key, getattr(base, s.key)), getattr(defaults, s.key),
                    on_change=lambda k, v: scene_pending.__setitem__(k, v),
                    on_reset=reset_scene_key,
                )  # fmt: skip

    def reset_scene_key(key: str) -> None:
        scene_pending[key] = getattr(SceneConfig(), key)
        scene_settings()

    def click(x: float, y: float) -> None:
        if ready():
            msg.set_text(state["draft"].click(x, y))
            draw()

    def turn() -> None:
        if ready():
            state["draft"].rotate_cw()
            draw(full=True)
            msg.set_text("Döndürüldü; çizilenler de birlikte döndü.")

    def finish() -> None:
        if ready():
            msg.set_text(state["draft"].finish_zone())
            draw()

    def undo() -> None:
        if ready():
            state["draft"].undo()
            draw()

    def save() -> None:
        if not ready():
            return
        d: SceneDraft = state["draft"]
        if scene_pending:
            d.base = d.base.model_copy(update=scene_pending)
            scene_pending.clear()
        path = engine.save_scene(cam_id, d.scene(), state["raw"])
        scene_settings()
        worker = engine.workers.get(cam_id)
        note = " Kamera çalışıyor: değişiklik, yeniden başlatınca geçerli." if (
            worker is not None and worker.running
        ) else ""  # fmt: skip
        ui.notify(f"Kaydedildi: {path.name}.{note}", type="positive", timeout=6000)

    mode.on_value_change(lambda e: state["draft"] and (state["draft"].set_mode(e.value), draw()))
    scene_settings()
    ui.timer(0.1, grab, once=True)
