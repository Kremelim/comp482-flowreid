"""Tarayıcı arayüzü (NiceGUI): uygulama iskeleti, adresler ve başlatma.

NiceGUI arayüzü Python'da kurar; tarayıcı tarafını (Vue/Quasar) kendisi üretir ve ikisini bir
websocket ile bağlı tutar (K-024). İskelet:

    üst çubuk  : menü düğmesi · sayfa adı · saat · model · uyarı zili
    sol menü   : Canlı izleme · Kameralar · Analitik · Kayıtlar · Gecikme testi · Ayarlar
    orta alan  : seçili sayfa (``ui.sub_pages``; sayfa değişince bağlantı kopmaz)
    sağ panel  : etkinlik akışı (geçişler ve uyarılar)

Önizleme görüntüsü websocket'ten değil, ayrı bir adresten JPEG olarak gelir
(``/onizleme/<kamera>``); tarayıcı yetişemezse kareleri kendiliğinden atlar. Görüntü işleme
hızını etkilemez: işleme kendi iş parçacığında sürer, önizleme yalnızca son kareyi okur.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from fastapi import Response
from nicegui import app, ui

from flowreid.config import RunConfig
from flowreid.live import Engine
from flowreid.ui.theme import apply_theme

NAV = [
    ("videocam", "Canlı izleme", "/"),
    ("photo_camera", "Kameralar", "/kameralar"),
    ("insights", "Analitik", "/analitik"),
    ("history", "Kayıtlar", "/kayitlar"),
    ("timer", "Gecikme testi", "/gecikme"),
    ("tune", "Ayarlar", "/ayarlar"),
]
MEDIA_URL = "/kayit-medya"  # runs/ klasöründeki videolar (Kayıtlar sayfasındaki oynatıcı)


# ------------------------------------------------------------------- adresler
def ensure_routes(engine: Engine) -> None:
    """Önizleme ve medya adreslerini bir kez kaydeder (testlerde uygulama sıfırlanıyor)."""
    if any(getattr(r, "path", "") == "/onizleme/{cam_id}" for r in app.routes):
        return

    @app.get("/onizleme/{cam_id}")
    def preview(cam_id: str, seq: int | None = None) -> Response:
        """Son kare; ``seq`` verilirse geri sarma tamponundan o sıradaki kare."""
        worker = engine.workers.get(cam_id)
        if worker is None:
            return Response(status_code=204)
        if seq is not None:
            item = worker.dvr_frame(seq)
            data = item[2] if item is not None else None
        else:
            data = worker.preview_jpeg(worker.cfg.ui.preview_max_side, worker.cfg.ui.jpeg_quality)
        if data is None:
            return Response(status_code=204)
        headers = {"Cache-Control": "no-store"}
        return Response(content=data, media_type="image/jpeg", headers=headers)

    runs = engine.root / engine.cfg.output.root
    runs.mkdir(parents=True, exist_ok=True)
    app.add_media_files(MEDIA_URL, runs)


# ------------------------------------------------------------------ iskelet
class Shell:
    """Sayfaların üst çubuk başlığını ve sol menüdeki seçili öğeyi ayarlaması için."""

    def __init__(self) -> None:
        self.title: ui.label | None = None
        self.nav: dict[str, ui.item] = {}

    def page(self, title: str, route: str | None) -> None:
        if self.title is not None:
            self.title.set_text(title)
        for r, item in self.nav.items():
            if r == route:
                item.classes(add="active")
            else:
                item.classes(remove="active")


def create_root(engine: Engine) -> Callable[[], None]:
    """``ui.run(root)``'a verilen kök fonksiyon; her tarayıcı bağlantısında çalışır."""
    from flowreid.ui.activity import activity_feed
    from flowreid.ui.pages import analytics, cameras, live, scene, sessions, settings, tools

    def root() -> None:
        ensure_routes(engine)
        apply_theme()
        shell = Shell()

        with ui.header().classes("fr-header items-center gap-3 px-3 py-2"):
            ui.button(icon="menu", on_click=lambda: left.toggle()).props(
                "flat round dense color=white"
            )
            ui.label("flowreid").classes("text-lg font-bold tracking-wide")
            shell.title = ui.label("").classes("fr-muted")
            ui.space()
            model = ui.label().classes("text-xs fr-muted cursor-pointer hover:underline")
            model.on("click", lambda: settings.model_dialog(engine))
            model.tooltip("Modeli değiştir")
            clock = ui.label().classes("font-mono text-sm")
            with ui.button(icon="notifications", on_click=lambda: right.toggle()).props(
                "flat round color=white"
            ):
                badge = ui.badge("", color="negative").props("floating")

            def tick() -> None:
                clock.set_text(datetime.now().strftime("%H:%M:%S"))
                model.set_text(f"{engine.cfg.machine} · {engine.model_info()}")
                n = len(engine.active_alerts())
                badge.set_text(str(n))
                badge.set_visibility(n > 0)

            tick()
            ui.timer(1.0, tick)

        with (
            ui.left_drawer(value=True, fixed=True)
            .props("width=210 breakpoint=800")
            .classes("fr-drawer px-0 py-3") as left
        ):
            for icon, label, route in NAV:
                with ui.item(on_click=lambda r=route: ui.navigate.to(r)).classes(
                    "fr-nav-item"
                ) as item:
                    with ui.item_section().props("avatar"):
                        ui.icon(icon)
                    with ui.item_section():
                        ui.label(label)
                shell.nav[route] = item
            ui.space()
            host = engine.cfg.ui.host
            note = "yalnız bu bilgisayar" if host in ("127.0.0.1", "localhost") else "AĞA AÇIK"
            ui.label(f"Erişim: {note}").classes("text-xs fr-muted px-5 mt-6")

        with (
            ui.right_drawer(value=True, fixed=True)
            .props("width=300 breakpoint=1100")
            .classes("fr-drawer p-3") as right
        ):
            activity_feed(engine)

        def on_key(e) -> None:
            if e.action.keydown and e.key.name in ("1", "2", "3"):
                engine.grid_columns = int(e.key.name)  # canlı izleme ızgarası

        ui.keyboard(on_key=on_key)

        ui.sub_pages(
            {
                "/": lambda: live.live_page(engine, shell),
                "/kamera/{cam_id}": lambda cam_id: live.camera_page(engine, shell, cam_id),
                "/kameralar": lambda: cameras.cameras_page(engine, shell),
                "/sahne/{cam_id}": lambda cam_id: scene.scene_page(engine, shell, cam_id),
                "/analitik": lambda: analytics.analytics_page(engine, shell),
                "/kayitlar": lambda: sessions.sessions_page(engine, shell),
                "/kayitlar/{name}": lambda name: sessions.session_page(engine, shell, name),
                "/gecikme": lambda: tools.latency_page(engine, shell),
                "/ayarlar": lambda: settings.settings_page(engine, shell),
            }
        ).classes("w-full p-4")

    return root


# --------------------------------------------------------------- başlatma
def run_app(cfg: RunConfig, show: bool = True, cli_overrides: dict | None = None) -> None:
    # Komut satırı değerleri motora da verilir: arayüzde kilitli görünür, ayar kaydedilince
    # yeniden hesaplanan yapılandırmada öncelikleri korunur.
    engine = Engine(cfg, cli_overrides=cli_overrides)
    engine.load_model(background=True)
    engine.start_watcher()
    ensure_routes(engine)
    app.on_shutdown(engine.stop_all)
    ui.run(
        create_root(engine),
        host=cfg.ui.host,
        port=cfg.ui.port,
        title="flowreid",
        reload=False,
        show=show,
        favicon="📊",
        dark=True,
    )
