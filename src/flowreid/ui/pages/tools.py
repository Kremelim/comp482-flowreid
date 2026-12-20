"""Gecikme testi: ekrandaki saatle uçtan uca (camdan ekrana) gecikme ölçümü."""

from __future__ import annotations

import time

from nicegui import ui

from flowreid.live import Engine

CLOCK_JS = """
if (!window.__flowreidSaat) {
  window.__flowreidSaat = true;
  const tick = () => {
    const el = document.getElementById('flowreid-saat');
    if (el) el.textContent = ((performance.now() / 1000) % 100).toFixed(2);
    requestAnimationFrame(tick);
  };
  tick();
}
"""


def latency_page(engine: Engine, shell) -> None:
    shell.page("Gecikme testi", "/gecikme")
    ui.label("Uçtan uca gecikme testi").classes("fr-title")
    with ui.element("div").classes("fr-card w-full mt-2"):
        ui.markdown(
            "1. Bir kamerayı başlat ve telefonu **bu ekrandaki saate** çevir.\n"
            "2. Ekran görüntüsü al (Win + Shift + S). Soldaki saat *şimdiki an*, sağdaki "
            "önizlemede görünen saat *kameranın gördüğü an*.\n"
            "3. Fark = uçtan uca gecikme: telefonun kodlaması, Wi-Fi, çözme, tespit, çizim ve "
            "tarayıcıya gönderme dahil. Birkaç görüntü alıp ortancasını yaz.\n\n"
            "Alttaki *bilgisayar içi gecikme* yalnızca kare bu bilgisayara ulaştıktan işlenip "
            "çizilene kadar geçen süredir."
        ).classes("text-sm")
    running = [c for c, w in engine.workers.items() if w.running]
    with ui.row().classes("items-start gap-4 mt-3"):
        ui.html(
            '<div id="flowreid-saat" style="font: 700 120px monospace; background: white; '
            'color: black; padding: 8px 24px; border-radius: 12px">00.00</div>',
            sanitize=False,
        )
        with ui.column():
            cam = ui.select(running, value=running[0] if running else None, label="Kamera")
            image = ui.interactive_image().classes("w-[640px] max-w-full rounded-lg bg-black")
            stats = ui.label().classes("text-sm fr-muted")
    if not running:
        ui.label("Çalışan kamera yok; önce Canlı izleme'den başlat.").classes("text-red-400")

    def refresh() -> None:
        if cam.value and cam.value in engine.workers:
            image.set_source(f"/onizleme/{cam.value}?t={time.time():.3f}")
            s = engine.snapshot(cam.value)
            if s.get("latency_p50") is not None:
                stats.set_text(
                    f"bilgisayar içi gecikme p50/p95: {s['latency_p50']}/{s['latency_p95']} ms · "
                    f"{s['fps']} FPS"
                )

    ui.timer(0.05, refresh)  # önizleme bu sayfada daha sık: ölçüme en fazla ~50 ms ekler
    ui.timer(0.2, lambda: ui.run_javascript(CLOCK_JS), once=True)
