"""Arayüzün görsel dili: koyu tema, renk kodları, kamera kutusu stilleri.

Koyu tema seçildi: canlı video uzun süre izlendiğinde açık zemin gözü yorar ve videonun
kontrastını düşürür. Renkler anlam taşır ve her yerde aynıdır:
- yeşil: çalışıyor, giriş,
- mavi: bilgi, çıkış,
- sarı: dikkat (bağlantı bekleniyor),
- kırmızı: alarm (hata, kamera kaydı).
"""

from __future__ import annotations

from nicegui import ui

COLORS = {
    "bg": "#0F172A",
    "panel": "#1E293B",
    "panel2": "#172036",
    "border": "#334155",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "ok": "#22C55E",
    "info": "#38BDF8",
    "warn": "#FACC15",
    "alarm": "#F87171",
}
LEVEL_COLORS = {
    "ok": COLORS["ok"],
    "info": COLORS["info"],
    "warning": COLORS["warn"],
    "alarm": COLORS["alarm"],
}
STATUS_STYLE = {  # durum -> (renk, Türkçe etiket)
    "çalışıyor": (COLORS["ok"], "CANLI"),
    "açılıyor": (COLORS["warn"], "AÇILIYOR"),
    "bağlantı bekleniyor": (COLORS["warn"], "BAĞLANTI YOK"),
    "hata": (COLORS["alarm"], "HATA"),
    "bitti": (COLORS["muted"], "BİTTİ"),
    "durdu": (COLORS["muted"], "DURDU"),
}

CSS = f"""
body, .q-layout, .q-page-container {{ background: {COLORS["bg"]}; color: {COLORS["text"]}; }}
.fr-header {{ background: {COLORS["panel2"]} !important;
  border-bottom: 1px solid {COLORS["border"]}; }}
.fr-drawer {{ background: {COLORS["panel2"]} !important; }}
.fr-card {{ background: {COLORS["panel"]}; border-radius: 14px; padding: 14px 16px; }}
.fr-muted {{ color: {COLORS["muted"]}; }}
.fr-title {{ font-size: 20px; font-weight: 700; }}
.fr-metric-value {{ font-size: 24px; font-weight: 700; line-height: 1.15; white-space: nowrap; }}
.fr-metric-label {{ font-size: 11px; color: {COLORS["muted"]}; text-transform: uppercase;
  letter-spacing: .07em; }}
.fr-nav-item {{ border-radius: 10px; margin: 2px 8px; color: {COLORS["muted"]}; }}
.fr-nav-item.active {{ background: rgba(56,189,248,.14); color: {COLORS["info"]}; }}

.cam-grid {{ display: grid; gap: 12px; width: 100%; }}
.tile {{ position: relative; background: #020617; border-radius: 12px; overflow: hidden;
  aspect-ratio: 16 / 9; }}
.tile .fr-video, .tile .fr-video img {{ width: 100%; height: 100%; object-fit: contain; }}
.tile.offline .fr-video {{ filter: grayscale(1) brightness(.3); }}
.tile.big {{ width: 100%; aspect-ratio: auto; height: calc(100vh - 250px); min-height: 320px; }}
.tile-bar {{ position: absolute; left: 8px; right: 8px; display: flex; align-items: center;
  gap: 8px; padding: 4px 10px; border-radius: 8px; font-size: 12px;
  background: rgba(15,23,42,.55); backdrop-filter: blur(6px); }}
.tile-top {{ top: 8px; }}
.tile-bottom {{ bottom: 8px; flex-wrap: wrap; }}
.tile-tools {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
  opacity: 0; transition: opacity .15s; display: flex; gap: 6px; padding: 6px 8px;
  border-radius: 12px; background: rgba(15,23,42,.6); backdrop-filter: blur(6px); }}
.tile:hover .tile-tools {{ opacity: 1; }}
.tile-center {{ position: absolute; inset: 0; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 6px; color: {COLORS["muted"]}; }}
.tile.alarm {{ box-shadow: 0 0 0 2px {COLORS["alarm"]}, 0 0 22px rgba(248,113,113,.55);
  animation: fr-pulse 1.4s ease-in-out infinite; }}
.tile.warn {{ box-shadow: 0 0 0 2px {COLORS["warn"]}; }}
@keyframes fr-pulse {{ 50% {{ box-shadow: 0 0 0 2px {COLORS["alarm"]},
  0 0 6px rgba(248,113,113,.15); }} }}
.live-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.live-dot.on {{ animation: fr-blink 1.2s infinite; }}
@keyframes fr-blink {{ 50% {{ opacity: .25; }} }}
.fr-feed-item {{ border-left: 3px solid; padding: 6px 10px; margin: 0 0 6px 0;
  background: {COLORS["panel"]}; border-radius: 6px; font-size: 13px; }}
.fr-metrics {{ display: grid; gap: 12px; width: 100%;
  grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); }}
.fr-row {{ background: {COLORS["panel"]}; border-radius: 12px; padding: 10px 14px; }}
"""


def apply_theme() -> None:
    """Her tarayıcı bağlantısında (istemci) çağrılır."""
    ui.dark_mode(True)
    ui.colors(
        primary=COLORS["info"],
        positive=COLORS["ok"],
        warning=COLORS["warn"],
        negative=COLORS["alarm"],
        dark=COLORS["panel"],
        dark_page=COLORS["bg"],
    )
    ui.add_css(CSS)


def metric_card(label: str, icon: str) -> tuple[ui.label, ui.label]:
    """Durum kartı: (değer etiketi, alt satır etiketi) döndürür."""
    with ui.element("div").classes("fr-card"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.icon(icon, size="18px").classes("fr-muted")
            ui.label(label).classes("fr-metric-label")
        value = ui.label("–").classes("fr-metric-value mt-1")
        sub = ui.label("").classes("text-xs fr-muted")
    return value, sub


def human_bytes(n: int | None) -> str:
    if n is None:
        return "–"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
