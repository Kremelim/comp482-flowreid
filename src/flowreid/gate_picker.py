"""Fareyle kapı çizme aracı (``flowreid gate-pick``).

Pencerede sırayla üç noktaya tıklanır:
1. kapının ilk ucu (P1), 2. ikinci ucu (P2), 3. kapının "içeri" tarafında herhangi bir nokta.
Tuşlar: Enter / s = kaydet, r = baştan başla, d = görüntüyü 90° saat yönünde döndür,
Esc / q = iptal.

Görüntü yan geliyorsa (telefon dik tutulmuşsa) önce ``d`` ile düzeltilir, sonra çizilir.
Seçilen döndürme sahne dosyasına ``rotate`` olarak yazılır ve ``run`` onu kendiliğinden
uygular. Koordinatlar döndürülmüş, özgün boyuttaki karede kaydedilir (pencere küçültülmüş
olsa bile). Dosya zaten varsa kapı ona eklenir; aynı adlı kapı varsa yenisiyle değiştirilir.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from flowreid.config import GateConfig, SceneConfig, load_scene, reference_path, save_scene
from flowreid.imaging import downscale, rotate
from flowreid.sources import open_source
from flowreid.viz import close_windows, fit_window, open_window

WINDOW = "flowreid gate-pick (1:P1 2:P2 3:iceri | Enter kaydet, r sifirla, d dondur, Esc iptal)"


def _grab_frame(source_spec: str, frame_no: int) -> np.ndarray:
    frame = None
    for f in open_source(source_spec, max_frames=frame_no + 1, duration_s=30):
        frame = f.image
        if f.index >= frame_no:
            break
    if frame is None:
        raise RuntimeError(f"Kaynaktan kare okunamadı: {source_spec}")
    return frame


def save_gate(
    path: Path, gate: GateConfig, rotate_deg: int = 0, reference: str | None = None
) -> Path:
    scene = load_scene(path) if path.is_file() else SceneConfig()
    others = [g for g in scene.gates if g.name != gate.name]
    if others and scene.rotate != rotate_deg:
        # Diğer kapılar başka bir döndürmede çizildi; tek dosyada iki döndürme olamaz.
        names = ", ".join(g.name for g in others)
        raise ValueError(
            f"{path} içindeki kapılar ({names}) {scene.rotate}° döndürmeyle çizildi, bu kapı "
            f"{rotate_deg}° ile. Aynı döndürmeyi kullan ya da yeni bir sahne dosyası aç."
        )
    update: dict = {"gates": [*others, gate], "rotate": rotate_deg}
    if reference is not None:
        update["reference_image"] = reference
    return save_scene(path, scene.model_copy(update=update))


def pick_gate(
    source_spec: str, out: Path, name: str, frame_no: int = 0, rotate_deg: int | None = None
) -> Path | None:
    raw = _grab_frame(source_spec, frame_no)
    if rotate_deg is None:  # verilmediyse dosyadaki döndürmeyle başla (kapı yeniden çiziliyorsa)
        rotate_deg = load_scene(out).rotate if out.is_file() else 0
    canvas, scale = downscale(rotate(raw, rotate_deg), 1280)
    points: list[tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 3:
            points.append((x / scale, y / scale))

    open_window(WINDOW, canvas.shape[1], canvas.shape[0])
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            vis = canvas.copy()
            pts = [(int(px * scale), int(py * scale)) for px, py in points]
            for i, p in enumerate(pts):
                cv2.circle(vis, p, 6, (0, 255, 0) if i == 2 else (0, 0, 255), -1)
            if len(pts) >= 2:
                cv2.line(vis, pts[0], pts[1], (0, 0, 255), 2)
            label = f"dondurme {rotate_deg} derece (d: +90)"
            cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(WINDOW, vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                return None
            if key == ord("r"):
                points.clear()
            if key == ord("d"):
                # Döndürünce eski tıklamalar başka yere düşer; noktalar sıfırlanır.
                rotate_deg = (rotate_deg + 90) % 360
                canvas, scale = downscale(rotate(raw, rotate_deg), 1280)
                points.clear()
                fit_window(WINDOW, canvas.shape[1], canvas.shape[0])
            if key in (13, ord("s")) and len(points) == 3:
                gate = GateConfig(name=name, p1=points[0], p2=points[1], in_point=points[2])
                # Kapının çizildiği kare saklanır; canlıda kamera kayması buna göre ölçülür.
                ref = reference_path(out)
                ref.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(ref), rotate(raw, rotate_deg))
                return save_gate(out, gate, rotate_deg, reference=ref.name)
    finally:
        close_windows()
