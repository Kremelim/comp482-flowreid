"""Kareler üzerine çizim: kutular ve sol üstte bilgi satırları."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

BOX_COLOR = (0, 200, 255)  # BGR: turuncu-sarı
TEXT_COLOR = (255, 255, 255)


def draw_detections(image: np.ndarray, detections: sv.Detections, scale: float = 1.0) -> np.ndarray:
    """Kutuları çizer. ``scale``: kutular özgün karede, ``image`` küçültülmüşse ölçek oranı."""
    out = image.copy()
    conf = detections.confidence if detections.confidence is not None else [None] * len(detections)
    boxes = (detections.xyxy * scale).astype(int)
    for (x1, y1, x2, y2), score in zip(boxes, conf, strict=True):
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)
        if score is not None:
            label = f"{score:.2f}"
            cv2.putText(
                out,
                label,
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                BOX_COLOR,
                1,
                cv2.LINE_AA,
            )
    return out


def draw_hud(image: np.ndarray, lines: list[str]) -> np.ndarray:
    y = 20
    for line in lines:
        (w, h), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (6, y - h - 4), (12 + w, y + 4), (0, 0, 0), -1)
        cv2.putText(image, line, (9, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)
        y += h + 10
    return image


def track_color(track_id: int) -> tuple[int, int, int]:
    """Her kimliğe sabit, birbirinden ayırt edilebilir bir renk (altın oran adımıyla ton)."""
    hue = int((track_id * 0.618033988749895 % 1.0) * 179)
    hsv = np.uint8([[[hue, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_tracks(image: np.ndarray, tracks: sv.Detections, scale: float = 1.0) -> np.ndarray:
    """İz kutularını kimliğe özgü renkte çizer; etiket "#kimlik"."""
    out = image.copy()
    if len(tracks) == 0 or tracks.tracker_id is None:
        return out
    boxes = (tracks.xyxy * scale).astype(int)
    for (x1, y1, x2, y2), tid in zip(boxes, tracks.tracker_id, strict=True):
        color = track_color(int(tid))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.circle(out, ((x1 + x2) // 2, y2), 3, color, -1)  # sayımda kullanılan ayak noktası
        cv2.putText(
            out,
            f"#{tid}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


CROSSING_COLORS = {"in": (94, 197, 34), "out": (248, 189, 56)}  # BGR: arayüzdeki yeşil / mavi


def draw_crossings(
    image: np.ndarray, tracks: sv.Detections, recent: dict[int, str], scale: float = 1.0
) -> np.ndarray:
    """Az önce kapıdan geçen izleri vurgular: kalın kutu ve üstünde "GIRIS #id" etiketi.

    ``recent``: iz kimliği -> yön ("in"/"out"). Kayıt oynatıcıda bir olaya atlayınca kimin
    geçtiği bu vurgudan anlaşılır.
    """
    if not recent or len(tracks) == 0 or tracks.tracker_id is None:
        return image
    boxes = (tracks.xyxy * scale).astype(int)
    for (x1, y1, x2, y2), tid in zip(boxes, tracks.tracker_id, strict=True):
        direction = recent.get(int(tid))
        if direction is None:
            continue
        color = CROSSING_COLORS[direction]
        cv2.rectangle(image, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, 4)
        label = f"{'GIRIS' if direction == 'in' else 'CIKIS'} #{tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(0, y1 - th - 14)
        cv2.rectangle(image, (x1 - 3, top), (x1 + tw + 7, top + th + 10), color, -1)
        cv2.putText(
            image, label, (x1 + 2, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (15, 23, 42), 2, cv2.LINE_AA,
        )  # fmt: skip
    return image


def draw_gates(image: np.ndarray, counter, scale: float = 1.0) -> np.ndarray:
    """Kapı çizgilerini, "içeri" tarafını gösteren oku ve sayaçları çizer."""
    for gate in counter.gates:
        p1 = tuple((gate.p1 * scale).astype(int))
        p2 = tuple((gate.p2 * scale).astype(int))
        cv2.line(image, p1, p2, (0, 0, 255), 2)
        mid = (gate.p1 + gate.p2) / 2
        normal = np.array([-(gate.p2 - gate.p1)[1], (gate.p2 - gate.p1)[0]])
        normal = normal / np.linalg.norm(normal) * 40 * gate.in_side
        tip = tuple(((mid + normal) * scale).astype(int))
        cv2.arrowedLine(image, tuple((mid * scale).astype(int)), tip, (0, 255, 0), 2, tipLength=0.4)
        label = f"{gate.gate.name} in={gate.counts['in']} out={gate.counts['out']}"
        cv2.putText(
            image,
            label,
            (p1[0] + 5, p1[1] + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return image


def draw_zones(image: np.ndarray, zones: list, scale: float = 1.0) -> np.ndarray:
    """Yoksay bölgelerini yarı saydam gri çokgen ve adıyla çizer."""
    if not zones:
        return image
    polys = [(np.asarray(z.polygon) * scale).astype(np.int32) for z in zones]
    overlay = image.copy()
    cv2.fillPoly(overlay, polys, (128, 128, 128))
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, dst=image)
    for zone, pts in zip(zones, polys, strict=True):
        cv2.polylines(image, [pts], True, (200, 200, 200), 1, cv2.LINE_AA)
        x, y = pts.min(axis=0)
        cv2.putText(
            image, f"yoksay: {zone.name}", (int(x) + 3, int(y) + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA,
        )  # fmt: skip
    return image


_OPEN_WINDOWS: set[str] = set()
# Pencerenin ekranda kaplayabileceği en büyük alan (piksel). Döndürülmüş dik görüntü 1280 px
# boyunda olabiliyor; laptop ekranından taşmasın. Görüntünün kendisi küçültülmez, yalnız pencere.
WINDOW_MAX_SIZE = (1280, 900)


def fit_window(title: str, width: int, height: int) -> None:
    """Pencereyi en-boy oranını koruyarak ekrana sığacak boyuta getirir.

    WINDOW_NORMAL pencerede OpenCV fare koordinatlarını görüntü pikseline çevirir; pencere
    küçülse de tıklamalar doğru yere düşer.
    """
    s = min(1.0, WINDOW_MAX_SIZE[0] / width, WINDOW_MAX_SIZE[1] / height)
    cv2.resizeWindow(title, round(width * s), round(height * s))


def open_window(title: str, width: int | None = None, height: int | None = None) -> None:
    """Pencereyi bir kez oluşturur, boyutlandırılabilir yapar ve öne getirir.

    Windows, konsoldan açılan yeni pencereyi çoğu zaman diğer pencerelerin arkasında bırakır
    (v0.2'de görüntü penceresi açıldığı hâlde görünmedi). En üstte tutma (topmost) bunu çözer.
    """
    if title in _OPEN_WINDOWS:
        return
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    if width and height:
        fit_window(title, width, height)
    try:
        cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    except (cv2.error, AttributeError):  # eski OpenCV ya da desteklemeyen arka uç
        pass
    _OPEN_WINDOWS.add(title)


def show(title: str, image: np.ndarray) -> None:
    open_window(title, image.shape[1], image.shape[0])
    cv2.imshow(title, image)


def close_windows() -> None:
    cv2.destroyAllWindows()
    _OPEN_WINDOWS.clear()
