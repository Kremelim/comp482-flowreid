"""Kamera kayması izleme: canlı kareyi, kapılar çizilirken alınan referans kareyle kıyaslar.

Neden (v0.2 ilk sokak testi): Telefon 52. saniyede ~31 px kaydı ve öyle kaldı. Kapı ekran
koordinatında durduğu için zemine göre 31 px yer değiştirdi; bu, histerezis bandının (15 px)
iki katı. Sayım sessizce bozulur; kullanıcının bunu görmesi gerekir (K-025).

Yöntem: köşe noktası eşleme + RANSAC.
1. Referans karede ve yeni karede ORB köşe noktaları bulunur (her nokta çevresinin 256 bitlik
   bir "parmak izi"yle).
2. Parmak izleri birbirine en çok benzeyen nokta çiftleri eşlenir.
3. RANSAC, çiftlerin çoğunluğunu açıklayan tek bir hareketi (öteleme + küçük dönme/ölçek)
   bulur. Yürüyen insanların üstündeki noktalar bu hareketle uyuşmaz ve "aykırı" sayılıp
   dışarıda kalır; uyuşan ("inlier") noktalar duvar, yol, zemin gibi sabit yüzeylerdendir.
4. Görüntü merkezinin ne kadar yer değiştirdiği = kamera kayması.

İlk denediğimiz faz korelasyonu kalabalık ve düz zeminli sahnede (people-walking) kareden kareye
7 ile 880 px arasında savruldu: sinyal yürüyen insanlardan geliyordu. Köşe eşleme aynı sahnede
kameranın gerçek yavaş kaymasını (11 → 33 px) izledi; telefon kayıtlarında da daha kararlı
(K-025'teki tablo).

Tek bir ölçüm yanılabilir (geçen bir otobüs, az nokta). Bu yüzden uyarı, son
``confirm_checks`` geçerli ölçümün hepsi eşiği aşınca açılır ve gösterilen değer bu ölçümlerin
ortancasıdır. Yeterince uyuşan nokta yoksa ölçüm "geçersiz" sayılır ve durumu değiştirmez.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import cv2
import numpy as np

from flowreid.config import MonitorConfig


@dataclass(frozen=True)
class ShiftStatus:
    t: float
    dx: float  # piksel, özgün (döndürülmüş) kare ölçeğinde; son ölçüm
    dy: float
    magnitude: float  # son geçerli ölçümlerin ortancası (gösterilen değer)
    inliers: int  # hareketle uyuşan nokta sayısı (güven)
    alarm: bool


class ShiftMonitor:
    def __init__(self, reference_bgr: np.ndarray, cfg: MonitorConfig) -> None:
        self.cfg = cfg
        self.size = reference_bgr.shape[:2]
        self._scale = min(1.0, cfg.shift_work_width / reference_bgr.shape[1])
        self._orb = cv2.ORB_create(nfeatures=cfg.shift_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        ref = self._prepare(reference_bgr)
        self._ref_kp, self._ref_desc = self._orb.detectAndCompute(ref, None)
        self._center = np.array([ref.shape[1] / 2, ref.shape[0] / 2, 1.0])
        self._next_t: float | None = None
        self._recent: collections.deque[float] = collections.deque(maxlen=cfg.shift_confirm_checks)
        self.last: ShiftStatus | None = None
        self.max_magnitude = 0.0
        self.alarms = 0  # uyarının kaç kez açıldığı
        self.invalid = 0  # yeterince nokta uyuşmadığı için geçersiz sayılan ölçümler

    def _prepare(self, image_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if self._scale < 1.0:
            s = self._scale
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return gray

    def measure(self, image_bgr: np.ndarray) -> tuple[float, float, int] | None:
        """(dx, dy, uyuşan nokta) ya da geçersizse None. Değerler özgün kare pikseli."""
        if self._ref_desc is None:
            return None
        kp, desc = self._orb.detectAndCompute(self._prepare(image_bgr), None)
        if desc is None:
            return None
        matches = self._matcher.match(self._ref_desc, desc)
        if len(matches) < self.cfg.shift_min_inliers:
            return None
        src = np.float32([self._ref_kp[m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        model, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if model is None or int(inliers.sum()) < self.cfg.shift_min_inliers:
            return None
        dx, dy = (model @ self._center - self._center[:2]) / self._scale
        return float(dx), float(dy), int(inliers.sum())

    def update(self, image_bgr: np.ndarray, t: float) -> ShiftStatus | None:
        """Kontrol zamanı geldiyse kıyaslar ve durumu döndürür; gelmediyse ya da geçersizse None."""
        if self._next_t is not None and t < self._next_t:
            return None
        self._next_t = t + self.cfg.shift_check_s
        if image_bgr.shape[:2] != self.size:
            return None  # farklı çözünürlük/döndürme: kıyas anlamsız
        result = self.measure(image_bgr)
        if result is None:
            self.invalid += 1
            return None
        dx, dy, inliers = result
        self._recent.append(float(np.hypot(dx, dy)))
        full = len(self._recent) == self._recent.maxlen
        alarm = full and min(self._recent) > self.cfg.shift_warn_px
        magnitude = float(np.median(self._recent))
        if alarm and (self.last is None or not self.last.alarm):
            self.alarms += 1
        self.max_magnitude = max(self.max_magnitude, magnitude)
        self.last = ShiftStatus(t, dx, dy, magnitude, inliers, alarm)
        return self.last
