"""Bir video dosyasının kare zamanlamasını inceler: sabit mi, değişken kare hızı (VFR) mı?

Telefonlar ışığa ve işlemci yüküne göre kare aralığını değiştirir (ör. 33 ms yerine 50 ms).
Bu rapor, zamanı ``kare_no / fps`` ile hesaplasaydık ne kadar yanılacağımızı sayıyla gösterir.
Kareleri çözmez, yalnızca paketlerin PTS'lerini okur; uzun videoda da hızlıdır.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass(frozen=True)
class TimingReport:
    frames: int
    nominal_fps: float | None
    duration_pts_s: float  # PTS'lerden: son kare - ilk kare + bir kare aralığı
    duration_index_s: float | None  # kare_sayısı / nominal_fps
    dt_min_ms: float
    dt_median_ms: float
    dt_max_ms: float
    max_drift_s: float  # max_i |t_i - i / fps|: i/fps varsayımının en büyük hatası
    is_vfr: bool


def timing_report(path: str | Path, vfr_tolerance: float = 0.1) -> TimingReport:
    """``vfr_tolerance``: kare aralıklarının medyana göre bağıl yayılımı bunu aşarsa VFR sayılır."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        time_base = stream.time_base
        rate = stream.average_rate or stream.guessed_rate
        fps = float(rate) if rate else None
        pts = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
    if len(pts) < 2:
        raise ValueError(f"Zamanlama için en az 2 kare gerekir: {path}")
    t = (np.asarray(pts, dtype=np.float64) - pts[0]) * float(time_base)
    dt = np.diff(t)
    dt_median = float(np.median(dt))
    # Tek tük sıçramalar yerine genel yayılıma bak: %5–%95 aralığı / medyan
    spread = float(np.percentile(dt, 95) - np.percentile(dt, 5)) / max(dt_median, 1e-9)
    drift = float(np.max(np.abs(t - np.arange(len(t)) / fps))) if fps else 0.0
    return TimingReport(
        frames=len(t),
        nominal_fps=fps,
        duration_pts_s=float(t[-1] + dt_median),
        duration_index_s=len(t) / fps if fps else None,
        dt_min_ms=float(dt.min() * 1000),
        dt_median_ms=dt_median * 1000,
        dt_max_ms=float(dt.max() * 1000),
        max_drift_s=drift,
        is_vfr=spread > vfr_tolerance,
    )
