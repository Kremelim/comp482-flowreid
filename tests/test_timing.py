from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from flowreid.sources import FileSource
from flowreid.sources.timing import timing_report

from conftest import SYNTH_FPS, SYNTH_FRAMES


def write_vfr_video(path: Path, pts_ms: list[int]) -> Path:
    """Kare aralıkları düzensiz (VFR) bir video: telefonun karanlıkta yaptığını taklit eder."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        for i, pts in enumerate(pts_ms):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), (i * 20) % 255, dtype=np.uint8), format="rgb24"
            )
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_constant_frame_rate_video(synthetic_video: Path) -> None:
    r = timing_report(synthetic_video)
    assert r.frames == SYNTH_FRAMES
    assert r.is_vfr is False
    assert r.max_drift_s == pytest.approx(0.0, abs=1e-3)
    assert r.duration_pts_s == pytest.approx(SYNTH_FRAMES / SYNTH_FPS, abs=0.01)


def test_variable_frame_rate_video_is_detected(tmp_path: Path) -> None:
    # 20 kare 33 ms arayla, sonra 20 kare 66 ms arayla (ışık azalınca kare hızı yarıya iner)
    pts = [i * 33 for i in range(20)] + [19 * 33 + (k + 1) * 66 for k in range(20)]
    path = write_vfr_video(tmp_path / "vfr.mp4", pts)
    r = timing_report(path)
    assert r.frames == 40
    assert r.is_vfr is True
    assert r.max_drift_s > 0.3  # i/fps varsayımı saniyenin üçte biri kadar yanılıyor

    # FileSource dosyadaki PTS'leri birebir verir. Kodlayıcı zamanları 1/30 sn'lik adımlara
    # yuvarladığı için beklenen değer yazdığımız ms'ler değil, dosyadaki paket PTS'leridir.
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        packet_pts = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
        expected = [(p - packet_pts[0]) * float(stream.time_base) for p in packet_pts]
    stamps = [f.t for f in FileSource(path)]
    assert stamps == pytest.approx(expected, abs=1e-6)
    # Dosyanın "ortalama FPS"i toplam süreden hesaplandığı için i/fps hatası sonda küçüktür;
    # asıl hata, kare hızının değiştiği ortadaki bölgede ortaya çıkar.
    errors = [abs(t - i / r.nominal_fps) for i, t in enumerate(stamps)]
    assert errors[-1] < 0.05
    assert max(errors) > 0.25
