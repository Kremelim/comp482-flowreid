from pathlib import Path

import numpy as np

from flowreid.outputs import AnnotatedVideoWriter


def _img() -> np.ndarray:
    return np.zeros((16, 16, 3), dtype=np.uint8)


def test_writer_fills_gaps_when_processing_is_slow(tmp_path: Path) -> None:
    w = AnnotatedVideoWriter(tmp_path / "a.mp4", fps=10)
    w.write(_img(), 0.0)
    w.write(_img(), 0.5)  # arada 4 kare kaçırıldı -> son kare tekrarlanarak doldurulur
    w.close()
    assert w.frames_written == 6  # sıra 0 … 5


def test_writer_skips_frames_when_processing_is_fast(tmp_path: Path) -> None:
    w = AnnotatedVideoWriter(tmp_path / "b.mp4", fps=10)
    for t in (0.0, 0.01, 0.02, 0.1):  # aynı 100 ms'lik dilime üç kare
        w.write(_img(), t)
    w.close()
    assert w.frames_written == 2


def test_writer_caps_long_gaps(tmp_path: Path) -> None:
    w = AnnotatedVideoWriter(tmp_path / "c.mp4", fps=10, max_gap_s=1.0)
    w.write(_img(), 0.0)
    w.write(_img(), 60.0)  # 1 dk'lık kopukluk en fazla 1 sn doldurulur
    w.close()
    assert w.frames_written == 1 + 10


def test_raw_writer_keeps_live_timestamps(tmp_path) -> None:
    # Canlıdaki düzensiz aralıklar (ağdan paket halinde gelen kareler) dosyada korunmalı.
    import numpy as np

    from flowreid.outputs import RawVideoWriter
    from flowreid.sources import FileSource

    # İlk kare 0'a çekilir. 40 kare: kodlayıcı paketleri yazma sırasında da üretsin (yalnız
    # kapanışta değil); zaman tabanı hatası ancak o durumda ortaya çıkıyordu.
    gaps = [0.033, 0.001, 0.066, 0.150, 0.001, 0.033, 0.040, 0.020]
    stamps = [3.2 + sum(gaps[j % len(gaps)] for j in range(i)) for i in range(40)]
    path = tmp_path / "raw.mp4"
    writer = RawVideoWriter(path)
    for i, t in enumerate(stamps):
        image = np.full((121, 161, 3), 5 * i, dtype=np.uint8)  # tek kenar: kırpılmalı
        writer.write(image, t)
    writer.close()
    frames = list(FileSource(path))
    assert len(frames) == len(stamps)
    assert frames[0].image.shape == (120, 160, 3)
    for frame, t in zip(frames, stamps, strict=True):
        assert abs(frame.t - (t - stamps[0])) <= 0.0011
    means = [f.image.mean() for f in frames]
    assert all(b > a for a, b in zip(means, means[1:], strict=False))  # sıra bozulmadı
