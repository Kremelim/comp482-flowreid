"""MOT17 eğitim dizilerini okuma (motchallenge.net, CC BY-NC-SA 3.0, ticari olmayan kullanım).

Klasör yapısı: ``<kök>/<dizi>/{seqinfo.ini, img1/000001.jpg…, gt/gt.txt}``.

``gt.txt`` satırı: ``kare, kimlik, x, y, w, h, dikkate_al, sınıf, görünürlük``
- sınıf 1 = yaya. Değerlendirmede yalnızca ``sınıf == 1 ve dikkate_al == 1`` satırları
  "gerçek kişi" sayılır.
- 2 (araçtaki kişi), 7 (duran kişi), 8 (dikkat dağıtıcı), 12 (yansıma) "yok sayılacak"
  kutulardır: bunlarla eşleşen tespit ne doğru ne yanlış sayılır.
"""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

GT_COLUMNS = ["frame", "id", "x", "y", "w", "h", "consider", "cls", "vis"]
PEDESTRIAN = 1
IGNORE_CLASSES = {2, 7, 8, 12}
# Kamerası sabit olan diziler: kapı sayımı yalnız sabit kamerada anlamlı.
STATIC_SEQUENCES = ("MOT17-02", "MOT17-04", "MOT17-09")


@dataclass(frozen=True)
class MotSequence:
    name: str
    root: Path
    fps: float
    length: int
    width: int
    height: int
    img_ext: str = ".jpg"

    @property
    def img_dir(self) -> Path:
        return self.root / "img1"

    @property
    def gt_path(self) -> Path:
        return self.root / "gt" / "gt.txt"

    def image_path(self, frame: int) -> Path:
        """``frame`` 1'den başlar (MOT kuralı)."""
        return self.img_dir / f"{frame:06d}{self.img_ext}"


def read_sequence(seq_dir: str | Path) -> MotSequence:
    seq_dir = Path(seq_dir)
    ini = configparser.ConfigParser()
    if not ini.read(seq_dir / "seqinfo.ini", encoding="utf-8"):
        raise FileNotFoundError(f"seqinfo.ini yok: {seq_dir}")
    s = ini["Sequence"]
    return MotSequence(
        name=s.get("name", seq_dir.name),
        root=seq_dir,
        fps=float(s["frameRate"]),
        length=int(s["seqLength"]),
        width=int(s["imWidth"]),
        height=int(s["imHeight"]),
        img_ext=s.get("imExt", ".jpg"),
    )


def list_sequences(root: str | Path, names: list[str] | None = None) -> list[MotSequence]:
    root = Path(root)
    dirs = sorted(d for d in root.iterdir() if (d / "seqinfo.ini").is_file())
    seqs = [read_sequence(d) for d in dirs]
    if names:
        seqs = [s for s in seqs if s.name in names]
    if not seqs:
        raise FileNotFoundError(f"MOT dizisi bulunamadı: {root} {names or ''}")
    return seqs


def load_gt(seq: MotSequence) -> pd.DataFrame:
    df = pd.read_csv(seq.gt_path, header=None, names=GT_COLUMNS)
    return df.astype({"frame": int, "id": int, "consider": int, "cls": int})


def split_gt(gt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(gerçek yayalar, yok sayılacak kutular) olarak ikiye böler."""
    is_ped = (gt["cls"] == PEDESTRIAN) & (gt["consider"] == 1)
    is_ignore = gt["cls"].isin(IGNORE_CLASSES) | ((gt["cls"] == PEDESTRIAN) & (gt["consider"] == 0))
    return gt[is_ped], gt[is_ignore]
