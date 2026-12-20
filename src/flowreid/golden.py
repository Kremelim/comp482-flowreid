"""Altın klipler: kodu değiştirdikçe sonuçların sessizce bozulmadığını yakalayan regresyon seti.

Bir klip bir kez ölçülür ve beklenen değerler ``tests/golden/manifest.yaml`` dosyasına
dondurulur (manifest git'te, videonun kendisi ``data/golden/`` altında yerelde durur).
Klip her makinede aynı olsun diye SHA-256 özeti de saklanır.

v0.1'de beklenen değerler tespit düzeyinde (kare başına ortalama kişi, kişi görülen kare
oranı). v0.2'den itibaren elle sayılmış giriş/çıkış sayıları eklenecek.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from flowreid.config import DetectorConfig, find_project_root
from flowreid.detect import Detector
from flowreid.sources import FileSource

MANIFEST_RELATIVE = Path("tests/golden/manifest.yaml")
DEFAULT_TOLERANCE = {"mean_persons_rel": 0.10, "person_ratio_abs": 0.05}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def measure_clip(clip: Path, detector: Detector, frames: int) -> dict[str, float]:
    persons = with_person = n = 0
    for frame in FileSource(clip, max_frames=frames):
        k = len(detector.detect(frame.image))
        persons += k
        with_person += int(k > 0)
        n += 1
    if n == 0:
        raise ValueError(f"Klipten kare okunamadı: {clip}")
    return {
        "frames": n,
        "mean_persons_per_frame": round(persons / n, 4),
        "frames_with_person_ratio": round(with_person / n, 4),
    }


def load_manifest(root: Path | None = None) -> list[dict[str, Any]]:
    path = (root or find_project_root()) / MANIFEST_RELATIVE
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(data.get("clips", []))


def save_manifest(entries: list[dict[str, Any]], root: Path | None = None) -> Path:
    path = (root or find_project_root()) / MANIFEST_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Altın klip manifesti — flowreid golden add ile güncellenir, elle de düzenlenebilir.\n"
        "# Videolar git'e girmez: clip yolu proje köküne göredir (data/golden/...).\n"
    )
    body = yaml.safe_dump({"clips": entries}, allow_unicode=True, sort_keys=False)
    path.write_text(header + body, encoding="utf-8")
    return path


def make_entry(
    name: str,
    clip: Path,
    frames: int,
    det_cfg: DetectorConfig,
    detector: Detector,
    root: Path | None = None,
    note: str = "",
) -> dict[str, Any]:
    root = root or find_project_root()
    stats = measure_clip(clip, detector, frames)
    try:
        rel = clip.resolve().relative_to(root.resolve())
    except ValueError:
        rel = clip
    return {
        "name": name,
        "clip": rel.as_posix(),
        "sha256": sha256_file(clip),
        "frames": stats["frames"],
        # Ölçüm koşullarını tam dondur: aynı klip + aynı tespit ayarları = aynı beklenen değer.
        "detector": det_cfg.model_dump(
            include={"model", "threshold", "person_only", "optimize", "max_input_side"}
        ),
        "expected": {
            "mean_persons_per_frame": stats["mean_persons_per_frame"],
            "frames_with_person_ratio": stats["frames_with_person_ratio"],
        },
        "tolerance": dict(DEFAULT_TOLERANCE),
        "note": note,
    }


def compare(entry: dict[str, Any], measured: dict[str, float]) -> list[str]:
    """Toleransı aşan her ölçüm için bir hata mesajı döndürür (boş liste = geçti)."""
    errors = []
    exp, tol = entry["expected"], entry.get("tolerance", DEFAULT_TOLERANCE)
    mp_exp, mp = exp["mean_persons_per_frame"], measured["mean_persons_per_frame"]
    if abs(mp - mp_exp) > tol["mean_persons_rel"] * max(mp_exp, 1e-6):
        errors.append(f"kare başı kişi: beklenen {mp_exp}, ölçülen {mp}")
    r_exp, r = exp["frames_with_person_ratio"], measured["frames_with_person_ratio"]
    if abs(r - r_exp) > tol["person_ratio_abs"]:
        errors.append(f"kişi görülen kare oranı: beklenen {r_exp}, ölçülen {r}")
    return errors
