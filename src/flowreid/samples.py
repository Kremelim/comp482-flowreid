"""Geliştirme için örnek videolar.

Roboflow'un supervision paketiyle dağıttığı demo videoları (MD5 doğrulamalı indirilir).
Yalnızca yerel geliştirme ve duman testi (smoke test) içindir; lisansları belirsiz olduğu
için rapora ya da ürüne konmaz. Ölçüm için GT'li veri setlerini kullanacağız (bkz. docs/PLAN.md).
"""

from __future__ import annotations

from pathlib import Path

SAMPLE_VIDEOS = {
    "people-walking": "PEOPLE_WALKING",  # yürüyen kalabalık, yukarıdan açı
    "subway": "SUBWAY",  # metro istasyonu
    "grocery-store": "GROCERY_STORE",  # market içi
    "market-square": "MARKET_SQUARE",  # açık alan
}


def download_sample_image(directory: Path) -> Path:
    """Kalabalık bir yaya fotoğrafı: tespit edicinin gerçekten kişi bulduğunu sınamak için."""
    from supervision.assets import ImageAssets, download_assets

    directory.mkdir(parents=True, exist_ok=True)
    return Path(download_assets(ImageAssets.PEOPLE_WALKING, directory=directory))


def download_samples(names: list[str], directory: Path) -> list[Path]:
    from supervision.assets import VideoAssets, download_assets

    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        if name not in SAMPLE_VIDEOS:
            raise KeyError(f"Bilinmeyen örnek: {name} (seçenekler: {sorted(SAMPLE_VIDEOS)})")
        asset = getattr(VideoAssets, SAMPLE_VIDEOS[name])
        paths.append(Path(download_assets(asset, directory=directory)))
    return paths
