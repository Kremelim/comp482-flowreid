"""Konsol çıktısını okunur tutmak.

Üçüncü taraf kütüphaneler (torch.jit, rfdetr, transformers) her açılışta onlarca zararsız
uyarı basıyor; asıl sonucu gömüyorlar. Burada yalnızca **bilinen ve zararsız** olanları
susturuyoruz. Hepsini görmek için: ``flowreid --verbose <komut>``.

Susturulanlar ve neden zararsız oldukları:
- ``TracerWarning: Converting a tensor to a Python boolean``: ``optimize: true`` iken model
  ``torch.jit.trace`` ile sabit bir girdi boyutuna derleniyor. Bu uyarı, derlemenin başka
  boyutlara genellenmeyebileceğini söylüyor; biz hep aynı boyutu (ör. 512 px) kullanıyoruz.
- ``torch.jit.* is deprecated``: PyTorch'un gelecek sürümler için duyurusu, bugün çalışıyor.
- rf-detr ``not loading DINOv2 backbone weights``: yalnız omurganın ayrı ağırlığı
  yüklenmiyor; hemen ardından RF-DETR'nin tam ağırlığı (omurga dahil) yükleniyor.
- transformers ``loss_type=None``: eğitimle ilgili bir ayar; çıkarımda kullanılmıyor.
"""

from __future__ import annotations

import logging
import os
import warnings

log = logging.getLogger("flowreid")


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if verbose:
        return
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    # rfdetr kendi logger'ını ilk içe aktarılışta LOG_LEVEL ortam değişkenine göre kuruyor.
    os.environ.setdefault("LOG_LEVEL", "ERROR")
    warnings.filterwarnings("ignore", message=r".*Converting a tensor to a Python.*")
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.\w+` is deprecated.*")
    for name in ("rf-detr", "rfdetr", "transformers", "supervision"):
        logging.getLogger(name).setLevel(logging.ERROR)
