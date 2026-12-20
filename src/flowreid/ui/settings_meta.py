"""Arayüzden değiştirilebilen ayarlar: ne işe yaradıkları, artıları, eksileri, ölçümlerimiz.

Her ayar ``configs/*.yaml`` içindeki bir anahtardır (noktalı yol). Açıklamalardaki sayılar
kendi ölçümlerimiz (docs/kararlar.md). Yeni bir ayar eklerken buraya da yazılır; test, her
anahtarın ``RunConfig``/``SceneConfig``'te gerçekten var olduğunu denetler.

``apply``:
- ``model``: model yeniden yüklenince (bütün kameralar durmuşken),
- ``restart``: kamera bir sonraki başlatılışında,
- ``reload``: sayfa yenilenince.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

APPLY_TEXT = {
    "model": "Model yeniden yüklenince geçerli (kameralar durmuşken).",
    "restart": "Kamera bir sonraki başlatılışında geçerli.",
    "reload": "Sayfa yenilenince geçerli.",
}


@dataclass(frozen=True)
class Setting:
    key: str  # noktalı yol: "tracker.activation_threshold"
    label: str
    group: str
    what: str  # ne yapar
    plus: str  # artırınca / açınca ne kazanırsın
    minus: str  # ne kaybedersin
    kind: str  # "select" | "number" | "toggle"
    apply: str
    options: dict[Any, str] | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    note: str = ""  # ölçüm / öneri

    def help(self) -> str:
        parts = [self.what, f"Artısı: {self.plus}", f"Eksisi: {self.minus}"]
        if self.note:
            parts.append(self.note)
        parts.append(APPLY_TEXT[self.apply])
        return "\n".join(parts)


SETTINGS: list[Setting] = [
    # ------------------------------------------------------------------ model
    Setting(
        "detector.model",
        "Model boyu",
        "Model",
        "Kişi tespit modelinin büyüklüğü (RF-DETR).",
        "Büyük model kalabalıkta ve uzakta daha çok kişi bulur.",
        "Daha yavaş ve daha çok GPU belleği ister (laptopta 4 GB).",
        "select",
        "model",
        options={"nano": "nano", "small": "small", "medium": "medium", "large": "large"},
        note="Ölçüm: MOT17'de small AP 0,567, medium 0,582; fark küçük, small önerilir.",
    ),
    Setting(
        "detector.resolution",
        "Çözünürlük",
        "Model",
        "Model kareye kaç piksel çözünürlükte bakar.",
        "Uzak ve küçük kişileri belirgin şekilde daha iyi bulur.",
        "Biraz yavaşlatır; kişiler zaten büyükse fark etmez.",
        "select",
        "model",
        options={None: "modelin kendisi (512)", 640: "640", 768: "768", 960: "960"},
        note="Ölçüm: MOT17 AP 0,567 → 0,615 (768); sokak testinde güvenli tespit %22 → %61; "
        "laptopta kare başına ~2 ms.",
    ),
    Setting(
        "detector.optimize",
        "FP16 + derleme",
        "Model",
        "Modeli yarım hassasiyetle (FP16) ve derlenmiş çalıştırır.",
        "~%30 daha hızlı; tespit sayısı değişmedi.",
        "Model ilk açılışta ~20 sn daha geç hazır olur; CPU'da etkisiz.",
        "toggle",
        "model",
    ),
    # ------------------------------------------------------------------ takip
    Setting(
        "tracker.kind",
        "Takipçi",
        "Takip",
        "Kareler arasında kimliği taşıyan algoritma.",
        "BoT-SORT MOT17'de en iyi kimlik sürekliliğini verdi.",
        "Algoritmalar arasındaki fark küçük; değiştirmek sayıları değiştirir.",
        "select",
        "restart",
        options={"botsort": "BoT-SORT", "bytetrack": "ByteTrack", "ocsort": "OC-SORT"},
        note="Ölçüm (MOT17): sayım hatası BoT-SORT %26,9, ByteTrack %32,8, OC-SORT %32,8.",
    ),
    Setting(
        "tracker.input_threshold",
        "Takipçiye giren en düşük skor",
        "Takip",
        "Bu skorun altındaki kutular hiç dikkate alınmaz.",
        "Düşük tutmak, bir şeyin arkasında kalan kişinin izini koparmaz (2. tur eşleşme).",
        "Çok düşük: gürültü artar. Düşük skorlu kutu yeni iz başlatamaz, yalnız mevcut izi "
        "sürdürür.",
        "number",
        "restart",
        min=0.05,
        max=0.5,
        step=0.05,
    ),
    Setting(
        "tracker.high_conf_threshold",
        "1. tur eşiği",
        "Takip",
        "İzlerle önce eşleştirilen 'güvenilir' kutuların skoru.",
        "Yüksek: yanlış eşleşme azalır.",
        "Fazla yüksek: kişiler 2. tura kalır, kimlik değişimi artar.",
        "number",
        "restart",
        min=0.2,
        max=0.8,
        step=0.05,
        note="MOT17 taramasında 0,35 seçildi.",
    ),
    Setting(
        "tracker.activation_threshold",
        "Yeni iz eşiği",
        "Takip",
        "Yeni bir kişi (yeni numara) başlatmak için gereken skor.",
        "Düşürünce uzak/karanlık kişiler daha erken iz olur, köşedekiler de görünür.",
        "Düşürünce tabela, gölge gibi yanlış tespitler de iz olur ve sayımı bozar.",
        "number",
        "restart",
        min=0.2,
        max=0.9,
        step=0.05,
        note="Ölçüm: MOT17'de 0,40 sayım hatasını %43'e çıkardı, 0,50'de %24. Sabit yanlış "
        "tespitleri önce yoksay bölgesiyle ele.",
    ),
    Setting(
        "tracker.lost_buffer_s",
        "Kayıp tamponu (sn)",
        "Takip",
        "Görünmeyen bir kişinin numarası kaç saniye saklanır.",
        "Uzun: kısa kapanmada aynı numara korunur (sokak testinde 1,08 sn'lik kopma).",
        "Uzun: kişi gidip başkası gelirse numara karışabilir.",
        "number",
        "restart",
        min=0.5,
        max=5,
        step=0.5,
        note="Ölçüm: MOT17'de 1 ile 2 sn arasında fark yok.",
    ),
    Setting(
        "tracker.min_consecutive_frames",
        "Onay için kare",
        "Takip",
        "Bir iz kaç kare görülünce onaylanır ve ekranda görünür.",
        "Yüksek: tek karelik yanlış tespitler iz olmaz.",
        "Yüksek: hızlı geçen biri geç görünür, kapıya çok yakın doğarsa sayılmayabilir.",
        "number",
        "restart",
        min=1,
        max=5,
        step=1,
    ),
    # --------------------------------------------------------- kamera kayması
    Setting(
        "monitor.shift_warn_px",
        "Kayma uyarı eşiği (px)",
        "Kamera kayması",
        "Kamera bu kadar piksel kayınca uyarı verilir.",
        "Düşük: küçük kaymalar da yakalanır.",
        "Fazla düşük: rüzgârdaki titreşim bile uyarı verir.",
        "number",
        "restart",
        min=5,
        max=60,
        step=1,
        note="Varsayılan 15 = histerezis bandı; bundan fazla kayma kapıyı bozar.",
    ),
    Setting(
        "monitor.shift_confirm_checks",
        "Art arda ölçüm",
        "Kamera kayması",
        "Uyarı için eşiğin kaç ölçüm üst üste aşılması gerekir.",
        "Yüksek: geçen bir otobüs yanlış alarm vermez.",
        "Yüksek: uyarı geç gelir (ölçüm sayısı × kontrol aralığı).",
        "number",
        "restart",
        min=1,
        max=10,
        step=1,
    ),
    Setting(
        "monitor.shift_check_s",
        "Kontrol aralığı (sn)",
        "Kamera kayması",
        "Kayma kaç saniyede bir ölçülür.",
        "Kısa: kayma daha çabuk fark edilir.",
        "Kısa: her ölçüm ~20 ms; sık ölçüm işlemeyi biraz yavaşlatır.",
        "number",
        "restart",
        min=0.5,
        max=5,
        step=0.5,
    ),
    # --------------------------------------------------------------- önizleme
    Setting(
        "ui.preview_fps",
        "Önizleme hızı (FPS)",
        "Önizleme",
        "Tarayıcıya saniyede kaç kare gönderilir.",
        "Yüksek: görüntü daha akıcı.",
        "Yüksek: tarayıcı ve geri sarma belleği yükü artar. İşleme hızını etkilemez.",
        "number",
        "restart",
        min=2,
        max=25,
        step=1,
    ),
    Setting(
        "ui.preview_max_side",
        "Önizleme boyu (px)",
        "Önizleme",
        "Tarayıcıya giden görüntünün uzun kenarı.",
        "Büyük: büyük ekranda daha net.",
        "Büyük: her kare daha çok veri; geri sarma belleği artar.",
        "select",
        "restart",
        options={640: "640", 960: "960", 1280: "1280", 1920: "1920"},
    ),
    Setting(
        "ui.dvr_seconds",
        "Geri sarma süresi (sn)",
        "Önizleme",
        "Canlı görüntüde kaç saniye geri gidilebilir.",
        "Uzun: kaçırdığın bir anı geri sarıp görebilirsin.",
        "Uzun: bellek (kamera başına saniyede ~0,5–1 MB).",
        "number",
        "restart",
        min=0,
        max=300,
        step=10,
    ),
    Setting(
        "output.crossing_highlight_s",
        "Geçiş vurgusu (sn)",
        "Önizleme",
        "Kapıdan geçen kişinin kutusu bu kadar süre kalın çizilir ve 'GIRIS #id' yazılır.",
        "Uzun: kimin geçtiği daha kolay görülür.",
        "Uzun: kalabalıkta vurgular üst üste biner.",
        "number",
        "restart",
        min=0,
        max=5,
        step=0.5,
    ),
]

# Sahne (kamera) başına ayarlar: sahne dosyasına yazılır, Sahne sayfasında düzenlenir.
SCENE_SETTINGS: list[Setting] = [
    Setting(
        "band_px",
        "Histerezis bandı (px)",
        "Sayım",
        "Kapı çizgisinin iki yanında, tarafın değişmediği şeridin genişliği.",
        "Geniş: çizgi üstünde titreyen ayak noktası çift sayım yapmaz.",
        "Fazla geniş: kişi bandı aşamadan dönerse ya da iz bantta biterse geçiş sayılmaz.",
        "number",
        "restart",
        min=0,
        max=60,
        step=1,
        note="Varsayılan 15 px; testte bant 0 iken aynı titreşim birden çok geçiş üretti.",
    ),
    Setting(
        "debounce_s",
        "Tekrar engeli (sn)",
        "Sayım",
        "Aynı kişi aynı yönde bu süre içinde ikinci kez sayılmaz.",
        "Uzun: titreşimden doğan çift sayım engellenir.",
        "Uzun: gerçekten hızlıca çıkıp giren biri bir kez sayılır.",
        "number",
        "restart",
        min=0,
        max=10,
        step=0.5,
    ),
    Setting(
        "size_jump_ratio",
        "Ani boy değişimi oranı",
        "Sayım",
        "Kutu bir anda bu kattan fazla büyür ya da küçülürse o karede ayak noktası sayılmaz.",
        "Düşük: gölgeyi içine alan, yandakiyle birleşen kutular sayımı bozmaz.",
        "Fazla düşük: yaklaşan kişinin gerçek büyümesi de bir an atlanır (0,5 sn sonra kabul).",
        "select",
        "restart",
        options={None: "kapalı", 1.3: "1,3", 1.5: "1,5", 2.0: "2,0", 3.0: "3,0"},
        note="Gece testinde gölge kutusu 66 → 136 px oldu ve çift sayım yaptı (K-023).",
    ),
]
