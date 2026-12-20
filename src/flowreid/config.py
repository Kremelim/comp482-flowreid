"""Katmanlı konfigürasyon.

Öncelik sırası (sonraki öncekini ezer):
    configs/default.yaml
    < configs/machines/<makine>.yaml
    < configs/machines/<makine>.local.yaml   (git'e girmez, yalnız o bilgisayar)
    < komut satırı (CLI)

Her koşunun çıktısına ``config_hash`` yazılır; aynı girdi + aynı hash = aynı sonuç beklenir.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    # Yazım hatası olan anahtarlar sessizce yok sayılmasın, hata versin.
    model_config = ConfigDict(extra="forbid")


class DetectorConfig(_Strict):
    model: Literal["nano", "small", "medium", "large"] = "small"
    threshold: float = Field(0.25, ge=0.0, le=1.0)
    person_only: bool = True
    optimize: bool = False
    device: Literal["auto", "cuda", "cpu"] = "auto"
    weights_dir: str = "models"
    max_input_side: int = Field(960, ge=0)  # 0 = küçültme kapalı
    # Modelin kare girdi kenarı (piksel). None = modelin kendi değeri (small: 512). Uzak/küçük
    # kişilerde büyütmek duyarlılığı artırır. RF-DETR 32'nin katı ister (16 px yama × 2 pencere).
    resolution: int | None = Field(None, ge=128, multiple_of=32)


class SourceConfig(_Strict):
    realtime: bool = False
    reconnect_delay_s: float = Field(1.0, gt=0)
    max_reconnect_delay_s: float = Field(10.0, gt=0)
    open_timeout_s: float = Field(10.0, gt=0)
    rtsp_transport: Literal["tcp", "udp"] = "tcp"


class OutputConfig(_Strict):
    root: str = "runs"
    save_video: bool = True
    save_parquet: bool = True
    # h264: tarayıcıda oynar, kareler kendi zamanlarıyla yazılır (arayüzdeki kayıt oynatıcı).
    # mp4v: eski OpenCV yazıcısı (sabit kare hızlı zaman çizelgesi); tarayıcıda oynamaz.
    video_codec: Literal["h264", "mp4v"] = "h264"
    live_video_fps: float = Field(15.0, gt=0)
    video_max_side: int = Field(1280, ge=0)  # açıklamalı videonun uzun kenarı (0 = özgün)
    # Canlı kaynakta işlenen ham kareleri raw.mp4'e yaz (sonradan farklı ayarlarla tekrar
    # oynatmak için). Kişisel görüntü içerir; runs/ altında kalır, git'e ve buluta girmez.
    save_raw: bool = False
    raw_crf: int = Field(18, ge=0, le=51)  # H.264 kalite: düşük = daha iyi, daha büyük dosya
    # Kapıdan geçen kişinin kutusu bu kadar saniye kalın çizilip "GIRIS/CIKIS #id" yazılır:
    # kayıtta ve canlıda kimin geçtiği görülsün.
    crossing_highlight_s: float = Field(1.5, ge=0)


class TrackerConfig(_Strict):
    """Takipçi ayarları. Süreler saniye cinsinden; kare sayısına kaynağın FPS'iyle çevrilir."""

    kind: Literal["bytetrack", "ocsort", "botsort", "none"] = "botsort"
    # Takipçiye verilen en düşük tespit skoru. ByteTrack düşük skorlu kutuları ikinci
    # eşleştirme turunda kullandığı için tespit eşiğinden daha düşük tutulur.
    input_threshold: float = Field(0.1, ge=0.0, le=1.0)
    high_conf_threshold: float = Field(0.35, ge=0.0, le=1.0)  # 1. tur: güvenilir kutular
    activation_threshold: float = Field(0.5, ge=0.0, le=1.0)  # yeni iz başlatma eşiği
    min_consecutive_frames: int = Field(2, ge=1)  # iz bu kadar kare görülünce "onaylanır"
    min_iou: float = Field(0.1, ge=0.0, le=1.0)  # tahmin–tespit eşleşmesi için en düşük IoU
    lost_buffer_s: float = Field(1.0, gt=0)  # kaybolan iz bu süre boyunca hatırlanır
    cmc: bool = False  # BoT-SORT kamera hareketi telafisi (sabit kamerada gereksiz)


class GateConfig(_Strict):
    """Sanal kapı: p1→p2 doğru parçası (piksel).

    ``in_point``: kapının "içeri" tarafında herhangi bir nokta; yönü o belirler.
    """

    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    in_point: tuple[float, float]


class ZoneConfig(_Strict):
    """Görüntüde çokgen bir bölge (piksel, döndürülmüş karede).

    ``ignore``: çapa noktası (ayak) bu bölgede kalan tespitler takipçiye hiç verilmez. Tabela,
    poster, ayna gibi sabit yanlış pozitif kaynakları için (K-026). Sonraki sürümlerde başka
    türler (ör. kalış süresi bölgesi) eklenecek.
    """

    name: str
    kind: Literal["ignore"] = "ignore"
    polygon: list[tuple[float, float]] = Field(min_length=3)


class SceneConfig(_Strict):
    """Bir kameranın sahnesi: kapılar ve sayım ayarları (configs/scenes/*.yaml)."""

    # Kare tespitten önce saat yönünde bu kadar döndürülür. Kapılar döndürülmüş görüntüde
    # çizildiği için bu değer kapılarla aynı dosyada durur; ikisi birbirinden ayrılamaz.
    rotate: Literal[0, 90, 180, 270] = 0
    gates: list[GateConfig] = []
    zones: list[ZoneConfig] = []
    # Kapılar çizilirken alınan kare (sahne dosyasına göre göreli yol). Canlıda kamera
    # kayması bununla kıyaslanır (K-025). Kişi görüntüsü içerebilir; git'e girmez.
    reference_image: str | None = None
    band_px: float = Field(15.0, ge=0)  # histerezis bandı: çizgiye bu kadar yakınken taraf değişmez
    debounce_s: float = Field(2.0, ge=0)  # aynı iz aynı yönde bu süre içinde ikinci kez sayılmaz
    # Ani boy değişimi filtresi (K-023). Kutu yüksekliği, izin son kabul edilen boylarının
    # medyanının bu katından büyük ya da 1/bu katından küçükse o karede ayak noktasına
    # güvenilmez (gölgeyi içine alma, kısa kapanma). None = kapalı.
    size_jump_ratio: float | None = Field(1.5, gt=1.0)
    size_jump_window: int = Field(5, ge=3)  # medyanın hesaplandığı son kabul edilen kare sayısı
    size_jump_recover_s: float = Field(0.5, ge=0)  # bu kadar sürerse yeni boy kabul edilir
    anchor: Literal["bottom_center", "center"] = "bottom_center"


class MonitorConfig(_Strict):
    """Kamera kayması izleme (K-025)."""

    shift_check_s: float = Field(1.0, gt=0)  # kaynak zamanıyla kaç saniyede bir kıyaslanır
    shift_warn_px: float = Field(15.0, gt=0)  # kayma bunu aşarsa uyarı (histerezis bandı kadar)
    shift_confirm_checks: int = Field(3, ge=1)  # art arda bu kadar kontrolde aşılmalı
    shift_work_width: int = Field(640, ge=64)  # kıyas için küçültülen genişlik (piksel)
    shift_features: int = Field(1500, ge=100)  # karede aranan en fazla köşe noktası (ORB)
    shift_min_inliers: int = Field(20, ge=4)  # daha az nokta uyuşursa ölçüm geçersiz


class UIConfig(_Strict):
    """Tarayıcı arayüzü (``flowreid ui``)."""

    # Varsayılan yalnız bu bilgisayar: kamera görüntüsü aynı Wi-Fi'daki herkese açılmasın.
    # Tablet/telefondan izlemek için bilerek "0.0.0.0" verilir.
    host: str = "127.0.0.1"
    port: int = Field(8080, ge=1, le=65535)
    preview_fps: float = Field(10.0, gt=0)  # tarayıcıya gönderilen önizleme hızı
    preview_max_side: int = Field(960, ge=160)  # önizleme görüntüsünün uzun kenarı
    jpeg_quality: int = Field(80, ge=10, le=100)
    recent_events: int = Field(20, ge=1)  # kart üzerinde gösterilen son geçiş sayısı
    # Canlı görüntüde kaç saniye geri sarılabilir (bellekte önizleme JPEG'leri; kamera başına
    # kabaca saniyede 0,5–1 MB). 0 = geri sarma yok.
    dvr_seconds: float = Field(60.0, ge=0, le=600)


class CameraSpec(_Strict):
    """Arayüzdeki bir kamera (configs/cameras.local.yaml; adres parola içerebilir, git'e girmez)."""

    id: str = Field(pattern=r"^[a-z0-9_-]{1,32}$")
    source: str
    scene: str | None = None  # sahne dosyası, proje köküne göre (configs/scenes/<ad>.local.yaml)
    save_video: bool = False  # açıklamalı video (uzun oturumda büyük dosya)
    save_raw: bool = False  # ham kayıt (tekrar oynatmak için, K-022)
    realtime: bool = True  # kaynak dosyaysa gerçek hızında oynat (canlı gibi); canlıda etkisiz


class RunConfig(_Strict):
    machine: str = "default"
    seed: int = 0
    warmup_frames: int = Field(5, ge=0)
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    source: SourceConfig = SourceConfig()
    output: OutputConfig = OutputConfig()
    monitor: MonitorConfig = MonitorConfig()
    ui: UIConfig = UIConfig()


def find_project_root(start: Path | None = None) -> Path:
    """``configs/default.yaml`` dosyasını bulana kadar yukarı çıkar."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "configs" / "default.yaml").is_file():
            return candidate
    # Paket düzenlenebilir kurulduysa src/flowreid/../../ proje köküdür.
    return Path(__file__).resolve().parents[2]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """İç içe sözlükleri birleştirir; ``override`` kazanır, ``base`` değiştirilmez."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} bir YAML sözlüğü olmalı")
    return data


def local_settings_path(machine: str | None, root: Path | None = None) -> Path:
    """Bu bilgisayara özel ayarlar (git'e girmez). Arayüzdeki Ayarlar sayfası buraya yazar.

    Makine profili verilmediyse ``default.local.yaml`` kullanılır.
    """
    root = root or find_project_root()
    return root / "configs" / "machines" / f"{machine or 'default'}.local.yaml"


def load_config(
    machine: str | None = None,
    overrides: dict[str, Any] | None = None,
    root: Path | None = None,
    include_local: bool = True,
    local: dict[str, Any] | None = None,
) -> RunConfig:
    """``include_local=False``: varsayılanlar (yerel dosya yokmuş gibi); ``local``: dosya
    yerine bu sözlük (arayüz kaydetmeden önce doğrulamak için)."""
    root = root or find_project_root()
    configs = root / "configs"
    data = _read_yaml(configs / "default.yaml")
    if machine:
        machine_file = configs / "machines" / f"{machine}.yaml"
        if not machine_file.is_file():
            known = sorted(
                p.stem for p in (configs / "machines").glob("*.yaml") if ".local" not in p.name
            )
            raise FileNotFoundError(f"Makine profili yok: {machine_file} (mevcut: {known})")
        data = deep_merge(data, _read_yaml(machine_file))
        data["machine"] = machine
    if include_local:
        data = deep_merge(
            data, local if local is not None else _read_yaml(local_settings_path(machine, root))
        )
    if overrides:
        data = deep_merge(data, overrides)
    return RunConfig.model_validate(data)


def get_dotted(data: dict[str, Any], key: str, default: Any = None) -> Any:
    """``get_dotted(d, "tracker.lost_buffer_s")``: iç içe sözlükten noktalı anahtarla okur."""
    for part in key.split("."):
        if not isinstance(data, dict) or part not in data:
            return default
        data = data[part]
    return data


def set_dotted(data: dict[str, Any], key: str, value: Any) -> None:
    *parents, last = key.split(".")
    for part in parents:
        data = data.setdefault(part, {})
    data[last] = value


def del_dotted(data: dict[str, Any], key: str) -> None:
    """Anahtarı siler; boşalan üst sözlükleri de kaldırır."""
    *parents, last = key.split(".")
    chain = [data]
    for part in parents:
        if part not in chain[-1]:
            return
        chain.append(chain[-1][part])
    chain[-1].pop(last, None)
    for parent, part in zip(reversed(chain[:-1]), reversed(parents), strict=True):
        if parent.get(part) == {}:
            parent.pop(part)


def read_local_settings(machine: str | None, root: Path | None = None) -> dict[str, Any]:
    return _read_yaml(local_settings_path(machine, root))


def write_local_settings(
    machine: str | None, data: dict[str, Any], root: Path | None = None
) -> Path:
    path = local_settings_path(machine, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Bu bilgisayara özel ayarlar (git'e girmez). Arayüzdeki Ayarlar sayfası da buraya\n"
        "# yazar; 'Varsayılana dön' buradaki satırı siler.\n"
    )
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False) if data else ""
    path.write_text(header + text, encoding="utf-8", newline="\n")
    return path


def config_hash(cfg: RunConfig) -> str:
    payload = json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:8]


def load_scene(path: str | Path) -> SceneConfig:
    return SceneConfig.model_validate(_read_yaml(Path(path)))


def save_scene(path: str | Path, scene: SceneConfig) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(scene.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def reference_path(scene_path: str | Path) -> Path:
    """Sahnenin referans karesi: sahne dosyasının yanında ``<ad>.ref.jpg``."""
    scene_path = Path(scene_path)
    name = scene_path.name.removesuffix(".yaml").removesuffix(".yml")
    return scene_path.with_name(f"{name}.ref.jpg")


def load_cameras(root: Path | None = None) -> list[CameraSpec]:
    root = root or find_project_root()
    data = _read_yaml(root / "configs" / "cameras.local.yaml")
    return [CameraSpec.model_validate(c) for c in data.get("cameras", [])]


def save_cameras(cameras: list[CameraSpec], root: Path | None = None) -> Path:
    root = root or find_project_root()
    path = root / "configs" / "cameras.local.yaml"
    data = {"cameras": [c.model_dump(mode="json") for c in cameras]}
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
