from pathlib import Path

import pytest
from pydantic import ValidationError

from flowreid.config import config_hash, deep_merge, load_config


def test_default_loads(project_root: Path) -> None:
    cfg = load_config(root=project_root)
    assert cfg.detector.model == "small"
    assert cfg.detector.person_only is True
    assert cfg.machine == "default"


def test_machine_profile_and_cli_override_order(project_root: Path) -> None:
    cfg = load_config("cpu", root=project_root)
    assert cfg.machine == "cpu"
    assert cfg.detector.device == "cpu" and cfg.detector.model == "nano"
    cfg2 = load_config("cpu", {"detector": {"model": "small"}}, root=project_root)
    assert cfg2.detector.model == "small"  # CLI makine profilini ezer
    assert cfg2.detector.device == "cpu"  # ezilmeyen alan korunur


def test_local_profile_overrides_machine(project_root: Path) -> None:
    local = project_root / "configs" / "machines" / "laptop.local.yaml"
    local.write_text("detector:\n  threshold: 0.3\n", encoding="utf-8")
    assert load_config("laptop", root=project_root).detector.threshold == 0.3


def test_unknown_machine_and_typo_rejected(project_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config("yok-boyle-makine", root=project_root)
    with pytest.raises(ValidationError):
        load_config(overrides={"detector": {"treshold": 0.4}}, root=project_root)


def test_config_hash_is_stable_and_sensitive(project_root: Path) -> None:
    a = load_config("laptop", root=project_root)
    b = load_config("laptop", root=project_root)
    c = load_config("laptop", {"detector": {"threshold": 0.4}}, root=project_root)
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)


def test_deep_merge_does_not_mutate() -> None:
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"b": 5}})
    assert merged == {"a": {"b": 5, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}


def test_resolution_and_rotation_validated(project_root: Path) -> None:
    from flowreid.config import SceneConfig

    assert load_config(root=project_root).detector.resolution is None  # modelin kendi değeri
    cfg = load_config(root=project_root, overrides={"detector": {"resolution": 768}})
    assert cfg.detector.resolution == 768
    with pytest.raises(ValidationError):
        load_config(
            root=project_root, overrides={"detector": {"resolution": 500}}
        )  # 32'nin katı değil
    assert SceneConfig().rotate == 0
    with pytest.raises(ValidationError):
        SceneConfig(rotate=45)
    assert SceneConfig().size_jump_ratio == 1.5
    with pytest.raises(ValidationError):
        SceneConfig(size_jump_ratio=0.8)  # 1'den küçük oran anlamsız
