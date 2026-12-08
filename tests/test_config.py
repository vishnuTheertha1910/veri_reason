"""Tests for verireason.config (Task 0.2 acceptance criteria)."""

from verireason.config import config_sha256, load_config


def test_default_seed_is_42(default_config_path, monkeypatch):
    monkeypatch.delenv("VERIREASON_DATA_DIR", raising=False)
    cfg = load_config(default_config_path)
    assert cfg["seed"] == 42


def test_env_override_changes_data_dir(default_config_path, monkeypatch):
    monkeypatch.setenv("VERIREASON_DATA_DIR", "/content/drive/MyDrive/verireason/data")
    cfg = load_config(default_config_path)
    assert cfg["paths"]["data_dir"] == "/content/drive/MyDrive/verireason/data"


def test_env_override_changes_artifact_dir(default_config_path, monkeypatch):
    monkeypatch.setenv("VERIREASON_ARTIFACT_DIR", "/tmp/arts")
    cfg = load_config(default_config_path)
    assert cfg["paths"]["artifact_dir"] == "/tmp/arts"


def test_empty_env_var_keeps_yaml_value(default_config_path, monkeypatch):
    monkeypatch.setenv("VERIREASON_DATA_DIR", "")
    cfg = load_config(default_config_path)
    assert cfg["paths"]["data_dir"] == "data"


def test_sha256_stable_across_calls(default_config_path):
    first = config_sha256(load_config(default_config_path))
    second = config_sha256(load_config(default_config_path))
    assert first == second
    assert len(first) == 64


def test_sha256_ignores_paths_but_not_settings(default_config_path):
    cfg = load_config(default_config_path)
    base = config_sha256(cfg)

    cfg["paths"]["data_dir"] = "somewhere/else"
    assert config_sha256(cfg) == base

    cfg["seed"] = 7
    assert config_sha256(cfg) != base


def test_sha256_ignores_key_order():
    """YAML key order must not change the fingerprint (review R1-02, M4)."""
    first = {"paths": {"data_dir": "x"}, "b": 1, "a": {"y": 2, "x": 3}}
    second = {"a": {"x": 3, "y": 2}, "b": 1, "paths": {"data_dir": "x"}}
    assert config_sha256(first) == config_sha256(second)


def test_architecture_sections_present(default_config_path):
    """ARCHITECTURE §9 lists the sections; Task 0.2 names two keys explicitly."""
    cfg = load_config(default_config_path)
    for section in [
        "paths",
        "data",
        "split",
        "xgb",
        "tuning_grid",
        "policy",
        "shap",
        "audit",
        "rashomon",
        "stability",
        "writer",
        "verifier",
        "inject",
        "eval",
        "human_eval",
        "service",
        "bench",
        "pricing",
    ]:
        assert section in cfg, section
    assert "default_writer" in cfg["eval"]
    assert "required_fields" in cfg["service"]
    assert len(cfg["data"]["files"]) == 5


def test_seed_streams_are_distinct(default_config_path):
    """Equal seeds would couple samplers on similar-sized pools (review R1-06)."""
    cfg = load_config(default_config_path)
    seeds = [
        cfg["seed"],
        cfg["rashomon"]["seed"],
        cfg["inject"]["seed"],
        cfg["human_eval"]["seed"],
        cfg["eval"]["adjudication_seed"],
        cfg["human_eval"]["boot_seed"],
        cfg["human_eval"]["recheck_seed"],
    ]
    assert len(set(seeds)) == 7
