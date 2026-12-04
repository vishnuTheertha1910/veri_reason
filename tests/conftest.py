"""Shared test helpers."""

from pathlib import Path

import pytest
from fixtures.mini_side_tables import write_raw_csvs

from verireason.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def default_config_path() -> Path:
    """Path to the real default config, independent of the current working directory."""
    return REPO_ROOT / "configs" / "default.yaml"


@pytest.fixture
def mini_cfg(tmp_path, default_config_path, monkeypatch) -> dict:
    """The real default config, with every path in tmp_path and the mini raw CSVs written.

    Using the real config (not a hand-made dict) means the tests exercise the real
    protected-column list, anomaly value and recent-days window.
    """
    monkeypatch.delenv("VERIREASON_DATA_DIR", raising=False)
    monkeypatch.delenv("VERIREASON_ARTIFACT_DIR", raising=False)
    cfg = load_config(default_config_path)
    cfg["paths"] = {
        "data_dir": str(tmp_path / "data"),
        "artifact_dir": str(tmp_path / "artifacts"),
        "results_dir": str(tmp_path / "results"),
    }
    write_raw_csvs(tmp_path / "data" / "raw")
    return cfg
