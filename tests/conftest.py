"""Shared test helpers."""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def default_config_path() -> Path:
    """Path to the real default config, independent of the current working directory."""
    return REPO_ROOT / "configs" / "default.yaml"
