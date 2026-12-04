"""Smoke test: the package imports and every planned subpackage exists."""

import importlib

import verireason


def test_version():
    assert verireason.__version__ == "0.1.0"


def test_subpackages_import():
    for name in ["data", "model", "reasons", "writer", "verifier", "service", "eval"]:
        importlib.import_module(f"verireason.{name}")
