"""Tests for make_splits (Task 1.5)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic import write_processed

from verireason.artifacts import sha256_file
from verireason.data.features import make_splits, write_processed_manifest

N_ROWS = 2000
DEFAULT_RATE = 0.08  # close to the community-reported Home Credit default rate


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100000, 100000 + N_ROWS, dtype=np.int32),
            "TARGET": (rng.random(N_ROWS) < DEFAULT_RATE).astype(np.int8),
            "AMT_CREDIT": rng.random(N_ROWS).astype(np.float32),
        }
    )


def test_splits_are_disjoint_and_complete(table, mini_cfg):
    splits = make_splits(table, mini_cfg)
    assert splits["SK_ID_CURR"].is_unique
    assert set(splits["SK_ID_CURR"]) == set(table["SK_ID_CURR"])
    assert set(splits["split"]) == {"train", "valid", "test"}


def test_split_sizes_and_stratification(table, mini_cfg):
    splits = make_splits(table, mini_cfg)
    merged = table.merge(splits, on="SK_ID_CURR")
    overall = table["TARGET"].mean()
    for name in ["train", "valid", "test"]:
        part = merged[merged["split"] == name]
        assert len(part) / N_ROWS == pytest.approx(mini_cfg["split"][name], abs=0.002)
        # stratified: within 0.5 percentage points of the overall rate (BUILD_PLAN 1.5)
        assert abs(part["TARGET"].mean() - overall) < 0.005, name


def test_split_is_deterministic_and_seeded(table, mini_cfg):
    first = make_splits(table, mini_cfg)
    second = make_splits(table, mini_cfg)
    pd.testing.assert_frame_equal(first, second)

    mini_cfg["seed"] = mini_cfg["seed"] + 1
    other = make_splits(table, mini_cfg)
    assert not first["split"].equals(other["split"])


def test_processed_manifest_hashes_all_four_files(table, mini_cfg):
    """test_features.parquet (what the service mounts) must have a recorded hash (R1-06)."""
    write_processed(mini_cfg, table)
    path = write_processed_manifest(mini_cfg, {"n_rows": len(table)})

    manifest = json.loads(path.read_text(encoding="utf-8"))
    processed = Path(mini_cfg["paths"]["data_dir"]) / "processed"
    assert path == processed / "manifest.json"
    assert set(manifest["inputs"]) == {
        "features.parquet",
        "feature_schema.json",
        "splits.parquet",
        "test_features.parquet",
    }
    for name, digest in manifest["inputs"].items():
        assert digest == sha256_file(processed / name), name
    assert manifest["n_rows"] == N_ROWS


def test_split_files(table, mini_cfg):
    splits = make_splits(table, mini_cfg)
    processed = Path(mini_cfg["paths"]["data_dir"]) / "processed"

    pd.testing.assert_frame_equal(pd.read_parquet(processed / "splits.parquet"), splits)
    test_rows = pd.read_parquet(processed / "test_features.parquet")
    test_ids = splits.loc[splits["split"] == "test", "SK_ID_CURR"]
    assert test_rows["SK_ID_CURR"].tolist() == test_ids.tolist()
    assert "TARGET" not in test_rows.columns  # the service needs features, not labels
