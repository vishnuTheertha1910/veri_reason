"""Tests for verireason.model.train and verireason.artifacts (Task 1.6).

Synthetic data, small rounds: the whole file must stay well under 10 s.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fixtures.synthetic import FAST_XGB, synthetic_table, write_processed
from sklearn.metrics import roc_auc_score

from verireason.artifacts import git_sha, sha256_file
from verireason.data.features import processed_dir
from verireason.model.train import (
    bootstrap_auc_ci,
    evaluate_auc,
    load_split_matrices,
    predict_pd,
    train_xgb,
    tune,
)


@pytest.fixture
def fast_cfg(mini_cfg) -> dict:
    mini_cfg["xgb"].update(FAST_XGB)
    return mini_cfg


def train_valid(seed: int = 0):
    table = synthetic_table(3000, seed)
    X = table[["F1", "F2", "REGION"]]
    y = table["TARGET"].to_numpy()
    return X[:2000], y[:2000], X[2000:], y[2000:]


def test_auc_above_0_7_on_synthetic_data(fast_cfg):
    X_tr, y_tr, X_va, y_va = train_valid()
    booster = train_xgb(X_tr, y_tr, X_va, y_va, fast_cfg["xgb"], seed=42)
    assert evaluate_auc(booster, X_va, y_va) > 0.7


def test_training_is_deterministic_for_a_fixed_seed(fast_cfg):
    X_tr, y_tr, X_va, y_va = train_valid()
    first = predict_pd(train_xgb(X_tr, y_tr, X_va, y_va, fast_cfg["xgb"], seed=42), X_va)
    second = predict_pd(train_xgb(X_tr, y_tr, X_va, y_va, fast_cfg["xgb"], seed=42), X_va)
    other = predict_pd(train_xgb(X_tr, y_tr, X_va, y_va, fast_cfg["xgb"], seed=7), X_va)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)  # subsampling uses the seed


def test_booster_is_cut_at_the_best_iteration(fast_cfg):
    """Booster.predict uses every tree by default, including the early-stopping tail."""
    X_tr, y_tr, X_va, y_va = train_valid()
    booster = train_xgb(X_tr, y_tr, X_va, y_va, fast_cfg["xgb"], seed=42)
    assert booster.num_boosted_rounds() < FAST_XGB["num_boost_round"]
    assert booster.num_boosted_rounds() == int(booster.attr("best_iteration")) + 1


def test_bootstrap_ci_brackets_the_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    low, high = bootstrap_auc_ci(y, p, n=200, seed=1, level=0.95)
    assert low < roc_auc_score(y, p) < high
    assert (low, high) == bootstrap_auc_ci(y, p, n=200, seed=1, level=0.95)  # seeded


def test_bootstrap_ci_level_is_the_labelled_level(monkeypatch):
    """A 95% CI must be the 2.5% and 97.5% quantiles of the resampled AUCs (review R1-01)."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    narrow = bootstrap_auc_ci(y, p, n=200, seed=1, level=0.5)
    wide = bootstrap_auc_ci(y, p, n=200, seed=1, level=0.95)
    assert wide[0] < narrow[0] < narrow[1] < wide[1]

    # With a fake AUC that returns 0, 1, 2, ... the resampled values are known exactly.
    fake_aucs = iter(range(200))
    monkeypatch.setattr("verireason.model.train.roc_auc_score", lambda y, p: next(fake_aucs))
    low, high = bootstrap_auc_ci(y, p, n=200, seed=1, level=0.95)
    # approx: (1 - 0.95) / 2 is 0.025000000000000022 in floating point.
    assert [low, high] == pytest.approx(np.quantile(np.arange(200), [0.025, 0.975]))


def test_training_matrices_follow_the_schema(fast_cfg):
    """load_split_matrices must go through apply_schema (the training half of R1-08)."""
    table = synthetic_table(1000, 0)
    write_processed(fast_cfg, table)
    schema_path = processed_dir(fast_cfg) / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    # Rewrite features.parquet with a different column order, an extra column and a
    # different category order; the schema stays as written from the original table.
    shuffled = table[["SK_ID_CURR", "TARGET", "REGION", "F2", "F1"]].copy()
    shuffled["EXTRA"] = 1.0
    shuffled["REGION"] = shuffled["REGION"].cat.reorder_categories(["south", "north", "east"])
    shuffled.to_parquet(processed_dir(fast_cfg) / "features.parquet", index=False)

    X_train, _ = load_split_matrices(fast_cfg)["train"]
    assert list(X_train.columns) == [f["name"] for f in schema["features"]]
    assert str(X_train["F1"].dtype) == "float32"
    assert list(X_train["REGION"].cat.categories) == ["east", "north", "south"]
    expected = table.set_index("SK_ID_CURR").loc[X_train.index, "REGION"].astype(str)
    assert X_train["REGION"].astype(str).tolist() == expected.tolist()


def test_reference_model_is_the_best_grid_model(fast_cfg):
    """model.ubj must be the selected booster, not just carry its numbers (review R1-01)."""
    # Depth 3 beats depth 1 on this data, so the winner is config 1 (not the first booster).
    fast_cfg["tuning_grid"] = {
        "max_depth": [1, 3],
        "min_child_weight": [1],
        "colsample_bytree": [1.0],
    }
    fast_cfg["eval"]["auc_bootstrap"] = 20
    write_processed(fast_cfg, synthetic_table(3000, 0))
    manifest = tune(fast_cfg)
    assert manifest["best_config_id"] == 1  # guards against a vacuous pass

    folder = Path(fast_cfg["paths"]["artifact_dir"]) / "models" / "ref" / manifest["tag"]
    reference = xgb.Booster(model_file=folder / "model.ubj")
    winner = xgb.Booster(model_file=folder / "grid" / "config_01.ubj")
    X_va, y_va = load_split_matrices(fast_cfg)["valid"]
    assert np.array_equal(predict_pd(reference, X_va), predict_pd(winner, X_va))
    assert manifest["val_auc"] == pytest.approx(evaluate_auc(reference, X_va, y_va))
    assert manifest["params"]["max_depth"] == 3


def test_git_sha_without_a_git_binary(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr("verireason.artifacts.subprocess.run", no_git)
    assert git_sha() == "unknown"


def test_default_grid_has_12_configs(mini_cfg):
    sizes = [len(values) for values in mini_cfg["tuning_grid"].values()]
    assert math.prod(sizes) == 12


def test_load_split_matrices_aligns_rows(fast_cfg):
    table = synthetic_table(1000, 0)
    write_processed(fast_cfg, table)
    data = load_split_matrices(fast_cfg)

    assert sum(len(X) for X, _ in data.values()) == len(table)
    X_test, y_test = data["test"]
    expected = table.set_index("SK_ID_CURR").loc[X_test.index, "TARGET"].to_numpy()
    assert np.array_equal(y_test, expected)
    assert list(X_test.columns) == ["F1", "F2", "REGION"]


def test_tune_saves_every_grid_model_and_the_reference(fast_cfg):
    fast_cfg["tuning_grid"] = {
        "max_depth": [2, 3],
        "min_child_weight": [1],
        "colsample_bytree": [1.0],
    }
    fast_cfg["eval"]["auc_bootstrap"] = 50
    write_processed(fast_cfg, synthetic_table(3000, 0))
    manifest = tune(fast_cfg)

    tuning = pd.read_csv(Path(fast_cfg["paths"]["results_dir"]) / "model" / "tuning.csv")
    assert list(tuning.columns) == [
        "config_id",
        "max_depth",
        "min_child_weight",
        "colsample_bytree",
        "best_iteration",
        "val_auc",
        "fit_seconds",
    ]
    assert len(tuning) == 2
    folder = Path(fast_cfg["paths"]["artifact_dir"]) / "models" / "ref" / manifest["tag"]
    assert sorted(p.name for p in (folder / "grid").iterdir()) == [
        "config_00.ubj",
        "config_01.ubj",
    ]
    assert (folder / "model.ubj").exists()

    on_disk = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["val_auc"] == pytest.approx(tuning["val_auc"].max())
    assert on_disk["test_auc_ci"][0] < on_disk["test_auc"] < on_disk["test_auc_ci"][1]
    features_path = processed_dir(fast_cfg) / "features.parquet"
    assert on_disk["inputs"]["features.parquet"] == sha256_file(features_path)
    assert on_disk["median_grid_fit_seconds"] == pytest.approx(tuning["fit_seconds"].median())
    for key in ["git_sha", "config_sha256", "seed", "python", "xgboost_version", "platform"]:
        assert key in on_disk, key

    current = json.loads(
        (Path(fast_cfg["paths"]["artifact_dir"]) / "CURRENT.json").read_text(encoding="utf-8")
    )
    assert current["ref_model"] == manifest["tag"]
