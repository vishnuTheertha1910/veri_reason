"""Tests for verireason.model.rashomon (ARCHITECTURE C8, BUILD_PLAN Task 4.1).

The trainer tests use a 2,000-row synthetic table and fast boosting rounds (C8 tests).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fixtures.synthetic import FAST_XGB, synthetic_table, write_processed

import verireason.model.rashomon as rashomon
from verireason.model.policy import fit_threshold
from verireason.model.rashomon import (
    RashomonSetError,
    checkpoint_4a_problems,
    load_set,
    require_checkpoint_4a,
    sample_perturbations,
    select_rashomon,
    train_candidates,
)
from verireason.model.train import load_split_matrices, predict_pd, train_xgb, tune

REF_PARAMS = {"subsample": 0.8, "colsample_bytree": 0.5}


# --- sample_perturbations -------------------------------------------------------------------


def test_perturbations_are_deterministic_and_candidate_0_is_the_reference(mini_cfg):
    first = sample_perturbations(10, mini_cfg, REF_PARAMS)
    assert first == sample_perturbations(10, mini_cfg, REF_PARAMS)
    assert first[0] == {
        "model_id": 0,
        "seed": mini_cfg["seed"],
        "subsample": 0.8,
        "colsample_bytree": 0.5,
    }
    assert [p["model_id"] for p in first] == list(range(10))
    # A longer list starts with the same draws, so extending the set changes no model.
    assert sample_perturbations(25, mini_cfg, REF_PARAMS)[:10] == first
    # Another rashomon seed gives other draws.
    mini_cfg["rashomon"]["seed"] += 1
    assert sample_perturbations(10, mini_cfg, REF_PARAMS)[1:] != first[1:]


def test_perturbations_stay_in_their_configured_ranges(mini_cfg):
    r = mini_cfg["rashomon"]
    draws = sample_perturbations(500, mini_cfg, REF_PARAMS)[1:]
    seeds = np.array([d["seed"] for d in draws])
    subsample = np.array([d["subsample"] for d in draws])
    colsample = np.array([d["colsample_bytree"] for d in draws])
    assert seeds.min() >= 0 and seeds.max() <= r["seed_max"]
    assert subsample.min() >= r["subsample_range"][0]
    assert subsample.max() <= r["subsample_range"][1]
    assert colsample.min() >= 0.5 - r["colsample_delta"]
    assert colsample.max() <= 0.5 + r["colsample_delta"]
    assert len(set(seeds.tolist())) > 490  # the seeds really vary


def test_colsample_interval_is_clipped_at_the_configured_bounds(mini_cfg):
    draws = sample_perturbations(500, mini_cfg, {"subsample": 0.8, "colsample_bytree": 0.95})
    colsample = np.array([d["colsample_bytree"] for d in draws[1:]])
    assert colsample.max() <= mini_cfg["rashomon"]["colsample_clip"][1]
    assert colsample.min() >= 0.85


# --- select_rashomon and CHECKPOINT 4-A -----------------------------------------------------


def candidates_table(val_aucs: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"model_id": range(len(val_aucs)), "val_auc": val_aucs})


def test_selection_keeps_models_within_eps_of_the_best():
    table = candidates_table([0.800, 0.809, 0.790, 0.810])
    selection = select_rashomon(table, eps=0.005)
    assert selection["best_val_auc"] == 0.810
    assert selection["members"] == [1, 3]
    assert selection["n_excluded_by_eps"] == 2
    assert selection["n_candidates"] == 4
    assert selection["ref_in_set"] is False  # model 0 is 0.010 below the best

    wide = select_rashomon(table, eps=0.02)
    assert wide["members"] == [0, 1, 2, 3]
    assert wide["n_excluded_by_eps"] == 0
    assert wide["ref_in_set"] is True


def test_a_model_exactly_eps_below_the_best_is_kept():
    best, eps = 0.75, 0.005
    selection = select_rashomon(candidates_table([best - eps, best]), eps)
    assert selection["members"] == [0, 1]


def test_checkpoint_4a_names_each_problem():
    good = {"members": list(range(30)), "ref_in_set": True}
    assert checkpoint_4a_problems(good, 30) == []
    small = {"members": list(range(29)), "ref_in_set": True}
    assert checkpoint_4a_problems(small, 30) == ["only 29 members, need >= 30"]
    no_ref = {"members": list(range(1, 31)), "ref_in_set": False}
    assert checkpoint_4a_problems(no_ref, 30) == ["the reference model is not in the set"]
    with pytest.raises(RashomonSetError, match="change request"):
        require_checkpoint_4a({"checkpoint_4a_problems": ["x"]})
    require_checkpoint_4a({"checkpoint_4a_problems": []})  # passes silently


# --- train_candidates on synthetic data -----------------------------------------------------


@pytest.fixture
def ref_cfg(mini_cfg) -> dict:
    """mini_cfg with a tuned reference model on a 2,000-row synthetic table, 3 candidates."""
    mini_cfg["xgb"].update(FAST_XGB)
    write_processed(mini_cfg, synthetic_table(2000, seed=7))
    tune(mini_cfg)
    r = mini_cfg["rashomon"]
    r.update(n_candidates=3, max_candidates=3, min_members=1, auc_bootstrap=50)
    return mini_cfg


def test_train_candidates_writes_the_run_folder(ref_cfg):
    candidates = train_candidates(ref_cfg)
    folder, set_record, saved = load_set(ref_cfg)

    assert list(candidates["model_id"]) == [0, 1, 2]
    pd.testing.assert_frame_equal(saved, candidates)
    for model_id in range(3):
        assert (folder / f"model_{model_id:03d}.ubj").exists()
    assert set(set_record["members"]) <= {0, 1, 2}
    assert set_record["n_excluded_by_eps"] == 3 - len(set_record["members"])
    assert set_record["eps"] == ref_cfg["rashomon"]["eps"]
    low, high = set_record["ref_val_auc_ci"]
    assert low <= set_record["ref_val_auc"] <= high
    assert set_record["eps_bootstrap_ci"] == pytest.approx(set_record["ref_val_auc"] - low)
    results = Path(ref_cfg["paths"]["results_dir"]) / "stability" / "rashomon_set.csv"
    assert results.exists()

    # Candidate 0 is the deployed reference model itself.
    current = json.loads((Path(ref_cfg["paths"]["artifact_dir"]) / "CURRENT.json").read_text())
    ref_file = Path(ref_cfg["paths"]["artifact_dir"]) / "models" / "ref" / current["ref_model"]
    X_va, _ = load_split_matrices(ref_cfg)["valid"]
    ref_pd = predict_pd(xgb.Booster(model_file=ref_file / "model.ubj"), X_va)
    c0_pd = predict_pd(xgb.Booster(model_file=folder / "model_000.ubj"), X_va)
    np.testing.assert_array_equal(c0_pd, ref_pd)
    # Its threshold is fitted on VALID at the policy's reject share, exactly as the
    # baseline policy does: a threshold fitted on test would be leakage (review R1-02, K18).
    expected = fit_threshold(ref_pd, ref_cfg["policy"]["reject_share"])
    assert candidates.loc[0, "threshold"] == expected

    # The perturbations really reached training: the candidates differ from the reference.
    c1_pd = predict_pd(xgb.Booster(model_file=folder / "model_001.ubj"), X_va)
    assert not np.array_equal(c1_pd, ref_pd)


def test_resume_skips_models_that_already_exist(ref_cfg, monkeypatch):
    first = train_candidates(ref_cfg)
    folder, _, _ = load_set(ref_cfg)

    def must_not_train(*args, **kwargs):
        raise AssertionError("a finished candidate was retrained")

    monkeypatch.setattr(rashomon, "train_xgb", must_not_train)
    again = train_candidates(ref_cfg)
    pd.testing.assert_frame_equal(again, first)

    # A candidate without its row file (e.g. a disconnect mid-fit) is the only one redone.
    (folder / "model_002.json").unlink()
    calls = []

    def count_calls(*args, **kwargs):
        calls.append(args[-1])  # the seed
        return train_xgb(*args, **kwargs)

    monkeypatch.setattr(rashomon, "train_xgb", count_calls)
    redone = train_candidates(ref_cfg)
    assert calls == [int(first.loc[2, "seed"])]
    same = first.drop(columns="fit_seconds")
    pd.testing.assert_frame_equal(redone.drop(columns="fit_seconds"), same)


def test_resume_refuses_a_folder_with_a_different_plan(ref_cfg):
    train_candidates(ref_cfg)
    ref_cfg["rashomon"]["seed"] += 1  # other perturbations, same git commit -> same tag
    with pytest.raises(ValueError, match="different plan"):
        train_candidates(ref_cfg)


def test_too_few_members_trains_more_candidates_up_to_the_cap(ref_cfg):
    ref_cfg["rashomon"].update(n_candidates=2, max_candidates=4, min_members=10)
    candidates = train_candidates(ref_cfg)
    _, set_record, _ = load_set(ref_cfg)
    assert list(candidates["model_id"]) == [0, 1, 2, 3]  # extended, then stopped at the cap
    assert set_record["checkpoint_4a_problems"][0].startswith("only")
    with pytest.raises(RashomonSetError):
        require_checkpoint_4a(set_record)
