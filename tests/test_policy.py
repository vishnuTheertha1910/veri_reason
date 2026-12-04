"""Tests for verireason.model.policy (Task 1.7)."""

import json
from pathlib import Path

import numpy as np
import pytest
import xgboost as xgb
from fixtures.synthetic import FAST_XGB, synthetic_table, write_processed

from verireason.model.policy import baseline, decide, fit_threshold, policy_report
from verireason.model.train import load_split_matrices, predict_pd, tune


def test_threshold_is_the_quantile_that_rejects_the_top_share():
    pd_valid = np.arange(1, 101) / 100  # 0.01 .. 1.00
    threshold = fit_threshold(pd_valid, reject_share=0.20)
    assert threshold == pytest.approx(np.quantile(pd_valid, 0.80))
    assert decide(pd_valid, threshold).mean() == pytest.approx(0.20, abs=0.01)


def test_a_tie_at_the_threshold_means_reject():
    assert decide(np.array([0.29, 0.30, 0.31]), 0.30).tolist() == [False, True, True]


def test_policy_report_matches_hand_values():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    report = policy_report(y, p, threshold=0.6)
    # rejected: p >= 0.6 -> rows 3, 4, 5 (y = 0, 1, 1); approved: rows 0, 1, 2 (y = 0, 0, 1)
    assert report["n"] == 6
    assert report["n_rejected"] == 3
    assert report["approval_rate"] == 0.5
    assert report["default_rate_approved"] == pytest.approx(1 / 3)
    assert report["default_rate_rejected"] == pytest.approx(2 / 3)
    # AUC by hand: 9 (positive, negative) pairs, 8 ranked correctly -> 8/9
    assert report["auc"] == pytest.approx(8 / 9)


def test_baseline_writes_main_and_sensitivity_lines(mini_cfg):
    mini_cfg["xgb"].update(FAST_XGB)
    mini_cfg["tuning_grid"] = {"max_depth": [2], "min_child_weight": [1], "colsample_bytree": [1.0]}
    mini_cfg["eval"]["auc_bootstrap"] = 50
    write_processed(mini_cfg, synthetic_table(3000, 0))
    tune(mini_cfg)
    result = baseline(mini_cfg)

    out = Path(mini_cfg["paths"]["results_dir"]) / "model" / "baseline.json"
    assert json.loads(out.read_text(encoding="utf-8")) == result
    assert result["reject_share"] == 0.20
    assert result["sensitivity"]["reject_share"] == 0.10
    # The threshold is fitted on valid and applied unchanged to test, so the test approval
    # rate is near 1 - q but not exact (ARCHITECTURE C4).
    assert result["test"]["approval_rate"] == pytest.approx(0.80, abs=0.05)
    assert result["sensitivity"]["test"]["approval_rate"] == pytest.approx(0.90, abs=0.05)
    assert result["threshold"] < result["sensitivity"]["threshold"]
    assert result["test_auc_ci"][0] < result["test"]["auc"] < result["test_auc_ci"][1]


def test_baseline_threshold_comes_from_valid(mini_cfg):
    """Test is never used to choose anything (ARCHITECTURE §4.1, review R1-01)."""
    mini_cfg["xgb"].update(FAST_XGB)
    mini_cfg["tuning_grid"] = {"max_depth": [2], "min_child_weight": [1], "colsample_bytree": [1.0]}
    mini_cfg["eval"]["auc_bootstrap"] = 20
    write_processed(mini_cfg, synthetic_table(3000, 0))
    manifest = tune(mini_cfg)
    result = baseline(mini_cfg)

    folder = Path(mini_cfg["paths"]["artifact_dir"]) / "models" / "ref" / manifest["tag"]
    booster = xgb.Booster(model_file=folder / "model.ubj")
    data = load_split_matrices(mini_cfg)
    pd_valid = predict_pd(booster, data["valid"][0])
    pd_test = predict_pd(booster, data["test"][0])

    assert result["threshold"] == fit_threshold(pd_valid, 0.20)
    assert result["sensitivity"]["threshold"] == fit_threshold(pd_valid, 0.10)
    assert result["threshold"] != fit_threshold(pd_test, 0.20)  # the two really differ
