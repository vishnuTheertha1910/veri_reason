"""Tests for verireason.reasons.shap_groups (ARCHITECTURE C6, BUILD_PLAN Task 3.1)."""

from pathlib import Path

import numpy as np
import pytest
from fixtures.synthetic import FAST_XGB, mini_taxonomy_dict, synthetic_table

from verireason.config import load_config
from verireason.model.train import train_xgb
from verireason.reasons.shap_groups import (
    ShapAdditivityError,
    additivity_error,
    check_additivity,
    family_matrix,
    feature_contribs,
    group_to_families,
    predict_margin,
    ranked_positive,
)
from verireason.reasons.taxonomy import Taxonomy, family_index

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["F1", "F2", "REGION"]


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.model_validate(mini_taxonomy_dict())


@pytest.fixture(scope="module")
def model_and_data():
    """A small booster trained on data with a categorical column and missing values."""
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    params = dict(cfg["xgb"])
    params.update(FAST_XGB)
    table = synthetic_table(3000, seed=1)
    rng = np.random.default_rng(2)
    table.loc[rng.random(len(table)) < 0.15, "F1"] = np.nan
    table.loc[rng.random(len(table)) < 0.10, "REGION"] = np.nan
    X = table[NAMES]
    y = table["TARGET"].to_numpy()
    booster = train_xgb(X[:2000], y[:2000], X[2000:], y[2000:], params, seed=42)
    return booster, X[2000:]


def test_grouping_matches_a_hand_computed_example(tax):
    """3 features, 2 families: F1 and F2 -> fam_a, REGION -> other."""
    contribs = np.array(
        [
            [0.10, 0.20, -0.30, 0.50],  # F1, F2, REGION, bias
            [-0.40, 0.05, 0.25, 0.50],
        ],
        dtype=np.float32,
    )
    F, bias = group_to_families(contribs, NAMES, tax)
    # columns: fam_a, fam_b, score, other
    expected = np.array([[0.30, 0.0, 0.0, -0.30], [-0.35, 0.0, 0.0, 0.25]], dtype=np.float32)
    np.testing.assert_allclose(F, expected, atol=1e-7)
    np.testing.assert_allclose(bias, [0.5, 0.5])
    assert F.dtype == np.float32


def test_family_columns_follow_family_index(tax):
    M = family_matrix(NAMES, tax)
    assert M.shape == (3, len(family_index(tax)))
    assert family_index(tax) == ["fam_a", "fam_b", "score", "other"]
    # every feature row has exactly one 1
    np.testing.assert_array_equal(M.sum(axis=1), [1, 1, 1])
    np.testing.assert_array_equal(M[:, 0], [1, 1, 0])  # fam_a = F1, F2
    np.testing.assert_array_equal(M[:, 3], [0, 0, 1])  # other = REGION


def test_contribs_width_must_match_feature_names(tax):
    contribs = np.zeros((2, 3), dtype=np.float32)  # 3 columns but 3 names + bias = 4
    with pytest.raises(ValueError, match="columns"):
        group_to_families(contribs, NAMES, tax)


def test_additivity_holds_with_categoricals_and_missing_values(model_and_data, tax):
    booster, X = model_and_data
    assert X["F1"].isna().any() and X["REGION"].isna().any()
    contribs = feature_contribs(booster, X)
    assert contribs.shape == (len(X), len(NAMES) + 1)
    assert contribs.dtype == np.float32
    assert np.abs(contribs[:, 2]).max() > 0  # the categorical column gets a contribution

    F, bias = group_to_families(contribs, NAMES, tax)
    margin = predict_margin(booster, X)
    errors = additivity_error(F, bias, margin)
    assert errors.shape == (len(X),)
    assert errors.max() <= 1e-3
    assert check_additivity(F, bias, margin, tol=1e-3) == pytest.approx(errors.max())


def test_nan_contribution_raises():
    """NaN > tol is False, so a NaN must not slip through as "passed" (review R1-02)."""
    F = np.array([[np.nan, 0.1]], dtype=np.float32)
    with pytest.raises(ShapAdditivityError):
        check_additivity(F, np.zeros(1, dtype=np.float32), np.array([0.1]), tol=1e-3)


def test_empty_batch_raises():
    F = np.zeros((0, 2), dtype=np.float32)
    empty = np.zeros(0, dtype=np.float32)
    with pytest.raises(ValueError, match="no rows"):
        check_additivity(F, empty, empty, tol=1e-3)


def test_broken_additivity_raises(model_and_data, tax):
    booster, X = model_and_data
    F, bias = group_to_families(feature_contribs(booster, X), NAMES, tax)
    margin = predict_margin(booster, X)
    with pytest.raises(ShapAdditivityError):
        check_additivity(F, np.zeros_like(bias), margin, tol=1e-3)  # bias forgotten


def test_ranked_positive_keeps_positive_families_in_order():
    F = np.array(
        [
            [0.5, -0.2, 0.9, 0.1],  # all but one positive: top 3 = 2, 0, 3
            [-0.1, -0.2, -0.3, 0.0],  # nothing positive (0 is not a push towards default)
            [0.2, 0.2, -1.0, 0.0],  # a tie: the lower family index comes first
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(ranked_positive(F, k=3), [[2, 0, 3], [-1, -1, -1], [0, 1, -1]])
    np.testing.assert_array_equal(ranked_positive(F, k=1), [[2], [-1], [0]])
