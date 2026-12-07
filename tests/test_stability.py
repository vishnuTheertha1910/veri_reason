"""Tests for verireason.reasons.stability (ARCHITECTURE C9, BUILD_PLAN Tasks 4.3 and 4.5).

The core fixture is a hand-made 3-model x 2-applicant x 4-family array with k = 2, whose
answers were worked out by hand (below). Family order is the mini taxonomy's
family_index: fam_a, fam_b (both in group grp_one), score, other (both opaque).
"""

import numpy as np
import pandas as pd
import pytest
from fixtures.lesson import LESSON_F, lesson_taxonomy
from fixtures.synthetic import mini_taxonomy_dict

from verireason.reasons.stability import (
    bootstrap_members,
    ci_summary,
    eps_sensitivity,
    family_instability,
    grid_sensitivity,
    group_inclusion_prob,
    inclusion_prob,
    mean_topk_jaccard,
    multiplicity,
    tau_sweep,
    top1_agreement,
    topk_positive,
    u_and_ci,
    unstable_share,
)
from verireason.reasons.taxonomy import Taxonomy

K_SMALL = 2
#                   fam_a fam_b score other
F_HAND = np.array(
    [
        [[0.5, 0.3, 0.3, -0.1], [0.0, 0.2, 0.0, 0.4]],  # model 0 = reference
        [[0.2, 0.1, 0.4, 0.0], [0.1, 0.1, -0.2, -0.3]],  # model 1
        [[0.6, -0.1, 0.0, 0.2], [-0.1, -0.3, 0.0, 0.5]],  # model 2
    ],
    dtype=np.float32,
)
# Top-2 positive families by hand (ties -> lower index; 0.0 is not positive):
#   applicant 0: m0 {fam_a, fam_b} (fam_b ties score at 0.3, lower index wins)
#                m1 {score, fam_a}            m2 {fam_a, other}
#   applicant 1: m0 {other, fam_b}            m1 {fam_a, fam_b} (0.1 tie, both kept)
#                m2 {other} (only one positive family)
P_HAND = np.array([[3, 1, 1, 1], [1, 2, 0, 2]]) / 3
PG_HAND = np.array([[3], [2]]) / 3  # grp_one = fam_a or fam_b in the model's top-2
BOOT = {"n_boot": 200, "seed": 0, "level": 0.95}


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.model_validate(mini_taxonomy_dict())


def test_topk_positive_breaks_ties_by_lower_index_and_allows_fewer_than_k():
    mask = topk_positive(F_HAND, K_SMALL)
    assert mask.shape == F_HAND.shape
    assert mask[0, 0].tolist() == [True, True, False, False]  # fam_b beats score on the tie
    assert mask[1, 1].tolist() == [True, True, False, False]  # 0.1 tie: both in top-2
    assert mask[2, 1].tolist() == [False, False, False, True]  # one positive family only
    assert not topk_positive(np.zeros((2, 4), dtype=np.float32), 3).any()  # 0 is not positive


def test_inclusion_prob_and_group_inclusion_prob_match_the_hand_values(tax):
    np.testing.assert_allclose(inclusion_prob(F_HAND, K_SMALL), P_HAND)
    np.testing.assert_allclose(group_inclusion_prob(F_HAND, K_SMALL, tax), PG_HAND)


def test_group_inclusion_ignores_opaque_families(tax):
    """A model whose top-k holds only opaque families does not count for any group."""
    F = np.array([[[0.0, 0.0, 0.5, 0.4]], [[0.3, 0.0, 0.5, 0.0]]], dtype=np.float32)
    np.testing.assert_allclose(group_inclusion_prob(F, K_SMALL, tax), [[0.5]])


def test_top1_agreement_and_jaccard():
    # top-1: applicant 0: fam_a, score, fam_a -> 2/3; applicant 1: other, fam_a, other -> 2/3
    np.testing.assert_allclose(top1_agreement(F_HAND, ref_idx=0), [2 / 3, 2 / 3])
    # Jaccard vs the reference, other models only:
    #   applicant 0: {a,b}~{a,score} = 1/3, {a,b}~{a,other} = 1/3            -> 1/3
    #   applicant 1: {b,other}~{a,b} = 1/3, {b,other}~{other} = 1/2         -> 5/12
    np.testing.assert_allclose(mean_topk_jaccard(F_HAND, 0, K_SMALL), [1 / 3, 5 / 12])


def test_jaccard_of_two_empty_topk_sets_is_one():
    F = np.array([[[-1.0, -1.0]], [[-1.0, -2.0]]], dtype=np.float32)
    np.testing.assert_allclose(mean_topk_jaccard(F, 0, 1), [1.0])


def test_unstable_shares_u_and_u1_including_p_equal_to_tau():
    ref_topk = topk_positive(F_HAND[0], K_SMALL)
    ref_top1 = topk_positive(F_HAND[0], 1)
    P = inclusion_prob(F_HAND, K_SMALL)
    # applicant 0: fam_b has P = 1/3 -> unstable. applicant 1: fam_b, other at 2/3.
    assert unstable_share(P, ref_topk, 0.6) == 0.5
    assert unstable_share(P, ref_topk, 2 / 3) == 0.5  # P == tau counts as stable
    assert unstable_share(P, ref_topk, 0.7) == 1.0
    assert unstable_share(P, ref_top1, 0.6) == 0.0  # top-1: fam_a (1), other (2/3)
    assert unstable_share(P, ref_top1, 0.7) == 0.5


def test_family_instability_table():
    table = family_instability(P_HAND, topk_positive(F_HAND[0], K_SMALL), ["a", "b", "s", "o"])
    assert table["n_in_ref_topk"].tolist() == [1, 2, 0, 1]
    np.testing.assert_allclose(table["mean_P"], [1.0, 0.5, np.nan, 2 / 3])


def test_multiplicity_uses_each_models_own_threshold():
    pd_all = np.array([[0.9, 0.5, 0.1, 0.8], [0.9, 0.2, 0.1, 0.8], [0.4, 0.5, 0.9, 0.8]])
    thresholds = np.array([0.5, 0.5, 0.5])  # PD >= threshold rejects
    ref_rejected = pd_all[0] >= thresholds[0]  # applicants 0, 1, 3
    result = multiplicity(pd_all, thresholds, ref_rejected)
    np.testing.assert_allclose(result["pct_rejected_by_each_model"], [100, 200 / 3, 200 / 3])
    assert result["pct_rejected_by_all"] == pytest.approx(100 / 3)  # only applicant 3
    assert result["pct_approved_by_any"] == pytest.approx(200 / 3)


def test_bootstrap_of_identical_models_has_zero_width():
    F_same = np.repeat(F_HAND[:1], 5, axis=0)
    ref_topk = topk_positive(F_same[0], K_SMALL)
    low, high = bootstrap_members(
        F_same, lambda P: unstable_share(P, ref_topk, 0.8), 100, 1, K_SMALL, 0.95
    )
    assert low == high == 0.0


@pytest.mark.parametrize("n_models", [6, 10])
def test_bootstrap_p_equal_to_tau_stays_stable(n_models):
    """P == tau must pass inside every replicate too. Summing float weights counts/M gave
    6 x (1/6) = 0.9999999999999999 < 1.0, so identical models looked unstable at tau 1.0
    (found in the Step 4 smoke sweep). With 10 models, 7 of 10 votes must meet tau 0.7.
    """
    F_same = np.repeat(F_HAND[:1], n_models, axis=0)
    ref_topk = topk_positive(F_same[0], K_SMALL)
    for tau in [1.0, 0.7]:
        low, high = bootstrap_members(
            F_same, lambda P, t=tau: unstable_share(P, ref_topk, t), 200, 2, K_SMALL, 0.95
        )
        assert (low, high) == (0.0, 0.0), tau
    # The point estimate: 7 of 10 models keep fam_a, so P is exactly 0.7 and passes.
    F = np.repeat(F_HAND[:1], 10, axis=0)
    F[7:, 0, 0] = -1.0  # 3 models lose fam_a
    P = inclusion_prob(F, K_SMALL)
    assert P[0, 0] == 0.7 and unstable_share(P[:1], topk_positive(F[0, :1], 1), 0.7) == 0.0


def test_bootstrap_matches_a_plain_loop_oracle_when_p_hits_tau_exactly():
    """bootstrap_members equals its definition, recomputed by a plain loop with the same
    seed: resample M models, P = mean of the drawn models' 0/1 top-k (exact), 90% CI from
    the 5% and 95% quantiles. This pins the CI tails (a (1 - level) tail mutant fails
    only here). In every applicant 7 of the 10 models rank fam_a first, so many
    replicates sit exactly at P = tau = 0.7.
    Note: a float32 division of the vote count is NOT caught, and need not be: under
    NumPy 2 (NEP 50) a Python-float tau is cast to float32 for the comparison, so
    float32(7/10) >= 0.7 holds (Step 4 report, mutant M12).
    """
    rng = np.random.default_rng(8)
    n_models, n_applicants, tau, seed = 10, 200, 0.7, 4
    F = np.full((n_models, n_applicants, 2), [-1.0, 1.0], dtype=np.float32)  # fam_b first
    for i in range(n_applicants):
        F[rng.choice(n_models, size=7, replace=False), i] = [1.0, -1.0]  # 7 rank fam_a
    ref_top1 = np.zeros((n_applicants, 2), dtype=bool)
    ref_top1[:, 0] = True

    def stat(P):
        return unstable_share(P, ref_top1, tau)

    low, high = bootstrap_members(F, stat, 300, seed, 1, 0.9)

    in_top1 = topk_positive(F, 1)
    draws_rng = np.random.default_rng(seed)
    oracle = []
    for _ in range(300):
        draws = draws_rng.integers(0, n_models, size=n_models)
        oracle.append(stat(in_top1[draws].mean(axis=0)))
    tail = (1 - 0.9) / 2  # the same expression as the code, so the quantiles match exactly
    assert (low, high) == (np.quantile(oracle, tail), np.quantile(oracle, 1 - tail))


def test_u_and_ci_gives_u1_its_own_top1_interval():
    """U1_ci must be the bootstrap of U1 (reference top-1), not a copy of U's (top-k)
    interval (review R1-02, K13). On this array the two intervals differ."""
    rng = np.random.default_rng(3)
    F = rng.normal(size=(20, 300, 4)).astype(np.float32)
    tau, k = 0.6, K_SMALL
    result = u_and_ci(F, F[0], tau, k, BOOT)
    ref_top1 = topk_positive(F[0], 1)
    expected = bootstrap_members(
        F,
        lambda P: unstable_share(P, ref_top1, tau),
        BOOT["n_boot"],
        BOOT["seed"],
        k,
        BOOT["level"],
    )
    assert result["U1_ci"] == list(expected)
    assert result["U1_ci"] != result["U_ci"]


def test_ci_summary_hand_case_hull_mean_and_bias():
    """D-006 on hand numbers: replicates 0.1, 0.2, 0.3, 0.6 and point estimate 0.5, 50%
    level. Percentile CI = 25% and 75% quantiles = (0.175, 0.375), which excludes 0.5;
    hull = (0.175, 0.5); mean = 0.3; bias = 0.3 - 0.5 = -0.2."""
    result = ci_summary(np.array([0.1, 0.2, 0.3, 0.6]), 0.5, 0.5)
    assert result["ci"] == pytest.approx([0.175, 0.375])
    assert result["hull"] == pytest.approx([0.175, 0.5])
    assert result["boot_mean"] == pytest.approx(0.3)
    assert result["boot_bias"] == pytest.approx(-0.2)


def test_ci_summary_hull_extends_down_when_the_point_is_below_the_ci():
    """Review R2-02, the low side (the one "Supported" uses): replicates 0.4/0.5/0.6/0.7,
    point 0.1, 50% level -> CI (0.475, 0.625), hull (0.1, 0.625), mean 0.55, bias 0.45."""
    result = ci_summary(np.array([0.4, 0.5, 0.6, 0.7]), 0.1, 0.5)
    assert result["ci"] == pytest.approx([0.475, 0.625])
    assert result["hull"] == pytest.approx([0.1, 0.625])
    assert result["boot_mean"] == pytest.approx(0.55)
    assert result["boot_bias"] == pytest.approx(0.45)


def test_verdict_hull_always_contains_the_point_estimate():
    """D-006: the verdict interval holds U and U1 at every tau, including tau = 1.0, where a
    resample can only lose disagreeing models, so the percentile CI can sit below U."""
    rng = np.random.default_rng(3)
    F = rng.normal(size=(20, 300, 4)).astype(np.float32)
    excluded = 0
    for tau in [0.5, 0.6, 0.8, 1.0]:
        u = u_and_ci(F, F[0], tau, K_SMALL, BOOT)
        for name in ["U", "U1"]:
            low, high = u[f"{name}_hull"]
            assert low <= u[name] <= high
            assert low <= u[f"{name}_ci"][0] and u[f"{name}_ci"][1] <= high  # hull covers ci
            assert u[f"{name}_boot_bias"] == u[f"{name}_boot_mean"] - u[name]
            excluded += not (u[f"{name}_ci"][0] <= u[name] <= u[f"{name}_ci"][1])
    assert excluded > 0  # the data really has a CI that misses U, so the hull matters


def test_bootstrap_resamples_models_so_different_models_give_a_real_width():
    """Different models give a CI with real width, reproducible from the seed.

    Not asserted: that the CI contains the point estimate. U thresholds P at tau, and a
    percentile bootstrap of such a statistic can be biased; on this very array U = 0.913
    lies just above the CI (0.818, 0.910) (Step 4 report, "bootstrap bias" note).
    """
    rng = np.random.default_rng(3)
    F = rng.normal(size=(20, 300, 4)).astype(np.float32)
    ref_topk = topk_positive(F[0], K_SMALL)
    low, high = bootstrap_members(
        F, lambda P: unstable_share(P, ref_topk, 0.6), 300, 1, K_SMALL, 0.95
    )
    assert high - low > 0.05
    again = bootstrap_members(F, lambda P: unstable_share(P, ref_topk, 0.6), 300, 1, K_SMALL, 0.95)
    assert again == (low, high)  # seeded: reproducible


# --- the lesson-00 "Your turn" exercise as an oracle -----------------------------------------


def test_lesson_exercise_agreement_and_group_agreement():
    tax = lesson_taxonomy()
    np.testing.assert_allclose(inclusion_prob(LESSON_F, 3), [[0.6, 0.4, 1.0, 0.0, 0.6, 0.4]])
    np.testing.assert_allclose(group_inclusion_prob(LESSON_F, 3, tax), [[1.0, 1.0]])


# --- Task 4.5 sensitivities -----------------------------------------------------------------


def test_tau_sweep_has_one_row_per_tau_and_u_never_falls_as_tau_rises(tax):
    rng = np.random.default_rng(5)
    F = rng.normal(size=(8, 50, 4)).astype(np.float32)
    table = tau_sweep(F, 0, tax, [0.5, 0.8, 1.0], 3, BOOT)
    assert table["tau"].tolist() == [0.5, 0.8, 1.0]
    assert table["U"].is_monotonic_increasing
    # Not asserted: U_lo <= U <= U_hi (a percentile CI need not contain U, review R1-04).
    # The D-006 verdict hull does contain it by construction:
    assert (table["U_hull_lo"] <= table["U"]).all() and (table["U"] <= table["U_hull_hi"]).all()
    assert {"U_boot_mean", "U_boot_bias", "U1_hull_lo", "U1_boot_bias"} <= set(table.columns)
    assert table["pct_letters_generic_only"].is_monotonic_increasing
    expected = {"U1", "U1_lo", "U1_hi", "pct_reasons_specific", "expected_false_specific"}
    assert expected <= set(table.columns)


def test_eps_sensitivity_refilters_and_leaves_u_nan_without_the_reference():
    candidates = pd.DataFrame({"model_id": [0, 1, 2], "val_auc": [0.800, 0.803, 0.799]})
    F_cand = F_HAND
    table = eps_sensitivity(candidates, [0.002, 0.005], F_cand, 0.6, K_SMALL, BOOT)
    narrow, wide = table.iloc[0], table.iloc[1]
    assert (narrow["n_members"], narrow["n_excluded_by_eps"]) == (1, 2)
    assert not narrow["ref_in_set"] and np.isnan(narrow["U"])
    assert (wide["n_members"], wide["n_excluded_by_eps"], wide["ref_in_set"]) == (3, 0, True)
    assert wide["U"] == 0.5  # all three hand models: the hand value above
    assert wide["U_hull_lo"] <= wide["U"] <= wide["U_hull_hi"]
    assert wide["U_boot_bias"] == wide["U_boot_mean"] - wide["U"]
    assert np.isnan(narrow["U_hull_lo"]) and np.isnan(narrow["U_boot_bias"])


def test_grid_sensitivity_does_not_count_the_reference_twice():
    # Grid of 3 configs: config 1 is the reference (identical to member 0), config 2 is
    # outside eps. members_plus_grid = the 3 members + config 0 only = 4 models.
    grid_F = np.stack([F_HAND[1], F_HAND[0], F_HAND[2]])
    result = grid_sensitivity(
        grid_F,
        np.array([0.800, 0.801, 0.700]),
        ref_config_id=1,
        F_members=F_HAND,
        ref_idx=0,
        best_val_auc=0.801,
        eps=0.005,
        tau=0.6,
        k=K_SMALL,
        boot=BOOT,
    )
    assert result["grid_in_eps"] == [0, 1]
    assert result["grid_only"]["n_models"] == 2
    assert result["members_plus_grid"]["n_models"] == 4
