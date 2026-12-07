"""Tests for verireason.reasons.gate (ARCHITECTURE C10, §5.3-5.4, BUILD_PLAN Task 4.4).

Mini taxonomy columns (family_index order): fam_a (sayable, has a tip), fam_b (sayable),
both in coarse group grp_one; score and other are opaque (no group, no tips).
"""

import numpy as np
import pytest
from fixtures.lesson import LESSON_F, lesson_taxonomy
from fixtures.synthetic import mini_taxonomy_dict

from verireason.reasons.gate import apply_gate, gate_summary
from verireason.reasons.stability import group_inclusion_prob, inclusion_prob
from verireason.reasons.taxonomy import Taxonomy

TAU, K = 0.8, 3


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.model_validate(mini_taxonomy_dict())


def gate(tax, F, P, Pg, tau=TAU, k=K):
    return apply_gate(np.array(F, dtype=np.float32), np.array(P), np.array(Pg), tax, tau, k)


def summary(stated) -> list[tuple[str, str]]:
    return [(s.reason_id, s.level) for s in stated]


def test_stable_families_are_specific_in_reference_rank_order(tax):
    stated, dropped = gate(tax, [0.5, 0.4, 0.3, 0.0], [0.9, 0.85, 0.9, 0.0], [1.0])
    assert summary(stated) == [("fam_a", "specific"), ("fam_b", "specific"), ("score", "specific")]
    assert [s.ref_rank for s in stated] == [1, 2, 3]
    assert [s.stability for s in stated] == [0.9, 0.85, 0.9]
    assert stated[0].allowed_tips == ["Tip for the first factor."]
    assert stated[0].family_shap == pytest.approx(0.5)
    assert dropped == []


def test_stable_opaque_family_keeps_its_own_vague_label_and_no_tips(tax):
    stated, _ = gate(tax, [0.0, 0.0, 0.9, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0])
    assert summary(stated) == [("score", "specific")]
    assert stated[0].label_en == "an external score"
    assert stated[0].allowed_tips == []


def test_unstable_sayable_family_with_a_stable_group_is_coarse(tax):
    stated, dropped = gate(tax, [0.5, 0.0, 0.3, 0.0], [0.5, 0.0, 0.9, 0.0], [0.9])
    assert summary(stated) == [("grp_one", "coarse"), ("score", "specific")]
    coarse = stated[0]
    assert coarse.label_en == "the first group"
    assert coarse.aliases == ["group one"]
    assert coarse.allowed_tips == []  # no tips at the coarse level
    assert (coarse.source_family, coarse.ref_rank) == ("fam_a", 1)
    assert (coarse.stability, coarse.group_stability) == (0.5, 0.9)
    assert dropped == []


def test_two_families_falling_to_the_same_group_are_stated_once(tax):
    stated, dropped = gate(tax, [0.5, 0.4, 0.0, 0.0], [0.5, 0.6, 0.0, 0.0], [0.95])
    assert summary(stated) == [("grp_one", "coarse")]
    assert stated[0].source_family == "fam_a"  # the higher-ranked family is the source
    assert dropped == []  # fam_b passed via its group: merged, not dropped


def test_nothing_stable_gives_only_the_generic_reason(tax):
    stated, dropped = gate(tax, [0.5, 0.4, 0.3, 0.0], [0.5, 0.6, 0.7, 0.0], [0.7])
    assert summary(stated) == [("generic", "generic")]
    assert stated[0].label_en == "the overall assessment"
    assert dropped == ["fam_a", "fam_b", "score"]


def test_unstable_opaque_family_is_dropped_never_coarse_even_if_a_group_is_stable(tax):
    """§5.3/§5.4 resolution, case 1: other reasons are stated, so no generic is added."""
    stated, dropped = gate(tax, [0.2, 0.0, 0.9, 0.0], [0.9, 0.0, 0.5, 0.0], [1.0])
    assert summary(stated) == [("fam_a", "specific")]
    assert dropped == ["score"]
    assert all(s.level != "coarse" for s in stated)


def test_unstable_opaque_family_alone_goes_to_generic_never_coarse(tax):
    """§5.3/§5.4 resolution, case 2: the opaque family was the only reason, so the letter
    falls to generic, although grp_one itself is perfectly stable (Pg = 1)."""
    stated, dropped = gate(tax, [0.0, 0.0, 0.9, 0.0], [0.0, 0.0, 0.5, 0.0], [1.0])
    assert summary(stated) == [("generic", "generic")]
    assert dropped == ["score"]


def test_p_exactly_tau_is_stable_for_families_and_groups(tax):
    stated, _ = gate(tax, [0.5, 0.0, 0.0, 0.0], [0.8, 0.0, 0.0, 0.0], [1.0], tau=0.8)
    assert summary(stated) == [("fam_a", "specific")]
    stated, _ = gate(tax, [0.5, 0.0, 0.0, 0.0], [0.7, 0.0, 0.0, 0.0], [0.8], tau=0.8)
    assert summary(stated) == [("grp_one", "coarse")]


def test_no_positive_family_gives_generic_and_drops_nothing(tax):
    stated, dropped = gate(tax, [-0.1, 0.0, -0.3, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0])
    assert summary(stated) == [("generic", "generic")]
    assert dropped == []


def test_lesson_exercise_gate():
    """lesson-00 "Your turn": coarse credit history, specific loan vs income, bureau
    score dropped; the same at tau = 1.0; all three specific at tau = 0.6."""
    tax = lesson_taxonomy()
    P = inclusion_prob(LESSON_F, K)[0]
    Pg = group_inclusion_prob(LESSON_F, K, tax)[0]
    for tau in [0.8, 1.0]:
        stated, dropped = apply_gate(LESSON_F[0, 0], P, Pg, tax, tau, K)
        assert summary(stated) == [("credit_history", "coarse"), ("loan_vs_income", "specific")]
        assert dropped == ["bureau_score"]
    stated, dropped = apply_gate(LESSON_F[0, 0], P, Pg, tax, 0.6, K)
    assert [s.reason_id for s in stated] == ["repayment", "loan_vs_income", "bureau_score"]
    assert dropped == []


def test_lesson_q2_strict_tau_keeps_one_vague_reason_and_adds_no_generic():
    """lesson-00 Q2 (tau = 1.0): bureau 100% is said; repayment 70% (group 95%) and loan vs
    income 85% (group 97.5%) are dropped; something was said, so no generic sentence."""
    tax = lesson_taxonomy()
    F = np.array([0.55, 0.0, 0.30, 0.0, 0.95, 0.0], dtype=np.float32)
    P = np.array([0.70, 0.0, 0.85, 0.0, 1.0, 0.0])
    Pg = np.array([0.95, 0.975])
    stated, dropped = apply_gate(F, P, Pg, tax, 1.0, K)
    assert summary(stated) == [("bureau_score", "specific")]
    assert dropped == ["repayment", "loan_vs_income"]


def test_gate_summary_counts_exactly_what_apply_gate_states(tax):
    """The vectorised sweep columns equal the per-applicant gate, dedupe included."""
    rng = np.random.default_rng(11)
    n = 300
    F = rng.normal(size=(n, 4)).astype(np.float32)
    P = rng.choice([0.5, 0.7, 0.8, 0.9, 1.0], size=(n, 4))
    Pg = rng.choice([0.6, 0.8, 0.95], size=(n, 1))
    result = gate_summary(F, P, Pg, tax, TAU, K)

    levels, sayable_specific, generic_only, top1_specific, p_specific = [], 0, 0, 0, []
    for i in range(n):  # the slow reference implementation, test only
        stated, _ = apply_gate(F[i], P[i], Pg[i], tax, TAU, K)
        levels += [s.level for s in stated]
        sayable_specific += sum(
            s.level == "specific" and s.reason_id in ("fam_a", "fam_b") for s in stated
        )
        p_specific += [s.stability for s in stated if s.level == "specific"]
        generic_only += stated[0].level == "generic"
        top1_specific += stated[0].level == "specific" and stated[0].ref_rank == 1
    assert result["pct_reasons_specific"] == pytest.approx(
        100 * levels.count("specific") / len(levels)
    )
    assert result["pct_reasons_specific_sayable"] == pytest.approx(
        100 * sayable_specific / len(levels)
    )
    assert result["pct_letters_generic_only"] == pytest.approx(100 * generic_only / n)
    assert result["pct_top1_specific"] == pytest.approx(100 * top1_specific / n)
    assert result["expected_false_specific"] == pytest.approx(1 - np.mean(p_specific))
    assert 0 < generic_only < n and "coarse" in levels  # the data exercises every branch
