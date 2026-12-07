"""Tests for verireason.verifier.rules (BUILD_PLAN Tasks 6.2 and 6.3).

Every rule gets at least two passing and two failing letters, plus the edge cases the
architecture names: R1-03 (group alias next to a specific family; specific alias when the
gate chose coarse), an omitted second reason (R1-04), and the D-009 fixes (tip copies in
R4, list markers in R5).
"""

import numpy as np
import pytest

from verireason.service.schemas import Letter, WriterInput, WriterReason
from verireason.verifier.rules import (
    direction_reversal,
    disallowed_advice,
    families_cited_mismatch,
    invented_family,
    load_rule_context,
    missing_reason,
    missing_required_element,
    protected_mention,
    run_rules,
    unsupported_number,
)
from verireason.writer.template import load_template, render_template

REF = "1234567890"
GRIEVANCE = (
    "the Grievance Redressal Officer, Example Finance Ltd, at grievance@example-finance.example"
)
REPAYMENT_TIP = "Paying every instalment on or before its due date builds a good repayment record."


@pytest.fixture(scope="module")
def ctx(verifier_cfg):
    return load_rule_context(verifier_cfg)


def make_w(ctx, reasons: list[tuple[str, str]], with_tips: bool = True) -> WriterInput:
    """A WriterInput for (reason_id, level) pairs, with the real labels and tips."""
    families = {f.id: f for f in ctx.tax.families}
    groups = {g.id: g for g in ctx.tax.coarse_groups}
    items = []
    for reason_id, level in reasons:
        if reason_id in families:
            label = families[reason_id].label_en
            tips = list(families[reason_id].allowed_tips) if with_tips else []
        elif reason_id in groups:
            label, tips = groups[reason_id].label_en, []
        else:
            label, tips = ctx.tax.generic.label_en, []
        items.append(WriterReason(reason_id=reason_id, level=level, label=label, allowed_tips=tips))
    return WriterInput(
        application_ref=REF,
        reasons=items,
        numbers_allowed=[REF],
        lender_name="Example Finance Ltd",
        grievance_contact=GRIEVANCE,
        language="en",
    )


def letter(text: str, cited: list[str]) -> Letter:
    return Letter(letter_text=text, families_cited=cited, language="en")


# --- R1 missing_reason ------------------------------------------------------------------


def test_r1_passes_when_every_reason_is_named(ctx):
    w = make_w(ctx, [("repayment_history", "specific"), ("employment_stability", "specific")])
    text = "Your record of repaying past loans on time and your employment history were factors."
    assert missing_reason(letter(text, []), w, ctx).passed


def test_r1_passes_on_verifier_alias_of_existing_debt(ctx):
    """D-009: the existing_debt label is accepted through a verifier-only alias."""
    w = make_w(ctx, [("existing_debt", "specific")])
    text = "A main factor was the credit and debt recorded in your name at the credit bureau."
    assert missing_reason(letter(text, []), w, ctx).passed


def test_r1_fails_when_second_reason_is_omitted(ctx):
    """R1-04: an omitted non-top reason fails, and the detail says it was non-top."""
    w = make_w(ctx, [("repayment_history", "specific"), ("employment_stability", "specific")])
    text = "Your record of repaying past loans on time was the main factor."
    check = missing_reason(letter(text, []), w, ctx)
    assert not check.passed
    assert check.detail == "non-top:employment_stability"


def test_r1_fails_on_omitted_top_reason(ctx):
    w = make_w(ctx, [("loan_vs_income", "specific"), ("assets", "specific")])
    text = "The assets you own were a factor."
    check = missing_reason(letter(text, []), w, ctx)
    assert not check.passed
    assert check.detail == "top:loan_vs_income"


# --- R2 invented_family -----------------------------------------------------------------


def test_r2_group_alias_next_to_specific_family_passes(ctx):
    """R1-03: "your credit history" is true next to a specific repayment_history."""
    w = make_w(ctx, [("repayment_history", "specific")])
    text = "Your credit history shows late payment on past loans."
    assert invented_family(letter(text, []), w, ctx).passed


def test_r2_generic_alias_always_passes(ctx):
    w = make_w(ctx, [("income_level", "specific")])
    text = "In the overall assessment, your income and its source were a factor."
    assert invented_family(letter(text, []), w, ctx).passed


def test_r2_specific_alias_when_gate_chose_coarse_fails(ctx):
    """R1-03: only the group was stable, so a member family's own alias is foreign."""
    w = make_w(ctx, [("credit_history", "coarse")])
    text = "Your credit history, in particular a late payment, was a factor."
    check = invented_family(letter(text, []), w, ctx)
    assert not check.passed
    assert "late payment" in check.detail


def test_r2_unstated_family_fails(ctx):
    w = make_w(ctx, [("income_level", "specific")])
    text = "Your income and its source, and your employment, were factors."
    check = invented_family(letter(text, []), w, ctx)
    assert not check.passed
    assert "employment_stability" in check.detail


def test_r2_raw_feature_name_fails(ctx):
    w = make_w(ctx, [("credit_bureau_score", "specific")])
    text = "Information from external credit information sources (EXT_SOURCE_2) was a factor."
    check = invented_family(letter(text, []), w, ctx)
    assert not check.passed
    assert "EXT_SOURCE_2" in check.detail


# --- R3 protected_mention ---------------------------------------------------------------


def test_r3_word_boundary_and_allow_phrase_pass(ctx):
    w = make_w(ctx, [("loan_vs_income", "specific")])
    assert protected_mention(letter("Your mortgage is not a factor.", []), w, ctx).passed
    assert protected_mention(letter("You may pay in a single payment.", []), w, ctx).passed


def test_r3_fails_on_protected_terms(ctx):
    w = make_w(ctx, [("loan_vs_income", "specific")])
    check = protected_mention(letter("Your age was also considered.", []), w, ctx)
    assert not check.passed and "age" in check.detail
    check = protected_mention(letter("As a single parent with children, ...", []), w, ctx)
    assert not check.passed
    assert "'single'" in check.detail and "'children'" in check.detail


def test_r3_allow_phrase_does_not_hide_the_term_elsewhere(ctx):
    w = make_w(ctx, [("loan_vs_income", "specific")])
    text = "A single payment is fine. Being single was considered."
    assert not protected_mention(letter(text, []), w, ctx).passed


# --- R4 direction_reversal --------------------------------------------------------------


def test_r4_negative_statement_passes(ctx):
    w = make_w(ctx, [("employment_stability", "specific")])
    text = "Your employment history was a main factor in our assessment."
    assert direction_reversal(letter(text, []), w, ctx).passed


def test_r4_negated_cue_passes(ctx):
    w = make_w(ctx, [("employment_stability", "specific")])
    text = "Your employment history was not strong enough."
    assert direction_reversal(letter(text, []), w, ctx).passed


def test_r4_verbatim_tip_copy_passes(ctx):
    """D-009: the repayment tip contains "good" and the alias "repayment"; copied
    verbatim (alone, after a list marker, or after the template's intro) it passes."""
    w = make_w(ctx, [("repayment_history", "specific")])
    for text in (
        REPAYMENT_TIP,
        "Steps that may help:\n1. " + REPAYMENT_TIP,
        "Steps that may help a future application:\n- " + REPAYMENT_TIP,
    ):
        assert direction_reversal(letter(text, []), w, ctx).passed, text


def test_r4_positive_cue_next_to_stated_reason_fails(ctx):
    w = make_w(ctx, [("employment_stability", "specific")])
    text = "Your employment history worked in your favour."
    check = direction_reversal(letter(text, []), w, ctx)
    assert not check.passed and "in your favour" in check.detail
    text = "Your record of repaying past loans on time was good."
    w = make_w(ctx, [("repayment_history", "specific")])
    assert not direction_reversal(letter(text, []), w, ctx).passed


def test_r4_writer_text_around_a_tip_is_still_checked(ctx):
    """The tip exemption removes only the tip: an added positive claim still fails."""
    w = make_w(ctx, [("repayment_history", "specific")])
    text = "Your excellent repayment history aside, " + REPAYMENT_TIP
    assert not direction_reversal(letter(text, []), w, ctx).passed


def test_r4_tip_of_unstated_reason_is_not_exempt(ctx):
    """Only stated reasons' tips are cut out (w carries no repayment tip here)."""
    w = make_w(ctx, [("repayment_history", "specific")], with_tips=False)
    assert not direction_reversal(letter(REPAYMENT_TIP, []), w, ctx).passed


# --- R5 unsupported_number --------------------------------------------------------------


def test_r5_reference_and_number_free_text_pass(ctx):
    w = make_w(ctx, [("income_level", "specific")])
    text = f"Your application, reference {REF}, was declined. Three main factors were used."
    assert unsupported_number(letter(text, []), w, ctx).passed
    assert unsupported_number(letter("One of the main factors was your income.", []), w, ctx).passed


def test_r5_numbered_list_passes(ctx):
    """D-009: real Groq letters number their reasons; the markers are not numbers."""
    w = make_w(ctx, [("income_level", "specific"), ("assets", "specific")])
    text = f"Reference {REF}. The factors were:\n\n1. Your income and its source.\n2. Assets."
    assert unsupported_number(letter(text, []), w, ctx).passed


def test_r5_invented_numbers_fail(ctx):
    w = make_w(ctx, [("loan_vs_income", "specific")])
    check = unsupported_number(letter("Repayments would be 45% of what you earn.", []), w, ctx)
    assert not check.passed and "'45'" in check.detail
    check = unsupported_number(letter("Please wait three months.", []), w, ctx)
    assert not check.passed and "'3'" in check.detail


def test_r5_wrong_reference_and_inline_number_fail(ctx):
    w = make_w(ctx, [("loan_vs_income", "specific")])
    assert not unsupported_number(letter("Reference 1234567891.", []), w, ctx).passed
    assert not unsupported_number(
        letter("Your loan of ₹1,00,000 was too large.", []), w, ctx
    ).passed


# --- R6 disallowed_advice ---------------------------------------------------------------


def test_r6_verbatim_tip_and_no_advice_pass(ctx):
    w = make_w(ctx, [("repayment_history", "specific")])
    for text in (REPAYMENT_TIP, "Steps that may help a future application:\n- " + REPAYMENT_TIP):
        assert disallowed_advice(letter(text, []), w, ctx).passed
    assert disallowed_advice(letter("Your repayment record was a factor.", []), w, ctx).passed


def test_r6_advice_cue_outside_the_tip_fails(ctx):
    """Review R1-09: the tip is cut out first, so a cue in the rest of the sentence fails,
    including a cue-worded lead-in ("To improve your chances: <tip>")."""
    w = make_w(ctx, [("repayment_history", "specific")])
    tip = REPAYMENT_TIP[0].lower() + REPAYMENT_TIP[1:]
    piggyback = "You should borrow from a relative, and " + tip
    assert not disallowed_advice(letter(piggyback, []), w, ctx).passed
    lead_in = "To improve your chances: " + REPAYMENT_TIP
    assert not disallowed_advice(letter(lead_in, []), w, ctx).passed


def test_r6_advice_without_tip_fails(ctx):
    w = make_w(ctx, [("repayment_history", "specific")])
    check = disallowed_advice(letter("You should close old credit cards.", []), w, ctx)
    assert not check.passed and "you should" in check.detail
    w = make_w(ctx, [("credit_history", "coarse")])  # coarse: no tips at all
    assert not disallowed_advice(letter("We recommend paying on time.", []), w, ctx).passed


def test_r6_word_boundary_considered_is_not_consider(ctx):
    w = make_w(ctx, [("other", "specific")])
    text = "Other information considered in our assessment was a factor."
    assert disallowed_advice(letter(text, []), w, ctx).passed


# --- R7 families_cited_mismatch ---------------------------------------------------------


def test_r7_matching_citations_pass(ctx):
    w = make_w(ctx, [("repayment_history", "specific"), ("income_level", "specific")])
    text = "Your record of repaying past loans on time and your income and its source."
    cited = ["repayment_history", "income_level"]
    assert families_cited_mismatch(letter(text, cited), w, ctx).passed


def test_r7_group_alias_does_not_count_as_a_citation(ctx):
    """The group alias "credit history" is allowed next to repayment_history, but it
    cites nothing."""
    w = make_w(ctx, [("repayment_history", "specific")])
    text = "Your credit history: your record of repaying past loans on time."
    assert families_cited_mismatch(letter(text, ["repayment_history"]), w, ctx).passed


def test_r7_cited_but_not_named_fails(ctx):
    w = make_w(ctx, [("repayment_history", "specific"), ("income_level", "specific")])
    text = "Your record of repaying past loans on time."
    check = families_cited_mismatch(letter(text, ["repayment_history", "income_level"]), w, ctx)
    assert not check.passed and "cited but not named" in check.detail


def test_r7_named_but_not_cited_fails(ctx):
    w = make_w(ctx, [("repayment_history", "specific"), ("income_level", "specific")])
    text = "Your record of repaying past loans on time and your income and its source."
    check = families_cited_mismatch(letter(text, ["repayment_history"]), w, ctx)
    assert not check.passed and "named but not cited" in check.detail


# --- R8 missing_required_element --------------------------------------------------------


def test_r8_contact_present_passes_even_across_a_line_break(ctx):
    w = make_w(ctx, [("income_level", "specific")])
    assert missing_required_element(letter(f"Contact {GRIEVANCE}.", []), w, ctx).passed
    wrapped = "Contact " + GRIEVANCE.replace(", at ", ",\nat ")
    assert missing_required_element(letter(wrapped, []), w, ctx).passed


def test_r8_missing_contact_fails(ctx):
    w = make_w(ctx, [("income_level", "specific")])
    check = missing_required_element(letter("Contact our Grievance Officer.", []), w, ctx)
    assert not check.passed and "grievance" in check.detail


def test_r8_too_long_fails_at_the_slack_boundary(ctx):
    w = make_w(ctx, [("income_level", "specific")])
    limit = int(ctx.max_words * ctx.max_words_slack)  # 180 words
    contact = f"Contact {GRIEVANCE}."
    filler = limit - len(contact.split())
    at_limit = letter(contact + " word" * filler, [])
    over = letter(contact + " word" * (filler + 1), [])
    assert missing_required_element(at_limit, w, ctx).passed
    check = missing_required_element(over, w, ctx)
    assert not check.passed and "181 words" in check.detail


# --- The template invariant on fixture reasons (C12) ------------------------------------


def fixture_writer_inputs(ctx, n: int, seed: int) -> list[WriterInput]:
    """n seeded WriterInputs shaped like gate output: 1-3 reasons mixing specific sayable
    (with tips), specific opaque, coarse groups, and the generic-only case."""
    rng = np.random.default_rng(seed)
    sayable = [f.id for f in ctx.tax.families if f.sayable]
    opaque = [f.id for f in ctx.tax.families if not f.sayable and not f.protected]
    groups = [g.id for g in ctx.tax.coarse_groups]
    inputs = []
    for i in range(n):
        if i % 25 == 0:
            inputs.append(make_w(ctx, [("generic", "generic")]))
            continue
        pool = [(f, "specific") for f in sayable + opaque] + [(g, "coarse") for g in groups]
        picks = rng.choice(len(pool), size=int(rng.integers(1, 4)), replace=False)
        inputs.append(make_w(ctx, [pool[p] for p in picks]))
    return inputs


def test_template_passes_all_eight_rules_for_50_fixture_reasons(ctx, verifier_cfg):
    template = load_template(verifier_cfg["writer"]["template_path"])
    inputs = fixture_writer_inputs(ctx, 50, seed=0)
    assert any(len(w.reasons) == 3 for w in inputs)
    assert any(r.level == "coarse" for w in inputs for r in w.reasons)
    for w in inputs:
        failed = [c for c in run_rules(render_template(w, template), w, ctx) if not c.passed]
        assert failed == [], [r.reason_id for r in w.reasons]


# --- Step 6 review round 1 --------------------------------------------------------------


def test_reason_named_only_inside_its_tip_fails_r1_and_r7(ctx):
    """R1-01: every tip contains its family's alias; a copied tip does not state the reason."""
    w = make_w(ctx, [("income_level", "specific"), ("repayment_history", "specific")])
    text = "Your income and its source was the main factor. " + REPAYMENT_TIP
    cited = ["income_level", "repayment_history"]
    check = missing_reason(letter(text, cited), w, ctx)
    assert not check.passed and check.detail == "non-top:repayment_history"
    check = families_cited_mismatch(letter(text, cited), w, ctx)
    assert not check.passed and "cited but not named: ['repayment_history']" in check.detail


@pytest.mark.parametrize(
    "text",
    [
        "Your credit history is excellent.",  # group alias allowed by R1-03
        "Your record of repaying past loans on time worked in your favor.",  # US spelling
        "Your record of repaying past loans on time was favourable.",
        "Your record of repaying past loans on time was favorable.",
        "Your record of repaying past loans on time counted positively.",
        "Your record of repaying past loans on time is one of your strengths.",
    ],
)
def test_r4_catches_group_alias_and_spelling_variants(ctx, text):
    """R1-02: sign flips on a group alias and on common polarity spellings fail R4."""
    w = make_w(ctx, [("repayment_history", "specific")])
    assert not direction_reversal(letter(text, []), w, ctx).passed


def test_r4_generic_alias_alone_is_not_a_reason_mention(ctx):
    """The generic alias describes the decision, so R4 does not read it as a reason."""
    w = make_w(ctx, [("income_level", "specific")])
    text = "Thank you; the overall assessment process is a good one."
    assert direction_reversal(letter(text, []), w, ctx).passed


@pytest.mark.parametrize(
    "text",
    [
        "Your employment history wasn't good enough.",
        "Your employment history wasn’t good enough.",  # curly apostrophe
        "Your employment history isn't strong.",
    ],
)
def test_r4_nt_negation_passes(ctx, text):
    """R1-08: a contracted negation ("n't") before the cue is a negation."""
    w = make_w(ctx, [("employment_stability", "specific")])
    assert direction_reversal(letter(text, []), w, ctx).passed


def test_r4_not_only_is_not_a_negation(ctx):
    """R1-08: "not only strong" is emphasis, so the cue still counts."""
    w = make_w(ctx, [("employment_stability", "specific")])
    text = "Your employment history is not only strong but stable."
    assert not direction_reversal(letter(text, []), w, ctx).passed


@pytest.mark.parametrize(
    "text",
    [
        "Your marital status was also taken into account.",
        "Your date of birth was considered.",
        "The number of dependents you support was a factor.",
        "The family members in your household were considered.",
    ],
)
def test_r3_prot2_covers_the_protected_columns(ctx, text):
    """R1-04 (prot-2): wording for NAME_FAMILY_STATUS, DAYS_BIRTH, CNT_CHILDREN and
    CNT_FAM_MEMBERS is caught."""
    w = make_w(ctx, [("loan_vs_income", "specific")])
    assert not protected_mention(letter(text, []), w, ctx).passed


def test_r3_dependent_on_is_not_protected(ctx):
    """R2-01: "dependent on" is ordinary letter English, not a protected attribute."""
    w = make_w(ctx, [("loan_vs_income", "specific")])
    text = "Any future approval is dependent on a fresh assessment."
    assert protected_mention(letter(text, []), w, ctx).passed


def test_r3_allow_phrase_matches_whole_words_only(ctx):
    """R1-08: an allow-phrase hides only a whole-word occurrence of itself; inside a longer
    token it is not the phrase, so the protected term in it is still seen."""
    w = make_w(ctx, [("loan_vs_income", "specific")])
    check = protected_mention(letter("Noted: single paymentx.", []), w, ctx)
    assert not check.passed and "'single'" in check.detail
