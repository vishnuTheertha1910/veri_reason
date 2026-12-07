"""Tests for verireason.verifier.text (BUILD_PLAN Task 6.1).

The edge cases are the ones the architecture names (§6.2, C14, R1-03): word boundaries
("mortgage" vs "age"), the "single payment" allow-phrase, Indian digit grouping, number
words that are not numbers, and the courtesy sentence the model check must skip.
"""

from pathlib import Path

import pytest
import yaml

from verireason.reasons.taxonomy import TaxonomyError
from verireason.service.schemas import WriterInput, WriterReason
from verireason.verifier.text import (
    allowed_alias_set,
    cut_tips,
    extract_numbers,
    find_aliases,
    has_phrase,
    is_claim_sentence,
    load_cues,
    load_verifier_taxonomy,
    named_reason_ids,
    normalize,
    reason_aliases,
    sentences,
    strip_list_markers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"


@pytest.fixture(scope="module")
def tax():
    return load_verifier_taxonomy(CONFIGS / "taxonomy.yaml", CONFIGS / "verifier_aliases.yaml")


@pytest.fixture(scope="module")
def cues():
    return load_cues(CONFIGS / "verifier_cues.yaml")


def writer_input(reasons: list[tuple[str, str]], tax) -> WriterInput:
    """A WriterInput for (reason_id, level) pairs, with the real labels."""
    labels = {f.id: f.label_en for f in tax.families}
    labels.update({g.id: g.label_en for g in tax.coarse_groups})
    labels["generic"] = tax.generic.label_en
    return WriterInput(
        application_ref="1234567890",
        reasons=[
            WriterReason(reason_id=rid, level=level, label=labels[rid], allowed_tips=[])
            for rid, level in reasons
        ],
        numbers_allowed=["1234567890"],
        lender_name="Example Finance Ltd",
        grievance_contact="the Grievance Officer",
        language="en",
    )


def test_normalize_nfkc_lower_and_whitespace():
    assert normalize("  Your INCOME\n\n and   ﬁles ") == "your income and files"


def test_word_boundaries_mortgage_is_not_age():
    assert not has_phrase("Your mortgage was considered.", "age")
    assert has_phrase("Your age was considered.", "age")
    assert not has_phrase("Your average balance", "age")


def test_find_aliases_whole_words_only():
    text = "Your repayments and the loan amount."
    assert find_aliases(text, ["repayment", "loan amount"]) == ["loan amount"]


def test_strip_list_markers_only_at_line_start():
    text = "Factors:\n1. Your income.\n  2) Your job.\n- Your housing.\nPaid 3. times"
    expected = "Factors:\n Your income.\n Your job.\n Your housing.\nPaid 3. times"
    assert strip_list_markers(text) == expected


def test_sentences_keep_case_and_drop_markers():
    text = "Dear Applicant,\n\nThe factors were:\n1. Your income.\n2. Your job. Thank you!"
    assert sentences(text) == [
        "Dear Applicant, The factors were: Your income.",
        "Your job.",
        "Thank you!",
    ]


def test_extract_numbers_indian_grouping_and_percent(cues):
    assert extract_numbers("A loan of ₹1,00,000 and 5% interest.", cues.unit_words) == [
        "100000",
        "5",
    ]
    assert extract_numbers("Rs 2,500.50 is due.", cues.unit_words) == ["2500.50"]


def test_number_words_only_before_a_unit(cues):
    assert extract_numbers("This was one of the main factors.", cues.unit_words) == []
    assert extract_numbers("The three main factors were:", cues.unit_words) == []
    assert extract_numbers("Wait three months before applying.", cues.unit_words) == ["3"]
    assert extract_numbers("You paid late five times.", cues.unit_words) == ["5"]


def test_extract_numbers_ignores_list_markers(cues):
    text = "Factors:\n1. Your income.\n2. Your job.\nReference 1234567890."
    assert extract_numbers(text, cues.unit_words) == ["1234567890"]


def test_decimal_at_line_start_is_a_number_not_a_marker(cues):
    """R1-08: a marker needs whitespace after it, so "2.5" at a line start is kept whole."""
    assert extract_numbers("Repayments would be\n2.5 times what you earn.", cues.unit_words) == [
        "2.5"
    ]


def test_known_limit_number_shaped_like_a_marker_is_hidden(cues):
    """R1-08, documented limit: "45." at a line start followed by a space looks exactly like
    a list marker, so R5 cannot see it. Contrived; the model check backs this up."""
    assert extract_numbers("Repayments would be\n45. That is high.", cues.unit_words) == []


def test_tens_number_words_before_a_unit(cues):
    """R1-13: "thirty days" is a number; "thirty" alone is not."""
    assert extract_numbers("You may reapply after thirty days.", cues.unit_words) == ["30"]
    assert extract_numbers("Thirty reasons were not considered.", cues.unit_words) == []


def test_cut_tips_and_named_reason_ids(tax):
    """R1-01: a reason named only inside its copied tip is not named."""
    tip = "Paying every instalment on or before its due date builds a good repayment record."
    w = WriterInput(
        application_ref="1",
        reasons=[
            WriterReason(
                reason_id="repayment_history", level="specific", label="x", allowed_tips=[tip]
            )
        ],
        numbers_allowed=["1"],
        lender_name="L",
        grievance_contact="G",
        language="en",
    )
    assert "repayment" not in cut_tips("Note: " + tip, w)
    assert named_reason_ids(tip, w, tax) == []
    assert named_reason_ids("Your repayment record. " + tip, w, tax) == ["repayment_history"]


def test_courtesy_sentence_is_not_a_claim(cues, tax):
    assert not is_claim_sentence("Thank you for your interest in Example Finance.", cues, tax)


def test_claim_sentences(cues, tax):
    assert is_claim_sentence("Your income and its source were a factor.", cues, tax)
    assert is_claim_sentence("This proves you cannot repay.", cues, tax)
    assert is_claim_sentence("You should close a card.", cues, tax)
    assert is_claim_sentence("Your reference is 1234567890.", cues, tax)


def test_allowed_alias_set_adds_group_of_specific_sayable_family(tax):
    """R1-03: next to a specific repayment_history, "credit history" is allowed."""
    w = writer_input([("repayment_history", "specific")], tax)
    allowed = allowed_alias_set(w, tax)
    assert "credit history" in allowed
    assert "repayment" in allowed
    assert "overall assessment" in allowed  # generic is always allowed
    assert "employment" not in allowed


def test_allowed_alias_set_coarse_does_not_allow_member_families(tax):
    """A coarse reason allows its group's aliases, never a member family's aliases."""
    w = writer_input([("credit_history", "coarse")], tax)
    allowed = allowed_alias_set(w, tax)
    assert "credit history" in allowed
    assert "repayment" not in allowed


def test_allowed_alias_set_opaque_specific_adds_no_group(tax):
    w = writer_input([("credit_bureau_score", "specific")], tax)
    allowed = allowed_alias_set(w, tax)
    assert "credit score" in allowed
    assert "credit history" not in allowed


def test_verifier_aliases_merged_and_every_label_names_its_reason(tax):
    """D-009: with the verifier aliases, every stateable label contains one of its own
    aliases, so a letter that copies the label passes R1 (the template does)."""
    assert "size of the loan" in reason_aliases("loan_vs_income", tax)
    assert "debt recorded" in reason_aliases("existing_debt", tax)
    places = [(f.id, f.label_en) for f in tax.families if not f.protected]
    places += [(g.id, g.label_en) for g in tax.coarse_groups]
    places.append(("generic", tax.generic.label_en))
    for reason_id, label in places:
        assert find_aliases(label, reason_aliases(reason_id, tax)), reason_id


def test_verifier_aliases_are_validated(tmp_path):
    """A verifier alias that another family's label contains is refused at load time."""
    bad = tmp_path / "aliases.yaml"
    bad.write_text(yaml.safe_dump({"extra_aliases": {"existing_debt": ["your income"]}}))
    with pytest.raises(TaxonomyError):
        load_verifier_taxonomy(CONFIGS / "taxonomy.yaml", bad)
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(yaml.safe_dump({"extra_aliases": {"no_such_family": ["x"]}}))
    with pytest.raises(TaxonomyError):
        load_verifier_taxonomy(CONFIGS / "taxonomy.yaml", unknown)
