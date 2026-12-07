"""Tests for verireason.writer.template (BUILD_PLAN Task 5.1).

The worst cases come from the real taxonomy (longest labels and tips), so a wording
change in configs/taxonomy.yaml or configs/letter_template.yaml that pushes a letter past
max_words fails here, not in production.
"""

import re
from pathlib import Path

import pytest

from verireason.config import load_config
from verireason.reasons.taxonomy import load_taxonomy
from verireason.service.schemas import WriterInput, WriterReason
from verireason.writer.template import load_template, render_template

REPO_ROOT = Path(__file__).resolve().parents[1]
REF = "100020"


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(REPO_ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="module")
def template() -> dict:
    return load_template(REPO_ROOT / "configs" / "letter_template.yaml")


@pytest.fixture(scope="module")
def sayable_reasons() -> list[WriterReason]:
    """Every sayable family of the real taxonomy as a specific reason, with its tips."""
    tax = load_taxonomy(REPO_ROOT / "configs" / "taxonomy.yaml")
    reasons = []
    for family in tax.families:
        if family.sayable:
            reasons.append(
                WriterReason(
                    reason_id=family.id,
                    level="specific",
                    label=family.label_en,
                    allowed_tips=list(family.allowed_tips),
                )
            )
    return reasons


def writer_input(reasons: list[WriterReason], cfg: dict) -> WriterInput:
    return WriterInput(
        application_ref=REF,
        reasons=reasons,
        numbers_allowed=[REF],
        lender_name=cfg["letter"]["lender_name"],
        grievance_contact=cfg["letter"]["grievance_contact"],
        language="en",
    )


def test_deterministic_and_contains_every_required_element(cfg, template, sayable_reasons):
    w = writer_input(sayable_reasons[:3], cfg)
    first = render_template(w, template)
    second = render_template(w, template)
    assert first == second

    text = first.letter_text.lower()
    for reason in w.reasons:
        assert reason.label.lower() in text
    for reason in w.reasons:
        for tip in reason.allowed_tips:
            assert tip in first.letter_text  # verbatim, case included
    assert w.grievance_contact in first.letter_text
    assert REF in first.letter_text
    assert first.families_cited == [reason.reason_id for reason in w.reasons]
    assert first.language == "en"


def test_reasons_appear_in_stated_order(cfg, template, sayable_reasons):
    w = writer_input(list(reversed(sayable_reasons[:3])), cfg)
    text = render_template(w, template).letter_text.lower()
    positions = [text.index(reason.label.lower()) for reason in w.reasons]
    assert positions == sorted(positions)


def test_worst_case_three_reasons_with_tips_within_max_words(cfg, template, sayable_reasons):
    """The 3 sayable families with the most words (label + tips) still fit max_words."""

    def n_words(reason: WriterReason) -> int:
        return len(" ".join([reason.label, *reason.allowed_tips]).split())

    longest = sorted(sayable_reasons, key=n_words, reverse=True)[:3]
    assert all(reason.allowed_tips for reason in longest)
    letter = render_template(writer_input(longest, cfg), template)
    assert len(letter.letter_text.split()) <= cfg["writer"]["max_words"]


def test_no_tips_means_no_tips_paragraph(cfg, template):
    generic = WriterReason(
        reason_id="generic",
        level="generic",
        label="the overall assessment of your credit application",
        allowed_tips=[],
    )
    letter = render_template(writer_input([generic], cfg), template)
    assert template["tips_intro"] not in letter.letter_text
    assert template["reasons_intro_one"] in letter.letter_text
    assert letter.families_cited == ["generic"]


def test_only_number_is_the_application_reference(cfg, template, sayable_reasons):
    """The fixed wording adds no digits of its own (verifier rule R5 in Step 6)."""
    letter = render_template(writer_input(sayable_reasons[:3], cfg), template)
    assert re.findall(r"\d+", letter.letter_text) == [REF]
