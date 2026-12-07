"""Tests for verireason.writer.pipeline.produce_letter (BUILD_PLAN Task 6.5, C16).

A fake LLM client covers every branch: template mode, LLM error -> template, rule fail ->
template, pass -> LLM letter. The service path is rules only (DEC-09 = C).
"""

import copy

import pytest
from fixtures.letters import make_reasons

from verireason.reasons.engine import to_writer_input
from verireason.service.schemas import Letter
from verireason.verifier.rules import load_rule_context
from verireason.writer.llm_client import LLMResult
from verireason.writer.pipeline import produce_letter
from verireason.writer.template import load_template

REF = "4444444444"
INCOME = ("income_level", "specific", "your income and its source", [])


class FakeClient:
    """Returns a fixed letter (or error); records the messages it was sent."""

    def __init__(self, letter: Letter | None, error: str | None = None) -> None:
        self.letter = letter
        self.error = error
        self.messages: list = []

    def generate(self, messages, cached_tokens_in=None) -> LLMResult:
        self.messages.append(messages)
        return LLMResult(
            raw_text="{}",
            letter=self.letter,
            model_id="fake",
            tokens_in=10,
            tokens_out=10,
            latency_ms=1.0,
            n_calls=1,
            finish_reason="stop",
            error=self.error,
        )


@pytest.fixture(scope="module")
def ctx(verifier_cfg):
    return load_rule_context(verifier_cfg)


@pytest.fixture(scope="module")
def template(verifier_cfg):
    return load_template(verifier_cfg["writer"]["template_path"])


@pytest.fixture
def r():
    return make_reasons("app-1", [INCOME])


def llm_letter(verifier_cfg, text_extra: str = "") -> Letter:
    contact = verifier_cfg["letter"]["grievance_contact"]
    text = (
        f"Your application {REF} was declined. Your income and its source was the main "
        f"factor.{text_extra} Please contact {contact}."
    )
    return Letter(letter_text=text, families_cited=["income_level"], language="en")


def run(r, mode, verifier_cfg, ctx, template, client=None):
    return produce_letter(r, REF, mode, verifier_cfg, ctx, template, client)


def test_template_mode_returns_the_template(r, verifier_cfg, ctx, template):
    outcome = run(r, "template", verifier_cfg, ctx, template)
    assert outcome.path_used == "template" and outcome.fallback_reason is None
    assert REF in outcome.final_letter.letter_text
    assert outcome.llm_output is None and outcome.verdict is None


def test_passing_llm_letter_is_kept_and_verdict_is_rules_only(r, verifier_cfg, ctx, template):
    letter = llm_letter(verifier_cfg)
    outcome = run(r, "llm", verifier_cfg, ctx, template, FakeClient(letter))
    assert outcome.path_used == "llm" and outcome.fallback_reason is None
    assert outcome.final_letter == letter
    assert outcome.verdict.passed
    assert outcome.verdict.model_check_skipped is True and outcome.verdict.model_check is None
    assert set(outcome.timings_ms) == {"llm", "verify", "total"}


def test_rule_failure_falls_back_to_template_with_same_ref(r, verifier_cfg, ctx, template):
    bad = llm_letter(verifier_cfg, " Your age was also considered.")
    outcome = run(r, "llm", verifier_cfg, ctx, template, FakeClient(bad))
    assert outcome.path_used == "template"
    assert outcome.fallback_reason == "verifier_fail"
    assert outcome.verdict.failed_checks == ["protected_mention"]
    assert REF in outcome.final_letter.letter_text  # CR-02: same ref as the draft
    assert outcome.final_letter != bad


def test_llm_error_falls_back_to_template(r, verifier_cfg, ctx, template):
    outcome = run(r, "llm", verifier_cfg, ctx, template, FakeClient(None, "malformed_output"))
    assert outcome.path_used == "template"
    assert outcome.fallback_reason == "malformed_output"
    assert outcome.verdict is None


@pytest.mark.parametrize("error", ["server_error", "timeout", "rate_limited", "malformed_output"])
def test_any_error_falls_back_even_with_a_letter_present(error, r, verifier_cfg, ctx, template):
    """R1-07: the error alone decides, even if a (passing) letter came with it."""
    client = FakeClient(llm_letter(verifier_cfg), error)
    outcome = run(r, "llm", verifier_cfg, ctx, template, client)
    assert outcome.path_used == "template" and outcome.fallback_reason == error


def test_no_letter_and_no_error_falls_back_as_no_letter(r, verifier_cfg, ctx, template):
    outcome = run(r, "llm", verifier_cfg, ctx, template, FakeClient(None, None))
    assert outcome.path_used == "template" and outcome.fallback_reason == "no_letter"


def test_writer_never_sees_the_applicant_id(r, verifier_cfg, ctx, template):
    client = FakeClient(llm_letter(verifier_cfg))
    run(r, "llm", verifier_cfg, ctx, template, client)
    sent = str(client.messages)
    assert "app-1" not in sent and REF in sent


def test_model_check_in_service_is_refused(r, verifier_cfg, ctx, template):
    cfg = copy.deepcopy(verifier_cfg)
    cfg["verifier"]["model_check"]["in_service"] = True
    with pytest.raises(ValueError, match="DEC-09"):
        produce_letter(r, REF, "template", cfg, ctx, template)


def test_template_fallback_letter_itself_passes_the_rules(r, verifier_cfg, ctx, template):
    """The fallback is safe: the template letter passes the same rules (C12)."""
    from verireason.verifier.verify import verify

    outcome = run(r, "template", verifier_cfg, ctx, template)
    w = to_writer_input(r, verifier_cfg, REF)
    assert verify(outcome.final_letter, w, ctx, "v").passed
