"""Tests for verireason.verifier.model_check (BUILD_PLAN Task 6.4, DEC-09 = C).

A fake scorer drives pass and fail, so the logic around MiniCheck (claim selection,
theta, the result fields) is tested without torch. The one real-model test is marked
`nli`: CI deselects it, and it runs on Colab with the nli extra.
The import-graph test pins the DEC-09 promise that the service never loads the model.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from verireason.service.schemas import Letter, WriterInput, WriterReason
from verireason.verifier.model_check import ModelChecker, make_model_checker, render_grounding
from verireason.verifier.rules import load_rule_context

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("verireason.verifier.model_check", "torch", "transformers", "minicheck")


class FakeScorer:
    """Support probability 0.1 for any claim containing a trigger word, else 0.9.
    Records every claim it was asked to score."""

    def __init__(self, trigger: str = "proves") -> None:
        self.trigger = trigger
        self.seen: list[str] = []

    def score(self, document: str, claims: list[str]) -> list[float]:
        self.seen.extend(claims)
        return [0.1 if self.trigger in claim else 0.9 for claim in claims]


@pytest.fixture(scope="module")
def ctx(verifier_cfg):
    return load_rule_context(verifier_cfg)


@pytest.fixture
def w() -> WriterInput:
    return WriterInput(
        application_ref="1234567890",
        reasons=[
            WriterReason(
                reason_id="income_level",
                level="specific",
                label="your income and its source",
                allowed_tips=["Including all regular, documented income gives a full picture."],
            )
        ],
        numbers_allowed=["1234567890"],
        lender_name="Example Finance Ltd",
        grievance_contact="the Grievance Officer",
        language="en",
    )


def checker(verifier_cfg, ctx, scorer) -> ModelChecker:
    return ModelChecker(verifier_cfg["verifier"]["model_check"], ctx.cues, ctx.tax, scorer)


def letter(text: str) -> Letter:
    return Letter(letter_text=text, families_cited=["income_level"], language="en")


def test_render_grounding_states_reasons_tips_and_fixed_facts(w):
    document = render_grounding(w)
    assert "A main factor in the assessment was your income and its source." in document
    assert w.reasons[0].allowed_tips[0] in document
    assert "1234567890" in document and "the Grievance Officer" in document


def test_supported_letter_passes(verifier_cfg, ctx, w):
    result = checker(verifier_cfg, ctx, FakeScorer()).check(
        letter("Your income and its source was a main factor."), w
    )
    assert result.passed
    assert result.min_support_prob == pytest.approx(0.9)
    assert result.unsupported_sentences == []
    assert result.checker == "minicheck-flan-t5-large"


def test_unsupported_claim_fails(verifier_cfg, ctx, w):
    text = "Your income and its source was a main factor. This proves you will default."
    result = checker(verifier_cfg, ctx, FakeScorer()).check(letter(text), w)
    assert not result.passed
    assert result.unsupported_sentences == ["This proves you will default."]
    assert result.min_support_prob == pytest.approx(0.1)


def test_courtesy_sentence_is_not_scored(verifier_cfg, ctx, w):
    """A courtesy sentence is never sent to the scorer, even one the fake would fail."""
    scorer = FakeScorer(trigger="Thank")
    text = "Thank you for your interest in Example Finance. Your income was a factor."
    result = checker(verifier_cfg, ctx, scorer).check(letter(text), w)
    assert result.passed
    assert scorer.seen == ["Your income was a factor."]


def test_letter_without_claims_passes_with_prob_one(verifier_cfg, ctx, w):
    scorer = FakeScorer()
    result = checker(verifier_cfg, ctx, scorer).check(letter("Dear Applicant, thank you."), w)
    assert result.passed and result.min_support_prob == 1.0 and scorer.seen == []


def test_theta_boundary_counts_as_supported(verifier_cfg, ctx, w):
    """A probability exactly at theta is supported (fail only when below theta)."""

    class AtTheta:
        def score(self, document, claims):
            return [verifier_cfg["verifier"]["model_check"]["theta"]] * len(claims)

    result = checker(verifier_cfg, ctx, AtTheta()).check(letter("Your income was a factor."), w)
    assert result.passed


def test_missing_nli_extra_stops_instead_of_skipping(verifier_cfg, ctx):
    """DEC-09: without MiniCheck an evaluation run raises; it never silently skips."""
    try:
        import minicheck  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="nli extra"):
            make_model_checker(verifier_cfg, ctx.cues, ctx.tax)
    else:
        pytest.skip("the nli extra is installed here")


def test_service_import_graph_never_reaches_the_model_check():
    """DEC-09 = C: importing every service module, and the verify/pipeline modules the
    service will call, loads neither model_check nor torch, transformers or MiniCheck.
    A fresh interpreter, so modules imported by other tests cannot hide an import."""
    service_modules = [
        "verireason.service." + p.stem
        for p in sorted((REPO_ROOT / "verireason" / "service").glob("*.py"))
        if p.stem != "__init__"
    ]
    modules = service_modules + ["verireason.verifier.verify", "verireason.writer.pipeline"]
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
        f"loaded = [m for m in {FORBIDDEN!r} if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True
    )
    assert out.stdout.strip() == ""


def test_service_sources_do_not_name_the_model_check():
    """A static check too: no file under verireason/service/ mentions the module."""
    for path in (REPO_ROOT / "verireason" / "service").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        for name in ("model_check", "torch", "transformers", "minicheck"):
            assert f"import {name}" not in source and f"{name} import" not in source, path


@pytest.mark.nli
def test_minicheck_flags_a_clearly_unsupported_sentence(verifier_cfg, ctx, w):
    """Real MiniCheck (Colab, nli extra): "This proves you will default." is unsupported."""
    pytest.importorskip("minicheck")
    real = make_model_checker(verifier_cfg, ctx.cues, ctx.tax)
    text = "Your income and its source was a main factor. This proves you will default."
    result = real.check(letter(text), w)
    assert "This proves you will default." in result.unsupported_sentences
    assert not result.passed
