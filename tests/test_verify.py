"""Tests for verireason.verifier.verify (BUILD_PLAN Task 6.5).

verify() itself, the read-only cache reader, the CR-02 stored-ref case (a cached LLM
letter verified with the w built from its own stored letter_ref passes R5), and the
template invariant on a mini artefact set.
"""

import copy
import json
from pathlib import Path

import pytest
from fixtures.letters import cache_row, make_reasons, write_artifacts

from verireason.reasons.engine import to_writer_input
from verireason.service.schemas import Letter, ModelCheckResult
from verireason.verifier.rules import load_rule_context
from verireason.verifier.verify import (
    natural_letters_with_inputs,
    read_jsonl_rows,
    template_invariant,
    verify,
    verify_natural,
)

INCOME = ("income_level", "specific", "your income and its source", [])
ASSETS_TIP = (
    "Listing all the assets you own in your application gives a complete picture of your finances."
)
ASSETS = ("assets", "specific", "the assets you own, such as a car or property", [ASSETS_TIP])
CREDIT = ("credit_history", "coarse", "your credit history", [])


@pytest.fixture(scope="module")
def ctx(verifier_cfg):
    return load_rule_context(verifier_cfg)


@pytest.fixture
def cfg(verifier_cfg, tmp_path):
    cfg = copy.deepcopy(verifier_cfg)
    cfg["paths"] = {
        "data_dir": str(tmp_path / "data"),
        "artifact_dir": str(tmp_path / "artifacts"),
        "results_dir": str(tmp_path / "results"),
    }
    return cfg


def good_text(ref: str, grievance: str) -> str:
    return (
        f"Dear Applicant,\n\nYour application, reference {ref}, was declined. The main "
        "factors were:\n1. Your income and its source.\n2. The assets you own, such as a car "
        f"or property.\n\n{ASSETS_TIP}\n\nPlease contact {grievance}."
    )


class FakeChecker:
    def __init__(self, passed: bool) -> None:
        self.passed = passed

    def check(self, letter, w):
        return ModelCheckResult(
            checker="fake",
            passed=self.passed,
            min_support_prob=0.9 if self.passed else 0.1,
            unsupported_sentences=[] if self.passed else ["x"],
            latency_ms=1.0,
        )


def test_verify_rules_only_pass(cfg, ctx):
    r = make_reasons("app-1", [INCOME, ASSETS])
    w = to_writer_input(r, cfg, "5555555555")
    letter = Letter(
        letter_text=good_text("5555555555", w.grievance_contact),
        families_cited=["income_level", "assets"],
        language="en",
    )
    verdict = verify(letter, w, ctx, "v-test")
    assert verdict.passed, verdict.failed_checks
    assert len(verdict.checks) == 8
    assert verdict.model_check is None and verdict.model_check_skipped
    assert verdict.verifier_version == "v-test"


def test_verify_rule_failure_and_model_check_failure_are_both_listed(cfg, ctx):
    r = make_reasons("app-1", [INCOME, ASSETS])
    w = to_writer_input(r, cfg, "5555555555")
    letter = Letter(
        letter_text=good_text("5555555555", w.grievance_contact),
        families_cited=["income_level"],  # R7: assets is named but not cited
        language="en",
    )
    verdict = verify(letter, w, ctx, "v-test", FakeChecker(passed=False))
    assert not verdict.passed
    assert verdict.failed_checks == ["families_cited_mismatch", "model_check"]
    assert verdict.model_check_skipped is False


def test_verify_model_check_pass_keeps_letter_passing(cfg, ctx):
    r = make_reasons("app-1", [INCOME, ASSETS])
    w = to_writer_input(r, cfg, "5555555555")
    letter = Letter(
        letter_text=good_text("5555555555", w.grievance_contact),
        families_cited=["income_level", "assets"],
        language="en",
    )
    assert verify(letter, w, ctx, "v-test", FakeChecker(passed=True)).passed


def test_read_jsonl_rows_skips_a_half_written_row_without_writing(tmp_path):
    path = tmp_path / "letters.jsonl"
    data = '{"a": 1}\n{"a": 2}\n{"a": 3, "b'
    path.write_text(data, encoding="utf-8")
    assert read_jsonl_rows(path) == [{"a": 1}, {"a": 2}]
    assert path.read_text(encoding="utf-8") == data  # untouched


def test_cached_letter_verified_with_its_stored_ref_passes_r5(cfg, ctx):
    """CR-02: w is rebuilt with the stored letter_ref, so the letter's reference passes."""
    r = make_reasons("app-7", [INCOME, ASSETS])
    ref = "7777777777"
    w = to_writer_input(r, cfg, ref)
    row = cache_row(
        "groq", "app-7", ref, good_text(ref, w.grievance_contact), ["income_level", "assets"]
    )
    write_artifacts(cfg, [r], {"app-7": ref}, {"groq": [row]})
    [(_, letter, w_built)] = natural_letters_with_inputs(cfg)
    assert w_built.application_ref == ref and w_built.numbers_allowed == [ref]
    checks = {c.name: c for c in verify(letter, w_built, ctx, "v").checks}
    assert checks["unsupported_number"].passed
    # A fresh ref (the bug CR-02 forbids) would fail R5 on the same letter.
    w_fresh = to_writer_input(r, cfg, "1111111111")
    checks = {c.name: c for c in verify(letter, w_fresh, ctx, "v").checks}
    assert not checks["unsupported_number"].passed


def test_natural_letters_refuse_a_row_with_another_ref(cfg):
    r = make_reasons("app-7", [INCOME])
    row = cache_row("groq", "app-7", "9999999999", "text", ["income_level"])
    write_artifacts(cfg, [r], {"app-7": "7777777777"}, {"groq": [row]})
    with pytest.raises(ValueError, match="not the stored one"):
        natural_letters_with_inputs(cfg)


def test_template_invariant_zero_failures_on_mini_set(cfg, ctx):
    reasons = [
        make_reasons("app-1", [INCOME, ASSETS]),
        make_reasons("app-2", [CREDIT]),
        make_reasons("app-3", [("generic", "generic", ctx.tax.generic.label_en, [])]),
    ]
    refs = {"app-1": "1000000001", "app-2": "1000000002", "app-3": "1000000003"}
    write_artifacts(cfg, reasons, refs, {})
    summary = template_invariant(cfg, ctx)
    assert summary["n_applicants"] == 3 and summary["n_failed"] == 0
    saved = json.loads(
        (Path(cfg["paths"]["results_dir"]) / "eval" / "template_invariant.json").read_text()
    )
    assert saved["n_failed"] == 0
    # R1-06: the rule vocabulary is recorded with its version and hash
    assert saved["lexicons"]["protected_terms.yaml"]["version"] == "prot-2"
    assert saved["lexicons"]["verifier_cues.yaml"]["version"] == "cues-2"
    assert set(saved["lexicons"]) == {
        "taxonomy.yaml",
        "verifier_aliases.yaml",
        "protected_terms.yaml",
        "verifier_cues.yaml",
    }
    assert all(len(entry["sha256"]) == 64 for entry in saved["lexicons"].values())


def test_template_invariant_counts_a_failure(cfg, ctx):
    """A label the rules cannot match (no alias) must show up as a failure, not pass."""
    reasons = [make_reasons("app-1", [("income_level", "specific", "money matters", [])])]
    write_artifacts(cfg, reasons, {"app-1": "1000000001"}, {})
    summary = template_invariant(cfg, ctx)
    assert summary["n_failed"] == 1
    assert summary["failed_by_rule"]["missing_reason"] == 1


def test_verify_natural_writes_provisional_verdicts(cfg, ctx):
    r = make_reasons("app-7", [INCOME, ASSETS])
    ref = "7777777777"
    w = to_writer_input(r, cfg, ref)
    good = cache_row(
        "groq", "app-7", ref, good_text(ref, w.grievance_contact), ["income_level", "assets"]
    )
    write_artifacts(cfg, [r], {"app-7": ref}, {"groq": [good]})
    summary = verify_natural(cfg, ctx, checker=None)
    assert summary["verifier_version"] == "v-prov"
    assert summary["by_writer"]["groq"] == {"n_letters": 1, "n_failed": 0, "failed_by_rule": {}}
    folder = Path(cfg["paths"]["artifact_dir"]) / "letters" / "groq"
    rows = read_jsonl_rows(next(folder.glob("*/verdicts-v-prov.jsonl")))
    assert rows[0]["verdict"]["model_check_skipped"] is True
    assert rows[0]["lexicons"] == ctx.lexicons and summary["lexicons"] == ctx.lexicons
