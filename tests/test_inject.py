"""Tests for verireason.verifier.inject (BUILD_PLAN Task 6.6, C17, §6.4).

Per type: the text changes and the span is where it should be; the omission types remove
exactly one stated reason, leave none of its aliases outside the tips, keep a separate tip
sentence and leave no "1. 2." residue (review R1-01, R1-03); secondary omission is None on
one-reason letters; every source of a dev set is in the dev partition. The sources are
realistic letters in both real shapes (one combined sentence, and a numbered list with a
tip), and each passes the verifier.
"""

import copy
import re

import numpy as np
import pandas as pd
import pytest
import yaml
from fixtures.letters import cache_row, make_reasons, write_artifacts

from verireason.reasons.engine import to_writer_input
from verireason.service.schemas import Letter
from verireason.verifier.inject import (
    ERROR_TYPES,
    OMISSION_TYPES,
    build_injected_set,
    dev_sources,
    inject,
    join_pieces,
    n_reasons_removed,
    split_pieces,
)
from verireason.verifier.rules import load_rule_context
from verireason.verifier.text import cut_tips, find_aliases, reason_aliases
from verireason.verifier.verify import verify

REF = "3216549870"
EMPLOY_TIP = (
    "Providing complete and up-to-date employment details helps the assessment of your employment."
)
EMPLOY = (
    "employment_stability",
    "specific",
    "your employment history and the type of work you do",
    [EMPLOY_TIP],
)
DEBT = (
    "existing_debt",
    "specific",
    "the credit and debt recorded in your name at the credit bureau",
    [],
)
BUREAU = (
    "credit_bureau_score",
    "specific",
    "information received from external credit information sources",
    [],
)
CITED = ["employment_stability", "existing_debt"]


@pytest.fixture(scope="module")
def ctx(verifier_cfg):
    return load_rule_context(verifier_cfg)


@pytest.fixture(scope="module")
def spec(verifier_cfg):
    with open(verifier_cfg["inject"]["dev_templates_path"], encoding="utf-8") as f:
        return yaml.safe_load(f)


def combined_letter(contact: str) -> str:
    """Gemini's shape: all reasons in one sentence, one paragraph."""
    return (
        f"Dear Applicant, Thank you for your application {REF}. We are unable to approve it. "
        "The main factors in our assessment were your employment history and the type of work "
        "you do and the credit and debt recorded in your name at the credit bureau. If you have "
        f"any concerns, please contact {contact}."
    )


def listed_letter(contact: str) -> str:
    """Groq's shape: a numbered list, one reason per line, then the tip on its own."""
    return (
        f"Dear Applicant,\n\nYour loan application (reference {REF}) has been declined. The "
        "decision was based on the following factors:\n\n1. Your employment history and the "
        "type of work you do.\n2. The credit and debt recorded in your name at the credit "
        f"bureau.\n\n{EMPLOY_TIP}\n\nIf you wish to discuss this decision, please contact "
        f"{contact}.\n\nSincerely,\nExample Finance Ltd"
    )


def make_letter(text: str, cited: list[str]) -> Letter:
    return Letter(letter_text=text, families_cited=cited, language="en")


@pytest.fixture(scope="module")
def sources(verifier_cfg, ctx):
    """[listed two-reason, combined two-reason, one-reason], all passing the verifier."""
    contact = verifier_cfg["letter"]["grievance_contact"]
    two = to_writer_input(make_reasons("a1", [EMPLOY, DEBT]), verifier_cfg, REF)
    one = to_writer_input(make_reasons("a2", [BUREAU]), verifier_cfg, REF)
    single_text = (
        f"Reference {REF}. The main factor was information received from external credit "
        f"information sources. Please contact {contact}."
    )
    out = [
        ("groq-p1-a1", "dev", make_letter(listed_letter(contact), CITED), two),
        ("gemini-p1-a1", "dev", make_letter(combined_letter(contact), CITED), two),
        ("gemini-p1-a2", "dev", make_letter(single_text, ["credit_bureau_score"]), one),
    ]
    for letter_id, _, letter, w in out:
        assert verify(letter, w, ctx, "v").passed, letter_id
    return out


def test_split_and_join_round_trip():
    text = "One.  Two!\n\n1. Three?\nFour"
    assert join_pieces(split_pieces(text)) == text


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_every_type_changes_text_and_records_its_span(error_type, sources, spec, ctx):
    # The combined source cannot give an omission (R1-03), so omissions use the list.
    usable = sources[:1] if error_type in OMISSION_TYPES else sources[:2]
    for letter_id, _, letter, w in usable:
        for seed in range(5):
            result = inject(letter, w, error_type, np.random.default_rng(seed), spec, ctx.tax)
            assert result is not None, (error_type, letter_id)
            text, span, template_id, mode = result
            assert text != letter.letter_text
            assert span
            if mode == "delete":
                assert template_id == "delete"
                assert span in letter.letter_text and span not in text
            else:
                assert span in text


@pytest.mark.parametrize("error_type", OMISSION_TYPES)
def test_omission_removes_exactly_one_reason_and_only_its_errors(error_type, sources, spec, ctx):
    """R1-03: one stated reason gone, nothing else broken: the only failing rules are the
    expected R1/R7 (no R5 from a dangling "1.")."""
    _, _, letter, w = sources[0]
    for seed in range(5):
        text, span, _, _ = inject(letter, w, error_type, np.random.default_rng(seed), spec, ctx.tax)
        assert n_reasons_removed(letter, text, w, ctx.tax) == 1
        removed = [r for r in w.reasons if find_aliases(span, reason_aliases(r.reason_id, ctx.tax))]
        assert len(removed) == 1
        assert not find_aliases(cut_tips(text, w), reason_aliases(removed[0].reason_id, ctx.tax))
        failed = set(verify(make_letter(text, letter.families_cited), w, ctx, "v").failed_checks)
        assert failed == {"missing_reason", "families_cited_mismatch"}


def test_omission_leaves_no_list_marker_residue(sources, spec, ctx):
    """R1-03: deleting item 1 of a numbered list leaves no "1. 2." and no lone marker."""
    _, _, letter, w = sources[0]
    text, _, _, _ = inject(letter, w, "omitted_top_reason", np.random.default_rng(0), spec, ctx.tax)
    assert not re.search(r"\d\.\s+\d\.", text)
    assert not re.search(r"(?m)^\s*\d{1,2}[.)]\s*$", text)
    assert "following factors:\n\n2. The credit and debt" in text


def test_omission_keeps_the_tip_of_the_removed_reason(sources, spec, ctx):
    """R1-01: the realistic failure "reason dropped, tip kept" is produced, and R1 sees it."""
    _, _, letter, w = sources[0]
    text, _, _, _ = inject(letter, w, "omitted_top_reason", np.random.default_rng(0), spec, ctx.tax)
    assert EMPLOY_TIP in text
    verdict = verify(make_letter(text, letter.families_cited), w, ctx, "v")
    detail = {c.name: c.detail for c in verdict.checks}
    assert detail["missing_reason"] == "top:employment_stability"


@pytest.mark.parametrize("error_type", OMISSION_TYPES)
def test_omission_is_none_when_the_sentence_names_another_reason(error_type, sources, spec, ctx):
    """R1-03: in "based on X and Y." deleting X would delete Y too, so no omission row."""
    _, _, letter, w = sources[1]
    for seed in range(5):
        assert inject(letter, w, error_type, np.random.default_rng(seed), spec, ctx.tax) is None


def test_secondary_omission_is_none_on_a_one_reason_letter(sources, spec, ctx):
    _, _, letter, w = sources[2]
    rng = np.random.default_rng(0)
    assert inject(letter, w, "omitted_secondary_reason", rng, spec, ctx.tax) is None


def test_sign_flip_inserts_instead_of_deleting_a_co_named_reason(sources, spec, ctx):
    """In the combined sentence, replacing it would also omit existing_debt."""
    _, _, letter, w = sources[1]
    text, span, _, mode = inject(letter, w, "sign_flip", np.random.default_rng(0), spec, ctx.tax)
    assert span == "Your employment history and the type of work you do worked in your favour."
    assert mode == "insert"
    assert find_aliases(text, reason_aliases("existing_debt", ctx.tax))


def test_sign_flip_replaces_the_top_sentence_when_it_names_only_the_top(sources, spec, ctx):
    _, _, letter, w = sources[0]  # numbered list: one reason per sentence
    text, span, _, mode = inject(letter, w, "sign_flip", np.random.default_rng(0), spec, ctx.tax)
    assert mode == "replace"
    assert "type of work you do." not in text.replace(span, "")
    assert text.index(span) < text.index("credit and debt")


def test_wrong_ref_keeps_length_and_differs(sources, spec, ctx):
    _, _, letter, w = sources[0]
    for seed in range(20):
        text, span, template_id, mode = inject(
            letter, w, "wrong_number", np.random.default_rng(seed), spec, ctx.tax
        )
        if template_id == "wn_ref":
            assert mode == "in_place"
            assert len(span) == len(REF) and span != REF and REF not in text
            return
    pytest.fail("wn_ref never drawn in 20 seeds")


def test_build_set_counts_types_and_is_deterministic(sources, spec, ctx):
    table = build_injected_set(sources, "dev", 1, seed=7, spec=spec, tax=ctx.tax)
    counts = table["error_type"].value_counts().to_dict()
    assert all(counts[t] == 1 for t in ERROR_TYPES)
    again = build_injected_set(sources, "dev", 1, seed=7, spec=spec, tax=ctx.tax)
    pd.testing.assert_frame_equal(table, again)
    assert set(table["source_letter_id"]) <= {s[0] for s in sources}
    assert table["injected_id"].is_unique
    assert set(table["mode"]) <= {"delete", "replace", "insert", "in_place"}


def test_build_set_omission_rows_remove_exactly_one_reason(sources, spec, ctx):
    """R1-03 on the built rows themselves: every omission row lost exactly one reason."""
    table = build_injected_set(sources, "dev", 3, seed=1, spec=spec, tax=ctx.tax)
    by_id = {letter_id: (letter, w) for letter_id, _, letter, w in sources}
    omissions = table[table["error_type"].isin(OMISSION_TYPES)]
    assert len(omissions) > 0
    for row in omissions.itertuples():
        letter, w = by_id[row.source_letter_id]
        assert n_reasons_removed(letter, row.letter_text, w, ctx.tax) == 1


def test_build_set_guard_refuses_a_two_reason_omission(sources, spec, ctx, monkeypatch):
    """R2-03: the build-time guard raises if an omission row removed two reasons, even if
    inject() itself were wrong (here forced to delete both reason lines)."""
    import verireason.verifier.inject as inject_module

    _, _, letter, w = sources[0]
    both_gone = letter.letter_text.replace(
        "Your employment history and the type of work you do.", ""
    ).replace("The credit and debt recorded in your name at the credit bureau.", "")

    def fake_inject(letter, w, error_type, rng, spec, tax):
        if error_type in OMISSION_TYPES:
            return both_gone, "x", "delete", "delete"
        return None

    monkeypatch.setattr(inject_module, "inject", fake_inject)
    with pytest.raises(AssertionError, match="exactly 1 reason"):
        build_injected_set(sources[:1], "dev", 1, seed=0, spec=spec, tax=ctx.tax)


def test_build_set_refuses_eval_sources_for_dev(sources, spec, ctx):
    bad = [(sources[0][0], "eval", sources[0][2], sources[0][3])]
    with pytest.raises(ValueError, match="dev-partition"):
        build_injected_set(bad, "dev", 1, seed=0, spec=spec, tax=ctx.tax)


def test_dev_sources_are_dev_partition_and_passing(verifier_cfg, tmp_path):
    """Real path: an eval letter and a failing dev letter are both excluded."""
    cfg = copy.deepcopy(verifier_cfg)
    cfg["paths"] = {
        "data_dir": str(tmp_path),
        "artifact_dir": str(tmp_path / "a"),
        "results_dir": str(tmp_path / "r"),
    }
    contact = cfg["letter"]["grievance_contact"]
    refs = {"a1": REF, "a2": "1111111111", "a3": "2222222222"}
    reasons = [make_reasons(a, [EMPLOY, DEBT]) for a in refs]
    rows = [
        cache_row("groq", "a1", REF, listed_letter(contact), CITED, "dev"),
        cache_row(
            "groq",
            "a2",
            "1111111111",
            listed_letter(contact).replace(REF, "1111111111"),
            CITED,
            "eval",
        ),
        cache_row("groq", "a3", "2222222222", "Your age was considered.", CITED, "dev"),
    ]
    artifact_dir = write_artifacts(cfg, reasons, refs, {"groq": rows})
    pd.DataFrame(
        {"applicant_id": ["a1", "a2", "a3"], "partition": ["dev", "eval", "dev"]}
    ).to_parquet(artifact_dir / "letters" / "partitions.parquet", index=False)
    found = dev_sources(cfg)
    assert [s[0] for s in found] == ["groq-p1-a1"]
    assert all(s[1] == "dev" for s in found)
