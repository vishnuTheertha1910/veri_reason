"""Tests for verireason.eval.stats.wilson and verireason.eval.verifier_eval (Task 7.3)."""

import json
from pathlib import Path

import pandas as pd
import pytest
from fixtures.eval_world import frozen_world

from verireason.eval import adjudicate, verifier_eval
from verireason.eval.stats import rate, wilson
from verireason.eval.verifier_eval import (
    CAVEAT,
    natural_fail,
    recall_by_type,
    select_test_set,
)
from verireason.verifier.inject import committed_sha


def test_wilson_matches_published_values():
    """Hand values: 5/10 -> (0.2366, 0.7634); 0/10 upper = z^2 / (n + z^2) = 0.2775."""
    low, high = wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    low, high = wilson(0, 10)
    assert low == pytest.approx(0.0, abs=1e-12)
    assert high == pytest.approx(1.959964**2 / (10 + 1.959964**2), abs=1e-6)


def test_wilson_is_not_degenerate_at_the_edges_and_stays_in_0_1():
    low, high = wilson(50, 50)
    assert high == 1.0 and 0.9 < low < 1.0
    low, high = wilson(5, 75)  # ARCHITECTURE §7.3 example: roughly 3%-15%
    assert 0.02 < low < 0.035 and 0.14 < high < 0.15


def test_wilson_level_widens_the_interval():
    narrow = wilson(10, 40, level=0.8)
    wide = wilson(10, 40, level=0.99)
    assert wide[0] < narrow[0] and wide[1] > narrow[1]


def test_wilson_without_data_is_none_and_bad_counts_raise():
    assert wilson(0, 0) == (None, None)
    assert rate(0, 0) is None
    with pytest.raises(ValueError):
        wilson(3, 2)


# --- recall_by_type -----------------------------------------------------------------------


def toy_injected() -> tuple[pd.DataFrame, pd.DataFrame]:
    """4 protected_mention letters (expected: R3) and 2 hedging letters (expected: MiniCheck).

    p0: caught by R3 (expected)          p1: caught only by R2 (an unrelated rule)
    p2: caught by MiniCheck only         p3: missed
    h0: caught by MiniCheck (expected)   h1: caught by R4 (not expected for hedging)
    """
    injected = pd.DataFrame(
        {
            "injected_id": ["p0", "p1", "p2", "p3", "h0", "h1"],
            "split": "test",
            "writer": ["groq", "groq", "gemini", "gemini", "groq", "groq"],
            "error_type": ["protected_mention"] * 4 + ["hedging"] * 2,
            "expected_checks": [["protected_mention"]] * 4 + [["model_check"]] * 2,
        }
    )
    verdicts = pd.DataFrame(
        {
            "injected_id": ["p0", "p1", "p2", "p3", "h0", "h1"],
            "failed_checks": [
                ["protected_mention"],
                ["invented_family"],
                ["model_check"],
                [],
                ["model_check"],
                ["direction_reversal"],
            ],
            "model_check_skipped": False,
        }
    )
    return verdicts, injected


def cell(table, error_type, component, criterion, writer="all"):
    row = table[
        (table["error_type"] == error_type)
        & (table["component"] == component)
        & (table["criterion"] == criterion)
        & (table["writer"] == writer)
    ]
    assert len(row) == 1
    return row.iloc[0]


def test_recall_any_versus_expected_per_component():
    verdicts, injected = toy_injected()
    table = recall_by_type(verdicts, injected, 0.95)
    expect = {
        ("protected_mention", "rules", "any"): 2,  # p0, p1
        ("protected_mention", "rules", "expected"): 1,  # p0 only
        ("protected_mention", "model", "any"): 1,  # p2
        ("protected_mention", "model", "expected"): 0,  # MiniCheck not expected for R3 type
        ("protected_mention", "combined", "any"): 3,
        ("protected_mention", "combined", "expected"): 1,
        ("hedging", "rules", "any"): 1,  # h1 by R4
        ("hedging", "rules", "expected"): 0,
        ("hedging", "model", "expected"): 1,  # h0
        ("hedging", "combined", "any"): 2,
        ("hedging", "combined", "expected"): 1,
    }
    for (error_type, component, criterion), k in expect.items():
        row = cell(table, error_type, component, criterion)
        assert row["k"] == k, (error_type, component, criterion)
        assert row["recall"] == pytest.approx(k / row["n"])


def test_recall_per_writer_labels_ci_and_caveat():
    verdicts, injected = toy_injected()
    table = recall_by_type(verdicts, injected, 0.95)
    groq = cell(table, "protected_mention", "rules", "any", writer="groq")
    gemini = cell(table, "protected_mention", "rules", "any", writer="gemini")
    assert (groq["k"], groq["n"], gemini["k"], gemini["n"]) == (2, 2, 0, 2)
    assert (groq["ci_low"], groq["ci_high"]) == wilson(2, 2, 0.95)
    assert set(table.loc[table["component"] == "rules", "label"]) == {
        "deployed service (rules only)"
    }
    assert set(table.loc[table["component"] != "rules", "label"]) == {"offline only (DEC-09)"}
    assert (table["caveat"] == CAVEAT).all()
    assert CAVEAT == "template errors written by the rule author; likely upper bound"


def test_recall_refuses_a_verdict_without_the_model_check():
    verdicts, injected = toy_injected()
    verdicts.loc[0, "model_check_skipped"] = True
    with pytest.raises(ValueError, match="skipped the model check"):
        recall_by_type(verdicts, injected, 0.95)


def test_recall_refuses_an_injected_letter_without_a_verdict():
    verdicts, injected = toy_injected()
    with pytest.raises(ValueError, match="no verdict"):
        recall_by_type(verdicts.iloc[1:], injected, 0.95)


# --- natural_fail and the test-set selection ----------------------------------------------


def test_natural_fail_rates():
    verdicts = pd.DataFrame(
        {
            "writer": ["groq"] * 4 + ["gemini"],
            "failed_checks": [
                [],
                ["model_check"],
                ["protected_mention", "model_check"],
                ["unsupported_number"],
                [],
            ],
        }
    )
    table = natural_fail(verdicts, 0.95).set_index(["writer", "metric"])
    assert table.loc[("groq", "any_check"), "k"] == 3
    assert table.loc[("groq", "service_fallback"), "k"] == 2  # rules only
    assert table.loc[("groq", "model_check_only"), "k"] == 1
    assert table.loc[("groq", "check:protected_mention"), "k"] == 1
    assert table.loc[("groq", "check:model_check"), "k"] == 2
    assert table.loc[("groq", "check:missing_reason"), "k"] == 0  # every rule has a row
    assert table.loc[("groq", "any_check"), "rate"] == 0.75
    assert table.loc[("gemini", "any_check"), "n"] == 1


def test_select_test_set_keeps_passing_sources_in_seeded_order_up_to_n():
    candidates = pd.DataFrame(
        {
            "injected_id": [f"test-hedging-{i:03d}" for i in range(5)]
            + [f"test-sign_flip-{i:03d}" for i in range(2)],
            "error_type": ["hedging"] * 5 + ["sign_flip"] * 2,
            "source_letter_id": ["s0", "s1", "s2", "s3", "s4", "s1", "s2"],
        }
    )
    kept = select_test_set(candidates, passed_source_ids={"s0", "s2", "s3", "s4"}, n_per_type=2)
    assert list(kept["injected_id"]) == [
        "test-hedging-000",
        "test-hedging-002",
        "test-sign_flip-001",
    ]  # s1 failed the frozen verifier; sign_flip has a shortfall of 1


def test_committed_sha_refuses_a_file_git_does_not_hold(tmp_path):
    loose = tmp_path / "injection_test.yaml"
    loose.write_text("version: x\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="commit"):
        committed_sha(loose)


# --- end to end on the mini world ---------------------------------------------------------


def test_run_end_to_end_on_the_mini_world(verifier_cfg, tmp_path, monkeypatch):
    cfg = frozen_world(verifier_cfg, tmp_path)
    monkeypatch.setattr(verifier_eval, "committed_sha", lambda path: "f" * 40)
    summary = verifier_eval.run(cfg)
    assert summary["injection_test_yaml_commit"] == "f" * 40
    test = pd.read_parquet(
        Path(cfg["paths"]["artifact_dir"]) / "inject" / "inject-test-t" / "test.parquet"
    )
    passed = adjudicate.read_verdicts(cfg, "v1")
    passed = set(passed.loc[passed["passed"], "letter_id"])
    assert set(test["source_letter_id"]) <= passed  # only frozen-verifier passes
    recall = pd.read_csv(Path(cfg["paths"]["results_dir"]) / "eval" / "recall_by_type.csv")
    assert set(recall["split"]) == {"dev", "test"}
    assert set(recall["verifier_version"]) == {"v1"}
    fail = pd.read_csv(Path(cfg["paths"]["results_dir"]) / "eval" / "natural_fail.csv")
    groq_any = fail[(fail["writer"] == "groq") & (fail["metric"] == "any_check")].iloc[0]
    assert (groq_any["k"], groq_any["n"]) == (6, 12)
    saved = json.loads(
        (Path(cfg["paths"]["results_dir"]) / "eval" / "verifier_eval.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(saved["test_shortfall_by_type"]) == set(saved["test_n_by_type"])


def test_run_refuses_a_config_theta_that_differs_from_the_frozen_one(
    verifier_cfg, tmp_path, monkeypatch
):
    """R1-03: offline_checker reads theta from the config, so a config edited after the
    freeze must stop the recall run, not silently change it."""
    cfg = frozen_world(verifier_cfg, tmp_path)
    monkeypatch.setattr(verifier_eval, "committed_sha", lambda path: "f" * 40)
    cfg["verifier"]["model_check"]["theta"] = 0.95
    with pytest.raises(ValueError, match="differs from the frozen"):
        verifier_eval.run(cfg)


def test_run_refuses_a_dev_sheet_edited_after_the_freeze(verifier_cfg, tmp_path, monkeypatch):
    """R1-05: dev recall must use the very sheet theta was tuned on."""
    cfg = frozen_world(verifier_cfg, tmp_path)
    monkeypatch.setattr(verifier_eval, "committed_sha", lambda path: "f" * 40)
    sheet = adjudicate.dev_adjudication_path(cfg)
    sheet.write_text(sheet.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after theta was frozen"):
        verifier_eval.run(cfg)


def test_run_refuses_uncommitted_test_templates(verifier_cfg, tmp_path):
    cfg = frozen_world(verifier_cfg, tmp_path)
    loose = tmp_path / "injection_test.yaml"
    loose.write_text("version: x\n", encoding="utf-8")
    cfg["inject"]["test_templates_path"] = str(loose)
    with pytest.raises(RuntimeError, match="commit"):
        verifier_eval.run(cfg)
