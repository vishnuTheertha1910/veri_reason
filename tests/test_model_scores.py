"""Tests for verireason.eval.model_scores: Colab scores saved once, looked up locally."""

import copy

import pandas as pd
import pytest
from fixtures.eval_world import make_world

from verireason.eval.model_scores import (
    SCORE_SETS,
    PrecomputedScorer,
    RecordingScorer,
    check_coverage,
    doc_key,
    offline_checker,
    save_scores,
    scores_path,
)
from verireason.verifier.rules import load_rule_context


class CountingScorer:
    """A fake MiniCheck: probability = len(claim) / 100, and it counts the pairs asked."""

    def __init__(self):
        self.calls = 0

    def score(self, document, claims):
        self.calls += len(claims)
        return [len(claim) / 100 for claim in claims]


def test_recording_scores_each_pair_once_and_round_trips():
    inner = CountingScorer()
    recorder = RecordingScorer(inner)
    assert recorder.score("doc A", ["one claim.", "two."]) == [0.1, 0.04]
    assert recorder.score("doc A", ["two.", "three!"]) == [0.04, 0.06]
    assert recorder.score("doc B", ["two."]) == [0.04]  # another document is a new pair
    assert inner.calls == 4
    lookup = PrecomputedScorer(recorder.table())
    assert lookup.score("doc A", ["three!", "one claim."]) == [0.06, 0.1]


def test_precomputed_raises_on_a_pair_it_never_saw():
    """DEC-09: a missing score stops the evaluation, it is never skipped."""
    recorder = RecordingScorer(CountingScorer())
    recorder.score("doc A", ["known."])
    lookup = PrecomputedScorer(recorder.table())
    with pytest.raises(KeyError, match="rerun notebooks/07_eval.ipynb"):
        lookup.score("doc A", ["unknown."])
    with pytest.raises(KeyError):
        lookup.score("doc B", ["known."])


def test_check_coverage_reports_missing_pairs(verifier_cfg, tmp_path):
    """R1-03: drop one scored pair; --check must count the letter as missing."""
    cfg = make_world(verifier_cfg, tmp_path)
    assert check_coverage(cfg)["complete"] is True
    table = pd.read_parquet(scores_path(cfg))
    save_scores(cfg, table.iloc[1:], {"note": "one pair removed"})
    report = check_coverage(cfg)
    assert report["complete"] is False
    assert sum(report[name]["n_missing"] for name in SCORE_SETS) >= 1


def test_scores_are_refused_if_they_do_not_match_their_manifest(verifier_cfg, tmp_path):
    """R1-04: a swapped file or another MiniCheck checkpoint is refused locally."""
    cfg = make_world(verifier_cfg, tmp_path)
    ctx = load_rule_context(cfg)
    offline_checker(cfg, ctx)  # the fixture's own manifest matches
    table = pd.read_parquet(scores_path(cfg))
    table.iloc[1:].to_parquet(scores_path(cfg), index=False)  # file changed, manifest not
    with pytest.raises(ValueError, match="not the file its manifest"):
        offline_checker(cfg, ctx)
    other = copy.deepcopy(cfg)
    other["verifier"]["model_check"]["minicheck_model_name"] = "roberta-large"
    save_scores(other, table, {"note": "another checkpoint"})
    with pytest.raises(ValueError, match="roberta-large"):
        offline_checker(cfg, ctx)


def test_the_table_stores_a_hash_not_the_document():
    recorder = RecordingScorer(CountingScorer())
    recorder.score("Reference 1234567890.", ["x."])
    table = recorder.table()
    assert list(table["doc_sha256"]) == [doc_key("Reference 1234567890.")]
    assert "1234567890" not in table.to_csv()
