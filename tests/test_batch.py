"""Tests for verireason.writer.batch (BUILD_PLAN Tasks 5.3, 5.4, 5.5; CR-02).

A fake client stands in for the API: it counts calls, so "an interrupted rerun does
not re-call the API" is checked by counting, not assumed.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from verireason.reasons import engine
from verireason.service.schemas import Letter, Provenance, Reasons, StatedReason
from verireason.writer import batch
from verireason.writer.batch import (
    daily_budget_reached,
    generate_batch,
    load_cache,
    load_letter_refs,
    make_letter_refs,
    make_partitions,
    write_stats,
    writer_stats,
)
from verireason.writer.llm_client import LLMResult

N_APPLICANTS = 30


class FakeClient:
    """Returns a fixed letter (or a fixed error) and counts generate() calls.

    It keeps what it was sent (the user message, the cached_tokens_in hint), so the
    tests can check what would have reached a provider.
    """

    def __init__(
        self,
        error: str | None = None,
        tokens: int = 100,
        fail_after: int | None = None,
        estimated: bool = False,
        truncated_calls: int = 0,
    ):
        self.calls = 0
        self.error = error
        self.tokens = tokens
        self.fail_after = fail_after
        self.estimated = estimated
        self.truncated_calls = truncated_calls
        self.sent: list[dict] = []  # the WriterInput JSON of every call
        self.cached_hints: list[int | None] = []

    def generate(self, messages, cached_tokens_in=None):
        if self.fail_after is not None and self.calls == self.fail_after:
            raise KeyboardInterrupt  # the user pressed Ctrl+C mid-run
        self.calls += 1
        self.sent.append(json.loads(messages[1]["content"]))
        self.cached_hints.append(cached_tokens_in)
        letter = None
        if self.error is None:
            letter = Letter(letter_text="Dear Applicant", families_cited=["x"], language="en")
        return LLMResult(
            raw_text="{}",
            letter=letter,
            model_id="fake-model",
            tokens_in=self.tokens // 2,
            tokens_out=self.tokens - self.tokens // 2,
            latency_ms=10.0 * self.calls,
            n_calls=1,
            finish_reason="stop",
            error=self.error,
            tokens_estimated=self.estimated,
            n_truncated_calls=self.truncated_calls,
        )


def reasons_record(applicant_id: str) -> Reasons:
    stated = StatedReason(
        reason_id="repayment_history",
        level="specific",
        source_family="repayment_history",
        ref_rank=1,
        family_shap=0.4,
        stability=1.0,
        group_stability=None,
        label_en="your record of repaying past loans on time",
        allowed_tips=["Paying every instalment on time builds a record."],
        aliases=["repayment"],
    )
    provenance = Provenance(
        model_version="ref-v1-abc1234",
        model_sha256="0" * 64,
        rashomon_set_version="rashomon-v1-abc1234",
        n_models=40,
        tau=0.8,
        top_k=3,
        taxonomy_version="tax-1.0",
        taxonomy_sha256="1" * 64,
        feature_schema_version="2",
        shap_sha256="2" * 64,
        engine_version="0.1.0",
        created_at="2026-12-07T10:00:00+00:00",
    )
    return Reasons(
        schema_version="1.0",
        request_ref=applicant_id,
        applicant_id=applicant_id,
        decision="reject",
        pd=0.4,
        threshold=0.1,
        stated=[stated],
        dropped_unstable=[],
        letter_numbers_allowed=[applicant_id],
        provenance=provenance,
    )


@pytest.fixture
def cfg(mini_cfg) -> dict:
    """The real config with tmp paths, a 5-applicant dev partition and no daily limits."""
    mini_cfg["eval"]["dev_partition_size"] = 5
    for writer in ("gemini", "groq"):
        mini_cfg["writer"]["providers"][writer].update({"rpd": None, "tpd": None})
    return mini_cfg


@pytest.fixture
def reasons_path(tmp_path) -> Path:
    folder = tmp_path / "artifacts" / "reasons" / "reasons-gated-v1-abc1234"
    folder.mkdir(parents=True)
    path = folder / "reasons.jsonl"
    lines = [reasons_record(str(100000 + i)).model_dump_json() for i in range(N_APPLICANTS)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def applicant_ids(path: Path) -> list[str]:
    return [row["applicant_id"] for row in load_cache(path)]


def test_partitions_are_deterministic_disjoint_and_order_free():
    ids = [str(i) for i in range(1000, 1300)]
    first = make_partitions(ids, n_dev=100, seed=7)
    again = make_partitions(list(reversed(ids)), n_dev=100, seed=7)
    assert first.equals(again)
    dev = set(first.loc[first["partition"] == "dev", "applicant_id"])
    eval_ = set(first.loc[first["partition"] == "eval", "applicant_id"])
    assert len(dev) == 100
    assert dev.isdisjoint(eval_)
    assert dev | eval_ == set(ids)
    other_seed = make_partitions(ids, n_dev=100, seed=8)
    assert not other_seed["applicant_id"].equals(first["applicant_id"])


def test_both_writers_get_the_same_applicants(cfg, reasons_path):
    gemini = generate_batch(reasons_path, "gemini", 8, cfg, FakeClient())
    groq = generate_batch(reasons_path, "groq", 8, cfg, FakeClient())
    assert applicant_ids(gemini) == applicant_ids(groq)
    assert len(applicant_ids(gemini)) == 8


def test_a_bigger_n_extends_the_run_in_the_same_order(cfg, reasons_path):
    generate_batch(reasons_path, "groq", 4, cfg, FakeClient())
    client = FakeClient()
    path = generate_batch(reasons_path, "groq", 10, cfg, client)
    assert client.calls == 6
    gemini_path = generate_batch(reasons_path, "gemini", 10, cfg, FakeClient())
    assert applicant_ids(path) == applicant_ids(gemini_path)


def test_interrupted_rerun_does_not_duplicate_or_recall(cfg, reasons_path):
    with pytest.raises(KeyboardInterrupt):
        generate_batch(reasons_path, "groq", 10, cfg, FakeClient(fail_after=4))
    client = FakeClient()
    path = generate_batch(reasons_path, "groq", 10, cfg, client)
    ids = applicant_ids(path)
    assert client.calls == 6  # only the 6 letters not yet written
    assert len(ids) == 10
    assert len(set(ids)) == 10
    again = FakeClient()
    generate_batch(reasons_path, "groq", 10, cfg, again)
    assert again.calls == 0


def test_half_written_last_line_is_dropped_and_retried(cfg, reasons_path):
    path = generate_batch(reasons_path, "groq", 3, cfg, FakeClient())
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"applicant_id": "half')  # a crash in the middle of a write
    client = FakeClient()
    generate_batch(reasons_path, "groq", 4, cfg, client)
    assert client.calls == 1
    assert len(applicant_ids(path)) == 4


def test_rate_limited_letter_is_not_cached(cfg, reasons_path):
    path = generate_batch(reasons_path, "groq", 5, cfg, FakeClient(error="rate_limited"))
    assert load_cache(path) == []
    client = FakeClient()
    generate_batch(reasons_path, "groq", 5, cfg, client)
    assert client.calls == 5


def test_persistent_server_error_stops_cleanly_and_resumes(cfg, reasons_path, capsys):
    """A 503 that outlasts every backoff: no traceback, cache intact, rerun resumes."""
    path = generate_batch(reasons_path, "groq", 2, cfg, FakeClient())
    failing = FakeClient(error="server_error")
    generate_batch(reasons_path, "groq", 5, cfg, failing)  # must not raise
    assert failing.calls == 1  # stopped at the first failing letter
    assert "stopped cleanly with 2 letters cached" in capsys.readouterr().out
    assert len(load_cache(path)) == 2
    client = FakeClient()
    generate_batch(reasons_path, "groq", 5, cfg, client)
    assert client.calls == 3


def test_malformed_letter_is_cached_as_a_measured_outcome(cfg, reasons_path):
    path = generate_batch(reasons_path, "groq", 2, cfg, FakeClient(error="malformed_output"))
    rows = load_cache(path)
    assert [row["error"] for row in rows] == ["malformed_output"] * 2
    assert all(row["letter"] is None for row in rows)


def test_rows_carry_model_prompt_tokens_and_partition(cfg, reasons_path):
    path = generate_batch(reasons_path, "groq", 7, cfg, FakeClient(tokens=90))
    rows = load_cache(path)
    assert rows[0]["model_id"] == "fake-model"
    groq = cfg["writer"]["providers"]["groq"]
    settings = dict(rows[0]["gen_settings"])
    assert len(settings.pop("system_prompt_sha256")) == 64
    assert settings == {
        "model": groq["model"],
        "temperature": cfg["writer"]["temperature"],
        "max_tokens": groq["max_tokens"],
        "reasoning_effort": groq["reasoning_effort"],
    }
    assert rows[0]["tokens_estimated"] is False
    assert rows[0]["prompt_version"] == "p1"
    assert rows[0]["tokens_in"] + rows[0]["tokens_out"] == 90
    assert [row["partition"] for row in rows] == ["dev"] * 5 + ["eval"] * 2
    assert path.parent.name == "p1-reasons-gated-v1-abc1234"


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("provider", "model", "openai/another-model"),
        ("provider", "max_tokens", 2400),
        ("provider", "reasoning_effort", "medium"),
        ("writer", "temperature", 0.7),
        # config values rendered into the system prompt (review R1-04)
        ("writer", "max_words", 120),
        ("letter", "grievance_contact", "the Complaints Desk"),
        ("letter", "lender_name", "Other Finance Ltd"),
    ],
)
def test_cache_with_other_gen_settings_is_refused(cfg, reasons_path, section, key, value):
    generate_batch(reasons_path, "groq", 2, cfg, FakeClient())
    if section == "provider":
        target = cfg["writer"]["providers"]["groq"]
    else:
        target = cfg[section]
    target[key] = value
    client = FakeClient()
    with pytest.raises(ValueError, match="one setting"):
        generate_batch(reasons_path, "groq", 4, cfg, client)
    assert client.calls == 0


# --- CR-02: synthetic letter refs ---------------------------------------------------------


def refs_path(reasons_path: Path) -> Path:
    return reasons_path.parents[2] / "letters" / "letter_refs.parquet"


def test_provider_sees_the_stored_ref_never_the_applicant_id(cfg, reasons_path):
    client = FakeClient()
    path = generate_batch(reasons_path, "groq", 6, cfg, client)
    refs = load_letter_refs(refs_path(reasons_path), [])
    for sent, row in zip(client.sent, load_cache(path), strict=True):
        assert sent["application_ref"] == refs[row["applicant_id"]] == row["letter_ref"]
        assert sent["numbers_allowed"] == [row["letter_ref"]]
        assert row["applicant_id"] not in json.dumps(sent)


def test_both_writers_get_the_same_ref_per_applicant(cfg, reasons_path):
    groq = load_cache(generate_batch(reasons_path, "groq", 5, cfg, FakeClient()))
    gemini = load_cache(generate_batch(reasons_path, "gemini", 5, cfg, FakeClient()))
    assert [row["letter_ref"] for row in groq] == [row["letter_ref"] for row in gemini]


def test_a_retried_applicant_reuses_its_ref(cfg, reasons_path):
    first = FakeClient(error="rate_limited")
    generate_batch(reasons_path, "groq", 1, cfg, first)  # not cached
    second = FakeClient()
    generate_batch(reasons_path, "groq", 1, cfg, second)
    assert first.sent[0]["application_ref"] == second.sent[0]["application_ref"]


def test_letter_refs_created_twice_give_the_same_refs(tmp_path):
    path = tmp_path / "letter_refs.parquet"
    first = load_letter_refs(path, ["a", "b", "c"])
    second = load_letter_refs(path, ["a", "b", "c"])
    assert first == second
    assert all(len(ref) == 10 and ref.isdigit() for ref in first.values())


def test_letter_refs_extension_keeps_old_refs(tmp_path):
    path = tmp_path / "letter_refs.parquet"
    first = load_letter_refs(path, ["a", "b"])
    extended = load_letter_refs(path, ["a", "b", "c", "d"])
    assert {k: extended[k] for k in first} == first
    assert len(set(extended.values())) == 4
    assert len(pd.read_parquet(path)) == 4


def test_letter_refs_collision_is_redrawn(monkeypatch):
    draws = iter(["1000000001", "1000000001", "1000000002", "1000000003"])
    monkeypatch.setattr(batch, "new_letter_ref", lambda: next(draws))
    table = make_letter_refs(["a", "b", "c"])
    assert list(table["letter_ref"]) == ["1000000001", "1000000002", "1000000003"]


def test_cached_row_with_another_ref_is_refused(cfg, reasons_path):
    path = generate_batch(reasons_path, "groq", 3, cfg, FakeClient())
    rows = load_cache(path)
    rows[1]["letter_ref"] = "9999999999"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="not the stored one"):
        generate_batch(reasons_path, "groq", 4, cfg, FakeClient())


def test_runtime_guard_refuses_the_applicant_id(cfg, reasons_path, monkeypatch):
    """If to_writer_input ever sent request_ref again, no call may be made."""

    def leaky(r, cfg, letter_ref):
        return engine.to_writer_input(r, cfg, r.request_ref)

    monkeypatch.setattr(batch, "to_writer_input", leaky)
    client = FakeClient()
    with pytest.raises(RuntimeError, match="own id"):
        generate_batch(reasons_path, "groq", 2, cfg, client)
    assert client.calls == 0


def test_runtime_guard_refuses_the_id_in_numbers_allowed_only(cfg, reasons_path, monkeypatch):
    """Review R1-03: a leak through numbers_allowed alone must also be refused."""

    def leaky(r, cfg, letter_ref):
        w = engine.to_writer_input(r, cfg, letter_ref)
        return w.model_copy(update={"numbers_allowed": [letter_ref, r.request_ref]})

    monkeypatch.setattr(batch, "to_writer_input", leaky)
    client = FakeClient()
    with pytest.raises(RuntimeError, match="own id"):
        generate_batch(reasons_path, "groq", 2, cfg, client)
    assert client.calls == 0


def test_existing_table_is_never_overwritten_even_if_exists_lies(tmp_path, monkeypatch):
    """Review R1-03: exclusive create ("xb") is what protects the table in a race."""
    path = tmp_path / "letter_refs.parquet"
    first = load_letter_refs(path, ["a", "b"])
    monkeypatch.setattr(Path, "exists", lambda self: False)  # the race: check said "absent"
    assert load_letter_refs(path, ["a", "b"]) == first


def test_extension_ref_that_collides_with_an_existing_ref_is_redrawn(tmp_path, monkeypatch):
    """Review R1-03: a new ref must differ from refs already in the table."""
    path = tmp_path / "letter_refs.parquet"
    first = load_letter_refs(path, ["a"])
    draws = iter([first["a"], "2000000002"])
    monkeypatch.setattr(batch, "new_letter_ref", lambda: next(draws))
    extended = load_letter_refs(path, ["a", "b"])
    assert extended == {"a": first["a"], "b": "2000000002"}


def test_a_recovered_truncation_still_counts_in_stats(cfg, reasons_path):
    """Review R1-01: a letter whose first call was cut but whose retry worked."""
    generate_batch(reasons_path, "groq", 2, cfg, FakeClient(truncated_calls=1))
    stats = json.loads(write_stats(cfg).read_text(encoding="utf-8"))["groq"]
    assert stats["n_letters"] == 2
    assert stats["n_truncated"] == 2
    assert stats["n_truncated_calls_total"] == 2


def test_last_cached_tokens_in_is_passed_for_estimates(cfg, reasons_path):
    generate_batch(reasons_path, "groq", 2, cfg, FakeClient(tokens=90))  # tokens_in 45
    client = FakeClient()
    generate_batch(reasons_path, "groq", 3, cfg, client)
    assert client.cached_hints == [45]


def test_estimated_tokens_count_in_the_daily_stop(cfg, reasons_path):
    """Rows charged an estimate for a Groq 400 (CR-02) use the daily token budget too."""
    cfg["writer"]["providers"]["groq"]["tpd"] = 5000
    client = FakeClient(error="malformed_output", tokens=2400, estimated=True)
    path = generate_batch(reasons_path, "groq", 10, cfg, client)
    assert client.calls == 2  # 4,800 charged; a third (~2,400) would pass 5,000
    assert all(row["tokens_estimated"] for row in load_cache(path))


def test_daily_token_budget_pauses_and_resumes_next_day(cfg, reasons_path):
    cfg["writer"]["providers"]["groq"]["tpd"] = 250
    client = FakeClient(tokens=100)
    path = generate_batch(reasons_path, "groq", 10, cfg, client)
    assert client.calls == 2  # 200 used; a third letter (~100) would pass 250

    # Same day: the rerun pauses again without calling the API.
    same_day = FakeClient(tokens=100)
    generate_batch(reasons_path, "groq", 10, cfg, same_day)
    assert same_day.calls == 0

    # Next day: move the cached rows to yesterday; the run resumes from the cache.
    yesterday = (datetime.now(UTC) - timedelta(days=1)).isoformat(timespec="seconds")
    rows = load_cache(path)
    for row in rows:
        row["created_at"] = yesterday
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    next_day = FakeClient(tokens=100)
    generate_batch(reasons_path, "groq", 10, cfg, next_day)
    assert next_day.calls == 2
    assert len(applicant_ids(path)) == 4


def test_daily_request_budget():
    today = datetime.now(UTC)
    row = {"created_at": today.isoformat(), "n_calls": 3, "tokens_in": 1, "tokens_out": 1}
    provider = {"rpd": 4, "tpd": None}
    assert not daily_budget_reached([], provider, today.date())
    assert not daily_budget_reached([row], provider, today.date())
    two_rows = [row, {**row, "n_calls": 1}]
    assert daily_budget_reached(two_rows, provider, today.date())


def test_writer_stats_on_known_rows():
    rows = []
    for i, (error, calls) in enumerate([(None, 1), (None, 2), ("malformed_output", 2), (None, 1)]):
        rows.append(
            {
                "partition": "dev" if i < 2 else "eval",
                "error": error,
                "n_calls": calls,
                "tokens_in": 100,
                "tokens_out": 50,
                "latency_ms": [100.0, 200.0, 300.0, 400.0][i],
                "finish_reason": "stop",
                "created_at": f"2026-12-0{7 + i // 2}T10:00:00+00:00",
                "gen_settings": {"model": "m"},
                "tokens_estimated": i == 2,
                "n_truncated_calls": {1: 1, 2: 2}.get(i, 0),  # row 2: both calls cut
                "model_id": "m",
                "prompt_version": "p1",
            }
        )
    pricing = {"price_in_usd_per_1m": 1.0, "price_out_usd_per_1m": 2.0, "usd_inr": 80.0}
    stats = writer_stats(rows, pricing)
    assert stats["n_rows"] == 4
    assert stats["n_letters"] == 3
    assert stats["malformed_rate"] == 0.25
    assert stats["retry_rate"] == 0.5  # 6 calls for 4 rows
    assert stats["tokens_per_row_mean"] == 150
    assert stats["latency_ms_p50"] == 250.0
    assert stats["wall_clock_days"] == 2
    assert stats["n_rows_tokens_estimated"] == 1
    assert stats["n_truncated"] == 2  # row 1 finished "stop" but had a cut call
    assert stats["n_truncated_calls_total"] == 3  # calls, not rows (review R2-01)
    # (100 * 1 + 50 * 2) / 1e6 USD per letter -> x1000 letters x 80 INR = 16 INR
    assert stats["cost_list_price_inr_per_1000"] == pytest.approx(16.0)
    assert stats["cost_actual_inr"] == 0.0
    assert writer_stats(rows, None)["cost_list_price_inr_per_1000"] is None


def test_write_stats_reads_each_writers_current_cache(cfg, reasons_path):
    generate_batch(reasons_path, "groq", 3, cfg, FakeClient())
    out = write_stats(cfg)
    stats = json.loads(out.read_text(encoding="utf-8"))
    assert list(stats) == ["groq"]
    assert stats["groq"]["n_rows"] == 3
    assert stats["groq"]["cost_list_price_inr_per_1000"] is None  # pricing PENDING
