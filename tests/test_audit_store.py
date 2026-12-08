"""Tests for verireason.service.audit (BUILD_PLAN Task 8.1, ARCHITECTURE §8.3)."""

import sqlite3

import pytest

from verireason.service.audit import connect, get_record, init_db, insert_record, letter_ref_taken
from verireason.service.schemas import AuditRecord


def make_record(**overrides) -> AuditRecord:
    """A complete reject row; overrides change single fields."""
    values = {
        "letter_id": "lid-1",
        "created_at": "2026-12-08T10:00:00+00:00",
        "client_key_id": "abcd1234",
        "request_ref": "ref-1",
        "letter_ref": "1234567890",
        "applicant_id": None,
        "mode": "template",
        "n_null_fields": 2,
        "n_unseen_categories": 0,
        "decision": "reject",
        "pd": 0.31,
        "threshold": 0.12,
        "model_version": "ref-v1-test",
        "model_sha256": "a" * 64,
        "rashomon_set_version": "rashomon-v1-test",
        "taxonomy_version": "tax-1.0",
        "taxonomy_sha256": "b" * 64,
        "feature_schema_version": "2",
        "shap_sha256": "c" * 64,
        "tau": 0.8,
        "reasons_json": '{"stated": []}',
        "writer_model": None,
        "prompt_version": None,
        "llm_output_json": None,
        "verdict_json": None,
        "verifier_passed": False,
        "failed_checks": ["missing_reason", "wrong_number"],
        "path_used": "template",
        "fallback_reason": None,
        "final_letter": "Dear applicant, ...",
        "language": "en",
        "latency_ms_total": 12.5,
        "latency_ms_reasons": 10.0,
        "latency_ms_writer": None,
        "latency_ms_verifier": None,
        "tokens_in": None,
        "tokens_out": None,
        "cost_inr": None,
    }
    values.update(overrides)
    return AuditRecord(**values)


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / "audit" / "audit.db"
    init_db(path)
    connection = connect(path)
    yield connection
    connection.close()


def test_round_trip_keeps_every_field_including_null_applicant_id(conn):
    rec = make_record()
    insert_record(conn, rec)
    assert get_record(conn, "lid-1") == rec


def test_unknown_letter_id_gives_none(conn):
    assert get_record(conn, "nope") is None


def test_update_is_blocked(conn):
    insert_record(conn, make_record())
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE letters SET pd = 0.0 WHERE letter_id = 'lid-1'")
    assert get_record(conn, "lid-1").pd == 0.31


def test_delete_is_blocked(conn):
    insert_record(conn, make_record())
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM letters")
    assert get_record(conn, "lid-1") is not None


def replace_row(path, letter_id: str, letter_ref: str) -> None:
    """A raw `INSERT OR REPLACE` from a plain SQL shell connection (recursive_triggers off,
    as in any sqlite3 client), turning the decision into an approve."""
    raw = sqlite3.connect(path)
    try:
        values = make_record(letter_id=letter_id, letter_ref=letter_ref, decision="approve")
        row = values.model_dump()
        row["failed_checks"] = None
        columns = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        sql = f"INSERT OR REPLACE INTO letters ({columns}) VALUES ({marks})"
        with raw:
            raw.execute(sql, list(row.values()))
    finally:
        raw.close()


@pytest.mark.parametrize(
    ("letter_id", "letter_ref"),
    [("lid-1", "5555555555"), ("lid-other", "1234567890")],  # same id; same ref
)
def test_insert_or_replace_cannot_rewrite_a_row(tmp_path, letter_id, letter_ref):
    """Review R1-01: SQLite's REPLACE deletes without firing delete triggers by default."""
    path = tmp_path / "audit.db"
    init_db(path)
    conn = connect(path)
    insert_record(conn, make_record())
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        replace_row(path, letter_id, letter_ref)
    assert get_record(conn, "lid-1").decision == "reject"
    assert conn.execute("SELECT COUNT(*) FROM letters").fetchone()[0] == 1
    conn.close()


def test_two_approve_rows_with_null_letter_ref_insert_fine(conn):
    """CR-02: letter_ref is UNIQUE but nullable; SQL NULLs never collide."""
    approve = {"decision": "approve", "letter_ref": None, "final_letter": None, "path_used": None}
    insert_record(conn, make_record(letter_id="a1", **approve))
    insert_record(conn, make_record(letter_id="a2", **approve))
    assert get_record(conn, "a2").letter_ref is None


def test_duplicate_letter_ref_is_refused_and_detected(conn):
    insert_record(conn, make_record(letter_id="r1"))
    assert letter_ref_taken(conn, "1234567890")
    assert not letter_ref_taken(conn, "9999999999")
    with pytest.raises(sqlite3.IntegrityError):
        insert_record(conn, make_record(letter_id="r2"))


def test_wal_mode_is_on(conn):
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_init_db_twice_keeps_the_rows(tmp_path):
    path = tmp_path / "audit.db"
    init_db(path)
    conn = connect(path)
    insert_record(conn, make_record())
    conn.close()
    init_db(path)
    conn = connect(path)
    assert get_record(conn, "lid-1") is not None
    conn.close()
