"""The append-only SQLite audit log of every service decision (ARCHITECTURE §8.3, C20).

Why SQLite (stdlib sqlite3): one file, no server, and the dashboard (Step 9) can read it
while the service writes. WAL mode is what makes that work: readers see the last
committed state and never block the writer.

Why triggers: "append-only" should not depend on every caller using this module's
functions. Three BEFORE triggers abort UPDATE, DELETE and any INSERT that would REPLACE an
existing row. The third is needed because SQLite's REPLACE deletes the old row WITHOUT
firing delete triggers when recursive_triggers is off (the default), so
`INSERT OR REPLACE` could otherwise turn a stored reject into an approve (review R1-01).
connect() also turns recursive_triggers on, as a second guard.
Limit, stated honestly: this stops accidental or casual edits through SQL. Anyone with
write access to the file can still DROP the triggers or replace the file. Real tamper
evidence (the production path) needs a hash chain over the rows or WORM storage.

What is stored (D-001, CR-02): a short key id (sha256 of the API key, 8 hex chars), never
the key; the synthetic letter_ref the writer saw; the model, taxonomy and SHAP hashes and
versions, so any letter can be traced to exactly what produced it.
"""

import json
import sqlite3
from pathlib import Path

from verireason.service.schemas import AuditRecord

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS letters (
  letter_id            TEXT PRIMARY KEY,
  created_at           TEXT NOT NULL,
  client_key_id        TEXT NOT NULL,
  request_ref          TEXT NOT NULL,
  letter_ref           TEXT UNIQUE,
  applicant_id         TEXT,
  mode                 TEXT NOT NULL CHECK (mode IN ('llm','template')),
  n_null_fields        INTEGER NOT NULL,
  n_unseen_categories  INTEGER NOT NULL,
  decision             TEXT NOT NULL CHECK (decision IN ('approve','reject')),
  pd                   REAL NOT NULL,
  threshold            REAL NOT NULL,
  model_version        TEXT NOT NULL,
  model_sha256         TEXT NOT NULL,
  rashomon_set_version TEXT,
  taxonomy_version     TEXT,
  taxonomy_sha256      TEXT,
  feature_schema_version TEXT NOT NULL,
  shap_sha256          TEXT,
  tau                  REAL,
  reasons_json         TEXT,
  writer_model         TEXT,
  prompt_version       TEXT,
  llm_output_json      TEXT,
  verdict_json         TEXT,
  verifier_passed      INTEGER,
  failed_checks        TEXT,
  path_used            TEXT CHECK (path_used IN ('llm','template') OR path_used IS NULL),
  fallback_reason      TEXT,
  final_letter         TEXT,
  language             TEXT,
  latency_ms_total     REAL NOT NULL,
  latency_ms_reasons   REAL,
  latency_ms_writer    REAL,
  latency_ms_verifier  REAL,
  tokens_in            INTEGER,
  tokens_out           INTEGER,
  cost_inr             REAL
);
CREATE INDEX IF NOT EXISTS idx_letters_created ON letters(created_at);
CREATE TRIGGER IF NOT EXISTS letters_no_update BEFORE UPDATE ON letters
  BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS letters_no_delete BEFORE DELETE ON letters
  BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS letters_no_replace BEFORE INSERT ON letters
  WHEN EXISTS (SELECT 1 FROM letters WHERE letter_id = NEW.letter_id
               OR (NEW.letter_ref IS NOT NULL AND letter_ref = NEW.letter_ref))
  BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""

COLUMNS = list(AuditRecord.model_fields)  # the record's field order is the column order


def connect(path: str | Path) -> sqlite3.Connection:
    """A new connection with WAL on. The service opens one per request (§8.3).

    recursive_triggers ON makes REPLACE's implicit delete fire letters_no_delete too
    (defence in depth next to letters_no_replace, review R1-01).
    """
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA recursive_triggers=ON")
    return conn


def init_db(path: str | Path) -> None:
    """Create the folder, the table, the index and the two append-only triggers (idempotent)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
    finally:
        conn.close()


def insert_record(conn: sqlite3.Connection, rec: AuditRecord) -> None:
    """Append one row and commit. A duplicate letter_id or letter_ref raises
    sqlite3.IntegrityError (the letters_no_replace trigger).

    failed_checks is a list in the record and JSON text in the table; booleans are
    stored as 0/1 by sqlite3 itself.
    """
    values = rec.model_dump()
    if values["failed_checks"] is not None:
        values["failed_checks"] = json.dumps(values["failed_checks"])
    placeholders = ", ".join("?" for _ in COLUMNS)
    sql = f"INSERT INTO letters ({', '.join(COLUMNS)}) VALUES ({placeholders})"
    with conn:  # commits on success, rolls back on error
        conn.execute(sql, [values[column] for column in COLUMNS])


def get_record(conn: sqlite3.Connection, letter_id: str) -> AuditRecord | None:
    """The row with this letter_id, or None if there is none."""
    sql = f"SELECT {', '.join(COLUMNS)} FROM letters WHERE letter_id = ?"
    row = conn.execute(sql, (letter_id,)).fetchone()
    if row is None:
        return None
    values = dict(zip(COLUMNS, row, strict=True))
    if values["failed_checks"] is not None:
        values["failed_checks"] = json.loads(values["failed_checks"])
    return AuditRecord.model_validate(values)


def letter_ref_taken(conn: sqlite3.Connection, letter_ref: str) -> bool:
    """True if some audit row already uses this letter_ref (CR-02 uniqueness)."""
    row = conn.execute("SELECT 1 FROM letters WHERE letter_ref = ?", (letter_ref,)).fetchone()
    return row is not None
