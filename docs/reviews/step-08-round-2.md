# Review: step 08, round 2
Verdict: APPROVED
Summary: The R1-01 fix holds. REPLACE, UPSERT and the same-ref REPLACE are blocked from both a plain shell connection and a service connection. The new tests catch the trigger being removed. The NaN/Infinity 422 handler does not echo input, and the exact parity test now catches a missing `downcast`. Zero BLOCKERs and zero MAJORs remain.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | I reran the round-1 reproduction against a scratch DB built by `init_db`, details below. The `letters_no_replace` trigger is in `SCHEMA_SQL`. `connect()` sets `PRAGMA recursive_triggers=ON`, verified as `(1,)`. The docstring now states the DROP TRIGGER / file-replacement limit and names hash chain or WORM storage as the production path. `test_insert_or_replace_cannot_rewrite_a_row` has a same-id case and a same-ref case, and it uses a raw `sqlite3.connect` with recursive_triggers off, which is the right attacker model. A mutant that drops the trigger was KILLED (2 failed). |
| R1-02 | resolved (seen in passing) | `docs_url`, `redoc_url` and `openapi_url` are all `None`. |
| R1-03 | resolved | `tests/test_parity.py` now requires exact equality (NaN equals NaN) and also asserts that `predict_pd` is equal on both paths. A mutant that drops `downcast` was KILLED (1 failed). |
| R1-04 | not checked (lean policy) | MINOR; this round did not re-verify it. |
| R1-05 | resolved | Two changes: `application: dict[str, FiniteFloat \| str \| None]`, and a custom `RequestValidationError` handler that returns only `loc`, `msg` and `type`, with no `input` or `ctx`. `test_non_finite_numbers_are_422` sends the bare literals `NaN`, `Infinity` and `-Infinity`, and asserts a 422, `type == "finite_number"`, and no `input` key in the response. |
| R1-06 | partially resolved (seen in passing) | The test now asserts that the detail starts with "protected attributes are not accepted". I did not check the §10 import test. |
| R1-07 | not checked (lean policy) | MINOR. |
| R1-08 | not checked | SUGGESTION. |

## Findings
None new. One nit: the `init_db` docstring still says "the two append-only triggers", but there are now three. Fix it at any later edit.

## Commands run
- Scratch DB from `verireason.service.audit.init_db`, seeded with one reject row and two approve rows with NULL `letter_ref`. Each statement below was run from a raw `sqlite3.connect`, which has recursive_triggers off, and also from the service's `connect()`:
  - `INSERT OR REPLACE` with the same `letter_id`;
  - `INSERT OR REPLACE` with the same `letter_ref`;
  - `REPLACE INTO`;
  - `INSERT ... ON CONFLICT(letter_id) DO UPDATE`.
  All 8 attempts returned `blocked ... audit log is append-only`. The final rows were `[('L1','111','reject'), ('A1',None,'approve'), ('A2',None,'approve')]`.
- Scratch mutant: remove the `letters_no_replace` trigger → `tests/test_audit_store.py` KILLED (2 failed, 8 passed). Remove the trigger and the pragma → KILLED.
- Scratch mutant: remove `downcast` → `tests/test_parity.py` KILLED (1 failed, 1 passed).
- `pytest -q` (repo, `.venv`) → `593 passed, 1 skipped, 500 warnings in 153.79s`.

No work files were edited and no real API calls were made.
