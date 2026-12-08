# Review: step 08, round 1
Verdict: CHANGES_REQUIRED
Summary: The auth, privacy, fallback, parity and Docker work is solid, and the security claims I tested held, with one exception. A raw `INSERT OR REPLACE` silently rewrites a stored decision from reject to approve, without any DDL, so "append-only" does not hold (MAJOR, fix verified below). Three of my five mutants survived. Each survivor points to a missing test or a test that is too loose; none is a code bug.

## Findings

### R1-01 [MAJOR] `INSERT OR REPLACE` bypasses the append-only triggers and rewrites a decision
Where: `verireason/service/audit.py` lines 66-79 (docstring) and 129-132 (`SCHEMA_SQL` triggers); `tests/test_audit_store.py`
Problem: SQLite's REPLACE conflict resolution deletes the conflicting row. Delete triggers fire on that delete **only if `recursive_triggers` is on**, and it is off by default. So `letters_no_delete` never fires. I reproduced it on a scratch DB built by `init_db`:
```
INSERT ... ('L1', ..., 'reject', pd 0.9)            -> ok
INSERT OR REPLACE ... ('L1', ..., 'approve', pd 0.01) -> ok
SELECT decision, pd FROM letters -> [('approve', 0.01)]
```
The module docstring says "append-only must hold even for someone with a SQL shell". Two things make that false:
- this bypass needs no DDL at all;
- `DROP TRIGGER letters_no_delete` is also allowed (verified).

The builder's mutant M5 was "killed", but only because the duplicate `letter_ref` test fails. No test does a raw REPLACE on an existing `letter_id`. The audit trail is the core of the model-risk story (D-001: "who can see/alter the audit log?"), so a one-statement silent rewrite of a decision is not acceptable.

Fix:
1. Add a third trigger to `SCHEMA_SQL`. I tested it in a scratch DB: it blocks `INSERT OR REPLACE` on the same `letter_id`, `INSERT OR REPLACE` on the same `letter_ref`, and `REPLACE INTO`, and still allows two approve rows with NULL `letter_ref`:
   ```sql
   CREATE TRIGGER IF NOT EXISTS letters_no_replace BEFORE INSERT ON letters
     WHEN EXISTS (SELECT 1 FROM letters WHERE letter_id = NEW.letter_id
                  OR (NEW.letter_ref IS NOT NULL AND letter_ref = NEW.letter_ref))
     BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
   ```
   As defence in depth, you can also run `PRAGMA recursive_triggers=ON` in `connect()`.
2. Add tests in `tests/test_audit_store.py`:
   - raw `INSERT OR REPLACE` with an existing `letter_id` raises, and the row is unchanged;
   - the same with an existing `letter_ref`.
3. Make the docstring and the `ARCHITECTURE §10` wording honest. The triggers stop accidental or casual edits through SQL (UPDATE, DELETE, REPLACE). Anyone with write access to the file can still drop the triggers or replace the file. Real tamper evidence needs a hash chain over the rows, or WORM storage; state this as the production path in one line.

Interview risk: "Your audit log is append-only? `INSERT OR REPLACE INTO letters ...`. Now my rejection says approve." This is a well-known SQLite gotcha that a model-risk reviewer may try.

### R1-02 [MINOR] `/docs`, `/redoc` and `/openapi.json` are open without a key
Where: `verireason/service/api.py:397` (`FastAPI(...)` uses the default docs URLs)
Problem: `sorted(r.path for r in create_app(services=object()).routes)` gives `['/docs', '/docs/oauth2-redirect', '/health', '/openapi.json', '/redoc', '/v1/letters', '/v1/letters/{letter_id}/audit']`. D-001 and §8.1 list `/health` as the only open endpoint. These routes expose the full request schema, including all 127 required field names, without auth. They expose no data, so this is MINOR, but the claim "only /health is open" is false as it stands.
Fix: pass `FastAPI(..., docs_url=None, redoc_url=None, openapi_url=None)`, or gate them behind `require_api_key`. Add a test that lists `app.routes` and asserts that every path except `/health` returns 401 without a key.

### R1-03 [MINOR] The parity test cannot detect removing `downcast`; tighten it to exact equality
Where: `tests/test_parity.py:72` (`np.isclose(..., atol=1e-6)`); report "Key implementation choices" 1 ("bit-identical")
Problem: mutant MA replaced `build_application_features(downcast(raw), cfg)` with `build_application_features(raw, cfg)`. It **survived**: test_api and test_parity both passed, with the real-data parity test running. So the test does not back the report's claim that downcast is needed for bit-identity. A 1-ulp difference matters, because it can flip an XGBoost split at a threshold. I checked with the real code that exact equality already holds: 100 applicants, seed 8, **0 non-exact numeric cells**.
Fix: compare numeric features exactly (`got == want or both NaN`). Keep the 1e-6 tolerance only if exact equality ever fails, and document why. Also consider asserting that `predict_pd` is equal on both paths.

### R1-04 [MINOR] The letter_ref redraw is untested; the deviation is acceptable, but its race should be documented
Where: `verireason/service/api.py:221-233` (`fresh_letter_ref`), `handle_letter` lines 345-360
Problem:
- Mutant MC made `fresh_letter_ref` return the first draw without checking. It **survived**: no test covers the redraw or the "two clashes raise" branch.
- The race. Check-then-insert leaves a window that spans the whole LLM call, about 1-2 s. Two concurrent requests that draw the same ref both pass the check. The second insert then hits UNIQUE, raises `IntegrityError`, and returns a 500. Its letter was generated but is neither stored nor returned. With 9×10^9 refs the probability is negligible, and the failure is loud rather than a silent duplicate. So the deviation from CR-02 is justified: a ref printed in a letter cannot be regenerated after the fact.
Fix:
- Add a test that monkeypatches `new_letter_ref` to return a taken ref, then a free one, and assert the free one is used. Add another where it returns a taken ref twice, and assert it raises.
- Add one sentence to the `fresh_letter_ref` docstring: concurrent identical draws are caught by UNIQUE and give a 500, which is accepted.

### R1-05 [MINOR] Non-finite numbers (`NaN`, `Infinity`) are accepted in `application`
Where: `verireason/service/schemas.py` (`application: dict[str, float | str | None]`); `api.features_from_application:198`
Problem: Starlette's JSON parser accepts the `NaN` and `Infinity` literals, and pydantic `float` allows them. I checked: `LetterRequest.model_validate_json('{"application":{"AMT_CREDIT":NaN,"AMT_ANNUITY":Infinity},...}')` gives `{'AMT_CREDIT': nan, 'AMT_ANNUITY': inf}`. This causes two problems:
- `NaN` acts as a missing value but is **not** counted in `n_null_fields`, which only counts `None`;
- `inf` reaches the ratios and the model.

The "absent vs null" contract that the plan's teacher bullet highlights has a gap here.
Fix: use `dict[str, FiniteFloat | str | None]` (pydantic's `FiniteFloat`, or `allow_inf_nan=False`). Add a test showing that `NaN` and `Infinity` give a 422.

### R1-06 [MINOR] The protected-attribute check is not pinned by its test, and a §10 test is missing
Where: `tests/test_api.py:252` (`test_protected_key_is_422_and_named`); ARCHITECTURE §10 "A test asserts that the service package never imports or reads [protected.parquet]"
Problem:
- Mutant MD deleted the protected-key branch in `validate_application`. It **survived**. The unknown-field check still returns 422 and also names `CODE_GENDER`, so the test cannot tell the two checks apart. Behaviour stays safe, but the "refused by name, first" claim is untested. It would break silently if someone ever added a protected name to `required_fields`. Startup blocks that today, which is good, but again only by convention.
- §10 promises a test that the service never reads `protected.parquet`. No such test exists: grep finds `protected.parquet` only in `tests/test_audit.py:356`. In the container this is enforced structurally, because `data/interim` is not mounted, but the promised test is absent.
Fix:
- assert `"protected" in response.json()["detail"]`;
- extend the import-graph test in `tests/test_model_check.py:130` with the `FORBIDDEN` set, or add a static test, so that `verireason.reasons.audit` and `load_table("protected"...)` are not reachable from `verireason.service`.

### R1-07 [MINOR] The Docker run passes every secret in `.env` into the container; the image size is reported ambiguously
Where: report "Vishnu: please run" and BUILD_PLAN 8.4 command (`--env-file .env`); report Results table (image size)
Problem:
- `.env` holds `KAGGLE_*` and `GEMINI_API_KEY` too. The container needs only `GROQ_API_KEY` and `VERIREASON_API_KEYS`. Passing everything goes against least privilege: it puts unnecessary secrets in the container's environment, where `docker inspect` can see them.
- "255,632,465 B (inspect); 1.12 GB (`docker images`)" gives two numbers 4x apart with no explanation of which is the image size. The likely cause is compressed content size versus unpacked size under the containerd store, but it is unstated.
Fix:
- document a `service.env`, git-ignored, with only the two needed variables, or use `-e GROQ_API_KEY -e VERIREASON_API_KEYS` passthrough, which the report's own container run already did for one of them;
- state which figure is the image size and why the two differ.

### R1-08 [SUGGESTION] Small structure and hardening items
- `api.py` imports `letter_cost_inr` from `service/bench.py`, so the service imports the benchmark CLI module and its `httpx`/`load_bundle` imports. Move `letter_cost_inr` to a small `service/cost.py`, or into `bench`'s callers' shared module.
- `bench.main` re-parses `VERIREASON_API_KEYS` by hand (line 189). Reuse `auth.load_keys()` so the blank-entry rule lives in one place.
- `GET /v1/letters/{id}/audit` returns any client's row to any valid key, so there is no per-client scoping by `client_key_id`. That is fine for one lender. Add one README line saying multi-tenant scoping is part of the production path.
- CI's `pip list` grep could also fail on `^xgboost ` or `^nvidia-`, so that a lock change that brings back the GPU wheel is caught (the builder checked this by hand once).
- Pinning `python:3.12-slim` by digest would make the image reproducible.

## Checks that passed (evidence, not praise)
- **Auth (D-001):**
  - bytes `compare_digest` runs against every key with no early exit;
  - a missing, empty, wrong, prefix or non-ASCII key gives exactly `{"detail":"Unauthorized"}` (tests);
  - rotation with two keys works (`test_d001_rotated_second_key_is_200`);
  - with no keys configured it fails closed;
  - only `sha256[:8]` is stored;
  - the key was absent from the DB, the WAL files and caplog (test), and the builder's container-log grep found 0 matches.
- **Privacy:**
  - `to_writer_input` substitutes `letter_ref`;
  - `check_no_local_id` runs before `generate`;
  - `test_writer_only_ever_sees_the_synthetic_letter_ref` checks the serialised messages for both `applicant_id` and a caller `request_ref`.
- **Fallback:**
  - `produce_letter` falls back on `result.error is not None or result.letter is None`. My mutant MB, which dropped the error clause, was KILLED;
  - raised `openai.APIError` gives `api_error`, and a missing key gives `writer_unavailable` (tests);
  - the import-graph test runs in a fresh interpreter, and the service loads no model_check, torch or transformers.
- **WAL concurrency:** 16 threads × 100 `insert_record` calls, each on its own connection, wrote 1,600 rows with 0 errors. No transaction is held across the LLM call: the only statement before it is a SELECT.
- **Parity:** one shared `downcast → build_application_features → apply_schema` path, and real data is exactly equal (see R1-03).
- **Docker:**
  - allow-list `.dockerignore` (no data, results, artefacts or `.env`);
  - non-root uid 10001;
  - slim base and `xgboost-cpu`;
  - secrets only at run time;
  - the `results/model:ro` mount is a correct and necessary addition, because `load_bundle` reads `baseline.json`, and it is documented.

## Mutants (scratch copy at `C:\Users\vishnu\AppData\Local\Temp\claude\s\925689981261\scratchpad\mut`; repo untouched)
| id | mutation | result | finding |
|---|---|---|---|
| MA | drop `downcast` in `features_from_application` | SURVIVED (44 passed, incl. real-data parity) | R1-03 |
| MB | pipeline falls back only when `letter is None` (ignores `error`) | KILLED (1 failed) | — |
| MC | `fresh_letter_ref` returns the first draw unchecked | SURVIVED | R1-04 |
| MD | delete the protected-key 422 branch | SURVIVED (unknown-field check masks it) | R1-06 |
| ME | `n_null = 0` on the application path | KILLED (1 failed) | — |

## Commands run
- `pytest -q` (repo, `.venv`) → `584 passed, 1 skipped, 500 warnings in 133.88s`
- `ruff check .` → `All checks passed!`; `ruff format --check .` → `109 files already formatted`
- scratch baseline `pytest tests/test_api.py tests/test_audit_store.py tests/test_auth.py tests/test_parity.py` → `50 passed`
- scratch mutants MA-ME (`run_mut.py`) → results in the table above
- scratch SQLite probe: `INSERT OR REPLACE` on an existing `letter_id` → row rewritten to `('approve', 0.01)`; `DROP TRIGGER letters_no_delete` → allowed
- scratch SQLite probe with the proposed `letters_no_replace` trigger → all 3 REPLACE variants `blocked: append-only`; NULL-ref approvals insert fine
- `create_app(services=object()).routes` → includes `/docs`, `/redoc`, `/openapi.json`
- `LetterRequest.model_validate_json(... NaN, Infinity ...)` → accepted as `nan`, `inf`
- exact-parity probe on 100 real test applicants (seed 8) → `non-exact numeric cells: 0`
- concurrency probe (16 threads × 100 inserts) → `rows 1600, errors 0`
- `git check-ignore -v results/service/audit.db` → ignored by `*.db`

No real API calls were made. No work files were edited.
