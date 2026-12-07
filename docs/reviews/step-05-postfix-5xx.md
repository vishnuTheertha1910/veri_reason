# Review: step 05, post-approval fix (5xx retry)
Verdict: APPROVED
Summary: The fix is correct and narrow. 500/502/503/504 now back off like 429 and share one retry count. Other 5xx errors and every non-retryable error are still raised. A persistent failure stops the batch without a traceback, caches nothing for that applicant, and resumes on the next run. All three reviewer mutants were killed. No BLOCKER or MAJOR findings.

## Correctness check
- **Exception type.** The SDK raises `InternalServerError` for every status ≥ 500, and `RateLimitError` for 429. The `status_code not in RETRYABLE_STATUS` guard re-raises 501, 505 and so on, as intended. `test_other_5xx_is_raised` covers this.
- **Shared retry count.** `n_retried` caps 429 and 5xx calls together at `max_retries` (4), so a letter makes at most 5 calls and waits at most 1+2+4+8 = 15 s. That matches the old 429 budget, so the time per letter is unchanged.
- **Refused calls count against rpm.** A 5xx is appended to the throttle window as `(start, 0)`, the same as a 429. This is conservative and harmless.
- **The error is named after the last refusal.** `server_error` is new in `LLMError`. It is never cached: `generate_batch` breaks before `make_row` on `rate_limited` or `server_error`. So `writer_stats` and Steps 6–7 never see it.
- **Resume after a stop.** Because the row is not cached and the manifest and `CURRENT.json` are written on the normal path, the rerun retries that applicant. `test_persistent_server_error_stops_cleanly_and_resumes` asserts 1 call, the printed message, 2 cached rows, then exactly 3 calls on the rerun.
- **Privacy and secrets.** Not affected: the printed message contains only the writer name, the error kind and a row count.

## Findings

### P-01 [MINOR] Step 8 must map the new `server_error` to the template fallback
Where: `LLMError` in `verireason/writer/llm_client.py`, plus the Step 5 report "Notes for later steps", which says Step 8 maps `LLMResult.error` to fallback.
Problem: before this fix, the service would see a 503 as a raised exception. Now it gets `error="server_error"`. If Step 8 matches error values one by one instead of using `error is not None`, the new value could slip through unhandled.
Fix: in Step 8, map any non-None `error` to the template fallback, and add a test with `server_error`. No change is needed now. Record it in the report's Step 8 notes.

### P-02 [MINOR] Awkward line wrap in the `generate()` docstring
Where: `llm_client.py` `generate()` docstring ("...one shared\n count); timeout -> give up; a malformed\n answer ...").
Fix: reflow the docstring. This is cosmetic, so do it whenever the file is next touched.

## Commands run
- `.venv/Scripts/python.exe -m pytest -q` → `313 passed in 118.42s`
- `.venv/Scripts/ruff.exe check verireason tests` → `All checks passed!`
- Mutants, run on a scratchpad copy (`scratchpad/mut3`), each alone, with `pytest -q tests/test_llm_client.py tests/test_batch.py`:
  ```
  M1 error name inverted (429 -> server_error)         -> 3 failed, 69 passed (killed)
  M2 503 not counted in the shared retry count         -> 2 failed, 70 passed (killed)
  M3 batch stops only on rate_limited (caches 5xx row) -> 1 failed, 71 passed (killed)
  ```
  Afterwards `diff -r --strip-trailing-cr verireason <copy>` printed `restored`.
- Live caches, read only, complete lines only, while the runs were active:
  - `groq 93 rows, dups 0, errors {None: 93}`
  - `gemini 6 rows, dups 0, errors {None: 5, 'timeout': 1}`
  - No `server_error` row was cached, as designed.
- No API calls were made. No work files were edited.
