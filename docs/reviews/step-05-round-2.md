# Review: step 05, round 2
Verdict: APPROVED
Summary: R1-01, R1-03, R1-04, R1-05 and R1-07 are resolved. All 6 round-1 mutant survivors are now killed, and 5 of 6 new mutants are killed. The 25 migrated cache rows differ from the backup only in the two new fields, and they pass `check_cache` under the live config.
The verdict covers the Step 5 code only. R1-02 and R1-06 are open decisions for Vishnu, escalated by the orchestrator. They **gate Task 5.5**: no 300-letter run until both are answered.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 [MAJOR] | resolved | `CallTally.n_truncated_calls` is incremented per call: in `record_completion` on `finish_reason == "length"`, and in `record_schema_400` on a cap-hit or empty 400. It is stored on every row. Stats report `n_truncated` (rows with > 0) and `n_truncated_calls_total`. `finish_reason` is documented as the final call's. Tests cover: length → valid, length twice, cap-hit → valid, and a non-cap 400 (0 truncations). Mutants S4, N1, N2 and N5 are killed. |
| R1-02 [MAJOR] | open, Vishnu's decision (accepted escalation) | The prompt `p1` and `taxonomy.yaml` are untouched, which is correct. The report states that the 300-letter runs wait for this decision. Not a code defect; it blocks 5.5 only. |
| R1-03 [MINOR] | resolved | All 6 round-1 survivors (S1–S6 below) are now killed. |
| R1-04 [MINOR] | resolved | `gen_settings.system_prompt_sha256` hashes `prompts.system_message(...)`, the same helper `build_messages` uses, so the hash cannot drift from the sent prompt. A parametrised refusal test covers `max_words`, `lender_name` and `grievance_contact`. Mutants N3 and N4 are killed. |
| R1-05 [MINOR] | resolved (documented option) | The limit and the "start one writer first" rule are in the `load_letter_refs` docstring and the run queue. The table is already complete (9,226 refs), so no extension happens with the current reasons file. |
| R1-06 [MINOR] | open, Vishnu's decision | Pending, and it gates 5.5 together with R1-02. |
| R1-07 [MINOR] | resolved (documented option) | The `writer_stats` docstring states that `api_calls` and `retry_rate` are lower bounds. |
| R1-08 [SUGGESTION] | rejected with reason | Accepted: a 429 storm only stops the run, which is safe, and there is 1 event in 22 calls. Revisit if the 300 run stops on 429s. |
| R1-09 [SUGGESTION] | resolved | `generate()` is now about 35 lines: call → classify → retry or return. The helpers are small, have docstrings and no closure. |

## Findings

### R2-01 [MINOR] `n_truncated_calls_total` is not pinned by any test
Where: `verireason/writer/batch.py` `writer_stats` (`"n_truncated_calls_total"`); `tests/test_batch.py` `test_writer_stats_on_known_rows` and `test_a_recovered_truncation_still_counts_in_stats`.
Problem: in mutant N6, `sum(row["n_truncated_calls"] for row in rows)` became `sum(row["n_truncated_calls"] > 0 for row in rows)`. That makes `n_truncated_calls_total` equal to the row count. It survived (91 passed), because no test has a row with 2 or more truncated calls.
Fix: in `test_writer_stats_on_known_rows`, give one row `n_truncated_calls: 2` and another `1`, then assert `n_truncated == 2` and `n_truncated_calls_total == 3`. This takes 2 lines and can go in with the next commit. It does not block approval.

## Cache consistency (25 migrated rows)
- `check_cache(rows, gen_settings(live cfg), refs)` passes for groq (20) and gemini (5). Both share `system_prompt_sha256` `875db1a0da2c…`.
- I diffed the migrated rows against the builder's backup (`scratchpad/cache_backup_r1/*.jsonl`). The only keys that differ are `gen_settings.system_prompt_sha256` and `n_truncated_calls`, in both files. Every other field is byte-for-byte the same value.
- `git diff HEAD -- configs/default.yaml` shows no change to `lender_name`, `grievance_contact`, `max_words` or `temperature`, so the hash computed now is the hash of the prompt actually sent.
- Setting `n_truncated_calls = 0` is justified:
  - all 25 rows have `finish_reason` "stop", `tokens_estimated` False and `error` None;
  - the only multi-call row (groq 318984, `n_calls` 3) carries a single prompt charge of 595 tokens, so its extra calls were 429s, not cut calls.
- `letter_refs.parquet`: 9,226 rows, 9,226 unique refs. Duplicate applicant IDs: 0 in each cache. Applicant ID in `raw_text`: 0 of 25. All rows share one key set.

## Commands run
- `.venv/Scripts/python.exe -m pytest -q` → `305 passed in 66.84s`
- `.venv/Scripts/ruff.exe check .` → `All checks passed!`
- `.venv/Scripts/ruff.exe format --check .` → `71 files already formatted`
- Read-only cache check (Python, live config):
  - `groq 20 dups 0 sha 875db1a0da2c ntc 0 fin {'stop'} est 0 err {None} idleak 0`; multi-call: `[('318984', 3, 595)]`
  - `gemini 5 dups 0 sha 875db1a0da2c ntc 0 fin {'stop'} est 0 err {None} idleak 0`
- Backup diff: `gemini 5 5 ['gen_settings.system_prompt_sha256', 'n_truncated_calls']`; `groq 20 20 ['gen_settings.system_prompt_sha256', 'n_truncated_calls']`
- Mutation run on a fresh scratchpad copy (`scratchpad/mut2`, `PYTHONPATH` set to the copy). Each mutant ran alone with `pytest -q -x` on `test_llm_client`, `test_batch`, `test_prompts` and `test_engine`:
  ```
  S1 xb->wb                               -> 1 failed  (killed)
  S2 extension ignores taken refs         -> 1 failed  (killed)
  S3 guard ignores numbers_allowed        -> 1 failed  (killed)
  S4 finish_reason forced "stop"          -> 1 failed  (killed)
  S5 429 not in the rpm window            -> 1 failed  (killed)
  S6 timeout not passed to the SDK        -> 1 failed  (killed)
  N1 non-cap 400 counted as truncation    -> 1 failed  (killed)
  N2 n_truncated counts every row         -> 1 failed  (killed)
  N3 prompt hash ignores max_words        -> 1 failed  (killed)
  N4 prompt hash ignores lender_name      -> 1 failed  (killed)
  N5 LLMResult drops n_truncated_calls    -> 1 failed  (killed)
  N6 calls_total counts rows, not calls   -> 91 passed (SURVIVED -> R2-01)
  ```
  Afterwards, `diff -r --strip-trailing-cr verireason <copy>` printed `restored`. The repo was not touched.
- No API calls were made.
