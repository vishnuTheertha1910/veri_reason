# Review: step 05, round 1
Verdict: CHANGES_REQUIRED
Summary: CR-02 is implemented faithfully. Privacy holds: 0 applicant IDs appear in the 25 cached rows, the refs are unique and match the table, and the runtime guard is in place. Tests and lint are green.
Two MAJORs. (1) `n_truncated` under-counts, because a truncation followed by a successful retry is overwritten. (2) The Step 6 issues need a recorded decision on whether to fix them in the writer or in the verifier before the multi-day Task 5.5 run starts: a writer-side fix would throw away the whole p1 cache.
6 of 10 reviewer mutants survived. They are listed under MINOR R1-03.

## Findings

### R1-01 [MAJOR] `n_truncated` and `finish_reason` lose any truncation that a retry recovers
Where: `verireason/writer/llm_client.py` `generate()`. Lines 264-269 handle the Groq 400 and line 298 handles the 200 path. Stats are in `verireason/writer/batch.py` `writer_stats` (`n_truncated`).
Problem: `finish_reason` is a single variable that each call overwrites.
- Gemini returns a 200 with `finish_reason="length"` and partial content. `parse_letter` gives None, the retry succeeds, and `finish_reason` becomes `"stop"`. The row shows no truncation even though one call was cut and charged.
- Groq has the same problem: a cap-hit 400 followed by a successful retry ends as `"stop"`. Only `tokens_estimated=True` still hints at it, and only for Groq.

So `n_truncated` in `generation_stats.json` (required by CR-02 and Task 5.5) counts only rows whose last call was truncated. It is a lower bound that is not labelled as one. It also cannot be recovered later for Gemini, because the row keeps no per-call record.

The smoke conclusion still holds. All 10 smoke letters have `calls=1`, and the one 3-call Groq letter (13/20) carries one prompt charge and `tokens_estimated=False`, so its extra calls were 429s. The bug matters for the 300 and 1,000 runs that have not happened yet.

The test gap is real. Mutant `finish_reason = choice.finish_reason` → `"stop"` survives (83 passed): no test sends a 200 with `finish_reason="length"`.

Fix:
- Add `n_truncated_calls: int` to `LLMResult`. Increment it on a 200 with `finish_reason == "length"` and on a cap-hit or empty Groq 400. Store it in the row.
- Make `writer_stats["n_truncated"]` count rows with `n_truncated_calls > 0`, and add `n_truncated_calls_total`.
- Keep `finish_reason` as "the final call's", and say so in the docstring.
- Tests:
  - Gemini: a 200 with `length` and cut JSON, then a valid letter. Expect `error is None`, `n_truncated_calls == 1` and `stats n_truncated == 1`.
  - Groq: a cap-hit 400, then a valid letter. Expect the same.
- Do this before Task 5.5 rows are written.

Interview risk: "Your truncation count is 0. Is that 0 truncations, or 0 truncations that also failed their retry?" Right now the honest answer is the second.

### R1-02 [MAJOR] Choose writer-side or verifier-side fixes for the Step 6 issues before Task 5.5, because writer-side fixes invalidate the cache
Where: step report "Notes for later steps" (R5, R4, R1); `configs/taxonomy.yaml` lines 57, 73 and 105-119; ARCHITECTURE §6.2 (R1, R4, R5 definitions); C12 (the template passes the verifier by construction); `letters_dir()` (the cache is keyed by `PROMPT_VERSION` + the reasons tag).
Problem: I measured all three issues on the cached rows.

| issue | evidence | writer-side fix and its cost | verifier-side fix and its cost |
|---|---|---|---|
| R5 list markers | 4 of 20 Groq letters (20%) contain `1.`, `2.`, `3.` list markers, which are not in `numbers_allowed`. 0 of 5 Gemini letters do. R5(a) in §6.2 flags "every digit-based number", so about 20% of Groq letters would fail R5 for formatting alone. That inflates raw `L_verifier` and the fallback rate (risk R14). | Prompt rule "do not number the reasons" → `PROMPT_VERSION` p2 → new cache folder. Every p1 letter is wasted: today that is 25; after 5.5 it would be about 600 and several days of quota. | In R5, exclude line-initial list markers (`^\s*\d{1,2}[.)]\s+`) before `extract_numbers`. No regeneration. This is a §6.2 change, so it needs a CR in Step 6. |
| R4 "good" in a tip | The repayment_history tip "...builds a **good** repayment record" contains the alias "repayment", and the tip is copied verbatim (1 of 20 Groq letters). Every **template** letter that states repayment_history with tips fails R4, which breaks invariant C12. | Reword the tip → taxonomy change → reasons regenerated → new reasons tag → new letter cache folder. Every letter is wasted. | R4 skips any sentence that contains, after normalisation, an `allowed_tips` string of a stated reason. This mirrors R6. Tips are ours and verbatim, so they cannot carry a sign flip. It needs a CR in Step 6. |
| R1 missing aliases | Checked: the `existing_debt` label and tip contain none of its aliases. The `loan_vs_income` label contains none of its aliases ("repayments" does not match `\brepayment\b`); only its tip contains "loan amount". A template letter stating `existing_debt`, or `loan_vs_income` at coarse level or without tips, fails R1 and so breaks C12. | Change the labels → `WriterInput` changes → everything regenerates. | Add aliases ("debt", "credit bureau", "size of the loan", ...) in `taxonomy.yaml`. `WriterInput` has no aliases, so the letters are unaffected. Step 6 must read aliases from the taxonomy in `cfg` (`verify(letter, w, cfg)`), **not** from the frozen `Reasons.stated[].aliases` in `reasons.jsonl`. Otherwise the fix forces a reasons rerun and a new letter cache. |

None of these is a bug in Step 5 code. But the "Vishnu: please run" queue starts the multi-day 300-letter runs next. If any writer-side option is chosen after those runs, days of quota are lost.

Fix: before Task 5.5 starts, the orchestrator records one decision in `DECISIONS.md` that all three are fixed on the verifier side in Step 6. That means R5 list-marker exclusion, the R4 allowed-tip exemption, and the R1 alias additions read from the taxonomy. Labels, tips and the p1 prompt stay frozen for the length of the run. Recommendation: verifier-side for all three. It costs nothing in quota, is deterministic, and each fix has a one-sentence justification: a list marker is not a factual number; our own verbatim tip cannot reverse a direction; an alias is vocabulary, not wording. If Vishnu prefers the writer-side route, do it now, while only 25 letters exist.

Interview risk: "20% of one writer's letters fail your number rule. Are you measuring hallucinated figures or bullet numbering?"

### R1-03 [MINOR] 6 of 10 reviewer mutants survive (missing tests)
Where: `tests/test_batch.py`, `tests/test_llm_client.py`.
Problem: each surviving mutant ran on a scratchpad copy, against `test_llm_client`, `test_batch`, `test_engine`, `test_template` and `test_prompts`:

| mutant | result | missing test |
|---|---|---|
| `open(path, "xb")` → `"wb"` (`batch.py:114`) | 83 passed | Exclusive create is required by CR-02 and D-008 but untested. Monkeypatch `Path.exists` to return False on an existing table and assert the refs are unchanged. |
| `extra = make_letter_refs(missing)` (drop `taken`, `batch.py:122`) | 83 passed | An extension ref that collides with an **existing** ref is never tested. Force `new_letter_ref` to return a ref already in the table. |
| `check_no_local_id`: drop the `local_id in w.numbers_allowed` branch | 83 passed | The guard test only leaks through `application_ref`. Add a leak that goes only through `numbers_allowed`. |
| `finish_reason = "stop"` on the 200 path | 83 passed | See R1-01. |
| `self.window.append((start, 0))` on 429 → `pass` | 83 passed | rpm throttle after a 429. |
| `timeout_s` not passed to the SDK | 83 passed | Assert `client.client.timeout == 60`. |

Killed (for the record): rpd off-by-one (1 failed), `numbers_allowed` keeps `request_ref` (21 failed), tpd check removed (2 failed), cached-row `tokens_in` fallback skipped (1 failed).

Fix: add the 5 tests above. Each needs about 5 lines. R1-01 covers the sixth.

### R1-04 [MINOR] Cache identity misses config that changes the prompt
Where: `batch.py` `gen_settings()` (line 130) and `letters_dir()`.
Problem: `build_messages` renders `max_words`, `lender_name` and `grievance_contact` into the system prompt. None of them is in `gen_settings` or the folder tag, so editing any of them mid-run mixes two prompts under `p1` without any error. The snapshot test only pins the fixture's values.
Fix: add `"system_prompt_sha256"` to `gen_settings`: the sha256 of the rendered system message, which is the same for every applicant under one config. `check_cache` then refuses a mismatch with no new logic.

### R1-05 [MINOR] Concurrent extension of `letter_refs.parquet` can drop refs that are already in use
Where: `batch.py` `load_letter_refs`, lines 120-126.
Problem: exclusive create covers the first creation only. If two writer runs extend the table at the same time (a new reasons file, both started together), both read table T, both draw different refs for the missing IDs, and the last `os.replace` wins. The other writer has already sent its own refs to its provider and cached them. On its next run `check_cache` raises "not the stored one". The error is detected, not silent, but the cache cannot be repaired without editing it by hand.
Fix: wrap the extension in a lock file (`open(path.with_suffix(".lock"), "x")`, removed in `finally`). Alternatively, document "never start both writers at once on a new reasons file" in the module docstring and in the Run queue. The second is enough for a student project.

### R1-06 [MINOR] What the `--n` floor means is still an open assumption
Where: step report "Assumptions" and "Vishnu: please run" item 6; ARCHITECTURE §7.1 ("All reported numbers use the eval partition").
Problem: `--n 300` gives 100 dev + 200 eval letters. Every O7 and L number then rests on 200 eval letters per writer, not 300. At Gemini's placeholder of 20 RPD, the difference between `--n 300` and `--n 400` is about 5.5 days. This must be answered before 5.5, not after.
Fix: the orchestrator asks Vishnu as part of the pre-5.5 batch: "Does the 300 floor mean 300 eval letters (`--n 400`) or 300 in total?" Recommendation: 300 eval, `--n 400`, if Groq's TPD allows it. Record the answer in `DECISIONS.md`.

### R1-07 [MINOR] Calls from a run that ends on `rate_limited` are not counted anywhere
Where: `batch.py` `generate_batch` (break on `rate_limited`), `usage_on`, `writer_stats.retry_rate`.
Problem: a letter that is still rate-limited after backoff has made 5 calls (`max_retries` 4 + 1). It is deliberately not cached, so those calls are missing from the daily `rpd` count and from `retry_rate`. Calls made outside the cache (diagnostics, deleted rows: 11 Gemini calls on 2026-12-07 against 5 cached rows) are also invisible. The 429 still stops the run, so this is safe, but `retry_rate` is under-reported.
Fix: append a small `{"applicant_id", "created_at", "n_calls", "error": "rate_limited"}` record to a sibling `attempts.jsonl` when breaking. Count it in `usage_on` and `retry_rate`, and do not use it for dedupe. Or simply state the under-count in the `writer_stats` docstring and in the report.

### R1-08 [SUGGESTION] Throttle and backoff against Groq's measured behaviour
Where: `llm_client.py` `wait_for_capacity` and the 429 branch; `configs/default.yaml` groq `tpm: 8000`.
Problem: Groq returned two 429s on letter 13 even though a client-side tpm throttle is in place. The total backoff is 1+2+4+8 = 15 s, while Groq's limits are per minute, so a TPM-window 429 can outlast it. When that happens the whole day's unattended run stops.
Fix:
- If the 429 carries a `retry-after` header (`err.response.headers`), sleep that long instead of `backoff_base_s * 2**i`, capped at 60 s.
- If more 429s appear in the 300 run, charge the throttle `tokens_in + max_tokens` for Groq. This tests the UNVERIFIED reservation hypothesis in CR §1.5 at no cost.

### R1-09 [SUGGESTION] `generate()` is about 105 lines with a closure and three exception paths
Where: `llm_client.py` lines 200-305.
Problem: it is correct, but it is the hardest function in the step for Vishnu to explain line by line.
Fix: extract `_charge_schema_400(err, cached_tokens_in) -> (raw_text, finish_reason, est_in)` and `_charge_usage(completion)`. The loop then reads as: call → classify → retry or return.

## Answers to the orchestrator's focus questions
1. **CR-02 implementation.** Per-provider `max_tokens` and `reasoning_effort` are sent: tested, and the `check_llm_limits.py` diff reads them. A cap-hit or empty 400 → `length`, with an estimate of `tokens_in + max_tokens`. The fallback chain (last measured → cached row → `max_tokens`) is tested, and the charge enters both the throttle window and `expected_tokens` and the daily stop. The `gen_settings` guard covers 4 parametrised cases. The headroom rule was applied correctly in the report: max `tokens_out` 395 / 461 (Groq) and 197 (Gemini) are all ≤ 720, with no truncation, so the cap stays at 1,200. `letter_refs.parquet` uses `"xb"`, has append-only semantics and a collision redraw, and every cached row is checked. The runtime guard raises (not an assert). `new_letter_ref` is called only in `make_letter_refs`; I grepped and found no other caller outside the tests. Gaps: R1-01 and the untested branches in R1-03.
2. **Correctness.**
   - The template is deterministic. It contains all labels, the verbatim tips and the grievance contact, and its worst case is 146 of 150 words (tested).
   - The prompt rules match §6.1 1–8. Rule 7 is stricter ("exactly as written"), which suits R8.
   - 429 backoff, the malformed retry and the timeout are all tested.
   - The cache never re-calls or duplicates: 0 duplicate applicant IDs in both caches, and an interruption test is in place.
   - The two writers get the same applicants and refs (tests, and real rows match).
   - Partitions are disjoint and deterministic.
   - The daily stop is tested on both tpd and rpd.
3. **Security and privacy.** `override=True` is in place and tested. No key is printed: the client never logs, and the check script redacts. Cached rows: 9,226 refs, 9,226 unique, all 10 digits, 0 overlapping any applicant ID; 0 of 25 rows have the applicant ID in `letter_text` or `raw_text`; 0 ref mismatches.
4. **Efficiency.** The throttle is sound. See R1-08 for the 429s seen despite it.
5. **Step 6 notes.** All three can wait for Step 6 only if the fix is on the verifier side; see R1-02. That decision is needed now.

## Commands run
- `.venv/Scripts/python.exe -m pytest -q` → `292 passed in 70.70s`
- `.venv/Scripts/ruff.exe check .` → `All checks passed!`
- `.venv/Scripts/ruff.exe format --check .` → `71 files already formatted`
- Python read-only check over `artifacts/letters/*/p1-reasons-gated-v1-a4bde47/letters.jsonl` and `letter_refs.parquet`:
  - `refs 9226 9226 9226 {10: 9226}`; ref∩id = 0
  - groq: 20 rows, 0 duplicates, 0 ref mismatches, 0 ID leaks, 4 numbered lists (`1.`, `2.`, `3.`), 1 "good"
  - gemini: 5 rows, 0 duplicates, 0 ref mismatches, 0 ID leaks, 0 numbered lists, 0 "good"
- Mutation run on a scratchpad copy (`PYTHONPATH` set to the copy; `pytest -q` on the 5 Step 5 test files; results in R1-03). Afterwards `diff -r --strip-trailing-cr` between the copy and the repo printed `restored`, and `git status` was unchanged.
- `grep new_letter_ref` → callers are `batch.make_letter_refs` plus the tests only.
- No API calls were made.
