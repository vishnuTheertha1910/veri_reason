# Step 05: Letter writer and template
Status: **DONE-PENDING-RUN (after CR-02).**
- **Groq: done.** The smoke and 20 real letters passed.
- **Gemini: done.** The confirm call and the 5-letter smoke passed at `low`. The two earlier 60 s timeouts were transient (see "Gemini rerun").
- **Task 5.5 (long generation): PENDING, Vishnu's run.**

See "CR-02 implementation" at the end. The sections up to "Notes for later steps" are the first build round (architecture v1.1); they are kept as they were, and their BLOCKED status there is historical.

Builder run 2026-12-07. Architecture v1.1, then v1.2 after CR-02 (D-008). Build-first mode.

## What was built
| file | purpose |
|---|---|
| `configs/letter_template.yaml` | Fixed English template (C12): greeting, decision, one line per reason, verbatim tips, grievance sentence, closing. Its wording is chosen to avoid digits, advice cues, polarity cues and protected words. |
| `verireason/writer/template.py` | `render_template(w, template) -> Letter`, the deterministic floor and fallback. `families_cited` lists every stated reason. |
| `verireason/writer/prompts.py` | `PROMPT_VERSION = "p1"`, `build_messages(w, max_words)` (system = §6.1 rules 1–8 + output keys; user = WriterInput as compact JSON), and `LETTER_JSON_SCHEMA` (strict). |
| `verireason/writer/llm_client.py` | `LLMClient(provider_cfg, writer_cfg, api_key).generate(messages) -> LLMResult`, with the rpm/tpm throttle, 429 backoff (1, 2, 4, 8 s), one malformed retry, timeout, and tokens and latency summed over all calls. Also `api_key_from_env` (`.env` wins), `make_openai_client`, `validate_provider` (rejects missing or preview model IDs) and `schema_failure_text`. |
| `verireason/writer/batch.py` | `make_partitions` (seeded order, dev = first 100), `generate_batch` (resumable JSONL cache, same applicants for both writers, daily rpd/tpd stop, a 429-exhausted letter is not cached), `writer_stats` / `write_stats` (generation_stats.json, with DEC-13 cost fields) and the CLI (`--writer --n`, `--stats`). |
| `configs/default.yaml` | writer: model IDs from Task 0.5, `timeout_s: 60`, `backoff_base_s: 1`, `template_path`; rpm/rpd/tpm/tpd with every unknown value marked PENDING; `eval.partition_seed: 4205`; `eval.default_writer` stays null (PENDING DEC-15). |
| `scripts/check_llm_limits.py` | Now reuses `api_key_from_env` and `make_openai_client` instead of its own copy of the key and client setup. Behaviour change: `.env` now overrides the stale Windows `GROQ_API_KEY`, so `env -u` is no longer needed. |
| `tests/test_template.py`, `tests/test_prompts.py`, `tests/fixtures/prompt_p1.json`, `tests/test_llm_client.py`, `tests/test_batch.py` | 5 + 4 + 20 + 13 = 42 tests. Every API test uses `httpx.MockTransport` inside the real `openai` SDK, or a fake client that counts calls. There are no network calls. |

## Key implementation choices
- **Secrets: `load_dotenv(REPO_ROOT/.env, override=True)`** rather than `env -u GROQ_API_KEY`.
  - Why: PowerShell has no `env -u`, and override=True makes the run identical in every shell.
  - On Colab there is no `.env`, so the Secrets-panel variable still applies.
  - Test: `test_dotenv_key_overrides_a_stale_environment_key`. Code: `llm_client.api_key_from_env`.
  - No key is ever printed.
- **Fake transport = `httpx.MockTransport` in the real SDK** rather than a hand-made fake of `client.chat.completions`. This exercises the SDK's real parsing and real exceptions (`RateLimitError`, `APITimeoutError`, `BadRequestError`).
- **Hand-written strict JSON schema** rather than `Letter.model_json_schema()`. Pydantic emits `const` and `title`, and strict-mode support for those differs by provider. A test keeps the schema's keys equal to `Letter`'s fields. There is no `json_object` fallback, because Task 0.5 saw both providers accept `json_schema`.
- **Groq's server-side schema failure counts as malformed output.**
  - What happens: Groq checks the JSON itself and answers **400 `json_validate_failed`** instead of returning bad text. This came up on the first real call.
  - Handling: it follows the C13 malformed path (one retry, then `malformed_output`), and `raw_text = failed_generation`. Any other 400 is raised.
  - Code: `schema_failure_text` and the `except openai.BadRequestError` branch.
- **`tokens_out = total_tokens - prompt_tokens`, not `completion_tokens`.** On the real call, Gemini reported `completion_tokens: 0` and `total_tokens: 896` with 511 prompt tokens. Its hidden thinking is billed and uses quota but is left out of `completion_tokens`. For Groq the two numbers agree (1,097 − 616 = 481 = completion).
- **Latency = time inside API calls only.** Throttle and backoff waits are excluded, so per-letter latency means provider time.
- **Cache identity** is the folder `artifacts/letters/<writer>/<PROMPT_VERSION>-<reasons tag>/letters.jsonl`, plus `applicant_id`.
  - There is no git hash in the tag, so a commit during a multi-day run does not start a new cache.
  - A cache holding rows from another `model_requested` is refused.
  - A half-written last line (from a crash) is cut off before appending.
- **What gets cached:**
  - Malformed and timed-out letters **are** cached: they are measured outcomes for the 5.5 rates.
  - A letter still rate-limited after all backoffs is **not** cached. The run stops, and the next run retries that applicant.
- **Daily stop** (Task 5.4): before each letter, the batch stops if today's (UTC) calls + 1 > `rpd`, or today's tokens + the last letter's tokens > `tpd`. `rpd` was added next to `tpd` because Gemini binds on requests per day (BUILD_PLAN §2.1). The rerun the next day resumes from the cache.
- **Sample order:** one seeded permutation of all rejected test applicants. `--n N` takes the first N, so both writers get identical applicants and 5 → 20 → 300 → 1,000 extend each other.
- **Compact user JSON** (no indent), to save tokens on quota-bound writers.
- **Template wording was shortened after a test failure.** The worst case (the 3 wordiest sayable families, with tips) was 159 words, over the limit of 150. After the change it is 146.

## Commands run and real outputs

Offline tests while building:
```
pytest tests/test_template.py -q          -> first run: 1 failed, 4 passed (159 <= 150 false) ; after rewording: 5 passed
pytest tests/test_llm_client.py tests/test_prompts.py -q -> 20 passed; 24 after the 400 and hidden-token fixes (20 + 4)
pytest tests/test_batch.py -q             -> 13 passed
```

**Real API calls.** Spent: Groq 4 requests, Gemini 1 request. No letter was cached.

1. `python -m verireason.writer.batch --writer groq --n 1` (config: max_tokens 400, no reasoning setting)
```
groq: 0 cached, 1 to write, target n=1
openai.BadRequestError: Error code: 400 - Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.
```
After this crash, the batch's 400 handling was added (see the choices above).

2. A diagnostic script in the scratchpad, not the cache. It sends the same applicant (first in sample order, 3 specific reasons) with max_tokens 400 and the default reasoning:
```
{"message": "Failed to validate JSON. ...", "type": "invalid_request_error", "code": "json_validate_failed", "failed_generation": ""}
```
3. The same, with `reasoning_effort="low"`:
```
{"message": "Failed to generate JSON. ...", "code": "json_validate_failed",
 "failed_generation": "max completion tokens reached before generating a valid document"}
```
4. Groq, max_tokens 1500, `reasoning_effort="low"` (to measure the real need):
```
latency_ms 1854
finish_reason stop model openai/gpt-oss-120b
usage {'completion_tokens': 481, 'prompt_tokens': 616, 'total_tokens': 1097, 'completion_tokens_details': {... 'reasoning_tokens': 294 ...}}
content_words 102
```
5. Gemini, max_tokens 400, default settings (the architecture's settings):
```
latency_ms 2920
finish_reason length model gemini-3.5-flash
usage {'completion_tokens': 0, 'prompt_tokens': 511, 'total_tokens': 896, ...}
content_words None        (empty content: 385 hidden thinking tokens used the whole 400 cap)
```

Partitions (written by run 1; deterministic, so rerunning gives the same file):
```
python -c "...read_parquet('artifacts/letters/partitions.parquet')..."
9226 {'eval': 9126, 'dev': 100} 9226
first 5 partitions: ['dev', 'dev', 'dev', 'dev', 'dev']
```
The empty `artifacts/letters/groq/...` folder left by the crashed run 1 (0 bytes, 0 rows) was deleted.

## Tests
```
pytest tests/test_template.py tests/test_prompts.py tests/test_llm_client.py tests/test_batch.py -q -> 42 passed
pytest -q                                         -> 272 passed in 94.15s
pytest -q -m "not data and not nli and not llm"   -> 271 passed, 1 deselected in 96.74s
ruff check .                                      -> All checks passed!
ruff format --check .                             -> 71 files already formatted
```
**Mutation self-check.** It ran on a copy in the scratchpad (`PYTHONPATH` pointed at the copy). After the run, the copy matched the repo apart from line endings (`diff -r --strip-trailing-cr`). Results:
```
KILLED   backoff not exponential          1 failed, 1 passed
KILLED   one 429 retry too few            1 failed, 2 passed
KILLED   no malformed retry               1 failed, 3 passed
KILLED   hidden tokens ignored            1 failed, 8 passed
KILLED   cache dedupe removed             1 failed, 2 passed
KILLED   half line not truncated          1 failed, 4 passed
KILLED   rate-limited row cached          1 failed, 5 passed
KILLED   daily stop ignores next letter   1 failed, 9 passed
KILLED   template drops tips              1 failed
KILLED   template drops grievance         1 failed
```
10 of 10 mutants were killed. (The counts are from `pytest -x`, so they stop at the first failure.)

## Results (numbers)
| item | value | source |
|---|---|---|
| Template worst case (3 wordiest sayable families, with tips) | 146 words (limit 150) | test_template + the printout above |
| Template letter, first sample applicant | 114 words | template render command |
| Partitions | 9,226 applicants: 100 dev, 9,126 eval | partitions summary |
| Groq tokens for 1 letter (low reasoning, uncapped) | 616 in, 481 out (294 of them reasoning), 1,097 total, 1,854 ms | real call 4 |
| Gemini at max_tokens 400 | `finish_reason=length`, no content, 896 total tokens | real call 5 |
| Letters generated per writer | **0, PENDING CR-02** | |
| Malformed rate, retry rate, latency p50/p95, `generation_stats.json` | **PENDING CR-02** (code ready and tested) | |
| List-price cost | **PENDING** (`pricing:` is null, filled in at Step 8 per §8.5). Actual cost is ₹0 on the free tier (DEC-13). | |

One letter is not a sample, so these token numbers are single observations. They only show that 400 cannot work. The BUILD_PLAN §2.1 estimate (about 850 tokens per letter) is already exceeded by one Groq letter at low reasoning (1,097).

## Change request CR-02 (for the orchestrator, then architect, reviewer and Vishnu)
**Problem.** ARCHITECTURE §6.1 fixes `max_tokens = 400`, written when the Groq model was `llama-3.3-70b-versatile`, a non-reasoning model. Task 0.5 replaced it with `openai/gpt-oss-120b`, and the Gemini choice is `gemini-3.5-flash`. Both are reasoning models whose hidden reasoning tokens count against `max_tokens`. At 400, **both writers produce no letter** (real calls 2, 3 and 5). Every letter would end as `malformed_output` after 2 calls, wasting quota. I did not change the frozen value.

**Options.**
| | change | effect |
|---|---|---|
| **A (recommended)** | Per-provider generation settings: `max_tokens: 1200` and `reasoning_effort: low` for both providers. The 150-word limit stays enforced by prompt rule 8 and verifier R8. This needs about 6 lines: 2 config keys per provider, passed through in `generate`, and the provider's `max_tokens` used if present. | Works on Groq (call 4: 481 tokens needed, so 1,200 is about 2.5× headroom). Gemini at low effort is **unmeasured**: it needs 1 call to confirm. Tokens per letter ≈ 1,100 (Groq, measured once), not the 850 estimate, so the §2.1 token budget and DEC-15 arithmetic rise by about 30%. |
| B | Raise only `max_tokens` (for example 1,500), with default reasoning effort. | Simpler, but medium reasoning uses more tokens per letter, and the amount is unmeasured. That is the worse choice on Groq, where TPD binds. |
| C | Switch to non-reasoning models. | Groq's listed production models (`gpt-oss-120b`, `gpt-oss-20b`, `qwen/qwen3.8-27b`) look like reasoning models too (unverified). It needs a new Task 0.5 check and may not exist on the free plans. |

Also decide: should the generation settings (max_tokens, reasoning_effort) be part of the cache identity? With A done before any letter is cached, the current key `(applicant_id, writer, PROMPT_VERSION)` is enough. My recommendation is to bump `PROMPT_VERSION` if these settings ever change after letters exist.

## Vishnu: please run (after CR-02 is decided and applied)
1. **Console limits (for DEC-15):**
   - Groq console limits page for `openai/gpt-oss-120b`: RPM, RPD, TPM, **TPD**.
   - AI Studio rate-limit page for `gemini-3.5-flash`: RPM, RPD, TPM.
   - Replace the PENDING values in `configs/default.yaml` (`writer.providers.*`).
2. **Smoke runs (Task 5.2), 5 calls each.** I can run these myself once CR-02 is applied, if the orchestrator prefers:
   `python -m verireason.writer.batch --writer gemini --n 5` and `python -m verireason.writer.batch --writer groq --n 5`
3. **20 Groq letters (Task 5.4):** `python -m verireason.writer.batch --writer groq --n 20` (resumes from the 5).
4. **Long generation (Task 5.5, DEC-12 floor).** These are resumable. Rerun each day until done; the batch prints "daily budget reached ... rerun tomorrow" when it pauses:
   ```
   python -m verireason.writer.batch --writer groq --n 300
   python -m verireason.writer.batch --writer gemini --n 300
   python -m verireason.writer.batch --stats      # writes results/writer/generation_stats.json
   ```
   Then paste the `--stats` output. Continue to `--n 1000` in the background if the quota allows (DEC-12 B).
5. **Pricing for DEC-13 (Step 8):** list prices with source URL and date, and the USD→INR rate. Until then `cost_list_price_inr_per_1000` is null.

## Assumptions (please confirm)
- **`--n` counts applicants, dev included.** The first 100 in sample order are the dev partition, so the 300 floor gives 100 dev + 200 eval letters per writer. If the floor should mean 300 *eval* letters, run `--n 400`; the code needs no change.
- **The daily budget uses UTC days.** If a provider resets at another hour, its 429s still stop the run safely, and the uncached applicant is retried later.
- **Throttle placeholders are not measured.** These are conservative guesses: Gemini rpm 5, rpd 20 (the §2.1 community figure); Groq rpm 20, tpd 100,000. Groq rpd 1,000 and tpm 8,000 come from the Task 0.5 headers.
- **Possible conflict with ARCHITECTURE §10.** §10 says providers receive "no IDs other than a synthetic application reference". The approved Step 3 engine sets `application_ref = request_ref = SK_ID_CURR`, so the Kaggle applicant ID goes to Google and Groq and appears in the letter text. It is a public, anonymised dataset ID, but it is not synthetic. I left the engine unchanged (out of scope); the orchestrator should decide whether this needs a fix. Per DATA_PLAN §5, letter files live under `artifacts/` (git-ignored). The sample letters below have the reference redacted.

## Sample letters (real gated reasons, first applicant in sample order; reference redacted)
Reasons: `credit_bureau_score`, `documents_verification`, `loan_vs_income`, all specific.

**Groq `openai/gpt-oss-120b`** (diagnostic call 4, with max_tokens 1500 and reasoning_effort low, i.e. CR-02 option A-like settings, **not** the frozen 400; not cached):
```
Dear Applicant,

We regret to inform you that your loan application (ref <ref>) has been declined. The decision was based on information received from external credit information sources. The documents and contact details you provided were also a factor. Providing all requested documents and up-to-date contact details completes your application. The size of the loan and its repayments compared with what you earn and the price of the goods was another consideration. A smaller loan amount lowers the repayments compared with what you earn.

If you wish to discuss this decision, please contact the Grievance Redressal Officer, Example Finance Ltd, at grievance@example-finance.example.
```
families_cited: credit_bureau_score, documents_verification, loan_vs_income (102 words). Tips copied verbatim, reasons in order, grievance contact exact.

**Gemini `gemini-3.5-flash`: PENDING.** No letter was produced at max_tokens 400 (call 5). For comparison, the **template letter** for the same applicant (no API, 114 words):
```
Dear Applicant,

Example Finance Ltd is unable to approve your application, reference <ref>, at this time.

The main factors in our assessment were:
- Information received from external credit information sources.
- The documents and contact details you provided.
- The size of the loan and its repayments compared with what you earn and the price of the goods.

Steps that may help a future application:
- Providing all requested documents and up-to-date contact details completes your application.
- A smaller loan amount lowers the repayments compared with what you earn.

To ask about or challenge this decision, please contact the Grievance Redressal Officer, Example Finance Ltd, at grievance@example-finance.example.

Yours sincerely,
Example Finance Ltd
```

## Deviations from plan
- **Real runs not done:** 5.2 smoke, 5.4's 20 Groq letters and 5.5 generation are blocked by CR-02 (above).
- **Signatures:**
  - `render_template(w, template)` and `build_messages(w, max_words)` take the template dict and max_words explicitly, instead of only `w`. This avoids hidden global config.
  - `LLMClient(provider_cfg, writer_cfg, api_key, ...)` takes the writer settings and key explicitly, so the tests never read `.env`.
- **Additions beyond the plan:**
  - `rpd` is enforced next to `tpd` in the daily stop.
  - `LLMResult` gains `model_id`, `n_calls` and `finish_reason`.
  - Rows gain `partition`, `model_requested`, `raw_text`, `n_calls`, `finish_reason` and `created_at`.
- **Config key name:** the config uses the existing key `key_env`, not `api_key_env` as written in BUILD_PLAN 5.4. Step 0 already used `key_env`, and I kept it.

## Notes for later steps
- **Step 6, R1 on the template (invariant C12).** The labels of `existing_debt` ("the credit and debt recorded in your name at the credit bureau") and `loan_vs_income` ("the size of the loan ...") contain **none of their own aliases** (`loan size`, `loan amount`, ...). So R1 `missing_reason` will fail on template letters stating them unless the aliases or labels are aligned. Checked with a word-boundary regex over the real taxonomy; every other family, group and generic label contains an alias.
- **Step 6, R4.** The `repayment_history` tip "... builds a **good** repayment record." puts a polarity cue ("good") in the same sentence as the alias "repayment". Templates and LLM letters that copy it verbatim may trip R4.
- **Step 6/7:** read `families_cited` and `letter` from the cache rows. Malformed and timeout rows have `letter: null` and should count as fallbacks.
- **Step 8:**
  - The service maps `LLMResult.error` to the template fallback.
  - Other API errors (401, 5xx, non-schema 400) are raised by the client, so the service must catch them.
  - Groq's schema 400 reports no token usage, so those calls are recorded with 0 tokens (unknown true cost). *(Superseded by CR-02: they are now charged an estimate.)*
- **DEC-15 arithmetic should use about 1,100 tokens per Groq letter (one measurement), not 850.** *(Superseded: see the measured 20-letter mean below.)*

---

## CR-02 implementation (2026-12-07, architecture v1.2, D-008)

Spec: `docs/architecture/CR-02-writer-reasoning-tokens.md` revision 3.

### What changed
| file | change |
|---|---|
| `configs/default.yaml` | `writer.max_tokens` removed. Each provider now has `max_tokens: 1200` and `reasoning_effort`: `low` for Groq, and `minimal` for Gemini (the CR fallback, after `low` timed out; see below). |
| `verireason/writer/llm_client.py` | The provider's `max_tokens` and `reasoning_effort` are sent with every call.<br>Groq 400 `json_validate_failed` whose `failed_generation` starts "max completion tokens reached" **or is empty** → `finish_reason="length"`. Any other schema 400 → `None`.<br>Every schema 400 is charged `tokens_in + max_tokens`, where `tokens_in` is the first available of: the client's last measured value, the last cached row's value, `max_tokens`. The same total goes into the throttle window and the next-call estimate. `LLMResult.tokens_estimated = True`. |
| `verireason/reasons/engine.py` | `new_letter_ref()` returns 10 digits from `secrets`, with the stored-ref rule in its docstring.<br>`to_writer_input(r, cfg, letter_ref)` sets `application_ref = letter_ref` and replaces `request_ref` with it in `numbers_allowed`. |
| `verireason/writer/batch.py` | `make_letter_refs` is the only batch caller of `new_letter_ref`; it redraws on collision.<br>`load_letter_refs` keeps `artifacts/letters/letter_refs.parquet`: exclusive `"xb"` create (reads the file on `FileExistsError`), and append-only extension via a temp file and `os.replace`.<br>Rows gain `letter_ref`, `gen_settings` (model, temperature, max_tokens, reasoning_effort) and `tokens_estimated`. `model_requested` is removed.<br>`check_cache` refuses another `gen_settings` and any row whose `letter_ref` is not the stored one.<br>`check_no_local_id` is a runtime guard (`raise`, not `assert`) that runs before every `client.generate`; it covers `request_ref` and `applicant_id`.<br>The last cached row's `tokens_in` is passed to `generate`.<br>Stats gain `n_rows_tokens_estimated` and `gen_settings`. |
| `scripts/check_llm_limits.py` | `call_once` reads `provider_cfg["max_tokens"]` and sends `reasoning_effort`. |
| `tests/test_llm_client.py` | 25 tests (+5): request carries `max_tokens 1200` and `reasoning_effort`; cap-hit 400 → length + estimate (fallback to `max_tokens`); empty 400 → length; other 400 → None; estimate from the cached row; estimate from the client's last measured value; estimated tokens count in the throttle. |
| `tests/test_batch.py` | 26 tests (+13). Covered: `gen_settings` refusal (4 cases, including temperature); the provider sees the stored ref, never the applicant id; both writers share a ref; a retried applicant reuses its ref; refs created twice are identical; extension keeps old refs; collision is redrawn; a cached row with another ref is refused; the runtime guard; the cached `tokens_in` hint; estimated tokens count in the daily stop. |
| `tests/test_engine.py` | Line 191 now uses the passed `letter_ref`. New: the serialised WriterInput holds neither `"req-ref-x"` nor `"app-7"`; `new_letter_ref` gives 10 digits. |

### Commands and real outputs
Tests and lint (run once, at the end):
```
pytest -q                 -> 292 passed in 73.92s
ruff check .              -> All checks passed!
ruff format --check .     -> 71 files already formatted
```
Check-script config read (no API call):
```
gemini 1200 minimal / groq 1200 low / 'max_tokens' in cfg['writer'] -> False
call_once reads provider_cfg["max_tokens"] and sends reasoning_effort=provider_cfg -> True True
```
**Mutation self-check** (CR §4 step 2). Each mutant ran alone on a scratchpad copy, with `pytest -x`. Afterwards the copy matched the repo (`diff -r --strip-trailing-cr` → "copy restored").
```
KILLED   (a) max_tokens from old global key     1 failed
KILLED   (b) reasoning_effort not sent          1 failed
KILLED   (c) other gen_settings accepted        1 failed, 8 passed
KILLED   (d) application_ref = request_ref      1 failed, 9 passed
KILLED   (e) ref regenerated per call           1 failed, 2 passed
KILLED   (f) cap-hit 400 not truncation         1 failed, 6 passed
KILLED   (g) Groq 400 charged 0 tokens          1 failed, 6 passed
KILLED   (h) empty 400 not truncation           1 failed, 7 passed
KILLED   (i1) refs overwritten on create        1 failed, 2 passed
KILLED   (i2) refs rebuilt on extension         1 failed, 16 passed
```
Mutant (d) against `tests/test_batch.py` alone, to show that the runtime guard also kills it:
```
verireason\writer\batch.py:166: RuntimeError
19 failed, 7 passed
```

**Gemini confirm call** (CR §4 step 3): `python -m verireason.writer.batch --writer gemini --n 1`
- At `reasoning_effort: low`:
  ```
  1/1 gemini-p1-351926 timeout finish=None tokens=0+0 latency_ms=60453.0 calls=1
  ```
  The row (letter_ref 1384493814, gen_settings {gemini-3.5-flash, 0.2, 1200, low}, error timeout, created 2026-12-07T05:47:09Z) was saved to the scratchpad as evidence and deleted from the cache. Gemini was then set to `minimal`.
- At `reasoning_effort: minimal`:
  ```
  1/1 gemini-p1-351926 timeout finish=None tokens=0+0 latency_ms=60266.0 calls=1
  ```
  Row: error timeout, created 05:48:27Z. Saved and deleted.

**Second failure → stopped, back to the architect.** I did not raise `timeout_s` or the cap, and made no further Gemini calls. The empty Gemini cache folder and its `CURRENT.json` key were removed.

This is a **timeout, not a truncation**: the provider did not answer within `writer.timeout_s = 60`. For comparison, real call 5 (cap 400, default effort) answered in 2,920 ms. I cannot tell from 2 calls whether the cause is the larger cap or effort setting, or a slow service at that moment. Candidate next moves, for the architect: one more confirm call later the same day at `low` (a transient check); a higher `timeout_s`; or a call without `reasoning_effort` at cap 1,200, to isolate the parameter. Each costs 1 call. Gemini calls spent so far: 1 (round 1) + 2 (now) = 3.

**Groq smoke** (Task 5.2): `python -m verireason.writer.batch --writer groq --n 5`
```
1/5 groq-p1-351926 ok finish=stop tokens=620+382 latency_ms=1469.0 calls=1
2/5 groq-p1-195454 ok finish=stop tokens=556+378 latency_ms=1297.0 calls=1
3/5 groq-p1-120263 ok finish=stop tokens=541+229 latency_ms=984.0 calls=1
4/5 groq-p1-430304 ok finish=stop tokens=566+395 latency_ms=1391.0 calls=1
5/5 groq-p1-220485 ok finish=stop tokens=594+300 latency_ms=875.0 calls=1
```
**Pass:** 5/5 have `error is None` and `finish_reason = stop`.

**Headroom rule (D-008):** no truncation, and the max smoke `tokens_out` is 395 ≤ 720, so Groq stays at `max_tokens` 1,200 with no change.

The runtime privacy guard ran before every call and did not raise. Every row's `letter_ref` equals `letter_refs.parquet`: this is checked by `check_cache` on the resume below, and by the script further down.

**Groq 20 letters** (Task 5.4): `python -m verireason.writer.batch --writer groq --n 20`. It resumed from the 5 cached letters, so the first 5 were not called again.
```
6/20 groq-p1-177889 ok finish=stop tokens=601+345 latency_ms=1610.0 calls=1
7/20 groq-p1-244678 ok finish=stop tokens=612+461 latency_ms=1703.0 calls=1
8/20 groq-p1-311971 ok finish=stop tokens=595+352 latency_ms=1140.0 calls=1
9/20 groq-p1-207868 ok finish=stop tokens=622+328 latency_ms=1547.0 calls=1
10/20 groq-p1-114232 ok finish=stop tokens=596+366 latency_ms=1406.0 calls=1
11/20 groq-p1-271009 ok finish=stop tokens=602+320 latency_ms=985.0 calls=1
12/20 groq-p1-417606 ok finish=stop tokens=606+272 latency_ms=1437.0 calls=1
13/20 groq-p1-318984 ok finish=stop tokens=595+377 latency_ms=1407.0 calls=3
14/20 groq-p1-144335 ok finish=stop tokens=631+355 latency_ms=1281.0 calls=1
15/20 groq-p1-131381 ok finish=stop tokens=590+432 latency_ms=1375.0 calls=1
16/20 groq-p1-170059 ok finish=stop tokens=649+328 latency_ms=2000.0 calls=1
17/20 groq-p1-283579 ok finish=stop tokens=620+333 latency_ms=1344.0 calls=1
18/20 groq-p1-292955 ok finish=stop tokens=571+247 latency_ms=797.0 calls=1
19/20 groq-p1-368212 ok finish=stop tokens=591+320 latency_ms=1141.0 calls=1
20/20 groq-p1-154045 ok finish=stop tokens=571+382 latency_ms=1031.0 calls=1
```
Every row logs `model_id`, `gen_settings`, `letter_ref`, tokens, latency, `n_calls` and `finish_reason`. Letter 13 took 3 calls but was charged one prompt (595), so its 2 extra calls were 429s, which carry no tokens. Groq rate-limited once even though the client-side tpm throttle is set to 8,000. One possible reason is that Groq counts the reserved `max_tokens` against TPM (CR §1.5 calls this UNVERIFIED); 1 event is not enough to tell.

`python -m verireason.writer.batch --stats` → `results/writer/generation_stats.json` (Groq only):
```
n_rows 20, n_letters 20, n_dev 20, n_eval 0, malformed_rate 0.0, timeout_rate 0.0,
retry_rate 0.1, n_truncated 0, n_rows_tokens_estimated 0, api_calls 22,
tokens_in_total 11929, tokens_out_total 6902, tokens_per_row_mean 941.55,
latency_ms_p50 1359.5, latency_ms_p95 1717.85, wall_clock_days 1,
gen_settings {openai/gpt-oss-120b, 0.2, 1200, low}, model_ids_reported [openai/gpt-oss-120b],
cost_actual_inr 0.0, cost_list_price_inr_per_1000 null (pricing PENDING)
```
Content and privacy check over the 20 cached rows (script output):
```
refs table rows 9226 unique 9226
letters with letter_ref in text and no applicant id: 17 / 20     (the other 3 omit the ref; 0 contain an applicant id)
words min/max 54 132 over 150: 0
max tokens_out 461 partitions {'dev': 20}
grievance contact present: 20
```
`families_cited` equals the stated reason ids, in order, in all 20 rows (printout of stated vs cited).

### Results
| item | Groq `openai/gpt-oss-120b` | Gemini `gemini-3.5-flash` |
|---|---|---|
| letters (rows) | 20 (all dev partition) | 0, BLOCKED (2 timeouts) |
| smoke pass (error None, finish stop) | 5/5 | 0/1 at `low`, 0/1 at `minimal` |
| tokens per letter, mean | 941.55 (596.45 in + 345.1 out) | — |
| max tokens_out | 461 (cap 1,200) | — |
| latency p50 / p95 | 1,359.5 / 1,717.85 ms | 60,453 and 60,266 ms (timeouts) |
| retry rate | 0.1 (2 × 429 on one letter) | — |
| truncated / estimated-token rows | 0 / 0 | — |

**BUILD_PLAN §2.1 arithmetic** using the measured Groq mean of 941.55 tokens per letter. 429 retries cost no tokens, so the mean already includes the retries seen. Groq TPD is still PENDING, so two illustrative values:
- **TPD 100,000** (config placeholder): ≈ 106.2 letters/day. The 300 floor takes ≈ 2.82 days; 1,000 letters take ≈ 9.42 days.
- **TPD 200,000:** ≈ 212.4 letters/day; 300 in ≈ 1.41 days; 1,000 in ≈ 4.71 days.
- N = 1,000 fits the 10-day rule if TPD ≥ ≈ 94,155. This replaces the CR's 1,100-token estimate (≥ 133K) with the measured mean.
- I did not edit BUILD_PLAN.md (the architect's file). The orchestrator or architect should copy these numbers in once TPD is known.

### Sample letters (Groq, real gated reasons, refs shown)
**Letter 3** (`credit_bureau_score` specific + `credit_history` **coarse**; letter_ref 1035626819; 541 + 229 tokens; 984 ms; 54 words):
```
Dear Applicant,

We regret to inform you that your loan application (reference 1035626819) has been declined. The decision was based on information received from external credit information sources and your credit history. If you wish to discuss this decision, please contact the Grievance Redressal Officer, Example Finance Ltd, at grievance@example-finance.example.

Sincerely,
Example Finance Ltd
```
families_cited: credit_bureau_score, credit_history

**Letter 15** (`loan_vs_income` + `repayment_history`, both specific; letter_ref 1054719771; 590 + 432 tokens; 1,375 ms; 96 words):
```
Dear Applicant,

We regret to inform you that your loan application has been declined. The decision was based on two factors:

1. The size of the loan and its repayments compared with what you earn and the price of the goods.
A smaller loan amount lowers the repayments compared with what you earn.

2. Your record of repaying past loans on time.
Paying every instalment on or before its due date builds a good repayment record.

If you wish to discuss this decision, please contact the Grievance Redressal Officer, Example Finance Ltd, at grievance@example-finance.example.

Reference: 1054719771
```
families_cited: loan_vs_income, repayment_history

There is no Gemini sample: Gemini produced no letter (blocked, see above).

### Deviations
- ~~Gemini `reasoning_effort` left at `minimal`~~: **restored to `low`** (the CR primary setting) before any Gemini letter was cached. See "Gemini rerun".
- **The runtime guard also checks `applicant_id`,** not only `request_ref`. In the batch they are equal; for the service it is stricter.
- **The throttle's next-call estimate is set from a charged 400 as well,** not only from a measured call. Without this, the estimated tokens sat in the window but never made the retry wait (a test caught it).

### Notes for later steps
- **Step 6, R5:** Groq letters number their reasons ("1.", "2." in letter 15). Those digits are not in `numbers_allowed`, so R5 will flag them. Real LLM behaviour; decide in Step 6 whether list markers count as numbers.
- **Step 6:** 3 of 20 letters omit the reference. No rule requires it (R8 requires only the grievance contact), so this is noted, not a failure.
- **Step 6, R4:** letter 15 copies the "builds a **good** repayment record" tip verbatim next to the alias "repayment" (see the earlier note).
- **Step 8:** the service handler must create the `letter_ref` (regenerate once on `IntegrityError`) and run the same `check_no_local_id` guard (`verireason/writer/batch.py`).
- **Gemini quota accounting:** the daily stop counts only cached rows. Timeouts at 60 s are cached as rows (they count toward rpd), but rows deleted by hand do not. Today 3 Gemini calls were spent outside the cache.

### Gemini rerun (2026-12-07, after the orchestrator's diagnostics)
**Orchestrator's 3 diagnostic calls** (run by the orchestrator, not by me; `gemini-3.5-flash`, max_tokens 1200, outputs as reported to me). All returned `finish_reason=stop`:
| call | settings | latency |
|---|---|---|
| D1 | no `reasoning_effort` | 3,276 ms |
| D2 | `reasoning_effort=low` | 2,969 ms |
| D3 | `json_schema` + `low` | 1,793 ms |

So the two 60 s timeouts were transient. This is CR-02 §4's own "retry `low` later" path, not a design change. Gemini was restored to `reasoning_effort: low` in config; `timeout_s` stays 60.

**Confirm call:** `python -m verireason.writer.batch --writer gemini --n 1`
```
1/1 gemini-p1-351926 ok finish=stop tokens=519+191 latency_ms=4235.0 calls=1
```
**Smoke (Task 5.2):** `python -m verireason.writer.batch --writer gemini --n 5`
```
gemini: 1 cached, 4 to write, target n=5
2/5 gemini-p1-195454 ok finish=stop tokens=452+145 latency_ms=12109.0 calls=1
3/5 gemini-p1-120263 ok finish=stop tokens=437+117 latency_ms=14516.0 calls=1
4/5 gemini-p1-430304 ok finish=stop tokens=462+179 latency_ms=13078.0 calls=1
5/5 gemini-p1-220485 ok finish=stop tokens=492+197 latency_ms=2015.0 calls=1
```
- **Pass:** 5/5 have `error is None` and `finish_reason = stop`.
- There were no timeouts, so the "retry once, then 120 s" fallback was not needed.
- **Headroom rule (D-008):** no truncation, and max `tokens_out` is 197 ≤ 720, so Gemini stays at `max_tokens` 1,200.

**Stats** (`--stats`, Gemini block): n_rows 5, n_letters 5, malformed 0.0, retry 0.0, truncated 0, estimated 0, api_calls 5, tokens 2,362 in + 829 out, **638.2 tokens per letter**, latency p50 **12,109 ms**, p95 **14,228.4 ms**, gen_settings {gemini-3.5-flash, 0.2, 1200, low}, model_ids [gemini-3.5-flash].

Three of the 5 letters took 12–15 s. That is well under 60 s, but far slower than Groq (p50 1.36 s). The timeout margin is real but not huge; watch it in the 300 run.

**Checks** (script over the 5 rows): refs match `letter_refs.parquet`: True; same ref and applicant as the Groq rows: True; applicant id in text: 0; ref in text: 5/5; words [110, 68, 59, 96, 92]; grievance contact: 5/5.

**Gemini sample** (same applicant as Groq letter 1; letter_ref 1384493814; 519 + 191 tokens; 4,235 ms; 110 words):
```
Dear Customer,

Thank you for your application 1384493814 to Example Finance Ltd. We regret to inform you that your application was rejected. The main factors in the assessment were information received from external credit information sources, the documents and contact details you provided, and the size of the loan and its repayments compared with what you earn and the price of the goods.

Providing all requested documents and up-to-date contact details completes your application. A smaller loan amount lowers the repayments compared with what you earn.

If you wish to raise a query or complaint, please contact the Grievance Redressal Officer, Example Finance Ltd, at grievance@example-finance.example.

Sincerely,
Example Finance Ltd
```
families_cited: credit_bureau_score, documents_verification, loan_vs_income

**Gemini budget note:** RPD binds, not tokens (CR §1.5), so letters/day = RPD ÷ (1 + retry rate). That still needs AI Studio's RPD. Gemini calls today: 1 in round 1, 2 timeouts and 5 letters by me, and 3 diagnostics by the orchestrator, so 11 in total.

**Tests:** `pytest -q` → 292 passed in 67.63s (run once, after the rerun).

### Vishnu: please run (updated)
1. **Console limits (for DEC-15):**
   - Groq `openai/gpt-oss-120b`: RPM, RPD, TPM, **TPD**.
   - AI Studio `gemini-3.5-flash`: RPM, RPD, TPM.
   - Put them in `configs/default.yaml` in place of the PENDING values (Gemini rpd 20 and rpm 5 are placeholders).
2. **Groq floor (Task 5.5).** Resumable; rerun daily until it prints the target:
   `python -m verireason.writer.batch --writer groq --n 300` (20 cached; about 280 new letters, ≈ 264K tokens at the measured mean)
3. **Gemini floor (Task 5.5):** `python -m verireason.writer.batch --writer gemini --n 300` (5 cached; about 295 new; pauses at the daily RPD and resumes the next day).
4. **Stats:** `python -m verireason.writer.batch --stats`, then paste `results/writer/generation_stats.json`.
5. **Pricing for DEC-13 (Step 8):** list prices with source URL and date, and the USD→INR rate.
6. **Assumption still open:** `--n` counts applicants with dev first, so 300 = 100 dev + 200 eval. Use `--n 400` if 300 eval letters are wanted.

---

## Review fixes (round 1, `docs/reviews/step-05-round-1.md`)

### Round 1 fixes
| finding | status | how / evidence |
|---|---|---|
| R1-01 [MAJOR] truncation lost on a recovered retry | **fixed** | `LLMResult.n_truncated_calls` is incremented per call: on a 200 with `finish_reason="length"` and on a Groq cap-hit or empty 400. It is stored on every row. `finish_reason` is documented as the final call's. `writer_stats.n_truncated` now counts rows with `n_truncated_calls > 0`, plus `n_truncated_calls_total`. Tests: Gemini length → valid (n=1, final "stop"); Gemini length twice (n=2, final "length"); Groq cap-hit → valid (n=1); non-cap 400 (n=0); a recovered truncation in batch stats; a known-rows stats case. Mutants killed: 200 path not counted, cap-hit not counted, stats counting only the final "length". |
| R1-02 [MAJOR] writer-side vs verifier-side fixes before 5.5 | **not changed: Vishnu's decision** | As instructed, the prompt (`p1`) and `taxonomy.yaml` are untouched. **The 300-letter runs should wait for this decision:** a writer-side choice invalidates the cache. |
| R1-03 [MINOR] 6 surviving mutants | **fixed** | New tests: an exclusive-create race (`Path.exists` monkeypatched to lie, table unchanged); an extension draw that collides with an existing ref is redrawn; a guard leak via `numbers_allowed` only; a 429 counts against rpm (sleeps `[1, 59.0]`); `client.client.timeout == 60`; the R1-01 tests. All 6 reviewer survivors are now killed (output below). The first run left `finish_reason` forced to "stop" alive; the Gemini length-twice test was added and kills it (`1 failed, 30 passed`). |
| R1-04 [MINOR] cache identity misses prompt config | **fixed** | `gen_settings` gains `system_prompt_sha256`, the sha256 of `prompts.system_message(lender_name, grievance_contact, max_words)` (new helper, also used by `build_messages`; snapshot unchanged, 4 passed). Test: changing `max_words`, `grievance_contact` or `lender_name` makes the cache refuse to resume, with 0 calls. |
| R1-05 [MINOR] concurrent extension of `letter_refs.parquet` | **fixed (documented)** | Took the reviewer's documented option. The `load_letter_refs` docstring states the limit (detected by `check_cache`, not silent) and the rule. Run-queue rule: **after a new reasons run, start one writer first, and the second only once the first has begun writing.** With today's table (9,226 refs, complete), no extension happens. |
| R1-06 [MINOR] meaning of the `--n` floor | **not changed: Vishnu's decision** | Still open (item 6 above). |
| R1-07 [MINOR] calls of a run ending `rate_limited` are uncounted | **fixed (documented)** | The `writer_stats` docstring states that `api_calls` and `retry_rate` are lower bounds: letters that ended `rate_limited` are not cached, and diagnostic calls are outside the cache. On 2026-12-07, Gemini had 11 calls made against 5 cached rows (see "Gemini rerun"). |
| R1-08 [SUGGESTION] honour `retry-after`; reserve `max_tokens` in the throttle | **rejected for now** | A 429 storm only stops the run, which is safe and resumes from the cache. One event in 22 calls is too little evidence to tune for; revisit if the 300 run stops on 429s. |
| R1-09 [SUGGESTION] split `generate()` | **accepted** | `generate()` now reads: call → classify → retry or return. The work moved to `call_api`, `charge`, `record_schema_400`, `record_completion` and a `CallTally` dataclass (no closure). The 25 existing client tests passed unchanged after the refactor. |

### Cache migration (needed by R1-01 and R1-04)
The 25 cached rows (Groq 20, Gemini 5) predate the two new fields, so `check_cache` would refuse them. Rather than spend 25 calls regenerating, they were migrated in place by a scratchpad script. Backups are in the scratchpad (`cache_backup_r1/`).
- **`n_truncated_calls = 0`.** Shown safe first: every row finishes `stop`, has `tokens_estimated` 0 and `error` None. The only multi-call row (Groq letter 13, `n_calls` 3) carries a single prompt charge (595 tokens in), so its extra calls were 429s, not cut calls.
- **`system_prompt_sha256`** is computed from the config. `git diff HEAD -- configs/default.yaml` shows no change to `max_words`, `lender_name`, `grievance_contact` or `temperature` since generation.
- The script asserted that each row's old settings equal the new ones on the shared keys, then re-ran `check_cache`:
```
groq 20 rows migrated; check_cache OK; sha 875db1a0da2c
gemini 5 rows migrated; check_cache OK; sha 875db1a0da2c
--stats: gemini 5 n_truncated 0 calls_total 0 tokens/row 638.2 | groq 20 n_truncated 0 calls_total 0 tokens/row 941.55
```

### Commands and outputs (no API calls in this round)
```
pytest tests/test_llm_client.py tests/test_batch.py tests/test_prompts.py -q -> 68 passed
pytest -q                 -> 305 passed in 68.53s
ruff check .              -> All checks passed!
ruff format --check .     -> 71 files already formatted
```
Mutation check on a scratchpad copy. Each mutant ran alone against the 3 touched test files; the copy was restored afterwards (`diff -r --strip-trailing-cr` → "copy restored"):
```
KILLED   R1-01 200-length truncation not counted    1 failed, 66 passed
KILLED   R1-01 Groq cap-hit truncation not counted  1 failed, 66 passed
KILLED   R1-01 stats count only final length        2 failed, 65 passed
SURVIVED finish_reason forced to stop               67 passed      -> test added, rerun: 1 failed, 30 passed
KILLED   xb -> wb                                   1 failed, 66 passed
KILLED   extension ignores taken refs               1 failed, 66 passed
KILLED   guard ignores numbers_allowed              1 failed, 66 passed
KILLED   429 not in rpm window                      1 failed, 66 passed
KILLED   timeout not passed to SDK                  1 failed, 66 passed
KILLED   prompt hash dropped from gen_settings      4 failed, 63 passed
```

### Vishnu: please run (after round 1)
**Before** any 300-letter run, answer R1-02 (writer-side or verifier-side fixes) and R1-06 (`--n 300` or `--n 400`). Then run items 1–6 of the list above. When the reasons file changes, follow the R1-05 rule.

---

## Post-approval fix: 5xx retry (after commit c98aac1)

**Trigger.** The real run `python -m verireason.writer.batch --writer gemini --n 400` (log: `results/runs/step05_gemini_400.log`) printed `gemini: 5 cached, 395 to write, target n=400`. It then crashed on its first new call with `openai.InternalServerError: Error code: 503` and exited 1. The client backed off only on 429; every 5xx was raised. The cache held its 5 rows; no row was lost.

**Fix.**
- `llm_client.py`: `RETRYABLE_STATUS = (429, 500, 502, 503, 504)`. One `except (RateLimitError, InternalServerError)` branch backs off 1, 2, 4, 8 s with **one shared count** (`writer.max_retries`). After the cap it returns `error="rate_limited"` (last refusal was a 429) or the new `error="server_error"`. Any other 5xx (for example 501) is still raised.
- `batch.py`: on `rate_limited` or `server_error`, the batch stops with no traceback and prints `<writer>: provider still failing (<error>) after every backoff; stopped cleanly with N letters cached. Rerun the same command later.` That letter is not cached, so the rerun retries it. Manifest and `CURRENT.json` are written as on any normal end.
- No cache file was touched. No verifier file was touched. No API calls were made.

**Tests** (fake transport):
- `test_5xx_then_success_backs_off_once`, for 500/502/503/504 (4 cases).
- `test_5xx_every_time_gives_server_error_after_max_retries`: sleeps `[1, 2, 4, 8]`, 5 calls.
- `test_429_and_503_share_one_retry_count`.
- `test_other_5xx_is_raised` (501).
- In batch: `test_persistent_server_error_stops_cleanly_and_resumes`. It does not raise, the message is printed, the cache keeps its 2 rows, and the rerun makes only the 3 missing calls.

```
pytest tests/test_llm_client.py tests/test_batch.py -q -> 72 passed
pytest -q                                            -> 313 passed in 109.27s
ruff check .                                         -> All checks passed!
ruff format --check (touched files)                  -> 7 files already formatted
```
**Mutants** (scratchpad copy, each alone, then restored: "copy restored"):
```
KILLED   5xx not retried (crash as before)        6 failed, 66 passed
KILLED   batch does not stop on server_error      1 failed, 71 passed
KILLED   every 5xx retried (status filter off)    1 failed, 71 passed
```
**Vishnu: please run.** Rerun the same command: `python -m verireason.writer.batch --writer gemini --n 400`. It resumes from the 5 cached letters.
