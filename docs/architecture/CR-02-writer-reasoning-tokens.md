# CR-02: Writer token cap for reasoning models, and a synthetic letter reference

| Field | Value |
|---|---|
| Revision | 3: round-2 MINORs (R2-01, R2-02, R2-03) folded in after approval; see §6 Review response |
| Status | **APPROVED**: reviewer round 2 (`docs/reviews/CR-02-round-2.md`) and Vishnu (D-008). Applied to ARCHITECTURE, DATA_PLAN and BUILD_PLAN v1.2 on 2026-12-07 |
| Raised | 2026-12-07, by the builder in Step 5 (`docs/steps/step-05-report.md`, "BLOCKED" status and "Change request CR-02") |
| Frozen architecture | v1.1. This CR would make it **v1.2** |
| Items | **Item 1**: `writer.max_tokens = 400` is too small for reasoning models (blocker). **Item 2**: privacy. Providers receive the Kaggle `SK_ID_CURR`, not a synthetic reference (§10 is violated) |
| Affects | ARCHITECTURE §1.4, §6.1, C11, C13, C14 note, §8.3, §10, §11 R15, §14; BUILD_PLAN §2.1 and Tasks 5.2, 5.3, 5.5, 6.5, 6.6, 7.1–7.4, 8.1, 8.3, 8.5; DATA_PLAN §5; `configs/default.yaml`; `verireason/writer/llm_client.py`, `verireason/writer/batch.py`, `verireason/reasons/engine.py`, `scripts/check_llm_limits.py`; tests in §4 |
| Evidence | Real calls 1–5 in `docs/steps/step-05-report.md` ("Commands run and real outputs"); Task 0.5 headers in `configs/default.yaml`; provider docs cited inline |

Nothing in ARCHITECTURE.md, DATA_PLAN.md or BUILD_PLAN.md changes until the reviewer approves this CR and Vishnu agrees. The change is then logged in `docs/DECISIONS.md` as the next D-number (D-008 at the time of writing).

**How to read the numbers.** *Measured* means a real call in the Step 5 report, copied exactly. *Arithmetic* means derived from measured or published numbers; the formula is shown. *PENDING* means not yet read from the provider console. *Estimate* means a labelled guess. No number here comes from anywhere else.

---

## Item 1: `max_tokens = 400` cannot produce a letter with either writer

### 1.1 Problem

ARCHITECTURE §6.1 freezes `max_tokens = 400`. That value was set when the Groq writer was `llama-3.3-70b-versatile`, a non-reasoning model. Task 0.5 then chose `openai/gpt-oss-120b` (Groq) and `gemini-3.5-flash` (Gemini). Both are **reasoning models**: they produce hidden reasoning tokens before the visible answer, and those tokens count against `max_tokens`.

Measured in Step 5 (same applicant, 3 specific reasons, prompt `p1`):

| call | provider, settings | outcome |
|---|---|---|
| 1 | Groq, `max_tokens 400`, default reasoning | HTTP 400 `json_validate_failed`, no letter |
| 2 | Groq, `max_tokens 400`, default reasoning | 400 `json_validate_failed`, `failed_generation: ""` |
| 3 | Groq, `max_tokens 400`, `reasoning_effort="low"` | 400 `json_validate_failed`, `"max completion tokens reached before generating a valid document"` |
| 4 | Groq, `max_tokens 1500`, `reasoning_effort="low"` | `finish_reason=stop`; **616 tokens in, 481 out, of which 294 reasoning**; 1,097 total; **1,854 ms**; letter of **102 words** that met the contract |
| 5 | Gemini, `max_tokens 400`, default settings | `finish_reason=length`, **empty content**; 511 prompt, 896 total, so **385 hidden thinking tokens** used the whole cap (`completion_tokens` reported as 0) |

So at the frozen value **both writers produce no letter**. Every letter would end as `malformed_output` after 2 calls (C13), burning quota for nothing, and Step 5 cannot finish.

**The two providers report a cap hit differently** [R1-01]. Gemini returns a normal completion with `finish_reason="length"` (call 5). Groq checks the JSON schema on its server, so a cap hit comes back as **HTTP 400 `json_validate_failed`** with no usage and with `failed_generation` starting "max completion tokens reached" (call 3). Today the client sets `finish_reason=None` on that path (`llm_client.py`, 400 branch) and records 0 tokens, so Groq truncations are never counted, and their tokens never reach the daily stop.

Two facts about the providers matter for the fix:
- **Groq** supports `reasoning_effort` = `low`, `medium`, `high` for `openai/gpt-oss-120b`, and warns that its default `max_completion_tokens` "may be too low for complex reasoning" ([Groq reasoning docs](https://console.groq.com/docs/reasoning)). The docs do not say that reasoning tokens count against the cap; calls 3 and 4 show that they do.
- **Gemini** (OpenAI-compatible endpoint) accepts `reasoning_effort` = `minimal`, `low`, `medium`, `high`. For Gemini 3 Flash each value maps to the `thinking_level` of the same name, and "Reasoning cannot be turned off for Gemini 3 or Gemini 4 models" ([Gemini OpenAI compatibility](https://aistudio.google.com/docs/openai)). The page names Gemini 3 Flash, not 3.5 Flash, so **whether `gemini-3.5-flash` accepts `low` is UNVERIFIED**. One call confirms it.

### 1.2 Options

| | change | pros | cons |
|---|---|---|---|
| **A** | Per-provider `max_tokens: 1200` and `reasoning_effort: low`, both in `configs/default.yaml`, passed to the API call. The global `writer.max_tokens` is removed so there is one source of truth. | Measured to work on Groq: call 4 needed 481 output tokens, so 1,200 leaves about 2.5× headroom. Low effort uses the fewest reasoning tokens a provider offers that we can verify, which matters because Groq is token-bound per day. A few lines of code. The 150-word limit is still enforced by prompt rule 8 and verifier R8, so `max_tokens` was never the word limit. | Gemini at `low` is unmeasured (1 call needed). Tokens per letter rise from the 850 estimate to about 1,100 (measured once on Groq), so the §2.1 budget goes up by about 30%. Lower reasoning effort could change letter quality (see 1.3, "Effect on L"). |
| B | Raise `max_tokens` only (for example 1,500), with the default reasoning effort. | One config value; no code change. | Default effort spends more reasoning tokens per letter, by an unmeasured amount. On Groq, where tokens per day bind, that means fewer letters per day. A headroom guess with no measurement behind it. |
| C | Switch to non-reasoning models. | Smallest token use; 400 could stay. | Needs a new Task 0.5 check and a DEC-08 revisit. Gemini 3.x thinking cannot be turned off (source above); only Gemini 2.5 accepts `reasoning_effort="none"`, and its free-tier availability is UNVERIFIED. Groq's listed production models look like reasoning models too (builder's reading, UNVERIFIED). It reopens a decision Vishnu already made. |

A variant of A for Gemini only: `reasoning_effort: minimal` (Gemini-only value). It is the **fallback** if `low` is rejected or still hits the cap in the confirm call, not the default, because Groq does not offer it and it is also unmeasured.

### 1.3 Recommendation: Option A

Reasons: it is the only option with a measured success (call 4), it keeps DEC-08, and it is the cheapest in tokens on the token-bound provider.

Details the builder applies:
- **Config** (`writer.providers.<p>`): `max_tokens: 1200`, `reasoning_effort: low` for both. Remove `writer.max_tokens`.
- **Code** (`llm_client.generate`): `max_tokens=self.provider_cfg["max_tokens"]`, `reasoning_effort=self.provider_cfg["reasoning_effort"]`. The locked `openai==3.62.2` SDK has the `reasoning_effort` parameter; call 4 used it.
- **Groq cap hit = `length`** [R1-01 a, R2-01]. In the 400 branch, when `failed_generation` starts with "max completion tokens reached" **or is empty** (`""`), set `finish_reason="length"`. The empty case is real call 2: a 400 cap with no visible output, almost certainly a cap hit; the code comment cites it. Any other `json_validate_failed` keeps `finish_reason=None`. Then one field means "truncated" for both providers, and `writer_stats.n_truncated` counts both.
- **Groq 400 tokens are charged as an estimate** [R1-01 b, R2-01]. A 400 schema failure reports no usage. The client charges `tokens_out = max_tokens` and `tokens_in` = the first available of: the last measured `tokens_in` of this client; the last cached row's `tokens_in` for this writer (passed in by `generate_batch`); otherwise `max_tokens` (a deliberate over-count, so the first call of a fresh cache is never charged 0). It adds the same total to the throttle window, and the row gets `tokens_estimated: true`. One test per fallback.
  - Why this estimate: for a cap hit the output really did reach `max_tokens`, so it is close; for other schema failures it is an upper bound. An over-count only makes the daily stop pause early, which is the safe direction.
  - Whether Groq actually bills tokens for a 400 is UNVERIFIED; the estimate assumes it does.
  - `generation_stats.json` reports `n_rows_tokens_estimated`, so the measured and estimated tokens can be told apart.
- **No `PROMPT_VERSION` bump.** The prompt text does not change, and no letter is cached yet (Step 5 report: "Letters generated per writer: 0").
- **One settings guard** [R1-07]. Each `letters.jsonl` row stores `gen_settings = {model, temperature, max_tokens, reasoning_effort}`. `generate_batch` refuses a cache whose rows' `gen_settings` differ from the config. This replaces the existing `model_requested` check, so there is one comparison instead of two. It stops a mid-run config edit (a Gemini run lasts weeks) from silently mixing two populations in the 5.5 rates.
- **Pre-agreed headroom rule** [R1-11, R2-03; part of D-008]. Per provider, on the 5.2 smoke letters:
  - if any letter is truncated, set `max_tokens = 2,400` once and rerun that provider's smoke; if it still truncates, raise a new CR;
  - otherwise, if the max `tokens_out` > 720 (0.6 × 1,200), set `max_tokens = min(2,400, ceil(2.5 × max / 100) × 100)`.
  - After a change, record it in the step report, delete that provider's smoke rows (the settings guard would refuse them) and continue **without a new CR**.
  - Why 2,400: a truncated letter's `tokens_out` is the cap, not the demand, so the rule cannot scale from it. The ceiling bounds runaway cost: each Groq 400 is charged `tokens_in + max_tokens`, so at 2,400 one failed letter (2 calls) is estimated at about 2 × (616 + 2,400) ≈ 6.0K tokens, about 3% of a 200K TPD (arithmetic). The §2.1 budget itself uses the measured mean tokens per letter (§4 step 5), not the cap.
- **Effect on L** [R1-08]. `low` was chosen for quota reasons **before any letter existed**, not after seeing L. Less reasoning can plausibly only raise the LLM's error rate L, which works *against* a "Supported" headline, so it does not flatter it. It can make the verifier look more useful (more fallbacks, O6). No effort ablation is run, because of quota. The settings join the pre-registered primary setting in §1.4.
- **Check script** [R1-05]. `scripts/check_llm_limits.py` reads `provider_cfg["max_tokens"]` and also sends `reasoning_effort`, so the "pong" call cannot itself hit `length`.

### 1.4 Replacement text for ARCHITECTURE

**§6.1, the "Settings" bullet.** Replace "- **Settings:** `temperature = cfg.writer.temperature` (0.2), `max_tokens = 400`, no tools. The model ID comes from config (DEC-08)." with:

> - **Settings:** `temperature = cfg.writer.temperature` (0.2), no tools. The model ID comes from config (DEC-08). Per provider, `max_tokens = cfg.writer.providers.<p>.max_tokens` (1,200) and `reasoning_effort = cfg.writer.providers.<p>.reasoning_effort` (`low`) [CR-02].
>   - Both writers are reasoning models, and their hidden reasoning tokens count against `max_tokens`. At 400, neither produced a letter (Step 5: Groq `json_validate_failed`; Gemini `finish_reason=length` with 385 of 400 tokens spent on thinking). One Groq letter at `low` used 481 output tokens (294 reasoning), so 1,200 leaves about 2.5× headroom.
>   - `max_tokens` is a cost and runaway cap, **not** the length limit. The 150-word limit is rule 8 in the prompt and check R8 in the verifier.
>   - **Truncation.** Gemini reports a cap hit as `finish_reason="length"`. Groq reports it as HTTP 400 `json_validate_failed` with `failed_generation` starting "max completion tokens reached" or empty (Step 5 calls 3 and 2); the client maps both to `finish_reason="length"` too. Either way the letter is `malformed_output` and goes to the template, and the count of truncations is reported separately in `generation_stats.json`.
>   - **Tokens on a Groq 400.** No usage is returned, so the call is charged `tokens_in + max_tokens`, where `tokens_in` is the client's last measured value, else the last cached row's, else `max_tokens` (over-count). It is flagged `tokens_estimated: true` and counted by the throttle and the daily stop.
>   - **Headroom rule (D-008).** After the 5.2 smoke: on any truncation, set that provider's `max_tokens` to 2,400 once and rerun its smoke (a further truncation needs a new CR); otherwise, if the max `tokens_out` > 720, set `max_tokens = min(2,400, ceil(2.5 × max / 100) × 100)`. 2,400 bounds the cost of a runaway or failed letter.
>   - Every cached letter row stores `gen_settings = {model, temperature, max_tokens, reasoning_effort}`; a cache with different settings is refused. RESULTS.md states these settings next to L.

**C13, "Key functions".** After `LLMClient(...)` add: "`ProviderCfg` holds `base_url, key_env, model, max_tokens, reasoning_effort, rpm, rpd, tpm, tpd`. `LLMResult` gains `tokens_estimated: bool`."

**§1.4, "Primary setting (fixed in advance)".** Replace the line with:

> **Primary setting (fixed in advance):** τ = 0.8, ε = 0.005, DEC-06 = B, k = 3, `eval.default_writer` (set by DEC-15 before Step 5), and the writer settings `max_tokens = 1,200`, `reasoning_effort = low` (CR-02, chosen for quota before any letter existed).

**§11 R15, mitigation cell.** Append: "Writers run at `reasoning_effort = low` for quota (CR-02). Less reasoning can only plausibly raise L, which works against the headline, and can raise the fallback rate; no effort ablation is run, because of quota."

### 1.5 Replacement text for BUILD_PLAN §2.1 (the estimates, the table total and the illustrative arithmetic)

Replace the two "Estimates" bullets with:

> Estimates:
> - retries ≤ 10% (replaced by measured values after 5.2);
> - **about 1,100 tokens per call**, prompt plus output including hidden reasoning [CR-02]. Measured once on Groq at `reasoning_effort=low`: 616 in + 481 out = 1,097. Gemini at `low` is unmeasured; 1,100 is used for it as an estimate until 5.2. Both are replaced by the measured means after 5.2. A Groq 400 call is charged `tokens_in + max_tokens` (estimate, flagged).

Replace the **total** row of the table with:

> | **total** | | **≈ 1,110–1,210 calls; ≈ 1.22–1.33M tokens** | **same** |

(Arithmetic: 1,110 × 1,100 = 1,221,000; 1,210 × 1,100 = 1,331,000. It was 0.95–1.0M at 850.)

Replace the "Illustrative arithmetic only" block with:

> **Letters per day per provider** [CR-02]. Each letter costs 1.1 calls on average (the ≤ 10% retry estimate), so 1,100 × 1.1 = **1,210 tokens per letter**.
>
> *Groq `openai/gpt-oss-120b`.* RPD = 1,000 and TPM = 8,000 come from the Task 0.5 `x-ratelimit-*` headers. **TPD is PENDING** (Groq console).
> - Requests: 1,000 calls/day ÷ 1.1 = **≈ 909 letters/day**.
> - Tokens per minute: 8,000 ÷ 1,100 = 7.27 calls/min. Over 24 h that is ≈ 10,470 calls/day, so TPM does **not** bind the day; it only paces the run (≈ 7 calls/min).
>   - If Groq reserves the full `max_tokens` against TPM before the call (UNVERIFIED), the pace is 8,000 ÷ (616 + 1,200) = 4.4 calls/min, still ≈ 6,340 calls/day, so the conclusion holds.
> - Tokens per day: **letters/day = TPD ÷ 1,210** (PENDING). For illustration only:
>   - at the Developer-plan base of 200K TPD for this model ([Groq rate limits](https://console.groq.com/docs/rate-limits)), 200,000 ÷ 1,210 ≈ **165 letters/day** (it was ≈ 213 at 850 tokens + 10%);
>   - at the config placeholder of 100,000, ≈ **82 letters/day** (it was ≈ 107).
> - So on Groq, TPD binds before RPD whenever TPD < 1,000 × 1,100 = 1.1M tokens.
> - Days for the full budget: `days = 1.33M ÷ TPD`. At 200K, ≈ 6.7 days; at 100K, ≈ 13.3 days (above the 10-day rule, so the 300 floor applies). N = 1,000 fits the 10-day rule only if **TPD ≥ 133K**. At the floor (≤ 440 calls: 5 + 5 + 330 + 100) the need is ≈ 0.48M tokens, ≈ 2.4 days at 200K or ≈ 4.8 days at 100K.
> - Each truncated Groq letter is charged up to 2 × (616 + 1,200) ≈ 3.6K tokens (2 calls, estimate), so a high truncation rate shows up directly as fewer letters per day.
>
> *Gemini `gemini-3.5-flash`.* **RPD, RPM and TPM are all PENDING** (AI Studio). Gemini publishes no per-day token cap, so requests bind.
> - **letters/day = RPD ÷ 1.1.** At the unverified community figure of 20 RPD: ≈ 18 letters/day; N = 1,000 (≤ 1,210 calls) ≈ 60.5 days; the 5.5 floor (≤ 330 calls) ≈ 16.5 days.
> - The higher token count per letter does not change Gemini's days while RPD binds. It only matters through TPM (calls/min = TPM ÷ 1,100, PENDING).

The "Rule in Task 0.5" block (steps 1–5) is unchanged; it now runs on these numbers.

### 1.6 Effect on DEC-15 (still open)

DEC-15 is not decided here. The CR changes its inputs only:
- Groq's N = 1,000 now needs TPD ≥ 133K (it needed ≈ 100K at 850 tokens).
- Gemini's days are unchanged while RPD binds.
- Both are still blocked on the console limits (Run queue item from the Step 5 report). DEC-15 is put to Vishnu after those are read and the 5.2 smoke runs give measured tokens per letter.

---

## Item 2: providers receive the Kaggle applicant ID, not a synthetic reference

### 2.1 Problem

ARCHITECTURE §10 says the writers "receive no IDs other than a synthetic application reference". The code does not do that:
- `assemble_reasons` is called as `assemble_reasons(ref, ref, ...)` in the batch path (`engine.py`), so `request_ref = applicant_id = SK_ID_CURR`, and `letter_numbers_allowed = [request_ref]`.
- `to_writer_input` sets `application_ref = r.request_ref`.
- So the Kaggle `SK_ID_CURR` goes to Google and Groq in every prompt and appears in the letter text.

**Is this a spec clarification or a code fix?** It is a **code fix to an existing violation of §10**, whose root cause is a **spec inconsistency**: C11 itself says `request_ref` is "applicant_id if given", and C11 never says what `application_ref` is built from. The builder implemented C11 faithfully, and the Step 3 review approved it, so this is not a builder defect. Both the spec and the code change.

**Why it matters here, concretely** [R1-09]. The writers run on free tiers (DEC-13). The Gemini API terms for Unpaid Services say "Google uses the content you submit to the Services and any generated responses to provide, improve, and develop", "human reviewers may read, annotate, and process your API input and output", and "Do not submit sensitive, confidential, or personal information to the Unpaid Services" ([Gemini API terms](https://aistudio.google.com/docs/terms), fetched 2026-12-07). Groq's equivalent terms were not checked (UNVERIFIED).

**Exposure so far.** Task 0.5 sent only a fixed "pong" prompt (`scripts/check_llm_limits.py`), with no applicant data. Step 5's 5 real calls (Groq 4, Gemini 1) each sent the same one applicant's `SK_ID_CURR`. It is a public, anonymised competition ID, so the harm is low. It is still a broken promise, it would matter for a real lender's application numbers, and it must be fixed **before** Task 5.5 sends about 1,000 more.

### 2.2 Options

| | change | pros | cons |
|---|---|---|---|
| **P-A** | A random **synthetic letter reference** `letter_ref` per applicant, made with `secrets`, used as `application_ref` and in `numbers_allowed`. The mapping `applicant_id → letter_ref` is kept locally (batch: one git-ignored table; service: the audit row). | Matches §10 literally. One `WriterInput` per applicant, so the verifier and the template need no change. `Reasons` and the existing `reasons.jsonl` stay valid (no Step 4 rerun). Not derivable from the applicant ID. | The letter shows a synthetic ref, not the lender's own application number; the lender looks it up locally. Every consumer must use the stored ref (rule in 2.3). |
| P-B | Send a fixed placeholder to the LLM, then substitute the real ref locally after generation. | The provider sees no reference at all; the letter carries the real ref. | Two `WriterInput` views (sent vs local), a substitution step and a rule for a mangled placeholder. Changes the prompt, so `p2`. More moving parts. |
| P-C | Deterministic keyed hash, `HMAC(secret, SK_ID_CURR)`, as the ref. | Reproducible without storing a mapping. | Needs a new secret. An **unkeyed** hash is not an option: there are only about 356K IDs, so it is reversible by enumeration. |

### 2.3 Recommendation: P-A

**Generating the ref.**
- `new_letter_ref() -> str` in `verireason/reasons/engine.py` returns `str(secrets.randbelow(9 * 10**9) + 10**9)`: always 10 digits, about 33 bits.
  - Digits only, like the current `SK_ID_CURR`, so the template's "only number is the application reference" test and the future R5 number check treat it exactly as today.
  - 10 digits cannot be confused with a 6-digit `SK_ID_CURR`.
  - `secrets`, not the seeded RNG, because the seeds and sample order are public, so a seeded ref could be mapped back.
- **Collisions are guarded, not assumed away** [R1-03]. Birthday arithmetic, P ≈ n² ÷ (2 × 9×10⁹): about 5.6×10⁻⁵ at 1,000 refs and about 0.47% at 9,226 (the whole rejected test pool). Small, but not negligible, so:
  - batch: refs are drawn until not already in the table's set;
  - service: on an `IntegrityError` for `letter_ref`, regenerate once; a second collision is a 500. With 10,000 rows stored, one new draw collides with P ≈ 10,000 ÷ 9×10⁹ ≈ 1.1×10⁻⁶, so two in a row is ≈ 1.2×10⁻¹² (arithmetic).

**One ref per applicant, shared by everything offline** [R1-02]. Rather than one ref per writer cache row, the batch keeps one table:
- `artifacts/letters/letter_refs.parquet` with columns `applicant_id, letter_ref`, made by `make_letter_refs(applicant_ids) -> pd.DataFrame`, next to `partitions.parquet`. It is random, so unlike partitions it can never be rebuilt. It is git-ignored (`artifacts/`). Semantics [R2-02]:
  - **Create:** written with exclusive create (`open(path, "xb")`); on `FileExistsError` the existing file is read. Two writer processes starting together therefore end with one table.
  - **Extend, never rebuild:** applicant ids missing from the table (for example after a new gated reasons run) are appended with fresh unique refs; existing rows are never changed. (The extension rewrites the file via a temporary file and `os.replace`, after re-reading it.)
  - **Verify:** `generate_batch` raises if any cached row's `letter_ref` differs from the table.
  - Tests: creating twice gives the same refs; extending keeps the old refs; a mismatched cached row is refused.
- Both writers, the offline template letters, injections and the human-eval pack read their ref from this table. The bench (8.5) calls the running service, so its letters take their ref from the service audit row, not from the table [R2-02]. The same applicant therefore has the same ref in the Groq letter, the Gemini letter and the template letter, so the comparisons and the fallback share one `w`.
- **The rule (goes into C11):** "Every consumer of a letter builds `w = to_writer_input(r, cfg, letter_ref)` with **the stored `letter_ref`** for that applicant (batch: `letter_refs.parquet`; service: the audit row). `new_letter_ref()` is called in exactly two places: `make_letter_refs` and the service request handler." A fresh ref anywhere else makes R5 fail every LLM letter.
- Each cached letter row also stores its `letter_ref`, so a row can be checked against the table.

**WriterInput.**
- `to_writer_input(r: Reasons, cfg, letter_ref: str) -> WriterInput` sets `application_ref = letter_ref` and `numbers_allowed = [letter_ref if n == r.request_ref else n for n in r.letter_numbers_allowed]`. `Reasons` is unchanged; `request_ref` stays local.

**Runtime guard** [R1-06]. In `generate_batch`, just before `client.generate`:
`if w.application_ref == r.request_ref or r.request_ref in w.numbers_allowed: raise RuntimeError(...)`.
It is a field-level check (no substring matching), and it is a `raise`, not an `assert`, so `python -O` cannot strip it. The real smoke run therefore exercises it, and the Step 8 handler gets the same check.

**Service (Step 8, not yet built).** Audit column `letter_ref TEXT UNIQUE` (nullable: approve rows have no letter, and SQLite `UNIQUE` allows many NULLs) [R1-04]. The response letter shows `letter_ref`.

**Side benefit** [R1-12]. `data/human_eval/` is committed (`.gitignore` has `!data/human_eval/`), and those CSVs contain letter text. With P-A the text carries a synthetic ref, not `SK_ID_CURR`, which closes the gap with §10's "Human-eval CSVs use `letter_uid`, not `SK_ID_CURR`". Task 7.4 must keep it that way: the pack never contains `applicant_id` or `request_ref`.

### 2.4 Replacement text

**ARCHITECTURE §10, "Third-party processing" bullet**, replace with:

> - **Third-party processing:** both writers are external APIs (Google, Groq) on free tiers. The Gemini Unpaid Services terms say Google may use submitted content to improve its products, that "human reviewers may read, annotate, and process your API input and output", and "Do not submit sensitive, confidential, or personal information to the Unpaid Services" ([Gemini API terms](https://aistudio.google.com/docs/terms), 2026-12-07). The writers therefore receive only `WriterInput`: family labels, tips, placeholders and a **synthetic letter reference** `letter_ref` (10 random digits from `secrets`, one per applicant). They receive no applicant data, no feature values, no `SK_ID_CURR` and no caller `request_ref`. The mapping stays local: `artifacts/letters/letter_refs.parquet` (batch, git-ignored) and the audit row (service) [CR-02]. A runtime guard before each call and a unit test enforce it.

**ARCHITECTURE C11:**
- `Reasons.request_ref` comment: "applicant_id if given, else caller ref / generated uuid. **Local only; never sent to a provider** [CR-02]."
- `WriterInput.application_ref` comment: "the stored synthetic `letter_ref`, never `request_ref` [CR-02]."
- Key functions: `new_letter_ref() -> str`; `to_writer_input(r: Reasons, cfg, letter_ref: str) -> WriterInput`, which replaces `request_ref` in `numbers_allowed` with `letter_ref`.
- The **stored-ref rule** from 2.3, verbatim.
- Tests: "the serialised `WriterInput` contains neither `request_ref` nor `applicant_id`", using non-digit ids such as `"app-7"` so 10 random digits cannot match by chance [R1-06 note].

**ARCHITECTURE C14 (one note under Tests).** "R5 is tested on a cached LLM letter verified with the `w` built from its own stored `letter_ref`: it passes on the ref [CR-02]."

**ARCHITECTURE §8.3.** Add after `request_ref`:

> `letter_ref TEXT UNIQUE,  -- synthetic ref shown in the letter and sent to the writer; NULL when approved [CR-02]`

**DATA_PLAN §5.**
- Letters (natural) row: add `letter_ref, gen_settings, tokens_estimated, finish_reason` to the JSONL fields.
- New row: "Letter references | Parquet: `applicant_id, letter_ref` (random, created once, never overwritten) | `artifacts/letters/letter_refs.parquet` | no".

**BUILD_PLAN notes** (one line each, "builds `w` with the stored `letter_ref` (CR-02)"): Tasks 6.5 (the fallback template shows the same ref as the rejected draft), 6.6, 7.1, 7.2, 7.3, 7.4 (the pack never contains `applicant_id`/`request_ref`). Task 8.5: "bench letters take their ref from the service audit row, not from the table" [R2-02]. Task 8.1 adds the `letter_ref` column and the test "two approve rows with NULL `letter_ref` insert". Task 8.3 adds the handler's regenerate-once and the runtime guard.

---

## 3. Impact list

| file | item | change |
|---|---|---|
| `docs/architecture/ARCHITECTURE.md` | 1, 2 | §1.4 primary setting; §6.1 settings; C11 comments, signatures, stored-ref rule, test; C13 `ProviderCfg`/`LLMResult`; C14 test note; §8.3 `letter_ref`; §10 bullet; §11 R15 sentence; §14 v1.2 entry |
| `docs/architecture/BUILD_PLAN.md` | 1, 2 | §2.1 as in 1.5; Task 5.2 acceptance (see §4 step 4) and the headroom rule; Task 5.3 adds `letter_refs.parquet`, `gen_settings`, the guard; Task 5.5 stats add `n_truncated` for both providers and `n_rows_tokens_estimated`; stored-ref notes on 6.5, 6.6, 7.1, 7.2, 7.3, 7.4, 8.5; 8.1 and 8.3 as in 2.4 |
| `docs/architecture/DATA_PLAN.md` | 1, 2 | §5 rows as in 2.4 |
| `configs/default.yaml` | 1 | remove `writer.max_tokens`; add `max_tokens: 1200`, `reasoning_effort: low` under each provider |
| `verireason/writer/llm_client.py` | 1 | pass the two provider settings; Groq cap-hit 400 → `finish_reason="length"`; estimated tokens on a 400, into the throttle window and `LLMResult.tokens_estimated` |
| `verireason/writer/batch.py` | 1, 2 | `make_letter_refs` and `letter_refs.parquet`; rows gain `letter_ref`, `gen_settings`, `tokens_estimated`; one `gen_settings` guard replaces the `model_requested` check; runtime privacy guard; stats fields |
| `verireason/reasons/engine.py` | 2 | `new_letter_ref`; `to_writer_input(..., letter_ref)` |
| `scripts/check_llm_limits.py` | 1 | read `provider_cfg["max_tokens"]`, send `reasoning_effort` [R1-05] |
| `tests/test_llm_client.py` | 1 | request body carries the provider's `max_tokens` and `reasoning_effort` (MockTransport inspects the JSON); a Groq "max completion tokens reached" 400 and an empty-`failed_generation` 400 both give `finish_reason="length"` and estimated tokens; another schema 400 gives `finish_reason=None`; the first-call estimate uses the cached row's `tokens_in`, else `max_tokens` (one test each) |
| `tests/test_batch.py` | 1, 2 | a cache with different `gen_settings` is refused; a 400 row's estimated tokens count in the daily stop; `letter_refs.parquet` created twice gives the same refs, extension keeps old refs, a cached row whose `letter_ref` differs from the table is refused, refs unique (collision forced by monkeypatching `new_letter_ref`); both writers get the same ref for an applicant; the guard raises when `application_ref = request_ref`; the retry reuses the ref |
| `tests/test_engine.py` | 2 | line 191 (`application_ref == "ref-9"`) uses the passed `letter_ref`; serialised `WriterInput` holds neither id (non-digit ids); `new_letter_ref` gives 10 digits |
| `tests/test_template.py`, `tests/test_prompts.py`, `tests/fixtures/prompt_p1.json` | — | no change expected: they build `WriterInput` directly with a fixed ref, and the prompt text does not change |
| Later steps (6–8) | 2 | not code yet; bound by the stored-ref rule and the BUILD_PLAN notes in 2.4 |

Not affected: `reasons.jsonl` from Step 4 (the `Reasons` schema is unchanged, so no Step 4 rerun); `PROMPT_VERSION` stays `p1`.

## 4. Re-verification plan

Each line is `step → verify: check`.

1. Apply the config and code → verify: `pytest tests/test_llm_client.py tests/test_batch.py tests/test_engine.py -q` passes, then `pytest -q`, `ruff check .` and `ruff format --check .` are clean; `python scripts/check_llm_limits.py` runs without `KeyError` (no API call needed to show the config read; one call if Vishnu re-checks limits anyway).
2. Mutation self-check (as in Step 5) → verify: these mutants are killed: (a) `max_tokens` read from the old global key; (b) `reasoning_effort` not sent; (c) a cache with different `gen_settings` accepted; (d) `application_ref = request_ref` restored (killed by the unit test **and** by the runtime guard); (e) `letter_ref` regenerated per call or per writer instead of read from the table; (f) **Groq "max completion tokens reached" 400 not counted as truncation** [R1-01 c]; (g) Groq 400 charged 0 tokens; (h) empty-`failed_generation` 400 not counted as truncation; (i) `letter_refs.parquet` overwritten instead of exclusive-create/append.
3. **Gemini confirm call** [R1-10]: `python -m verireason.writer.batch --writer gemini --n 1` at the final settings → verify: `error is None`, `finish_reason = stop`, words ≤ 150; tokens and latency recorded. It is cached and counts toward 5.2. If it fails, the row is still evidence; delete it, set Gemini `reasoning_effort: minimal`, and run once more. If that also fails, stop and return to the architect (no silent cap raise).
4. **Task 5.2 smoke**, 5 letters per writer (Gemini resumes from step 3) → verify: all 10 have **`error is None` and `finish_reason = stop`** [R1-01 d]; max `tokens_out` ≤ 720, otherwise apply the pre-agreed headroom rule in 1.3; the runtime privacy guard ran on every call without raising; both writers' rows carry the same `letter_ref` per applicant as `letter_refs.parquet`.
5. Update BUILD_PLAN §2.1 with the measured mean tokens per call for **both** writers, and recompute letters/day once Vishnu reads TPD (Groq) and RPD/RPM/TPM (Gemini) → verify: the step report shows the arithmetic with the measured inputs.
6. Then Task 5.4 (20 Groq letters) and Task 5.5 continue as in BUILD_PLAN.

Cost of re-verification: the 10 smoke calls that 5.2 needed anyway, plus at most 1 extra Gemini call if `low` fails.

## 5. Questions for Vishnu (after review)

1. **Item 1:** A (recommended), B or C?
2. **Item 2:** P-A (recommended), P-B or P-C?

## 6. Review response

### Round 1 (`docs/reviews/CR-02-round-1.md`)

| finding id | severity | accepted/rejected | change made, or evidence for rejecting |
|---|---|---|---|
| R1-01 | MAJOR | accepted | (a) Groq 400 whose `failed_generation` starts "max completion tokens reached" → `finish_reason="length"` (§1.1, §1.3, §6.1 text). (b) Chose the estimate: charge `last tokens_in + max_tokens`, flag `tokens_estimated`, count it in the throttle and the daily stop, report `n_rows_tokens_estimated`; over-count is the safe direction (§1.3, §1.5). (c) Mutants (f) and (g) added (§4 step 2). (d) Smoke acceptance is now "`error is None` and `finish_reason = stop`" (§4 step 4). |
| R1-02 | MAJOR | accepted, slightly simplified | Stored-ref rule added to C11 and the impact list. Instead of one ref per writer row, one ref **per applicant** in `artifacts/letters/letter_refs.parquet`, shared by both writers, the offline templates, injections, the human pack and the bench. This answers "which ref do templates use" with a single table and makes cross-writer comparisons share one `w`. `new_letter_ref()` is called only in `make_letter_refs` and the service handler. BUILD_PLAN notes for 6.5, 6.6, 7.1, 7.2, 7.3, 7.4, 8.5; C14 R5 test note (§2.3, §2.4, §3). |
| R1-03 | MINOR | accepted | Birthday numbers stated (5.6×10⁻⁵ at 1,000; 0.47% at 9,226). Batch draws until unique; service regenerates once on `IntegrityError`; collision test via monkeypatched `new_letter_ref` (§2.3, §3). Kept 10 digits. |
| R1-04 | MINOR | accepted | "NOT NULL" removed; column is `letter_ref TEXT UNIQUE`; Task 8.1 test "two approve rows with NULL `letter_ref` insert" (§2.3, §2.4). |
| R1-05 | MINOR | accepted | `scripts/check_llm_limits.py` added to the impact list; reads `provider_cfg["max_tokens"]` and sends `reasoning_effort` (§1.3, §3, §4 step 1). |
| R1-06 | MINOR | accepted | Tautological check removed. Runtime field-level guard before `client.generate`, as a `raise`, not an `assert` (so `-O` cannot strip it). Unit test uses non-digit ids (§2.3, §2.4, §4). |
| R1-07 | MINOR | accepted | One `gen_settings = {model, temperature, max_tokens, reasoning_effort}` per row; one guard replaces the `model_requested` check (§1.3, §6.1 text). |
| R1-08 | MINOR | accepted | Writer settings added to the §1.4 primary-setting line; R15 sentence states the bias direction and no ablation; "chosen for quota before any letter existed" stated (§1.3, §1.4). |
| R1-09 | MINOR | accepted | Gemini Unpaid Services quotes re-fetched by the architect (2026-12-07) and cited in §2.1 and the §10 text. Groq terms not checked, marked UNVERIFIED and not cited. |
| R1-10 | SUGGESTION | accepted | Confirm call is now `batch --writer gemini --n 1`, cached and counted in 5.2; delete the row before a `minimal` retry (§4 step 3). |
| R1-11 | SUGGESTION | accepted, with a ceiling | Headroom rule pre-agreed: `ceil(2.5 × max tokens_out / 100) × 100`, no new CR **up to 2,400**; above that the §2.1 budget changes materially, so it returns as a CR (§1.3). |
| R1-12 | SUGGESTION | accepted | Side benefit for committed human-eval CSVs recorded; Task 7.4 note that the pack never contains `applicant_id`/`request_ref` (§2.3, §2.4). |

### Round 2 (`docs/reviews/CR-02-round-2.md`): APPROVED with 3 MINORs, folded in as revision 3

| finding id | severity | accepted/rejected | change made |
|---|---|---|---|
| R2-01 | MINOR | accepted | An empty `failed_generation` 400 also maps to `length` (comment cites call 2). The first-call `tokens_in` estimate falls back to the last cached row's value, else `max_tokens` (over-count); no new config constant. One test per case; mutant (h) (§1.3, §6.1 text, §3, §4). |
| R2-02 | MINOR | accepted | `letter_refs.parquet`: exclusive create (`"xb"`, read on `FileExistsError`), append-only extension for missing ids, `generate_batch` refuses a cached row whose ref differs from the table; three tests; mutant (i). The 8.5 note now says bench refs come from the audit row (§2.3, §2.4, §3, §4). |
| R2-03 | MINOR | accepted, as worded in D-008 | Truncation → 2,400 once, then rerun smoke, then a CR; otherwise `min(2,400, ceil(2.5 × max / 100) × 100)`. Ceiling justified as a runaway-cost bound (≈ 6.0K tokens per failed Groq letter, ≈ 3% of 200K TPD, arithmetic) (§1.3, §6.1 text). |

## 7. Changelog

| revision | date | change |
|---|---|---|
| 1 | 2026-12-07 | First draft: Option A and P-A. |
| 2 | 2026-12-07 | Round 1: all 9 findings and 3 suggestions accepted. Groq cap-hit 400 → `length` with estimated tokens; one `gen_settings` guard; pre-agreed headroom rule; one stored `letter_ref` per applicant (`letter_refs.parquet`) with the stored-ref rule for Steps 6–8; collision guard; runtime privacy guard; nullable audit column; check script; primary setting and R15; Gemini terms citation. |
| 3 | 2026-12-07 | Round 2 APPROVED; Vishnu approved (D-008). R2-01 (empty-400 = `length`, first-call token fallback), R2-02 (`letter_refs.parquet` create/extend/verify; 8.5 uses the audit row), R2-03 (headroom rule as in D-008) folded in. Applied to ARCHITECTURE, DATA_PLAN and BUILD_PLAN v1.2. |
