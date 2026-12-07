# Review: change request CR-02 (writer token cap, synthetic letter reference), round 1
Verdict: CHANGES_REQUIRED
Summary: The diagnosis of both items is correct, Option A and P-A are the right choices, and every budget formula checks out. Two MAJOR gaps remain. (1) On Groq a cap cut-off arrives as HTTP 400, not as `finish_reason="length"`, so the promised truncation count and the TPD accounting are wrong for Groq. (2) The impact list leaves out every downstream consumer that has to rebuild `WriterInput` with the same `letter_ref`. Without that, R5 flags every LLM letter.

Scope read: CR-02 rev 1; ARCHITECTURE §1.4, §6.1, §8.3, §10, §11, C11, C13; BUILD_PLAN §2.1 and Step 5; DECISIONS (DEC-08/12/15, D-001..D-007); step-05 report; `llm_client.py`, `batch.py`, `engine.py` (lines 183–315, 384–400), `configs/default.yaml`, `scripts/check_llm_limits.py`, `tests/test_batch.py`, and grep hits in `tests/`. No real API call was made. None was needed: the Gemini `low` question is already labelled UNVERIFIED in the CR, and the CR plans its own confirm call.

## What was checked and holds (no finding)
- **Item 1 diagnosis.** Real calls 1–5 in the step report support "both writers produce no letter at 400". Call 3 (Groq, `low`, 400 → "max completion tokens reached") and call 5 (Gemini, `length`, 896 − 511 = 385 hidden tokens) show that reasoning tokens count against the cap.
- **Option A vs B/C.** A is the only option with a measured success (call 4). B spends unmeasured extra reasoning tokens on the token-bound provider. C reopens DEC-08. Per-provider keys are justified because the Gemini fallback value `minimal` does not exist on Groq.
- **Budget arithmetic (all recomputed):**
  - 1,100 × 1.1 = 1,210 tokens per letter.
  - 1,110 × 1,100 = 1.221M and 1,210 × 1,100 = 1.331M tokens.
  - 1,000 ÷ 1.1 = 909 letters/day.
  - 8,000 ÷ 1,100 = 7.27 calls/min, × 1,440 = 10,473 calls/day. With the full `max_tokens` reserved, 8,000 ÷ 1,816 = 4.41 calls/min, × 1,440 = 6,344.
  - 200,000 ÷ 1,210 = 165; 100,000 ÷ 1,210 = 82.6.
  - TPD binds below 1,000 × 1,100 = 1.1M.
  - 1.33M ÷ 200K = 6.7 days; ÷ 100K = 13.3 days.
  - The 10-day rule needs TPD ≥ 133K.
  - Floor: 440 × 1,100 = 0.484M tokens.
  - Gemini: 1,210 ÷ 20 = 60.5 days; 330 ÷ 20 = 16.5 days.
  All correct.
- **External claims spot-checked (WebFetch, 2026-12-07):**
  - Groq rate-limits page: `gpt-oss-120b` is listed at 30 RPM, 1K RPD, 8K TPM, 200K TPD, described as "the base limits for the Developer plan". The CR quotes this correctly. The Task 0.5 headers (1,000 RPD, 8,000 TPM) match this table exactly, so 200K TPD is plausible but still correctly marked PENDING.
  - Groq reasoning page: `low`/`medium`/`high` for gpt-oss, plus "Default may be too low for complex reasoning". Correct. The page does not say whether reasoning counts against the cap, as the CR says.
  - Gemini OpenAI-compat page: Gemini 3 Flash maps `minimal`/`low` to `thinking_level`, and "Reasoning cannot be turned off for Gemini 3 or Gemini 4 models". 3.5 Flash is not named. The CR quotes this correctly and labels it UNVERIFIED.
- **Item 2 diagnosis.**
  - `engine.py:388-389` calls `assemble_reasons(ref, ref, …)` with `ref = str(applicant)`.
  - `engine.py:240` sets `letter_numbers_allowed=[request_ref]`.
  - `engine.py:309` sets `application_ref=r.request_ref`.
  - `batch.py:207` sends that `WriterInput`.
  - C11 says `request_ref` is "applicant_id if given", and §10 promises "a synthetic application reference". The contradiction, and the "spec defect, not builder defect" attribution, are both correct.
- **P-A core design.**
  - `secrets` rather than the seeded RNG is correct. The seeds and sample order are public, so a seeded ref could be mapped back to `SK_ID_CURR`.
  - `str(secrets.randbelow(9 * 10**9) + 10**9)` is uniform over [10⁹, 10¹⁰ − 1], which is log2(9×10⁹) ≈ 33.1 bits, always exactly 10 digits.
  - It cannot equal a 6-digit `SK_ID_CURR` (range 100002–456255).
  - The mapping stays local: `git check-ignore -v artifacts/letters/x.jsonl` → `.gitignore:33:artifacts/`.
  - Nothing else in `WriterInput` identifies anyone. The fields are labels, tips, the lender placeholder, the grievance placeholder and language, and there is no free text.
- **The cache-settings guard is warranted.** A Gemini run at about 20 RPD lasts weeks, so a config edit in the middle of the run is a realistic way to mix two populations into the 5.5 rates. It costs 2 fields and reuses the existing `model_requested` refusal. (See R1-07 for its scope.)

## Findings

### R1-01 [MAJOR] Groq cap cut-offs are not `finish_reason="length"`: the truncation count, the smoke acceptance and TPD accounting are wrong for Groq
Where: CR §1.3 last bullet ("5.5 reports the count of `length` cut-offs"); §1.4 third sub-bullet; §4 step 4; code `llm_client.py:225-238`, `batch.py:266`.
Problem:
- Groq validates the schema on the server. A cap cut-off on Groq comes back as **HTTP 400 `json_validate_failed`** with `failed_generation: "max completion tokens reached before generating a valid document"` (step report, real call 3), not as a completion with `finish_reason="length"`.
- The client's 400 branch sets `finish_reason = None` (`llm_client.py:234`), so `writer_stats.n_truncated` (`batch.py:266`, which counts `finish_reason == "length"`) counts **zero Groq truncations by construction**. The CR's promise to report the cap cut-offs separately is therefore false for one of the two writers. That is the writer whose reasoning budget just changed, so it is the writer where the number matters most.
- The same 400 carries no usage, so the row records 0 tokens (step report, "Notes for later steps"). With the cap at 1,200, a truncated Groq letter actually burns up to about 2 × (616 + 1,200) ≈ 3.6K tokens of TPD (arithmetic from call 4's prompt size). `daily_budget_reached` (`batch.py:121-128`) never counts those tokens. On a token-bound provider this undercounts the daily budget in exactly the failure mode this CR is about. The 429 stop catches the overshoot, but `generation_stats.json` tokens and the DEC-15 days estimate are understated.
Fix: add to the CR, and to the §6.1 replacement text, that:
- (a) `schema_failure_text` also classifies the Groq 400 whose `failed_generation` starts with "max completion tokens reached" as a cap cut-off. Set `finish_reason="length"` on that path, so one field means "truncated" for both providers.
- (b) A 400 schema failure is charged in the row as an estimate of `prompt_tokens + max_tokens`, flagged `tokens_estimated: true`, or the CR explicitly states that Groq 400 calls are uncounted and quantifies the bias in 5.5. Pick one and write it down.
- (c) Add the mutant "Groq length-400 not counted as truncation" to §4 step 2.
- (d) Change the §4 step 4 smoke acceptance from "`finish_reason = stop`" to "`error is None` and `finish_reason = stop`". A Groq failure has `finish_reason=None`, so today's wording does not say what happens to it.
Interview risk: "Your stats say zero truncations on Groq. Did you check how Groq reports them?" Today the answer is no.

### R1-02 [MAJOR] The impact list leaves out every consumer that rebuilds `WriterInput`; a fresh ref there makes R5 fail every LLM letter
Where: CR §2.3 ("Template path uses the same `WriterInput`"), §3 impact list, §4.
Problem:
- After P-A, `to_writer_input(r, cfg, letter_ref)` is deterministic only given `letter_ref`, and `letter_ref` exists only in the cache row (batch) or the audit row (service).
- Steps 6 and 7 run R1–R8 on cached LLM letters, and R5 checks numbers against `w.numbers_allowed`, which C14 passes in. If Step 6/7 builds `w` with a new `new_letter_ref()` (the obvious call, since the signature only demands *some* string), the LLM letter's 10-digit ref is not in `numbers_allowed`. **Every** LLM letter then fails R5, the natural error rate and L_verifier are inflated to about 100%, and the C12 template-invariant run becomes non-reproducible across reruns.
- The same applies to:
  - Task 6.5's fallback template, which must show the *same* ref as the rejected LLM draft;
  - Task 6.6 and 7.2 injections, which mutate letters against a `w`;
  - the Task 7.4 human pack;
  - 8.5 bench.
- None of these are in the impact list. "No change expected" is only stated for the three Step 5 test files.
Fix:
- Add one rule to C11 and to the impact table: "**Every consumer of a cached letter builds `w` with that row's `letter_ref`**. `new_letter_ref()` is called in exactly two places: `generate_batch` (once per applicant) and the service request handler."
- Add BUILD_PLAN notes to Tasks 6.5, 6.6, 7.1, 7.2, 7.3, 7.4 and 8.5.
- Specify which ref the offline template letters use: the LLM row's ref for the same applicant, so the template vs LLM comparisons and fallbacks share one `w`.
- Add a test in Step 6: "a cached LLM letter verified with its own `w` passes R5 on the ref".
Interview risk: "Why is your natural error rate 100% on R5?", found in week 5 instead of now.

### R1-03 [MINOR] The `letter_ref` collision claim is overstated, and UNIQUE is treated as a mitigation when it is a failure
Where: CR §2.3 first bullet ("Collisions at ≤ 10K letters are negligible, and the audit column is `UNIQUE` anyway").
Problem:
- Birthday arithmetic with N = 9×10⁹: P(collision) ≈ n²/(2N), which is ≈ 5.6×10⁻⁵ at n = 1,000, ≈ 0.47% at n = 9,226 (the whole eval pool) and ≈ 0.56% at n = 10,000. About 1 in 180 at 10K is small, not "negligible".
- In the service, a collision raises `sqlite3.IntegrityError` on insert, which becomes a 500 for that request unless the handler regenerates. In the batch cache there is no uniqueness check at all, so two applicants in one writer cache could share a ref and make the local mapping ambiguous.
Fix:
- State the number.
- In `generate_batch`, draw until the ref is not already in the cache's ref set.
- In the service, regenerate once on `IntegrityError` for `letter_ref`.
- Add a test that forces a collision by monkeypatching `new_letter_ref`.
(Lengthening to 12 digits would also work, at no cost to R5.)

### R1-04 [MINOR] The CR contradicts itself on the audit column's nullability
Where: CR §2.3 "Service" bullet (`letters.letter_ref TEXT UNIQUE NOT NULL`) vs §2.4 §8.3 text (`letter_ref TEXT UNIQUE, -- … NULL when approved`).
Problem: §8.3 inserts a row for approved applicants too (`decision IN ('approve','reject')`), and those have no letter. `NOT NULL` would make every approve insert fail.
Fix: delete "NOT NULL" from §2.3. SQLite `UNIQUE` allows many NULLs, so the §2.4 form is correct. Add an audit test: "two approve rows with NULL `letter_ref` insert fine".

### R1-05 [MINOR] `scripts/check_llm_limits.py` breaks and is not in the impact list
Where: CR §3; `scripts/check_llm_limits.py:52` reads `writer_cfg["max_tokens"]`.
Problem: removing `writer.max_tokens` (CR §1.3) makes the Task 0.5 script raise `KeyError`. The Step 5 run queue still asks Vishnu to re-check limits, so the script is still in use. No test covers it, so `pytest -q` stays green.
Fix: add the script to the impact list and read `provider_cfg["max_tokens"]`. Optionally also send `reasoning_effort`, because a "pong" at 400 tokens with default effort can itself hit `length` on Gemini.

### R1-06 [MINOR] The real-run privacy check in §4 step 4 is tautological
Where: CR §4 step 4 ("check the cached rows' `letter_ref` differs from `applicant_id`").
Problem: a 10-digit ref can never equal a 6-digit `SK_ID_CURR`, so the check passes by construction. It proves nothing about what was sent.
Fix: replace it with an always-on runtime guard in `generate_batch`, placed just before `client.generate`, of the form `assert w.application_ref != r.request_ref and r.request_ref not in w.numbers_allowed`. This is a field-level check, so a short ID can never make it fail by matching inside the random digits. Then the real smoke run exercises it, and a mutant that restores `application_ref = request_ref` fails at runtime and not only in a unit test.
Note: when writing the planned "serialised `WriterInput` contains neither id" test, use non-digit ids (for example `"app-7"`) or patch `new_letter_ref`. A plain substring test on short digit ids is flaky against 10 random digits.

### R1-07 [MINOR] The settings guard covers two knobs but not `temperature`
Where: CR §1.3 "Cache rows record the settings".
Problem: the guard's stated purpose is to stop "a later settings change from silently mixing two populations". `temperature` changes letter quality at least as directly as `max_tokens`, and it is not recorded or compared.
Fix: record one `gen_settings = {model, temperature, max_tokens, reasoning_effort}` dict per row, and refuse a cache whose rows' dict differs from the config's. Fold the existing `model_requested` check into the same comparison. That gives one check instead of two and the same line count.

### R1-08 [MINOR] `reasoning_effort` changes L, so it belongs in the pre-registered primary setting
Where: CR §1.2 A cons, §1.4 last sub-bullet; ARCHITECTURE §1.4 "Primary setting (fixed in advance)".
Problem: the CR says that L is "valid only for these settings, and RESULTS.md states them". L feeds the headline verdict, and §1.4 lists what is fixed in advance (τ, ε, k, default writer). The writer settings are not in that list, so an interviewer can ask "did you pick low effort after seeing L?" The honest framing is also missing:
- `low` was chosen for quota reasons **before any letter existed**, which is defensible. Say so.
- Lower effort can only plausibly *raise* L, which works *against* "Supported". So it does not flatter the headline. It may inflate the verifier's apparent value (O6 fallback rate). Say that too.
Fix:
- Add "writer settings `max_tokens = 1,200`, `reasoning_effort = low` (CR-02)" to the §1.4 primary-setting line.
- Add one sentence to §11 R15 or a new risk row stating the direction of the bias and that no effort ablation is run, because of quota.

### R1-09 [MINOR] §10's replacement text omits the provider data-use term that makes this fix matter
Where: CR §2.4, §10 "Third-party processing" replacement.
Problem: the Gemini API terms for Unpaid Services say: "Google uses the content you submit to the Services and any generated responses to provide, improve, and develop…", "human reviewers may read, annotate, and process your API input and output", and "Do not submit sensitive, confidential, or personal information to the Unpaid Services" (aistudio.google.com/docs/terms, fetched 2026-12-07). The free tier is in use (DEC-13), so this is the concrete reason the synthetic reference is required rather than nice to have.
Fix: add one sentence with that citation to the §10 bullet. Groq's equivalent terms are not checked here; if the architect cites them, check them first or mark them UNVERIFIED.

### R1-10 [SUGGESTION] Make the Gemini confirm call a cached letter, not a scratch call
Where: CR §4 step 3.
At about 20 RPD, a scratch-script call wastes 5% of a day. Run it as `python -m verireason.writer.batch --writer gemini --n 1` after steps 1 and 2 instead. It sends exactly the same applicant at the final settings, it is cached, and it counts toward the 5.2 smoke run. If it fails, the row is `malformed_output`, which is still evidence. Delete the row before the `minimal` retry so the guard in R1-07 does not refuse the cache.

### R1-11 [SUGGESTION] Agree the headroom rule now to avoid a CR-03 loop
Where: CR §4 step 4 ("otherwise report it").
"Report it" is not an action. Pre-agree a rule in this CR: if any of the 10 smoke letters is truncated or has `tokens_out` > 720, set that provider's `max_tokens = ceil(2.5 × max observed tokens_out / 100) × 100`, record it in the step report, and continue without a new CR. Otherwise the next surprise goes back through architect, reviewer and Vishnu.

### R1-12 [SUGGESTION] Record the side benefit for human-eval CSVs
`data/human_eval/` is not git-ignored (`.gitignore`: `!data/human_eval/`), and those CSVs will contain letter text. Before this CR that text would have carried `SK_ID_CURR`, which contradicts §10's "Human-eval CSVs use `letter_uid`, not `SK_ID_CURR`". Add one line to the CR saying that P-A also closes this gap, so the Task 7.4 builder does not reintroduce it.

## Required for APPROVED
Resolve R1-01 and R1-02 in a revision 2 with a "Review response" table. The MINORs can be accepted or rejected with a reason.
