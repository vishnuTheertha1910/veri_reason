# Review: change request CR-02 (writer token cap, synthetic letter reference), round 2
Verdict: APPROVED
Summary: All 12 round-1 items are resolved in revision 2, and both MAJORs are fixed by sound designs. Three new MINORs remain: an edge case in the Groq cap-hit classification and its token estimate, the creation semantics of `letter_refs.parquet`, and a headroom rule whose "truncated" branch can never stay under its own 2,400 ceiling. None of them can produce a wrong headline number or a privacy leak, so none blocks the CR. They can be folded into the builder's checklist.

Scope read: CR-02 revision 2 (all sections, including the §6 Review response and the §7 changelog), checked against `docs/reviews/CR-02-round-1.md`, `verireason/writer/llm_client.py`, `verireason/writer/batch.py`, `verireason/reasons/engine.py` and the step-05 report (real calls 1–5). No API call was made, and no code has changed yet; this CR is still a proposal.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | (a) Groq "max completion tokens reached" 400 maps to `length` (§1.3, §6.1 text). (b) Estimated tokens are charged, flagged `tokens_estimated`, and fed into the throttle window and the daily stop. (c) Mutants (f) and (g) are added. (d) Smoke acceptance is now `error is None` and `stop`. Edge cases are in R2-01. |
| R1-02 | resolved | The stored-ref rule is in C11. `new_letter_ref()` is called in exactly two places. BUILD_PLAN notes cover 6.5, 6.6, 7.1–7.4 and 8.5, and C14 has an R5 test note. One ref per applicant is simpler than my per-row suggestion and also answers which ref the template letters use. Edge cases are in R2-02. |
| R1-03 | resolved | The numbers are correct. Recomputed: 10⁶/(1.8×10¹⁰) = 5.6×10⁻⁵; 9,226²/(1.8×10¹⁰) = 0.47%; 10⁴/9×10⁹ = 1.1×10⁻⁶, squared ≈ 1.2×10⁻¹². Batch draws until the ref is unique, the service regenerates once, and a forced-collision test is added. |
| R1-04 | resolved | `letter_ref TEXT UNIQUE`, nullable, in both §2.3 and §2.4, plus the NULL-insert test in Task 8.1. |
| R1-05 | resolved | The script is in the impact list and in §4 step 1. |
| R1-06 | resolved | A field-level runtime guard uses `raise`, not `assert`, and the unit test uses non-digit ids. |
| R1-07 | resolved | One `gen_settings` guard replaces the `model_requested` check. |
| R1-08 | resolved | The settings are in the §1.4 primary setting, R15 gets the bias-direction sentence, and "chosen before any letter existed" is stated. |
| R1-09 | resolved | Gemini terms quotes match what I fetched in round 1. Groq's terms are marked UNVERIFIED and not cited. |
| R1-10 | resolved | The confirm call is now `batch --n 1`, cached and counted in 5.2. |
| R1-11 | resolved, with a defect | The rule exists, but its truncated branch is dead; see R2-03. |
| R1-12 | resolved | Recorded, with a Task 7.4 note. |


## Findings

### R2-01 [MINOR] Groq 400 classification and token estimate miss two observed cases
Where: CR §1.3 "Groq cap hit = `length`" and "Groq 400 tokens are charged as an estimate"; real calls 1–3 in the step report.
Problem:
- **Empty `failed_generation`.** Real call 2 (Groq, cap 400, default effort) returned `json_validate_failed` with `failed_generation: ""` and a different message ("Failed to validate JSON"). With no visible output under a tight cap, this was almost certainly a cap hit as well. The rule only matches the call-3 text "max completion tokens reached", so an empty-output 400 is counted as non-truncated malformed. `n_truncated` would still undercount on Groq whenever the provider uses the call-2 form.
- **First call of a run.** `tokens_in = last measured tokens_in of this client (0 if none yet)` charges 0 prompt tokens when the first call of a process is a 400. Each daily rerun creates a new client, so this happens on every run whose first call fails. The undercount is about 616 tokens per occurrence (call 4). That is small, but it goes in the unsafe direction for the daily stop, which contradicts the CR's own "over-count is the safe direction" argument.
Fix:
- Treat `failed_generation == ""` as `length` too, with a one-line comment that cites call 2. As an alternative, report it as a separate `n_empty_schema_400` count, so the undercount stays visible.
- Fall back to the last cached row's `tokens_in` for the first-call estimate, or to a named config constant `writer.providers.<p>.est_prompt_tokens`. Add one test for each case.

### R2-02 [MINOR] `letter_refs.parquet`: "created once, never overwritten" needs concrete create, extend and verify semantics
Where: CR §2.3 "One ref per applicant"; §2.4 DATA_PLAN row.
Problem:
- **Race on first creation.** Each writer runs as its own process. If the first Groq and Gemini runs start together, both can see "no file" and both write it, and the second write silently replaces the first. The loser's already-cached rows would then carry refs that disagree with the table, and Step 6 (which reads the table under the stored-ref rule) would fail R5 on exactly those letters. The ordering in §4 (the Gemini confirm call runs first) makes this unlikely, but nothing enforces the ordering.
- **New applicants.** "Never overwritten" says nothing about applicants that are missing from the table. A new gated reasons run, for example after a change request on Step 4, changes the rejected set. The table must then be *extended* with refs for the new ids and never rebuilt, and that needs to be written down.
- **Rows vs table.** The rows store `letter_ref` "so a row can be checked against the table", but nothing performs the check.
- **8.5 is the wrong kind of consumer.** Task 8.5 (bench) calls the running service, which makes its own ref in the handler and stores it in the audit row. 8.5 does not build `w` from the table, so its BUILD_PLAN note as written is wrong.
Fix:
- `make_letter_refs` writes with exclusive create (`open(path, "xb")`), and on `FileExistsError` it reads the existing file.
- Missing applicant ids are appended with fresh unique refs, and existing rows are never changed.
- `generate_batch` raises if any cached row's `letter_ref` differs from the table.
- The 8.5 note becomes "bench letters take their ref from the service audit row, not from the table".
- Tests: create twice gives the same refs; extending keeps the old refs; a mismatched cached row is refused.

### R2-03 [MINOR] The headroom rule's "truncated" branch always exceeds its own 2,400 ceiling
Where: CR §1.3 "Pre-agreed headroom rule".
Problem:
- A truncated letter's `tokens_out` is the cap, not the demand. On Gemini, `total − prompt` ≈ 1,200. On Groq, the R1-01 estimate is exactly `max_tokens` = 1,200.
- So if any smoke letter is truncated, the rule computes ceil(2.5 × 1,200 / 100) × 100 = **3,000** > 2,400, and the case always goes back as a CR. The rule only does what it promises for the non-truncated case of 720 < max ≤ 960.
- The stated reason for the ceiling ("above 2,400 the §2.1 budget changes materially") is also not quite right. The budget depends on the **measured mean** tokens per letter, which §4 step 5 recomputes anyway. The cap only bounds the cost of a runaway letter and of the Groq-400 estimate.
- The 2,400 ceiling itself is acceptable. It is a pre-approved, bounded change, logged through D-008, and it leaves the §2.1 arithmetic to measured values.
Fix: rewrite the rule as follows.
- If any smoke letter is truncated, set `max_tokens = 2,400` once and rerun that provider's smoke. If it still truncates, raise a CR.
- Otherwise, if max `tokens_out` > 720, set `max_tokens = min(2,400, ceil(2.5 × max / 100) × 100)`.
- Justify the ceiling as a runaway-cost bound. Each Groq 400 is charged `tokens_in + max_tokens`, so at 2,400 one failed letter is estimated at about 2 × (616 + 2,400) ≈ 6.0K tokens, about 3% of a 200K TPD. That is an arithmetic estimate.
- State in D-008 that this rule is part of the approved change.

## Answers to the four questions asked
1. **Every round-1 finding resolved?** Yes. The table above lists all 12. The only residual issue is R1-11, whose truncated branch is dead (R2-03).
2. **Groq 400 token accounting correct?** Mostly. Charging `tokens_in + max_tokens`, flagging it, and feeding it into the throttle and the daily stop is the right design, and the over-count is in the safe direction. Two gaps remain: an empty `failed_generation` is not classified as truncation, and the first call of a run is charged 0 prompt tokens (R2-01).
3. **`letter_refs.parquet` single source sound and covering Steps 6–8?** Yes for Steps 6 and 7, and the C11 rule plus the BUILD_PLAN notes bind them. Step 8 is covered through the audit row, but the 8.5 note is mis-stated. Exclusive creation, an append-only extension rule and a row-vs-table check are still needed (R2-02).
4. **Headroom rule up to 2,400 with no new CR acceptable?** Yes as a bounded, pre-approved change. As written, though, it cannot handle the truncated case without a CR. Use the rewrite in R2-03.

## Verdict rationale
Zero BLOCKERs and zero MAJORs. The three MINORs are implementation details that the builder can apply from this file without further architect work. Recommend that the orchestrator add R2-01 to R2-03 to the builder's Step 5 checklist when CR-02 is applied, and record the rewritten headroom rule in D-008.
