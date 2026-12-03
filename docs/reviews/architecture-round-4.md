# Review: architecture, round 4 (consistency check of v0.4)
Verdict: APPROVED
Summary: Vishnu's DEC-08 B, DEC-09 C and DEC-10 A are applied consistently across the three documents. Their weaknesses are recorded honestly, as risks R7, R8 and R15 and as mandatory README caveats. The hours and call-budget arithmetic check out exactly. Three MINOR items remain: stale text, one caveat sentence that overstates independence, and a Groq quota-measurement detail. None of them blocks the freeze, and Vishnu's choices are not re-litigated.

## Status of previous findings
All R1 and R2 findings were resolved in round 3. v0.4 does not reopen any of them. R1-05's spot-check is superseded by DEC-10 A: exact template labels make it unnecessary, so this is a removal, not a regression.

## Checks requested
**1. Each decision is applied consistently across ARCHITECTURE, DATA_PLAN and BUILD_PLAN.**

- **DEC-08 B (Gemini + Groq, no Ollama or Colab writer): consistent.**
  - C13 uses the Groq OpenAI-compatible endpoint.
  - BUILD_PLAN 5.4 is now Groq configuration.
  - §2.1 counts both writers as quota-bound.
  - The replay is template-only (ARCH §8.6; BUILD_PLAN 8.5).
  - Open question §5 says "the writers are now APIs".
  - The only remaining Ollama and Colab-writer text is in the archived DEC-08 and DEC-10 option lists and the §13 history, which is acceptable as a record.
- **DEC-09 C (service is rules-only): consistent.**
  - C15 forbids the service from importing `model_check`, with a test.
  - §8.4 and Task 8.4 build an image with no torch, transformers or MiniCheck, plus a CI `pip list` check.
  - The §8.5 p95 is rules-only, and MiniCheck latency is a separate field labelled "offline only, not in service p95".
  - R8 is rewritten.
  - C16 and §7.2 mark "combined" recall as offline and "rules alone" as the deployed figure.
- **DEC-10 A (templates only): consistent.**
  - §6.3 and §6.4 use disjoint `injection_dev.yaml` and `injection_test.yaml`. The test set is committed, and its hash recorded, before any test recall is computed (Task 7.2).
  - Test sources are eval-partition letters that pass the *frozen* verifier.
  - The human set's injected items come from the test template set (§7.3; Task 7.4).
  - The label-precision artefacts are removed (DATA_PLAN, Task 7.4 `build_pack` signature).
  - Stale text remains in BUILD_PLAN Step 7 (R4-01).

**2. Do the choices introduce any new BLOCKER or MAJOR? None found.**
- No new leakage:
  - θ is still tuned only on the dev partition and frozen before test injections are built;
  - test templates are frozen before recall is computed;
  - partitions are split by applicant.
- **The circularity is stated honestly.** R7 is upgraded to "accepted". Dev and test recall are reported side by side.
- **Recall is scoped as an upper bound.** Every recall table has a fixed caveat field: "template errors written by the rule author; likely upper bound" (Task 7.3).
- **One caveat sentence overstates independence**, see R4-02.

**3. Are DEC-15 and the arithmetic concrete and correct? Yes, with a MINOR gap in how Groq's quota is measured (R4-03).**
- Hours:
  - the step totals sum to 211 h (178 h of build plus 33 h of teaching);
  - S7 = 9.5 + 2 + 13.5 + 4 = 29 h of build;
  - 245 − 211 = 34 h of buffer (13.9%);
  - the week plan sums to 239 h, with 6 h of slack plus buffers 5 + 5 + 18 = 34 h;
  - every step's hours are fully placed across the weeks.
- Calls and tokens:
  - 1,110–1,210 calls × 850 tokens = 0.94–1.03M tokens per writer;
  - Groq at the Developer-plan 200K tokens per day ≈ 5 days;
  - Gemini at 20 RPD ≈ 55–60 days, or ≈ 17 days at the 300-letter floor.
- DEC-15 A, B and C are concrete. A allows a same-provider fallback (Flash-Lite, or a smaller Groq production model), which keeps it feasible even at about 20 RPD on Gemini Flash. The Groq "production model only" rule and R15 cover model churn.

**4. Do the README caveats exist? Yes.** Task 10.1 explicitly lists:
- "template-only recall … likely an upper bound";
- "rules-only online checking … the 'rules alone' recall is the service's figure";
- free-tier N variability.

ARCH §7 also requires RESULTS.md to carry them.

## Findings

### R4-01 [MINOR] Stale v0.3 text in BUILD_PLAN Step 7 and Step 8 headers
Where: BUILD_PLAN line 883 ("est. 34 h; 25 h before Step 8 can start"), line 888 ("held-out injections whose label precision is known"), line 896 (teacher: "label precision of synthetic tests") and line 1007 (Step 8 "est. 22.5 h").
Problem: These are left over from v0.3. Under v0.4, S7 is 32 h and S8 is 21 h (§2 table), and DEC-10 A removed label precision. The builder or teacher could follow the wrong text.
Fix: Change the Step 7 header to "est. 32 h; 23 h before Step 8, 9 h after under DEC-12" and the Step 8 header to "est. 21 h". Replace the goal bullet with "on a held-out template set (upper bound, DEC-10 A)". Replace the teacher bullet with "why template recall is an upper bound".

### R4-02 [MINOR] "The human set is the only independent check" overstates independence
Where: ARCHITECTURE §6.3 (line 811) and the §7 caveat list (line 844).
Problem: Half of the human set, the 75 injected letters, comes from the *same* test template set. Verifier recall measured against humans on those items inherits the circularity. Only the 75 natural letters are independent, and they will contain few real errors. At an observed L_human of about 5/75, recall on real LLM errors would rest on about 5 items.
Fix: Reword the caveat to: "The only independent check is verifier recall on human-identified errors in the 75 natural letters (n = number of consensus errors, reported with a Wilson CI); it is small." Report that figure explicitly in `verifier_vs_humans.json`. The natural-subset split in §7.3 step 3 already computes it.

### R4-03 [MINOR] Groq's response headers do not expose tokens per day
Where: BUILD_PLAN §2.1 rule step 1, and ARCHITECTURE DEC-15 A ("Groq's `x-ratelimit-*` response headers").
Problem:
- **The headers lack TPD.** Groq's rate-limit page says `x-ratelimit-*-requests` "always refers to Requests Per Day" and `x-ratelimit-*-tokens` "always refers to Tokens Per Minute". No header reports tokens per day (TPD).
- **TPD is the limit the plan expects to bind.** The plan itself says tokens are likely to bind before requests, so `days_p` cannot be computed from the headers alone.
- **The B fallback is miscounted.** DEC-15 B says it "fits at about 35 RPD per provider over 10 days". The default writer actually needs 330 + 50 = 380 calls, which is about 38 RPD.
Fix: In Task 0.5, Vishnu reads RPD and TPD for the chosen model from the logged-in Groq console limits page, and uses the headers only as a cross-check of RPD. Correct "about 35" to "about 38 for the default writer, about 33 for the other".

Source: [Groq rate limits](https://console.groq.com/docs/rate-limits)

## Commands run
Not applicable (architecture mode). The arithmetic was checked by hand from BUILD_PLAN §2 and §2.1. Groq's header semantics were checked with WebFetch against the official rate-limits page.
