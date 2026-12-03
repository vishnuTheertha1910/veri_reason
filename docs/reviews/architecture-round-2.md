# Review: architecture, round 2
Verdict: CHANGES_REQUIRED
Summary: v0.2 fully resolves 13 of the 15 round-1 findings, including the BLOCKER. Two are partly resolved. First, DEC-16 option B is neither feasible nor correctly added up, so the decision as posed does not yet protect the schedule. Second, θ tuning and adjudication in Task 6.6 are done in the wrong order, and the dev-clean adjudication they rely on has no task. Both are small, concrete fixes.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | `*_SOCIAL_CIRCLE` columns are now in unsayable `other` (C5, DATA_PLAN §3.1) and a test is named. Opaque families have `coarse_group: null`, and the gate skips coarse for them (pseudocode in §5.3, C10 test, §5.4). The Step 2 sign-off now includes "the coarse label truly describes every member". `REGION_RATING_CLIENT*` became DEC-14. |
| R1-02 | resolved | All 75 natural human-set letters now come from `eval.default_writer` (§1.4, §7.3; Task 7.4 test). U_ci is a member bootstrap (`bootstrap_members`, C9). The primary setting is fixed in advance and the τ×ε grid has a `sensitive_to_settings` flag. The reason for using U rather than U1 is stated. The finite-M "borderline" caveat is added (§5.3). |
| R1-03 | partially resolved | The "400 clean" set is gone. False alarms are now defined by specificity plus adjudication (§7.1). The model-check scope is limited to claim sentences, and the R5 unit-word and R2 own-group alias fixes are in. However, Task 6.6 tunes θ *after* sampling verifier failures, and the "adjudicated-clean dev partition" has no task. See R2-02. |
| R1-04 | resolved | R1 is now `missing_reason`, and the injection type `omitted_secondary_reason` is added with tests (Task 7.1). |
| R1-05 | resolved | Spot-check of 5 per type (45 in total); label precision with a 0.8 caveat; "any" vs "expected" check; the rewriter is now the open writer, so there is no third LLM; reporting is per source writer. DEC-09 B is correctly flagged as a third LLM. |
| R1-06 | resolved | Call budget in §2.1. Task 0.5 has a decision rule (`days_needed ≤ 10`) leading to DEC-15. The replay never uses the API. DEC-12 B covers background continuation of 5.5. |
| R1-07 | resolved | ρ, η and Cramér's V now cover all four type pairs. The absolute `assoc_flag` is in config. The planted categorical-proxy test is added. MI was removed, which is simpler. |
| R1-08 | resolved | The raw `application` fields go through the shared `build_application_features` + `apply_schema`. Absent keys give 422 and explicit null is allowed. `n_null_fields` and `n_unseen_categories` are audited. A 100-row parity test is added (§8.1, Task 8.3). |
| R1-09 | partially resolved | Teaching is now 3 h per step, the buffer is spread across the plan, and hours vs scope is put to Vishnu as DEC-16. But DEC-16 option B is not feasible as written. See R2-01. |
| R1-10 | resolved | `stability: float \| None`, `request_ref`, a nullable `applicant_id`, a `mode` column, and a urllib HEALTHCHECK. |
| R1-11 | resolved | `uv pip compile --universal` generates the lock from `pyproject.toml`, and everything installs with `pip install -c`. PowerShell specifics are added. |
| R1-12 | resolved | The annotator bias is stated, each annotator's κ against consensus is reported, and precision is reported on the natural subset separately. |
| R1-13 | resolved | `Literal["en"]` everywhere, and the language fields are deferred to Task 5.6. |
| R1-14 | resolved | The set is named a "retraining-variation set (lower bound)", `n_excluded_by_eps` is reported, the tuning grid is used as a sensitivity, and the "approving models still count" choice is stated. |
| R1-15 | resolved | The path-dependent TreeSHAP variant is named and an optional cross-check is added. The `xgboost-cpu` image size will be measured rather than asserted. |

## Findings

### R2-01 [MAJOR] DEC-16 option B is miscounted and still not credible, so DEC-16 does not yet offer three feasible options
Where: BUILD_PLAN §2 "Capacity (DEC-16)" and §4 (lines 1184–1193); ARCHITECTURE DEC-16 and R13.

**Is ~3 h of buffer acceptable?** No. The plan agrees: it calls 30 h/week × 7 with no cuts "not credible" and blocks Step 0 on DEC-16. Deferring the choice to Vishnu is acceptable *only if every option is feasible*. A and C pass that test. B does not.
- **A (35 h/week, 245 h, about 16% buffer)** is feasible, provided the 35 h is honest alongside final-year coursework. The plan correctly makes that Vishnu's call.
- **C (8 weeks at 30 h, 240 h, about 14% buffer)** is feasible. It changes the brief's 7-week constraint, which is a legitimate decision for Vishnu.
- **B is miscounted.** It says "cuts 3–6 of §4 taken now (≈ 8 h)", but the §4 figures are:
  - item 3: about 1 h;
  - item 4: about 3 h;
  - item 6: about 2 h;
  - item 5: "saves wall-clock time, not hands-on hours" (§4's own wording).
  So B saves about 6 h, not 8. The buffer becomes 210 − (207 − 6) ≈ 9 h, about 4%, not the "≈ 11 h (~5%)" shown.
- **B is still not credible.** A 4% buffer is about one bad Colab day. The plan already rejected a near-zero buffer. Meanwhile risks R1, R2, R3, R9 and R13 are all rated H likelihood or impact.
- **Manual work for Vishnu is under-estimated** inside the 207 h:
  - adjudicating up to 200 letters "about 2 h" works out to about 36 s per letter, including reading the supplied reasons;
  - adjudicating the dev-clean pool is not budgeted at all (R2-02);
  - Vishnu's own 150 human-eval labels appear in no task estimate.
  A realistic figure is about 4–6 h more (estimate), which on its own uses up B's whole buffer.

Fix: Rewrite DEC-16 option B as a concrete cut package that leaves at least about 10% buffer (about 20 h) at 210 h. List each item with its hand-on hours and the objective it weakens, so Vishnu chooses knowing the cost. The architect should size these candidates; my figures are only estimates.
- the §4 items 3, 4 and 6 (≈ 6 h);
- **an `applicant_id`-only API**, which is the alternative already accepted in R1-08. It drops the raw-field path and the parity test and saves about 3 h. Weakens O8, and the README must state it;
- **a reduced Step 9**: password gate, panels 2 and 3, and the applicant explorer only, saving about 3–4 h. Weakens O9;
- **DEC-10 A for the test split** (templates only, with the circularity caveat) *or* hand-written C by the teammate, saving about 4 h of Vishnu's time. Weakens O6, and is flagged as such.

Also:
- Add the missing manual items (dev-clean adjudication, Vishnu's 150 labels) to the hours table.
- Fix the "≈ 8 h / ≈ 11 h" arithmetic.
- State that if neither A nor C can be confirmed honestly, B is mandatory and its cuts are recorded in DECISIONS.md before Step 0.

### R2-02 [MAJOR] Task 6.6 tunes θ after sampling the failures it adjudicates, and the dev-clean pool it uses is never built
Where: BUILD_PLAN Task 6.6 (lines 840–856) and Task 6.5; ARCHITECTURE §6.3 ("θ tuning pool") and §7.1.
Problem:
- **The steps run in the wrong order.** Task 6.5 batch-verifies every natural letter, with θ still at its default of 0.5. Task 6.6 then samples failures from those verdicts, has Vishnu adjudicate them, and only *afterwards* runs `tune_theta`. Once θ changes, the set of model-check failures changes too. `precision_natural` and `L_verifier_adj` would then describe a verifier that is not the one reported in `natural_fail.csv`, Step 7 and the service. Some adjudicated "failures" would no longer fail, and new failures would be unadjudicated.
- **The dev-clean pool has no source.** §6.3 and 6.6 define the dev-clean pool as "template letters plus adjudicated-clean letters from the dev partition". No task adjudicates the dev partition (100 applicants × 2 writers). 6.6 only samples failures from the *eval* partition.
- **θ can effectively be tuned on templates alone.** Without that pool, θ is tuned on template letters only. Template letters are verbatim grounding sentences, so they score near 1.0 and say nothing about false alarms on LLM prose. That is exactly the gap R1-03 asked to close.
Fix: Split 6.6 into an ordered sequence, and state the order as acceptance criteria.
1. Vishnu adjudicates the dev-partition natural letters as clean or erroneous. Cap this at about 100 letters, seeded, and budget the hours (R2-01).
2. `tune_theta` runs on the dev injections plus the dev-clean pool, and θ is frozen in config, with `verifier_version` bumped.
3. Re-verify the eval partition with the frozen θ.
4. Only then sample and adjudicate up to 100 eval failures per writer.

Add a test that `sample_failures` refuses verdicts whose `verifier_version` differs from the frozen one.

## Commands run
Not applicable (architecture mode). The arithmetic in R2-01 comes from the BUILD_PLAN §2 and §4 figures. No new external claims were introduced in v0.2 that needed a web check; the facts used were verified in round 1.
