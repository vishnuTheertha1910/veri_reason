# Review: change request CR-01 (installment aggregates per instalment), round 1
Verdict: CHANGES_REQUIRED
Summary: Option A is correct and is the right choice. The key question is now settled by data, and the arithmetic holds (the measured counts are below the CR's bounds). One MAJOR remains: the CR keeps "no payment recorded = unknown" and backs that with a claim nobody measured. On the real data, never-paid instalments are as common as truly underpaid ones. The fix is text only: state the counts and put the choice to Vishnu. Four MINOR findings and one SUGGESTION are also listed.

## Verification done by the reviewer (read-only, real interim Parquet)
Script: `.venv/Scripts/python.exe -I <scratchpad>/chk.py` and `chk2.py`. They load `data/interim/installments.parquet` (all 7 columns) and group with the CR's 3-part key and `dropna=False`. `rel_tol = 1e-6`.

| Quantity | Value |
|---|---|
| rows / NaN in DAYS_INSTALMENT / NaN in AMT_INSTALMENT | 13,605,401 / **0** / **0** |
| NaN in AMT_PAYMENT / NaN in DAYS_ENTRY_PAYMENT | 2,905 / 2,905 |
| negative AMT_PAYMENT / zero AMT_PAYMENT / zero AMT_INSTALMENT rows | 0 / 1,440 / 290 |
| instalments, 3-part key (SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) | 12,862,309 (matches the EDA json) |
| distinct 2-part keys (SK_ID_PREV, NUM_INSTALMENT_NUMBER) | **12,861,994** |
| 2-part keys with more than one due day / 3-part instalments inside them | **303 / 618** |
| instalments whose AMT_INSTALMENT varies across rows | 89,584 (0.70%); 0 of them are underpaid under "due = max" |
| underpaid instalments under "due = max" / under "due = min" | **2,934 / 2,934** |
| applicants with INST_UNDERPAID_SHARE > 0: all installments applicants | 2,796 of 339,587 (**0.82%**) |
| the same, among the 307,511 application rows | **2,488 (0.81%)** |
| underpaid instalments short by < 1 unit / < 10 units / < 1% of due | 128 / 365 / 623 |
| zero-due instalments / of those flagged underpaid | 264 / 0 |
| instalments with no known payment (`n_paid == 0`) | **2,891** (2,877 single-row) |
| applicants with such an instalment / also with a real underpaid instalment | **1,249 / 494** |
| DAYS_INSTALMENT of no-payment instalments: 10% / 50% / 90% quantiles | −1765 / −492 / −9 |
| share of no-payment instalments that are the credit's last instalment number | 0.44 |
| max AMT_INSTALMENT | 3,771,487.8 |
| groupby time / RSS after the load and an 8-aggregation groupby | 5.1 s / 1,828 MiB (current RSS, not peak) |

Arithmetic checks:
- 1,295,493 × (1 − 0.9975492) = 3,175.0. The CR's bound is correct, and the measured 2,934 instalments are below it.
- 13,605,401 × 7 × 4 B = 381 MB.
- 2 × 13,605,401 × 4 B = 109 MB.
- 1e-6 × 3,771,487.8 = **3.77 units** (see R1-02).

## Answers to the orchestrator's questions
1. **Option A** is correct. It is also the simplest option that fixes the false flags *and* keeps one unit of analysis. C has less code, but it leaves INST_COUNT inflated by split payments and per-row LATE (3.0% of applicants differ). It also costs the 14→13 churn in AGGREGATE_COLUMNS, the tests, the taxonomy, §5.1 and DEC-02. B has the mixed-denominator problem and still needs the groupby. D pays A's cost and C's churn. I agree with A.
2. **The key is settled by evidence, not left to Task 1.4b.** The 3-part key gives 12,862,309 instalments and the 2-part key gives 12,861,994. Only 303 (SK_ID_PREV, NUM_INSTALMENT_NUMBER) pairs carry more than one due day. Under the 2-part key, those pairs would need a rule to choose the due day, and "late" would become ambiguous. So the 3-part key is right, the choice changes 0.005% of instalments, and the orchestrator's 2-part wording was simply imprecise. Task 1.4b may still record the count as a regression value, but the CR must state the answer (R1-03).
3. **The definitions are correct as written.**
   - Late uses max DAYS_ENTRY_PAYMENT.
   - Underpaid is the summed payment against max due, with a relative tolerance. "Due = max" is robust: due = min gives the same 2,934.
   - Zero due gives 0.0. This was measured: 264 such instalments, 0 flagged.
   - INST_COUNT counts instalments.
   - The proof that INST_MAX_DAYS_LATE is equivalent is sound. The due day is constant within the key, clipping at 0 is monotone, and all-NaN groups skip the same way in both versions.
   - Where the definitions fall short is the NaN-payment semantics (R1-01).
4. **Sparsity: keep the feature (A, not C or D).** Measured: 0.81% of application rows have a non-zero value, which is about 1,740 in train at 70%. XGBoost handles a mostly-zero column at no cost. Family grouping also means the feature never stands alone in a letter. Dropping it costs more documentation churn than keeping it. One condition: the CR must record the measured sparsity, so that nobody later presents this feature as a major driver.
5. **The plan is acceptable.**
   - RAM: the 3–3.5 GiB estimate is conservative. The reviewer's groupby used 1.8 GiB RSS including the load, and ran in about 5 s.
   - Tasks 1.4a and 1.4b stay within 5 files each.
   - The re-verification list is complete, and its mutation test is the right one.
   - The schema_version bump from 1 to 2 is justified: the meaning changes, and no real-data `features.parquet` exists yet (`data/processed/` is absent).
   - The test literals `feature_schema_version="1"` in `tests/test_engine.py:66` and `tests/test_schemas.py:44` are fixture strings, not read from config, so they do not need to change.
6. **No taxonomy or letter change is needed.**
   - `repayment_history` keeps the same 5 features.
   - The label and tip are true under the new definitions.
   - No template or rule names "underpaid".
   - Steps 2–4 code does not read INST_* by name. It is affected only through the rebuilt features, and the §6 plan covers that.
   - One wording point: the family's alias list includes "missed payment". Under R1-01, never-paid instalments do *not* feed the family's features, which makes that alias slightly ironic. It still does no harm, because the alias is verifier vocabulary and not a claim.

## Findings

### R1-01 [MAJOR] "No payment recorded" is treated as unknown, and the CR backs this with a claim nobody measured; it is as common as true underpayment
Where: CR-01 §2 "Considered and not proposed", first bullet; §4.1 rules 4–5; the DATA_PLAN bullet in §4.2.
Problem:
- The CR rejects counting a missing payment as underpaid because "The real data showed no problem with them". No run measured them.
- Measured: 2,891 instalments have no payment amount or date. That is about the same number as the 2,934 truly underpaid instalments. They fall on 1,249 applicants, and 755 of those have no other underpaid instalment.
- They are not a "not yet due" edge effect. Their median due day is 492 days before the application (10% quantile −1765), and 44% are the last instalment of their credit.
- Under rules 4–5, such an instalment counts in INST_COUNT but drops out of both shares. As a result, an applicant who never paid an instalment shows a *lower* underpaid share and late share than one who paid 1 unit short. For a project whose point is faithful reasons, that is a visible gap.
- The fix does not have to change the semantics. It has to be honest and decided by Vishnu, because whether these rows are missed payments or data artefacts is UNVERIFIED (the Kaggle column descriptions do not say).
Fix:
1. Replace the unsupported sentence with the measured counts above, marked as reviewer-measured until Task 1.4b reproduces them.
2. Add question 4 to §7. Should an instalment with no recorded payment count as (a) unknown, the current rule, or (b) underpaid = 1 and late = 1? Under (b), days_late is still NaN, because there is no payment date.
3. Recommendation: (a) for v1.1, to keep the scope minimal, plus a one-line known-limitation note in DATA_PLAN §3.2. Choosing (b) is also defensible, and only rules 4–5 and one test change.
4. Either way, Task 1.4b adds `n_instalments_no_payment` and `n_applicants_no_payment` to the json.
Interview risk: "So a borrower who skipped an instalment entirely looks better on your 'underpaid' feature than one who was ₹1 short?" Without a recorded decision, there is no answer to that question.

### R1-02 [MINOR] The tolerance claim is false: 1e-6 is not "far below one currency unit on any amount"
Where: CR-01 §4.1, the "Why per instalment" paragraph. The same claim appears as "far below one cent" in the `configs/default.yaml:43` comment, which the CR moves.
Problem: the largest AMT_INSTALMENT is 3,771,487.8, and 1e-6 of that is 3.77 units. The tolerance itself is fine, since float32 spacing at that magnitude is 0.25. The sentence is what is wrong, and it is going into the frozen ARCHITECTURE text.
Fix: write "1e-6 of the amount due: at most about 3.8 units on the largest instalment (3,771,488), where the float32 spacing is 0.25". Correct the config comment when the key moves.

### R1-03 [MINOR] The key question is presented as open, but the evidence already settles it
Where: CR-01 §1 "A key detail…", §5.1 (`n_prev_number_pairs` "settles the 2-part vs 3-part key question"), §7 Q2.
Problem:
- The reviewer measured 12,861,994 2-part keys against 12,862,309 3-part keys; only 303 pairs have more than one due day.
- Leaving the question "to 1.4b" makes the frozen text depend on a run that has not happened yet.
- Also, `dropna=False` is justified for "a row with a missing due day", but DAYS_INSTALMENT has 0 NaN in the data.
- NUM_INSTALMENT_VERSION is not in the key, so 89,584 instalments (0.70%) mix rows with different AMT_INSTALMENT. "Due = max" leaves 0 of them underpaid, and "due = min" gives the same 2,934 underpaid instalments, so the choice is robust. The CR does not say any of this.
Fix:
- State the 3-part key as decided, citing these counts as reviewer-measured, to be reproduced by 1.4b.
- Change Q2 to a confirmation rather than an open question.
- Keep `dropna=False`, as a guard only ("0 NaN measured").
- Add one sentence: "NUM_INSTALMENT_VERSION is not used; the 0.70% of instalments with varying AMT_INSTALMENT are classified identically under due = max or min."

### R1-04 [MINOR] The §11 R1 risk text is listed as affected, but no new text is given
Where: CR-01 header "Affects … the R1 risk text in §11". ARCHITECTURE.md line 1157 says "one groupby over 5 columns (about 270 MB of raw arrays)".
Problem: under A there are 7 columns, about 381 MB, and two groupbys. The CR gives replacement text for §4.2, DATA_PLAN and BUILD_PLAN, but not for R1. The architect would have to make it up after approval.
Fix: add the exact replacement cell: "instalment groupby then applicant groupby over 7 columns (≈ 381 MB raw arrays, arithmetic); EDA peak 2,849.5 MiB measured".

### R1-05 [MINOR] The measured sparsity and shortfall sizes should replace the derived bound in the frozen text
Where: CR-01 §1 "Derived by arithmetic", §2(A) Cons.
Problem: the bound of ≤ 0.94% is correct, but the real figure is now known: 0.81% of application rows. Of the 2,934 underpaid instalments, 365 are short by less than 10 units and 128 by less than 1 unit. That is relevant to whether the feature's letter label is fair.
Fix: cite the measured figures (reviewer-measured, reproduced by 1.4b through `n_underpaid_instalments` and `share_applicants_underpaid_nonzero`). Keep the derivation as the sanity check.

### R1-06 [SUGGESTION] Consider an absolute floor on the shortfall
Where: §4.1 rule 4.
Problem: 128 instalments are "underpaid" by less than 1 unit, and the smallest relative shortfall is 2.7e-6. These look like rounding in the source data, not real shortfalls.
Fix (optional): underpaid = `paid < due − max(due × rel_tol, abs_tol)`, with `abs_tol` (for example 1.0) in config. This is not required. Without it, the effect is at most about 128 instalments out of 12.9 M.

## Interview defensibility
Vishnu can justify A in two sentences: "The table has one row per payment, so one instalment paid in two parts was flagged twice as short. We measured that 99.75% of the flags were false, so we judge each instalment once, on its total and its last payment date." R1-01 is the only answer he could not give today.
