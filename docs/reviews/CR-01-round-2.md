# Review: change request CR-01 (installment aggregates per instalment), round 2
Verdict: APPROVED
Summary: All 6 round-1 findings are resolved. Every number the CR quotes matches the reviewer's round-1 measurements. The new floor rule is correct, and on the real data it removes exactly the 128 rounding-sized flags. Two MINOR findings remain and can be fixed during the post-approval doc edits; neither blocks approval.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | The unsupported sentence is gone. The counts are quoted correctly: 2,891 instalments, 1,249 applicants, quantiles −1765 / −492 / −9, 44% last instalment. Vishnu's choice (A, unknown) is recorded in rule 4, §4.4 and the DATA_PLAN known limitation. Task 1.4b adds both no-payment counts. See R2-01 for one count that is now stale. |
| R1-02 | resolved | §4.1 now says "at most about 3.8 units … float32 spacing 0.25". The false config comment is named, with exact replacement text. Amounts are given in currency units. |
| R1-03 | resolved | The key is stated as decided, citing 12,862,309 vs 12,861,994 and the 303 pairs (618 instalments). The NUM_INSTALMENT_VERSION sentence is added. `dropna=False` is kept as a guard only. Q2 is now a confirmation. |
| R1-04 | resolved | §4.3 gives the exact replacement for the R1 mitigation cell. |
| R1-05 | resolved | The measured sparsity and shortfall sizes are quoted, and the condition "not presented as a major driver" is added. See R2-01: these figures are for the relative-only rule. |
| R1-06 | resolved | Rule 4 is now `paid < due − max(due × rel_tol, abs_tol)`. It has a config key, a test (0.5 → 0, 1.5 → 1) and a mutation check. |

## Check of the floor rule (reviewer, read-only, real interim Parquet)
Script: `.venv/Scripts/python.exe -I <scratchpad>/chk3.py`. Same 3-part key; `due` and `paid` are float32, as the builder's code will see them.

| Quantity | Value |
|---|---|
| underpaid, relative tolerance only / with the 1-unit floor | 2,934 / **2,806** |
| flags removed / flags added by the floor | **128 / 0**. All 128 have a shortfall below 1, and none is exactly 1 |
| the same rule computed in float64 | 2,806 (the float32 result is not an artefact of precision) |
| instalments with due > 1,000,000 (where the relative part exceeds 1 unit) / underpaid among them | 6,840 / **0** |
| applicants with INST_UNDERPAID_SHARE > 0 under the floor rule: all installments applicants | 2,669 of 339,587 (0.79%) |
| the same, among the 307,511 application rows | **2,372 (0.77%)** |
| no-payment applicants with no other underpaid instalment, under the floor rule | **760** (755 under the relative-only rule) |

Correctness of the rule:
- The inequality is strict, so a shortfall of exactly 1 unit is not underpaid. This matches "short by more than max(…)" in §4.1, and the test pair 0.5 / 1.5 pins both sides.
- Zero due: `paid ≥ 0 > −1`, so the result is 0.0. The rule also never flags an instalment with 0 < due ≤ 1, which is correct, because a shortfall can never exceed 1 there.
- Fixture hand values are unchanged. The shortfalls in 100001, 100003 and `SPLIT_ROWS` A2 and C1 are all 100. D1 is a few ulps, which is 0 under either tolerance.
- Moving `test_float32_split_is_not_underpaid` with `abs_tol=0` is the right call. Without it, the floor would hide the relative part.

## Findings

### R2-01 [MINOR] Two quoted figures refer to the relative-only rule, not the rule Vishnu adopted
Where:
- §1 "How rare…" and §2(A) Cons: 0.81%, 2,488;
- §4.4 and the DATA_PLAN known limitation: "755 with no other underpaid instalment";
- §5.1 `n_underpaid_instalments`: "2,934 − about 128".
Problem: under the adopted floor rule, the measured values are:
- 2,806 underpaid instalments;
- 2,372 application rows (0.77%);
- 760 no-payment applicants with no other underpaid instalment.

The §4.4 text is going into frozen ARCHITECTURE §4.2, so it should match the rule that ships.
Fix: during the post-approval doc edits:
- in §4.4 and DATA_PLAN, use 760 and state "under the 1-unit floor";
- quote 0.77% / 2,372 as the shipped sparsity, keeping 0.81% as the relative-only figure;
- set the 1.4b expected `n_underpaid_instalments` to exactly 2,806 (reviewer-measured).

No re-review is needed.

### R2-02 [MINOR] Say which tolerance actually does the work
Where: §4.1 "Tolerance" bullets.
Problem: on this data, the floor alone decides every classification:
- the relative part only exceeds 1 unit when due > 1,000,000 (6,840 instalments);
- no underpaid instalment has due > 1,000,000.

The text reads as if the relative part is the main guard against float32 rounding. An interviewer could ask why there are two tolerances when one never binds.
Fix: add one sentence: "On the real data the 1-unit floor decides every case (0 underpaid instalments have due > 1,000,000); the relative part is kept as a guard for float32 rounding on very large amounts and is tested on its own." Keep both keys: they are cheap and already tested.

## Interview defensibility
- **Option A:** "one row per payment, so split instalments were double-flagged; 99.75% false; we judge each instalment once, on its total and its last payment date".
- **The floor:** "a shortfall of 1 unit or less is rounding; it removed 128 of 2,934 flags".
- **The known limitation:** "never-paid instalments are treated as unknown, by decision, with counts reported".

Each can be stated in two sentences.
