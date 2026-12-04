# Review: step 01, round 3
Verdict: APPROVED
Summary: R2-01, R2-02 and R2-03 are resolved, and I verified each one by experiment. The tolerance is applied in both places, and its counterexample test is real: the float32 parts are shown to sum below the amount due. The 3 round-2 survivors are killed, and 5 of my 7 new mutants are killed. Of the 2 survivors, one is an equivalent mutant and one is a coincidental-value test gap (MINOR). The worst-case RAM projection falls from about 6.1 GB to about 3.0 GB. Three MINOR findings remain, none blocking.

## Status of previous findings
| id | status | note |
|---|---|---|
| R2-01 | **resolved** | `paid_in_full = paid >= due * (1 - rel_tol)` drives both the false-flag count (`n_flagged` summed over instalments paid in full) and instalment-level `underpaid = ~paid_in_full`. The tolerance comes from config (`amount_rel_tol: 1.0e-6`). `test_fully_paid_float32_split_is_not_underpaid` asserts 3 things: the float32 sum really is below due, the instalment counts as paid in full at the configured tolerance, and it counts as underpaid at `rel_tol = 0`. So the test is not tautological. My mutant P1 (tolerance ignored) is KILLED by 3 tests. The builder is right that my `858.263 + 858.262` example sums exactly in float32. Replacing it with a searched counterexample is the correct move. |
| R2-02 | **resolved** | N4, N5 and N6 are all KILLED on the round-2 code. N4 is caught by `test_change_request_rule_is_either_condition`; N5 and N6 by the hand-computed split-check test and `test_instalment_level_shares_per_applicant`. |
| R2-03 | **resolved** | There is now one `agg()` pass, `SK_ID_CURR` is out of the key, and `del inst` frees the table before the per-applicant means. The run reports `peak_rss_mb_so_far`. My standalone run on the same worst-case 3M-row file (almost every row its own instalment) peaked at **785 MiB**, against 1,462 MiB in round 2. That is about 210 B/row, or roughly 3.0 GB at 13.6M rows (estimate). "One previous credit = one applicant" is now reported as `n_instalments_with_several_applicants` instead of being assumed, and it works: my random-key synthetic file produced 8 such collisions and the field reported 8. No test covers it, though (R3-01). |

**The frozen `INST_UNDERPAID_SHARE` exact compare: reporting is enough.**
- On a single-row instalment, equal source decimals parse to the same float32, so the frozen feature has no rounding bias.
- What remains is a genuine shortfall smaller than the tolerance in the source data. That is a semantic question for the change-request decision, not a defect in the code.
- `n_single_row_flags_within_tolerance` measures it, and those flags also count in `share_false_underpaid_rows`. Any real effect therefore feeds the D-004 trigger.
- Changing the frozen definition here would bypass the change-request process. Reporting it is the correct call.

## Findings

### R3-01 [MINOR] Two diagnostic outputs can be wrong without failing a test
Where: `tests/test_eda.py`; `eda.installment_split_check`.
Problem: mutants run against `tests/test_eda.py`:
- **P3**: `n_instalments_with_several_applicants` hard-wired to 0 survives. The fixture never puts one `SK_ID_PREV` under 2 applicants, so the check that replaced the assumption is untested.
- **P7**: dividing the false-flag count by `len(per)` instead of `n_flagged` survives, because the fixture has `n_flagged == n_instalments == 7`, so the "4/7" passes by coincidence.
- **P2** (dropping `amount_known` from `paid_in_full`) also survives, but it is equivalent: an instalment with no known payment has no flagged rows, so it contributes 0 either way. Not a finding.

Fix: in the hand-computed fixture, add one row whose `SK_ID_PREV` belongs to a second applicant and assert the count is 1. Also make `n_flagged` differ from `n_instalments`, for example with one unflagged single-row instalment, and re-derive the shares. This can be done in the Step 2 builder pass or before the commit; it does not block the Colab run.

### R3-02 [MINOR] The config comment overstates how small the tolerance is
Where: `configs/default.yaml`, `eda.split_check.amount_rel_tol`: "1e-6 is far below one cent on any instalment in the data".
Problem: a relative 1e-6 is one cent only at a due amount of 10,000. At 1,000,000 it is 1 currency unit. If the largest instalments are in the millions (community-reported, not yet measured), it is a few units. That is still needed, since float32's ulp at those amounts is about 0.25, and it is immaterial to the shares. But the comment is factually wrong, and an interviewer reading the config would catch it.
Fix: reword it as "1e-6 relative: about 1 cent at 10,000 and about 1 unit at 1,000,000; must exceed the float32 ulp (about 6e-8 relative) of summed parts". Optionally record max `AMT_INSTALMENT` in the check's output.

### R3-03 [MINOR] The RAM figure is still an estimate until Colab
Where: report, Round 2 fixes, R2-03.
Problem: none in the code. The builder's 2.8 GiB and my roughly 3.0 GB are both linear extrapolations from synthetic data. They are labelled correctly.
Fix: when Vishnu pastes the run, replace the estimate with the pasted `peak_rss_mb_so_far`. If it exceeds 6 GB, apply the seeded `SK_ID_PREV` sample already named as the fallback.

## Commands run
```
.venv/Scripts/python -m pytest -q        → 83 passed in 6.25s
.venv/Scripts/ruff check .               → All checks passed!
.venv/Scripts/ruff format --check .      → 43 files already formatted
cp repo → <scratchpad>/mut3; verireason.__file__ → scratch copy; full suite there → 83 passed
python <scratchpad>/mutate_r3.py         (each mutant vs tests/test_eda.py, file restored after)
  KILLED   N4 trigger or→and                     (test_change_request_rule_is_either_condition)
  KILLED   N5 late uses min                      (2 tests)
  KILLED   N6 key drops NUM_INSTALMENT_NUMBER    (2 tests)
  KILLED   P1 tolerance ignored                  (3 tests)
  SURVIVED P2 amount_known dropped               (equivalent mutant; see R3-01)
  SURVIVED P3 several-applicants count forced 0  (R3-01)
  KILLED   P4 single-row condition dropped
  KILLED   P5 instalment late >=
  KILLED   P6 spearman < → <=
  SURVIVED P7 false-share denominator = n_instalments (R3-01)
python <scratchpad>/ramsplit3.py         → worst-case 3M rows: import 154 MiB, peak 785 MiB after split check, 1.8 s;
                                           n_instalments 2,999,992, n_instalments_with_several_applicants 8
```
