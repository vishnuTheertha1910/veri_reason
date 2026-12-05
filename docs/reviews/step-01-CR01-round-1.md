# Review: step 01, CR-01 implementation (Tasks 1.4a/1.4b), round 1
Verdict: APPROVED
Summary: The code matches CR-01 rev 3 and ARCHITECTURE v1.1 §4.2, rule by rule. I re-derived every fixture and `SPLIT_ROWS` value by hand. All 6 real regression counts match my own measurements, and the builder's two explanations reproduce exactly. Two mutations survive (a boundary case and a guard with no test); both are MINOR. The doubled groupby is acceptable.

## Commands run
- `.venv/Scripts/python.exe -m pytest -q` → `224 passed in 37.18s`
- `.venv/Scripts/ruff.exe check .` → `All checks passed!`
- `.venv/Scripts/ruff.exe format --check .` → `63 files already formatted`
- `git diff -- verireason/data/{features,eda,load}.py configs/default.yaml tests/...` was read in full.
- Mutations: `verireason/`, `tests/` and `configs/` were copied to `<scratchpad>/mut`. `PYTHONPATH` pointed at the copy, and `features.__file__` was printed to confirm it. Each mutation then ran `pytest -q tests/test_aggregates.py tests/test_eda.py`, and the file was restored afterwards (`diff` printed "restored"):

| id | mutation in `instalment_level` | result |
|---|---|---|
| M1 | `amount_known` loses the `n_paid > 0` guard | killed (5 tests, incl. `test_instalment_with_no_payment_is_counted_but_not_in_shares`) |
| M2 | `last_entry` max → min | killed (`test_last_part_decides_late`, 2 eda tests) |
| M3 | `paid` sum → max | killed (5, incl. `test_split_payment_counts_once`) |
| M4 | `paid < due − allowed` → `<=` | **survived** (27 passed) → R1-01 |
| M5 | `due` max → min | killed, but only by `n_instalments_due_varies` in test_eda; no feature test notices it. This is acceptable, because max and min classify identically on the real data |
| M6 | `late` loses `.where(day_known)` | killed (3) |
| M7 | `dropna=False` removed | **survived** (27 passed) → R1-02 |
| M8 | 2-part key | killed |

The builder's own M1 (per-row revert) and M2 (abs_tol dropped) were not re-run, because M3 and the shortfall test cover the same ground.

- Real-data check: `.venv/Scripts/python.exe -I <scratchpad>/chk4.py`. It imports the shipped `instalment_level` and `row_level_shares` and computes the share of applicants that differ, with float32 vs float64 per-applicant means:

| tol | share | float32 | float64 | applicants at \|diff\| ≈ 0.1 |
|---|---|---|---|---|
| abs 0 | underpaid | 0.25706317841556287 | **0.260879680073503** (= v1.0 log) | 1,296 |
| abs 0 | late | 0.029998998757281094 | **0.029895929653864502** (= v1.0 log) | 275 |
| abs 1 | underpaid | 0.2571515233613485 (= v2 log) | 0.26106520445965287 | 1,329 |

## Verification against the plan and the evidence
- **Code vs CR rev 3 / ARCHITECTURE v1.1 §4.2:**
  - The key, `sort=False` and `dropna=False` match.
  - due = max, paid = sum, n_paid = count, last_entry = max, as specified.
  - `paid < due − max(due·rel_tol, abs_tol)` is strict, as specified.
  - Underpaid is NaN when `n_paid == 0` or due is NaN.
  - Late and days_late are NaN when the day is unknown, and days_late is clipped at 0.
  - The per-applicant size, mean, mean and max are all float32.
  - `INSTALLMENT_INPUTS` gains the 2 IDs, and `build_feature_table` passes both config tolerances.
  - The config is as specified: two keys, `schema_version: 2`, the old key removed, and the corrected comment.
  - eda imports the definition and does not redefine it.
- **Fixture hand values (re-derived):**
  - 100002: instalment (15,1) is 50 days late. For (15,2), the last payment is on day −172, before the due day −170, so it is not late; it is paid 1000 ≥ 999, so it is not underpaid. That gives COUNT 2, LATE 0.5, MAX 50 and UNDERPAID 0 ✓.
  - 100001 and 100003 are unchanged, since each of their instalments has one row ✓.
  - `test_main_writes_summary_json`: 4 + 2 + 2 = 8 instalments, 1 of them multi-row ✓.
- **`SPLIT_ROWS` hand values (re-derived):**
  - Row-level vs feature underpaid: [1, 0, 1, 1, 1/3] vs [½, 0, 1, 0, 0]. Ranks [4,1,4,4,2] vs [4,2,5,2,2], giving cov 5, var 8 and 8, so ρ = 5/8 ✓. Applicants that differ: 3/5 ✓.
  - Late: [⅓, ⅓, 0, 0, 0] vs [½, ⅓, 0, 0, 0]. ρ = 7.5/√60 ✓. Differ: 1/5 ✓.
  - Flagged rows: 8. False flags: 5 (A1 2, D1 2, E3 1) ✓.
  - Counts: 2 underpaid (A2, C1), 9 prev-number pairs, 1 due-varies (E3), 1 no-payment ✓.
- **Real counts vs my CR-01 round-1/round-2 measurements:**
  - n_underpaid_instalments: 2,806 = 2,806.
  - Application rows with a non-zero underpaid share: 2,372 = 2,372.
  - due_varies: 89,584 = 89,584.
  - prev-number pairs: 12,861,994 = 12,861,994.
  - no-payment instalments: 2,891 = 2,891.
  - no-payment applicants: 1,249 = 1,249.
  - INST_COUNT == 0: 15,868 = 307,511 − 291,643 (round 1) ✓.
- **0.99765 / 0.0999 shift: holds.**
  - The rows newly counted as false flags are 1,295,493 × (0.9976541749 − 0.9975491956) = 136.
  - The 128 removed instalments match that: 120 single-row (= `n_single_row_flags_within_tolerance`) plus 8 two-row instalments (16 rows) gives 136 ✓.
  - With abs_tol = 0, the builder's run reproduces 0.9975491955572126 and ρ = 0.10195757929277309 exactly.
- **0.2571 diagnostic: holds.**
  - Computing the instalment side with float64 means reproduces both v1.0 log values to every digit (table above).
  - Cause: about 1,300 applicants sit exactly on the `> 0.1` threshold, and the float32 vs float64 rounding decides which side they fall on.
  - One wording nit in the report: the effect goes in opposite directions for the two shares. In float32, underpaid drops (0.2609 → 0.2571) but late rises (0.02990 → 0.03000), so "tipped them over" is true only for underpaid.
  - This is a diagnostic only; no feature is affected.
- **Doubled groupby (EDA peak 3,428.9 vs 2,849.5 MiB): acceptable.**
  - The split check now runs 4 passes over the 13.6 M rows: `aggregate_installments` → `instalment_level`, `instalment_level` again, `instalment_diagnostics`, and the 2-part `ngroups`.
  - It is a one-off diagnostic, well under the 6 GB target and Colab's RAM.
  - The feature build, the path that matters, runs it once (peak 2,531.2 MiB, 9 s).
  - A cheap fix exists (SUGGESTION R1-04), but it is not required.

## Findings

### R1-01 [MINOR] The strict "short by more than 1 unit" boundary is not pinned (mutation M4 survives)
Where: `tests/test_aggregates.py::test_shortfall_within_one_unit_is_not_underpaid`.
Problem: the test uses shortfalls of 0.5 and 1.5, so changing `<` to `<=` keeps all 27 tests green. ARCHITECTURE §4.1 says "short by *more than* max(…)", so a shortfall of exactly 1.0 must give 0.
Fix: add a third row, `(1, 10, 3, -40, -40.0, 500.0, 499.0)`, and expect `[0.0, 1.0, 0.0]`. 500 and 499 are exact in float32, so the boundary is tested exactly.

### R1-02 [MINOR] The `dropna=False` guard has no test (mutation M7 survives)
Where: `features.instalment_level` (the docstring says "dropna=False is a guard") and ARCHITECTURE §4.2 rule 2.
Problem: the documented behaviour, "a NaN key value still forms an instalment instead of vanishing", is never exercised. Removing the argument changes nothing in the suite. The real data has 0 NaN in the key, so there is no effect on results today. But it is a stated rule with no test, and the engineering guidelines name each rule's test.
Fix: one test with a row whose DAYS_INSTALMENT is NaN and whose payment is known. Assert that it counts in INST_COUNT, has `late` NaN, and has `underpaid` 0 or 1 as the amounts give.

### R1-03 [MINOR] Commit hygiene: `configs/default.yaml` mixes CR-01 hunks with uncommitted Step 4 hunks
Where: in `git diff configs/default.yaml`, the `rashomon.version`, `rashomon.min_members`, `stability.boot_seed` and `ci_level` lines are Step 4 work.
Problem: the report says the "Step 4 keys [are] untouched". That is true of the builder's edit, but a plain `git add configs/default.yaml` would commit Step 4 config inside the CR-01 commit.
Fix (orchestrator): stage only the CR-01 hunks (`git add -p` is unavailable here, so apply the hunk with `git apply --cached`), or commit CR-01 together with Step 4 and say so in the message.

### R1-04 [SUGGESTION] Run the instalment groupby once in the EDA check
Where: `eda.installment_split_check`, which calls both `aggregate_installments(inst, …)` and `instalment_level(inst, …)`.
Fix: move the applicant step into `features.applicant_installment_aggregates(per)`, so that `aggregate_installments` is `instalment_level` followed by that function. eda then calls `instalment_level` once and passes `per` to the new function. The comparison is still against the shipped code path, and this saves about 580 MiB of peak RSS and one groupby. It is optional: the current cost is within budget.

## Notes (no action)
- The `PerformanceWarning` at `features.py` `feats.insert` is pre-existing and outside the scope of this change.
- `share_applicants_differ` sits on a cliff at exactly 0.1. The report already says to use an epsilon if it ever drives a decision. Agreed.
