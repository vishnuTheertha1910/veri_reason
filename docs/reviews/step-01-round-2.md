# Review: step 01, round 2
Verdict: CHANGES_REQUIRED
Summary: All 10 round-1 findings are resolved or acceptably answered. All 5 round-1 survivors are now killed, and the R1-03 semantics are correct. One new MAJOR remains, in the R1-02 diagnostic: the exact float comparison `sum(parts) >= due` counts about 11% of fully paid split instalments as underpaid (measured on a synthetic probe). That biases the pre-registered change-request rule towards "no change". The fix is a configured tolerance and one test. It must land before the Colab run, because the run is what the diagnostic exists for.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | **resolved** | I re-ran M1, M2, M3, M6 and M8 on a fresh scratch copy, and all 5 are KILLED, each by the new test named in the report (see Commands run). |
| R1-02 | **partially resolved** | The structure is right. `INSTALLMENT_INPUTS` keeps the feature path on the 5 frozen columns, and the row-level side reuses `aggregate_installments` itself, so no aggregate definition changed. The rule is in config and labelled provisional. The comparison is numerically biased, though (R2-01), and the decision logic is under-tested (R2-02). |
| R1-03 | **resolved** | `ratio_rows = active & debt.notna() & credit.notna()` is applied to both sums, so 100003 goes from 1.2 to 1.0. `sum(min_count=1)` turns all-NaN into NaN (100002). This matches §4.2's "sum DEBT / sum CREDIT (active)" with pairwise-complete rows, so no change request is needed. Mutants N2 and N3 are KILLED. |
| R1-04 | **resolved** | `check_no_protected` runs on the final table before `to_parquet`, and a test leaks `CODE_GENDER` through `aggregate_bureau`. M8 is KILLED. The second call, on `test_rows`, survives removal (N1), but `test_rows` is a column subset of an already-checked table, so that call is defence in depth. Not a finding. |
| R1-05 | **resolved** | It is renamed to `n_nan_features`, and the docstring now states exactly what it counts. The Step 8 note was added. |
| R1-06 | **resolved** | `data/processed/manifest.json` hashes all 4 files, and a test checks each digest. |
| R1-07 | **resolved** | D-003 is in `DECISIONS.md`, and the schema has no `family_hint`. |
| R1-08 | **rejection accepted** | It is consistent with DATA_PLAN §4.2 (measure, then mitigate), and the per-table `peak_rss_mb_so_far` gives the measurement. |
| R1-09 | **resolved / rejection accepted** | The `FileNotFoundError` is handled and tested, and `median_grid_fit_seconds` was added. Rejecting `-dirty` is reasoned correctly: the pipeline itself writes into tracked `results/` before `tune`. HEAD sha plus `config_sha256` plus the input hashes is enough. |
| R1-10 | **deferral accepted** | It is recorded under the Step 8 notes. |

## Findings

### R2-01 [MAJOR] The split check compares float sums exactly, so it undercounts false "underpaid" flags
Where: `verireason/data/eda.py:106` (`group_paid >= group_due`) and `:117` (`per_inst["paid"] < per_inst["due"]`).
Problem:
- The parts of a split payment are separately rounded decimals stored as float32. Their sum lands a few ulps either side of `AMT_INSTALMENT`.
- Probe: 100,000 synthetic instalments with 3-decimal amounts in 2,000–200,000, each split into 2 parts that add up exactly in decimal. Comparing `paid < due`:
  ```
  float64 share full-paid split instalments judged underpaid: 0.11272
  float32 share full-paid split instalments judged underpaid: 0.11205
  with tolerance 0.01 (float32): 0.0
  ```
- So about 11% of truly fully paid split instalments are scored as underpaid. This has two effects:
  1. `share_false_underpaid_rows` is biased **down** by about 11% relative;
  2. the instalment-level underpaid share is biased **up**, which pulls the instalment-level side towards the row-level one and inflates Spearman ρ.
- Both errors push towards `change_request_triggered = false`. A pre-registered rule whose instrument leans one way is what a model-risk validator rejects.
- The frozen row-level feature is not affected: a single-row payment equal to its instalment is the same float64, hence the same float32.

Fix:
- Add `eda.split_check.amount_rel_tol: 1.0e-6` to config. A relative tolerance is needed because float32's ulp is about 0.25 at the largest instalment amounts (millions), so an absolute 0.01 is not enough there.
- Use `paid_in_full = paid >= due * (1 - rel_tol)` in both places: for `false_flags` and for instalment-level `underpaid = ~paid_in_full`.
- Add one fixture instalment whose 2 float32 parts sum just below due, for example due `1716.525` paid as `858.263 + 858.262` stored as float32. Assert that it counts as paid in full, and check that the test fails without the tolerance.

Interview risk: "Your diagnostic said the split-payment effect is not material. Was that because your comparison failed on rounding?"

### R2-02 [MINOR] The diagnostic's decision rule and its late side are untested (3 mutants survive)
Where: `tests/test_eda.py::test_installment_split_check_on_hand_computed_split_payments`.
Problem:
- **N4** (`or` → `and` in `triggered`) survives, because the fixture trips both conditions.
- **N5** (instalment late uses `min` instead of `max`) survives. With it, applicant 1's instalment-level late share becomes 0 instead of 1/2, but by coincidence ρ stays 1.5/√3 and the differ-share stays 1/3.
- **N6** (dropping `NUM_INSTALMENT_NUMBER` from the key) survives, because the fixture never has 2 instalments of one loan sharing a due day.

Fix:
- Assert the per-applicant instalment-level shares directly. The simplest way is to expose `by_instalment` through a small helper, or to test that helper.
- Add one case where exactly one rule condition holds, so `triggered` must be true under `or` and false under `and`.
- Add one same-day pair with different `NUM_INSTALMENT_NUMBER` values.

### R2-03 [MINOR] The split check's RAM is unmeasured and projects to about the 6 GB budget
Evidence: a synthetic 3M-row `installments_payments.csv` (my round-1 file, now read with 7 columns) gave a peak of 959 MiB after `csv_to_parquet` and **1,462 MiB** after `installment_split_check`, which took 1.7 s. That is about 440 B/row. Extrapolating linearly to 13.6M rows gives about 6.1 GB. My file is close to the worst case, with almost every row its own instalment, and the real table is probably similar since most instalments are single-row. This is an estimate, not a Colab measurement.
Problem: the Step 1 "Done when" requires peak ≤ 6 GB or a noted mitigation. The eda CLI records no peak RSS, so the run would not even show it. Colab's roughly 12 GB means an OOM is unlikely, and `summary.json` is written before the check, so a failure here would lose only the diagnostic.
Fix:
- Print and store `peak_rss_mb` in `installment_split_check.json`.
- Free the two `transform` series once `false_flags` is computed.
- Drop `SK_ID_CURR` from the group key: it is determined by `SK_ID_PREV`, so add it back with a `first()`. Alternatively, run the check on a seeded sample of `SK_ID_PREV` (`eda.split_check.prev_sample_share`), which keeps instalments whole.
- At minimum, note the projected peak and the mitigation in the report.

## Rejected and deferred items: judgement
All 4 are reasonable (R1-07 decided, R1-08, the R1-09 `-dirty` suffix, R1-10); see the status table. Rejecting `-dirty` is the better engineering call.

## String-literal and notebook scan
- `ast.parse` succeeds on every module under `verireason/data`, `verireason/model`, `verireason/artifacts.py`, `tests/` and `tests/fixtures/`.
- `grep -F '\n'` finds only intact `+ "\n"` and `"...:\n" +` escapes.
- Both notebooks compile with the `!` and `%` lines masked, and all code-cell outputs are empty. Notebook 01's PASTE cell names both JSON blocks and marks the rule as provisional.

## Commands run
```
.venv/Scripts/python -m pytest -q           → 80 passed in 7.99s
.venv/Scripts/ruff check .                  → All checks passed!
.venv/Scripts/ruff format --check .         → 43 files already formatted
cp repo → <scratchpad>/mut2; verireason.__file__ → scratch copy (work files untouched)
python <scratchpad>/mutate_r2.py            → 13 mutants
  KILLED  M1 threshold on test        (test_baseline_threshold_comes_from_valid)
  KILLED  M2 CI tail                  (test_bootstrap_ci_level_is_the_labelled_level)
  KILLED  M3 reference = boosters[0]  (test_reference_model_is_the_best_grid_model)
  KILLED  M6 skip apply_schema        (test_training_matrices_follow_the_schema)
  KILLED  M8 final-table guard removed (test_protected_column_in_the_final_table_raises)
  SURVIVED N1 test_features guard removed   (redundant guard; not a finding)
  KILLED  N2 ratio not pairwise        (test_bureau_aggregates[100003])
  KILLED  N3 overdue min_count dropped (test_bureau_aggregates[100002])
  SURVIVED N4 trigger or→and           (R2-02)
  SURVIVED N5 instalment late uses min (R2-02)
  SURVIVED N6 key drops NUM_INSTALMENT_NUMBER (R2-02)
  KILLED  N7 diff tolerance            (split-check test)
  KILLED  N8 due = sum not max         (split-check test)
python -c "<float rounding probe>"          → 11.3% (float64) / 11.2% (float32) of fully paid split instalments judged underpaid; 0.0 with tolerance (R2-01)
python <scratchpad>/ramsplit.py             → 3M rows: peak 959 MiB after parse (7 cols), 1462 MiB after split check, 1.7 s (R2-03)
ast.parse over all changed modules; notebook compile + empty outputs → OK
```
