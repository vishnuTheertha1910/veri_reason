# Review: step 01, round 1
Verdict: CHANGES_REQUIRED
Summary: The code matches the frozen spec on all 14 aggregates, DAYS signs and boundaries, COUNT=0/NaN, the protected drop, NaN-not-inf, unseen categories, the stratified split, the quantile and tie rule, and best-iteration slicing. Tests, ruff and format are green. Two MAJOR findings remain. First, my mutation run left 5 of 13 mutants alive, including "threshold fitted on test" and "reference is not the best config". Second, the split-payment diagnostic needs to go into this Colab run, because measuring it later would cost a second full run. Everything else is MINOR or SUGGESTION.

## Findings

### R1-01 [MAJOR] The selection logic behind the headline numbers is untested: 5 of 13 mutants survived
Where: `tests/test_policy.py`, `tests/test_train.py`. The code under test is `policy.baseline`, `train.tune`, `train.bootstrap_auc_ci` and `train.load_split_matrices`.
Problem: I mutated a scratch copy of the repo (never the work files) and ran the full suite on each mutant. Script: `<scratchpad>/mutate_review.py`.
```
SURVIVED | M1 threshold fitted on TEST not valid      (policy.py: fit_threshold(pd_test, share))
SURVIVED | M2 CI level wrong (tail = 1-level)         (gives a 90% CI labelled 95%)
SURVIVED | M3 reference = first grid booster          (train.py: reference = boosters[0])
SURVIVED | M6 load_split_matrices skips apply_schema  (the training side of the single code path)
SURVIVED | M8 protected-leak assert disabled          (see R1-04)
KILLED   | M4 early stopping on train | M5 unstratified 2nd cut | M9 late >= | M11 unseeded bootstrap
KILLED   | M12 absent cols not counted as null | M13 debt ratio over all credits
```
- **M1** breaks ARCHITECTURE §4.1: "Test is never used to choose anything". The test only checks that approval is 0.80 ± 0.05, which holds either way.
- **M3** produces a `model.ubj` that is not the model whose `val_auc` and params the manifest reports. Everything in Steps 3 to 8 would then explain the wrong model. The test asserts `manifest.val_auc == max(tuning.val_auc)`, which is computed from the table, not from `model.ubj`.
- **M2** would print a mislabelled CI in `baseline.json`.
- **M6** removes the training half of the R1-08 single path, and no test notices.

Fix: add 4 small tests.
1. `test_baseline_threshold_comes_from_valid`: load `model.ubj` and compute `fit_threshold(predict_pd(booster, X_valid), 0.2)`. Assert it equals `baseline.json["threshold"]`, using `load_split_matrices` from the test.
2. `test_reference_model_is_the_best_grid_model`: use a 2-config grid where config 1 wins. On the synthetic data, `max_depth: [1, 3]` should do it; assert `best_config_id == 1` first so the test cannot pass vacuously. Then assert that `predict_pd(model.ubj)` equals `predict_pd(grid/config_01.ubj)`, and that the manifest's `val_auc` equals `evaluate_auc(model.ubj, X_va, y_va)`.
3. `test_bootstrap_ci_level`: on the same (y, p), the CI at `level=0.5` must lie strictly inside the CI at `level=0.95`. Also, for a known resample vector, the bounds must equal `np.quantile(aucs, [0.025, 0.975])`. A monkeypatched `roc_auc_score` that returns `range(n)` makes this exact.
4. `test_training_matrices_follow_the_schema`: write a `features.parquet` whose column order differs from `feature_schema.json` and which has an extra column. Assert that `load_split_matrices` returns the schema's column order, its dtypes and its category lists.

Interview risk: "How do you know the threshold was not tuned on test, and that the model you explain is the one you selected?" At the moment the answer is "I read the code", not "a test proves it".

### R1-02 [MAJOR] Add the split-payment diagnostic now, so it runs in this Colab run (answer to the builder's possible change request)
Where: `verireason/data/load.py` `TABLES["installments"]`, `verireason/data/eda.py`, ARCHITECTURE §4.2 rows `INST_LATE_SHARE` and `INST_UNDERPAID_SHARE`.

**Is it a real correctness risk? Yes, for faithfulness, though not for AUC.**
- The features are computed per payment row. If one scheduled instalment is paid in 2 or more rows, every partial row has `AMT_PAYMENT < AMT_INSTALMENT` and is counted as "underpaid", even when the parts add up to the full amount. The denominator of both shares is also inflated by the extra rows.
- The model does not care about this: the feature is still predictive, whatever it measures.
- The letters do care. The `repayment_history` family would tell an applicant they underpaid when they did not. That attacks O2/O5 faithfulness, which is the project's core claim.
- Multi-row instalments are community-reported only. My WebSearch found no primary source ([gegznav write-up](https://gegznav.github.io/ds-projects/home-credit) confirms only the file's row count), so treat the existence and size of the effect as **UNVERIFIED**.

**Can it be measured without changing the frozen definitions? Yes.**
- Add `SK_ID_PREV` and `NUM_INSTALMENT_NUMBER` to `TABLES["installments"]["usecols"]`. That is +2 int32 columns, about 109 MB by arithmetic.
- Change `build_feature_table` to load only the 5 feature columns: `load_table("installments", [...5 cols...], cfg)`. The aggregate path then stays byte-for-byte the frozen definition.
- Add a diagnostic-only function `installment_split_check(cfg)` in `eda.py`. It writes `results/eda/installment_split_check.json`, aggregate-only, with:
  1. the share of scheduled instalments with more than one payment row, where a scheduled instalment is the group `(SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT)`;
  2. the share of row-level "underpaid" flags whose instalment group has `sum(AMT_PAYMENT) >= AMT_INSTALMENT`, i.e. false underpaid flags;
  3. per applicant, the Spearman ρ between the row-level and the instalment-level `INST_UNDERPAID_SHARE`, and the share of applicants where the two differ by more than 0.1;
  4. the same ρ for `INST_LATE_SHARE`, where instalment-level lateness is `max(DAYS_ENTRY_PAYMENT) > DAYS_INSTALMENT`.
- Put the 0.1 and any tolerance in `configs/default.yaml` under `eda:`.

**Recommendation: (a), measure first, but inside this step's Colab run, not afterwards.**
- Write the materiality rule down before the run, in the step report, so the result cannot be read to suit. My proposal is to raise a change request if (2) is above 10% **or** ρ in (3) is below 0.9. Vishnu confirms the thresholds.
- Option (b), a change request now, would rewrite a frozen definition on the strength of an unverified forum claim.
- Waiting until after the run costs a second Colab pass over the 690 MB file.
- If the rule triggers, the change request is small: aggregate per scheduled instalment first, then take the means. It goes through the CLAUDE.md process.

Interview risk: "Your letter says the applicant underpaid. Did they, or did they just pay in two parts?" The only defensible answer is a measured number.

### R1-03 [MINOR] `BUREAU_DEBT_CREDIT_RATIO` and `BUREAU_OVERDUE_SUM` mix rows with different missingness
Where: `features.py:163-176`; fixture applicant 100003 (`EXPECTED` gives 1.2).
Problem:
- The numerator sums debt over active rows where debt is known, and the denominator sums credit over active rows where credit is known. Fixture 100003 shows the result: a row with debt 200 and an unknown limit gives a ratio of **1.2**, which a letter would read as "you owe more than your credit".
- The reverse case biases the ratio towards 0. That is the likely common one in the real data, where `AMT_CREDIT_SUM_DEBT` is the column more often missing (community-reported; check `top_missing` once the bureau table is in the EDA).
- Separately, `groupby.sum` of an all-NaN group returns **0**, not NaN. So an applicant whose bureau rows all lack `AMT_CREDIT_SUM_OVERDUE` gets `BUREAU_OVERDUE_SUM = 0`, which reads as "nothing overdue" rather than "unknown". This contradicts DATA_PLAN §3.2's intent that missing is distinguishable.

Fix:
- Use pairwise-complete rows for the ratio: `both = active & debt.notna() & credit.notna()`, and apply `.where(both)` to both columns.
- Use `groups["overdue_amount"].sum(min_count=1)`.
- Update the 100003 expected values and add one fixture row for the all-NaN case. This sits inside §4.2's wording ("sum … (active)"), so no change request is needed; record the choice in the report's Assumptions.

### R1-04 [MINOR] The protected-column `AssertionError` can never fire
Where: `features.py:85-87`.
Problem: line 66 drops every protected column that is present, so `leaked` is always empty. Mutant M8 (`if False:`) survives. ARCHITECTURE C2 wants the guard on the **output**, but the only real output, the table written by `build_feature_table` after the joins, is never checked.
Fix: delete lines 85-87, and assert just before `to_parquet` in `build_feature_table`, on `table.columns`, and in `make_splits` on `test_features`. Then add a test that monkeypatches an aggregate frame to contain `CODE_GENDER` and expects the raise.

### R1-05 [MINOR] `n_null_fields` does not mean what its docstring says
Where: `features.py:111,125`; `test_features.py:192-195`.
Problem:
- The docstring says "missing cells in the input". In fact the function counts NaN **features**.
- So one missing `AMT_GOODS_PRICE` counts twice, once for itself and once for `CREDIT_GOODS`. A valid `DAYS_EMPLOYED` anomaly counts as a null.
- In serving, every thin-file applicant adds up to 7 NaN aggregates. The audit field therefore cannot tell "the lender did not send a field" apart from "the applicant has no history", which was the stated reason for having it.

Fix: rename it `n_nan_features` and correct the docstring now. Add a raw-field missing count in Step 8, where `service.required_fields` exists. Rename only; no logic change.

### R1-06 [MINOR] The hash of `test_features.parquet` is recorded nowhere
Where: `features.make_splits`, `train.tune` (`inputs`), DATA_PLAN §2 ("every Parquet writer also writes a sidecar entry in the artefact manifest").
Problem:
- The interim hashes are in `load_summary.json`, which is fine (deviation 3 accepted).
- `features.parquet`, `splits.parquet` and `feature_schema.json` are in the reference manifest.
- But `test_features.parquet` is the file the **service** mounts for applicant lookup (Step 8), and no hash of it exists. A stale copy on Drive or in Docker could not be detected.

Fix: this is the builder's offered 3-line `write_manifest(processed_dir, cfg, {...4 files...}, {"n_rows": ..., "split_counts": ...})` in `features.main`. Do it.

### R1-07 [MINOR] Deviation 2 (`family_hint`): accepted, but do not add it to `feature_schema.json` later either
Where: ARCHITECTURE C2 output spec; `train.tune` hashes `feature_schema.json` into the reference manifest.
Problem: if Step 2 rewrites `feature_schema.json` to add `family_hint`, its sha256 changes. The reference manifest's `inputs.feature_schema.json` would then no longer match the file on disk, so provenance breaks or the model has to be retrained for a non-feature change. It would also keep family in 2 places (schema and `taxonomy.yaml`), which invites drift.
Fix: record in `DECISIONS.md`, as a one-line doc-level change request, that the family lives **only** in `configs/taxonomy.yaml`. The C2 output line then becomes `[{name, dtype, categories?}]`, which is already what DATA_PLAN §2 says. DATA_PLAN and ARCHITECTURE disagree on this today; the fix resolves the disagreement in DATA_PLAN's favour.

### R1-08 [SUGGESTION] Parse RAM: measured locally, fits, but float64 parsing triples the frame
Evidence: synthetic `installments_payments.csv` with 3,000,000 rows and the real 8-column layout, run through `csv_to_parquet` and then `aggregate_installments` on Windows:
```
start 154 | after parse 825 | after agg 825   (peak MiB, psutil peak_wset)
```
That is about 224 B/row at parse time. Extrapolating linearly to 13.6M rows gives about 3.2 GB peak. This is my **estimate**, not a Colab measurement. It is within the 6 GB plan, so no change is required. If Colab shows pressure, passing `dtype={c: "float32" ...}` to `read_csv` (pyarrow engine) avoids the float64 intermediate before the streaming fallback is needed. The aggregation itself is vectorised and is not the peak.

### R1-09 [SUGGESTION] Provenance and tag robustness
- `git_sha()` handles a missing repo, but if the `git` binary is absent (for example a slim Docker image), `subprocess.run` raises `FileNotFoundError`. Catch it and return `"unknown"`.
- Consider appending `-dirty` when `git status --porcelain` is non-empty. A local run with uncommitted edits currently gets a tag that claims HEAD's code.
- `projected_rashomon_hours` uses the best config's `fit_seconds`, and config 0 carries the warm-up (seen in the smoke run). Also store the median grid `fit_seconds` in the manifest.

### R1-10 [SUGGESTION] Serving: type by schema, not by value (for Step 8)
Probe: a 1-row raw frame with `AMT_ANNUITY = None` gives an object column. `build_application_features` turns it into a `category`, and `apply_schema` then casts it back to float32. The result is correct, but only by accident. In Step 8, cast numeric fields with the schema dtypes before the ratios. No change in Step 1.

## Judgements requested

| item | verdict | reason |
|---|---|---|
| Deviation 1: no 13th final fit | **Accept** | The fit is deterministic (tested, and reproduced in the builder's probe), so the refit would be byte-identical. Condition: R1-01 test 2 must prove that `model.ubj` *is* the best grid booster. |
| Deviation 2: `family_hint` left out | **Accept**, with R1-07 | It is taxonomy content (Step 2). Keep it out of the schema permanently. |
| Deviation 3: interim hashes in `load_summary.json` | **Accept**, with R1-06 | Interim hashes in a committed aggregate file are fine. The processed folder still needs its own manifest. |
| `sha256_of` moved to `artifacts.sha256_file` | **Accept** | It removes the duplication, and the dependency points the right way (download → artifacts). The diff is mechanical (3 call sites and 1 test import), and the 18 download tests pass. |
| `downcast` by rule rather than a dtype map | Accept | It implements DATA_PLAN §4.1 exactly. The int32 range check raises `ValueError` (tested). |
| Booster sliced at `best_iteration` | Accept | It is correct, and `test_booster_is_cut_at_the_best_iteration` kills the "return the full booster" mutant. |
| Possible change request (split payments) | **(a) measure first, inside this Colab run** | See R1-02. |

## Spec conformance checked (no finding)
- **14 aggregates vs §4.2.** Names, count (`test_there_are_14_aggregates`), definitions and families match. The strict `> -365` boundary is pinned by bureau row 4 (−365) and the previous row (−364).
- **Signs.** Lateness is `DAYS_ENTRY_PAYMENT − DAYS_INSTALMENT > 0`; "recent" assumes DAYS ≤ 0. Both are UNVERIFIED and checked in the run by `days_check` and `days_descriptions`, which go into the pasted EDA output. The real-run decision rule is stated in the report.
- **COUNT and NaN.** The 7 `*_COUNT` columns are 0 and the other 7 are NaN for 100004. Applicant 100099 (in the side tables but not in the application table) adds no row; `DataFrame.join(list, how="left")` reindexes to the left index.
- **Protected columns.** They are removed at load and again in `build_application_features`, and `features.parquet` and `test_features.parquet` contain none. No ratio uses `DAYS_BIRTH`.
- **No inf.** `safe_divide` masks a zero denominator and is tested on 0/0, x/0 and a missing denominator.
- **`apply_schema`.** It is label-based, so reordered categories keep their meaning (tested). Unseen labels become NaN and are counted, and absent columns become NaN. Training goes through it (`load_split_matrices`), but nothing tests that (R1-01, M6).
- **Split.** Two seeded stratified cuts give 70/15/15 within ±0.2 pp at n = 2,000. It is deterministic, and the seed changes it. `test_features` has no TARGET.
- **Policy.** The threshold is the `np.quantile(pd_valid, 1−q)` and ties count as reject; both are tested and the mutants are killed. The baseline's use of valid is correct in the code but untested (R1-01).
- **Early stopping.** It uses only the valid evals, `best_iteration` is sliced, and the attribute is restored. If early stopping never triggers, a warning is logged (C3).
- **Leakage.** No step reads TARGET when building features. The category lists come from all rows, which is label-free. Valid is reused for early stopping, the grid and the threshold, which is the stated §4.1 limitation.
- **Notebooks.** Both have 14 cells and empty outputs. The setup cells match Step 0's reviewed token handling, `§` is valid UTF-8, the paths are on Drive, results are copied to Drive at the end, and `psutil` comes from the `[dev]` extra. The "please run" prerequisites (P3 rules and secrets, P5 push, and the Drive fallback including `.git` so that `git_sha` works) are sufficient. If R1-02 is adopted, notebook 01's EDA cell already runs the new diagnostic, but its PASTE markdown must mention it.
- **Simplicity.** There are no speculative abstractions, and the modules are small and readable. `peak_rss_mb` platform branching is justified.

## Commands run
```
.venv/Scripts/python -m pytest -q             → 72 passed in 5.91s
.venv/Scripts/ruff check .                    → All checks passed!
.venv/Scripts/ruff format --check .           → 43 files already formatted
git diff --stat                               → 4 tracked files changed (config, conftest, test_download, download), 48+/14-
git status --short                            → new: artifacts.py, data/{load,eda,features}.py, model/{train,policy}.py, 7 test files, fixtures/, 2 notebooks, step report
cp repo → <scratchpad>/mut; python -c "import verireason; print(verireason.__file__)" → scratch copy (mutants never touch D:\veri_reason)
python <scratchpad>/mutate_review.py          → 13 mutants: 8 killed, 5 survived (M1, M2, M3, M6, M8); listed in R1-01
python <scratchpad>/probe1.py                 → parquet category order round-trips (['a','m','z'] → same); 1-row raw input with None numerics passes apply_schema (R1-10)
python <scratchpad>/mkinst.py + raminst.py    → 3M-row synthetic installments: peak 825 MiB after parse, 825 after aggregation (R1-08)
WebSearch "home credit installments_payments multiple rows same NUM_INSTALMENT_NUMBER" → no primary source; the effect stays UNVERIFIED (R1-02)
```
