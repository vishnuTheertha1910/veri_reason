# Step 01: Data and baseline model
Status: **DONE-PENDING-COLAB.** Every task's code, tests and CLI exist, and all of it is green locally on fixture and synthetic data. Every real-data number is **PENDING REAL RUN**. The Kaggle data is not downloaded yet (queue item P3), so no real number appears anywhere in this report.

Date: 2026-12-04. Local OS: Windows 11, Python 3.12.10 (`.venv`), pandas 3.1.2, xgboost 3.3.0, numpy 2.5.5, scikit-learn 1.9.1, pyarrow 26.0.1. Mode: BUILD-FIRST (D-002). Nothing has been committed; the orchestrator commits.

## What was built
| file | task | purpose |
|---|---|---|
| `verireason/data/load.py` | 1.1 | Has `csv_to_parquet`, `load_table`, `peak_rss_mb`, `downcast` and a CLI.<br>• Reads each CSV with the pyarrow engine, using `usecols` for the side tables.<br>• Downcasts by the DATA_PLAN §4.1 rules.<br>• Splits the 5 protected columns off into `data/interim/protected.parquet`.<br>• The CLI writes `results/data/load_summary.json` with rows, columns, bytes, sha256 and peak RSS per table, plus total RAM. |
| `verireason/data/eda.py` | 1.2 | Has `summarize(app, cfg)`, `days_check`, `days_descriptions` and a CLI.<br>• `summarize` gives the target rate, the top-20 missing columns, the count of `DAYS_EMPLOYED == 365243` and the dtype counts.<br>• `days_check` and `days_descriptions` give the signs and the official text of the side-table DAYS_* columns, for the Task 1.4 check.<br>• The CLI writes `results/eda/summary.json`. |
| `verireason/data/features.py` | 1.3–1.5 | Has `build_application_features`, `make_schema`, `apply_schema`, `safe_divide`, the 3 `aggregate_*` functions, `build_feature_table`, `make_splits` and a CLI.<br>• The CLI writes `features.parquet`, `feature_schema.json`, `splits.parquet` and `test_features.parquet`, plus `results/data/split_summary.json`. |
| `verireason/model/train.py` | 1.6 | Has `load_split_matrices`, `train_xgb` (hist method, early stopping, cut at the best iteration), `predict_pd`, `evaluate_auc`, `bootstrap_auc_ci` and `tune` (the 12-config grid with all 12 boosters saved), plus a CLI. |
| `verireason/artifacts.py` | 1.6 (`sha256_file` from 1.1) | Has `sha256_file` (moved here from `download.py`, see the choices table), `git_sha`, `make_tag`, `write_manifest` (ARCHITECTURE §9 fields plus extras) and `update_current` (`artifacts/CURRENT.json`). |
| `verireason/model/policy.py` | 1.7 | Has `fit_threshold`, `decide` (True means reject; a tie means reject), `policy_report` and `baseline`.<br>• `baseline` writes `results/model/baseline.json` with the 20% line and the 10% sensitivity line.<br>• Plus a CLI. |
| `configs/default.yaml` | all | New sections:<br>• `features`: the protected list, the drop list, the anomaly value 365243, `recent_days` 365 and `schema_version` 1;<br>• `eda.top_missing`;<br>• `model`: `ref_version` and `ci_level`. |
| `notebooks/01_eda.ipynb`, `notebooks/02_train.ipynb` | 1.2, 1.6 | Thin Colab notebooks with no logic. The setup cells are copied verbatim from `00_colab_setup`, followed by `python -m ...` cells and a copy of the results to Drive. |
| `tests/fixtures/mini_application.csv` | 1.1 | 4 applicants and 20 real column names. They include an anomaly row, zero income, zero credit, a missing goods price and an empty category. |
| `tests/fixtures/mini_side_tables.py` | 1.4 | Bureau, previous and installments rows for 3 applicants with history, one applicant with none, and one bureau-only applicant (100099). The `EXPECTED` values are hand-computed, each with its working. |
| `tests/fixtures/synthetic.py` | 1.6–1.7 | A synthetic table with the layout of `features.parquet` and a learnable signal, plus `write_processed`. |
| `tests/conftest.py` | all | New `mini_cfg` fixture: the real `default.yaml` with every path under `tmp_path` and the mini raw CSVs written. |
| `tests/test_{load,eda,features,aggregates,split,train,policy}.py` | 1.1–1.7 | 43 tests (6+4+6+12+4+7+4). |
| `verireason/data/download.py`, `tests/test_download.py` | — | Step 0 files, changed in 3 places: `sha256_of` is now imported as `artifacts.sha256_file`. No behaviour change; the 18 download tests still pass. |

## Assumptions (stated, not silently picked)
1. **The DAYS_* signs in the side tables.**
   - `DAYS_CREDIT`, `DAYS_DECISION`, `DAYS_INSTALMENT` and `DAYS_ENTRY_PAYMENT` count days relative to the current application, so they are ≤ 0.
   - It follows that "recent" means `DAYS > -365`, and "late" means `DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT`.
   - This is the community reading; DATA_PLAN §3.2 marks it UNVERIFIED. It cannot be checked locally, because `HomeCredit_columns_description.csv` is not downloaded.
   - The EDA CLI therefore records two things for the real run: the official description of each column (`days_descriptions`) and the observed min, max and share of positive values (`days_check`). **PENDING REAL RUN.** If the run shows positive values, the comparisons must flip. That would be a one-line fix in `aggregate_*`, plus the hand-computed fixture values.
2. **NaN handling in the aggregates.** ARCHITECTURE §4.2 does not specify it. My choices, each pinned by the fixture:
   - Sums and maxima skip NaN, but `BUREAU_OVERDUE_SUM` is NaN, not 0, when every amount is unknown (`min_count=1`, R1-03).
   - `BUREAU_DEBT_CREDIT_RATIO` uses active credits whose debt **and** limit are both known, in both sums (R1-03). Fixture applicant 100003 gives 1.0. The round-0 version gave 1.2, by mixing in a debt with an unknown limit.
   - An installment row with no payment date or amount is left out of `INST_LATE_SHARE` and `INST_UNDERPAID_SHARE`, but it is counted in `INST_COUNT`.
   - Lateness is clipped at 0.
   - The 7 `*_COUNT` columns are 0 for an applicant with no history; the other 7 aggregates are NaN (DATA_PLAN §3.2).
3. **The boundary of the "recent" window.** A value of `-365` is not recent, because the comparison is strict `>` as written in §4.2. The fixture pins this with bureau row 4.
4. **The protected columns are dropped twice.**
   - `load.py` removes them from `application.parquet` (Task 1.1).
   - `build_application_features` drops them again if present, because the service will pass raw fields. It then raises `AssertionError` if any is left (C2).
5. **The tag uses the git HEAD sha.** Uncommitted local changes are not reflected in it. That is fine for Colab, which clones a commit. If the repo is copied without `.git`, `git_sha` is `"unknown"`.

## Key implementation choices
| choice | alternatives | why | where |
|---|---|---|---|
| `train_xgb` returns the booster **cut at the best iteration** (`booster[: best+1]`), with `best_iteration` re-set as an attribute | keep the full booster and pass `iteration_range` at every call | I checked xgboost 3.3.0 directly: `Booster.predict` with defaults uses **all** trees, including the 100 early-stopping tail trees. The probe output was `default==best False sliced==best True`. Cutting once means policy, SHAP (Step 3) and Rashomon (Step 4) can never score with the wrong trees. A test pins `num_boosted_rounds == best_iteration + 1`. | `train_xgb` |
| The reference model is the best grid booster; there is no 13th "final" refit | refit the best params (ARCHITECTURE §4.3 says "12 + 1 final fit") | Training is deterministic (tested: same seed gives identical predictions), so a refit would be byte-identical work. | `tune` |
| Model features are **float32 or category only**; the interim int8/int32 dtypes become float32 in `features.parquet` | keep the int8 flags in the model table | A missing int flag at serving time would break an `astype(int8)` in `apply_schema`. float32 holds NaN, and XGBoost uses float32 internally anyway. DATA_PLAN §4.1 dtypes still apply to interim storage. | `build_application_features`, `aggregate_*` |
| Interim dtypes are derived by rule after the read (float64→float32; 0/1 ints→int8; other ints→int32, with a range check; text→category) | a hand-written dtype map for 122 columns | The rule *is* DATA_PLAN §4.1. A 122-entry map is error-prone. Out-of-range ints raise `ValueError` rather than `assert`, which `-O` would strip. Cost: the CSV parse holds float64 briefly. Peak RSS is measured on Colab, and the streaming fallback of §4.2 is only added if that measurement shows a need. | `downcast` |
| `downcast` converts in place (no `df.copy()`) | copy first | A copy would double the 13.6M-row installments frame at its peak. | `downcast` |
| `apply_schema` rebuilds categories from the **labels** (via `object`), not the codes | `astype(CategoricalDtype)` | With labels, the input's category order cannot change a label's meaning (tested with a reordered input). Unseen labels are masked with `isin` *before* the Categorical is built, because pandas 3.1 deprecates unseen values in `pd.Categorical` (seen as a `Pandas4Warning` in the probe). | `apply_schema` |
| `n_null_fields` counts missing input cells, including absent schema columns. `n_unseen_categories` is counted separately (they do not overlap). | one combined count | The audit log can then tell "field not sent" apart from "new label". | `apply_schema` |
| Text detection uses `select_dtypes(["object", "string"])` | `is_string_dtype` | In pandas 3, `is_string_dtype` returns **True for categoricals** (probe output), and text arrives as the `str` dtype. | `downcast` |
| Peak RSS uses `resource.getrusage` (KiB) on Linux and psutil `peak_wset` on Windows; both imports are local | psutil everywhere | psutil has no peak-RSS field on Linux. `resource` does not exist on Windows. psutil is only a dev extra, so the service image must not need it at import. | `peak_rss_mb` |
| `bootstrap_auc_ci(y, p, n, seed, level)` gains a `level` argument (from `model.ci_level`) | a hard-coded 95% | No magic numbers. | `train.py` |
| `summarize(app, cfg)` instead of `summarize(app)` | a hard-coded 365243 and 20 | No magic numbers; both come from the config. | `eda.py` |
| One hashing helper: `artifacts.sha256_file` (moved from `download.sha256_of`) | a second copy in `artifacts.py` | The brief says to reuse Step 0's helper and not duplicate it. Moving it puts the dependency the right way round (download → artifacts). | `artifacts.py`, `download.py` |
| `test_features.parquet` has no TARGET | include it | It is what the service mounts for applicant lookup; the service needs features, not labels. | `make_splits` |
| The split is two seeded stratified cuts: test from everything, then valid from the rest at 0.15/0.85 | one 3-way helper | This is the standard, readable way with sklearn, and the final shares match 70/15/15 (tested ±0.2 pp). | `make_splits` |
| The baseline reuses the manifest's test-AUC CI | re-bootstrap in policy | It is computed once, in one place. | `baseline` |

## Commands run and real outputs
All commands ran from `D:\veri_reason` in Git Bash, with `.venv/Scripts/python`.

**Baseline before any change**
```
$ python -m pytest -q
29 passed in 0.51s
```

**Probes run before coding (scratchpad scripts, not in the repo)**
```
# pandas 3.1.2 + pyarrow engine on a 2-row CSV
NAME  str | EMPTYCAT str (empty cell -> NaN) | ints -> int64
is_string_dtype(category column) -> True
Pandas4Warning: Constructing a Categorical with ... values ... not in that dtype's categories is deprecated
# xgboost 3.3.0 early stopping
best 2 23
sliced 3 None                       (slicing drops the best_iteration attribute)
default==best False sliced==best True
# nthread=-1 and determinism (hist, subsample 0.8, colsample 0.7)
nthread=-1 ok; identical: True seed changes: True
```

**Task 1.1**
```
$ python -m pytest tests/test_load.py -q
6 passed in 0.48s
$ python -m verireason.data.load --config <scratchpad>/smoke/smoke.yaml      # 4-row fixture
{"table": "application", "csv": "application_train.csv", "csv_columns": 20, "rows": 4, "parquet_columns": 15, ... "peak_rss_mb_so_far": 94.0}
{"table": "bureau", "csv": "bureau.csv", "csv_columns": 8, "rows": 7, "parquet_columns": 7, ...}
{"table": "previous_application", ... "csv_columns": 4, "rows": 6, "parquet_columns": 3, ...}
{"table": "installments", ... "csv_columns": 6, "rows": 7, "parquet_columns": 5, ...}
wrote ...\smoke\results\data\load_summary.json
```
(application: 20 CSV columns minus 5 protected gives 15 Parquet columns; bureau: the `usecols` list drops `SK_ID_BUREAU`.)

**Task 1.2**
```
$ python -m pytest tests/test_eda.py -q
4 passed in 0.45s
```

**Task 1.3 and Checkpoint 1-A**
```
$ python -m pytest tests/test_features.py -q
6 passed in 0.46s
$ python -m pytest -q ; ruff check . ; ruff format --check .
44 passed in 1.33s
All checks passed!
34 files already formatted
```

**Task 1.4**
```
$ python -m pytest tests/test_aggregates.py -q
12 passed in 1.04s
```

**Task 1.5 and Checkpoint 1-B**
```
$ python -m pytest tests/test_split.py -q
4 passed in 1.70s
$ python -m pytest -q ; ruff check . ; ruff format --check .
60 passed in 3.81s
All checks passed!
36 files already formatted
```

**Tasks 1.6–1.7**
```
$ python -m pytest tests/test_train.py -q --durations=5
1.50s call  test_auc_above_0_7_on_synthetic_data
0.67s call  test_bootstrap_ci_brackets_the_auc
0.45s call  test_tune_saves_every_grid_model_and_the_reference
7 passed in 4.74s
$ python -m pytest tests/test_policy.py tests/test_train.py -q
11 passed in 4.89s
```

**End-to-end CLI smoke run on a SYNTHETIC raw dataset**
- 5,000 applicants, real column names, random values. Generated by `<scratchpad>/make_synth_raw.py`; nothing is written in the repo.
- It runs the 5 CLIs in Colab order with the real 12-config grid and the default XGBoost settings.
- Its numbers only prove the pipeline runs. **They are not results and appear nowhere else.**
```
load      -> 4 tables written, application 5000 rows x 15 parquet columns
eda       -> summary.json (target_rate, top_missing, dtype_counts, days_check)
features  -> peak RSS after the installments aggregates: 174.9 MiB
             n_features 30 (11 application + DAYS_EMPLOYED_ANOM + 4 ratios + 14 aggregates)
             train 3500 / valid 750 / test 750
train     -> 12 lines, config_id 0..11; manifest tag "ref-v1-e52649d" with params, best_iteration,
             val_auc, test_auc, test_auc_ci, fit_seconds, projected_rashomon_hours, peak_rss_mb,
             inputs{features.parquet, splits.parquet, feature_schema.json: sha256}
             real 0m8.908s
policy    -> baseline.json with reject_share 0.2 + sensitivity reject_share 0.1
files     -> artifacts/models/ref/ref-v1-e52649d/{model.ubj, manifest.json, tuning.csv, grid/config_00..11.ubj},
             CURRENT.json {"ref_model": "ref-v1-e52649d"}, data/processed/{features, splits, test_features}.parquet,
             feature_schema.json, data/interim/{4 tables + protected}.parquet
```
Observation: in the smoke run, config 0's `fit_seconds` (1.66 s) is about 10× the others (0.11–0.22 s). That is first-call warm-up. On real data it should be negligible compared with a full fit, but if the best config is config 0 it inflates `projected_rashomon_hours` slightly.

**Notebooks** (generated by `<scratchpad>/make_notebooks.py`, then checked)
```
== 01_eda 14 cells, ids unique; outputs empty: True     (every code cell compiles, with ! and % lines masked)
== 02_train 14 cells, ids unique; outputs empty: True
```

**Checkpoint 1-C**
```
$ python -m pytest -q
72 passed in 6.49s
$ ruff check .                      # first run
E501 Line too long (103 > 100)  --> tests\test_train.py:91:101
$ ruff format --check .             # first run
2 files would be reformatted (tests/test_train.py, verireason/model/train.py)
$ ruff format tests/test_train.py verireason/model/train.py
2 files reformatted
$ ruff check . && ruff format --check .
All checks passed!
43 files already formatted
$ python -m pytest -m "not data and not nli and not llm" -q       # the CI command
72 passed in 6.00s
```

**Mutation self-check.** Each mutation was applied to the real file, the full suite was run, and the file was restored from an in-memory backup; its sha256 was asserted equal to the original. Script: `<scratchpad>/mutate.py`.
```
KILLED   | features: anomaly == -> !=                         | 1 failed  test_days_employed_anomaly_becomes_nan_with_flag
KILLED   | features: safe_divide no zero mask (inf allowed)   | 1 failed  test_ratios_and_division_by_zero_gives_nan_not_inf
KILLED   | features: bureau recent > -> >=                    | 2 failed  test_bureau_aggregates[100002], test_feature_table_...
KILLED   | features: protected columns not dropped            | 2 failed  test_no_protected_id_label_or_process_column, ...
KILLED   | split: first cut not stratified                    | 1 failed  test_split_sizes_and_stratification
KILLED   | split: test rows labelled valid                    | 4 failed  test_splits_are_disjoint_and_complete, ...
KILLED   | policy: tie >= -> >                                | 2 failed  test_a_tie_at_the_threshold_means_reject, ...
KILLED   | policy: quantile 1-q -> q                          | 2 failed  test_threshold_is_the_quantile_that_rejects_the_top_share, ...
$ git diff --stat        # after the script: only the intended Step 1 edits remain
$ python -m pytest -q
72 passed in 5.59s
```
**Result: 8 of 8 mutations killed.**

**String-literal check** (the heredoc problem from last time). `grep -nF '\n'` over the 6 new modules shows only intact `+ "\n"` escapes, and every module parses with `ast.parse`. The only heredoc I ran was an accidental empty `cat >> features.py <<'EOF'` with no body; it appended nothing, and ruff format confirms the file is clean.

## Tests
`python -m pytest -q` → **72 passed, 0 failed** (29 from Step 0 + 43 from Step 1). **After round 1: 80 passed** (see "Round 1 fixes"). `ruff check .` clean; `ruff format --check .` clean. The CI marker command gives 72 passed. `test_train.py` takes 3.3 s and `test_policy.py` 2.1 s in isolation, well under the 10 s limit.

## Results (numbers)
| item | acceptance criterion | value |
|---|---|---|
| Row counts vs DATA_PLAN §1.1 (307,511 / 1,716,428 / ~1,670,214 / 13,605,401) | 1.1 | **PENDING REAL RUN** (`load_summary.json`) |
| Peak RSS per table, and RAM total | 1.1 | **PENDING REAL RUN** |
| Target rate, top missing, number of `DAYS_EMPLOYED == 365243` | 1.2 | **PENDING REAL RUN** (`eda/summary.json`) |
| DAYS_* sign semantics (descriptions and observed signs) | 1.4 | **PENDING REAL RUN** (`eda/summary.json` → `days_check`, `days_descriptions`) |
| Feature count; peak RSS after the installments aggregates | 1.4 | **PENDING REAL RUN** |
| Per-split n and default rate (each within 0.5 pp of overall) | 1.5 | **PENDING REAL RUN** (`split_summary.json`) |
| `tuning.csv` (12 rows), best config, val AUC, test AUC and 95% CI | 1.6 | **PENDING REAL RUN** |
| `fit_seconds`, `projected_rashomon_hours`, peak RSS of training | 1.6 | **PENDING REAL RUN** (manifest) |
| Threshold, test approval rate, default rate among approved and rejected, n rejected (20%, and 10% sensitivity) | 1.7 | **PENDING REAL RUN** (`baseline.json`) |
| Split-payment diagnostic: multi-row instalment share, false underpaid share, Spearman rho (underpaid, late), `change_request_triggered` | R1-02 | **PENDING REAL RUN** (`eda/installment_split_check.json`) |

## Vishnu: please run
**Prerequisites.**
- **(a) P3:** the competition rules accepted on kaggle.com, and the Kaggle secret(s) in Colab's Secrets panel (`KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` + `KAGGLE_KEY`).
- **(b) P5:** the repo must be on GitHub, with this step **committed and pushed**, because the notebooks `git clone` it.
- **Fallback if P5 is not done yet:** upload the whole `D:\veri_reason` folder, including `.git`, to `MyDrive/veri_reason`. Then replace the clone cell with `!cp -r /content/drive/MyDrive/veri_reason /content/veri_reason`.

**Steps.**
1. **Notebook 01.** Open `notebooks/01_eda.ipynb` in Colab on a CPU runtime, set `REPO_URL` in the clone cell, then use Runtime → Run all.
   - **Paste back:**
     - the `python` / `ram_total_bytes` cell;
     - the download cell, including the printed `MANIFEST.json`;
     - the **load** cell: 4 JSON lines plus the `Wall time`;
     - the **eda** cell: **both** JSON blocks (the summary, then the installment split check from R1-02) plus the `Wall time`.
   - **Expected runtime:** not measured. As an estimate only: a few minutes to download, and a few minutes to parse about 1.4 GB of CSV.
2. **Notebook 02.** In the **same** Google account, so the Drive data is shared, open `notebooks/02_train.ipynb`, set `REPO_URL`, then Run all.
   - **Paste back:**
     - the `python` / `ram_total_bytes` / `nproc` cell;
     - the **features** cell: the "peak RSS after the installments aggregates" line, the split summary JSON and the `Wall time`;
     - the **train** cell: all 12 `config_id` lines, the full manifest JSON (delete the `platform` line if you prefer) and the `Wall time`;
     - the **policy** cell: the `baseline.json` content and the `Wall time`;
     - the final `tuning.csv` print.
   - **Expected runtime:** unknown; measuring it is the point of Task 1.6. Estimate only: tens of minutes for the 12 fits on Colab's CPUs. If Colab disconnects, re-run 02 from the top. The interim Parquet stays on Drive.
3. **Instead of pasting,** you can download these from `MyDrive/verireason/`:
   - `results/data/load_summary.json`
   - `results/data/split_summary.json`
   - `results/eda/summary.json`
   - `results/eda/installment_split_check.json`
   - `results/model/tuning.csv`
   - `results/model/baseline.json`
   - `artifacts/models/ref/<tag>/manifest.json`

   Do **not** send any `.parquet` or `.ubj` file; they hold row-level data.
4. **If a cell runs out of memory,** paste the error and the last `peak_rss_mb_so_far` line. The streaming fallback (DATA_PLAN §4.2) is built only if a measurement shows it is needed.

## Deviations from plan
- `artifacts.sha256_file` was written during Task 1.1, not Task 1.6, because the 1.1 load summary needs it. It was moved from `download.py` rather than duplicated.
- There is no 13th "final fit" (see the choices table), so the grid makes 12 fits, not 12 + 1.
- `summarize(app, cfg)` and `bootstrap_auc_ci(..., level)` each take one extra argument, so there are no magic numbers.
- `feature_schema.json` holds `{name, dtype, categories}` and `feature_schema_version`. ARCHITECTURE C2 also mentions `family_hint`, which belongs to the taxonomy (Step 2), so I left it out rather than guess it.
- DATA_PLAN §2 says "every Parquet writer also writes a sidecar entry in the artefact manifest". As built:
  - the interim Parquet sha256s are in `results/data/load_summary.json`;
  - the processed inputs' sha256s are in the reference-model manifest (`inputs`).
  - There is no separate manifest file for `data/processed/`. If the reviewer wants one, it is a 3-line `write_manifest` call in `features.main`.
- New small result files, aggregate only, with no applicant ids: `results/data/load_summary.json` and `results/data/split_summary.json`.
- No new dependency. psutil (dev extra) is imported lazily. sklearn and pyarrow were already core dependencies.

## Notes for later steps
- **(Superseded by R1-02 below: the diagnostic now runs in this Colab run, with the trigger fixed beforehand.)** A possible problem in INST_UNDERPAID_SHARE (and INST_LATE_SHARE); not a change request yet. The frozen §4.2 definitions are per row, and I implemented them literally. In Home Credit, one instalment is often paid in **several rows**: partial payments with the same `NUM_INSTALMENT_NUMBER`, where `AMT_INSTALMENT` repeats and each `AMT_PAYMENT` is a part. That is community-reported and not verified on our data. If so, a split payment counts as "underpaid" even when the instalment was paid in full, and that would overstate the "repayment history" reason shown in letters.
  - **Measurable on the real run:** the share of `(SK_ID_PREV, NUM_INSTALMENT_NUMBER)` with more than one row. That needs 2 more columns in `TABLES["installments"]["usecols"]` (about +109 MB as int32).
  - I did **not** change the definition. If the real data confirms the issue, the fix (aggregate per instalment first) is a change to frozen ARCHITECTURE §4.2, so it needs a change request. **The orchestrator should decide whether to raise it now or after the real run.**
- **Step 2 (taxonomy):** `feature_schema.json` lists every model feature name (application columns + `DAYS_EMPLOYED_ANOM` + 4 ratios + 14 aggregates). The taxonomy mapping test should iterate over it. The process columns `WEEKDAY_APPR_PROCESS_START` and `HOUR_APPR_PROCESS_START` are dropped, so they are not in the schema, but DATA_PLAN wants them listed as `dropped` in the taxonomy.
- **Step 3/4:** load the reference model through `artifacts/CURRENT.json` → `ref_model`. The booster is already cut at its best iteration, so `pred_contribs` needs no `iteration_range`. The 12 grid models are in `artifacts/models/ref/<tag>/grid/config_XX.ubj`, with `tuning.csv` alongside for Task 4.5. The policy threshold for the reference model is in `results/model/baseline.json`.
- **Step 4:** `projected_rashomon_hours` = `n_candidates × fit_seconds(best config) / 3600`. `fit_seconds` includes building the `QuantileDMatrix`; a Rashomon trainer that reuses one matrix would be a little faster than projected.
- **Step 8:** the service must call `build_application_features` → join the aggregates → `apply_schema`, and log the two counts. `build_application_features` needs `SK_ID_CURR` in the input frame (it becomes the index).
- **Correction (round 1):** the round-0 note claiming mojibake in `notebooks/00_colab_setup.ipynb` was **wrong**. `od -c` shows the bytes `302 247`, a valid UTF-8 "§". My round-0 print had read the file with the Windows default encoding (cp1252). Nothing needs fixing.

## Round 1 fixes
Review: `docs/reviews/step-01-round-1.md` (CHANGES_REQUIRED, 2 MAJOR, 5 MINOR, 3 SUGGESTION). All of these ran in `.venv` (Python 3.12.10).

| finding | fix | evidence |
|---|---|---|
| **R1-01** [MAJOR] 5 of 13 mutants survived | **Fixed.** Added the 4 tests the reviewer specified:<br>• `test_policy.py::test_baseline_threshold_comes_from_valid`: both thresholds equal `fit_threshold(pd_valid, q)`, and also differ from the test-fitted value, so the test cannot pass vacuously;<br>• `test_train.py::test_reference_model_is_the_best_grid_model`: the grid `max_depth: [1, 3]` and an assert that `best_config_id == 1` come first; then `predict_pd(model.ubj) == predict_pd(grid/config_01.ubj)` and the manifest's `val_auc` equals `evaluate_auc(model.ubj)`;<br>• `test_train.py::test_bootstrap_ci_level_is_the_labelled_level`: a 50% CI lies strictly inside a 95% CI, and with `roc_auc_score` monkeypatched to return 0..199 the bounds equal `np.quantile(arange(200), [.025, .975])`, compared with `approx` because `(1-0.95)/2 = 0.025000000000000022`;<br>• `test_train.py::test_training_matrices_follow_the_schema`: `features.parquet` is rewritten with reordered columns, an extra column and reordered categories, and the test asserts the schema's column order, float32, the schema category list and labels that keep their meaning.<br>A probe run first confirmed that depth 3 wins on the synthetic data: `[1, 3] best_config_id 1` and `[3, 1] best_config_id 0`. | Re-ran the reviewer's survivors (`<scratchpad>/mutate_r1.py`, in place with a backup, restore checked by sha256):<br>`KILLED M1 threshold fitted on test` (`test_baseline_threshold_comes_from_valid`)<br>`KILLED M2 CI level wrong` (`test_bootstrap_ci_level_is_the_labelled_level`)<br>`KILLED M3 reference = first grid booster` (`test_reference_model_is_the_best_grid_model`)<br>`KILLED M6 load_split_matrices skips apply_schema` (`test_training_matrices_follow_the_schema`)<br>`KILLED M8 protected guard disabled` (see R1-04) |
| **R1-02** [MAJOR] split-payment diagnostic in this Colab run (option a, measure first) | **Fixed.**<br>• `load.py`: `TABLES["installments"]["usecols"]` gains `SK_ID_PREV` and `NUM_INSTALMENT_NUMBER`.<br>• `features.py`: a new `INSTALLMENT_INPUTS` constant (the 5 frozen columns), and `build_feature_table` loads only those. **No aggregate definition changed.**<br>• `eda.py`: new `installment_split_check(cfg)`. It groups by the scheduled instalment `(SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT)`. It reports the multi-row instalment share, the share of false "underpaid" row flags (the instalment's total payment ≥ the amount due), and per applicant the Spearman rho and the share differing by more than 0.1, for both shares. Per-instalment late is `max(DAYS_ENTRY_PAYMENT) > DAYS_INSTALMENT`. The row-level side reuses `aggregate_installments` itself.<br>• The `eda` CLI writes `results/eda/installment_split_check.json`.<br>• Config `eda.split_check`: `diff_tolerance 0.1`, `max_false_underpaid_share 0.10`, `min_spearman 0.9`.<br>• **Change-request trigger, fixed before the run (D-004, confirmed by Vishnu in round 2):** raise a CR on ARCHITECTURE §4.2 if false underpaid flags are more than 10% of underpaid rows, **or** Spearman rho is below 0.9 for **either** share.<br>• The fixture gains a `NUM_INSTALMENT_NUMBER` column (one row per instalment, so the hand values are unchanged).<br>• Notebook 01's PASTE markdown now names both JSON blocks. It was regenerated by the generator script; `02_train.ipynb` came out byte-identical (`cmp` OK).<br>• Report updated: the Results row, the "please run" step 1 and the download list. | `tests/test_eda.py::test_installment_split_check_on_hand_computed_split_payments`: 3 applicants and 5 instalments, 2 of them split. Hand values, all asserted:<br>• multi-row share 2/5;<br>• false underpaid 2/5;<br>• rho (underpaid) = rho (late) = 1.5/√3;<br>• differ 1/3;<br>• triggered = true.<br>Mutants `false flag >= -> >` and `instalment late > -> >=` are both KILLED.<br>A synthetic smoke run (with about 20% injected split rows) ran the whole chain (load 7 columns → eda → features → train → policy). Its numbers are synthetic and not results. |
| **R1-03** [MINOR] the ratio mixes missingness; an all-NaN sum gives 0 | **Fixed.**<br>• `ratio_rows = active & debt.notna() & credit.notna()` applies to both sums.<br>• `BUREAU_OVERDUE_SUM` uses `.sum(min_count=1)`.<br>• Fixture: 100003's ratio goes 1.2 → **1.0**, and bureau row 4 (100002) now has an unknown overdue amount, so `BUREAU_OVERDUE_SUM` goes 0.0 → **NaN**. The all-NaN case is covered by changing an existing row rather than adding one.<br>• Assumption 2 is updated. It stays within the §4.2 wording, so no CR is needed. | Mutants `overdue sum all-NaN -> 0` and `ratio not pairwise-complete` are both KILLED (`test_bureau_aggregates[100002]` and `[100003]`). |
| **R1-04** [MINOR] the protected guard could never fire | **Fixed.** The dead check in `build_application_features` is deleted. The new `check_no_protected(columns, cfg)` is called on the final table in `build_feature_table`, just before `to_parquet`, and on `test_rows` in `make_splits`. | `test_aggregates.py::test_protected_column_in_the_final_table_raises` makes `aggregate_bureau` leak `CODE_GENDER`; the build raises and no `features.parquet` is written. Mutant M8 is KILLED. |
| **R1-05** [MINOR] `n_null_fields` is mis-described | **Fixed (rename only, no logic change).** It is now `n_nan_features`. The docstring says it counts NaN features, not raw fields, and that a raw-field missing count belongs to Step 8. The test is updated. | `test_apply_schema_maps_unseen_category_to_nan_and_counts` passes with `n_nan_features == 6`. |
| **R1-06** [MINOR] `test_features.parquet` is not hashed | **Fixed.** `features.write_processed_manifest(cfg, extra)` writes `data/processed/manifest.json`, which hashes all 4 processed files through `artifacts.write_manifest`. `features.main` calls it with `n_rows` and `n_features`. | `test_split.py::test_processed_manifest_hashes_all_four_files` checks each digest against `sha256_file`. The mutant that drops `test_features` from the list is KILLED. The synthetic smoke run printed a manifest with 4 `inputs`. |
| **R1-07** [MINOR] keep `family_hint` out permanently | **Accepted. No code change:** the schema already has no `family_hint`. Family lives only in `configs/taxonomy.yaml` (Step 2). The orchestrator records this in DECISIONS.md; I did not edit it. | — |
| **R1-08** [SUGGESTION] float32 parse dtypes | **Rejected for now.** The reviewer's own estimate (about 3.2 GB) is within the 6 GB plan. Per DATA_PLAN §4.2, a memory measure is added only if Colab measures a problem. The load summary records `peak_rss_mb_so_far` per table for exactly this decision. | — |
| **R1-09** [SUGGESTION] provenance robustness | **Accepted in part.**<br>• `git_sha` now returns `"unknown"` on `FileNotFoundError` (`test_git_sha_without_a_git_binary`).<br>• The manifest adds `median_grid_fit_seconds` (asserted in the tune test).<br>• **Rejected: the `-dirty` tag suffix.** On Colab, the pipeline writes new files into `results/` inside the clone before `tune` runs, so `git status --porcelain` would mark every Colab run as dirty. Ignoring untracked files does not fully help either, because once results are committed, a re-run modifies tracked files. A correct version would need path filtering, which is more machinery than the risk justifies; HEAD's sha plus `config_sha256` and the input hashes already pin the run. | `80 passed` |
| **R1-10** [SUGGESTION] serving should type by schema | **Accepted, deferred to Step 8** as the reviewer proposes. Added under Notes for later steps. | — |

**Final checks after the fixes**
```
$ python -m pytest -q
80 passed in 7.25s
$ ruff check .            → All checks passed!     (one E501 in the new test was fixed by ruff format)
$ ruff format --check .   → 43 files already formatted
$ python -m pytest -m "not data and not nli and not llm" -q
80 passed in 7.25s
$ python <scratchpad>/mutate.py      # the 8 round-0 mutants, re-run against the new code
KILLED x 8 (anomaly, safe_divide, recent boundary, protected drop, unstratified, test->valid, tie, quantile)
$ python <scratchpad>/mutate_r1.py   # the reviewer's 5 survivors + 5 on the new code
KILLED x 10
```
Test count: 72 → 80 (8 new):
- R1-01: 4 (1 in `test_policy.py`, 3 in `test_train.py`);
- R1-02: 1 (`test_eda.py`);
- R1-04: 1 (`test_aggregates.py`);
- R1-06: 1 (`test_split.py`);
- R1-09: 1 (`git_sha`, in `test_train.py`). A string-escape check (`grep -nF '\n'`) over the changed modules shows only intact `"\n"` literals. The notebooks were regenerated by script, not hand-edited.

**Notes for later steps (added in round 1)**
- **Step 8 (R1-10):** cast raw numeric fields to the schema dtypes **before** the ratios in `build_application_features`. A 1-row request with `AMT_ANNUITY = None` becomes an object column; it is correct today only because `apply_schema` casts it back.
- **Step 8 (R1-05):** add a raw-field missing count from `service.required_fields` next to `n_nan_features`.
- **After the real run (R1-02):** if `change_request_triggered` is true (rule D-004, now confirmed), the orchestrator opens the §4.2 change request (aggregate per scheduled instalment first, then average). The interim table already has the 2 key columns, so the fix needs no new parse.

## Round 2 fixes
Review: `docs/reviews/step-01-round-2.md` (CHANGES_REQUIRED: 1 MAJOR, 2 MINOR). All of these ran in `.venv` (Python 3.12.10). D-004 (Vishnu confirmed the trigger thresholds) is applied: the "provisional" mark is removed from the config, `eda.py`, notebook 01 and this report.

| finding | fix | evidence |
|---|---|---|
| **R2-01** [MAJOR] the exact float compare undercounts false "underpaid" flags | **Fixed.**<br>• Config: `eda.split_check.amount_rel_tol: 1.0e-6`.<br>• `eda.instalment_level` judges "paid in full" as `paid >= due * (1 - rel_tol)`. It is used both for the false-flag count and for instalment-level `underpaid = not paid in full`.<br>• New fixture instalment D1: `55409.775 + 72659.042 = 128068.817` in decimal, stored as float32 through `downcast`, exactly as the interim table stores it.<br>• **The reviewer's example (`858.263 + 858.262 = 1716.525`) did not reproduce:** its float32 sum equals float32(due) exactly. I therefore searched 20,000 random 2-part splits through the same pandas float32 `groupby().sum()` and took the first counterexample. | • Probe: `share under: 0.11575` of fully paid 2-part splits judged underpaid without the tolerance; `any still bad with tol: 0`. This confirms the reviewer's ~11%.<br>• `test_fully_paid_float32_split_is_not_underpaid` asserts that the float32 parts sum **below** due (so the case is real); that with the configured tolerance D1 is paid in full and not underpaid; and that with `rel_tol = 0` it would be underpaid.<br>• Mutants `tolerance removed` and `tolerance sign flipped` are both KILLED. |
| **R2-01** (part): the frozen aggregate's own exact compare | **Reported, not changed (frozen §4.2).** `INST_UNDERPAID_SHARE` uses `AMT_PAYMENT < AMT_INSTALMENT` per row, an exact compare. On a single-row instalment, equal CSV decimals parse to the identical float32, so there is **no rounding bias**; the reviewer agreed. What the exact compare can still do is flag a genuine sub-cent shortfall in the source data (for example 1716.52 paid against 1716.525 due) as underpaid. I made this measurable for the change-request decision: the new field `n_single_row_flags_within_tolerance` counts single-row flags whose shortfall is within `rel_tol`. | Asserted as 0 on the fixture (A2's 400 < 500 is real). The real value is **PENDING REAL RUN**. |
| **R2-02** [MINOR] 3 surviving mutants | **Fixed.**<br>• **N4:** the rule is factored into `change_request_triggered(share_false, spearmans, scfg)`. `test_change_request_rule_is_either_condition` covers each condition alone, neither, and the strict bounds.<br>• **N5:** `test_instalment_level_shares_per_applicant` asserts the per-applicant instalment-level shares directly (`late` = [1/2, 1/3, 0, 0]).<br>• **N6:** B2 and B3 are now due on the same day (-20) with different `NUM_INSTALMENT_NUMBER`. They must stay 2 instalments (`n_instalments == 7`).<br>• All hand values were re-derived for 4 applicants and 7 instalments; the working is in the test comments: rho (underpaid) = 2/√13.5, rho (late) = 4/√18, false-flag share 4/7, differ 2/4 and 1/4. | `<scratchpad>/mutate_r2.py` (in place with a backup, restore checked by sha256):<br>`KILLED N4 trigger or -> and` (test_change_request_rule_is_either_condition)<br>`KILLED N5 late uses min` (2 tests)<br>`KILLED N6 key without NUM_INSTALMENT_NUMBER` (2 tests)<br>`KILLED false flags from unpaid instalments` |
| **R2-03** [MINOR] the split check's RAM is unmeasured | **Fixed, using the cheapest correct option. No sampling was needed.**<br>• One `groupby().agg()` pass replaces the 2 `transform` series plus 4 separate group reductions. False flags are counted per instalment (`n_flagged` in instalments paid in full), not per row.<br>• `SK_ID_CURR` leaves the group key and is carried with `first()`. The assumption that one previous credit belongs to one applicant is **checked, not assumed**: `n_instalments_with_several_applicants` (from `min` ≠ `max`) is reported.<br>• The row-level aggregates are computed first, and `del inst` runs before the per-applicant means.<br>• `peak_rss_mb_so_far` is printed and stored in `installment_split_check.json`.<br>• The keys are already int32 from `downcast`. `DAYS_INSTALMENT` is float32 in the real CSV, which is fine as a key. | Local measurement on Windows: a synthetic 3M-row installments table (5% split rows, real 8-column layout; `<scratchpad>/ram_split.py`), each figure from a separate process:<br>`import-only peak: 154 MiB`<br>`peak after load_table only: 325 MiB`<br>**before:** `peak after split check: 842 MiB, 1.7 s`<br>**after:** `749 MiB, 1.7 s` and `746 MiB, 1.5 s` (2 runs)<br>**Extrapolation (estimate, not a Colab measurement):** (749 − 154) MiB / 3M ≈ 198 B/row, so at 13.6M rows ≈ 2.6 GiB + 154 MiB ≈ **2.8 GiB**, against about 3.1 GiB before the change. That is within the 6 GB budget. The eda CLI runs in its own process, so the CSV parse peak (`load` CLI) is not added. The Colab run's `peak_rss_mb_so_far` is the real number. If it exceeds 6 GB, the fallback is the reviewer's seeded `SK_ID_PREV` sample. |
| Test-harness bug found while fixing | `test_main_writes_summary_json` wrote the config as JSON, and `json.dumps` emits `1e-06`, which PyYAML (YAML 1.1) reads back as the **string** `'1e-06'`. That broke the tolerance arithmetic with a TypeError. The test now writes YAML with `yaml.safe_dump`. `configs/default.yaml` itself is unaffected: `1.0e-6` loads as `<class 'float'>` (checked). | Checked by running `yaml.safe_load('x: 1e-06')`, which returns `'1e-06'`. |

**Final checks after round 2**
```
$ python -m pytest -q
83 passed in 8.02s            (80 + 3 new: per-applicant shares, float32 split, trigger rule)
$ ruff check .            → All checks passed!
$ ruff format --check .   → 43 files already formatted
$ python <scratchpad>/mutate_r2.py   → 6 of 6 KILLED; afterwards: 83 passed
$ notebooks: 01 regenerated (PASTE text cites D-004 and peak_rss_mb_so_far, "provisional" removed); 02 byte-identical (cmp)
```

---

## CR-01 (Tasks 1.4a/1.4b)
Status: DONE (architecture v1.1, D-005). Built 2026-12-05 on Vishnu's PC (Windows 11, Python 3.12.10, `.venv`), real Kaggle data. Not committed.

### What changed and why
The real EDA run showed that `installments_payments.csv` has one row per *payment*: judged per row, 99.75% of "underpaid" flags were false (split instalments whose parts add up). CR-01 Option A judges each scheduled instalment once.

| file | change |
|---|---|
| `verireason/data/features.py` | Added `INSTALMENT_KEY` (SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) and `instalment_level(inst, rel_tol, abs_tol)` (rules 2–6: due = max, paid = sum, n_paid, last_entry; underpaid = `paid < due − max(due·rel_tol, abs_tol)`, NaN if no payment amount; late = last_entry > due day; days_late clipped at 0). `aggregate_installments(inst, rel_tol, abs_tol)` now groups instalments per applicant (rule 7). `INSTALLMENT_INPUTS` gains the 2 ID columns. `build_feature_table` passes the 2 config tolerances. |
| `verireason/data/eda.py` | Imports `INSTALMENT_KEY`, `instalment_level`, `aggregate_installments` from `features` (no redefinition). The old per-row rule survives only as the diagnostic `row_level_shares`. `instalment_diagnostics` groups n_rows, n_flagged, curr_min/max, due_min by the same key. The split check compares per-row vs the shipped feature and adds the 6 CR-01 §5.1 counts (+ `n_application_rows`, `n_applicants_underpaid_nonzero`, needed to check 2,372 exactly). D-004 fields kept. |
| `configs/default.yaml` | `features.inst_amount_rel_tol: 1.0e-6`, `features.inst_amount_abs_tol: 1.0`, `schema_version: 2`; removed `eda.split_check.amount_rel_tol`; the false "far below one cent" comment replaced by the CR-01 §4.1 text. Step 4 keys untouched. |
| `verireason/data/load.py` | Comment only (the 2 ID columns are now feature inputs). |
| `tests/fixtures/mini_side_tables.py` | 100002 split instalment (600 + 400 vs 1000); EXPECTED[100002] = COUNT 2, LATE 0.5, UNDERPAID 0.0, MAX 50.0. |
| `tests/test_aggregates.py` | Updated call; new tests `test_split_payment_counts_once`, `test_float32_split_is_not_underpaid` (abs_tol = 0), `test_shortfall_within_one_unit_is_not_underpaid` (0.5 → 0, 1.5 → 1), `test_zero_due_is_not_underpaid`, `test_instalment_with_no_payment_is_counted_but_not_in_shares`, `test_last_part_decides_late` (both row orders), `test_max_days_late_equals_per_row_formula`. |
| `tests/test_eda.py` | `SPLIT_ROWS` gains applicant 5: E1 no payment, E2 same (prev, number) as E1 but another due day, E3 due varies (700 then 750, paid 700 + 50). Hand values re-derived (rho underpaid 5/8, rho late 7.5/√60, false share 5/8, all 8 new counts). The float32-split test moved to test_aggregates. `test_main_writes_summary_json`: the main fixture now has 1 split instalment of 8. |

**Implementation choices**
- `instalment_level` keeps `INSTALMENT_KEY` as its index (the old eda version reset it). Why: eda attaches its diagnostics with `.join` on the key; both groupbys use the same key, `sort=False`, `dropna=False`, so the indexes are identical. Alternative (relying on row position) was rejected as fragile.
- The split check calls `aggregate_installments` (the shipped feature) *and* `instalment_level` (for counts), so the instalment groupby runs twice. Why: the comparison must be against the real feature function, not a re-derivation. Cost: EDA peak 3,428.9 MiB vs 2,849.5 MiB before (below), still under the 6 GB target. The feature build itself runs it once.
- `n_applicants_no_payment` counts installments applicants (1,249 in the CR), not application rows.

### Commands run and real outputs
```
$ pytest tests/test_aggregates.py -q        → 20 passed in 2.56s
$ pytest tests/test_eda.py tests/test_aggregates.py -q   → 27 passed in 3.10s
```
```
$ python -m verireason.data.eda --config configs/default.yaml > results/runs/step01_eda_v2.log 2>&1
exit=0   wall_s=29
peak RSS after the installment split check: 3428.9 MiB
  "n_rows": 13605401,
  "n_instalments": 12862309,
  "n_instalments_with_several_applicants": 0,
  "share_instalments_multi_row": 0.05678544964205105,
  "n_underpaid_rows": 1295493,
  "share_false_underpaid_rows": 0.9976541748971242,
  "n_single_row_flags_within_tolerance": 120,
  "underpaid_share": {"n_applicants": 339578, "spearman": 0.09996162829631328, "share_applicants_differ": 0.2571515233613485},
  "late_share":     {"n_applicants": 339578, "spearman": 0.9991177964749833,  "share_applicants_differ": 0.029998998757281094},
  "n_underpaid_instalments": 2806,
  "n_application_rows": 307511,
  "n_applicants_underpaid_nonzero": 2372,
  "share_applicants_underpaid_nonzero": 0.007713545206512937,
  "n_instalments_due_varies": 89584,
  "n_prev_number_pairs": 12861994,
  "n_instalments_no_payment": 2891,
  "n_applicants_no_payment": 1249,
  "rule": {..., "inst_amount_rel_tol": 1e-06, "inst_amount_abs_tol": 1.0, ...},
  "change_request_triggered": true,
  "peak_rss_mb_so_far": 3428.9
```
Reproduction of CR-01 §1 under the rule it was measured with (relative tolerance only), `<scratchpad>/relonly.py` = the same `installment_split_check` with `inst_amount_abs_tol = 0.0`, nothing written to `results/`:
```
"share_false_underpaid_rows": 0.9975491955572126,
"underpaid_share": {"spearman": 0.10195757929277309, "share_applicants_differ": 0.25706317841556287},
"late_share": {"spearman": 0.9991177964749833, ...},
"n_underpaid_instalments": 2934,
"n_applicants_underpaid_nonzero": 2488
```
`share_applicants_differ` cause check, `<scratchpad>/boundary.py` (underpaid, relative-only rule):
```
dtypes float32 float32 float64
differ f32-vs-f32: 0.25706317841556287
differ f32-vs-f64 (v1.0 way): 0.260879680073503
applicants with |diff| within 1e-6 of 0.1: 1296 of 339578
```
```
$ python -m verireason.data.features --config configs/default.yaml > results/runs/step01_features.log 2>&1
exit=0   wall_s=9
PerformanceWarning: DataFrame is highly fragmented ... feats.insert(0, "TARGET", target)   (pre-existing code, unchanged)
peak RSS after the installments aggregates: 2531.2 MiB
{"n_rows": 307511, "n_features": 132, "target_rate": 0.08072881945686496,
 "train": {"n": 215257, "target_rate": 0.08072675917624049},
 "valid": {"n": 46127, "target_rate": 0.08073362672621241},
 "test":  {"n": 46127, "target_rate": 0.08073362672621241}, "peak_rss_mb": 2531.2}
```
Cross-check of the written `data/processed/features.parquet`:
```
rows 307511
underpaid>0 2372
{'INST_COUNT': float32, 'INST_LATE_SHARE': float32, 'INST_MAX_DAYS_LATE': float32, 'INST_UNDERPAID_SHARE': float32}
INST_COUNT==0 15868
schema_version 2
```

### Expected vs actual (BUILD_PLAN Task 1.4b)
| field | expected (reviewer-measured) | actual (real run above) | match |
|---|---|---|---|
| `n_underpaid_instalments` | 2,806 | 2,806 | yes |
| application rows with INST_UNDERPAID_SHARE > 0 | 2,372 (0.77%) | 2,372 (0.7714%) | yes |
| `n_instalments_due_varies` | 89,584 | 89,584 | yes |
| `n_prev_number_pairs` | 12,861,994 | 12,861,994 | yes |
| `n_instalments_no_payment` | 2,891 | 2,891 | yes |
| `n_applicants_no_payment` | 1,249 | 1,249 | yes |
| `n_instalments` (CR §1) | 12,862,309 | 12,862,309 | yes |
| false share (CR §1) | 0.9975 | 0.99765 shipped rule; **0.9975492** relative-only | yes, see note 1 |
| underpaid Spearman (CR §1) | 0.102 | 0.0999 shipped rule; **0.10196** relative-only | yes, see note 1 |
| late Spearman (CR §1) | 0.9991 | 0.99912 | yes |
| underpaid applicants differ (CR §1) | 26.1% | 25.7% (both rules) | see note 2 |
| features output rows | 307,511 | 307,511 | yes |
| features peak RSS | ≤ about 3.5 GiB est.; ≤ 6 GB target | 2,531.2 MiB, wall 9 s | yes |

Notes:
1. The CR §1 numbers were measured under the relative-only tolerance. With `abs_tol = 0` the check reproduces them to every printed digit (0.9975491955572126, 0.10195757929277309, 2,934, 2,488). The shipped 1-unit floor turns 128 more instalments to "not underpaid", which moves the false share to 0.99765 and rho to 0.0999. Expected, by design.
2. `share_applicants_differ` (a diagnostic, not a regression value) is 0.2571 vs the v1.0 log's 0.2609. Cause: 1,296 applicants have |row share − instalment share| exactly 0.1 in decimal. v1.0 compared a float32 share with a float64 one, which tipped them over the `> 0.1` threshold; both shares are now float32. Same effect on late (0.029999 vs 0.029896). Not a feature change; the code was not adjusted.
3. EDA peak RSS rose from 2,849.5 to 3,428.9 MiB (the instalment groupby now runs twice, see choices). Under 6 GB; free RAM before the run was 6.9 GiB.

### Tests and checkpoint
```
$ pytest -q                 → 224 passed in 39.08s
$ ruff check .              → 1 E501 in tests/test_aggregates.py:157 → fixed (split the line) → All checks passed!
$ ruff format --check .     → 63 files already formatted
$ pytest tests/test_aggregates.py -q (after the fix) → 20 passed in 2.54s
```
Mutation checks, on a scratchpad copy of `verireason/`, `tests/`, `configs/` (PYTHONPATH pointed at the copy; `verireason.data.features.__file__` printed to confirm), then deleted:
```
M1 aggregate_installments back to the v1.0 per-row rule:
   FAILED test_installment_aggregates[100002], test_split_payment_counts_once,
          test_feature_table_keeps_application_rows_and_fills_counts   → 3 failed, 17 passed
M2 allowed_shortfall = due * rel_tol (abs_tol dropped):
   FAILED test_shortfall_within_one_unit_is_not_underpaid             → 1 failed, 19 passed
```

**Review fixes (`docs/reviews/step-01-CR01-round-1.md`, APPROVED):** CR01 R1-01 fixed: a 499.0 row (short by exactly 1.0) was added to `test_shortfall_within_one_unit_is_not_underpaid`, expecting `[0.0, 1.0, 0.0]`. CR01 R1-02 fixed: new `test_unknown_due_day_still_forms_an_instalment`, where a NaN DAYS_INSTALMENT still gives COUNT 2, UNDERPAID 0.5 and LATE 0.0. On a scratchpad copy, both mutants now fail: `<` to `<=` gives 1 failed / 27 passed, and removing `dropna=False` gives 1 failed / 27 passed. Afterwards, `pytest -q` gave 225 passed in 38.06s, and ruff check and ruff format were both clean. R1-04 was skipped (optional).

### Notes for later steps
- `data/processed/` (features, splits, manifest) now exists from real data at schema_version 2; P9 → P10 → P12 → Step 4 runs can use it.
- `share_applicants_differ` is sensitive at exactly 0.1; if it is ever used for a decision, compare with a small epsilon.
- Pre-existing `PerformanceWarning` (fragmented frame) at `features.py` `feats.insert(0, "TARGET", ...)`; harmless, not touched (out of scope).
- 15,868 application rows have INST_COUNT = 0 (no installment history).

## Real-data runs (2026-12-05, Vishnu's PC, Windows 11, Python 3.12.10)

These runs used the real Kaggle data on Vishnu's PC (16 GB RAM, other apps closed) instead of Colab. The orchestrator ran them; full logs are in `results/runs/`.

| command | key output | log |
|---|---|---|
| `python -m verireason.data.load --config configs/default.yaml` | rows: application 307,511; bureau 1,716,428; previous 1,670,214; installments 13,605,401; peak RSS 3,595.8 MB; 11.6 s | `step01_load.log` |
| `python -m verireason.data.eda --config configs/default.yaml` (v1.0) | target_rate 0.0807; DAYS_EMPLOYED anomaly 55,374; D-004 trigger fired → CR-01 | `step01_eda.log` |
| `python -m verireason.model.train --config configs/default.yaml` | best config 3 (depth 4, min_child_weight 20, colsample 0.8), best_iteration 699; val AUC 0.7749; **test AUC 0.7777 [0.7702, 0.7856]** (95% bootstrap); fit_seconds 41.49; median grid fit 30.2 s; projected Rashomon hours 0.46; peak RSS 1,120.7 MB; split 215,257 / 46,127 / 46,127; 6 min 31 s total | `step01_train.log`, `results/model/tuning.csv` |
| `python -m verireason.model.policy --config configs/default.yaml` | reject top 20%: threshold 0.1183; test rejected 9,226 of 46,127; default rate approved 0.0449 vs rejected 0.2241. Top 10% sensitivity: threshold 0.1861; default rate approved 0.0565 vs rejected 0.2992 | `step01_policy.log`, `results/model/baseline.json` |

The CR-01 eda v2 and features runs are in the "CR-01 (Tasks 1.4a/1.4b)" section above. The `Done when` peak-RSS limit (≤ 6 GB) is met: the highest peak was 3,595.8 MB, in `data.load`.
