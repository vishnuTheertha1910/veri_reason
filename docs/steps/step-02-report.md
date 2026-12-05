# Step 02: Reason taxonomy and lawful-reason audit
Status: DONE-PENDING-COLAB (code and tests done; real audit numbers PENDING REAL RUN; taxonomy PENDING VISHNU SIGN-OFF)

| part | status |
|---|---|
| Task 2.1 taxonomy YAML + loader, tests | DONE |
| Task 2.1 "every real column covered" against the real CSV header (`data` marker) | PENDING REAL RUN (skips until `application_train.csv` exists) |
| Task 2.2 audit code, tests (planted proxies, hand η/V) | DONE |
| Task 2.2 real `proxy_audit.csv` + `recoverability.json` | PENDING REAL RUN (notebook 03, needs P3 + P9) |
| Task 2.3 `proxy_summary_by_family`, RESULTS.md template | DONE (numbers PENDING REAL RUN) |
| Task 2.3 three-part sign-off (a, b, c) | PENDING VISHNU SIGN-OFF (not recorded by me) |
| Checkpoint 2 (pytest, ruff, CI marker, mutation check) | DONE |

## What was built
| file | purpose |
|---|---|
| `configs/taxonomy.yaml` | 13 families, 3 coarse groups, generic wording, `dropped_columns`. Every one of the 132 model features maps to exactly one family. `*_SOCIAL_CIRCLE`, `REGION_RATING_CLIENT*` and (for now) `NAME_EDUCATION_TYPE` are in unsayable `other`. |
| `verireason/reasons/taxonomy.py` | `load_taxonomy`, `map_features`, `family_index`, `families_matching`, `TaxonomyError`. Pydantic models with `extra="forbid"`, plus one validator holding the C5/§5.1 rules. |
| `verireason/reasons/audit.py` | `correlation_ratio(_frame)`, `cramers_v`, `proxy_audit`, `stratified_sample`, `recoverability`, `proxy_summary_by_family`, `run_audit`, and the CLI `python -m verireason.reasons.audit`. |
| `configs/default.yaml` | new `audit.recoverability` block (valid_share, min_class_rows, max_depth, learning_rate, num_boost_round) and a comment on `sample_rows` |
| `tests/test_taxonomy.py` | 28 tests (1 `data`-marked) |
| `tests/test_audit.py` | 15 tests |
| `notebooks/03_audit.ipynb` | thin Colab notebook: setup cells copied verbatim from 02, then the `data` taxonomy test, the audit and a copy to Drive |
| `docs/RESULTS.md` | new file; the "Lawful reasons" section as a template, with every number PENDING REAL RUN |

### Task 2.1: why it is built this way
- **YAML shape** is ARCHITECTURE C5, field for field. Feature entries are exact names, or a regex written as `^...$`, used for `FLAG_DOCUMENT_2..21`, `AMT_REQ_CREDIT_BUREAU_*`, the 42 building stats, `EXT_SOURCE_1..3` and the 4 social-circle columns.
- **Validation at load time** (`Taxonomy.check_rules`):
  - unique family and coarse ids;
  - a sayable family needs an existing coarse group (§5.3 uses `group(f)`);
  - an opaque family needs `coarse_group: null` and no tips;
  - protected implies not sayable;
  - every regex must compile;
  - aliases are unique, case-insensitive, across families, coarse groups and generic.

  `extra="forbid"` makes a typo such as `sayble:` an error. YAML and Pydantic errors are re-raised as `TaxonomyError`.
- **`map_features`** raises if a feature matches 0 families, 2 or more families, or the protected family (DEC-04). It collects every problem before raising, so one run shows all the fixes needed.
- **`family_index`** gives the non-protected families in YAML order (12). That fixes the C6 column order.
- **The protected family** (`personal_demographics`) lists the 5 raw protected columns as its members, so the coverage test can account for them. `map_features` guarantees it gets no *model* feature.

### Task 2.2: why it is built this way
- **Type-pair table (C7):**

  | feature × protected | measure |
  |---|---|
  | numeric × numeric | \|Spearman\| (`DataFrame.corrwith`, NaN dropped pair by pair) |
  | categorical × numeric, and numeric × categorical | η |
  | categorical × categorical | Cramér's V |

  "Categorical" means a non-numeric dtype; 0/1 flags count as numeric.
- **η is vectorised.** `correlation_ratio_frame` computes η for all numeric columns in one groupby: group sums and counts skip NaN per column, and a NaN category is its own group. `correlation_ratio` is the same code applied to one column, so there is only one implementation.
- **Cramér's V** comes from `chi2_contingency(..., correction=False)`. Yates' correction would lower V on 2×2 tables only.
- **Flag rule:** `value >= cfg["audit"]["assoc_flag"]` (inclusive). A NaN value (constant column) is never flagged. `rank` is for display only.
- **Sample:** `stratified_sample` takes 50k rows stratified on TARGET with seed `cfg.seed`.
- **Recoverability:** one small XGBoost per protected attribute, with settings from `audit.recoverability`. It is trained on 75% of the sample and scored on 25%:
  - AUC for 2 classes, one-vs-rest macro AUC for more, R² for numeric attributes;
  - classes rarer than `min_class_rows` = 50 are dropped and listed. This covers `CODE_GENDER = "XNA"` and `NAME_FAMILY_STATUS = "Unknown"`, which are tiny in the real data according to community EDA (UNVERIFIED here).
- **`run_audit`** joins `features.parquet` and `protected.parquet` on SK_ID_CURR (inner join, row count checked), samples, audits, and writes 3 files to `results/audit/`. `recoverability.json` also carries the runtime and peak RSS (BUILD_PLAN 2.2). `main()` prints the flagged pairs, the `REGION_RATING_CLIENT*` rows (DEC-14), the summary and the JSON.

### Task 2.3
- `proxy_summary_by_family(audit)` returns one row per family: n_features, n_flagged_pairs, flagged_features, and the strongest pair (value, feature, attribute, metric), strongest family first.
- `docs/RESULTS.md` "Lawful reasons" is a template. Table 2 already lists the 10 `REGION_RATING_CLIENT*` × protected rows with their measures. Table 3 has the per-family feature counts, which come from the command below; every value is PENDING REAL RUN.

## Key implementation choices
| choice | alternatives | why | where |
|---|---|---|---|
| Pydantic + one `model_validator` | hand-written dict checks | ARCHITECTURE C5 says Pydantic; `extra="forbid"` catches typos for free | `taxonomy.py` `Taxonomy.check_rules` |
| Protected family lists the 5 raw columns | `features: []` plus reading `cfg.features.protected` | C5 test wording: "a member of the protected family"; keeps the taxonomy self-contained | `taxonomy.yaml`, `map_features` |
| `NAME_EDUCATION_TYPE` in `other` (unsayable) | a sayable family (e.g. employment_stability) | DATA_PLAN leaves it open for Vishnu; the safe default is "not stated" until he decides; `other` is the C5 home of "remaining columns" | `taxonomy.yaml` |
| η vectorised with one groupby | a per-pair loop | about 120 numeric features × 2 categorical attributes; one groupby per attribute | `audit.correlation_ratio_frame` |
| Yates off in V | scipy default (Yates on 2×2) | V must not depend on the table shape | `audit.cramers_v` |
| Rare classes dropped in recoverability | keep them | a class with 4 rows cannot be stratified into a held-out part; its AUC would be noise | `audit.recoverability` |
| Fixed 200 rounds, no early stopping | tuned model | recoverability is a reported fact (C7), not a tuned model; fixed settings make it reproducible | `default.yaml` `audit.recoverability` |
| `data` test skips if the CSV is absent | fail | plain `pytest -q` stays green locally before P3; CI deselects it by marker anyway | `test_real_header_matches_expected_columns` |

## Commands run and real outputs

Baseline before this step:
```
.venv/Scripts/python -m pytest -q
83 passed in 6.07s
```
Library versions in `.venv`:
```
.venv/Scripts/python -c "import pandas, numpy, scipy, xgboost, pydantic, sklearn; print(...versions)"
3.1.2 2.5.5 1.18.1 3.3.0 2.14.4 1.9.1      (pandas, numpy, scipy, xgboost, pydantic, scikit-learn)
```

Task 2.1:
```
.venv/Scripts/python -m pytest tests/test_taxonomy.py -q
27 passed, 1 skipped in 1.74s
.venv/Scripts/python -m pytest tests/test_taxonomy.py -q -m data -rs
SKIPPED [1] tests\test_taxonomy.py:191: data\raw\application_train.csv not downloaded yet
1 skipped, 27 deselected in 1.24s
```
Features per family (computed with the real Step 1 feature code on the 122-column list):
```
132
repayment_history 5
existing_debt 4
recent_credit_applications 8
prior_refusals 3
loan_vs_income 7
income_level 2
employment_stability 4
assets 3
documents_verification 28
housing_residence 56
credit_bureau_score 3
other 9
other: ['NAME_CONTRACT_TYPE', 'NAME_TYPE_SUITE', 'NAME_EDUCATION_TYPE', 'REGION_RATING_CLIENT', 'REGION_RATING_CLIENT_W_CITY', 'OBS_30_CNT_SOCIAL_CIRCLE', 'DEF_30_CNT_SOCIAL_CIRCLE', 'OBS_60_CNT_SOCIAL_CIRCLE', 'DEF_60_CNT_SOCIAL_CIRCLE']
```

Task 2.2:
```
.venv/Scripts/python -m pytest tests/test_audit.py -q
15 passed in 2.45s
```
Planted-data values: `proxy_audit` on `planted_data(3000, seed=0)` from `tests/test_audit.py`. This is **synthetic** test data, not a result.
```
              feature                family protected_attr     metric     value  flagged  rank
0     OCCUPATION_TYPE  employment_stability    CODE_GENDER  cramers_v  0.790684     True   1.0
1    NAME_INCOME_TYPE          income_level    CODE_GENDER  cramers_v  0.028049    False   2.0
2       DAYS_EMPLOYED  employment_stability    CODE_GENDER        eta  0.025992    False   3.0
3  NAME_CONTRACT_TYPE                 other    CODE_GENDER  cramers_v  0.014687    False   4.0
4          AMT_CREDIT        loan_vs_income    CODE_GENDER        eta  0.001707    False   5.0
5       DAYS_EMPLOYED  employment_stability     DAYS_BIRTH   spearman  0.963729     True   1.0
6    NAME_INCOME_TYPE          income_level     DAYS_BIRTH        eta  0.942833     True   2.0
7          AMT_CREDIT        loan_vs_income     DAYS_BIRTH   spearman  0.024989    False   3.0
8     OCCUPATION_TYPE  employment_stability     DAYS_BIRTH        eta  0.015098    False   4.0
9  NAME_CONTRACT_TYPE                 other     DAYS_BIRTH        eta  0.004785    False   5.0
{'task': 'regression', 'metric': 'r2', 'value': 0.9455944661995755, 'n_train': 1500, 'n_valid': 500, 'n_dropped_rows': 0, 'dropped_classes': []}
```
(`rank` was a float here. It has since been changed to a nullable integer.)

Timing check on a **synthetic, random** 50,000 × 132 table with the real feature names. The script is in the session scratchpad, `perf_audit.py`. The association values are meaningless. Only the runtime matters, and only as a local estimate, not a Colab number:
```
features (50000, 132)
proxy_audit s 2.9 rows 660
CODE_GENDER multiclass 0.5 s 18.1
DAYS_BIRTH regression -0.026 s 1.9
NAME_FAMILY_STATUS multiclass 0.497 s 67.1
CNT_CHILDREN regression -0.032 s 1.6
CNT_FAM_MEMBERS regression -0.03 s 1.6
peak rss MiB 535.8
```
In this synthetic table the "categorical" protected columns had up to 40 random classes, which is why they are slow. The real ones have 2 classes (gender) and 5 (family status) after dropping rare classes. 660 pairs = 132 features × 5 attributes.

CLI wiring:
```
.venv/Scripts/python -m verireason.reasons.audit --help
usage: audit.py [-h] [--config CONFIG] [--taxonomy TAXONOMY]
```

Checkpoint 2:
```
.venv/Scripts/python -m pytest -q
125 passed, 1 skipped in 7.97s
.venv/Scripts/python -m pytest -m "not data and not nli and not llm" -q
125 passed, 1 deselected in 7.83s
.venv/Scripts/ruff check .
All checks passed!
.venv/Scripts/ruff format --check .
48 files already formatted
```

Mutation self-check: each mutation was applied with the Edit tool, then the file was restored from a scratchpad copy and its sha256 re-checked.

| # | mutation | result |
|---|---|---|
| M1 | `taxonomy.py`: opaque-tips check disabled (`if False and family.allowed_tips`) | caught: `test_invalid_taxonomy_raises[set_tips_on_opaque]` |
| M2 | `taxonomy.py`: alias uniqueness disabled | caught: 3 failed (`duplicate_alias_across_families`, `alias_clashes_with_coarse_group`, `alias_clashes_with_generic`) |
| M3 | `taxonomy.py`: protected-family check in `map_features` disabled | caught: `test_protected_column_as_model_feature_raises` |
| M4 | `audit.py`: flag `>=` → `>` | caught: `test_flag_threshold_is_inclusive` |
| M5 | `audit.py`: flag `>=` → `<=` | caught: 2 failed (planted proxies, threshold) |
| M6 | `audit.py`: Cramér's V with Yates (`correction=True`) | caught: `test_cramers_v_matches_hand_value` (0.3535 vs 0.7071) |

After the restores:
```
3e34e2969027617056a17f65c832c1059e6f789ca53bd20c5320fb25c95fbce5 *verireason/reasons/taxonomy.py   (= original)
ad4cd83cc13ce77fa881ab72cc0e25426d4c1592bf5d3e4620b202a590b20ce9 *verireason/reasons/audit.py      (= original)
125 passed, 1 skipped in 7.93s
```

String-literal check (the earlier `\n` incident). `grep -nF '\n'` over the 4 new Python files finds only 2 intact escape sequences: `audit.py:310` `+ "\n"` and `test_taxonomy.py:353` `"families: [unclosed\n"`. All 4 files parse with `ast.parse`, and `notebooks/03_audit.ipynb` loads as JSON (12 cells).

## Tests
- `pytest tests/test_taxonomy.py -q`: 27 passed, 1 skipped (`data`)
- `pytest tests/test_audit.py -q`: 15 passed
- `pytest -q`: 125 passed, 1 skipped (83 before this step + 42 new)

The tests cover:
- each feature maps to exactly one family;
- all 122 columns are accounted for (expected list, fixture CSV, and the real header under `data`);
- aliases are unique (and 3 kinds of clash raise);
- opaque families have no tips and a null group;
- no `*_SOCIAL_CIRCLE` column is sayable;
- `REGION_RATING_CLIENT*` are in `other`;
- the protected family has exactly the 5 protected columns and no model feature;
- 12 kinds of bad YAML, plus unparseable YAML, raise `TaxonomyError`;
- planted numeric, categorical and η proxies are flagged, and noise is not (below 0.1);
- the metric follows the type-pair table;
- η (2 cases) and V (2 cases) match hand-computed values;
- the threshold is inclusive;
- misaligned rows raise;
- the stratified sample keeps the rate and is seeded;
- recoverability works for binary (with rare-class drop), multiclass and regression;
- the summary is right;
- an end-to-end `run_audit` writes all 3 files.

## Results (numbers)
Real-data results are **PENDING REAL RUN**. The only numbers above are synthetic test and timing values, labelled as such.

## Colab instructions: Vishnu, please run
Prerequisites: P3 (Kaggle download) and P9 (`01_eda`, then `02_train`), so that Drive holds `data/raw/application_train.csv`, `data/interim/protected.parquet` and `data/processed/features.parquet`.

Open `notebooks/03_audit.ipynb` in Colab, set `REPO_URL` in the clone cell, and run all cells. The expected runtime is a few minutes: the local synthetic estimate was about 3 s for the pairs plus about 1.5 min for the 5 recoverability models, and Colab's 2 CPUs may be slower. Paste back:
1. **Taxonomy vs the real header:** the output of `!python -m pytest tests/test_taxonomy.py -m data -q -rs`. Expected: `1 passed`. A failure means my 122-column list or a family pattern is wrong; paste the whole error.
2. **Audit:** the whole output of the `%%time !python -m verireason.reasons.audit ...` cell, which is:
   - the flagged pairs;
   - the `REGION_RATING_CLIENT*` rows;
   - the summary by family;
   - `recoverability.json` (runtime, peak RSS);
   - the `%%time` wall time.
3. The `ls -l results/audit` line from the last cell. The 3 files are also copied to Drive under `verireason/results/audit/`.

Without Colab, the same commands run locally once the data is in `data/`:
```
.venv\Scripts\python -m pytest tests/test_taxonomy.py -m data -q -rs
.venv\Scripts\python -m verireason.reasons.audit --config configs/default.yaml
```

## Sign-off checklist for Vishnu (PENDING: I have not recorded any sign-off)
Please answer each line with yes, or with the change you want. ARCHITECTURE C5 and BUILD_PLAN Step 2 need all of (a), (b) and (c).

**(a) Is each family's `sayable` flag right?** ("Sayable" means the letter may name it and give a tip.)
| family | sayable? | what's in it (plain words) | question for you |
|---|---|---|---|
| repayment_history | yes | late or underpaid instalments on past loans with us; days overdue on credit-bureau loans | OK to name? **Thin file (R1-04):** with no past loans (INST_COUNT = 0, NaN shares), the label "your record of repaying past loans on time" describes a record that does not exist. Is that acceptable, or should "no repayment record yet" be handled differently? (The tip is now true either way: "builds a good repayment record".) |
| existing_debt | yes | how many credits you have at the bureau (open and closed), how many are open, the overdue amount, debt ÷ credit limit | OK to name? |
| recent_credit_applications | yes | bureau enquiries in the last hour to year; bureau credits and our past applications in the last 365 days | OK to name? |
| prior_refusals | yes | how many past applications with us, how many and what share were refused | OK to name? `PREV_COUNT` stays here (orchestrator, R1-04). Its tip is now conditional: "If an earlier application was refused, ...". The reviewer's alternative was to move `PREV_COUNT` to `recent_credit_applications`; confirm you are happy with the placement. |
| loan_vs_income | yes | loan amount, instalment, goods price, and 4 ratios (credit ÷ income, instalment ÷ income, credit ÷ goods price, instalment ÷ credit) | OK to name? |
| income_level | yes | total income, income type (working, pensioner, ...) | OK to name? Income type may proxy age (pensioner). **R1-06:** `NAME_INCOME_TYPE` also has the category "Maternity leave" (a public data-dictionary value, unchecked here). Stating "your income and its source" when that category drives the reason comes close to citing sex or pregnancy. |
| employment_stability | yes | days employed, "no employment length" flag, occupation, employer type | OK to name? Occupation may proxy gender, and the flag may proxy age |
| assets | yes | owns a car, the car's age, owns property | OK to name? |
| documents_verification | yes | which of documents 2–21 were provided, days since the ID document changed, which phones and email were given, days since the phone changed | OK to name? |
| housing_residence | yes | housing type, 47 building statistics, region population, days since registration change, 6 "address differs from work or registration" flags | OK to name? It includes REGION_POPULATION_RELATIVE, a geographic column; ARCHITECTURE puts it here, unlike REGION_RATING_CLIENT* |
| credit_bureau_score | no (opaque) | EXT_SOURCE_1/2/3 | stays opaque? **R1-06:** the label "information received from external credit information sources" (from ARCHITECTURE §5.4) and the alias "credit score" claim more than brief §4 ("normalised scores from external data sources"). The reviewer suggests the label "scores received from external data sources" and dropping the alias "credit score". Changing the label touches frozen §5.4 wording, so it needs your OK. |
| other | no (opaque) | contract type, who came with you, **education**, the 4 social-circle counts, the 2 region ratings | stays opaque? |
| personal_demographics | no (protected) | gender, age, family status, children, family size | never stated, never a model input (DEC-04) |

**Completeness-style tips (R1-06).** These five tips suggest that missing information was the cause:
- `assets`: "Listing all the assets you own ...";
- `documents_verification`: "Providing all requested documents ...";
- `housing_residence`: "Make sure your address details are complete ...";
- `income_level`: "Including all regular, documented income ...";
- `employment_stability`: "Providing complete and up-to-date employment details ...".

When the driver is a building statistic, `REGION_POPULATION_RELATIVE`, `REG_CITY_NOT_WORK_CITY` or `DAYS_ID_PUBLISH`, such a tip misstates the cause. Options: keep them, reword them, or set `allowed_tips: []` for those families. Each is a YAML-only change.

**Open point (DATA_PLAN §3.1):** is `NAME_EDUCATION_TYPE` a sayable reason? Orchestrator 2026-12-04: it stays unsayable for now (the default); your answer is pending. I put it in unsayable `other` as the safe default. If you say yes, it moves to a sayable family (`employment_stability` is the nearest fit), and that family's label must then cover education too. Expect the audit to flag it as a proxy.

**(b) Is each coarse label a true description of every family under it?**
| coarse label | member families | true for all? |
|---|---|---|
| "your credit history" | repayment_history, existing_debt, recent_credit_applications, prior_refusals | ? |
| "your ability to afford the loan repayments" | loan_vs_income, income_level, employment_stability, assets | ? (Is "assets" about affording repayments?) |
| "details in your application" | documents_verification, housing_residence | ? |

The specific labels and the tips are also my wording. Please read them in `configs/taxonomy.yaml`.

**(c) `REGION_RATING_CLIENT` and `REGION_RATING_CLIENT_W_CITY` are in `other` (unsayable).** The test `test_region_rating_columns_are_in_other` passes, and the audit prints their rows. Confirm once RESULTS.md Table 2 has real numbers.

## Assumptions
1. **The 122 columns.** The list in `tests/test_taxonomy.py` is written from the public dataset's documented layout and has not been checked against the file yet. The `data` test checks it against the real header (paste item 1).
2. **"The protected family has zero features"** means zero *model* features. The YAML lists the 5 raw protected columns as members, so the C5 coverage test can account for them.
3. **Placements the architecture does not spell out:**
   - BUREAU_COUNT and BUREAU_OVERDUE_SUM → existing_debt;
   - PREV_COUNT → prior_refusals;
   - CREDIT_GOODS and CREDIT_TERM → loan_vs_income;
   - DAYS_REGISTRATION and the 5 `*_MODE` building categoricals → housing_residence;
   - DAYS_LAST_PHONE_CHANGE and FLAG_EMP_PHONE / FLAG_WORK_PHONE → documents_verification ("contact flags");
   - NAME_CONTRACT_TYPE and NAME_EDUCATION_TYPE → other.

   All of these are open in the sign-off.
4. **Audit population.** The audit samples from all rows of `features.parquet` (every split). It is descriptive and selects no model, so using test rows does not leak anything.
5. **Stratification** is on TARGET. The plan says "stratified" without naming the column, and TARGET is the project's stratification everywhere else.
6. **Personal_demographics aliases** are empty, because the verifier's protected vocabulary is `configs/protected_terms.yaml` (Step 6).
7. **Rare classes in recoverability.** The XNA and Unknown counts in the real data come from community EDA and are UNVERIFIED here; `dropped_classes` in the real output will show them.

## Deviations from plan
- **`proxy_audit` signature.** It takes `tax`, as BUILD_PLAN 2.2 says (ARCHITECTURE C7 omits it). The output has an extra `rank` column, which C7 itself mentions as "a top-10 rank is kept as a display column only".
- **Small helpers beyond the named functions:**
  - `families_matching`: lets tests and callers see every match;
  - `correlation_ratio_frame`: the vectorised η;
  - `stratified_sample`;
  - `run_audit`: the CLI body, testable end to end.
- **A third output file:** `results/audit/proxy_summary_by_family.csv`.
- **New config block** `audit.recoverability`, because the small XGBoost's settings would otherwise be magic numbers.
- **`docs/RESULTS.md` is new;** it did not exist yet.
- **How the notebook was written.** `notebooks/03_audit.ipynb` came from a scratchpad script that copies notebook 02's 6 setup cells verbatim and uses `json.dump`, not the Write tool. This was the safest way to get the JSON escaping right. The notebook was then checked by loading it and printing every cell.
- **One warning filter.** `tests/test_taxonomy.py` silences `pandas.errors.PerformanceWarning` with a module-level filter (see notes).

## Notes for later steps
- **Step 1 owner (`features.py`).** On a wide frame (my 1-row, 122-column test frame) `build_application_features` triggers pandas' "DataFrame is highly fragmented" PerformanceWarning at lines 80–85 (adding 6 columns one by one). It is harmless for correctness and may or may not appear on the real data. I did not touch Step 1 code. Notebook 02's real-run output will show whether it appears.
- **Step 3.** Use `map_features` and `family_index` from `verireason/reasons/taxonomy.py`. Provenance needs a `taxonomy_sha256`; hash the YAML file bytes (not written yet: no use for it in Step 2).
- **Step 6 (verifier aliases).** Aliases are unique as exact strings (case-insensitive), but alias *matching* in letters should use word boundaries and longest match first, because some aliases contain others within one family ("enquiries" / "credit enquiries").
- **Step 4 / §5.4.** STATE.md's note on unstable opaque families (generic vs `dropped_unstable`) is untouched here. The taxonomy only guarantees `coarse_group: null` for opaque families.
- **If the sign-off moves `NAME_EDUCATION_TYPE`,** these change: one YAML line, the RESULTS.md Table 3 counts, and `test_opaque_families_have_no_tips_and_no_coarse_group` (which is unaffected, because it checks families, not columns).
- **Step 3 (update after round 1).** `taxonomy_sha256` now exists in `recoverability.json` (`artifacts.sha256_file` of the YAML). Step 3 should hash the same way.
- **Step 6 (update after round 1).** Labels and tips no longer contain foreign aliases at word boundaries; a load-time rule now enforces this. The verifier should match aliases at word boundaries too ("repayments" must not match "repayment").

## Review fixes

### Round 1 fixes (`docs/reviews/step-02-round-1.md`)
| id | severity | status | how |
|---|---|---|---|
| R1-01 | BLOCKER | fixed | `proxy_audit` drops protected classes with fewer than `audit.min_class_rows` rows before scoring. The key moved out of `audit.recoverability`, so both views read one key, through one helper, `rare_classes`. Rows are dropped, not relabelled NaN. The dropped classes are listed in the new `dropped_classes` column of `proxy_audit.csv`. New test: `test_rare_protected_class_does_not_change_v`. |
| R1-02 | MAJOR | fixed | 3 tests added: `test_negative_numeric_proxy_is_flagged`, `test_cramers_v_non_square_hand_value` (3×2, χ² = 4, V = √(4/6)) and `test_recoverability_is_held_out` (pure noise, \|AUC − 0.5\| < 0.1). M-a, M-f and M-b2 are now killed (table below). |
| R1-03 | MAJOR | fixed | The `loan_vs_income` label and tip now say "what you earn". The `housing_residence` tip is now "Make sure your address details are complete and up to date." A new load-time rule in `Taxonomy.check_rules` rejects any family label, tip, coarse label or generic label that contains, at word boundaries and case-insensitively, an alias owned by another place. Tests: `test_no_label_or_tip_contains_a_foreign_alias` (the real file) plus 3 new bad-YAML cases. |
| R1-04 | MAJOR | fixed (option b) | `PREV_COUNT` stays in `prior_refusals`, as the orchestrator directed. Its tip is now "If an earlier application was refused, addressing those reasons before applying again can help." I checked the other tips the same way: `repayment_history` now says "... builds a good repayment record." (true for thin files), and `existing_debt` now says "If you have outstanding balances, paying them down ...". The thin-file label question is added to sign-off (a). |
| R1-05 | MINOR | fixed | η is computed on per-column ranks (`nums.rank()`, NaN kept). The NaN hand test was recomputed for ranks (η = √(9/10)). New test `test_correlation_ratio_ignores_one_extreme_value` (1e9 outlier). RESULTS.md now says "η sees differences in group means (of ranks) ...; V sees any pattern between categories." |
| R1-06 | MINOR | fixed | Sign-off (a) gains "Maternity leave" in `NAME_INCOME_TYPE`, the `credit_bureau_score` label and "credit score" alias (the reviewer's suggested wording is noted; it touches frozen §5.4 text, so it is left to Vishnu), and the completeness-style tips (5 families). |
| R1-07 | MINOR | fixed | `recoverability` now adds: `value_ci` (percentile bootstrap of the held-out rows, `n_boot` = 200, `ci_level` = 0.95, no refit, so it understates the full uncertainty; stated in the docstring and RESULTS.md); `class_prevalence` and `majority_share` (classification); `per_class_auc` (multiclass); `baseline_r2` (the held-out R² of predicting the training mean). It was cheap: `test_audit.py` went from 2.5 s to about 5 s. |
| R1-08 | SUGGESTION | accepted | `recoverability.json` now carries `taxonomy_sha256` (`sha256_file` of the YAML), `git_sha` and `min_class_rows`. Tested in `test_run_audit_writes_the_three_files`. |

Files changed in round 1:
- `configs/default.yaml` (`audit.min_class_rows` hoisted; `n_boot` and `ci_level` added);
- `configs/taxonomy.yaml` (5 tips and 1 label reworded);
- `verireason/reasons/audit.py`;
- `verireason/reasons/taxonomy.py`;
- `tests/test_audit.py`;
- `tests/test_taxonomy.py`;
- `docs/RESULTS.md`;
- this report.

**A gap I found in my own first R1-01 test, and fixed.** The planted `OCCUPATION_TYPE` had only 2 categories. Adding "XNA" then makes the table 2×3; `min(shape)` stays 2, so V does not deflate. The first version of the test was therefore green only because of its `dropped_classes == "XNA"` assertion. I split the planted occupation into 4 labels (2 per gender, drawn last so the other draws are unchanged). The test now shows the deflation:
```
V no XNA 0.7911 | 1 XNA, no drop 0.5597 | 1 XNA, with fix 0.791 dropped XNA
```
The ratio 0.5597 / 0.7911 = 0.71 ≈ 1/√2, which matches the reviewer's experiment.

Recoverability on synthetic test data (seeds as in the tests; values not results):
```
noise held-out {"task": "binary", "metric": "auc", "value": 0.4923922096226536, "value_ci": [0.4413617800667892, 0.5443272052189135], ..., "class_prevalence": {"a": 0.484, "b": 0.516}, "majority_share": 0.516}
multiclass {"task": "multiclass", "metric": "auc_ovr_macro", "value": 0.9566049868285308, "value_ci": [0.9426862389329373, 0.9674992261881151], ..., "per_class_auc": {"mid": 0.916736111111111, "old": 0.9747020504848619, "young": 0.9783767988896195}}
regression {"task": "regression", "metric": "r2", "value": 0.9463739064823834, "value_ci": [0.9363295446354174, 0.9550390647424373], ..., "baseline_r2": -0.0019488546875623403}
```

Round 1 mutation check. Each mutant was applied with the Edit tool, then the file was restored from a scratchpad copy and its hash compared (audit.py `d35a4bc0…`, taxonomy.py `05fa7fa9…`).

| mutant | before round 1 (reviewer) | now |
|---|---|---|
| M-a `spearman.abs()` → `spearman` | 42 passed (survived) | **killed**: `test_negative_numeric_proxy_is_flagged` (1 failed, 20 passed) |
| M-f `min(table.shape)` → `max(...)` | 42 passed (survived) | **killed**: `test_cramers_v_non_square_hand_value` (1 failed, 20 passed) |
| M-b2 score on training rows (`predict(X_tr)[:len(y_va)]`, `y_va = y_tr[:len(y_va)]`) | 15 passed (survived) | **killed**: `test_recoverability_is_held_out`, training AUC 0.97 (\|0.97 − 0.5\| = 0.47) |
| M-r rare-class drop removed (`dropped = []`) | (new) | **killed**: `test_rare_protected_class_does_not_change_v` |
| M-r2 classes listed but rows not dropped | (new) | **killed** on the V value itself (`comparison failed`) |
| T-alias foreign-alias rule disabled | (new) | **killed**: 3 failed (`label_contains_foreign_alias`, `tip_contains_coarse_alias`, `coarse_label_contains_family_alias`) |

Round 1 checkpoint:
```
.venv/Scripts/python -m pytest tests/test_taxonomy.py tests/test_audit.py -q
52 passed, 1 skipped in 5.64s
.venv/Scripts/python -m pytest -q
135 passed, 1 skipped in 10.52s
.venv/Scripts/python -m pytest -m "not data and not nli and not llm" -q
135 passed, 1 deselected in 10.45s
.venv/Scripts/ruff check .
All checks passed!
.venv/Scripts/ruff format --check .
48 files already formatted
```
String-escape check: `grep -nF '\n'` finds only the 2 intact literals (`audit.py:388`, `test_taxonomy.py:392`). `grep -nF '\b'` finds only the 2 word-boundary regexes, both inside raw `rf"..."` strings (`taxonomy.py:124`, `test_taxonomy.py:229`).

Housekeeping: a stray no-op `sed ... /dev/null` ran in one of my commands. It failed ("not a regular file") and touched no file.

## Real-data run (2026-12-05, Vishnu's PC)

The orchestrator ran these; logs are in `results/runs/step02_audit.log`.
- `pytest -m data -q`: 1 passed. The taxonomy covers the real application_train header.
- `python -m verireason.reasons.audit --config configs/default.yaml`: 660 pairs scored, 11 flagged at ≥ 0.3, in 20.3 s. The top flagged features are ORGANIZATION_TYPE 0.615, EXT_SOURCE_1 0.601, NAME_INCOME_TYPE 0.597, DAYS_EMPLOYED_ANOM 0.597, FLAG_EMP_PHONE 0.597, OCCUPATION_TYPE 0.508. Full table: `results/audit/proxy_audit.csv`; recoverability: `results/audit/recoverability.json`.
- Vishnu's taxonomy sign-off (a)(b)(c) is still pending.
