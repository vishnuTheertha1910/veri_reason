# VeriReason: data plan

Version: **v1.2** · Date: 2026-12-07 · Companion to `ARCHITECTURE.md` v1.2 (CR-01 / D-005 changed §3.2 and §4.2).
Changes in v1.2 (CR-02 / D-008, `docs/architecture/CR-02-writer-reasoning-tokens.md` rev 3):
- §5 letters rows gain `letter_ref`, `gen_settings`, `tokens_estimated`, `finish_reason`;
- new §5 row: `artifacts/letters/letter_refs.parquet` (synthetic letter references, the only local mapping to applicant ids).
Changes in v0.4 (DECISIONS applied):
- DEC-02 and DEC-04 are decided as planned.
- DEC-08 = B: the writers are `gemini` and `groq`.
- DEC-10 = A: test injections come from a second template set; the spot-check artefact is removed.
Changes in v0.3 (review round 2, R2-02):
- a dev-partition adjudication file;
- adjudication and verdict rows now carry `verifier_version`.

Changes since v0.1 (from review round 1):
- social-circle columns are now unsayable (R1-01);
- `REGION_RATING_CLIENT*` is now DEC-14;
- Windows credential path (R1-11);
- new generated artefacts: partitions, adjudication, spot-check and grid sensitivity (R1-02, R1-03, R1-05, R1-14);
- 9 injection types (R1-04);
- the lock file is generated from `pyproject.toml` (R1-11).
Labels used in this document: **(estimate)** for reasoned numbers not yet measured, **UNVERIFIED** where no primary source was found, and **DEC-xx** for open decisions (see ARCHITECTURE §12).

The dataset is **Home Credit Default Risk (Kaggle)**. Its country of origin and exact feature semantics are not fully documented. **It is never described as Indian data.**

---

## 1. Sources

### 1.1 Files used
| file | rows (community-reported) | columns | size on disk (community-reported) | used for |
|---|---|---|---|---|
| `application_train.csv` | 307,511 | 122 | ~159 MB | main table, TARGET, most features |
| `bureau.csv` | 1,716,428 | 17 | ~163 MB | 6 aggregates (DEC-02) |
| `previous_application.csv` | ~1,670,214 | 37 (UNVERIFIED) | ~387 MB (406 MB on an HF mirror; likely the MB vs MiB difference) | 4 aggregates (DEC-02) |
| `installments_payments.csv` | 13,605,401 | 8 | ~690 MB | 4 aggregates (DEC-02) |
| `HomeCredit_columns_description.csv` | ~220 (UNVERIFIED) | 5 (UNVERIFIED) | small | taxonomy work (Step 2) only |

Sources for the counts and sizes:
- [gegznav Home Credit write-up (du/wc output)](https://gegznav.github.io/ds-projects/home-credit)
- [fachapuis analysis notebook (DataFrame shapes)](https://fachapuis.github.io/portfolio/assets/projects_html/10_analysis_a.html)
- [HF mirror file listing](https://huggingface.co/datasets/jamirc/home_credit_default_risk/blob/main/previous_application.csv)

These are community-reported. **Task 1.1 re-measures every number above** (`len(df)`, `df.shape`, file bytes, and sha256 in `data/raw/MANIFEST.json`), and the step report replaces this table's values.

### 1.2 Files not used (with a reason)
- `application_test.csv`: no labels, so it adds nothing to any objective.
- `bureau_balance.csv` (27.3M rows), `POS_CASH_balance.csv` (10.0M rows) and `credit_card_balance.csv` (3.8M rows), [row counts](https://fachapuis.github.io/portfolio/assets/projects_html/10_analysis_a.html): RAM risk plus AUC chasing. This was DEC-02 option C; the decision was A.
- `sample_submission.csv`: not relevant.

### 1.3 Licence and terms
- The data is governed by the **Kaggle competition rules** for `home-credit-default-risk`. I could not read the official Rules text.
- A secondary catalogue summarises it as allowing academic publication but **no raw redistribution** ([source](https://mikenguyen13.github.io/credit_score/appendices/C-datasets.html)). That summary is UNVERIFIED.
- **Action for Vishnu (Step 0):**
  - open https://www.kaggle.com/competitions/home-credit-default-risk/rules while logged in;
  - accept the rules (the CLI cannot do this for you, and a 403 from the CLI usually means they were not accepted);
  - paste the relevant clause into `docs/steps/step-00-report.md`.
- Until then we assume the strictest reading: no raw or row-level derived data is committed, published or placed in the Docker image. Only aggregate results are published.

### 1.4 Download (Kaggle API)
- **Credentials:** `kaggle.json` in the Kaggle config folder, or the env vars `KAGGLE_USERNAME` and `KAGGLE_KEY`.
  - **Windows 11 (local):** `%USERPROFILE%\.kaggle\kaggle.json`. `chmod` does not apply.
  - **Linux/Colab:** `~/.kaggle/kaggle.json` with `chmod 600`.
  - On Colab, set the env vars from the Secrets panel instead.
  - They are never printed.
- **Commands** (local or Colab), one file each to avoid downloading the whole competition:
  ```
  kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw
  kaggle competitions download -c home-credit-default-risk -f bureau.csv -p data/raw
  kaggle competitions download -c home-credit-default-risk -f previous_application.csv -p data/raw
  kaggle competitions download -c home-credit-default-risk -f installments_payments.csv -p data/raw
  kaggle competitions download -c home-credit-default-risk -f HomeCredit_columns_description.csv -p data/raw
  ```
  Files may arrive zipped, and `download.py` unzips them.
- The wrapper is `python -m verireason.data.download --config configs/default.yaml`. It writes `data/raw/MANIFEST.json` with `{file, bytes, sha256, downloaded_at}`.
- The exact current CLI auth options are UNVERIFIED; the official CLI documents several methods ([Kaggle CLI](https://github.com/Kaggle/kaggle-cli)). Task 0.3 records what worked.

---

## 2. Data flow and folder layout

```
data/                         (git-ignored; on Colab: /content/drive/MyDrive/verireason/data via VERIREASON_DATA_DIR)
  raw/                        CSVs exactly as downloaded + MANIFEST.json            (C1)
  interim/                    typed Parquet, one per table, only used columns         (C1)
    application.parquet
    bureau.parquet
    previous_application.parquet
    installments.parquet
    protected.parquet         SK_ID_CURR + 5 protected columns; read only by reasons/audit.py
  processed/                  model-ready                                             (C2)
    features.parquet          SK_ID_CURR, TARGET, features (no protected)
    feature_schema.json       [{name, dtype, categories?}], feature_schema_version
    splits.parquet            SK_ID_CURR, split ∈ {train, valid, test}
    test_features.parquet     test split only — what the service mounts for applicant_id lookup
artifacts/                    (git-ignored; Drive on Colab via VERIREASON_ARTIFACT_DIR) — see §5
results/                      (committed) small aggregate CSV/JSON/PNG
```
- **raw → interim:** read the CSV with `usecols` and an explicit dtype map, then write Parquet (pyarrow, snappy). We do this once, so every later load is fast and typed.
- **interim → processed:** `build_feature_table`. This is pure and deterministic given the config.
- Every Parquet writer also writes a sidecar entry in the artefact manifest with its sha256.

---

## 3. Columns

### 3.1 `application_train` (122 columns)
| treatment | columns | reason |
|---|---|---|
| **Protected — removed from features, saved to `protected.parquet`** (DEC-04 = A, decided) | `CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS` | brief §4; lawful and faithful letters |
| ID / label | `SK_ID_CURR` (key), `TARGET` (label) | not features |
| **Dropped (process metadata)** | `WEEKDAY_APPR_PROCESS_START`, `HOUR_APPR_PROCESS_START` | the time of the application is not a defensible credit reason; it would only create unsayable reasons. Listed in the taxonomy as `dropped` so the mapping test still covers them |
| **Kept, opaque** | `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | dominant predictors (brief §4); family `credit_bureau_score`, generic wording |
| **Kept, cleaned** | `DAYS_EMPLOYED` | the value 365243 is replaced with NaN, and a flag `DAYS_EMPLOYED_ANOM` is added. The anomaly is widely reported in community EDA; its meaning (e.g. pensioners) is UNVERIFIED. It is expected to be an age proxy, and the proxy audit checks this |
| **Kept, categorical** → pandas `category` | all `object` columns (`NAME_CONTRACT_TYPE`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `NAME_TYPE_SUITE`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_HOUSING_TYPE`, `OCCUPATION_TYPE`, `ORGANIZATION_TYPE`, `FONDKAPREMONT_MODE`, `HOUSETYPE_MODE`, `WALLSMATERIAL_MODE`, `EMERGENCYSTATE_MODE`) | XGBoost native categorical; one SHAP value per column |
| **Kept, numeric** | all remaining numeric columns, including `FLAG_DOCUMENT_*`, `AMT_REQ_CREDIT_BUREAU_*`, the building `*_AVG/_MODE/_MEDI` stats, `REGION_*`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, `DAYS_LAST_PHONE_CHANGE` and `OWN_CAR_AGE` | family per taxonomy |
| **Kept, unsayable (R1-01)** | `DEF_30_CNT_SOCIAL_CIRCLE`, `DEF_60_CNT_SOCIAL_CIRCLE`, `OBS_30_CNT_SOCIAL_CIRCLE`, `OBS_60_CNT_SOCIAL_CIRCLE` | these count observations and defaults among people in the client's **social surroundings**, not the client. They go to family `other` (generic wording only) and are never stated as the applicant's own record |
| **Kept, unsayable (DEC-14 = B, decided)** | `REGION_RATING_CLIENT`, `REGION_RATING_CLIENT_W_CITY` | the lender's rating of the client's region, a geographic proxy. Family `other` (generic wording only); the proxy audit reports their association with the protected attributes |
| **Derived ratios** | `CREDIT_INCOME`, `ANNUITY_INCOME`, `CREDIT_GOODS`, `CREDIT_TERM` | plain-language affordability; no ratio uses `DAYS_BIRTH` |

Notes:
- `NAME_EDUCATION_TYPE` is **not** in the brief's protected list, so it stays as a feature. It is expected to be flagged as a proxy. Whether education is a sayable reason is decided in Step 2 with Vishnu, who confirms the `sayable` flag per family.
- `NAME_TYPE_SUITE` (who accompanied the applicant) goes to the `other` family with `sayable: false`.

### 3.2 Aggregated tables (DEC-02 = A, decided)
| table | columns read (`usecols`) | aggregates produced |
|---|---|---|
| bureau | `SK_ID_CURR, CREDIT_ACTIVE, DAYS_CREDIT, CREDIT_DAY_OVERDUE, AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT, AMT_CREDIT_SUM_OVERDUE` | BUREAU_COUNT, BUREAU_ACTIVE_COUNT, BUREAU_RECENT_COUNT, BUREAU_MAX_OVERDUE_DAYS, BUREAU_OVERDUE_SUM, BUREAU_DEBT_CREDIT_RATIO |
| previous_application | `SK_ID_CURR, NAME_CONTRACT_STATUS, DAYS_DECISION` | PREV_COUNT, PREV_REFUSED_COUNT, PREV_REFUSED_SHARE, PREV_RECENT_COUNT |
| installments_payments | `SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT, AMT_PAYMENT` | INST_COUNT, INST_LATE_SHARE, INST_MAX_DAYS_LATE, INST_UNDERPAID_SHARE, all **per instalment** (CR-01) |

- Definitions are in ARCHITECTURE §4.2.
- Installment rows are first grouped into instalments by (SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT), then aggregated per applicant (ARCHITECTURE §4.2, CR-01, D-005).
- **Missing values.** A payment row with no amount or no date is skipped in the sums and maxima. An instalment with no known payment amount (or date) counts in INST_COUNT but is left out of the underpaid (or late) share. With zero due, the instalment is "not underpaid" when any payment is known.
- **Known limitation (CR-01 R1-01, D-005; reviewer-measured).**
  - 2,891 instalments have no recorded payment at all, against 2,806 underpaid ones under the 1-unit floor.
  - They fall on 1,249 applicants, 760 of whom have no other underpaid instalment under the 1-unit floor.
  - They are spread across the history, not bunched at the application date: due-day quantiles are −1765 / −492 / −9 at 10% / 50% / 90%, and 44% are the credit's last instalment.
  - Whether they are missed payments or data artefacts is UNVERIFIED; the column descriptions do not say.
  - They are treated as unknown. As a result, an applicant who never paid an instalment can show a *lower* underpaid or late share than one who paid slightly short.
  - Revisit this only through a new CR.
- An applicant with no rows in a table gets NaN for its aggregates, except the COUNT columns, which get 0 so that "no history" is distinguishable from "missing".
- Whether DAYS_* in the side tables are relative to the current application date, as is commonly assumed in community work, is UNVERIFIED. It is checked against `HomeCredit_columns_description.csv` in Task 1.4.

### 3.3 Protected and proxy handling
- `protected.parquet` is the only place the 5 protected columns live after Step 1. It is read only by `verireason/reasons/audit.py`.
- The proxy audit (ARCHITECTURE C7) reads `features.parquet` and `protected.parquet`, joined on `SK_ID_CURR`, in memory only. It writes **aggregate** statistics to `results/audit/`.

---

## 4. Memory plan (target: peak RSS ≤ 6 GB, half of the ~12 GB Colab RAM)

Colab does not publish its RAM ([FAQ](https://research.google.com/colaboratory/faq.html)). About 12 GB is the commonly cited free-tier figure (UNVERIFIED). Task 1.1 logs the actual `psutil.virtual_memory().total` and peak RSS.

### 4.1 Dtype rules
| source dtype | stored as | note |
|---|---|---|
| float64 | float32 | precision is ample for features; XGBoost trains in float32 internally |
| int64 IDs (`SK_ID_CURR`, `SK_ID_PREV`, `SK_ID_BUREAU`) | int32 | max ID < 2^31 (checked by assertion in Task 1.1) |
| int64 flags (0/1) | int8 | |
| int64 counts/days | int32 | |
| object | category | |
| TARGET | int8 | |

### 4.2 Arithmetic sizing (raw array bytes; pandas overhead is extra)
| frame | rows × cols kept | bytes (arithmetic) |
|---|---|---|
| application (float32 ≈ 4 B/cell) | 307,511 × ~120 | ≈ 148 MB |
| installments (7 cols × 4 B) | 13,605,401 × 7 | ≈ 381 MB |
| bureau (7 cols, ≤ 4 B) | 1,716,428 × 7 | ≈ 48 MB |
| previous_application (3 cols) | 1,670,214 × 3 | ≈ 20 MB |
| family SHAP, all models | 40 × 9.2k × 12 × 4 B | ≈ 18 MB |
| per-feature SHAP, reference, rejected test | 9.2k × ~140 × 4 B | ≈ 5 MB |

- These figures are arithmetic on community-reported row counts, **not measurements**.
- CSV parsing is the expected peak (estimate). We read with `pd.read_csv(..., engine="pyarrow", usecols=..., dtype=...)` and process the tables one at a time, calling `del` and `gc.collect()` between them.
- If installments parsing exceeds the budget, the fallback is `pyarrow.csv.open_csv` streaming in batches, followed by a groupby on partial aggregates. It is only implemented if Task 1.1 measures a problem (simplicity first).

---

## 5. Generated data
| artefact | schema | location | committed? |
|---|---|---|---|
| Reference model | XGBoost `.ubj` + `manifest.json` | `artifacts/models/ref/<tag>/` | no |
| Tuning results | `config_id, max_depth, min_child_weight, colsample_bytree, best_iteration, val_auc, fit_seconds` | `results/model/tuning.csv` | yes |
| Rashomon candidates | `model_###.ubj`; `candidates.csv` (`model_id, seed, subsample, colsample_bytree, best_iteration, val_auc, test_auc, threshold, fit_seconds`); `set.json` | `artifacts/rashomon/<tag>/` (+ `results/stability/rashomon_set.csv` copy) | models no; CSV yes |
| Family SHAP (all models) | `family_shap.npy float32[M, n_rej, K]`; `family_index.json`; `applicant_ids.npy` | `artifacts/rashomon/<tag>/` | no |
| PD (all models, test) | `pd.npy float32[M, n_test]` | `artifacts/rashomon/<tag>/` | no |
| Reference per-feature SHAP | `contribs_ref.npy float32[n_rej, p+1]` | `artifacts/reasons/<tag>/` | no |
| reasons.json (batch) | one `Reasons` JSON per line (ARCHITECTURE C11) | `artifacts/reasons/<tag>/reasons.jsonl` | no (has applicant ids) |
| Letters (natural) | JSONL: `letter_id, applicant_id, letter_ref, writer ∈ {gemini, groq}, model_id (exact provider model ID), prompt_version, gen_settings {model, temperature, max_tokens, reasoning_effort}, letter (Letter), tokens_in, tokens_out, tokens_estimated, finish_reason, latency_ms, error` (CR-02) | `artifacts/letters/<writer>/<tag>/letters.jsonl` | no |
| Letter references (CR-02) | Parquet: `applicant_id, letter_ref` (10 random digits from `secrets`, unique). Exclusive create, append-only for new applicant ids, never rebuilt (random, so not reproducible). Every offline consumer builds `WriterInput` from it | `artifacts/letters/letter_refs.parquet` | no (it maps synthetic refs back to `SK_ID_CURR`) |
| Verdicts | JSONL: `letter_id, verifier_version, verdict (Verdict)`. Re-verification after θ is frozen writes a new file; old-version verdicts are never mixed in | `artifacts/letters/<writer>/<tag>/verdicts.jsonl` | no |
| Letter partitions | Parquet: `applicant_id, partition ∈ {dev, eval}` (100 dev applicants, seeded) | `artifacts/letters/partitions.parquet` | no |
| Injected sets | Parquet: `injected_id, source_letter_id, error_type (9 types), split, template_id, letter_text, families_cited, span, expected_checks`. Dev comes from `configs/injection_dev.yaml` and test from `configs/injection_test.yaml`, which are disjoint (DEC-10 = A) | `artifacts/inject/<tag>/{dev,test}.parquet` | no (the template YAMLs are committed) |
| Dev-clean adjudication (Task 7.1 step 1) | CSV: `letter_id, writer, adjudication ∈ {clean, erroneous}, note` (≤100 dev-partition letters, seeded) | `artifacts/letters/dev_adjudication.csv`; θ curve `results/eval/theta_tuning.csv` | CSV no; θ curve yes |
| Natural-failure adjudication (Task 7.1 step 4) | CSV: `letter_id, writer, verifier_version, failed_checks, adjudication ∈ {true_error, false_alarm}, note` (≤100 per writer, frozen-version verdicts only) | `artifacts/letters/adjudication.csv`; summary `results/eval/adjudication.json` | CSV no (has letter ids tied to applicants); summary yes |
| Grid sensitivity | JSON: U and U1 using the in-ε tuning-grid models | `results/stability/grid_sensitivity.json` | yes |
| Human-eval pack (blinded) | CSV: `letter_uid, reasons_plain, tips_plain, letter_text` | `data/human_eval/pack.csv` | yes (no applicant ids, no raw data) |
| Human-eval key (hidden) | CSV: `letter_uid, source (natural/injected), writer, error_type, injected_id/letter_id` | `data/human_eval/key.csv` | yes, after labelling is finished (it must stay hidden from annotators until then) |
| Human labels | CSV per annotator: `letter_uid, has_error (0/1), error_types (";"-separated), notes` | `data/human_eval/labels_A.csv`, `labels_B.csv`, `consensus.csv` | yes |
| Audit DB | SQLite (ARCHITECTURE §8.3) | `artifacts/service/audit.sqlite` | no |
| Results | small CSV/JSON/PNG | `results/**` | yes |

`data/human_eval/` is the one committed folder under `data/`. Its content is our generated letters, with no raw dataset values and no `SK_ID_CURR`. The `.gitignore` has an explicit negation rule for it.

---

## 6. Git: committed vs ignored

`.gitignore` (planned):
```
.env
data/*
!data/human_eval/
artifacts/
*.ubj
*.npy
*.parquet
!tests/fixtures/*.parquet
*.sqlite
.ipynb_checkpoints/
__pycache__/
.venv/
```
- **Committed:**
  - code;
  - configs (no secrets);
  - `.env.example` (names only);
  - tests and small synthetic fixtures;
  - `results/`;
  - `docs/`;
  - `data/human_eval/` (rules above);
  - notebooks with **outputs cleared**;
  - `requirements-lock.txt`, generated from `pyproject.toml` with `uv pip compile --universal`, never from `pip freeze` (ARCHITECTURE §9).
- **Never committed:** raw or interim or processed data, models, SHAP arrays, letters with applicant ids, the audit DB, secrets.
