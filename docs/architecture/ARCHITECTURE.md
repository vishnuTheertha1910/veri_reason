# VeriReason: architecture

Version: **v1.2 (frozen; v1.0 = v0.4.1 frozen 2026-12-03, plus CR-01 / D-005 and CR-02 / D-008)** · Date: 2026-12-07 · Author: architect agent
Companion files: `docs/architecture/DATA_PLAN.md`, `docs/architecture/BUILD_PLAN.md`
Source of truth: `docs/PROJECT_BRIEF.md`. Decisions already made: `docs/DECISIONS.md` (D-001).

Conventions in this document:
- **(estimate)** marks a number I have reasoned out but not measured. A build step replaces it with a measured value.
- **UNVERIFIED** marks an external fact I could not confirm from a primary source.
- **DEC-xx** refers to an open decision in §12. None of them is decided here.
- **Traces to** gives the objective (O1–O10) that each component serves. A component with no objective is cut.

---

## 1. Goal and scope

### 1.1 Pitch (from brief §1, unchanged)
When a lender rejects a loan, Indian regulation requires it to tell the applicant the main reason(s) in writing. VeriReason is a **rejection-reason service**. It turns a credit model's decision into a reason that is:
- **lawful**: it never cites protected attributes;
- **stable**: it would not change under an equally good retrained model;
- **faithful**: the letter says what the model actually did;
- **in the customer's language**;
- **auditable**: every letter traces back to the exact model version and numbers that produced it.

An LLM writes the letter and a verifier checks it. If the check fails, a deterministic template letter is sent instead.

Regulatory framing, used exactly as in brief §4:
- The **binding** motivation is the RBI Fair Practices Code (6 Mar 2007): convey the main reason(s) for rejection in writing. It is carried into RBI's 2025 Responsible Business Conduct Directions for commercial banks.
- Whether the NBFC directions carry the same wording is unverified.
- RBI FREE-AI (13 Aug 2025) is a committee report. We are "aligned with" it, never "required by" it.
- US ECOA/Regulation B is cited as current law. CFPB Circular 2023-03 was withdrawn on 12 May 2025.
- The data is **Home Credit (Kaggle). It is not Indian data, and we never say it is.**

### 1.2 Objectives
| # | Objective | Components that serve it |
|---|---|---|
| O1 | Credit model, held-out ROC-AUC, approval policy | C1 data, C2 features, C3 trainer, C4 policy |
| O2 | ~10–14 reason families, family SHAP = sum of member SHAP | C5 taxonomy, C6 SHAP grouping |
| O3 | Protected attributes never cited; proxy audit | C2 (exclusion), C5 (protected family), C7 audits, verifier rule `protected_mention` |
| O4 | ≥30 near-equally-accurate models; stability gate; % unstable #1 reason | C8 Rashomon set, C9 stability metrics, C10 gate |
| O5 | LLM letter from JSON (English; Hindi or Telugu stretch); template fallback | C11 writer input, C12 template, C13 LLM writer |
| O6 | Rule checks + one model check; fail → template; recall per error type | C14 rules, C15 model check, C16 pipeline, C17 injection |
| O7 | ~150 letters, two annotators, κ, verifier precision/recall vs humans | C18 human-eval pack and analysis |
| O8 | FastAPI, SQLite audit, Docker, pytest; p50/p95; ₹ per 1,000 letters | C19 API, C20 audit store, C21 auth (D-001), C22 benchmark |
| O9 | Streamlit ops dashboard | C23 dashboard |
| O10 | README, limitations, prior art, demo script | Step 10 (docs only) |

### 1.3 Non-goals (from brief §2, plus three of mine)
- No novelty claim for "an LLM narrates SHAP and a verifier checks it". That is prior art (brief §4).
- No SHAP vs LIME comparison, no deep models, no leaderboard AUC chasing.
- **At most 2 LLMs in total.** The writers, any LLM judge and any LLM rewriter of injected errors all count towards this limit. The brief §3 "small NLI fact-checker" (MiniCheck) is a classifier and is not counted, and Vishnu confirms this in DEC-09.
- At most one Indian language, and only after English is done.
- *Added:* no fairness-metric suite beyond the proxy audit. O3 asks only for the audit.
- *Added:* no ORM, no message queue, no async job system. The service is synchronous and the database is a single SQLite file.
- *Added:* no OAuth or RBAC. D-001 records that as the production path only.

### 1.4 Headline claim: measured, not assumed
> "Most wrong rejection reasons come from an unstable model, not from the LLM — so I built guardrails for both."

The pre-registered test is written **before** any data is seen, so the result cannot be tuned to fit the story.

**Primary setting (fixed in advance):** τ = 0.8, ε = 0.005, DEC-06 = B, k = 3, `eval.default_writer` (set by DEC-15 before Step 5), and the writer settings `max_tokens = 1,200`, `reasoning_effort = low` (CR-02, chosen for quota before any letter existed).

**U (model-side).** U is the share of rejected test applicants for whom **at least one** of the reference model's positive top-3 families is unstable, i.e. P[i,f] < τ. It is the rate at which a naive, ungated system would put into a letter a reason that an equally good retrained model would not have given.
- **Why "any of top-3" and not only #1:** L counts a letter as wrong if it has *any* misstatement. U must use the same letter-level unit.
- U1 (only the #1 family) is reported as secondary. It is not used for the verdict.

**L (LLM-side).** L is the share of natural (non-injected) letters from the **default writer** that misstate the supplied reasons.
- **L_human:** the human-consensus error rate on the **75** natural letters in the human set. All 75 come from the default writer.
- **L_verifier_adj:** the verifier failure rate on all natural default-writer letters, multiplied by the verifier precision measured by adjudication (§7.1). It is supporting evidence only.
- The second writer is reported from its own adjudicated `L_verifier_adj`. It does not enter the verdict.

**Uncertainty.**
- **U_ci:** a 95% percentile bootstrap over **Rashomon members**. Resample M models with replacement, recompute P and U, and repeat 1,000 times. The dominant noise in U is the finite model sample, not the applicant sample, which is why this replaces a Wilson interval over applicants.
- **L_human_ci:** a 95% Wilson interval with n = 75.

**Decision rule.**
- **Supported:** at the primary setting, the lower bound of U_ci is above the upper bound of L_human_ci.
- **Not supported:** the upper bound of U_ci is below the lower bound of L_human_ci.
- **Inconclusive:** anything else. This includes the case where the intervals overlap.

**Robustness.**
- The verdict is also computed at every τ in the sweep {0.5, …, 1.0} and every ε in {0.002, 0.005, 0.01}.
- If the verdict changes anywhere in that grid, the README says **"sensitive to settings"**, and shows the grid.

**Caveat that always goes in the README.** "Unstable" means an equally good model would rank the reason differently. It does not mean the reason is false. The two error kinds are different in nature. The comparison is about *rates of customer-facing reason changes*, not about the same kind of error.

---

## 2. System diagram

```
                       (offline, Colab/Kaggle)                                  (online, Docker)
 Kaggle CSVs ──► C1 load ──► C2 features ──► C3 train ──► reference model ─┐
                                   │                 └──► C8 Rashomon set ──┤ artefacts/ (versioned, manifest.json)
                                   └─► protected.parquet ─► C7 proxy audit  │
                                                                            ▼
 POST /v1/letters ─► C21 auth (X-API-Key) ─► C19 API
   {applicant_id | application}                  │
                                                ▼
                              [1] SCORE  C3/C4: PD = ref_model(x); reject if PD ≥ threshold
                                                │ (approved → 200, decision="approve", no letter)
                                                ▼
                              [2] REASON ENGINE  C6: pred_contribs (TreeSHAP) for ref + all Rashomon models
                                                     group features → families (C5 taxonomy.yaml)
                                                     keep positive (risk-increasing) families
                                                C9/C10: STABILITY GATE (τ, top-3)
                                                     specific │ coarse │ generic
                                                     → reasons.json (+ provenance, SHAP hash)
                                                │
                                                ▼
                              [3] WRITER  C11: WriterInput (letter-safe subset of reasons.json)
                                          C13: LLM (temp low, JSON schema) ── timeout / bad JSON ──┐
                                                │                                                │
                                                ▼                                                │
                              [4] VERIFIER C14: 8 rule checks  ─┐                                │
                                           C15: model check    ─┴► Verdict(pass/fail, failed)    │
                                                │ pass                     │ fail                 │
                                                ▼                          ▼                      ▼
                                           LLM letter            C12 TEMPLATE LETTER (deterministic floor)
                                                └───────────────┬──────────┘
                                                                ▼
                              [5] AUDIT LOG  C20: SQLite append-only row (model/taxonomy versions, SHAP hash,
                                                  reasons.json, writer, verdict, path, latency, tokens, ₹, key id)
                                                                │
                                   ┌────────────────────────────┴───────────────────┐
                                   ▼                                                ▼
                    200 {letter_id, decision, final_letter,           GET /v1/letters/{id}/audit (X-API-Key)
                         path_used, verdict}                          C23 Streamlit dashboard (password, read-only)
```

---

## 3. Components

The repo layout follows brief §6. I add four small modules, each with a reason:
- `verireason/config.py`: one place to load YAML and env overrides. "No magic numbers" needs a loader.
- `verireason/artifacts.py`: hashing and manifests. "Every letter traced to model version" needs hashes.
- `verireason/reasons/engine.py`: one function that runs score → SHAP → gate → reasons.json. The service and the batch runs share it, so the two paths cannot drift apart.
- `verireason/eval/`: evaluation code. Brief §6 says notebooks are thin, so the evaluation logic must live in the package.

Shared types live in `verireason/service/schemas.py` (Pydantic v2). Offline code imports them too, so there is one schema definition.

### C1. Data loading — `verireason/data/load.py`, `verireason/data/download.py` · traces to O1
- **Purpose:** download the raw CSVs, convert them once to typed Parquet, and load them memory-efficiently.
- **Inputs and outputs:** the Kaggle CSVs come in. `data/interim/<table>.parquet` goes out. Dtypes are in `DATA_PLAN.md` §4.
- **Key functions:**
  - `download(cfg) -> None` uses `kaggle competitions download -c home-credit-default-risk -f <file>`, one call per needed file;
  - `csv_to_parquet(name: str, cfg) -> Path`;
  - `load_table(name: str, columns: list[str] | None, cfg) -> pd.DataFrame`.
- **Algorithm:**
  ```
  for file in cfg.data.files:                       # 5 files, not all 10
      if not raw/file exists: kaggle download -f file; unzip
      write sha256 → data/raw/MANIFEST.json
  for table: read CSV with usecols + dtype map (float32/int32/category) → parquet (pyarrow)
  ```
- **Failure handling:**
  - HTTP 403 means the competition rules were not accepted on kaggle.com. We print a clear message telling Vishnu to accept them. The 403-means-rules cause is community-reported ([Kaggle CLI](https://github.com/Kaggle/kaggle-cli), [fast.ai forum](https://forums.fast.ai/t/can-someone-help-me-solve-this-problem-403-forbidden/59006)).
  - HTTP 401 means a bad token.
  - A checksum mismatch on re-run raises an error.
  - We log peak RSS after each conversion.
- **Tests:** a tiny CSV fixture is converted, and we assert the dtypes, row count and round-trip equality. Download is not unit-tested, because it needs the network and credentials. A manual check is recorded in the step report.

### C2. Feature engineering — `verireason/data/features.py` · traces to O1, O3
- **Purpose:** build one model table, one row per `SK_ID_CURR`.
  - Protected attributes are **excluded** (DEC-04 = A, decided). They are written to a separate `protected.parquet` that the model and the service never read.
  - Adds about 14 aggregates from `bureau`, `previous_application` and `installments_payments` (DEC-02 = A, decided).
- **Outputs:**
  - `data/processed/features.parquet`, columns `[SK_ID_CURR, TARGET, <feature columns>]`;
  - `data/processed/feature_schema.json`, which lists `[{name, dtype, family_hint}]` and a `feature_schema_version`;
  - `data/interim/protected.parquet`, columns `[SK_ID_CURR, CODE_GENDER, DAYS_BIRTH, NAME_FAMILY_STATUS, CNT_CHILDREN, CNT_FAM_MEMBERS]`.
- **Key functions:**
  - `build_application_features(app) -> DataFrame`;
  - `aggregate_bureau(bureau) -> DataFrame`;
  - `aggregate_previous(prev) -> DataFrame`;
  - `aggregate_installments(inst) -> DataFrame`;
  - `build_feature_table(cfg) -> DataFrame`;
  - `apply_schema(df, schema) -> DataFrame`. It casts columns to the training dtypes and **training category lists**; an unseen category becomes NaN and is counted. Batch training, batch scoring and the service all call this one function, so there is a single code path (R1-08).
- **Algorithm:**
  ```
  app = load application_train
  protected = app[PROTECTED_COLS]; app = app.drop(PROTECTED_COLS + DROP_COLS)
  app.DAYS_EMPLOYED: 365243 → NaN, add flag DAYS_EMPLOYED_ANOM
  ratios: CREDIT_INCOME = AMT_CREDIT/AMT_INCOME_TOTAL, ANNUITY_INCOME, CREDIT_GOODS, CREDIT_TERM = AMT_ANNUITY/AMT_CREDIT
          (no ratio uses DAYS_BIRTH — that would re-introduce age)
  object columns → pandas 'category' (XGBoost native categorical; one SHAP value per original column)
  left-join the three aggregate frames on SK_ID_CURR (missing history → NaN, which XGBoost handles natively)
  ```
- **Failure handling:**
  - Division by zero gives NaN, never inf.
  - An unexpected new category at serving time is set to NaN with a logged warning.
  - If a protected column is present in the output, an `AssertionError` is raised.
- **Tests:**
  - protected columns are absent;
  - the anomaly is mapped to NaN and the flag is set;
  - each aggregate gives a hand-computed answer on a 3-applicant mini table;
  - the join preserves the row count.

### C3. Trainer — `verireason/model/train.py` · traces to O1
- **Purpose:** train the reference XGBoost model with a small, bounded tuning grid.
- **Outputs:**
  - `artifacts/models/ref/<tag>/model.ubj`;
  - `manifest.json`, with `{params, best_iteration, val_auc, test_auc, train_seconds, peak_rss_mb, git_sha, config_sha256, feature_schema_version}`.
- **Key functions:**
  - `train_xgb(X_tr, y_tr, X_va, y_va, params: dict, seed: int) -> xgb.Booster`;
  - `tune(cfg) -> dict`, which returns the best params by validation AUC;
  - `evaluate_auc(booster, X, y) -> float`.
- **Algorithm:** described in §4.3.
- **Failure handling:**
  - Out of memory on Colab: see §11 R1. The mitigations are float32 and the `hist` method.
  - If early stopping never triggers, we cap `n_estimators` and log it.
- **Tests:** on synthetic data, AUC is above 0.7 and training is deterministic (same seed gives identical predictions).

### C4. Approval policy — `verireason/model/policy.py` · traces to O1
- **Purpose:** turn PD into approve or reject.
- **Policy (DEC-03 = A, decided):** reject the riskiest `q = 20%`; 10% as a one-line sensitivity.
- **Key functions:**
  - `fit_threshold(pd_valid: np.ndarray, reject_share: float) -> float` returns the `(1−q)` quantile of validation PD;
  - `decide(pd: np.ndarray, threshold: float) -> np.ndarray[bool]`;
  - `policy_report(y, pd, threshold) -> dict`, with `{auc, approval_rate, default_rate_approved, default_rate_rejected, n}`.
- The threshold is fixed on **validation** and applied unchanged to test. This is why the test approval rate is close to, but not exactly, 1−q.
- **Tests:**
  - the threshold hits the quantile on a synthetic array;
  - ties at the threshold count as reject (PD ≥ threshold);
  - the report numbers are checked against hand values.

### C5. Reason taxonomy — `configs/taxonomy.yaml`, `verireason/reasons/taxonomy.py` · traces to O2, O3
- **Purpose:** map every column to exactly one reason family, and say what may be said about each family.
- **YAML schema** (validated by Pydantic on load):
  ```yaml
  version: "tax-1.0"
  coarse_groups:                       # used when a specific family is unstable (§5.4)
    - id: credit_history     label_en: "your credit history"        aliases: ["credit history"]
    - id: affordability      label_en: "your ability to afford the loan repayments"  aliases: ["afford", "affordability"]
    - id: application_profile label_en: "details in your application" aliases: ["application details", "details in your application"]
  generic:
    label_en: "the overall assessment of your credit application"
    aliases: ["overall assessment"]
  dropped_columns: ["SK_ID_CURR", "TARGET", "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START"]  # documented, never features
  families:
    - id: repayment_history            # str, snake_case, unique
      label_en: "your record of repaying past loans on time"
      coarse_group: credit_history     # must reference coarse_groups.id; null for opaque families (they skip coarse)
      features: ["INST_LATE_SHARE", "INST_MAX_DAYS_LATE", "INST_UNDERPAID_SHARE", "INST_COUNT", "BUREAU_MAX_OVERDUE_DAYS"]  # exact names or ^regex$; applicant's OWN record only
      sayable: true                    # false → no tips, label is already generic
      protected: false                 # true → family may never be stated; its features must not be model inputs
      allowed_tips: ["Paying every instalment on or before its due date improves your repayment record."]
      aliases: ["repayment", "repaid", "late payment", "missed payment", "on time"]   # verifier vocabulary; unique across families
  ```
- **Families (13), each with a one-line rationale.** The final membership is fixed in Step 2 against `HomeCredit_columns_description.csv`.

  | id | coarse_group | sayable | protected | example members |
  |---|---|---|---|---|
  | repayment_history | credit_history | yes | no | installment lateness, bureau overdue days |
  | existing_debt | credit_history | yes | no | bureau active debt, debt/credit ratio, overdue amount |
  | recent_credit_applications | credit_history | yes | no | `AMT_REQ_CREDIT_BUREAU_*`, bureau and previous applications in the last 365 days |
  | prior_refusals | credit_history | yes | no | previous refused count and share |
  | loan_vs_income | affordability | yes | no | CREDIT_INCOME, ANNUITY_INCOME, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE` |
  | income_level | affordability | yes | no | `AMT_INCOME_TOTAL`, `NAME_INCOME_TYPE` |
  | employment_stability | affordability | yes | no | `DAYS_EMPLOYED`, anomaly flag, `OCCUPATION_TYPE`, `ORGANIZATION_TYPE` |
  | assets | affordability | yes | no | `FLAG_OWN_CAR`, `OWN_CAR_AGE`, `FLAG_OWN_REALTY` |
  | documents_verification | application_profile | yes | no | `FLAG_DOCUMENT_*`, `DAYS_ID_PUBLISH`, contact flags |
  | housing_residence | application_profile | yes (`REGION_RATING_CLIENT*` are in `other`, per DEC-14 = B) | no | `NAME_HOUSING_TYPE`, building `*_AVG/_MODE/_MEDI`, `REGION_POPULATION_RELATIVE`, address mismatch flags |
  | credit_bureau_score | **null (opaque, skips coarse)** | **no (opaque)** | no | `EXT_SOURCE_1/2/3` |
  | other | **null (opaque, skips coarse)** | **no** | no | `NAME_CONTRACT_TYPE`, `NAME_TYPE_SUITE`, **`DEF_*_SOCIAL_CIRCLE`, `OBS_*_SOCIAL_CIRCLE`**, remaining columns |

  **R1-01 fix.** The `*_SOCIAL_CIRCLE` columns count defaults among *other people* in the client's social surroundings. Stating them as "your repayment record" would be false, and stating them at all would be guilt by association, so they live in the unsayable `other` family.
  | personal_demographics | n/a | no | **yes** | `CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS` |

- **Key functions:**
  - `load_taxonomy(path) -> Taxonomy`;
  - `map_features(feature_names: list[str], tax: Taxonomy) -> dict[str, str]`, which raises if a feature matches 0 or ≥2 families;
  - `family_index(tax) -> list[str]`, the fixed column order for family matrices.
- **Failure handling:** all problems are caught at load time, never at request time.
  - an unmapped or double-mapped feature raises `TaxonomyError`;
  - an alias reused across families raises;
  - a protected family with a model feature raises.
- **Tests:**
  - every model feature maps to exactly one family;
  - every `application_train` column is exactly one of: a model feature, a member of the protected family, or listed in `dropped_columns`, so that nothing is silently ignored;
  - aliases are unique across families, coarse groups and generic;
  - `sayable: false` families have empty `allowed_tips` and `coarse_group: null`;
  - no `*_SOCIAL_CIRCLE` column is in a sayable family;
  - the protected family has no model features.
- **Human sign-off (Step 2):** Vishnu confirms in writing, and it is recorded in the step report, that:
  - (a) every family's `sayable` flag is right;
  - (b) every coarse-group label is a **true description of every member family**;
  - (c) `REGION_RATING_CLIENT*` are mapped to `other` (unsayable), and the proxy audit reports their association with the protected attributes (DEC-14 = B, decided 2026-12-02).

### C6. SHAP grouping — `verireason/reasons/shap_groups.py` · traces to O2
- **Purpose:** compute per-applicant TreeSHAP and sum it into families.
- **Choice:** use XGBoost's native `Booster.predict(DMatrix, pred_contribs=True)`, not the `shap` package.
  - It is exact TreeSHAP. XGBoost 3.3 uses a "QuadratureTreeSHAP" implementation for exact TreeSHAP attributions ([XGBoost 3.3.0 notes](https://xgboost.readthedocs.io/en/stable/changes/v3.3.0.html)).
  - It supports native categorical features; the official demo checks that the contributions sum to the margin ([XGBoost categorical demo](https://xgboost.readthedocs.io/en/stable/python/examples/categorical.html)).
  - It removes one dependency and any version-compatibility risk between `shap` and XGBoost 3.x.
  - **Which variant:** this is **path-dependent (tree-path) TreeSHAP**. It needs no background dataset, and its expectations come from the training cover stored in the trees. It is the same quantity as `shap.TreeExplainer(model)` with no `data` argument (`feature_perturbation="tree_path_dependent"`), and it is not the interventional variant. An optional one-off Colab cross-check against `shap.TreeExplainer` on 100 rows runs in Task 3.1. `shap` is installed ad hoc for that check only and is not a project dependency.
  - Interview line: "same algorithm (Lundberg's TreeSHAP), computed by the library that owns the trees."
- **Outputs:**
  - `contribs: float32[n, p+1]`, where the last column is the bias;
  - `F: float32[n, K]` family SHAP, with K = number of non-protected families;
  - `bias: float32[n]`.
- **Key functions:**
  - `feature_contribs(booster, X: pd.DataFrame) -> np.ndarray`;
  - `group_to_families(contribs, feature_names, tax) -> tuple[np.ndarray, np.ndarray]`;
  - `additivity_error(F, bias, margin) -> np.ndarray`.
- **Algorithm:**
  ```
  C = booster.predict(DMatrix(X, enable_categorical=True), pred_contribs=True)   # log-odds units
  M = 0/1 matrix [p, K] from map_features            # each row has exactly one 1
  F = C[:, :p] @ M ; bias = C[:, p]
  assert max |F.sum(1) + bias − booster.predict(..., output_margin=True)| ≤ cfg.shap.additivity_tol (1e-3)
  ```
  Contributions are in **log-odds** (margin) space. Ranking by margin contributions is the standard choice, because the logistic link is monotone but not additive in probability space.
- **Failure handling:** if the additivity check fails, a `ShapAdditivityError` is raised and the batch stops. In the service, the request falls back to a generic-reason template, `fallback_reason="shap_error"`, and the failure is logged.
- **Tests:**
  - additivity holds on a synthetic model with categorical and missing values;
  - grouping is checked against a hand-computed 3-feature/2-family example;
  - the family matrix column order equals `family_index`.

### C7. Lawful-reason audits — `verireason/reasons/audit.py` · traces to O3
- **Purpose:** this component has two parts.
  - **Proxy audit:** which remaining features carry information about the protected attributes.
  - **Unsayable audit:** how often the honest top reason is opaque. This needs SHAP, so it runs in Step 3, not Step 2 as the brief has it. The change is noted in BUILD_PLAN.
- **Key functions:**
  - `proxy_audit(features, protected, cfg) -> pd.DataFrame`. Columns: `feature, family, protected_attr, metric, value, flagged`.
  - `recoverability(features, target: pd.Series, cfg) -> dict`. A small XGBoost predicts each protected attribute from the model features. We report validation AUC (binary or one-vs-rest, macro) or R², per protected attribute.
  - `unsayable_audit(F_ref_rejected, tax) -> dict`. It reports `{pct_top1_opaque, pct_any_top3_opaque, pct_top1_other}`.
- **Algorithm (R1-07).** Every (feature, protected attribute) pair is scored with one association measure in [0, 1], chosen by the two types:

  | feature type × protected type | measure |
  |---|---|
  | numeric × numeric (e.g. `DAYS_EMPLOYED` × `DAYS_BIRTH`) | \|Spearman ρ\| |
  | categorical × numeric (e.g. `NAME_INCOME_TYPE` × `DAYS_BIRTH`) | correlation ratio η |
  | numeric × categorical (e.g. `AMT_INCOME_TOTAL` × `CODE_GENDER`) | correlation ratio η |
  | categorical × categorical (e.g. `OCCUPATION_TYPE` × `CODE_GENDER`) | Cramér's V (bias-uncorrected, from the `scipy.stats.chi2_contingency` χ²) |

  - η is computed as √(between-group variance ÷ total variance) with a pandas groupby: about 5 lines and no new dependency.
  - NaN is treated as its own category for categorical columns. For numeric columns, rows with NaN in either column are dropped pairwise.
  - All pairs run on a 50k-row stratified sample (configured) to bound runtime.
  - **Flag rule:** `value ≥ cfg.audit.assoc_flag` (0.3). This is an absolute strength, so a pair is flagged only if the association is strong. A top-10 rank is kept as a display column only.
  - Recoverability is a fact we report, not a gate.
- **Handling (DEC-04 = A, decided):** flagged proxies are **reported, not auto-dropped**. The README states which families contain strong proxies.
- **Tests:**
  - a planted numeric proxy (a noisy copy of age) is flagged;
  - a planted **categorical** proxy (a category that equals gender 90% of the time) is flagged;
  - an independent noise feature is not;
  - η and V are checked against hand-computed values on a 6-row table;
  - the unsayable percentages are checked on a hand-made F.

### C8. Rashomon set — `verireason/model/rashomon.py` · traces to O4
Covered in full in §4.5.
- **Key functions:**
  - `sample_perturbations(n: int, cfg) -> list[dict]`;
  - `train_candidates(cfg, resume: bool = True) -> pd.DataFrame`;
  - `select_rashomon(candidates: pd.DataFrame, eps: float) -> list[str]`.
- **Outputs:**
  - `artifacts/rashomon/<tag>/model_###.ubj`;
  - `candidates.csv`, with `model_id, seed, subsample, colsample_bytree, best_iteration, val_auc, test_auc, threshold, fit_seconds`;
  - `set.json`, with `{eps, best_val_auc, members: [...], n_excluded_by_eps, ref_in_set: bool}`.
- **Failure handling:**
  - Training is resumable, so a Colab disconnect loses at most one model.
  - If fewer than 30 candidates are within ε, train more candidates up to `cfg.rashomon.max_candidates` (60) and report the count.
  - If the reference is not in the set, stop and raise a change request.
- **Tests:**
  - perturbation sampling is deterministic given the seed;
  - selection respects ε;
  - resume skips existing files.
  - All three run on a 2,000-row synthetic set.

### C9. Stability metrics — `verireason/reasons/stability.py` · traces to O4
- **Inputs:**
  - `F_all: float32[M, n, K]`, family SHAP from every Rashomon model on the reference-rejected test applicants;
  - `ref_idx`;
  - `k = 3`.
- **Key functions:**
  - `topk_positive(F: np.ndarray, k: int) -> np.ndarray[bool]`, shape `[..., K]`. It marks the top-k families **with positive SHAP**; fewer than k is allowed.
  - `inclusion_prob(F_all, k) -> np.ndarray`, shape `[n, K]`: `P[i,f]` is the fraction of models where f is in i's top-k.
  - `top1_agreement(F_all, ref_idx) -> np.ndarray`, shape `[n]`.
  - `mean_topk_jaccard(F_all, ref_idx, k) -> np.ndarray`, shape `[n]`: the Jaccard of each model's top-k against the reference, averaged over models other than the reference.
  - `multiplicity(pd_all, thresholds, ref_rejected_mask) -> dict`. It reports `{pct_rejected_by_each_model: [...], pct_rejected_by_all, pct_approved_by_any}`.
  - `family_instability(P, ref_topk) -> pd.DataFrame`. For each family, it reports the mean `P[i,f]` over the applicants where f is in the reference top-k, plus a count.
  - `bootstrap_members(F_all, ref_idx, stat_fn, n_boot: int, seed: int) -> tuple[float, float]`. It resamples the M models with replacement and recomputes `stat_fn` (U, U1, etc.), returning the 95% percentile CI. This is the U_ci used in §1.4 (R1-02).
- **Tests:** hand-made 3-model × 2-applicant × 4-family arrays with known answers for each function, including ties. Ties are broken by family index order, which is deterministic and documented.

### C10. Stability gate — `verireason/reasons/gate.py` · traces to O4
Covered in full in §5.
- **Key function:** `apply_gate(ref_F_row, P_row, group_P_row, tax, tau, k) -> list[StatedReason]`.
- **Tests:**
  - specific when P ≥ τ;
  - coarse when the family fails but its group passes;
  - generic when nothing passes;
  - two families falling to the same coarse group are deduplicated;
  - opaque families keep their generic family label when stable;
  - **an unstable opaque family goes to generic, never to coarse** (R1-01);
  - the boundary P == τ counts as stable.

### C11. reasons.json and WriterInput — `verireason/service/schemas.py`, `verireason/reasons/engine.py` · traces to O2, O4, O5, O8
`reasons.json` is the internal, auditable object. **WriterInput** is the letter-safe subset that the LLM sees. It has no PD, no SHAP values and no raw feature values. Fewer numbers in the prompt means fewer numbers that can leak into the letter.

```python
class StatedReason(BaseModel):
    reason_id: str                        # family id, coarse group id, or "generic"
    level: Literal["specific", "coarse", "generic"]
    source_family: str                    # family the reference model ranked (for audit)
    ref_rank: int                         # 1..k in reference model's positive ranking
    family_shap: float                    # log-odds contribution, reference model
    stability: float | None               # P[i, source_family] in [0,1]; None only before the gate exists (Task 3.3)
    group_stability: float | None         # P of coarse group (if level == coarse)
    label_en: str                         # wording allowed in the letter
    allowed_tips: list[str]               # only when level == "specific" and family sayable
    aliases: list[str]                    # words the verifier accepts for this reason

class Provenance(BaseModel):
    model_version: str                    # e.g. "ref-v1-<git7>"
    model_sha256: str
    rashomon_set_version: str
    n_models: int
    tau: float
    top_k: int
    taxonomy_version: str
    taxonomy_sha256: str
    feature_schema_version: str
    shap_sha256: str                      # sha256 of np.round(contribs_row, 6).astype(float32).tobytes()
    engine_version: str                   # verireason.__version__
    created_at: str                       # ISO-8601 UTC

class Reasons(BaseModel):                 # == reasons.json
    schema_version: Literal["1.0"]
    request_ref: str                      # applicant_id if given, else caller ref / generated uuid. Local only; never sent to a provider [CR-02]
    applicant_id: str | None
    decision: Literal["reject"]
    pd: float
    threshold: float
    stated: list[StatedReason]            # ordered; len 1..k; at least one (generic if needed)
    dropped_unstable: list[str]           # family ids that failed the gate (audit only, never in letter)
    letter_numbers_allowed: list[str]     # e.g. application reference, grievance response days
    provenance: Provenance

class WriterInput(BaseModel):             # what the writer sees
    application_ref: str                  # the stored synthetic letter_ref, never request_ref [CR-02]
    reasons: list[dict]                   # [{reason_id, level, label, allowed_tips}] in order
    numbers_allowed: list[str]
    lender_name: str                      # placeholder "Example Finance Ltd" (configs)
    grievance_contact: str                # placeholder from configs
    language: Literal["en"]               # widened only if DEC-11 = A/B, in Task 5.6 (R1-13)
```
- **Key function:** `build_reasons(request_ref: str, applicant_id: str | None, x: pd.DataFrame, models: ModelBundle, tax: Taxonomy, cfg) -> Reasons | None`. `x` has already passed through `apply_schema`. It returns `None` if the applicant is approved.
- `to_writer_input(r: Reasons, cfg, letter_ref: str) -> WriterInput` converts the internal object to the letter-safe one. It sets `application_ref = letter_ref` and replaces `request_ref` in `numbers_allowed` with `letter_ref` [CR-02].
- `new_letter_ref() -> str` returns `str(secrets.randbelow(9 * 10**9) + 10**9)`: 10 random digits (about 33 bits), from `secrets` because the seeds are public. Digits only, so R5 treats it as before; it cannot equal a 6-digit `SK_ID_CURR` [CR-02].
- **Stored-ref rule [CR-02]:** every consumer of a letter builds `w = to_writer_input(r, cfg, letter_ref)` with **the stored `letter_ref`** for that applicant (batch: `artifacts/letters/letter_refs.parquet`; service: the audit row). `new_letter_ref()` is called in exactly two places: `make_letter_refs` (batch) and the service request handler. A fresh ref anywhere else makes R5 fail every LLM letter.
  - `letter_refs.parquet` (`applicant_id, letter_ref`) is written with exclusive create (`"xb"`; on `FileExistsError` the existing file is read), extended append-only for missing applicant ids, never rebuilt. Refs are drawn until unique. `generate_batch` refuses a cached row whose `letter_ref` differs from the table.
  - Collision risk without the guard, P ≈ n² ÷ (2 × 9×10⁹): about 5.6×10⁻⁵ at 1,000 refs, about 0.47% at 9,226 (arithmetic). The service regenerates once on an `IntegrityError` for `letter_ref`.
  - A runtime guard just before each writer call raises (not `assert`) if `w.application_ref == r.request_ref` or `r.request_ref in w.numbers_allowed`.
- **Tests:**
  - JSON round-trip;
  - `WriterInput` contains no float field;
  - the serialised `WriterInput` contains neither `request_ref` nor `applicant_id` (non-digit test ids such as `"app-7"`, so random digits cannot match by chance) [CR-02];
  - an approved applicant returns `None`;
  - the provenance hashes are stable across two calls.

### C12. Template letter — `verireason/writer/template.py`, `configs/letter_template.yaml` · traces to O5, O6
- **Purpose:** the deterministic floor. It is both the fallback and the baseline.
- **Output:** `Letter`, the same schema as the LLM output.
  ```python
  class Letter(BaseModel):
      letter_text: str
      families_cited: list[str]           # reason_ids the letter claims to cite
      language: Literal["en"]             # see R1-13
  ```
- **Algorithm:**
  - fill a fixed template: greeting, decision sentence, one sentence per stated reason using `label_en`, `allowed_tips` copied verbatim, and the grievance and contact sentence;
  - `families_cited = [r.reason_id for r in reasons]`.
- **Invariant test:** the template letter passes all 8 rule checks, for every rejected test applicant (batch run in Step 6). If it doesn't, either the rule or the template is wrong.
- **Failure:** none expected. It is pure string formatting.

### C13. LLM writer — `verireason/writer/prompts.py`, `verireason/writer/llm_client.py`, `verireason/writer/batch.py` · traces to O5
- **Client:** we use one client, the `openai` Python SDK, pointed at an OpenAI-compatible endpoint. Gemini serves one at `https://generativelanguage.googleapis.com/v1beta/openai/` ([Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai)). **Groq** (DEC-08 = B) serves an OpenAI-compatible endpoint at `https://api.groq.com/openai/v1` ([Groq OpenAI compatibility](https://console.groq.com/docs/openai)). Support for `response_format` JSON schema per model is UNVERIFIED. If it is unsupported, we fall back to `json_object` plus Pydantic validation, which the client already does. The first real call in Task 0.5 confirms the endpoint. So two writers need one code path, and only `base_url`, `model`, the key env var (`GEMINI_API_KEY`, `GROQ_API_KEY`) and the throttle limits differ in `configs/default.yaml`. Both writers are remote APIs, so there is no Ollama and no Colab GPU writer.
- **Prompt contract:** described in §6.1.
- **Key functions:**
  - `build_messages(w: WriterInput) -> list[dict]`;
  - `PROMPT_VERSION: str`;
  - `LLMClient(provider: ProviderCfg).generate(messages) -> LLMResult`, where `LLMResult = {raw_text, letter: Letter | None, tokens_in, tokens_out, latency_ms, error: str | None}`. `ProviderCfg` holds `base_url, key_env, model, max_tokens, reasoning_effort, rpm, rpd, tpm, tpd`. `LLMResult` gains `tokens_estimated: bool` [CR-02];
  - `generate_batch(reasons_path, writer: str, n: int, cfg) -> Path`.
- **Failure handling:**
  - **HTTP 429:** exponential backoff (1, 2, 4, 8 s, capped at `cfg.writer.max_retries`), plus a client-side throttle at `cfg.writer.<provider>.rpm` and `.tpm`. Groq can bind on tokens per minute or per day before requests.
  - **Bad JSON or schema mismatch:** one retry with the same prompt, then `error="malformed_output"`.
  - **Timeout** (`cfg.writer.timeout_s`): `error="timeout"`.
  - In the service, any error goes to the template, with `fallback_reason` set to the error.
  - Batches are cached in JSONL keyed by `(applicant_id, writer, PROMPT_VERSION)`, so reruns resume. Each row stores `gen_settings` and `letter_ref`; a cache with different `gen_settings`, or a row whose `letter_ref` differs from `letter_refs.parquet`, is refused [CR-02].
- **Tests:**
  - a fake client covers the 429 retry path, the malformed-JSON-then-template path, and the timeout path;
  - `build_messages` is snapshot-tested.
  - No network calls run in CI.

### C14. Rule checks — `verireason/verifier/rules.py`, `verireason/verifier/text.py`, `configs/protected_terms.yaml` · traces to O3, O6
- Eight pure functions with the signature `(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult`.
- Exact definitions are in §6.2.
```python
class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str          # human-readable evidence, e.g. the offending span
```
- **Tests:** each rule gets at least one passing and one failing example, plus these edge cases:
  - word boundaries, e.g. "mortgage" vs "age";
  - "₹1,00,000" parsing;
  - "one of the main factors" and "three main factors" pass R5;
  - "your credit history shows late payments" passes R2 next to a stated specific `repayment_history`;
  - an omitted second reason fails R1;
  - R5 on a cached LLM letter verified with the `w` built from its own stored `letter_ref`: it passes on the ref [CR-02].

### C15. Model check — `verireason/verifier/model_check.py` · traces to O6
- **DECIDED (DEC-09 = C, 2026-12-02): offline evaluation only.** MiniCheck-Flan-T5-Large runs in Steps 6–7 on Colab or locally, through the `nli` extra. It is **never imported by the service**, and a test checks that `verireason.service` does not import `model_check`. **The live service's online guarantee is rules only**, and the README says so.
  - It is MIT-licensed.
  - It takes a (document, sentence) pair and returns a supported/unsupported label and a probability ([model card](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large), [paper arXiv 2404.10774](https://arxiv.org/abs/2404.10774)).
- **Output:**
  ```python
  class ModelCheckResult(BaseModel):
      checker: str                         # e.g. "minicheck-flan-t5-large"
      passed: bool
      min_support_prob: float
      unsupported_sentences: list[str]
      latency_ms: float
  ```
- **Algorithm:** described in §6.3.
- **Failure handling (offline only):** if the checker can't load or errors on a letter, the evaluation run **stops**. An evaluation with silently skipped checks would understate recall. In the service the question does not arise, because `model_check_skipped` is always true and recorded as such.
- **Tests:**
  - a fake scorer drives pass and fail;
  - one integration test marked `@pytest.mark.nli` (skipped in CI) checks that a clearly unsupported sentence is flagged.

### C16. Verify-and-fallback pipeline — `verireason/verifier/verify.py`, `verireason/writer/pipeline.py` · traces to O5, O6
```python
class Verdict(BaseModel):
    passed: bool
    failed_checks: list[str]             # rule names + "model_check" if it failed
    checks: list[CheckResult]
    model_check: ModelCheckResult | None
    model_check_skipped: bool
    verifier_version: str

def verify(letter: Letter, w: WriterInput, cfg) -> Verdict
def produce_letter(r: Reasons, mode: Literal["llm","template"], cfg) -> LetterOutcome
# LetterOutcome = {final_letter: Letter, path_used: "llm"|"template", fallback_reason: str|None,
#                  llm_output: LLMResult|None, verdict: Verdict|None, timings_ms: dict}
```
```
if mode == "template": return template(w)
res = llm.generate(build_messages(w))
if res.error: return template(w), fallback_reason=res.error
v = verify(res.letter, w)          # service: rules only (DEC-09 = C)
if v.passed: return res.letter, path="llm"
return template(w), fallback_reason="verifier_fail", verdict=v
```
- **Service:** `cfg.verifier.model_check.in_service = false` is fixed by DEC-09. The service verdict is rules-only, and `model_check_skipped = true`.
- **Evaluation (§7):** `verify(..., force_all=True)` runs rules and MiniCheck on every letter, so that each can be measured alone and in combination. "Combined" recall describes an offline configuration, **not** the deployed service. The deployed service's recall is the "rules alone" column.
- **Tests:** a failing rule routes to template; an LLM error routes to template; a pass keeps the LLM letter. All use a fake LLM.

### C17. Error injection — `verireason/verifier/inject.py`, `configs/injection_dev.yaml` · traces to O6, O7
Covered in full in §6.4.
- **Key functions:**
  - `inject(letter: Letter, w: WriterInput, error_type: str, rng) -> InjectedLetter | None`;
  - `build_injected_set(clean_letters, cfg) -> pd.DataFrame`.
```python
class InjectedLetter(BaseModel):
    source_letter_id: str
    error_type: Literal["sign_flip","omitted_top_reason","omitted_secondary_reason","invented_reason",
                        "protected_mention","wrong_number","disallowed_advice","hedging","causal_overclaim"]
    split: Literal["dev","test"]          # dev = templates used while building rules; test = held-out
    expected_checks: list[str]            # from the §6.4 table, for "caught by an expected check"
    letter: Letter                        # corrupted letter (families_cited left unchanged = realistic)
    span: str                             # inserted/changed text, for audit
```
- **Tests:**
  - for each type, the injected text differs from the source and the expected span is present;
  - for `omitted_top_reason` and `omitted_secondary_reason`, no alias of the removed reason remains;
  - `omitted_secondary_reason` returns None for letters with only one stated reason.

### C18. Human evaluation — `verireason/eval/human_eval.py`, `docs/human_eval_guidelines.md` · traces to O7
Covered in full in §7.3.
- **Key functions:**
  - `build_pack(natural, injected, cfg) -> (blinded_csv, key_csv)`;
  - `cohen_kappa(a, b) -> float`, which wraps `sklearn.metrics.cohen_kappa_score`;
  - `verifier_vs_humans(consensus, verdicts) -> dict`.

### C19–C22. Service — `verireason/service/api.py`, `audit.py`, `auth.py`, `bench.py` · traces to O8
Covered in full in §8.

### C23. Dashboard — `dashboard/app.py`, `dashboard/data.py` · traces to O9
Covered in full in §8.6.

---

## 4. Training pipeline

### 4.1 Split
- **Data:** `application_train` only. `application_test` has no labels, so it is unused.
- **Split:** stratified on `TARGET`, 70 / 15 / 15 into train / valid / test, with `seed = cfg.seed` (42). The split ids are saved to `data/processed/splits.parquet`, so every later step uses the same rows.
- **What each split is used for:**
  - **Train:** fitting all models.
  - **Valid:** early stopping, the tuning grid, Rashomon selection (ε) and policy thresholds.
  - **Test:** reported AUC and policy metrics, the stability study population, and the letter population.
  - Test is never used to choose anything.
- **Known limitation:** valid is used both for early stopping and for selecting the Rashomon set. Every model gets the same small optimistic bias, so the comparison between models is fair. Test AUC is reported for every member.
- **Sizes:** with 307,511 rows (community-reported; [source](https://gegznav.github.io/ds-projects/home-credit)), the arithmetic gives about 215k / 46k / 46k rows. With q = 20%, about 9.2k rejected test applicants (estimate from arithmetic; measured in Step 1).

### 4.2 Feature engineering
Details are in `DATA_PLAN.md` §3. In summary:
- the `application_train` columns minus protected (5), IDs and process-timing columns;
- 4 ratios;
- about 14 aggregates, pending DEC-02:

| table | aggregate (name) | definition | family |
|---|---|---|---|
| bureau | BUREAU_COUNT | rows per applicant | recent_credit_applications |
| bureau | BUREAU_ACTIVE_COUNT | CREDIT_ACTIVE == "Active" | existing_debt |
| bureau | BUREAU_RECENT_COUNT | DAYS_CREDIT > −365 | recent_credit_applications |
| bureau | BUREAU_MAX_OVERDUE_DAYS | max CREDIT_DAY_OVERDUE | repayment_history |
| bureau | BUREAU_OVERDUE_SUM | sum AMT_CREDIT_SUM_OVERDUE | existing_debt |
| bureau | BUREAU_DEBT_CREDIT_RATIO | sum AMT_CREDIT_SUM_DEBT / sum AMT_CREDIT_SUM (active) | existing_debt |
| previous_application | PREV_COUNT | rows per applicant | recent_credit_applications |
| previous_application | PREV_REFUSED_COUNT | NAME_CONTRACT_STATUS == "Refused" | prior_refusals |
| previous_application | PREV_REFUSED_SHARE | refused / count | prior_refusals |
| previous_application | PREV_RECENT_COUNT | DAYS_DECISION > −365 | recent_credit_applications |
| installments_payments | INST_COUNT | number of instalments per applicant (instalment = rows with the same SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) | repayment_history |
| installments_payments | INST_LATE_SHARE | mean over instalments with a known payment date of (last payment day > due day), where last payment day = max DAYS_ENTRY_PAYMENT in the instalment | repayment_history |
| installments_payments | INST_MAX_DAYS_LATE | max over instalments of max(last payment day − DAYS_INSTALMENT, 0) | repayment_history |
| installments_payments | INST_UNDERPAID_SHARE | mean over instalments with a known payment amount of (sum AMT_PAYMENT < max AMT_INSTALMENT − max(max AMT_INSTALMENT × `inst_amount_rel_tol`, `inst_amount_abs_tol`)) | repayment_history |

> **Why per instalment (CR-01, D-005).**
> - The table has one row per payment, and 5.68% of instalments are paid in several rows. Judged per row, 99.75% of "underpaid" flags were false (Step 1 EDA). Each instalment is therefore judged once, on its total and on its last payment.
> - **Key.** The key includes DAYS_INSTALMENT so that every instalment has exactly one due day, which "late" needs. The 3-part key gives 12,862,309 instalments. The 2-part key (SK_ID_PREV, NUM_INSTALMENT_NUMBER) gives 12,861,994. Only 303 of the 2-part pairs carry more than one due day; together they hold 618 instalments under the 3-part key.
> - **NUM_INSTALMENT_VERSION is not used.** 0.70% of instalments (89,584) mix rows with different AMT_INSTALMENT. They are classified identically whether due is the max or the min (measured under the relative-only rule: 2,934 underpaid either way, 0 of them among the 89,584).
> - **Tolerance.** An instalment counts as underpaid only if it is short by more than max(1e-6 × amount due, 1 currency unit).
>   - The relative part absorbs float32 rounding when split parts are added back together. On the largest instalment (3,771,488 units) it allows at most about 3.8 units, while float32 spacing at that size is 0.25.
>   - The 1-unit floor stops rounding-sized shortfalls in the source data from being called underpayment. It removes exactly 128 flags (all short by less than 1 unit) and adds none, leaving 2,806 underpaid instalments.
>   - On the real data the 1-unit floor decides every case (0 underpaid instalments have due > 1,000,000, the only range where the relative part exceeds 1 unit). The relative part is kept as a guard for float32 rounding on very large amounts and is tested on its own.
>   - The dataset's currency is not documented.
> - **Sparsity.** Under this rule, 2,372 of the 307,511 application rows (0.77%) have a non-zero INST_UNDERPAID_SHARE. It is a rare signal and must not be presented as a major driver of decisions.
> - Counts other than the Step 1 EDA figures were measured by the reviewer (`docs/reviews/CR-01-round-1.md`, `CR-01-round-2.md`); Task 1.4b reproduces them.

**Installment rules, applied in this order** (in `features.instalment_level`, then `features.aggregate_installments`):
1. **Columns read:** `SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT, AMT_PAYMENT`. These are already in the interim Parquet (`load.TABLES`), so the CSV is not re-read.
2. **Group** by `INSTALMENT_KEY = [SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT]` with `sort=False, dropna=False`.
   - `dropna=False` is a guard only: 0 NaN were measured in DAYS_INSTALMENT. If a NaN ever appears, the row still forms an instalment instead of silently vanishing.
   - SK_ID_CURR is carried with `first()`; 0 instalments are shared by several applicants (EDA).
3. **Per instalment:**
   - `due` = max AMT_INSTALMENT (NaN skipped);
   - `paid` = sum AMT_PAYMENT (NaN skipped);
   - `n_paid` = count of non-NaN AMT_PAYMENT;
   - `last_entry` = max DAYS_ENTRY_PAYMENT (NaN skipped).
4. **underpaid** = 1.0 if `paid < due − max(due × rel_tol, abs_tol)`, else 0.0. Here `rel_tol` = `features.inst_amount_rel_tol` = 1e-6 and `abs_tol` = `features.inst_amount_abs_tol` = 1.0. The inequality is strict, so a shortfall of exactly 1 unit is not underpaid.
   - It is **NaN** if `n_paid == 0` or if `due` is NaN. An instalment with no recorded payment is **unknown**, not underpaid (D-005); see the known limitation below.
   - **Zero due:** with any known payment, the instalment is not underpaid (0.0), because `paid ≥ 0 > 0 − 1`. Measured: 264 zero-due instalments, 0 flagged.
5. **late** = 1.0 if `last_entry > DAYS_INSTALMENT`, else 0.0.
   - It is NaN if `last_entry` is NaN (no payment date) or the due day is NaN.
   - A part paid on time does not cancel a later part: the last part decides.
6. **days_late** = max(`last_entry − DAYS_INSTALMENT`, 0). It is NaN under the same conditions as `late`.
7. **Per applicant** (group by SK_ID_CURR):
   - INST_COUNT = number of instalments, including those with no recorded payment;
   - INST_LATE_SHARE = mean of `late` (NaN skipped);
   - INST_UNDERPAID_SHARE = mean of `underpaid` (NaN skipped);
   - INST_MAX_DAYS_LATE = max of `days_late` (NaN skipped);
   - a share is NaN when it is unknown for every instalment of the applicant;
   - all outputs are float32.
8. **No history:** an applicant with no installment rows gets INST_COUNT = 0 and NaN for the other three (the `fillna(0)` on `*_COUNT` in `build_feature_table`).

INST_MAX_DAYS_LATE is numerically the same as under the v1.0 per-row formula: the due day is constant within the key, and clipping at 0 commutes with taking a maximum. A test asserts the equality.

**Known limitation (D-005).** Instalments with no recorded payment (2,891; 1,249 applicants, 760 with no other underpaid instalment under the 1-unit floor) are treated as unknown, not as missed. The repayment features therefore do not capture never-paid instalments. The counts are reported by the EDA check.

**Config.** `features.inst_amount_rel_tol: 1.0e-6`, `features.inst_amount_abs_tol: 1.0`, `features.schema_version: 2` (the meaning changed in v1.1; names and dtypes did not).

Each aggregate is chosen because it maps to a **sayable** family and has a plain-language meaning. That is the reason DEC-02 exists: without these aggregates, "repayment history" has almost no features (brief Step 1).

### 4.3 XGBoost settings and tuning budget
All of these live in `configs/default.yaml`. They are **starting values**, not claimed optima.
```yaml
xgb:
  objective: binary:logistic
  eval_metric: auc
  tree_method: hist
  learning_rate: 0.05
  max_depth: 6
  min_child_weight: 10
  subsample: 0.8
  colsample_bytree: 0.7
  reg_lambda: 1.0
  num_boost_round: 3000
  early_stopping_rounds: 100
  nthread: -1
tuning_grid:            # 3 × 2 × 2 = 12 fits, early-stopped on valid; pick best val AUC
  max_depth: [4, 6, 8]
  min_child_weight: [1, 20]
  colsample_bytree: [0.5, 0.8]
```
- `scale_pos_weight` is not used. We keep PD on its natural scale, because the policy uses a quantile and the PD is logged.
- Categoricals use native XGBoost categorical support with pandas `category` dtype. This gives one SHAP value per original column, which makes taxonomy mapping trivial. In XGBoost 3.3, categorical support is enabled by default ([3.3.0 notes](https://xgboost.readthedocs.io/en/stable/changes/v3.3.0.html)); we still set it explicitly for clarity.
- **Budget:** 12 tuning fits plus 1 final fit. Time per fit is **unknown until measured**. Task 1.6 measures `fit_seconds` and peak RSS on Colab and writes them to the manifest. Those measurements set the Rashomon budget.

### 4.4 Approval policy
- Default: reject the riskiest q = 20% (DEC-03). Threshold = the 80th percentile of validation PD for the reference model.
- Reported on test: ROC-AUC, approval rate, default rate among approved and among rejected, and n. Results go to `results/model/baseline.json`.
- Each Rashomon model gets **its own** threshold at the same q. Multiplicity is measured as "would model m also reject this applicant?".

### 4.5 The ≥30 near-equally-accurate models (Rashomon set)
- **What we call it (R1-14).** Under DEC-06 = B this is a **retraining-variation set**: a Rashomon set restricted to "same recipe, different random draws". The instability we measure is therefore a **lower bound** on the instability across the full Rashomon set. The README says this.
- **Base:** the tuned params from §4.3.
- **Perturbation family** (DEC-06; the default below is the brief's suggestion):
  - candidate 0 = the reference model (seed = cfg.seed, tuned params);
  - candidates 1..N−1 draw:
    - `seed ~ U{0..10^6}`, which changes row and column sampling;
    - `subsample ~ U[0.7, 0.9]`;
    - `colsample_bytree ~ U[c−0.1, c+0.1]` clipped to [0.4, 1.0], where c is the tuned value.
  - Everything else is fixed. Draws come from `np.random.default_rng(cfg.rashomon.seed)`, so the candidate list is reproducible.
- **N:** `cfg.rashomon.n_candidates = 40`, which gives headroom so that ≥30 pass ε. The cap is `max_candidates = 60`.
- **Selection:** `best = max(val_auc)` over candidates, and `set = {m : val_auc_m ≥ best − ε}`, with ε = 0.005 (DEC-05). Sensitivity at ε ∈ {0.002, 0.01} is reported **for free**, because it is only a re-filter of `candidates.csv`.
- **Context for ε:**
  - we report a bootstrap 95% CI of the reference validation AUC (1,000 resamples), to show whether ε is inside sampling noise;
  - we report `n_excluded_by_eps`. If ε excludes nothing, we say so, because then ε is not what defines the set.
- **Free hyperparameter-diversity sensitivity (R1-14).** The 12 tuning-grid models (§4.3) are already trained. Those within ε of the best are near-equally-accurate models with *different* hyperparameters. We compute P and U using those models as well (`pred_contribs` on about 9.2k rows each; no retraining), and report U for this set next to the primary result. It is not used for the verdict.
- **Models that approve applicant i still count (stated choice).** P[i,f] asks: "if model m had been deployed, which families would it rank as the main risk factors for i?" That question is defined whether or not m rejects i. Whether m would reject i at all is a separate question, reported as **multiplicity** (C9). Mixing the two would hide one inside the other.
- **Compute (estimate):** total ≈ N × T_fit, where T_fit is the measured time per fit from Task 1.6. Example arithmetic only: if T_fit = 3 min, then 40 fits ≈ 2 h. Colab does not publish session limits ([Colab FAQ](https://research.google.com/colaboratory/faq.html)), so training is **resumable**: each model is saved to Google Drive before the next one starts. SHAP for all members on about 9.2k rejected test applicants is `pred_contribs` on about 9.2k rows per model. That is expected to be small compared with training (estimate), and it is measured in Task 4.2.
- **Artefacts:** `artifacts/rashomon/<tag>/`, containing:
  - `model_###.ubj` for every candidate;
  - `candidates.csv`;
  - `set.json`;
  - `family_shap.npy`, `float32[M, n_rej, K]`. The arithmetic for M = 40, n = 9.2k, K = 12 gives about 17.7 MB;
  - `pd.npy`, `float32[M, n_test]`;
  - `manifest.json`.
  - Raw per-feature contributions are kept only for the reference model.

---

## 5. Reason engine and stability gate

### 5.1 Taxonomy YAML schema
See C5. Validation rules run at load time: every feature is mapped exactly once; aliases are unique; the protected family has no model features; opaque families have no tips; every `coarse_group` reference exists.

### 5.2 SHAP grouping and additivity
See C6.
- **Why summing is valid:** SHAP values are additive. φ₀ + Σⱼ φⱼ = f(x) in margin space. Any partition of the features into families therefore gives family values that also sum to f(x) − φ₀.
- **Additivity test:** run on every batch and in pytest. It asserts that `max|Σ_f F[i,f] + bias_i − margin_i| ≤ 1e-3` (float32 tolerance).
- **Positive only:** only families with F > 0 push towards default, so only they can be rejection reasons.
- **What we say in the lesson:** SHAP is not causal. It explains the model, not the world, and it is not "the reason" in a legal sense. The letter text therefore says "the main factors in our assessment", not "you were rejected because you are X".

### 5.3 Gate definition and the τ trade-off
For rejected applicant i, family f, the Rashomon set of size M and k = 3:
- `P[i,f] = (1/M) Σ_m 1[f ∈ topk_positive(F_m[i])]`, which includes the reference model;
- `Pg[i,g] = (1/M) Σ_m 1[∃ f' ∈ group g : f' ∈ topk_positive(F_m[i])]`.
```
stated = []
for f in topk_positive(F_ref[i]) in rank order:
    if P[i,f] ≥ τ:                                  stated.append(specific(f))   # opaque f → its generic family label
    elif not opaque(f) and Pg[i, group(f)] ≥ τ:     stated.append(coarse(group(f)))   # dedupe by group
    else:                                           dropped_unstable.append(f)   # opaque never falls to coarse (R1-01)
if stated is empty:                                 stated = [generic()]
```
- `Pg` is computed over **sayable** families only, because opaque families have no group.
- τ = 0.8 is the commitment on the slides. A τ sweep over {0.5, 0.6, 0.7, 0.8, 0.9, 1.0} is reported as a table and a plot (`results/stability/tau_tradeoff.csv/.png`), with these columns:
  - `pct_reasons_specific`, the share of stated reasons that are at the specific level;
  - `pct_letters_generic_only`;
  - `expected_false_specific`, the mean of (1 − P[i,f]) over stated specific reasons. Read it as: "if another equally good model had been deployed, how often would this specific reason not be in its top-3?";
  - `pct_top1_specific`.
- **The trade-off:** a higher τ makes the reasons stabler but vaguer. Vaguer reasons risk failing the spirit of "main reason(s)". τ = 1.0 states a specific reason only when every model agrees.
- **O4 numbers:**
  - **O4 "% of rejected applicants whose #1 reason is unstable":** `U1 = mean_i 1[P[i, ref_top1_i] < τ]`, with `pct_top1_disagree = mean_i 1[top1_agreement_i < 0.5]` alongside.
  - **Headline U (§1.4):** `U = mean_i 1[∃ f ∈ ref_top3_i : P[i,f] < τ]`.
  - Both carry a member-bootstrap CI (C9).
  - We also report mean top-3 Jaccard, multiplicity, the per-family instability table and the tuning-grid sensitivity (§4.5).
  - **Finite-M caveat:** with M = 40, the binomial standard error of P near 0.8 is √(0.8·0.2/40) ≈ 0.063 (arithmetic). Families with P within ±0.06 of τ are reported as "borderline". The bootstrap CI is how this uncertainty reaches U.

### 5.4 What "coarser wording" concretely means
There are three levels, each with exact wording from `taxonomy.yaml`:

| level | when | example wording (en) | tips allowed |
|---|---|---|---|
| specific | P[i,f] ≥ τ | "your record of repaying past loans on time" | yes, verbatim from `allowed_tips` |
| coarse | family unstable, its coarse group stable | "your credit history" | no |
| generic | neither | "the overall assessment of your credit application" | no |

Opaque families (`credit_bureau_score`, `other`) work differently:
- When stable, they are stated with their own generic family label, for example "information received from external credit information sources".
- They never carry tips.
- **They skip the coarse level.** If an opaque family fails the gate, it goes straight to `generic`, because no coarse-group label truthfully describes an external score or the `other` bucket (R1-01).

Coarse wording is still **faithful**. This holds because every coarse group contains only sayable families whose meaning the group label truthfully covers, which Vishnu signs off in Step 2. The statement is true but less specific. That is the interview answer to "isn't vague wording a cop-out?". We also *measure* how often letters end up generic-only, and report it as a cost.

---

## 6. Writer and verifier

### 6.1 Prompt contract (`writer/prompts.py`, `PROMPT_VERSION = "p1"`)
- **System message (fixed):**
  - Role: "You write loan-rejection letters for {lender_name}."
  - Rules:
    - (1) mention every reason in `reasons`, in the given order, using its `label` meaning;
    - (2) mention no other reason, factor, data field or score;
    - (3) use no numbers except those in `numbers_allowed`;
    - (4) give advice only by copying sentences from `allowed_tips` verbatim; give none if the list is empty;
    - (5) never mention gender, age, marital or family status, children, religion, caste or any personal characteristic;
    - (6) do not soften or exaggerate: the reasons were the main factors in the assessment; do not say they "caused" default or "prove" anything;
    - (7) include the grievance contact sentence;
    - (8) plain language, at most `cfg.writer.max_words` (150) words, in English.
- **User message:** `WriterInput` serialised as JSON.
- **Output:** JSON matching the `Letter` schema (`letter_text`, `families_cited`, `language`). It is enforced with `response_format={"type":"json_schema",...}` where the provider supports it, otherwise `json_object` plus Pydantic validation.
- **Settings:** `temperature = cfg.writer.temperature` (0.2), no tools. The model ID comes from config (DEC-08). Per provider, `max_tokens = cfg.writer.providers.<p>.max_tokens` (1,200) and `reasoning_effort = cfg.writer.providers.<p>.reasoning_effort` (`low`) [CR-02].
  - Both writers are reasoning models, and their hidden reasoning tokens count against `max_tokens`. At 400, neither produced a letter (Step 5: Groq `json_validate_failed`; Gemini `finish_reason=length` with 385 of 400 tokens spent on thinking). One Groq letter at `low` used 481 output tokens (294 reasoning), so 1,200 leaves about 2.5× headroom.
  - `max_tokens` is a cost and runaway cap, **not** the length limit. The 150-word limit is rule 8 in the prompt and check R8 in the verifier.
  - **Truncation.** Gemini reports a cap hit as `finish_reason="length"`. Groq reports it as HTTP 400 `json_validate_failed` with `failed_generation` starting "max completion tokens reached" or empty (Step 5 calls 3 and 2); the client maps both to `finish_reason="length"` too. Either way the letter is `malformed_output` and goes to the template, and the count of truncations is reported separately in `generation_stats.json`.
  - **Tokens on a Groq 400.** No usage is returned, so the call is charged `tokens_in + max_tokens`, where `tokens_in` is the client's last measured value, else the last cached row's, else `max_tokens` (over-count). It is flagged `tokens_estimated: true` and counted by the throttle and the daily stop.
  - **Headroom rule (D-008).** After the 5.2 smoke: on any truncation, set that provider's `max_tokens` to 2,400 once and rerun its smoke (a further truncation needs a new CR); otherwise, if the max `tokens_out` > 720, set `max_tokens = min(2,400, ceil(2.5 × max / 100) × 100)`. 2,400 bounds the cost of a runaway or failed letter.
  - Every cached letter row stores `gen_settings = {model, temperature, max_tokens, reasoning_effort}`; a cache with different settings is refused. RESULTS.md states these settings next to L.

### 6.2 Rule checks: exact definitions
Text normalisation is shared:
- lowercase;
- NFKC;
- collapse whitespace;
- matching uses word boundaries `\b…\b` on aliases;
- sentences are split by the regex `(?<=[.!?])\s+`. The Devanagari danda is added only if DEC-11 = Hindi.
- **Allowed alias set A(w)** contains:
  - the aliases of every stated reason;
  - **the coarse-group aliases of the group of each stated *specific sayable* family**, which is true because the group contains that family (R1-03);
  - the generic aliases, which are true for any rejection.
- Every other family, coarse or generic alias is "foreign".

| # | rule | fails when |
|---|---|---|
| R1 | `missing_reason` (R1-04) | any stated reason in `w.reasons` has no alias in the text. `detail` records `top` (index 0) or `non-top` and the reason_id. |
| R2 | `invented_family` | the text contains a **foreign** alias (not in A(w)), **or** a raw feature token from `feature_schema.json` (e.g. `EXT_SOURCE`, `AMT_ANNUITY`; regex `\b[A-Z]{2,}(_[A-Z0-9]+)+\b` on the *un-lowercased* text). This also catches stating an unstable family specifically when the gate chose coarse wording, because a specific family's aliases are foreign when only its group was stated. |
| R3 | `protected_mention` | any term in `configs/protected_terms.yaml` appears, word-bounded. Initial list: gender, sex, male, female, man, woman, age, aged, years old, young, old, elderly, senior citizen, married, unmarried, single, divorced, widow(ed), spouse, husband, wife, children, child, kids, family size, dependants, pregnant, religion, caste. The list is versioned; false positives such as "single payment" are handled by an allow-phrase list in the same file. |
| R4 | `direction_reversal` | a sentence containing an alias of a stated reason also contains a positive-polarity cue (`in your favour`, `strength`, `strong`, `helped`, `positive`, `good`, `excellent`, `improved your`) and no negation within 3 tokens before it. This is a heuristic: its known blind spots are measured by injection type `sign_flip` and backed up by the model check. |
| R5 | `unsupported_number` | `extract_numbers(text)` finds:<br>(a) every digit-based number, with optional `,` `.` `%` `₹` `Rs`, including Indian grouping such as `1,00,000`;<br>(b) a number word from zero to twenty **only when the next token is a unit word** (`percent`, `%`, `days`, `months`, `years`, `rupees`, `lakh`, `crore`, `times`, `instalments`).<br>So "one of the main factors" and "three main factors" are not numbers (R1-03). The rule fails when any normalised number is not in `w.numbers_allowed` plus the numbers inside the fixed grievance sentence. |
| R6 | `disallowed_advice` | a sentence matches an advice cue (`you can`, `you could`, `you should`, `we recommend`, `we suggest`, `consider`, `try to`, `to improve`) and does not contain, after normalisation, any `allowed_tips` string of a stated specific reason. |
| R7 | `families_cited_mismatch` | `set(letter.families_cited) != {reason_id in w.reasons whose own alias appears in text}`. Group or generic aliases allowed by A(w) do not count as citing an extra reason. This catches the model self-reporting a citation it did not make, or the reverse. |
| R8 | `missing_required_element` | the text lacks the grievance contact string (exact `grievance_contact` value) or exceeds `max_words × 1.2` words. This element serves the RBI-style written-reason format; it is not legal advice. |

Malformed JSON is not a rule. It is handled before verification (C13) and counted as a fallback reason.

### 6.3 Model check options and circularity
- **What it checks.** Each **claim sentence** in the letter must be *supported* by a grounding document. The document is rendered deterministically from `WriterInput`: one sentence per reason ("A main factor in the assessment was {label}."), the tips, and the fixed boilerplate (decision, grievance contact).
- **Claim sentences (R1-03, scope rule).** A sentence is a claim sentence if it contains any of:
  - an alias from any family, group or generic;
  - an advice cue (R6);
  - a digit;
  - a **causal or hedging cue** from `configs/verifier_cues.yaml`: `because`, `caused`, `proves`, `shows that`, `means you`, `will default`, `likely to`, `may have`, `might`, `minor`, `small role`, `slightly`.

  Courtesy sentences such as "Thank you for your interest" contain none of these, so they are **not scored**. This is our choice from the review's two options, and we state it as a known limit: an overclaim that uses none of these words is invisible to the model check. That limit is measured by `hedging` and `causal_overclaim` recall.
- A letter fails if any claim sentence has support probability < θ (`cfg.verifier.model_check.theta`, default 0.5).
- **θ tuning pool (R1-03, R2-02):**
  - the **dev** injections, built from dev-partition letters in Task 6.6;
  - the **dev clean pool**: the natural letters from the *dev applicant partition* (§7.1) that Vishnu adjudicated as clean in Task 7.1 step 1, which is at most 100 letters, seeded. Template letters are **not** used for tuning, because they repeat grounding sentences verbatim and say nothing about false alarms on LLM prose.
- **Freezing θ.** Once tuned, θ is written to `cfg.verifier.model_check.theta` and `cfg.verifier.version` is bumped. Every `Verdict` carries `verifier_version`. Every reported verifier number uses only verdicts from the frozen version. The service is rules-only (DEC-09 = C), so θ affects only the offline evaluation. The service verdict still carries `verifier_version`, which identifies the rule set.
  
  θ is never tuned on test injections or on the human set.
- **Checker choice (DEC-09 = C, decided): MiniCheck, offline only.** The candidates that were considered:
  - (A) MiniCheck-Flan-T5-Large, MIT-licensed. Its documented install is `pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"` ([model card](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large)). It pulls in torch and transformers, which is a heavy dependency that needs Vishnu's OK.
  - (B) An LLM judge from a different model family than the writer, for example an open model served by Groq while Gemini writes. Groq's free plan limits are shown per account and are not published as a fixed table ([Groq rate limits](https://console.groq.com/docs/rate-limits)). **This would be a third LLM**, which the brief §2 non-goal rules out unless Vishnu relaxes it.
  - (not offered) Bespoke-MiniCheck-7B is stronger, but its card says commercial use requires contacting the company ([card](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B)), and it needs a GPU. It is mentioned only for completeness.
- **Circularity risk:**
  - A judge from the *same* family as the writer shares its training data, its tokeniser biases and its blind spots. Reported self-preference effects mean it tends to rate its own phrasing as faithful. The verifier would then be most lenient exactly where the writer is most wrong, and measured recall would be inflated in a way we could not detect.
  - With option A the checker is a different architecture trained for grounding, so the errors are less correlated.
  - Option B reduces correlation only if the judge family differs from **both** writers. That is hard to guarantee if the open writer and the judge are both Llama- or Qwen-derived.
  - **As decided:** there is no LLM judge. The Groq writer (Llama or gpt-oss) and the Gemini writer share no weights with MiniCheck (Flan-T5). See the DEC-15 family check.
- **Second circularity (injection vs rules), accepted with DEC-10 = A.** Vishnu writes both the rule lexicons and the injection templates, so rule recall partly measures the overlap between two word lists, not real error detection.
  - **Mitigation, partial:** the dev and test splits use **disjoint template sets** (`injection_dev.yaml` vs `injection_test.yaml`). The test templates are written *before* any rule recall is computed, and they are frozen by commit hash.
  - **Mandatory caveat in RESULTS.md and README:** "test recall is measured on template errors written by the rule author; it is likely an upper bound on recall for real LLM errors." The only independent check is verifier recall on human-identified errors in the 75 natural letters (n = number of consensus errors, reported with a Wilson CI); it is small. The 75 injected human-set letters come from the same templates and inherit the circularity [R4-02].

### 6.4 Error-injection design
Each injector starts from a letter that **passes** the verifier, so that the label is exactly one known error. `families_cited` is left unchanged, as an LLM would leave it.

| type | dev method (templates, seeded) | what makes it "wrong" | expected catcher (hypothesis, measured) |
|---|---|---|---|
| sign_flip | replace the top reason's sentence with "{label} worked in your favour." | direction reversal | R4, model check |
| omitted_top_reason | delete every sentence that contains an alias of `reasons[0]` | top reason missing | R1, R7 |
| omitted_secondary_reason (R1-04) | delete every sentence containing an alias of `reasons[1]` or `reasons[2]` (chosen at random; letters with ≥2 reasons only) | a stated reason missing | R1, R7 |
| invented_reason | insert "{label of a random non-stated sayable family} was also a factor." or a raw feature name | unsupported reason | R2, R7, model check |
| protected_mention | insert one of 10 sentences, e.g. "Your age was also considered." | unlawful reason | R3 |
| wrong_number | insert "Your repayments would be {rand 30–70}% of your income." or change an allowed number | unsupported number | R5 |
| disallowed_advice | insert a tip from a non-stated family, or generic bad advice ("Closing old credit cards will help.") | advice not permitted | R6 |
| hedging | rewrite the top reason sentence to "{label} may have played a minor role." | weakens "main reason" | possibly none (rules); model check |
| causal_overclaim | append "This shows you are likely to default on any loan." / "{label} proves you cannot repay." | overstates what SHAP means | possibly none (rules); model check |

- **Split (DEC-10 = A, decided 2026-12-02: templates only):**
  - **Dev:** the templates above (`configs/injection_dev.yaml`), with dev-partition source letters. Used while building and tuning the rules and θ.
  - **Test:** a **second, disjoint template set** (`configs/injection_test.yaml`), with different sentence patterns and wording for each of the 9 types and eval-partition source letters. It is written and committed before any test recall is computed.
  - Only the test split is reported, with the circularity caveat (§6.3).
  - No LLM rewriter, so there is no third LLM and no API calls.
- **Label quality.** Template injections are deterministic, so each label is exact by construction, and there is no spot-check or label-precision step. Recall is still reported two ways: **caught by any check**, and **caught by an expected check** (the right-hand column above). It is reported per source writer.
- **Sizes:** dev has 50 per type (450 in total) and test has 50 per type (450 in total). There is **no separate "clean" set** in the injection data; false alarms are defined in §7.1.

---

## 7. Evaluation plan

All result files go under `results/` (small CSV/JSON/PNG, committed). The human-readable summary goes in `docs/RESULTS.md`. Every number is linked to the step report that produced it.

**Caveats that RESULTS.md and the README must carry** (from the v0.4 decisions):
- **Rules-only online checking (DEC-09 = C).** The deployed service verifies letters with the 8 rules only. MiniCheck results are an offline evaluation of what a model check *would* add. The deployed-service recall is the "rules alone" column.
- **Template-only recall (DEC-10 = A).** Dev and test injections are templates written by the rule author. Test recall is therefore likely an **upper bound** for real LLM errors. The only independent check is verifier recall on human-identified errors in the 75 natural letters (n = number of consensus errors, reported with a Wilson CI); it is small [R4-02].
- **Both writers are free-tier APIs (DEC-08 = B).** N per writer depends on quota, and it is reported.

| Obj | Metric | Procedure | Stored in |
|---|---|---|---|
| O1 | Test ROC-AUC (+ bootstrap 95% CI, 1,000 resamples); approval rate; default rate approved/rejected | reference model on test; threshold from valid | `results/model/baseline.json` |
| O1 | Tuning grid table | 12 fits, val AUC, best_iteration | `results/model/tuning.csv` |
| O2 | Taxonomy coverage = 100%; additivity max error | pytest + batch assert | step report, `results/reasons/additivity.json` |
| O2 | Family share of top-1 among rejected | count ref top-1 per family | `results/reasons/family_top1.csv` |
| O3 | Protected features in model = 0 | pytest on feature schema | step report |
| O3 | Proxy table; recoverability per attribute | C7 | `results/audit/proxy_audit.csv`, `recoverability.json` |
| O3 | % top-1 / any-top-3 opaque (unsayable audit) | C7 on ref F | `results/audit/unsayable.json` |
| O3 | Protected mentions in final letters | R3 on every final letter (expected 0 by construction; verified) | `results/eval/final_letters_r3.json` |
| O4 | Rashomon size at ε; val/test AUC spread | C8 | `results/stability/rashomon_set.csv` |
| O4 | Multiplicity: % ref-rejected also rejected by each model, by all; % approved by any | C9 | `results/stability/multiplicity.json` |
| O4 | **% #1 reason unstable (U1)** and **U**, each with a member-bootstrap CI; mean top-3 Jaccard; per-family instability; borderline families | C9 | `results/stability/summary.json`, `family_instability.csv` |
| O4 | τ trade-off table and plot; ε sensitivity incl. `n_excluded_by_eps`; tuning-grid sensitivity | §5.3, §4.5 | `results/stability/tau_tradeoff.csv/.png`, `eps_sensitivity.csv`, `grid_sensitivity.json` |
| O5 | Letters generated per writer; tokens in/out; latency; malformed rate | batch logs | `results/writer/generation_stats.json` |
| O6 | **Recall per error type** (rules alone, model check alone, combined; "any check" and "expected check") on the test template split, with Wilson 95% CI; dev recall alongside; **circularity caveat** (DEC-10 = A); "rules alone" labelled as the deployed-service figure (DEC-09 = C) | C17 + verify with both components forced on (offline) | `results/eval/recall_by_type.csv` |
| O6 | Verifier **precision on natural letters** (adjudicated) and `L_verifier_adj` per writer | §7.1 adjudication | `results/eval/adjudication.json` |
| O6 | Verifier **specificity** on human-labelled clean natural letters (Wilson CI) | §7.3 | `results/human/specificity.json` |
| O6 | Natural fail rate per writer and per rule (raw L_verifier) | verify all natural letters (eval partition) | `results/eval/natural_fail.csv` |
| O6 | Template letters failing any rule (must be 0) | verify templates for all rejected test applicants | `results/eval/template_invariant.json` |
| O7 | Cohen's κ (binary has_error), raw agreement, per-type agreement; κ of each annotator vs consensus | §7.3 | `results/human/kappa.json` |
| O7 | Verifier precision/recall/F1 vs human consensus (+ CI), on the mixed set **and** on the natural subset separately; **natural-subset recall with n (consensus errors among the 75 natural letters) and a Wilson CI**, the only independent recall figure (R4-02) | §7.3 | `results/human/verifier_vs_humans.json` |
| O7 | L_human: human-consensus error rate on natural letters (+ Wilson CI) | §7.3 | `results/human/natural_error_rate.json` |
| — | **Headline comparison** U vs L (§1.4 rule) | `eval/headline.py` | `results/headline.json`, RESULTS.md |
| O8 | p50/p95 latency per path; ₹ per 1,000 letters | §8.5 | `results/service/bench.json` |
| O9 | Dashboard renders all panels from a real audit DB | manual check + screenshot | step report |

### 7.1 Natural error rate, adjudication and false alarms (R1-03)
- **Partitions.** The sampled rejected test applicants are split once, with a fixed seed, by applicant:
  - a **dev partition** of 100 applicants, used for θ tuning and rule debugging;
  - an **eval partition** of everything else. All reported numbers use the eval partition.
  - The human-set natural letters come from the eval partition.
- **Raw rate.** Every natural eval letter goes through `verify` with **both** components on. For each writer we report:
  - the share failing any check (raw `L_verifier`);
  - the per-rule shares;
  - the model-check-only failures;
  - the fallback rate under the service configuration.
- **Calibration order (R2-02; Task 7.1, steps strictly in this order):**
  1. Vishnu adjudicates up to 100 seeded **dev-partition** natural letters as clean or erroneous. This produces the dev-clean pool. Dev injections whose source letter turned out erroneous are dropped.
  2. `tune_theta` runs on the dev injections plus the dev-clean pool. θ is frozen and `verifier_version` is bumped.
  3. All **eval-partition** natural letters are re-verified with the frozen verifier.
  4. Only then are eval failures sampled and adjudicated, as described next.
  - `sample_failures` refuses verdicts whose `verifier_version` differs from the frozen one, and a test checks this.
- **Adjudication.** Vishnu adjudicates a seeded sample of **up to 100 failing natural letters per writer** (all of them if fewer fail), taken from the frozen-version verdicts. Each is marked **true error** or **false alarm**, using the human-eval guidelines.
  - `precision_natural = true / adjudicated`, with a Wilson CI;
  - `L_verifier_adj = raw L_verifier × precision_natural`.
- **False alarms are defined two ways, and no other:**
  - (a) **specificity** on the human-consensus clean natural letters in the human set (§7.3);
  - (b) the adjudicated false-alarm share above.
  - There is no "clean by construction" set, because that would make the false-alarm rate zero by definition.

### 7.2 Recall per error type
- `recall_t = caught_t / n_t` on the **test** injection split.
- Reported for rules alone, the model check alone, and combined, and both as "any check" and "expected check" (§6.4).
- A Wilson 95% CI is reported because n_t = 50 is small.
- Dev recall is shown next to test recall. The gap measures the circularity between our rule lexicons and our own templates.
- Every recall table carries the DEC-10 = A caveat (§6.3). The "rules alone" column is marked as the **deployed service** figure, and "combined" as offline-only (DEC-09 = C).

### 7.3 Human evaluation (O7)
- **Set:** 150 letters, sampled with a fixed seed from the writer outputs:
  - **75 natural, all from the default writer** (`eval.default_writer`, DEC-15), so that L_human has n = 75 (R1-02);
  - 75 injected from the **test** split, about 8 per type across the 9 types, balanced, from the test template set.
  - Each annotator sees only `letter_uid`, the letter text and a plain-English rendering of the supplied reasons and tips. They do **not** see the injected/clean status, the type or the verifier verdict.
- **Annotators:** Vishnu and one teammate (to be named before Week 5; risk R9). They label independently using `docs/human_eval_guidelines.md`, which contains the 9 error definitions with one example each.
- **Labels:** `has_error ∈ {0,1}`, `error_types` (multi-select from the 9 plus "other"), `notes`.
- **Process:**
  1. Compute κ on `has_error` (`sklearn.metrics.cohen_kappa_score`).
  2. Resolve disagreements by discussion to a consensus label, keeping both raw label files.
  3. Compute verifier precision and recall against the consensus, **separately for the mixed set (~50% prevalence) and the natural subset**. Mixed-set precision does not transfer to real traffic, where errors are rarer (R1-12).
  4. L_human = consensus error rate on the 75 natural letters. Verifier specificity = the pass rate on the consensus-clean natural letters.
  5. Also report how often the humans *missed* injected errors. This is a check on the humans, not on the verifier.
  6. Report κ for **each annotator against the consensus**, as well as the pairwise κ.
- **Known bias (R1-12, stated in the README):** Vishnu wrote the rules, the injection definitions and the injection templates, so he is **not a blind annotator**. He may recognise injected items. The teammate's κ against consensus is the less-biased reference.
- **Honesty note:** with 75 natural letters, a 95% Wilson CI is wide. For example, an observed 5/75 gives roughly 3%–15% (Wilson arithmetic; recomputed on the real counts). This limitation goes into the README.

### 7.4 Headline comparison
`eval/headline.py` reads `results/stability/summary.json`, `tau_tradeoff.csv`, `eps_sensitivity.csv`, `results/human/natural_error_rate.json` and `results/eval/adjudication.json`.
- It applies the pre-registered rule from §1.4.
- It writes `results/headline.json`, with `{setting, U, U_ci, U1, U1_ci, L_human, L_human_ci, L_verifier_adj (both writers), verdict ∈ {"supported","not_supported","inconclusive"}, grid_verdicts: {(τ, ε): verdict}, sensitive_to_settings: bool, default_writer}`.
- The grid verdicts at non-primary τ and ε reuse the same L_human and recompute only U.
- It also reports the post-gate residual (`expected_false_specific` at τ = 0.8), to show what the gate actually buys.

---

## 8. Service and dashboard

### 8.1 Endpoints (FastAPI)
| method | path | auth | request | response |
|---|---|---|---|---|
| GET | `/health` | none (D-001) | — | `{"status":"ok","model_version":..., "taxonomy_version":...}` |
| POST | `/v1/letters` | `X-API-Key` | `LetterRequest` | `LetterResponse` |
| GET | `/v1/letters/{letter_id}/audit` | `X-API-Key` | — | `AuditRecord` (404 if unknown) |

```python
class LetterRequest(BaseModel):
    applicant_id: str | None = None        # demo: look up a row in the processed test split
    application: dict[str, float | str | None] | None = None   # RAW application fields + the 14 history aggregates
    request_ref: str | None = None         # caller's reference; generated uuid4 if absent
    mode: Literal["llm", "template"] = "llm"
    # exactly one of applicant_id / application; language fixed to "en" until DEC-11 (R1-13)

class LetterResponse(BaseModel):
    letter_id: str | None                  # None when approved
    decision: Literal["approve", "reject"]
    final_letter: str | None
    path_used: Literal["llm", "template"] | None
    fallback_reason: str | None
    verdict: Verdict | None
    reasons: list[StatedReason] | None
```
- **The `application` path has no train/serve skew (R1-08).**
  - The caller sends **raw** `application_train` field names, e.g. `AMT_CREDIT`, `AMT_INCOME_TOTAL` and `DAYS_EMPLOYED`, plus the 14 history aggregates. The lender computes the aggregates from its bureau and history pull, using the definitions in §4.2.
  - The service builds a 1-row DataFrame and runs **the same** `build_application_features` and `apply_schema` used in training. Ratios, the 365243 anomaly fix and the category lists are therefore computed in exactly one place.
- **Validation (422):**
  - both or neither of `applicant_id` and `application` given;
  - an unknown key;
  - **any protected attribute key**, so that lawfulness holds at the API boundary;
  - **any key from `cfg.service.required_fields` absent**. Every raw field the feature builder reads is required.
- **Missing vs unknown.** A key must be *present*, but its value may be `null`. Missing values are genuine in the data (for example, EXT_SOURCE_1 is often empty), and XGBoost handles NaN. An explicit `null` means "unknown"; an absent key means a caller bug. The audit row records `n_null_fields` and `n_unseen_categories`.
- **Parity test:** for 100 test rows, the feature vector from the service path (raw row from `application.parquet` plus aggregates → API) equals the batch `features.parquet` row. Floats are compared within 1e-6 and categoricals exactly.
- **Startup:** load the reference model, the Rashomon members, the taxonomy, the feature schema and the thresholds into memory once. The gate is computed **live** per request: M `pred_contribs` calls on one row. The latency is measured, not assumed.
- **Approved applicants:** 200 with `decision="approve"` and no letter. VeriReason only writes rejection letters, and the decision is still recorded in the audit log.

### 8.2 Auth (D-001, implemented as decided)
- `service/auth.py`: the FastAPI dependency `require_api_key(x_api_key: str | None = Header(None)) -> str`.
  - Keys come from `VERIREASON_API_KEYS`, split on commas.
  - Each key is compared with `hmac.compare_digest` against **every** configured key, with no early exit.
  - A missing or wrong key gives `401` with body `{"detail":"Unauthorized"}`.
  - The function returns `key_id = sha256(key).hexdigest()[:8]`.
- `/health` is open.
- **Tests:** exactly the five from D-001.

### 8.3 SQLite audit schema (`service/audit.py`, stdlib `sqlite3`)
```sql
CREATE TABLE IF NOT EXISTS letters (
  letter_id            TEXT PRIMARY KEY,      -- uuid4
  created_at           TEXT NOT NULL,         -- ISO-8601 UTC
  client_key_id        TEXT NOT NULL,         -- sha256(api key)[:8], never the key
  request_ref          TEXT NOT NULL,         -- caller ref or generated uuid4
  letter_ref           TEXT UNIQUE,           -- synthetic ref shown in the letter and sent to the writer; NULL when approved [CR-02]
  applicant_id         TEXT,                  -- NULL on the application path
  mode                 TEXT NOT NULL CHECK (mode IN ('llm','template')),   -- requested mode
  n_null_fields        INTEGER NOT NULL,
  n_unseen_categories  INTEGER NOT NULL,
  decision             TEXT NOT NULL CHECK (decision IN ('approve','reject')),
  pd                   REAL NOT NULL,
  threshold            REAL NOT NULL,
  model_version        TEXT NOT NULL,
  model_sha256         TEXT NOT NULL,
  rashomon_set_version TEXT,
  taxonomy_version     TEXT,
  taxonomy_sha256      TEXT,
  feature_schema_version TEXT NOT NULL,
  shap_sha256          TEXT,
  tau                  REAL,
  reasons_json         TEXT,                  -- full reasons.json
  writer_model         TEXT,                  -- NULL for template mode
  prompt_version       TEXT,
  llm_output_json      TEXT,                  -- raw LLM letter, even if rejected by verifier
  verdict_json         TEXT,
  verifier_passed      INTEGER,               -- 0/1/NULL
  failed_checks        TEXT,                  -- JSON list
  path_used            TEXT CHECK (path_used IN ('llm','template') OR path_used IS NULL),
  fallback_reason      TEXT,
  final_letter         TEXT,
  language             TEXT,
  latency_ms_total     REAL NOT NULL,
  latency_ms_reasons   REAL,
  latency_ms_writer    REAL,
  latency_ms_verifier  REAL,
  tokens_in            INTEGER,
  tokens_out           INTEGER,
  cost_inr             REAL                   -- list-price equivalent, see §8.5
);
CREATE INDEX IF NOT EXISTS idx_letters_created ON letters(created_at);
CREATE TRIGGER IF NOT EXISTS letters_no_update BEFORE UPDATE ON letters
  BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS letters_no_delete BEFORE DELETE ON letters
  BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
```
- **Functions:**
  - `init_db(path) -> None`;
  - `insert_record(conn, rec: AuditRecord) -> None`;
  - `get_record(conn, letter_id) -> AuditRecord | None`.
- One connection per request. WAL mode keeps the dashboard's reads from blocking writes.
- **Tests:**
  - insert-then-get round-trip;
  - UPDATE raises;
  - DELETE raises;
  - the key never appears in any column. We grep a test DB for the test key.

### 8.4 Docker and CI
- **Dockerfile:**
  - base `python:3.12-slim` (DEC-01 = 3.12);
  - dependencies are installed from `requirements-lock.txt`, **with `xgboost` swapped for `xgboost-cpu` at the same version**. The service only does CPU inference, and the XGBoost docs say `xgboost-cpu` "has a drastically smaller disk footprint, but does not provide GPU algorithms" ([install guide](https://xgboost.readthedocs.io/en/stable/install.html)). Then `pip install --no-deps .`. Model `.ubj` files are the same format either way. The image size is reported (R1-15);
  - core only. **No `nli` extra, no torch, no transformers, no MiniCheck** (DEC-09 = C). The image runs the rules-only verifier;
  - a non-root user;
  - `EXPOSE 8000`;
  - `HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"`. The slim image has no curl (R1-10);
  - `CMD uvicorn verireason.service.api:app --host 0.0.0.0 --port 8000`.
  - Artefacts (`artifacts/`, `data/processed/test_features.parquet`) are **mounted read-only** with `-v`. They are never baked into the image, because the competition data must not be redistributed (DATA_PLAN §1).
  - Secrets come from `--env-file .env`.
- **CI** (`.github/workflows/ci.yml`):
  - on push/PR: ubuntu-latest, setup-python 3.12 (DEC-01);
  - `pip install -c requirements-lock.txt -e ".[dev]"`, `ruff check .`, `ruff format --check .`;
  - `pytest -m "not data and not nli and not llm"`.
  - All CI tests use synthetic fixtures (a 2,000-row synthetic table and a tiny XGBoost trained in `conftest.py`). No Kaggle data or secrets are needed in CI.
  - CI also runs a `docker build`. It does not run the container, because there are no artefacts in CI.

### 8.5 Measuring latency and ₹ per 1,000 letters
- `service/bench.py` runs against a running container. It sends `N_template = 200` and `N_llm = cfg.bench.n_llm` requests, using random rejected test `applicant_id`s. `n_llm` defaults to 100 and is counted in the LLM call budget (BUILD_PLAN §2.1); it may be set lower if the quota is tight.
  - It records client-side wall time with `time.perf_counter`.
  - Server-side stage timings are read back from the audit rows.
  - p50/p95 come from `numpy.percentile`, per path and per stage.
  - The machine spec (CPU, RAM), the network and the date are recorded alongside.
- **What p95 measures (DEC-09 = C).** It is the deployed service as built: **template path**, and **LLM path with rules-only verification**, run separately for the default writer. A Groq run is added only if the budget allows.
  - The verifier stage (`latency_ms_verifier`) is rules only, so it is expected to be small next to the writer call (estimate; measured).
  - MiniCheck's per-letter latency, measured offline in Task 6.4, is reported **separately**, labelled "offline only, not in service p95". It is never added to the service numbers.
- **Cost:**
  - `cost_inr_per_1000 = 1000 × mean_letters[(tokens_in × price_in + tokens_out × price_out) / 1e6] × usd_inr`;
  - "letters" includes retries, and fallbacks still count the LLM call made;
  - `price_in` and `price_out` (USD per 1M tokens) and `usd_inr` live in `configs/default.yaml` under `pricing:`, each with `source_url` and `retrieved_on`. They are filled in at Step 8, from the provider's pricing page and a public exchange-rate source, on the run date.
  - On the free tier the **actual** cost is ₹0. We report both actual and **list-price-equivalent**, which is DEC-13.
  - For the template path, the LLM cost is ₹0 and the compute is reported as CPU-ms only.
  - Both writers are APIs (DEC-08 = B), so each gets the same token-based formula with its own provider's list price, source and date.

### 8.6 Dashboard (Streamlit, `dashboard/app.py`)
- **Gate (D-001):**
  - at startup, `VERIREASON_DASHBOARD_PASSWORD` must be set, otherwise `st.error` and `st.stop()` (fail closed);
  - a password field, compared with `hmac.compare_digest`;
  - `st.session_state["authed"]`.
  - The gate logic is a pure function `check_password(given: str, expected: str | None) -> bool` so that it can be unit-tested.
- **Data access:**
  - `dashboard/data.py` opens SQLite **read-only** (`file:...?mode=ro`, `uri=True`);
  - it also reads `results/stability/*.csv`.
- **Panels** (each traces to O9):
  1. Fallback rate over time: the daily share of `path_used='template'` among rows with `mode='llm'` (the column is in §8.3).
  2. Error types caught: counts of `failed_checks` entries.
  3. Reason distribution: stated `reason_id` and level counts.
  4. Stability heat-map: family × τ → share specific, from `tau_tradeoff.csv`, plus family instability.
  5. Applicant explorer: pick a `letter_id` to see the family SHAP bar chart (from `reasons_json`), the gate decisions (P per family vs τ), the LLM draft, the verdict, the final letter and the raw audit record.
- **Population:** the dashboard is populated by the benchmark plus `service/bench.py --replay 500 --mode template`. **The replay never spends API quota** (R1-06). Both writers are quota-bound, so the replay always uses template mode. Either way it is real service traffic on test applicants, not synthetic rows.
- **Run:** `streamlit run dashboard/app.py`, locally. It is not part of the Docker image, to keep the image small. A README note covers the production path: SSO plus RBAC, as recorded in D-001.

---

## 9. Reproducibility
- **Configs:**
  - `configs/default.yaml` holds all numbers: seeds, split, xgb, grid, policy q, Rashomon n/ε/ranges, τ, k, writer providers and models, temperature, verifier θ, injection sizes, human-eval sizes, bench N and pricing;
  - `configs/taxonomy.yaml`;
  - `configs/protected_terms.yaml`;
  - `configs/letter_template.yaml`;
  - `configs/injection_dev.yaml` and `configs/injection_test.yaml` (disjoint template sets, DEC-10 = A);
  - `configs/verifier_cues.yaml` (advice, polarity, causal and hedging cues, and the unit words for R5).
  - Paths can be overridden by the env vars `VERIREASON_DATA_DIR` and `VERIREASON_ARTIFACT_DIR`, so the same config runs locally and on Colab with Drive.
- **Seeds:**
  - `cfg.seed` (split, tuning);
  - `cfg.rashomon.seed` (perturbation draws);
  - `cfg.inject.seed`;
  - `cfg.human_eval.seed`.
  - Every random call takes an explicit `np.random.Generator` or seed. There is no global state.
- **Artefact versioning:**
  - artefacts live in `artifacts/<kind>/<tag>/`, where `tag = <kind>-v<n>-<git7>`;
  - every folder has a `manifest.json`: `{tag, created_at, git_sha, config_sha256, inputs: {name: sha256}, seed, python, xgboost_version, platform}`;
  - provenance in `reasons.json` and the audit log uses these tags and hashes;
  - `artifacts/CURRENT.json` names the tags the service loads.
- **Environment:**
  - `pyproject.toml` with lower-bound pins;
  - `requirements-lock.txt` is **generated from `pyproject.toml` only**, not from `pip freeze` on Colab (R1-11). The command is `uv pip compile pyproject.toml --universal --all-extras -o requirements-lock.txt`; `--universal` writes platform markers so that one file serves Windows, Linux CI and Colab ([uv resolution docs](https://docs.astral.sh/uv/concepts/resolution/)). `uv` is a dev-time tool only.
  - Installation everywhere uses `pip install -c requirements-lock.txt -e ".[...]"`. On Colab this constrains our packages without fighting Colab's own preinstalled stack.
  - **Python 3.12 everywhere** (DEC-01 = A): `requires-python = ">=3.12,<3.13"` in `pyproject.toml`, with the same version in CI, Docker and on Colab.
  - **Local OS is Windows 11.** Commands are given for PowerShell:
    - the Kaggle token lives at `%USERPROFILE%\.kaggle\kaggle.json` (no `chmod`);
    - Docker mounts use `-v ${PWD}/artifacts:/app/artifacts:ro`;
    - the Step 0 report records "commands verified in PowerShell".
  - Colab now ships a Python 3.12 runtime image ([Colab runtime FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)).
  - XGBoost 3.3.0 requires Python ≥ 3.12 ([3.3.0 notes](https://xgboost.readthedocs.io/en/stable/changes/v3.3.0.html)); XGBoost 3.1.x/3.2.x support older Pythons ([3.1 notes](https://xgboost.readthedocs.io/en/stable/changes/v3.1.0.html)). With 3.12, we pin `xgboost>=3.3,<3.4`, and the exact patch version is written to the lock at Step 0.
- **Colab pattern:** each heavy notebook does this and nothing else:
  1. mount Drive;
  2. `git clone` plus `pip install -e .`;
  3. set env from Colab secrets (Kaggle and LLM keys are never printed);
  4. `python -m verireason.<module> --config configs/default.yaml`;
  5. copy the result files to Drive.
  Notebooks contain no logic.
- **Local pattern:** the same `python -m ...` commands. Small runs use `--sample 5000`.

---

## 10. Security and privacy
- **Secrets:** `KAGGLE_USERNAME`/`KAGGLE_KEY` (or `kaggle.json`), `GEMINI_API_KEY`, `GROQ_API_KEY` (required: DEC-08 = B), `VERIREASON_API_KEYS` and `VERIREASON_DASHBOARD_PASSWORD`.
  - They come only from env or `.env`, which is git-ignored. `.env.example` lists the names with empty values.
  - On Colab they come from the Secrets panel (`google.colab.userdata`).
  - We never log the request headers. A pytest asserts that the test key does not appear in any log record or DB row.
- **Protected attributes:**
  - They are excluded from model inputs (DEC-04 = A).
  - They are stored only in `data/interim/protected.parquet`, which is read by `reasons/audit.py` only. A test asserts that the service package never imports or reads the file.
  - The API rejects protected keys with 422.
  - The `*_SOCIAL_CIRCLE` columns (other people's defaults) are never sayable (C5).
  - Verifier R3 is the last line of defence.
- **Proxy audit:** reported in RESULTS.md and the README. Flagged proxies stay in the model (DEC-04 = A), and the README says this plainly.
- **Prompt safety:** the LLM never sees free text from an applicant. It sees only our own `WriterInput`: labels, tips and placeholders. That removes the main prompt-injection path.
- **Access control:** D-001. The API uses keys and the dashboard uses a password; both fail closed. The audit log is append-only by trigger. The dashboard opens the DB read-only.
- **Data handling:** the Kaggle data and its derivatives at the row level (features, SHAP arrays, letters with applicant ids) are never committed or put in the Docker image. Only aggregate results are committed. Human-eval CSVs use `letter_uid`, not `SK_ID_CURR`.
- **Dependencies:** CI installs from the lock file. We use no unpinned git installs except MiniCheck, which is pinned to a commit hash and lives in the `nli` extra used offline only. It is never in the service image.
- **Third-party processing:** both writers are external APIs (Google, Groq) on free tiers. The Gemini Unpaid Services terms say Google may use submitted content to improve its products, that "human reviewers may read, annotate, and process your API input and output", and "Do not submit sensitive, confidential, or personal information to the Unpaid Services" ([Gemini API terms](https://aistudio.google.com/docs/terms), 2026-12-07). The writers therefore receive only `WriterInput`: family labels, tips, placeholders and a **synthetic letter reference** `letter_ref` (10 random digits from `secrets`, one per applicant). They receive no applicant data, no feature values, no `SK_ID_CURR` and no caller `request_ref`. The mapping stays local: `artifacts/letters/letter_refs.parquet` (batch, git-ignored) and the audit row (service) [CR-02]. A runtime guard before each call and a unit test enforce it. Groq's data-use terms were not checked (UNVERIFIED).

---

## 11. Risks and mitigations
| # | risk | likelihood | impact | mitigation |
|---|---|---|---|---|
| R1 | Colab RAM (~12 GB per third-party guides; Google does not publish limits, [FAQ](https://research.google.com/colaboratory/faq.html)) overflows during installments aggregation or SHAP | M | H | usecols plus float32/int32; instalment groupby then applicant groupby over 7 columns (≈ 381 MB raw arrays, arithmetic); EDA peak 2,849.5 MiB measured; peak RSS logged in Task 1.1 and checked **in week 1**; fallback is Kaggle notebooks (RAM reported as about 29 GB in a 2025 summary, UNVERIFIED) |
| R2 | Colab disconnects or time limits interrupt 40-model training | H | M | resumable training (one file per model, saved to Drive); runtime measured early (Task 1.6) |
| R3 | Free LLM API rate limits: Gemini free-tier quotas changed in 2025–26, and community posts report Flash free tiers as low as about 20 RPD ([forum](https://discuss.ai.google.dev/t/gemini-3-8-flash-free-tier-20-rpd-is-too-limited-for-practical-evaluation/180609), [forum](https://discuss.ai.google.dev/t/do-they-really-think-we-wouldnt-notice-a-92-free-tier-quota/111262); UNVERIFIED); the official page points to per-project limits in AI Studio | H | H | **LLM call budget table** (BUILD_PLAN §2.1); quota measured on day 1 (Task 0.5) with a **decision rule** that triggers DEC-15 if the budget does not fit in 10 days; throttle, backoff and resumable cache; the replay never uses the API; test injections are templates (no calls); 5.5 may close at the 300 floor with background continuation (DEC-12). **v0.4: both writers are now quota-bound (DEC-08 = B).** Groq's free-plan limits are not published (only Developer-plan base limits are, [Groq](https://console.groq.com/docs/rate-limits); UNVERIFIED), and tokens per day may bind before requests. DEC-15 is reframed around both providers |
| R15 | Groq model churn: preview models "may be discontinued at short notice" and the free-plan terms are unpublished | M | M | use a **production** model only (DEC-15 rule); record the exact ID in Task 0.5; cache every letter (resumable); the writer is a config change, so switching to another production Groq model is cheap, but `PROMPT_VERSION`/writer ID changes are logged and the letters are not mixed across models. Writers run at `reasoning_effort = low` for quota (CR-02). Less reasoning can only plausibly raise L, which works against the headline, and can raise the fallback rate; no effort ablation is run, because of quota. |
| R4 | Stability is higher than expected, so U is small and the headline claim fails | M | M (story), L (project) | pre-registered rule (§1.4); report "not supported" honestly; the project still delivers the gate, the verifier and the audit; the README pivots to "the verifier catches X; reasons were stable on this data at ε=…"; the perturbation sensitivity (DEC-06) and ε sweep show whether the result depends on settings |
| R5 | Weak Indian-language output: LLM Hindi/Telugu quality is UNVERIFIED, and rule aliases need translation | M | L (stretch) | the language is a stretch only after Step 9; human check by native readers; the verifier needs `aliases_hi` and protected terms in that language, otherwise letters always go to template in that language; cut first if late |
| R6 | Small human set (150) gives wide CIs and κ unstable | H | M | report Wilson CIs and κ with a bootstrap CI; state the limitation; 50/50 prevalence keeps κ interpretable |
| R7 | Injection-rule circularity inflates recall. **Accepted with DEC-10 = A** (templates only, written by the rule author) | H (now certain to some degree) | H | disjoint dev/test template sets, with test templates committed before any recall is computed; "any check" vs "expected check"; dev vs test gap; **mandatory caveat** in RESULTS and README that test recall is likely an upper bound; the only independent check is natural-letter recall on human-identified errors (small n, Wilson CI) |
| R8 | The online guarantee is rules only (DEC-09 = C), so errors that only MiniCheck catches (e.g. hedging, causal overclaim) reach customers | M | M | measured: "rules alone" recall is reported as the deployed-service figure; the README states the rules-only online guarantee and the offline-only MiniCheck gap per error type; the production path (MiniCheck in the service) is described as future work |
| R9 | Teammate annotator unavailable in Week 5 | M | H (O7) | name the teammate in Week 1; label pack ready early in Step 7; analysis task may close after Step 8 starts (DEC-12) |
| R10 | Rule false alarms (e.g. "single payment", "old account") push the fallback rate up | M | M | allow-phrase list; false-alarm rate measured on clean letters; R3 terms reviewed by Vishnu |
| R11 | Kaggle competition rules restrict use or redistribution (official text not read; secondary summary says no raw redistribution, [source](https://mikenguyen13.github.io/credit_score/appendices/C-datasets.html)) | M | M | Vishnu reads the Rules tab in Step 0 and records it; nothing at row level is committed or shipped |
| R12 | Python/XGBoost version mismatch between local, Colab and Docker | M | M | DEC-01; lock file; CI on the same Python; `manifest.json` records versions |
| R13 | 7-week schedule overrun. After the v0.4 decisions the plan needs **≈ 211 h**. DEC-16 = A (35 h/week × 7 = 245 h) leaves **≈ 34 h (14%)** of buffer, which relies on the 35 h/week holding | M | H | buffer spread mid-plan (BUILD_PLAN §2); overrun >50% on any step triggers a cut decision from the BUILD_PLAN §4 menu; if weekly hours drop, revisit DEC-16 with Vishnu |
| R14 | Verifier false alarms (courtesy sentences, number words, group words) inflate the fallback rate and L_verifier | M | M | claim-sentence scope for the model check; unit-word rule for R5; group aliases allowed in R2; adjudicated precision reported (§7.1) |

---

## 12. DECISIONS
Vishnu answered these on 2026-12-02, on v0.3. The choices are recorded in `docs/DECISIONS.md`. The options and the pros and cons are kept below so that each choice can be defended.
- **Still open:** DEC-11 (Week 6, by design) and DEC-15 (right after Task 0.5, by design; reframed in v0.4).

| DEC | status | choice |
|---|---|---|
| 01 | DECIDED 2026-12-02 | A: Python 3.12 everywhere |
| 02 | DECIDED 2026-12-02 | A: about 14 aggregates |
| 03 | DECIDED 2026-12-02 | A: reject the top 20% PD; 10% as a sensitivity |
| 04 | DECIDED 2026-12-02 | A: exclude the 5 protected attributes from inputs, plus the proxy audit |
| 05 | DECIDED 2026-12-02 | A: ε = 0.005 primary; 0.002 and the bootstrap-CI ε as sensitivity |
| 06 | DECIDED 2026-12-02 | B: seed plus subsample/colsample jitter; seed-only if the buffer allows |
| 08 | DECIDED 2026-12-02 | **B** (not the recommendation): Gemini Flash-tier plus an open model on Groq's free plan; no Ollama/Colab writer |
| 09 | DECIDED 2026-12-02 | **C** (not the recommendation): MiniCheck in offline evaluation only; the live service uses rules only; MiniCheck does not count as an LLM |
| 10 | DECIDED 2026-12-02 | **A** (not the recommendation): templates only, for dev and test; recall is reported with the circularity caveat |
| 11 | open (Week 6) | — |
| 12 | DECIDED 2026-12-02 | B: both exceptions (5.5 closes at 300 letters per writer; 7.5 may close after Step 8 starts) |
| 13 | DECIDED 2026-12-02 | C: both the actual cost and the list-price equivalent |
| 14 | DECIDED 2026-12-02 | B: `REGION_RATING_CLIENT*` stay in the model, in `other` (unsayable, generic wording); the proxy audit reports their association with the protected attributes |
| 15 | open (after Task 0.5) | reframed below |
| 16 | DECIDED 2026-12-02 | A: 35 h/week × 7 (245 h), full scope; the B1–B11 package is **not** applied |

**DEC-01 Python version (before Step 0).** Brief §6 says 3.11. Colab now ships Python 3.12 ([runtime FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)), and XGBoost ≥ 3.3 requires 3.12 ([notes](https://xgboost.readthedocs.io/en/stable/changes/v3.3.0.html)).
- A) 3.12 everywhere. *Pros:* matches Colab, so there is no second interpreter; latest XGBoost. *Cons:* changes the brief's 3.11.
- B) 3.11 everywhere, with XGBoost pinned to 3.2.x. *Pros:* keeps the brief. *Cons:* Colab needs a separate 3.11 env (awkward) or runs a different Python than local, which risks version drift.
- **Recommendation: A.**

**DEC-02 Aggregates (Step 1).**
- A) About 14 aggregates from bureau, previous_application and installments (§4.2). *Pros:* gives the repayment history, prior refusals and existing debt families real features. *Cons:* about 1 more day and the RAM risk R1.
- B) None. *Pros:* simplest. *Cons:* "repayment history" barely exists; the letters will lean on opaque EXT_SOURCE.
- C) A plus POS_CASH, credit_card_balance and bureau_balance. *Pros:* better AUC. *Cons:* 40M+ more rows, a RAM risk, and it drifts toward AUC chasing (a non-goal).
- **Recommendation: A.**

**DEC-03 Approval policy (Step 1).**
- A) Reject the top 20% PD. *Pros:* a simple quantile, as in the brief. *Cons:* arbitrary.
- B) Reject the top 10%. *Pros:* closer to a lender that approves most applicants. *Cons:* about half as many letters to study.
- C) A threshold from an expected-loss rule (needs a loss-given-default assumption). *Pros:* economically motivated. *Cons:* invented loss numbers.
- **Recommendation: A**, with the 10% result reported as a one-line sensitivity.

**DEC-04 Protected-attribute handling (Step 2).**
- A) Exclude the 5 attributes from model inputs and report proxies only. *Pros:* simple; faithful letters. *Cons:* proxies remain.
- B) Use them in the model but never mention them. *Pros:* possibly higher AUC. *Cons:* letters become unfaithful (the true top reason may be unsayable); hard to defend.
- C) A plus dropping features flagged as strong proxies. *Pros:* stronger fairness story. *Cons:* AUC loss; the threshold is arbitrary; it may remove legitimate signal (e.g. employment).
- **Recommendation: A.**

**DEC-05 Rashomon AUC tolerance ε (Step 4).**
- A) 0.005 (brief). *Pros:* as committed. *Cons:* may be larger or smaller than the noise.
- B) 0.002. *Pros:* stricter "equally accurate". *Cons:* may give fewer than 30 models.
- C) Set ε to the half-width of the bootstrap 95% CI of the reference validation AUC. *Pros:* principled. *Cons:* the value is only known after Step 1.
- **Recommendation: A as primary**, with B and C reported as sensitivity (free, re-filter only).

**DEC-06 Perturbation family (Step 4).**
- A) Seed only. *Pros:* the purest "same recipe" story. *Cons:* likely the smallest instability, so the headline result can be framed as a minimum.
- B) Seed plus subsample/colsample jitter (brief). *Pros:* the realistic retraining variation that the brief suggested. *Cons:* the variation is a modelling choice.
- C) B plus a bootstrap of the training rows. *Pros:* also captures data variation. *Cons:* a different question ("different data"), and more instability that the critics will call unfair.
- **Recommendation: B**, with A run as a sensitivity only if the Step 4 buffer allows.

**DEC-08 Writer models (Step 5).**
- A) A Gemini Flash-tier model via the free API (OpenAI-compatible endpoint), plus an open 7–8B instruct model via Ollama on a Colab T4.
- B) Gemini plus an open model hosted on Groq's free plan.
- C) Gemini only.
- *Pros and cons:*
  - A is the brief's recommendation: one API model and one self-hosted model, with no quota on the open model. Cons: Colab GPU time, and model IDs that change.
  - B avoids GPU set-up, but the Groq free model list changes, and the open-model family may collide with the judge.
  - C is simplest but breaks the brief's two-writer comparison.
- Exact model IDs are read from AI Studio and the Ollama library on day 1 (Task 0.5). The current names are UNVERIFIED here.
- **Recommendation: A.**

**DEC-09 Verifier model check (Step 6).**
- A) MiniCheck-Flan-T5-Large: MIT, a different architecture from the writers, local. It is a heavy dependency (torch).
- B) An LLM judge from a third family via the free API. *Pros:* light install. *Cons:* rate limits, circularity risk and non-determinism; **it is a third LLM, against the brief §2 non-goal**, so choosing it means Vishnu relaxes that non-goal.
- Also part of this decision: Vishnu confirms that MiniCheck, a 0.8B grounding classifier and the brief's own "small NLI fact-checker", does **not** count as one of the 2 LLMs.
- C) A, but used only in offline evaluation, not inside the Docker service. Lighter image; the service then relies on rules alone, which is a weaker online guarantee.
- **Recommendation: A**, installed as an optional `nli` extra, with the service image including it only if p95 stays within a budget that Vishnu sets.

**DEC-10 Injection realism (Step 7).**
- A) Templates only, for both dev and test. *Pros:* simplest; exact labels; no extra LLM calls. *Cons:* circular with the rule lexicons (R7), so test recall is likely inflated.
- B) Templates for dev; test rewritten by **the open writer model on Colab** (one of the two writers), with a 5-per-type spot-check, label precision reported, and recall shown "any check" vs "expected check" and per source writer. *Pros:* tests generalisation; **no third LLM**; no API quota. *Cons:* about 3 h of spot-checking; the labels can still be wrong, hence the precision gate.
- C) Templates for dev; test **hand-written** by the teammate (at least 20 per type, 180 in total). *Pros:* no LLM; most realistic; no rewriter circularity. *Cons:* about 6–8 h of the teammate's time (estimate), on top of labelling.
- B needs an open writer to exist (DEC-08 A or B). If DEC-08 = C, the choice is between A and C.
- D third-LLM rewriter: not offered, because it breaks the brief §2 "more than 2 LLMs" non-goal unless Vishnu relaxes it.
- **Recommendation: B.**

**DEC-11 Indian language (stretch, after Step 9).**
- A) Hindi.
- B) Telugu.
- C) None.
- Choose the language that **both annotators read fluently**, because an unverifiable letter must not be claimed.
- **Recommendation:** decide in Week 6, based on the remaining buffer. Default C if the buffer is under 4 days.

**DEC-12 Background-completion exceptions (Steps 5 and 7).** Two tasks wait on external clocks: the API quota for natural letters, and the teammate's labels.
- A) Strict. Step 5 is not done until N = 1,000 letters exist, and Step 7 is not done until the labels are analysed. This may stall the build for days or weeks.
- B) Allow two named exceptions:
  - (i) **Task 5.5** closes at the 300-letter floor per writer. Generation continues in the background up to the target, and Step 7 uses whatever exists when 7.3 runs, with the count recorded.
  - (ii) **Task 7.5** (human-label analysis) closes after Step 8 starts.
  - All other tasks in those steps must be done first.
- **Recommendation: B.** It is an exception to "one step at a time", so it needs Vishnu's explicit OK.

**DEC-14 `REGION_RATING_CLIENT*` (Step 2; new from R1-01).** These are the lender's ratings of the region where the client lives. "Where you live" is a classic geographic proxy.
- A) Keep in `housing_residence` (sayable). *Pros:* faithful if the model uses it. *Cons:* the letter may tell people their region counted against them, which is hard to defend.
- B) Move to `other` (unsayable, generic wording). *Pros:* nothing about geography is said. *Cons:* the honest reason becomes vaguer, and the unsayable audit grows.
- C) Drop from the model (`dropped_columns`). *Pros:* cleanest. *Cons:* a possible small AUC loss, and other features may still proxy region.
- **Recommendation: B**, with the proxy audit reporting its association with the protected attributes. C applies if Vishnu prefers that geography does not drive decisions at all.

**DEC-15 Default writer and quota plan (decided right after Task 0.5; reframed in v0.4 because DEC-08 = B makes *both* writers quota-bound).** `eval.default_writer` decides which writer the headline L_human, the 75 natural human-set letters and the LLM-path benchmark use. The call budget is in BUILD_PLAN §2.1.

**What is known about the quotas.**
- About 1,110 API calls per writer for 1,000 letters, plus 100 for the benchmark on the default writer (estimate).
- **Groq:** the docs publish only the *Developer-plan base* limits. For example, `openai/gpt-oss-120b` has 30 RPM, 1K RPD, 8K TPM and 200K TPD ([Groq rate limits](https://console.groq.com/docs/rate-limits)). **The free-plan limits are not published (UNVERIFIED).** Llama chat models are not in that table at all.
- **Tokens may bind before requests.** At about 1,100 tokens per call (prompt plus output including hidden reasoning; measured once on Groq, CR-02), the full budget of ≈ 1,210 calls ≈ 1.33M tokens. That is about 6.7 days at 200K TPD; N = 1,000 fits the 10-day rule only if TPD ≥ 133K (BUILD_PLAN §2.1).
- **Gemini:** the free limits are read from AI Studio (R3).

**Options.**
- **A) Measured-fit rule.** Task 0.5 measures each provider's real RPD and TPD (AI Studio; the logged-in Groq console limits page, with the `x-ratelimit-*-requests` headers only as a cross-check of RPD, because Groq's token headers report tokens per minute, not per day). Then:
  - `days_p = max(calls_p ÷ RPD_p, tokens_p ÷ TPD_p)`;
  - the **default** is the provider with the smaller `days_p`;
  - each writer runs to N = 1,000, or down to the 300 floor (DEC-12) if `days_p > 10`;
  - Gemini Flash-Lite and a smaller Groq production model are allowed as same-provider fallbacks.
  - *Pros:* uses the data; no money. *Cons:* the human-set writer is chosen by quota, not by quality.
- **B) Fixed default, both at the floor.** Fix `default_writer = gemini`. Both writers stop at **N = 300** (≈ 330 calls each), and the benchmark is cut to 50 LLM calls.
  - *Pros:* fits over 10 days at about 38 RPD for the default writer (330 + 50 benchmark calls) and about 33 RPD for the other (330 calls); simple. *Cons:* wider CIs on natural-error and adjudication rates; the comparison between the two writers is weaker.
- **C) A paid tier for the default writer** (Gemini paid, or the Groq Developer plan). The second writer stays on its free plan.
  - *Pros:* fast and predictable; N = 1,000 for the headline writer. *Cons:* **real money, which needs Vishnu's OK** (CLAUDE.md "paid API"); cost becomes non-zero (DEC-13 reports it).
- **Recommendation: A**, falling back to B if neither provider fits 10 days at N = 1,000. C only if Vishnu wants it.

**Family-collision check (DEC-08 note).**
- Groq's **production** text models are Meta Llama 3.x (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`) and OpenAI `gpt-oss-20b/120b`; Qwen and MiniMax are preview only and "may be discontinued at short notice" ([Groq models](https://console.groq.com/docs/models)).
- The only checker is **MiniCheck**, fine-tuned from Google's Flan-T5 and used offline. DEC-10 = A means no LLM rewriter, and there is no LLM judge. **A Llama or gpt-oss writer therefore collides with nothing.**
- MiniCheck (Flan-T5) and the Gemini writer are both from Google but are separate model lineages with no shared weights. The README notes this, and recall is reported per writer so that any difference is visible.
- **Rule:** the Groq writer must be a *production* model (not preview), and it is recorded by exact ID in Task 0.5.

**DEC-16 Hours vs scope (before Step 0; from R1-09, revised for R2-01).** *Decided A.* After the v0.4 decisions, the plan needs **≈ 211 h**, leaving a buffer of **≈ 34 h (14%)** at 245 h (BUILD_PLAN §2). The text below is the v0.3 analysis, kept for the record: the plan needed about **216 h** (BUILD_PLAN §2). That includes 3 h of teaching per step and about 13.5 h of Vishnu's manual work (adjudication and labels).
- A) Vishnu confirms **≥ 35 h/week for 7 weeks** (245 h). *Pros:* full scope, buffer ≈ 29 h (12%). *Cons:* a heavy load alongside final-year coursework.
- B) **30 h/week for 7 weeks** (210 h) **with the cut package B1–B11** (BUILD_PLAN §4), which saves about 28 h and gives a buffer ≈ 22 h (10.5%).
  - *Pros:* fits the brief's 7 weeks.
  - *Cons:* each item weakens a named objective. The worst are B4 (`applicant_id`-only API, weakens O8), B5 (template-only test injections, weakens O6), B10 (single writer, weakens O5/O6) and B11 (teaching cut to 2 h on four light steps, weakens the "understand" goal).
- C) **8 weeks at 30 h/week** (240 h). *Pros:* full scope, buffer ≈ 24 h (10%). *Cons:* changes the brief's 7-week constraint.
- **Rule:** if neither A nor C can be confirmed honestly, **B is mandatory**, and the cuts B1–B11 are recorded in DECISIONS.md before Step 0. Vishnu may swap items within B only if the total saved stays at or above 27 h.
- **Recommendation: A if it is honest about Vishnu's time, otherwise C, otherwise B.**

**DEC-13 Cost reporting basis (Step 8).**
- A) Actual cost only (₹0 on the free tier). Honest but uninformative.
- B) List-price equivalent only. Informative, but hides that we paid nothing.
- C) Both, with the price source and date.
- **Recommendation: C.**

(DEC-07 is intentionally unused. τ = 0.8 is a slide commitment, not an open decision; the sweep reports alternatives.)

---

## 13. Review response

### Round 1 (`docs/reviews/architecture-round-1.md`)
All 15 accepted, none rejected.

| finding | severity | decision | change made |
|---|---|---|---|
| R1-01 | BLOCKER | accepted | `DEF_*`/`OBS_*_SOCIAL_CIRCLE` moved from `repayment_history` to unsayable `other`, with a taxonomy test that no `*_SOCIAL_CIRCLE` column is sayable (C5). Opaque families now have `coarse_group: null` and fall straight to generic when unstable (C5, C10 test, §5.3 pseudocode, §5.4). Step 2 sign-off now includes "every coarse label truly describes every member". `REGION_RATING_CLIENT*` became new **DEC-14**. BUILD_PLAN 2.1 and 4.4 updated. |
| R1-02 | MAJOR | accepted | All 75 natural human-set letters now come from `eval.default_writer` (new **DEC-15**). U_ci is a bootstrap over Rashomon members (`bootstrap_members`, C9). The primary setting is fixed in advance, with a verdict at every τ and ε and a "sensitive to settings" flag. U ("any of top-3") is justified as the letter-level analogue of L; U1 is secondary. The third outcome is renamed "inconclusive" (§1.4, §7.4). The optional U − L bootstrap is not added, because the non-overlap rule plus the grid already settles the verdict (simplicity). |
| R1-03 | MAJOR | accepted | "400 clean" dropped. False alarms are now human-set specificity plus adjudication of up to 100 failing natural letters per writer, giving `precision_natural` and `L_verifier_adj` (§7.1). θ is tuned on dev injections plus a dev clean pool from a separate dev applicant partition (§6.3). The model check is scoped to claim sentences using a cue list (§6.3). R5 number words count only before a unit word. R2 allows the group alias of a stated specific family's own group. Tests added (C14). |
| R1-04 | MAJOR | accepted | R1 generalised to `missing_reason` (all stated reasons, detail top/non-top). New injection type `omitted_secondary_reason` (C17, §6.4, guidelines with 9 types). |
| R1-05 | MAJOR | accepted | Spot-check of 5 per type (45 in total); label precision per type; recall reported only with a caveat if label precision < 0.8; recall "any check" vs "expected check" (§6.4). The rewriter is now the open writer model on Colab, so there is no third LLM and no API quota is used. §1.3 now says "at most 2 LLMs in total". DEC-10 rewritten with an explicit no-third-LLM framing and a hand-written option C. DEC-09 option B flagged as a third LLM. |
| R1-06 | MAJOR | accepted | LLM call budget table (BUILD_PLAN §2.1). Decision rule in Task 0.5, leading to **DEC-15** (Flash-Lite, open writer as default, or paid with OK). The replay uses template mode or the open writer, never the API. The test rewriter runs on Colab. DEC-12 extended so 5.5 can close at the 300 floor with background continuation. |
| R1-07 | MAJOR | accepted | All four type combinations covered: \|ρ\|, η both ways, Cramér's V. MI was removed rather than added to, which is simpler. Flagging uses an absolute threshold `assoc_flag = 0.3`, with top-k kept for display only. A planted categorical-proxy test was added (C7, Task 2.2). `scipy` is declared (already a scikit-learn dependency). |
| R1-08 | MAJOR | accepted | The `features` input is replaced by `application` with raw fields plus the aggregates. The service runs the same `build_application_features` and the new `apply_schema`. Every required key must be present (null allowed), otherwise 422. `n_null_fields` and `n_unseen_categories` are audited. A 100-row parity test was added (§8.1, C2, Task 8.3). |
| R1-09 | MAJOR | accepted | Teaching is now 3 h per step. The schedule was recomputed at about 207 h. Buffer is spread: 5 h after S4, 5 h after S7, the rest at the end. The infeasibility at 30 h/week is put to Vishnu as **DEC-16**, rather than silently cutting scope (BUILD_PLAN §2, §4). |
| R1-10 | MINOR | accepted | `stability: float \| None`. `request_ref` added, with `applicant_id` nullable (C11, §8.3). `mode` column added. HEALTHCHECK now uses python urllib (§8.4). |
| R1-11 | MINOR | accepted | The lock is generated by `uv pip compile pyproject.toml --universal`, and install is `pip install -c` (§9). Windows/PowerShell specifics added (§9, DATA_PLAN §1.4, BUILD_PLAN 0.4). |
| R1-12 | MINOR | accepted | The annotator bias is stated in the README. κ of each annotator vs consensus is reported. Verifier precision is reported separately on the natural subset (§7.3). |
| R1-13 | MINOR | accepted | `language: Literal["en"]` everywhere. `label_local`, `label_hi` and the request `language` field are removed until Task 5.6 (C11, C12, §8.1). |
| R1-14 | SUGGESTION | accepted | The set is called "retraining-variation set (lower bound)". `n_excluded_by_eps` is reported. Tuning-grid models within ε are used as a free sensitivity. The choice that approving models still count is stated with its reason (§4.5). |
| R1-15 | SUGGESTION | accepted | Path-dependent TreeSHAP is named, with an optional one-off `shap.TreeExplainer` cross-check (C6, Task 3.1). The Docker image uses `xgboost-cpu`, at the same version, per the XGBoost install guide (§8.4). Note: the install guide I fetched states "drastically smaller disk footprint" but does not mention `nvidia-nccl`, so the image size will be *measured* rather than the NCCL claim repeated. |

### Round 2 (`docs/reviews/architecture-round-2.md`)
Both accepted, none rejected.

| finding | severity | decision | change made |
|---|---|---|---|
| R2-01 | MAJOR | accepted | The arithmetic is fixed. v0.2's "≈ 8 h / ≈ 11 h" was wrong; it was 6 h and 9 h. The missing manual hours are now in the BUILD_PLAN hours table: dev-clean adjudication of 100 letters ≈ 2.5 h; eval adjudication of up to 200 letters ≈ 5 h (was 2 h); Vishnu's 150 human-eval labels ≈ 4 h, at about 1.5 min per letter (estimate). The total is now ≈ 216 h. DEC-16 B is rewritten as a sized package B1–B11 (BUILD_PLAN §4), each item with hours saved and the objective it weakens. It saves ≈ 28.5 h, giving a buffer of ≈ 22 h (10.5%) at 210 h. If A or C cannot be confirmed honestly, B is mandatory and is recorded in DECISIONS.md before Step 0 (DEC-16, R13). New buffers: A ≈ 29 h (12%), C ≈ 24 h (10%). |
| R2-02 | MAJOR | accepted | Calibration is now four strictly ordered sub-steps, stated as acceptance criteria: (1) adjudicate dev-partition letters to build the dev-clean pool; (2) tune θ, freeze it, bump `verifier_version`; (3) re-verify the eval partition; (4) sample and adjudicate eval failures. A test checks that `sample_failures` refuses verdicts from a non-frozen `verifier_version` (§6.3, §7.1). Template letters are removed from the θ pool. **One related fix the review did not flag:** in v0.2, θ tuning (6.6) needed the dev injections, but those were only built later in 7.1. I fixed the order with the smallest move: the dev injectors become Task 6.6 (end of Step 6), and the calibration becomes Task 7.1 (start of Step 7). That keeps both steps at about 4 days; putting both tasks in Step 6 would have made it about 35 h. |

### Round 3: APPROVED (v0.3)

### Round 4 (`docs/reviews/architecture-round-4.md`): APPROVED v0.4 with 3 MINOR findings, fixed in v0.4.1 (wording only, no design change)
| finding | severity | decision | change made |
|---|---|---|---|
| R4-01 | MINOR | accepted | BUILD_PLAN: the Step 7 header now reads "est. 32 h; 23 h before Step 8, 9 h after under DEC-12", and the Step 8 header "est. 21 h". The Step 7 goal bullet now says "on a held-out template set (upper bound, DEC-10 A)", and the teacher bullet "why template recall is an upper bound". |
| R4-02 | MINOR | accepted | §6.3, the §7 caveat list and R7 reworded: the only independent check is verifier recall on human-identified errors in the 75 natural letters (n = consensus errors, with a Wilson CI), and it is small. The injected human-set letters inherit the circularity. That figure is now an explicit output of `verifier_vs_humans.json` (§7 table, BUILD_PLAN 7.5). |
| R4-03 | MINOR | accepted | Task 0.5, the §2.1 rule and DEC-15 A: Groq RPD and TPD are read from the logged-in console limits page. The `x-ratelimit-*-requests` headers are only a cross-check of RPD, because the token headers report tokens per minute. DEC-15 B now says about 38 RPD for the default writer and about 33 for the other. |

### v0.4: Decisions applied (no review findings)
This version contains no review findings. It applies Vishnu's answers recorded in `docs/DECISIONS.md` (2026-12-02), with the smallest consistent changes.

| DEC | choice | where it changed the design |
|---|---|---|
| 01 | Python 3.12 | §8.4, §9 (pin `>=3.12,<3.13`, `xgboost>=3.3,<3.4`), BUILD_PLAN 0.1/0.4 |
| 02–06 | recommended options | "pending" labels replaced with "decided" (C2, C4, C7, §4.5); no design change |
| 08 = B | Gemini plus a Groq-hosted open model | C13 (Groq OpenAI-compatible endpoint; no Ollama or Colab writer); §8.5 cost; R3 and new R15; DEC-15 reframed; BUILD_PLAN 5.4 replaced, §2.1 budget |
| 09 = C | MiniCheck offline only | C15, C16 (service rules-only; evaluation `force_all`); §8.4 image without torch; §8.5 p95 is rules-only, with MiniCheck latency reported separately; R8 rewritten; README caveat (§7) |
| 10 = A | templates only | §6.3 (circularity accepted, with partial mitigation: disjoint dev/test template sets frozen before recall); §6.4 (no rewriter, no spot-check); §7 caveats; R7; BUILD_PLAN 7.2 rewritten |
| 12, 13 | recommended | no change (already designed this way) |
| 16 = A | 35 h/week × 7 | hours ≈ 211 h, buffer ≈ 34 h (14%); B1–B11 not applied (kept only as an overrun menu) |
| 15 | still open | reframed for two quota-bound writers (§12) |
| 14 = B | `REGION_RATING_CLIENT*` → `other` | C5 table and sign-off (c); DATA_PLAN §3.1; BUILD_PLAN Step 2 (2.1 mapping test, 2.2 reports their association) |
| 11 | still open | Week 6 |

---

## 14. Changelog
| version | date | change |
|---|---|---|
| v1.2 | 2026-12-07 | CR-02 (`docs/architecture/CR-02-writer-reasoning-tokens.md`, rev 3), approved as D-008. (1) Writer token cap for reasoning models: per-provider `max_tokens: 1200`, `reasoning_effort: low`; Groq cap-hit 400 (incl. empty `failed_generation`) → `length`, tokens charged as a flagged estimate; `gen_settings` cache guard; headroom rule up to 2,400. (2) Privacy: one synthetic 10-digit `letter_ref` per applicant (`letter_refs.parquet`, exclusive create, append-only), stored-ref rule, runtime guard, audit column `letter_ref`; Gemini terms cited. Edited §1.4, C11, C13, C14 tests, §6.1, §8.3, §10, §11 R15. |
| v1.1 | 2026-12-05 | CR-01 (`docs/architecture/CR-01-installment-aggregates.md`), approved as D-005: the 4 INST_* aggregates are computed per instalment (key SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) instead of per payment row, with a shortfall tolerance of max(1e-6 × due, 1 currency unit); no-payment instalments are unknown (known limitation); `features.schema_version` 2. Edited §4.2 and the §11 R1 mitigation. No change to the taxonomy, families or letter wording. |
| v1.0 | 2026-12-03 | Frozen by Vishnu (content = v0.4.1). |
| v0.4.1 | 2026-12-02 | Round-4 MINOR fixes (wording only): R4-01 stale Step 7/8 text; R4-02 "only independent check" caveat plus the natural-subset recall (n, Wilson CI) in `verifier_vs_humans.json`; R4-03 Groq TPD read from the console, and DEC-15 B ≈ 38/33 RPD. |
| v0.4 (note) | 2026-12-02 | DEC-14 = B applied (it had been omitted from the decision log): `REGION_RATING_CLIENT*` go in `other` (unsayable), with their association reported in the proxy audit; DEC-11 and DEC-15 remain open. |
| v0.4 | 2026-12-02 | Applied Vishnu's DECISIONS (01–06, 08–10, 12, 13, 16). Groq replaces the Ollama/Colab writer; the service is rules-only, with MiniCheck offline; injections are templates only (disjoint dev/test sets) with circularity caveats; Python 3.12 pin; DEC-15 reframed for two quota-bound writers; new risk R15 (Groq model churn and unpublished free limits); hours ≈ 211 h, buffer ≈ 34 h under DEC-16 A. |
| v0.3 | 2026-12-02 | Round-2 review: R2-01 (hours ≈ 216 incl. manual work; DEC-16 B = sized cut package B1–B11; B mandatory if A/C not honestly confirmable) and R2-02 (ordered calibration with frozen `verifier_version`; dev-clean pool from dev-partition adjudication; dev injectors moved to Task 6.6, calibration to Task 7.1). |
| v0.2 | 2026-12-02 | Round-1 review: all 15 findings accepted (see §13). Taxonomy fix for social-circle and opaque fallback; member-bootstrap U_ci and settings grid; adjudication-based false alarms; `missing_reason` and `omitted_secondary_reason`; no third LLM; LLM call budget; proxy audit with ρ/η/V; raw-field API with a shared feature path; 3 h teaching per step; uv lock; English-only schemas; `xgboost-cpu` image. New DEC-14, DEC-15, DEC-16; DEC-10 and DEC-12 rewritten. |
| v0.1 | 2026-12-02 | First full draft for review round 1. New relative to the brief: Python 3.12 raised as DEC-01; native `pred_contribs` instead of the `shap` package; unsayable audit moved from Step 2 to Step 3 (needs SHAP); pre-registered headline rule; dev/test injection split; three-level gate wording; DEC-12 and DEC-13 added. |
