# VeriReason results

Every number here must come from a run whose command and output are in a step report. A cell that says **PENDING REAL RUN** has not been run yet; do not fill it by hand. Sections for other steps are added when those steps run (Task 10.1 consolidates them).

---

## Lawful reasons (Step 2: ARCHITECTURE C5, C7; DEC-04 = A, DEC-14 = B)

**Status: PENDING REAL RUN** (`notebooks/03_audit.ipynb`, i.e. `python -m verireason.reasons.audit --config configs/default.yaml`). Source files: `results/audit/proxy_audit.csv`, `results/audit/proxy_summary_by_family.csv`, `results/audit/recoverability.json`. Report: `docs/steps/step-02-report.md`.

**Taxonomy sign-off (Vishnu): PENDING.** See the checklist in the step report.

### Setup
- The 5 protected attributes (`CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS`) are **not model inputs** (DEC-04 = A). The audit asks whether the remaining 132 features stand in for them.
- Sample: `audit.sample_rows` = 50,000 applicants, stratified on TARGET, seed `cfg.seed`.
- One association measure in [0, 1] per (feature, protected attribute) pair, chosen by type: |Spearman ρ| (numeric × numeric), correlation ratio η on ranks (categorical × numeric, either way round), Cramér's V (categorical × categorical, bias-uncorrected). Missing categories count as their own category; missing numbers are dropped pair by pair.
- Protected classes with fewer than `audit.min_class_rows` = 50 rows in the sample (e.g. `CODE_GENDER = "XNA"`) are dropped from both the pairwise audit and recoverability, and listed (`dropped_classes`). One stray row would otherwise deflate V by up to 1/√2. Dropped classes in the real run: PENDING REAL RUN.
- **Flag rule:** value ≥ `audit.assoc_flag` = 0.3 (an absolute strength).
- Flagged proxies are **reported, not dropped** (DEC-04 = A).

### Table 1: flagged pairs (value ≥ 0.3)
| feature | family | protected attribute | measure | value |
|---|---|---|---|---|
| PENDING REAL RUN | | | | |

### Table 2: `REGION_RATING_CLIENT*` vs the protected attributes (DEC-14 = B)
These two columns stay in the model, in the unsayable `other` family; this table reports their association.

| feature | protected attribute | measure | value | flagged |
|---|---|---|---|---|
| REGION_RATING_CLIENT | CODE_GENDER | η | PENDING REAL RUN | |
| REGION_RATING_CLIENT | DAYS_BIRTH | \|ρ\| | PENDING REAL RUN | |
| REGION_RATING_CLIENT | NAME_FAMILY_STATUS | η | PENDING REAL RUN | |
| REGION_RATING_CLIENT | CNT_CHILDREN | \|ρ\| | PENDING REAL RUN | |
| REGION_RATING_CLIENT | CNT_FAM_MEMBERS | \|ρ\| | PENDING REAL RUN | |
| REGION_RATING_CLIENT_W_CITY | CODE_GENDER | η | PENDING REAL RUN | |
| REGION_RATING_CLIENT_W_CITY | DAYS_BIRTH | \|ρ\| | PENDING REAL RUN | |
| REGION_RATING_CLIENT_W_CITY | NAME_FAMILY_STATUS | η | PENDING REAL RUN | |
| REGION_RATING_CLIENT_W_CITY | CNT_CHILDREN | \|ρ\| | PENDING REAL RUN | |
| REGION_RATING_CLIENT_W_CITY | CNT_FAM_MEMBERS | \|ρ\| | PENDING REAL RUN | |

### Table 3: proxies by family
| family | sayable | n features | flagged pairs | flagged features | strongest pair (feature, attribute, value) |
|---|---|---|---|---|---|
| repayment_history | yes | 5 | PENDING REAL RUN | | |
| existing_debt | yes | 4 | PENDING REAL RUN | | |
| recent_credit_applications | yes | 8 | PENDING REAL RUN | | |
| prior_refusals | yes | 3 | PENDING REAL RUN | | |
| loan_vs_income | yes | 7 | PENDING REAL RUN | | |
| income_level | yes | 2 | PENDING REAL RUN | | |
| employment_stability | yes | 4 | PENDING REAL RUN | | |
| assets | yes | 3 | PENDING REAL RUN | | |
| documents_verification | yes | 28 | PENDING REAL RUN | | |
| housing_residence | yes | 56 | PENDING REAL RUN | | |
| credit_bureau_score | no (opaque) | 3 | PENDING REAL RUN | | |
| other | no (opaque) | 9 | PENDING REAL RUN | | |

### Table 4: recoverability (small XGBoost: protected attribute ← all 132 features)
Held-out share `audit.recoverability.valid_share`. AUC 0.5 or R² 0 means "not recoverable". This is a reported fact, not a gate.
- The 95% interval is a bootstrap of the held-out rows (200 resamples, no refit). It shows which-rows noise only, so it understates the full uncertainty.
- Baselines: the majority share for classes, and the R² of predicting the training mean for numbers.
- The multiclass rows also get a per-class AUC in `recoverability.json`.

| protected attribute | task | metric | value [95% CI] | baseline | per-class AUC | dropped rare classes |
|---|---|---|---|---|---|---|
| CODE_GENDER | PENDING REAL RUN | | | | | |
| DAYS_BIRTH | regression | R² | PENDING REAL RUN | | n/a | |
| NAME_FAMILY_STATUS | PENDING REAL RUN | | | | | |
| CNT_CHILDREN | regression | R² | PENDING REAL RUN | | n/a | |
| CNT_FAM_MEMBERS | regression | R² | PENDING REAL RUN | | n/a | |

Runtime and peak RSS of the run: PENDING REAL RUN.

### How to read this
- An association is not a cause, and a flag is not a verdict: it says the feature carries information about a protected attribute, so a letter citing its family may indirectly reflect that attribute.
- |ρ| only sees monotone relations. η sees differences in group means (of ranks), not differences in spread or shape. V sees any pattern between categories.
- Bias-uncorrected V and η rise slightly with the number of categories by chance alone; at 50k rows this chance level is far below 0.3, so it cannot create a flag on its own.
- Recoverability can be high even when no single pair is flagged, because many weak proxies add up.

---

## Reasons and unsayable audit (Step 3: ARCHITECTURE C6, C7, C11; objectives O2, O3)

**Status: PENDING REAL RUN** (`notebooks/04_reasons.ipynb`, i.e. `python -m verireason.reasons.engine --config configs/default.yaml` then `python -m verireason.reasons.audit --unsayable --config configs/default.yaml`). Source files: the engine's printed JSON and `artifacts/reasons/<tag>/manifest.json`; `results/audit/unsayable.json`; `results/reasons/family_top1.csv`. Report: `docs/steps/step-03-report.md`.

### Setup
- Family SHAP comes from XGBoost's native `pred_contribs` (path-dependent TreeSHAP, log-odds), summed per taxonomy family, for every **rejected test** applicant under the 20% policy.
- The reasons are **ungated**: the top 3 families with SHAP > 0, all at level `specific`, with `stability = null`. Opaque families (`credit_bureau_score`, `other`) keep their own vague label and no tips. The stability gate comes in Step 4.
- The percentages below are out of all rejected test applicants.

### Table 5: engine run
| quantity | value |
|---|---|
| rejected test applicants (`n_rejected`) | PENDING REAL RUN |
| max additivity error (tolerance 1e-3) | PENDING REAL RUN |
| applicants with 1 / 2 / 3 stated reasons | PENDING REAL RUN |
| generic-only (no positive family) | PENDING REAL RUN |
| runtime, peak RSS | PENDING REAL RUN |

### Table 6: unsayable audit (O3)
| quantity | value |
|---|---|
| % whose #1 reason is opaque (`pct_top1_opaque`) | PENDING REAL RUN |
| % with an opaque family in the top 3 (`pct_any_top3_opaque`) | PENDING REAL RUN |
| % whose #1 reason is `other` (`pct_top1_other`) | PENDING REAL RUN |

### Table 7: family share of the #1 reason (O2, `family_top1.csv`)
| family | sayable | n top-1 | % top-1 |
|---|---|---|---|
| PENDING REAL RUN | | | |
