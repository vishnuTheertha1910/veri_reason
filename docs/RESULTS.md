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

---

## Stability of reasons (Step 4: ARCHITECTURE C8-C10, §1.4, §4.5, §5.3; objective O4)

**Status: PENDING REAL RUN** (`notebooks/05_rashomon.ipynb`, i.e. `python -m verireason.model.rashomon`, then `python -m verireason.reasons.stability --compute-shap`, `python -m verireason.reasons.stability`, `python -m verireason.reasons.engine --gated` and `python -m verireason.reasons.stability --sweep`, each with `--config configs/default.yaml`). Source files: `artifacts/rashomon/<tag>/set.json`, `candidates.csv` (copy: `results/stability/rashomon_set.csv`), `shap.json`; `results/stability/summary.json`, `family_instability.csv`, `tau_tradeoff.csv/.png`, `eps_sensitivity.csv`, `grid_sensitivity.json`. Report: `docs/steps/step-04-report.md`.

### What the model set is
This is a **retraining-variation set; a lower bound**. Every model uses the reference model's tuned recipe and differs only in its random draws: the seed, `subsample` ~ U[0.7, 0.9] and `colsample_bytree` ~ U[c − 0.1, c + 0.1] (DEC-06 = B). Different hyperparameters or model families would be at least as different, so the instability below is a lower bound on the instability across all near-equally-accurate models. The tuning-grid sensitivity (Table 11) adds models with other hyperparameters.

- Selection (DEC-05): keep every candidate with validation AUC ≥ best − ε, ε = 0.005. Candidate 0 is the deployed reference model itself.
- P[i, f] = the share of the set's models (the reference included) that put family f in applicant i's top-3 positive families. A model counts whether or not it would itself reject applicant i; whether it would reject is reported separately (multiplicity).
- "Unstable" means P < τ (τ = 0.8; P = τ is stable). It means an equally good model would rank the reason differently. **It does not mean the reason is false.**
- The CIs are a 95% percentile bootstrap over the **models** (1,000 resamples), not a Wilson interval over applicants (R1-02): the reference's top-3 mask is fixed; all M models, the reference included, are resampled.
- **Interval rule (D-006, fixed before any real run):** the percentile CI is reported as is. The **verdict interval** is the hull [min(U_lo, U), max(U_hi, U)], so the point estimate is always inside it. The bootstrap mean and bias (mean − U) are reported next to it. The same applies to U1.

### Table 8: the set (CHECKPOINT 4-A)
| quantity | value |
|---|---|
| candidates trained | PENDING REAL RUN |
| members within ε = 0.005 | PENDING REAL RUN |
| `n_excluded_by_eps` | PENDING REAL RUN |
| reference in the set | PENDING REAL RUN |
| reference validation AUC [95% bootstrap CI] | PENDING REAL RUN |
| members' test AUC (min–max) | PENDING REAL RUN |
| training runtime, peak RSS | PENDING REAL RUN |
| SHAP batch runtime, peak RSS | PENDING REAL RUN |

### Table 9: stability at the primary setting (τ = 0.8, ε = 0.005, k = 3)
| quantity | value |
|---|---|
| rejected test applicants (n) | PENDING REAL RUN |
| **U**: share with ≥ 1 unstable reason in the top 3 [95% percentile CI] [verdict hull] (bootstrap mean, bias) | PENDING REAL RUN |
| U1: share whose #1 reason is unstable [CI] [hull] (mean, bias) | PENDING REAL RUN |
| % whose #1 family is shared by fewer than half the models | PENDING REAL RUN |
| mean top-3 Jaccard vs the reference | PENDING REAL RUN |
| borderline (applicant, family) pairs, \|P − τ\| ≤ 0.06 | PENDING REAL RUN |
| multiplicity: % of reference-rejected also rejected by every model / approved by at least one | PENDING REAL RUN |
| gated letters: reasons stated specific / coarse / generic | PENDING REAL RUN |

### Table 10: τ trade-off (`tau_tradeoff.csv`)
`pct_reasons_specific` counts opaque families stated at level `specific` (their label is already vague); `pct_reasons_specific_sayable` counts sayable families only.

| τ | U [CI] [hull] (mean, bias) | U1 [CI] [hull] (mean, bias) | % reasons specific | % specific (sayable) | % letters generic only | expected false specific | % top-1 specific |
|---|---|---|---|---|---|---|---|
| 0.5 | PENDING REAL RUN | | | | | | |
| 0.6 | PENDING REAL RUN | | | | | | |
| 0.7 | PENDING REAL RUN | | | | | | |
| 0.8 | PENDING REAL RUN | | | | | | |
| 0.9 | PENDING REAL RUN | | | | | | |
| 1.0 | PENDING REAL RUN | | | | | | |

### Table 11: ε and tuning-grid sensitivity (`eps_sensitivity.csv`, `grid_sensitivity.json`)
A member-bootstrap CI over fewer than 10 models carries almost no information: for any set with n models < 10 (likely the in-ε grid models), read the CI as **not meaningful** and look at n (review R1-07).

| set | n models | n excluded by ε | reference in set | U [CI] [hull] (mean, bias) | U1 [CI] [hull] (mean, bias) |
|---|---|---|---|---|---|
| ε = 0.002 | PENDING REAL RUN | | | | |
| ε = 0.005 (primary) | PENDING REAL RUN | | | | |
| ε = 0.01 | PENDING REAL RUN | | | | |
| ε = bootstrap-CI half-width of the reference val AUC (DEC-05) | PENDING REAL RUN | | | | |
| in-ε tuning-grid models only | PENDING REAL RUN | n/a | | | |
| members + in-ε grid models | PENDING REAL RUN | n/a | | | |

### How to read this
- The verdict of the pre-registered test (§1.4) needs L from Step 7; it is not computed here.
- U uses the same letter-level unit as L: a letter counts if **any** of its reasons is unstable.
- With M ≈ 40 models, each P is a vote out of 40; its standard error near 0.8 is about 0.063 (arithmetic), which is why borderline pairs are counted and why the CI is over models.
- A percentile bootstrap of a thresholded quantity like U can be off-centre: on synthetic data the point estimate sat just outside its own CI (Step 4 report). That is why the verdict uses the hull (D-006): it is never narrower than the CI and always contains U, so it can only make the verdict more cautious. A large |bias| flags a setting where the CI is lopsided.

## Verifier (Step 7: ARCHITECTURE §7.1-7.2; objective O6)

All numbers are PENDING. They need the Colab MiniCheck scores and Vishnu's adjudication, and come from `results/eval/{theta_tuning.csv, adjudication.json, recall_by_type.csv, natural_fail.csv}` at the frozen `verifier_version`.

| what | value |
|---|---|
| θ (model check), frozen version | PENDING |
| Raw L_verifier, Groq (eval letters, Wilson CI) | PENDING |
| Adjudicated precision, Groq (n ≤ 30, Wilson CI) | PENDING |
| L_verifier_adj, Groq | PENDING |
| Gemini (small sample, D-012) | PENDING |
| Test recall per type: rules alone (**deployed service**) and combined (**offline only**) | PENDING |

Caveats that always go with these numbers:
- **Rules-only service (DEC-09 = C).** The deployed service runs the 8 rules only. MiniCheck figures describe an offline configuration.
- **Template recall (DEC-10 = A).** The test errors are templates written by the rule author, so recall is likely an upper bound for real LLM errors. The only independent recall is on human-found errors in the natural letters, and its n is small.

## Human evaluation (Step 7.5: ARCHITECTURE §7.3; objective O7; D-012, D-013)

All numbers are PENDING the labels. The pack has 50 letters:
- 25 natural Groq eval letters;
- 25 test injections, 2–3 per type.

| what | value |
|---|---|
| L_human: Groq natural letters with a human-found error (n = 25, Wilson CI) | PENDING |
| Intra-rater κ, pass 1 vs pass 2 (n = 25, bootstrap CI) and raw agreement | PENDING |
| Verifier vs labels: natural-subset recall (n = human-found errors, Wilson CI) and specificity | PENDING |
| Injected letters the labeller missed | PENDING |

**Single-annotator limitation (D-013).** One person (Vishnu) labelled every letter. Consensus means his first-pass labels. The κ is **intra-rater** (test–retest, at least 7 days apart, on 25 letters): it measures consistency, not correctness. A single annotator's labels carry one person's bias, and both passes share it. Vishnu also wrote the rules and the injection definitions, so he is not a blind annotator.

## Headline (ARCHITECTURE §1.4)

**Pre-registered before any labelling (review R1-06).** The table below is the §1.4 rule applied to every possible count k of erroneous letters among the n = 25 natural Groq letters. It uses the committed Step 4 results: U hull = [0.354, 0.377] at the primary setting, and the τ sweep and ε list. It was computed by the Step 7 round-1 script shown in `docs/steps/step-07-report.md`. No label exists yet.

| k of 25 | L_human Wilson 95% | verdict at the primary setting | sensitive to settings? |
|---|---|---|---|
| 0 | [0.000, 0.133] | supported | no |
| 1–4 | [0.007, 0.195] … [0.064, 0.347] | supported | yes (τ = 0.5 for k = 1, up to τ = 0.5–0.7 for k = 3–4) |
| 5–14 | [0.089, 0.391] … [0.371, 0.733] | inconclusive | yes |
| 15–21 | [0.407, 0.766] … [0.653, 0.936] | not_supported | yes (τ = 0.9 and/or 1.0) |
| 22–25 | [0.700, 0.958] … [0.867, 1.000] | not_supported | no |

So, with n = 25, "supported" needs k ≤ 4, and for any k from 1 to 4 the verdict will be flagged "sensitive to settings". That follows from the small n (D-012). It is not a surprise to be explained after the fact.

**θ provenance (R1-07).** θ is the argmax of Youden J over the dev inputs whose sha256 values are stamped in `results/eval/calibration_order.json` → `theta_frozen.inputs_sha256`: `dev_adjudication.csv`, `dev.parquet` and `minicheck_scores.parquet`. Anyone can recompute it from those files.

PENDING (`results/headline.json`). The verdict is supported, not_supported or inconclusive. It compares the D-006 hull of U with the Wilson interval of L_human (n = 25) and is reported over the τ × ε grid with the "sensitive to settings" flag. The verdict will be stated exactly as computed.
