# Review: step 02, round 1
Verdict: CHANGES_REQUIRED
Summary: The taxonomy structure, loader and validation are solid: 4 of 4 taxonomy mutations are caught. The audit has one real correctness defect: a single rare protected class (e.g. `CODE_GENDER = "XNA"`) cuts Cramér's V by about 29%. There are also three test gaps that survive mutation, and two letter-wording defects (alias collisions, a tip that presupposes a refusal).
Pending items that are NOT failures: the real-data run, the `data` header test and Vishnu's sign-off (a)(b)(c).

## Findings

### R1-01 [BLOCKER] A single rare protected class silently deflates Cramér's V by up to 1/√2
Where: `verireason/reasons/audit.py` `proxy_audit` (lines 128–133) and `cramers_v` (lines 97–102). Compare `recoverability` (lines 189–193), which drops rare classes.
Problem: `cramers_v` uses `k = min(rows, cols) − 1`. `CODE_GENDER` has a third label, `XNA`. Community EDA puts it at 4 rows of 307,511; the report marks this UNVERIFIED. The expected count in the 50k sample is 4 × 50,000 / 307,511 = 0.65, so P(≥ 1 XNA row in the sample) ≈ 0.48. If one XNA row is drawn, every categorical feature × `CODE_GENDER` table becomes r × 3, k goes from 1 to 2, and V is divided by about √2 while χ² barely changes. Experiment on a 50k synthetic table with a planted gender proxy (scratchpad `xna.py`):
```
V without XNA 0.7103   with 1 XNA row 0.5026   ratio 0.7076
P(>=1 XNA in sample) ~ 0.478
```
- That is exactly the pair C7 names as its categorical example (`OCCUPATION_TYPE × CODE_GENDER`). A true V of 0.40 would be reported as 0.28 and **not flagged**, with no warning.
- `NAME_FAMILY_STATUS = "Unknown"` (≈2 rows, P(in sample) ≈ 0.28) does the same to features with ≥ 6 categories: k goes from 4 to 5, a ×0.89 deflation.
- Recoverability already drops these classes, so the two O3 views use different populations for the same attribute.
- The fixed seed makes the outcome deterministic, but whether it happens depends on the draw.

Fix: in `proxy_audit`, for a categorical protected attribute:
1. Compute `rare = classes with count < cfg["audit"]["min_class_rows"]`. Hoist `min_class_rows` out of `audit.recoverability` so that both functions read one key.
2. Score that attribute on the rows where `~target.isin(rare)`. Drop those rows; do not relabel them as NaN, because `as_labels` would turn NaN into its own category again.
3. Record the dropped classes, e.g. a `dropped_classes` column or a block in `recoverability.json`.

Add the test `test_rare_protected_class_does_not_change_v`: take `planted_data`, set 1 row of gender to "XNA", and assert that V(OCCUPATION_TYPE, CODE_GENDER) equals the no-XNA value within 0.01 and is still flagged.
Interview risk: "Your audit says occupation is not a gender proxy. Would it say the same with a different seed?" Today the honest answer is "about half the time, no."

### R1-02 [MAJOR] Three mutations survive: sign of ρ, non-square V, held-out recoverability
Where: `tests/test_audit.py`.
Problem: these mutations were run on a scratchpad copy of the repo; the work files were not touched.

| mutation | result |
|---|---|
| M-a: `spearman.abs()` → `spearman` (negative proxies never flagged) | **42 passed** (survives) |
| M-f: `min(table.shape)` → `max(table.shape)` in `cramers_v` | **42 passed** (survives) |
| M-b2: recoverability scored on training rows (`pred = predict(X_tr)[:len(y_va)]; y_va = y_tr[:len(y_va)]`) | **15 passed** (survives) |
| M-b: same, but `y_va = y_tr` (counts change) | caught only by the `n_train + n_valid` count assert, not by any metric check |
| M-c: no stratification in sampling | caught |
| M-d: no rare-class drop | caught |
| M-e: unweighted η group means | caught (3 failed) |
| M-g: summary sorted ascending | caught |

- **M-a survives** because every planted numeric proxy is positively correlated. Real negative pairs exist: any "days" column vs a count.
- **M-f survives** because every V test table is square (2×2 or 3×3). Every real categorical × gender table is r × 2, so the formula that matters most is untested.
- **M-b2 survives** because the recoverability assertions are only lower bounds (`> 0.8`, `> 0.5`). Scoring on training rows only makes them easier to pass. Nothing proves the reported number is held-out, which is the one leakage property this function has.

Fix: add three tests.
1. `test_negative_numeric_proxy_is_flagged`: `features["X"] = -age + noise`; assert `metric == "spearman"`, `value > 0.9` and `flagged`.
2. `test_cramers_v_non_square_hand_value`: a 6-row 3×2 table with the hand-computed χ² and `k = 1`. For example, a = x,x,y,y,z,z and b = p,p,p,q,q,q; write the χ² out in the comment.
3. `test_recoverability_is_held_out`: 2,000 rows of pure-noise numeric features and a random binary target. Assert that `abs(value − 0.5) < 0.1`. With depth 4 and 200 rounds, the training AUC is near 1, so M-b2 fails this test.

Re-run M-a, M-f and M-b2, and put the results in the report's mutation table.

### R1-03 [MAJOR] Family labels and tips contain aliases owned by other families, so the Step 6 verifier will flag the template's own correct letters
Where: `configs/taxonomy.yaml` lines 101, 114, 127 and 200; `Taxonomy.check_rules` checks only exact-string uniqueness of aliases.
Problem: the check script (scratchpad `alias.py`) uses case-insensitive substring matching and also reports whether there is a word-boundary match:
```
loan_vs_income label: '... compared with your income and the price of the goods' contains alias 'your income' of income_level (word-boundary match=True)
loan_vs_income tip:   'A smaller loan amount lowers the repayments compared with your income.' contains alias 'your income' of income_level (word-boundary match=True)
housing_residence tip: 'Make sure the address details in your application are ...' contains alias 'details in your application' of application_profile (word-boundary match=True)
```
(`repayment` inside "repayments" matches only as a substring; word-boundary matching avoids it.)

ARCHITECTURE §6 R2 `invented_family` fires on any **foreign** alias. So a letter that correctly states `loan_vs_income` will be flagged as citing `income_level`. A letter that correctly states the `housing_residence` tip will be flagged as citing the coarse group. This is a false positive, built in at Step 2, that inflates the verifier's false-alarm rate in Step 7.

The builder's note to Step 6 ("word boundaries, longest match first") does not fix this. These are whole-phrase matches across families, not containment within one family.

Fix:
- Change the `income_level` alias `"your income"` to something that does not occur in other labels, such as `"income level"` (already present) and `"source of income"`. Or reword the `loan_vs_income` label and tip to "compared with what you earn".
- Change the `housing_residence` tip to "Make sure your address details are complete and up to date."
- Add a load-time rule in `check_rules`, with a test `test_no_label_or_tip_contains_a_foreign_alias`: no `label_en` or tip may contain, case-insensitively and at word boundaries, an alias owned by a different family, coarse group or generic.

Interview risk: "Your verifier flags your own template letters as hallucinations." That is self-inflicted noise in the headline verifier metric.

### R1-04 [MAJOR] The `prior_refusals` tip presupposes a refusal that may not exist (`PREV_COUNT` placement)
Where: `configs/taxonomy.yaml` lines 86–97.
Problem:
- The family contains `PREV_COUNT`, the number of previous applications whether refused or not.
- The tip is stated verbatim whenever the family is a top reason: "Addressing the reasons for an earlier refusal before applying again…".
- Consider an applicant with several approved previous applications and `PREV_REFUSED_COUNT = 0`, whose `PREV_COUNT` SHAP pushes toward rejection. Their letter would tell them to address an "earlier refusal" that never happened. This is a false statement inside the letter, which is the exact failure Step 2's goal rules out ("no family label misdescribes its members").
- `PREV_COUNT` also sits apart from `PREV_RECENT_COUNT` (in `recent_credit_applications`), although the two are near-duplicates. That splits SHAP credit between two families and makes both less stable at the §5.4 gate.
- Thin-file applicants have the same presupposition problem in `repayment_history`. With `INST_COUNT = 0` and NaN shares, "your record of repaying past loans on time" describes a record that does not exist.

Fix (pick one and put it in the sign-off):
- (a) Move `PREV_COUNT` to `recent_credit_applications`. Its label already says "applications in your name", although "recent" would then misdescribe a lifetime count, so relabel it as "the number of credit enquiries and applications in your name". `prior_refusals` keeps only `PREV_REFUSED_COUNT` and `PREV_REFUSED_SHARE`.
- (b) Keep the placement and make the tip conditional: "If an earlier application was refused, addressing those reasons before applying again can help."

Add the thin-file question for `repayment_history` to sign-off (a).

### R1-05 [MINOR] η uses raw values: it is outlier-sensitive, inconsistent with rank-based ρ, and RESULTS.md overstates what it detects
Where: `audit.correlation_ratio_frame`; `docs/RESULTS.md` line 72.
Problem:
- num × num uses ranks (Spearman), but num × cat uses η on raw values. `AMT_INCOME_TOTAL` and the income ratios are heavy-tailed; community EDA reports a single extreme income, which is UNVERIFIED here. One extreme row can dominate the total sum of squares and push η toward 0.
- RESULTS.md line 72 says "η and V see any pattern between groups". For a numeric column, η sees only differences in group **means**. It does not see differences in spread or shape.

Fix: compute η on `nums.rank()` (per column, NaN kept), which makes it consistent with Spearman. This is one line before the groupby; the 6-row hand tests are unchanged because ranks equal the values there. Change line 72 to "η sees differences in group means (of ranks); V sees any pattern between categories."

### R1-06 [MINOR] The sign-off checklist misses three things Vishnu should rule on
Where: `docs/steps/step-02-report.md` "Sign-off checklist"; `configs/taxonomy.yaml`.
Problem:
- **`NAME_INCOME_TYPE` includes the category "Maternity leave"** (it is in the public data dictionary values). Stating "your income and its source" when that category drives the reason is close to citing sex or pregnancy. The checklist mentions only "pensioner".
- **`credit_bureau_score` label and alias.** The label is "information received from external **credit** information sources" and the alias is "credit score". Brief §4 says only "normalised scores from external data sources". The wording comes from ARCHITECTURE §5.4 line 732, so this is not the builder's invention. Still, "credit score" invites a writer to say "your credit score", which claims more than the data dictionary supports.
- **Completeness-style tips.** These tips imply that the cause was missing information: "Make sure the address details … are complete" (housing), "Providing all requested documents…" (documents), "Listing all the assets…" (assets). When the driver is `REGION_POPULATION_RELATIVE`, a building statistic, `REG_CITY_NOT_WORK_CITY` or `DAYS_ID_PUBLISH`, the tip misstates the cause.

Fix: add these three lines to sign-off (a). Suggest the label "scores received from external data sources", and suggest removing the alias "credit score" or confirming it explicitly.

### R1-07 [MINOR] Recoverability is a single-split point estimate with no interval and no baseline
Where: `audit.recoverability`; RESULTS.md Table 4.
Problem: it is an O3 headline number, reported from one 75/25 split of 50k rows with no uncertainty. For R² there is no reference point. For multiclass AUC there is no per-class view, so a macro AUC can hide one highly recoverable class, e.g. "Widow" vs age.
Fix:
- Add a bootstrap 95% interval over the held-out predictions (e.g. `n_boot` = 200 from config, which is cheap).
- Add `per_class_auc` for the multiclass case.
- Add the held-out class prevalence for the binary case.

### R1-08 [SUGGESTION] Stamp the taxonomy hash and git SHA into `recoverability.json`
Where: `audit.run_audit`, the `record` dict.
Problem: the `family` column of `proxy_audit.csv` depends on the YAML, which the sign-off may change (e.g. moving `NAME_EDUCATION_TYPE`). The record carries only `tax.version`, which will not be bumped for a one-line move.
Fix: add `taxonomy_sha256` (the hash of the file bytes, which Step 3 needs anyway) and `git_sha`, following ARCHITECTURE §9.

## Builder judgment calls and deviations: assessment
| item | assessment |
|---|---|
| `PREV_COUNT` → `prior_refusals` | Not acceptable as is; see R1-04. |
| `REGION_POPULATION_RELATIVE` in sayable `housing_residence` | Acceptable: ARCHITECTURE C5 places it there explicitly, and the builder rightly surfaced the DEC-14 consistency question in the sign-off. |
| `NAME_EDUCATION_TYPE` defaulting to unsayable `other` | Acceptable: it is the safe default, and DATA_PLAN §3.1 leaves it to Vishnu. |
| Social circle and `REGION_RATING_CLIENT*` in unsayable `other` | Correct, and tested. |
| Opaque families: no tips, null group | Correct; enforced at load time and tested. |
| Coarse labels | "credit history" is true for all 4 members. For "afford the loan repayments" ⊇ assets and "details in your application" ⊇ building statistics, it is right to leave these to sign-off (b). |
| 122-column list | It matches my reconstruction of the header: 44 leading columns, 14 × 3 building statistics, 5 `*_MODE` categoricals, 4 social-circle columns, `DAYS_LAST_PHONE_CHANGE`, `FLAG_DOCUMENT_2..21`, and 6 `AMT_REQ_CREDIT_BUREAU_*`, for 122 in total. Public sources confirm 307,511 × 122 with `AMT_REQ_CREDIT_BUREAU_YEAR` last. The `data` test is the real check and is pending. |
| 132 model features | 122 − 2 − 5 − 2 + 1 + 4 + 14 = 132. This checks out. |
| C7 type-pair table and formulas | The η formula is correct, including pairwise NaN deletion (verified against the hand cases and M-e). V uses no Yates correction, which is correct. The flag is inclusive. The stratified sample is correct. |
| Deviations (`tax` argument, `rank` column, third CSV, config block, new RESULTS.md, helpers) | All acceptable and within Step 2 scope. |
| Audit on all splits | Acceptable: the audit is descriptive and selects nothing. |
| Efficiency / RAM | It is fine: the local synthetic run took 2.9 s for 660 pairs with a peak RSS of 536 MiB. |

## Commands run
- `.venv/Scripts/python -m pytest -q` → `125 passed, 1 skipped in 7.83s`
- `.venv/Scripts/ruff check .` → `All checks passed!`
- `.venv/Scripts/ruff format --check .` → `48 files already formatted`
- Repo copied to the scratchpad (`.../scratchpad/mut`). `import verireason` confirmed to resolve to the copy, and the baseline there gave `42 passed, 1 skipped`. Then each mutation was applied with `sed`, followed by `pytest -q tests/test_audit.py tests/test_taxonomy.py`, then a restore and a `diff -q` against the original (reported "restored"):
  - audit M-a → 42 passed (survives)
  - audit M-b → 1 failed (`test_recoverability_binary_categorical_and_rare_class`, the count assertion only)
  - audit M-b2 → 15 passed (`test_audit.py` only; survives)
  - audit M-c → 1 failed
  - audit M-d → 1 failed
  - audit M-e → 3 failed
  - audit M-f → 42 passed (survives)
  - audit M-g → 2 failed
  - taxonomy T-a (protected-and-sayable check off) → 1 failed
  - taxonomy T-b (double mapping allowed) → 1 failed
  - taxonomy T-c (case-sensitive aliases) → 1 failed
  - taxonomy T-d (`family_index` includes the protected family) → 1 failed
- `python xna.py` (scratchpad): V 0.7103 → 0.5026 with one XNA row; P(≥ 1 XNA in 50k) ≈ 0.478.
- `python alias.py` (scratchpad): 3 word-boundary foreign-alias hits (listed in R1-03).
- Work files were not modified.
