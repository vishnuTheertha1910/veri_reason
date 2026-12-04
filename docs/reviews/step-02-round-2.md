# Review: step 02, round 2
Verdict: APPROVED
Summary: All 8 round-1 findings are resolved. The 3 surviving round-1 mutants are now killed, and 7 of the 9 new mutants are killed. The 2 survivors are boundary and interval-width test gaps and are filed as MINOR.
The alias rule and the reworded tips hold for the real file. η on ranks and the bootstrap and baselines are correct.
Still pending, and not failures: the real run, the `data` header test and Vishnu's sign-off (a)(b)(c).

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | `rare_classes` is a single helper used by both views, reading one key, `audit.min_class_rows`. Rows are dropped, not relabelled, so `as_labels` cannot bring them back as a category. Dropped classes are listed per row. `test_rare_protected_class_does_not_change_v` uses a 4-label occupation, so the 2×3 deflation actually occurs. New mutant N1 (V scored on the unfiltered target) is killed by this test. |
| R1-02 | resolved | M-a, M-f and M-b2 are killed by `test_negative_numeric_proxy_is_flagged`, `test_cramers_v_non_square_hand_value` and `test_recoverability_is_held_out` respectively (re-run by me, see below). The 3×2 hand value is correct: every expected count is 1, χ² = 4, k = 1, V = √(4/6). |
| R1-03 | resolved | The `loan_vs_income` label and tip now say "what you earn", and the housing tip no longer contains the coarse alias. `check_rules` rejects any label or tip that contains a foreign alias at word boundaries, case-insensitively, including coarse and generic owners. The real file loads, so the rule holds for it. Mutants N6 (tips skipped) and N7 (coarse and generic owners skipped) are killed. |
| R1-04 | resolved | Option (b). The `prior_refusals` tip is now conditional, the repayment tip ("builds a good repayment record") is true for thin files, and the `existing_debt` tip is conditional. I checked all 9 sayable tips and found none that presupposes a fact that may be false for some applicant. The completeness-style tips are a sign-off question, not a false statement. The thin-file label question is in sign-off (a). |
| R1-05 | resolved | `nums.rank()` ranks each column over its non-NaN rows and is applied after the rare-class filter. The recomputed NaN hand value is correct: ranks 1..5, between = 9, total = 10. N2 (η on raw values) is killed by two tests. RESULTS.md line 76 is now accurate. |
| R1-06 | resolved | Maternity leave, the `credit_bureau_score` label and "credit score" alias, the completeness-style tips and the thin-file question are all in sign-off (a). Leaving the label change to Vishnu because it is frozen §5.4 wording is correct procedure. |
| R1-07 | resolved | `value_ci`, `class_prevalence`, `majority_share`, `per_class_auc` and `baseline_r2` are present. The docstring and RESULTS.md state honestly that the interval does not cover refitting. N3 (no resampling) and N5 (wrong per-class column) are killed. |
| R1-08 | resolved | `taxonomy_sha256`, `git_sha` and `min_class_rows` are in `recoverability.json`, and the end-to-end test covers them. |

## Findings

### R2-01 [MINOR] Two new mutants survive: the CI level and the rare-class boundary
Where: `audit.bootstrap_ci` (`tail = (1 - level) / 2`) and `audit.rare_classes` (`counts < min_rows`).
Problem:
- **N4:** `tail = (1 - level) / 2` → `tail = 1 - level`. This silently reports a 90% interval labelled as 95%, and the suite gives 52 passed. The tests only check `low <= value <= high`.
- **N8:** `counts < min_rows` → `counts <= min_rows`, and the suite gives 52 passed. The boundary of the min-class rule is untested. The flag threshold already has an equivalent boundary test (`test_flag_threshold_is_inclusive`).

Neither affects the current code's correctness. Each is a missing test.
Fix:
- `test_bootstrap_ci_matches_numpy_percentiles`: call `bootstrap_ci` with a trivial score, e.g. `lambda y, p: y.mean()`, a fixed seed and a known array. Compare against `np.quantile` of the same resampled means at 0.025 and 0.975.
- `test_rare_class_boundary`: a class with exactly `min_class_rows` rows is kept, and one with `min_class_rows − 1` rows is dropped.

### R2-02 [SUGGESTION] Note for Step 6: natural letters will paraphrase `loan_vs_income` as "your income"
Where: `configs/taxonomy.yaml`, the `income_level` alias `"your income"`.
Problem: the template wording is now clean. An LLM writer stating `loan_vs_income` will still very likely write "compared with your income", which the R2 `invented_family` rule will read as a claim about `income_level`. This is a Step 6 and Step 7 false-positive source, not a Step 2 defect.
Fix: when Step 6 is designed, consider dropping `"your income"` as an alias, keeping "income level" and "source of income", or check it on the dev injection set.

## Commands run
- `.venv/Scripts/python -m pytest -q` → `135 passed, 1 skipped in 10.58s`
- `.venv/Scripts/ruff check .` → `All checks passed!`
- `.venv/Scripts/ruff format --check .` → `48 files already formatted`
- Mutation copy at `.../scratchpad/mut2`. `import verireason` resolves to the copy, and the baseline there gave `52 passed, 1 skipped`. Each mutant was applied with `sed` and then `pytest -q tests/test_audit.py tests/test_taxonomy.py` was run, followed by a restore and a `diff -q` (reported "restored"). Results:
  - M-a abs dropped → 1 failed (`test_negative_numeric_proxy_is_flagged`)
  - M-f max(shape) → 1 failed (`test_cramers_v_non_square_hand_value`)
  - M-b2 scored on training rows → 1 failed (`test_recoverability_is_held_out`, 0.47 from chance)
  - N1 V on unfiltered target → 1 failed (`test_rare_protected_class_does_not_change_v`)
  - N2 η on raw values → 2 failed
  - N3 bootstrap without resampling → 1 failed (`test_recoverability_reports_baselines`)
  - N4 CI tail not halved → **52 passed (survives)**
  - N5 per-class AUC on column 0 → 1 failed (`test_recoverability_multiclass`)
  - N6 alias rule skips tips → 1 failed (`tip_contains_coarse_alias`)
  - N7 alias rule ignores coarse and generic owners → 1 failed (`tip_contains_coarse_alias`)
  - N8 rare-class `<` → `<=` → **52 passed (survives)**
- Work files were not modified.
