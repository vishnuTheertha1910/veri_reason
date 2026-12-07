# Review: step 04 (Stability study and gate), round 3
Verdict: APPROVED
Summary: All three round-2 findings are resolved. My round-2 stale-parts scenario now gives the fresh SHAP. All four mutants are killed: the surviving N4 and three new ones. pytest gives 230 passed, and ruff is clean. There are no new findings. Real-data numbers remain PENDING REAL RUN (Colab), which is expected and is not a defect.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 to R1-05, R1-07 | resolved | Resolved in round 2; not re-raised. |
| R1-06 | resolved | Was "partially resolved"; its open part is R2-01, now fixed. |
| R2-01 | resolved | `shap_part` now behaves as follows: <ul><li>It computes `sha256_file(model_path)` and stores it in the `.npz`.</li><li>It reuses a part only when the stored hash equals the file now on disk.</li><li>A part with no hash (the older format) counts as stale.</li></ul> The parts plan (taxonomy, threshold, applicants) still clears everything when it changes. This is stronger than my suggested `plan.json` hash, because it also catches a retrain from changed data under the same plan. Evidence: <ul><li>My round-2 script `stale_parts.py`, re-run on the fixed code, now prints "resumed SHAP equals OLD models' SHAP: False", "equals fresh recompute: True" and "max \|stale − fresh\|: 0.0".</li><li>Two new tests cover the two paths: `test_compute_shap_never_reuses_parts_of_retrained_models` (fingerprint) and `test_compute_shap_redoes_all_parts_when_the_taxonomy_changes` (plan check). Both compare the result against a recompute from empty parts.</li></ul> |
| R2-02 | resolved | `test_ci_summary_hull_extends_down_when_the_point_is_below_the_ci` uses replicates 0.4, 0.5, 0.6 and 0.7, a point estimate of 0.1 and the 50% level. I checked the expected values by hand: <ul><li>linear-interpolation quantiles give the CI (0.475, 0.625);</li><li>the hull is (0.1, 0.625);</li><li>the mean is 0.55 and the bias is 0.45.</li></ul> |
| R2-03 | resolved | Earlier counts in the report are labelled "historical". The report ends with a single "Checks at hand-in" block: 230 passed, ruff clean. My run matches. |

## Findings
None. The new code is small: one hash per model file, plus a membership check. The checks above found no other issue, so I am not adding nitpicks.

## Commands run
- `.venv/Scripts/python -m pytest -q` → `230 passed in 86.69s (0:01:26)`
- `.venv/Scripts/python -m ruff check .` → `All checks passed!`
- `.venv/Scripts/python -m ruff format --check .` → `63 files already formatted`
- `PYTHONPATH=D:/veri_reason .venv/Scripts/python <scratch>/r2/stale_parts.py <scratch>/r3/scen/run`. This retrains with `--no-resume` and a new `rashomon.seed` into the same folder, then resumes `compute_shap`. Output: `resumed SHAP equals OLD models' SHAP: False`, `resumed SHAP equals fresh recompute: True`, `max |stale - fresh|: 0.0`.
- Mutation run on the copy `<scratch>/r3/mut`, with PYTHONPATH set to the copy and `verireason.__file__` checked to resolve there. Script: `<scratch>/r3/mutate.py`. It ran `tests/test_{stability,gate,rashomon,engine,schemas}.py` (74 tests).

  | mutant | change | result |
  |---|---|---|
  | N4 (survivor from round 2) | stale parts are never cleared: `!= plan` → `is None` | KILLED (1 failed) |
  | F2 (new) | the fingerprint comparison is always true | KILLED (1 failed) |
  | F3 (new) | the high side of the hull is dropped: `max(high, point)` → `high` | KILLED (2 failed) |
  | F4 (new) | N4 and F2 together, so there is no reuse guard at all | KILLED (2 failed) |

  After the run, `cmp` showed the copy's `stability.py` identical to the repo. `git status` showed that no work file was modified by this review.

`<scratch>` = `C:\Users\vishnu\AppData\Local\Temp\claude\s\925689981261\scratchpad`
