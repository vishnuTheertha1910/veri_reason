# Review: step 04 (Stability study and gate), round 2
Verdict: CHANGES_REQUIRED
Summary: All seven round-1 findings are resolved. D-006 is implemented as specified, and K13, K14 and K18 are now killed. One new MAJOR comes from the R1-06 fix itself: the resumable `--compute-shap` silently reuses SHAP parts from the old models after a `--no-resume` retrain into the same folder. I reproduced it: the stale SHAP differs from a fresh recompute by up to 2.40 log-odds. Two MINORs are left: the low side of the hull is unpinned, and the test counts in the report disagree with each other.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | D-006 = B is recorded in `DECISIONS.md`. `ci_summary` keeps the percentile CI and adds `hull = [min(lo, U), max(hi, U)]`, `boot_mean` and `boot_bias = mean − U`, for both U and U1. These reach `summary.json`, the τ and ε tables (through `interval_columns`) and the plot band. All M models are resampled, as D-006 says. RESULTS.md states the rule. My mutant N5 (hull built around the mean instead of U) is killed. The low side of the hull is not pinned: see R2-02. |
| R1-02 | resolved | K13, K14 and K18 now fail: 2, 1 and 1 tests respectively (commands below). |
| R1-03 | resolved | The module docstring, the `bootstrap_replicates` docstring and RESULTS.md now say the same sentence, and it matches the code (line 233 resamples over all M). |
| R1-04 | resolved | The assertion was removed from the τ-sweep test. Hull containment is now asserted by `test_verdict_hull_always_contains_the_point_estimate`, whose data does contain a CI that misses U. |
| R1-05 | resolved | Gated runs use tag kind `reasons-gated` and CURRENT key `reasons_gated` (`engine.py` lines 373 and 439). Ungated runs keep `reasons`, which the Step 3 audit reads (`audit.py` line 468). `test_gated_and_ungated_runs_use_separate_tag_folders` shows that a later ungated run leaves the gated content in place. **Step 5 can find the gated reasons at `CURRENT.json["reasons_gated"]`.** That key is written only in the step report's note, not in BUILD_PLAN or ARCHITECTURE, so the orchestrator must pass it to the Step 5 builder. |
| R1-06 | **partially resolved** | Memory is fixed: one booster is loaded at a time. Each part is written to a temporary file and then renamed, so the write is atomic, and resume works (tested). But the reuse check is incomplete. See R2-01. |
| R1-07 | resolved | `grid_only` is kept with `n_models`. Table 11 states that a CI over fewer than 10 models is not meaningful. |

CR-01 needs no Step 4 change. I agree: no Step 4 module references installment feature names. Families come from the taxonomy, and features are read through `load_split_matrices`. The full suite passes with the real data present.

## Findings

### R2-01 [MAJOR] Resumed `--compute-shap` reuses SHAP parts from models that no longer exist
Where: `verireason/reasons/stability.py` `compute_shap`, lines 478–487 (the parts plan), and `shap_part`, lines 538–540.

Problem:
- **The plan does not identify the models.** It holds only `taxonomy_sha256`, `threshold` and `applicant_ids_sha256`. Parts are keyed by file stem (`model_003.npz`).
- **The failing sequence.** `rashomon.run_folder` reuses the same `rashomon-v<n>-<git7>` folder when the plan changes and the user reruns with `--no-resume`. That is exactly what its own error message tells the user to do ("rerun with --no-resume to overwrite it"). Every `model_###.ubj` is then retrained in place, but `shap_parts/` survives. The next `--compute-shap` sees a matching parts plan and silently loads the old models' SHAP.
- **Reproduced** with `<scratch>/r2/stale_parts.py`, which runs the repo code on a 4,000-row synthetic table:
  1. train 4 candidates and run `compute_shap`;
  2. change `rashomon.seed` and run `train_candidates(resume=False)`;
  3. run `compute_shap` again.

  Output:
  ```
  same folder: True | seeds before [42, 67355, 89027, 469260] after [42, 125501, 815706, 261710]
  resumed SHAP equals OLD models' SHAP: True
  resumed SHAP equals fresh recompute: False
  max |stale - fresh|: 2.3968629837036133
  ```
- **Consequence.** U, U1, the gate's P and the gated `reasons.jsonl` would all be computed from models that are not in `set.json`, with no error. This is the headline number.
- **No test covers the plan-mismatch branch.** My mutant N4 (`if read_plan(parts) != plan:` → `if read_plan(parts) is None:`, so stale parts are never cleared) survives all 71 Step 4 tests.

Fix:
1. Add `"rashomon_plan_sha256": sha256_file(folder / "plan.json")` to the parts plan. Training is deterministic for a given plan, so this identifies the models.
2. Optionally, for defence in depth, store each model's `sha256_file(model_path)` inside its `.npz`, and recompute on mismatch.
3. Add a test on the existing fixture pattern: retrain with `resume=False` and a changed `rashomon.seed`, run `compute_shap`, and assert the result equals a recompute from an empty `shap_parts/`. This test also kills N4.

Interview risk: "You made it resumable. How do you know the cached SHAP belongs to the models in your set?"

### R2-02 [MINOR] The low side of the D-006 hull is not pinned
Where: `stability.ci_summary`, line 272; `tests/test_stability.py::test_ci_summary_hand_case_hull_mean_and_bias`.

Problem: My mutant N1 (`[min(low, point), …]` → `[low, …]`) survives. In the hand case the point (0.5) is above the CI, and in the random-array test U never falls below `lo`. Yet the low side is the one that matters for "Supported" (U_lo > L_hi).

Fix: Add a second hand case where the point is below the CI. For example, replicates 0.4/0.5/0.6/0.7 with point 0.1 at level 0.5 should give hull (0.1, 0.625).

### R2-03 [MINOR] The report's test counts disagree with each other
Where: `docs/steps/step-04-report.md`, "Round 1 fixes" and the re-check section.

Problem: The R1-01 row says `227 passed in 40.15s`. "Full checks after round 1" says `217 passed, 1 skipped`. The CR-01 re-check says `225 passed`. The order in which these were run is unclear. Hard rule: every number must trace to a shown command, and today's run gives 227.

Fix: Keep one final "Checks at hand-in" block showing the last `pytest -q`, `ruff check .` and `ruff format --check .` outputs. Label the earlier counts with the point at which they were taken.

### Mutants with no finding
- **N2** (threshold dropped from the parts plan) survives, but is effectively equivalent: a new threshold changes the rejected set, so `applicant_ids_sha256` changes anyway.
- **N3** (`pd` predicted on the rejected rows only) survives, but is equivalent for every current consumer: multiplicity then runs on the same reference-rejected rows. The `pd.npy` docstring contract (`[N, n_test]`) is untested. That is not worth a test today.

## Commands run
- `.venv/Scripts/python -m pytest -q` → `227 passed in 40.65s`
- `.venv/Scripts/python -m ruff check .` → `All checks passed!`
- `.venv/Scripts/python -m ruff format --check .` → `63 files already formatted`
- Mutation run on the copy `<scratch>/r2/mut`, with PYTHONPATH set to the copy and `verireason.__file__` checked to resolve there. Script: `<scratch>/r2/mutate.py`. It ran `tests/test_{stability,gate,rashomon,engine,schemas}.py`, 71 tests.

  | mutant | result | tests |
  |---|---|---|
  | K13: U1 CI uses the top-k mask | KILLED | 2 failed |
  | K14: `load_study` F_all = all candidates | KILLED | 1 failed |
  | K18: per-model threshold fitted on test | KILLED | 1 failed |
  | N1: hull low side dropped | SURVIVED | 71 passed (R2-02) |
  | N2: parts plan ignores threshold | SURVIVED | 71 passed (equivalent) |
  | N3: per-model pd on the rejected rows | SURVIVED | 71 passed (equivalent) |
  | N4: stale parts never cleared | SURVIVED | 71 passed (R2-01) |
  | N5: hull built around the mean instead of U | KILLED | 2 failed |

  After the run, `cmp` showed the copy's `stability.py` and `rashomon.py` identical to the repo, and the original line occurs exactly once in the repo file.
- `PYTHONPATH=D:/veri_reason .venv/Scripts/python <scratch>/r2/stale_parts.py <scratch>/r2/scen/run` → the output shown in R2-01. It ran in a scratch artefact folder; no repo artefact was touched.
- `git status --short`: no work file was modified by this review.

`<scratch>` = `C:\Users\vishnu\AppData\Local\Temp\claude\s\925689981261\scratchpad`
