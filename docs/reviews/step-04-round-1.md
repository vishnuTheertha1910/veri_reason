# Review: step 04 (Stability study and gate), round 1
Verdict: CHANGES_REQUIRED
Summary: The core maths (ε selection, P/Pg, tie rule, P == τ, U/U1, Jaccard, multiplicity, gate levels, dedupe, live = batch) is correct against §4.5/§5.3/§5.4 and well tested. Two MAJOR findings, no BLOCKER. (1) The headline CI method is left to be decided "if the real CI looks lopsided". That is a post-hoc choice, and it breaks §1.4's pre-registration. It must become a DECISION now. (2) Three mutants of the headline orchestration path stay green: summary on all candidates, U1-CI mask, and per-model threshold fitted on test.

## Findings

### R1-01 [MAJOR] The member-bootstrap CI method must be pre-registered now, not after the real run
Where: `verireason/reasons/stability.py` `bootstrap_members` / `u_and_ci`; step report "Notes for later steps → Bootstrap bias"; `docs/RESULTS.md` "How to read this"; ARCHITECTURE §1.4 "Uncertainty" and "Decision rule".

Problem: The builder's flag is real, and I reproduced it.
- **Script:** `<scratch>/rev4/boot_exp.py`, which uses the repo functions plus a plain-loop variant.
- **On the builder's array** (M = 20, n = 300, k = 2, τ = 0.6): U = 0.913, percentile CI (0.813, 0.910), bootstrap mean 0.878.
- **On a more realistic synthetic array** (M = 40, n = 2,000, K = 13, k = 3, shared signal plus model noise):

  | τ | U | percentile CI | bootstrap mean − U | share of replicates < U |
  |---|---|---|---|---|
  | 0.8 | 0.692 | (0.675, 0.700) | −0.003 | 0.67 |
  | 1.0 | 0.916 | (0.890, 0.907) | −0.017 | 1.00 |

  At τ = 1.0 the point estimate lies outside its own CI. The repo's `bootstrap_members` gives the identical (0.675, 0.700) at τ = 0.8, so the script matches the code.

- **Why this happens.** U is a non-smooth (thresholded "any of 3") function of the vote shares. This is the same failure the plain bootstrap has for a sample maximum. At τ = 1.0 it is exact: a resample can only lose disagreeing models, so every replicate satisfies U_b ≤ U.
- **Is it a real problem for the headline?** At τ = 0.8 the effect is small: a bias of about 0.003 against a half-width of about 0.012. The shift is downward, so it is conservative for "Supported" (U_lo > L_hi is harder) and anti-conservative for "Not supported" (U_hi < L_lo is easier). But §1.4 also computes the verdict at τ = 1.0 and at every ε, and the "sensitive to settings" label depends on those. There the CI can exclude U.
- **The bigger problem is procedural.** The report says "If the real CI looks lopsided, a DECISION may be needed". Picking the interval method after seeing U and L is exactly what §1.4's pre-registration ("written before any data is seen") forbids.
- **A second unpinned choice goes into the same CI:** whether the reference is resampled. Today all M are resampled, the reference included, and it is drawn 0 times in about 37% of replicates. Keeping it fixed once per replicate (C9's `ref_idx`) narrows the CI noticeably in my run, e.g. τ = 0.7: (0.577, 0.609) vs (0.590, 0.605). Both readings of §1.4/C9 are defensible. Neither is pinned by a decision.

Fix: The orchestrator puts this to Vishnu as one DECISION **before the real run is pasted**.
- **A. Percentile as frozen, plus diagnostics.** Report the percentile CI, the bootstrap mean and bias = mean − U, with no verdict change.
- **B (recommended). Percentile, hull-extended for the verdict, plus diagnostics.**
  - The reported and verdict interval is `[min(U_lo, U), max(U_hi, U)]`.
  - `U_boot_mean` and `U_boot_bias` are added to `summary.json` and to `tau_tradeoff.csv` and `eps_sensitivity.csv`.
  - Keep resampling all M members, including the reference. That is the literal §1.4 text and the wider (more cautious) choice.
  - Cost: about 5 lines in `u_and_ci` plus two tests.
  - Interview answer: "Bootstrap intervals are unreliable for threshold statistics, so I never let the interval exclude the estimate. That can only make the verdict more cautious, and I fixed the rule before seeing data."
- **C. BCa.** Rejected.
  - z0 = Φ⁻¹(share of replicates < U) is infinite when every replicate is below U. That happened at τ = 1.0 in my run (share 1.00), so BCa is undefined exactly where it is needed.
  - It also needs a jackknife acceleration term: more code that Vishnu has to explain.
- **D. Basic (reflected) interval.** Rejected.
  - At τ = 1.0 it gives (0.926, 0.943), which lies entirely above U = 0.916. It overcorrects to the other side.
  - It can exceed 1: on the M = 20 array at τ = 0.5 the upper bound was 1.017.

Record the answer in `DECISIONS.md`, implement it, and replace the RESULTS.md caveat with the chosen rule.

Interview risk: "Your point estimate is outside your confidence interval. Which one do I believe? And did you choose the interval after seeing the result?"

### R1-02 [MAJOR] The headline orchestration path is untested: three mutants survive
Where: `stability.load_study` / `run_summary` (no test calls them); `u_and_ci` (U1 CI); `rashomon.fit_or_load` (per-model threshold).

Problem: The unit-level maths is well pinned, but the code that turns the arrays into the headline numbers is not. On a scratchpad copy I ran the five Step 4 test files (65 tests) for each mutant. Three survived:

| mutant | result | what it would silently do |
|---|---|---|
| K14: `"F_all": F_cand[positions]` → `F_cand` in `load_study` | **SURVIVED** (65 passed) | The headline U, U1, Jaccard and borderline count include the ε-excluded candidates. The headline is then computed on the wrong set. |
| K13: the U1 CI lambda uses `ref_topk` instead of `ref_top1` | **SURVIVED** | `U1_ci` is actually U's CI. The O4 number gets the wrong interval. |
| K18: per-model `threshold` fitted on `X_te` instead of `X_va` | **SURVIVED** | The multiplicity thresholds are fitted on the test split: leakage, unpinned. |
| K20 (multiplicity on all rows), K21 (live τ hard-coded), K23 (reference never drawn in the bootstrap) | killed | n/a |

The builder's own M16 shows that this kind of member-versus-candidate mix-up is a live risk. It was fixed for the engine path but not for the summary path.

Fix: Add three tests, using the existing `gated_study` fixture (6 candidates, 5 members):
1. Call `run_summary(cfg, taxonomy_path)`. Assert `n_models == 5` and `members == set.json["members"]`. Assert that `U` equals `unstable_share(inclusion_prob(F_members, k), topk_positive(F_members[0], k), tau)`, recomputed directly from `family_shap.npy[members]`.
2. On a hand array, assert `u_and_ci(...)["U1_ci"] == bootstrap_members(F, lambda P: unstable_share(P, ref_top1, tau), ...)`. Choose an array where U's CI and U1's CI differ.
3. In `test_train_candidates_writes_the_run_folder`, assert candidate 0's `threshold == baseline.json["threshold"]`. Equivalently, assert it equals `fit_threshold(predict_pd(ref, X_va), reject_share)`.

Rerun K13, K14 and K18 and show that they are killed.

Interview risk: "How do you know the U in your summary was computed on the ε-filtered set?"

### R1-03 [MINOR] The docstring contradicts the code on resampling the reference
Where: `verireason/reasons/stability.py` lines 24–25 ("The reference model's top-k is held fixed: it is the deployed model, so only the 'second opinions' are resampled") versus `bootstrap_members` line 229 (`rng.integers(0, M, size=M)` over all M) and report Assumption 5 ("resamples all M members, the reference included").

Problem: The module docstring describes a different procedure from the one implemented. `RESULTS.md` ("with the reference's own top-3 held fixed") is ambiguous between the two. This is the headline CI, and Vishnu will be asked exactly this.

Fix: After R1-01's decision, make the docstring, the `bootstrap_members` docstring and RESULTS.md say the same sentence. If B is chosen, use: "the reference's top-k mask is fixed; all M models, the reference included, are resampled".

### R1-04 [MINOR] A test asserts a property the report says does not hold
Where: `tests/test_stability.py::test_tau_sweep_has_one_row_per_tau_and_u_never_falls_as_tau_rises`, line 215: `(table["U_lo"] <= table["U"]).all() and (table["U"] <= table["U_hi"]).all()`.

Problem: The builder correctly removed the same assertion from `test_bootstrap_resamples_models...`, because a percentile CI need not contain U. This test keeps it. It passes only because of the seed-5 fixture. A harmless fixture change would make it fail for no real reason.

Fix: If R1-01 = B, this becomes a guaranteed property of the hull, so keep it and say why in the test. Otherwise delete line 215.

### R1-05 [MINOR] Gated and ungated reasons share one tag folder
Where: `engine.run_engine`; report Assumption 12.

Problem: `make_tag("reasons", version)` gives the same `reasons-v<n>-<git7>` for both runs. The gated run overwrites the ungated `reasons.jsonl`, and a later ungated rerun (for example to redo the Step 3 unsayable audit) would silently put ungated reasons back under the same tag that Step 5 consumes. Per-line provenance makes this detectable, but a tag should identify one content.

Fix: Choose either option:
- use `make_tag("reasons-gated", ...)` when `gated=True`;
- or keep the folder and make Step 5's loader assert `provenance.rashomon_set_version != "none"`.

The first is one line.

### R1-06 [SUGGESTION] Colab memory and robustness of `--compute-shap`
Where: `stability.compute_shap` lines 438–447.

Problem and fix:
- **Memory.** All candidate boosters (up to 60), then the 12 grid boosters, are held in RAM at once. The arrays themselves are small: 60 × 9.2k × 13 × 4 B ≈ 29 MB for `family_shap.npy`, and `pd.npy` ≈ 60 × 46k × 4 B ≈ 11 MB. The boosters are the only real memory cost. Load, compute and `del` one model at a time, for example by letting `member_family_shap` accept paths.
- **Resumability.** The batch is not resumable. At an estimated 10–60 s of `pred_contribs` per model it is probably 15–60 min (estimate, not measured), and a disconnect restarts it. Optionally save per-model slices and skip the existing ones, as training does. That is not needed if the measured time is short.
- **Training resume is sound.** The row JSON is written after the `.ubj`. The plan is in `plan.json`, so a git-SHA change between resumes still finds the folder through `CURRENT.json`. A changed plan is refused.
- **Step 8 latency.** `member_family_shap` builds two DMatrix objects per member per request (contribs plus margin), which is about 80 per request for M = 40. Build the DMatrix once in Step 8's latency work.

### R1-07 [SUGGESTION] The `grid_only` bootstrap CI over about 3–5 models is not informative
Where: `stability.grid_sensitivity`.

Problem and fix: A member bootstrap over a handful of models produces a number that looks like a CI but carries almost no information. Keep `grid_only` (the two-set reading is reasonable and cheap), but either omit its CI or print `n_models` next to it in Table 11 with "CI not meaningful for n < 10".

## Spec checks that passed (no finding)

**ε selection.**
- The rule is `val_auc >= best - eps`, and the boundary is kept (test).
- `n_excluded_by_eps` and `ref_in_set` are correct.
- Candidate 0 is a byte copy of the reference, and its PD is asserted equal to the reference's.
- Validation only: test AUC never selects anything.

**DEC-06 perturbations.**
- seed ~ U{0..10^6} inclusive, subsample ~ U[0.7, 0.9], colsample ~ U[c ± 0.1] ∩ [0.4, 1.0].
- "Uniform on the intersection" differs from "clipped draw" only when c ± 0.1 crosses a bound. That cannot happen for c ∈ {0.5, 0.8}. Accepted.
- Prefix-stable draws are tested.

**Checkpoint 4-A.**
- `set.json` is written first, then the run raises.
- `load_study` and `load_bundle(gated=True)` both refuse a failed set (tested).
- `compute_shap` does not check it. That is harmless, because the notebook says to stop.

**P and Pg.**
- P includes the reference.
- Pg is over sayable families only (opaque rows of `group_matrix` are zero, tested).
- Ties go to the lower index (`argsort(-F, kind="stable")`).
- P == τ is stable. Integer votes divided by M are correctly rounded, so for example 32/40 equals the literal 0.8.

**U, U1 and related metrics.**
- U and U1 match §5.3. U1 uses the top-k P at the reference's #1, as specified.
- An applicant with no positive family is not unstable.
- Jaccard excludes the reference, and two empty sets give 1.
- Multiplicity uses each model's own threshold. Approving models still vote in P (§4.5 stated choice).

**Gate.**
- `slot_levels` implements the §5.3 pseudocode.
- Opaque families never become coarse.
- Generic is used only when nothing is stated.
- Dedupe by group works, and `gate_summary` equals a per-row `apply_gate` loop on 300 rows.

**§5.3/§5.4 reading.** I agree with the builder. The pseudocode is authoritative, and "straight to generic" means skipping the coarse check. Lesson Q2 is consistent, and both cases are pinned. No change request is needed.

**Live = batch.** Identical `stated` and `dropped_unstable` for 200 applicants. The fixture has coarse reasons, P < 1 and an ε-excluded candidate, so the comparison is not trivial.

**Provenance.**
- The real τ from config, `n_models` = number of members, and the set tag.
- The R1-08 validator is tested both ways.

**Deviations (all accepted).**
- `sample_perturbations(..., ref_params)`: c is a tuned value, not a config value.
- No `ref_idx`: this is part of R1-01/R1-03, not a separate finding.
- Four config keys: all replace magic numbers or are seed streams.
- Two grid sets: see R1-07.
- `generic_reason` moved to `gate.py`.
- Split mini taxonomy with k = 2: no code path depends on k = 3.
- Notebook name: `05_rashomon.ipynb`.

**Builder mutation list.** M01–M24 match their descriptions. M12 is correctly classed as equivalent under NEP 50.

## Commands run
- `.venv/Scripts/python -m pytest -q` → `213 passed, 1 skipped in 35.17s`
- `.venv/Scripts/python -m ruff check .` → `All checks passed!`
- `.venv/Scripts/python -m ruff format --check .` → `63 files already formatted`
- `.venv/Scripts/python <scratch>/rev4/boot_exp.py` → the bootstrap table in R1-01. For example `real40 tau=1.0 fix_ref=False U=0.916 pct=(0.890,0.907) mean=0.899 bias=-0.017 basic=(0.926,0.943) share_below_U=1.00`, and `repo pct CI tau .8: (0.675, 0.7)`.
- Mutation run on the copy `<scratch>/rev4/mut` (PYTHONPATH pointed at the copy, and `verireason.__file__` checked to resolve there), using `<scratch>/rev4/mutate.py` on `tests/test_{stability,gate,rashomon,engine,schemas}.py`:
  - K13 SURVIVED (65 passed)
  - K14 SURVIVED (65 passed)
  - K18 SURVIVED (65 passed)
  - K22 (grid glob reversed) SURVIVED (65 passed). This one is inherent to a sorted, zero-padded glob, so it is not a finding.
  - K20 KILLED
  - K21 KILLED
  - K23 KILLED
- After the run, `cmp` showed the copy's `stability.py`, `rashomon.py` and `engine.py` identical to the repo, and `git status` showed no repo file changed by the review.

`<scratch>` = `C:\Users\vishnu\AppData\Local\Temp\claude\09536c64f502b823\84491fa9-efa7-4235-b3e9-384516049fdf\scratchpad`
