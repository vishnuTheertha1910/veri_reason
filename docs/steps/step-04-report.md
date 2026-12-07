# Step 04: Stability study and gate
Status: DONE-PENDING-COLAB. The code, tests and local synthetic smoke runs are done. Every real-data number is **PENDING REAL RUN** (`notebooks/05_rashomon.ipynb`, after P3/P9–P12).

Builder run: 2026-12-05, Windows 11, Python 3.12.10 (`.venv`), git HEAD `12b2f5a` plus uncommitted Step 4 changes. Nothing was committed.

## What was built
| file | purpose |
|---|---|
| `verireason/model/rashomon.py` (new) | Task 4.1. `sample_perturbations`, resumable `train_candidates`, `select_rashomon(eps)` (`n_excluded_by_eps`, `ref_in_set`), CHECKPOINT 4-A as code (`checkpoint_4a_problems`, `require_checkpoint_4a`, `RashomonSetError`), `load_set`, and the CLI `--n/--sample/--no-resume`. |
| `verireason/reasons/stability.py` (new) | Task 4.2: `member_family_shap` and `compute_shap` (`--compute-shap`). Task 4.3: `topk_positive`, `inclusion_prob`, `group_matrix`, `group_inclusion_prob`, `top1_agreement`, `mean_topk_jaccard`, `multiplicity`, `family_instability`, `unstable_share` (U and U1), `borderline_slots`, `bootstrap_members`, `u_and_ci`, `run_summary`. Task 4.5: `tau_sweep`, `eps_sensitivity`, `grid_sensitivity`, `plot_tau_tradeoff`, `run_sweep` (`--sweep`). |
| `verireason/reasons/gate.py` (new) | Task 4.4. `slot_levels` (the vectorised §5.3 rule), `apply_gate` (one applicant → `(stated, dropped_unstable)`), `gate_summary` (the τ-sweep columns, built on the same rule), `family_groups`, and `generic_reason` (moved here from `engine.py` to avoid a circular import). |
| `verireason/reasons/engine.py` (edited) | Task 4.4. `RashomonMembers` and `ModelBundle.rashomon`; `load_bundle(..., gated=)`; `assemble_reasons` applies the gate when the bundle is gated; `build_reasons` computes P live; `precomputed_gate_inputs` for the batch; `run_engine(..., gated=)`; the `--gated` CLI. The ungated Step 3 path is unchanged. |
| `verireason/service/schemas.py` (edited) | Step 3 R1-08: `Provenance` validator. `rashomon_set_version == "none"` ⇔ (`tau == 0.0` and `n_models == 1`). |
| `configs/default.yaml` (edited) | `rashomon.version`, `rashomon.min_members: 30`, `stability.boot_seed: 4204`, `stability.ci_level: 0.95`. |
| `notebooks/05_rashomon.ipynb` (new) | Thin Colab notebook for Tasks 4.2–4.5. Resumable via Drive. Has PASTE markers and the STOP rule. |
| `docs/RESULTS.md` (edited) | New section "Stability of reasons" (Tables 8–11), every value PENDING REAL RUN. Worded "retraining-variation set; a lower bound". |
| `tests/test_rashomon.py`, `tests/test_stability.py`, `tests/test_gate.py` (new) | Tests for Tasks 4.1, 4.3/4.5 and 4.4. |
| `tests/fixtures/lesson.py` (new) | The lesson-00 "Your turn" exercise as a test oracle. |
| `tests/test_engine.py`, `tests/test_schemas.py` (edited) | Gated engine end to end, live vs batch on 200 applicants, R1-08 validator, and the Step 3 warm-ups R2-01 and R2-02. |

## The §5.3 / §5.4 resolution (unstable opaque family)
**The two readings are compatible, so no change request is needed.**

- **§5.4's own table uses the same word for a sayable family.** Its `generic` row reads "when: neither". That is the case of a *sayable* family that fails both its own check and its group's check. The §5.3 pseudocode handles exactly that case by putting the family in `dropped_unstable` and adding `generic()` only when `stated` is empty. So in §5.4, "generic" means "takes the 'neither' branch".
- **"Straight" means skipping the coarse check.** "Goes straight to generic" for an opaque family therefore means: skip the coarse check (`not opaque(f)` in §5.3) and take that same branch. The family is dropped. Generic wording appears only if nothing else was stated, and an opaque family **never becomes coarse**, which is the BUILD_PLAN 4.4 criterion and R1-01.
- **The lesson-00 answer reads it the same way.** Lesson-00 Q2 (τ = 1.0) says: "Something was said, so no extra generic sentence is added."
- **Both cases are pinned:**
  - `test_unstable_opaque_family_is_dropped_never_coarse_even_if_a_group_is_stable`: other reasons are stated, so the opaque family is dropped and no generic is added;
  - `test_unstable_opaque_family_alone_goes_to_generic_never_coarse`: generic only, even though `grp_one` has Pg = 1;
  - `test_lesson_q2_strict_tau_keeps_one_vague_reason_and_adds_no_generic`.
- **Mutation evidence:** M07 (opaque may go coarse) fails 4 tests; M09 (always add generic) fails 9.

## Assumptions (stated, not silently chosen)
1. **Candidate 0 is a byte copy of the deployed `model.ubj`, not a retrain.** The gate asks whether equally good models agree with *the deployed* model, so the copy guarantees it is in the set bit for bit, and it saves one fit. Its `fit_seconds` comes from the reference manifest. The test asserts that its PD equals the reference's PD exactly.
2. **Perturbation draws** go candidate by candidate: seed, then subsample, then colsample. This keeps the list prefix-stable, so extending towards `max_candidates` never changes earlier models (tested). `seed ~ U{0..seed_max}` includes `seed_max`. Colsample is uniform on [c − 0.1, c + 0.1] ∩ [0.4, 1.0], rather than a clipped draw. For the real grid (c ∈ {0.5, 0.8}) nothing is clipped, so the two readings coincide.
3. **Extension rule (C8):** if fewer than `min_members` pass ε after `n_candidates`, more are trained one at a time up to `max_candidates`, with re-selection after each (tested).
4. **"Bootstrap-CI ε" (DEC-05)** is `ref_val_auc − lower bound of its 95% bootstrap CI` (1,000 resamples of valid, from `rashomon.auc_bootstrap`). It is stored in `set.json` as `eps_bootstrap_ci`.
5. **The member bootstrap holds the reference's own top-k fixed and resamples all M members, the reference included.** The deployed model's reasons are what a letter states; the other models are second opinions. So `bootstrap_members(F_all, stat_fn, n_boot, seed, k, level)` with `stat_fn(P)` has no `ref_idx` (see Deviations).
6. **`top1_agreement` includes the reference** in its denominator, as P does. `mean_topk_jaccard` excludes it, per C9.
7. **An applicant with no positive family** counts as "not unstable" in U and U1, and states the generic reason. Two empty top-k sets have Jaccard 1.
8. **Grid sensitivity is reported for two sets,** because §4.5's "using those models as well" reads both ways:
   - `grid_only`: the in-ε grid models;
   - `members_plus_grid`: the members plus the in-ε grid models, minus the grid's best config. That config *is* the reference, so it must not vote twice.
   Both use the Rashomon `best_val_auc − ε`.
9. **`pct_reasons_specific` counts opaque families stated at level `specific`** (their label is vague). A second column, `pct_reasons_specific_sayable`, counts sayable families only. This answers the Step 3 R1-08 note.
10. **A family merged into an already-stated coarse group** (dedupe) is not put in `dropped_unstable`, because it passed via its group. Neither the pseudocode nor C11 says where to record it, and C11's schema has no field for it (see Notes).
11. **The generic reason keeps `stability = None` in gated records,** because it has no source family and so no P.
12. **Gated and ungated reasons have separate tag folders** (changed in round 1, R1-05). The gated run writes `artifacts/reasons/reasons-gated-v<n>-<git7>/` under the `CURRENT.json` key `reasons_gated`; the ungated run keeps `reasons-v<n>-<git7>` under `reasons`. The gated manifest adds `set.json` and `family_shap.npy` as inputs.

## Key implementation choices
| choice | alternatives | why | where |
|---|---|---|---|
| One vectorised `slot_levels` rule used by `apply_gate` (1 row) and `gate_summary` (all rows) | separate loop for the sweep | The sweep numbers then always describe exactly what letters state; no Python loop over applicants. A test compares `gate_summary` against a per-row `apply_gate` loop on 300 random rows; M23 (no dedupe in the summary) is caught. | `gate.py` |
| `member_family_shap` shared by the batch (`--compute-shap`) and live gating | separate code paths | Live and batch P come from the same function and numbers; identical on 200 applicants (test). | `stability.py`, `engine.py` |
| Bootstrap P = (integer vote counts) / M in float64 | sum of float weights counts/M | **Bug found in the smoke sweep:** 6 × (1/6) = 0.9999999999999999 < 1.0 made identical models "unstable" at τ = 1.0 (U_hi was 1.0). Fixed and pinned by `test_bootstrap_p_equal_to_tau_stays_stable` (M13 is caught). | `bootstrap_members` |
| Resume = "a candidate counts as done when its row JSON exists"; the row is written after the `.ubj` | re-scoring existing `.ubj` files | A disconnect mid-save leaves no row, so the model is retrained, never half-read. The run folder is named in `CURRENT.json` before the first fit, so a fresh clone after a disconnect finds it. A changed plan is refused. | `rashomon.py` |
| CHECKPOINT 4-A is config (`min_members`) plus a raised `RashomonSetError` at the end of training and in every consumer | a warning only | A set that needs a change request can never silently feed letters. The training run still writes `set.json` first, so the numbers can be pasted. | `rashomon.py`, `stability.load_study`, `engine.load_bundle` |
| `matplotlib.figure.Figure` (no pyplot) | `pyplot` + `use("Agg")` | No global backend state; same on Windows, CI and Colab. matplotlib is already a dependency. | `plot_tau_tradeoff` |

## Commands run and real outputs
All commands were run from `D:\veri_reason` with `.venv\Scripts\python` unless noted. `<scratch>` = `C:\Users\vishnu\AppData\Local\Temp\claude\09536c64f502b823\84491fa9-efa7-4235-b3e9-384516049fdf\scratchpad`.

### Warm-up (Step 3 review R2-01, R2-02)
```
python -c "import hashlib, numpy as np; print(hashlib.sha256(np.array([0.123456, 0.0, 1.0], dtype=np.float32).tobytes()).hexdigest())"
95024a718740f80e746a68dbeec7bfb8e5056f59c8fe513703bc2d2c8b267350      <- the literal in the test
pytest tests/test_schemas.py -q -k pinned              -> 1 passed, 8 deselected
pytest tests/test_engine.py -q -k writer_input_keeps   -> 1 passed, 11 deselected
```
On the mutation copy, the reviewer's surviving Step 3 mutants are now caught: N3 (hash float64 bytes) fails 1 test, and N7 (`letter_numbers_allowed=[]`) fails 1 test (table below).

### Task tests
```
pytest tests/test_rashomon.py -q    -> 10 passed in 10.53s
pytest tests/test_stability.py -q   -> 17 passed in 1.78s
pytest tests/test_gate.py -q        -> 12 passed in 1.66s
pytest tests/test_engine.py -q      -> 16 passed in 12.75s
pytest tests/test_schemas.py -q     -> 10 passed in 0.12s
```
One test was wrong at first and was fixed honestly. `test_bootstrap_resamples_models_and_brackets_the_estimate` asserted that the CI contains U, and it failed (`0.9133 < 0.91`). That property does not hold for a percentile bootstrap of a thresholded statistic (see "Bootstrap bias" below). The test now asserts what the method guarantees: a real width that is reproducible from the seed.

### Local synthetic smoke run (Task 4.1/4.2/4.3/4.4/4.5 verify)
`<scratch>/smoke/setup.py` wrote `cfg.yaml`. It is `configs/default.yaml` with only two overrides: paths to `<scratch>/smoke/{data,artifact,results}`, and `xgb` set to `FAST_XGB` (learning_rate 0.1, 300 rounds, early stop 20). It also wrote the processed tables from `synthetic_table(5000, seed=11)` and `tax.yaml`, the mini taxonomy with F1 → `fam_a` and F2 → `fam_b` (split so that members can disagree). `cfg8.yaml` = `cfg.yaml` + `rashomon.min_members: 5`.
```
python -m verireason.model.train  --config cfg.yaml          (12 grid fits)
python -m verireason.model.policy --config cfg.yaml          -> threshold 0.7304, test n 750, n_rejected 168

python -m verireason.model.rashomon --config cfg.yaml --sample 5000 --n 3      (the BUILD_PLAN command)
{"model_id": 0, "seed": 42, "subsample": 0.8, "colsample_bytree": 0.5, "best_iteration": 78, "val_auc": 0.868238379267791, ...}
{"model_id": 1, "seed": 67355, "subsample": 0.8832422945590706, "colsample_bytree": 0.5928710561492507, ...}
{"model_id": 2, "seed": 89027, "subsample": 0.7370690956986451, "colsample_bytree": 0.4590021074551367, ...}
set.json: members [0, 1, 2], n_excluded_by_eps 0, ref_in_set true, ref_val_auc_ci [0.84266, 0.89364],
          eps_bootstrap_ci 0.02558, sample 5000, checkpoint_4a_problems ["only 3 members, need >= 30"]
{"tag": "rashomon-v1-12b2f5a", "n_trained": 3, "runtime_seconds": 1.6}   {"peak_rss_mb": 279.6}
RashomonSetError: CHECKPOINT 4-A failed, STOP and raise a change request: only 3 members, need >= 30
(re-run, resumed, nothing retrained)  -> exit code 1

python -m verireason.model.rashomon --config cfg.yaml --n 8                    (new plan, resume on)
ValueError: artifact\rashomon\rashomon-v1-12b2f5a holds a run with a different plan: bump rashomon.version, or rerun with --no-resume to overwrite it

python -m verireason.model.rashomon --config cfg8.yaml --n 8 --no-resume       -> exit 0
8 candidate rows; set.json: members [0, 1, 2, 4, 5, 7], n_candidates 8, n_excluded_by_eps 2, ref_in_set true,
checkpoint_4a_problems []; {"n_trained": 8, "runtime_seconds": 1.9}  {"peak_rss_mb": 280.5}

python -m verireason.reasons.stability --compute-shap --config cfg8.yaml --taxonomy tax.yaml   -> exit 0
{"n_candidates": 8, "n_grid": 12, "n_test": 750, "n_rejected": 168, "n_families": 4, "runtime_seconds": 0.3, "peak_rss_mb": 308.6, ...}

python -m verireason.reasons.stability --config cfg8.yaml --taxonomy tax.yaml                  -> exit 0
"n_models": 6, "U": 0.03571, "U_ci": [0.02381, 0.04167], "U1": 0.0, "U1_ci": [0.0, 0.0],
"pct_top1_disagree": 0.0, "mean_topk_jaccard": 0.98294, "n_ref_topk_slots": 376, "n_borderline_slots": 1,
"multiplicity": {"pct_rejected_by_each_model": [100.0, 97.62, 96.43, 92.86, 93.45, 96.43],
                 "pct_rejected_by_all": 88.10, "pct_approved_by_any": 11.90}
family  n_in_ref_topk   mean_P
 fam_a            157 0.998938
 fam_b            141 0.971631
 score              0      NaN
 other             78 1.000000

python -m verireason.reasons.stability --sweep --config cfg8.yaml --taxonomy tax.yaml          -> exit 0
 (first run, BEFORE the bootstrap fix) tau 1.0: U 0.041667, U_lo 0.02381, U_hi 1.000000, U1_hi 1.0  <- the bug
 (after the fix)
 tau        U    U_lo     U_hi  U1  U1_lo  U1_hi  pct_reasons_specific  pct_reasons_specific_sayable  pct_letters_generic_only  expected_false_specific  pct_top1_specific
 0.5 0.023810 0.00000 0.035714 0.0    0.0    0.0             98.936170                     78.191489                       0.0                  0.00224              100.0
 0.8 0.035714 0.02381 0.041667 0.0    0.0    0.0             98.404255                     77.659574                       0.0                  0.00045              100.0
 1.0 0.041667 0.02381 0.041667 0.0    0.0    0.0             98.138298                     77.393617                       0.0                  0.00000              100.0
    eps  n_members  n_excluded_by_eps  ref_in_set        U  ...  is_bootstrap_ci_eps
0.00200          5                  3        True 0.035714 ...                False
0.00500          6                  2        True 0.035714 ...                False
0.01000          7                  1        True 0.035714 ...                False
0.02558          8                  0        True 0.035714 ...                 True
grid_sensitivity: grid_in_eps [0, 2, 6, 10], ref_config_id 2, grid_only n_models 4 U 0.0119,
                  members_plus_grid n_models 9 U 0.0357
files: eps_sensitivity.csv family_instability.csv grid_sensitivity.json rashomon_set.csv summary.json tau_tradeoff.csv tau_tradeoff.png

python -m verireason.reasons.engine --gated --config cfg8.yaml --taxonomy tax.yaml             -> exit 0
"n_rejected": 168, "max_additivity_error": 1.31e-06, "gated": true, "rashomon_set_version": "rashomon-v1-12b2f5a",
"n_reasons_by_level": {"specific": 370, "coarse": 6, "generic": 0}, "runtime_seconds": 0.2, "peak_rss_mb": 305.8
provenance of line 1: rashomon_set_version rashomon-v1-12b2f5a, n_models 6, tau 0.8, top_k 3
a coarse line: {"reason_id": "grp_one", "level": "coarse", "source_family": "fam_b", "ref_rank": 2,
                "stability": 0.1667, "group_stability": 1.0, "label_en": "the first group", "allowed_tips": []}
```
These smoke numbers come from a 5,000-row synthetic table with 3 features. **They say nothing about the real data** and must not be quoted as results.

### Checkpoint 4-C (initial build, 2026-12-05, before review; historical)
```
pytest -q                                           -> 213 passed, 1 skipped in 34.81s
ruff check .                                        -> All checks passed!
ruff format --check .                               -> 63 files already formatted
pytest -q -m "not data and not nli and not llm"     -> 213 passed, 1 deselected in 34.78s
```
The count was 168 before Step 4; 45 tests were added.

### Mutation self-check (on a COPY)
Setup: the repo's `verireason/`, `tests/`, `configs/` and `pyproject.toml` were copied to `<scratch>/mut`, and `PYTHONPATH` was set to the copy. `verireason.__file__` was checked to resolve to the copy. Each mutant was applied to the copy, the listed tests were run, and the file was restored from the repo and checked with `filecmp`. A final `cmp` showed all six touched files identical to the repo. No repo file was mutated. The baseline on the copy was 64 passed. Script: `<scratch>/mutate.py`.
```
M01 specific: P >= tau -> P > tau          -> 3 failed   KILLED     (inclusion threshold)
M02 coarse: Pg >= tau -> Pg > tau          -> 2 failed   KILLED
M03 U: P < tau -> P <= tau                 -> 3 failed   KILLED
M04 eps: >= best-eps -> > best-eps         -> 2 failed   KILLED     (eps selection)
M05 eps: best-eps -> best-2*eps            -> 2 failed   KILLED
M06 eps ignored (keep all)                 -> 2 failed   KILLED
M07 opaque may go coarse                   -> 4 failed   KILLED     (gate coarse/generic branch)
M08 no generic fallback                    -> 4 failed   KILLED
M09 generic always added                   -> 9 failed   KILLED
M10 no dedupe by group                     -> 2 failed   KILLED
M11 bootstrap: no resampling               -> 2 failed   KILLED     (bootstrap resampling)
M12 bootstrap: float32 division            -> 17 passed  SURVIVED   (equivalent, see below)
M13 bootstrap: weights counts/M summed     -> 1 failed   KILLED     (the real bug, now pinned)
M14 group hit: > 0 -> > 1                  -> 4 failed   KILLED
M15 jaccard includes reference             -> 1 failed   KILLED
M16 batch P from all candidates            -> 1 failed   KILLED
M17 resume ignores finished rows           -> 1 failed   KILLED
M18 checkpoint: ref_in_set unchecked       -> 1 failed   KILLED
M19 perturbation: candidate seed fixed     -> 1 failed   KILLED
M20 provenance validator off               -> 1 failed   KILLED
M21 coarse group_stability = P             -> 1 failed   KILLED
M22 multiplicity: > threshold              -> 1 failed   KILLED
M23 gate_summary: no dedupe                -> 1 failed   KILLED
M24 CI tail (1-level)/2 -> 1-level         -> 1 failed   KILLED
N3 (Step3 R2-01) hash float64 bytes        -> 1 failed   KILLED
N7 (Step3 R2-02) no numbers allowed        -> 1 failed   KILLED
```
Two gaps were found by this round and fixed before the final run above:
- **M16 survived at first.** The gated fixture kept every candidate (`eps = 1.0`), so "batch uses all candidates" equalled "batch uses members". The fixture now trains 6 candidates and drops one from `set.json`, as ε would.
- **M24 is caught** by a new plain-loop oracle test of `bootstrap_members`.

**M12 is equivalent, not a gap.** Under NumPy 2 (NEP 50), comparing a float32 array with a Python-float τ casts τ to float32. So `float32(7)/10 >= 0.7` is True, as an array compare. With float64 it would be False. Measured: `float32 np.float32(0.7) True False`. τ always comes from YAML as a Python float.

## Tests
At the initial build, `pytest -q` → **213 passed, 1 skipped** (historical; the 1 skip was the data-marked test, which runs now that the real data is present; final counts are in "Checks at hand-in" at the end). New or changed tests cover:
- perturbations: deterministic, prefix-stable, in range, clipped;
- selection: ε respected, exclusions reported, boundary `== best − ε` kept;
- CHECKPOINT 4-A messages and the error;
- resume: skips finished models, and only a model without its row is redone;
- a different plan is refused;
- the extension up to the cap;
- the hand 3×2×4 array, with tie rules, P == τ, and fewer than k;
- the lesson-00 exercise (P, Pg, the gate at τ 0.8/1.0/0.6) and lesson Q2;
- the gate branches: specific, coarse, generic, dedupe, stable opaque, unstable opaque (both cases), P == τ, no positive family;
- `gate_summary` against `apply_gate`;
- identical models giving a zero-width CI, including at τ = 1.0;
- the bootstrap oracle;
- the τ/ε/grid tables;
- the gated provenance;
- live vs batch identical for 200 applicants. The comparison is not trivial: it holds coarse reasons and specific reasons with P < 1;
- a failed 4-A set refused by `load_bundle`;
- the R1-08 validator.

## Results (numbers)
| quantity | value |
|---|---|
| `set.json` members, `n_excluded_by_eps`, `ref_in_set`, reference val-AUC CI | PENDING REAL RUN |
| U [CI], U1 [CI] at τ = 0.8, ε = 0.005 | PENDING REAL RUN |
| τ table, ε table, grid table | PENDING REAL RUN |
| Rashomon training runtime, peak RSS | PENDING REAL RUN |
| SHAP batch runtime, peak RSS | PENDING REAL RUN |
| gated letters by level | PENDING REAL RUN |

The only numbers in this report are synthetic smoke outputs and test counts, all shown above with their commands.

## Colab instructions (Vishnu: please run)
Prerequisites: P3 (Kaggle data), then `01_eda`, `02_train`, `03_audit` and `04_reasons` (P9, P10, P12). Push this step's code to GitHub first, so the clone has it.

Open `notebooks/05_rashomon.ipynb` in Colab, set `REPO_URL`, then run the cells top to bottom.
1. Mount Drive, clone, install, set the Drive paths, and print Python/RAM. No secrets are needed.
2. Copy `results/model` from Drive. **PASTE** the `fit_seconds`, `median_grid_fit_seconds` and `projected_rashomon_hours` line.
3. **Training cell:** `python -m verireason.model.rashomon --config configs/default.yaml`.
   - **Expected runtime:** about `projected_rashomon_hours` (= 40 × the reference fit time; example arithmetic only: 40 × 3 min ≈ 2 h). It can be up to 60 fits if fewer than 30 pass ε.
   - **PASTE** all output: the candidate lines, `set.json`, the tag line, `peak_rss_mb` and `%%time`.
   - **If Colab disconnects:** rerun all cells from the top. Finished models are skipped. Do not edit `configs/default.yaml` in between.
   - **If it ends in `RashomonSetError: CHECKPOINT 4-A failed`, STOP** and paste the output. That is a change request (fewer than 30 members, or the reference outside the set).
4. `--compute-shap`: family SHAP for all candidates plus the 12 grid models. It is expected to be small next to training (estimate). **PASTE** the JSON and `%%time`.
5. Summary (Task 4.3). **PASTE** `summary.json`, the family table and `%%time`.
6. `engine --gated` (Task 4.4; this regenerates `reasons.jsonl`). **PASTE** the JSON.
7. `--sweep` (Task 4.5). **PASTE** the three tables and `%%time`.
8. Copy `results/stability` to Drive. Optionally download `tau_tradeoff.png`.

## Deviations from plan
- **The notebook is named `05_rashomon.ipynb`, not `04_rashomon.ipynb`,** because `04_reasons.ipynb` already exists.
- **`sample_perturbations(n, cfg, ref_params)`** takes the reference's tuned params as a third argument. The centre c of the colsample range is a tuned value from the reference manifest, not a config value.
- **`bootstrap_members(F_all, stat_fn, n_boot, seed, k, level)`** has no `ref_idx`, and `stat_fn` takes P only. The reference top-k is fixed and lives in the `stat_fn` closure. `k` and `level` come from config, so there are no magic numbers.
- **`select_rashomon` returns a dict,** as BUILD_PLAN 4.1 says (C8's signature says `list[str]`). The dict holds `members` plus the facts that `set.json` needs.
- **CHECKPOINT 4-A is enforced by exception.** It is not only a manual stop: `require_checkpoint_4a` runs in training, in `load_study` and in `load_bundle(gated=True)`.
- **`grid_sensitivity` reports two sets** (Assumption 8).
- **Four config keys were added:** `rashomon.version`, `rashomon.min_members`, `stability.boot_seed` and `stability.ci_level`.
- **`generic_reason` moved from `engine.py` to `gate.py`,** to avoid a circular import. Engine behaviour is unchanged, and the Step 3 tests pass.
- **The gated engine test uses a split mini taxonomy and k = 2.** With k = 3 and the mini taxonomy, every P was 1.0 (probed), so the comparison would have been trivial.

## Notes for later steps
- **Bootstrap bias (for the orchestrator; may matter for the §1.4 verdict).** U counts P < τ, a thresholded statistic. Its 95% percentile member-bootstrap CI can be off-centre and can even exclude the point estimate. This was measured on random synthetic arrays (M = 20, n = 300, k = 2):
  - τ 0.6: U 0.913, CI (0.818, 0.910);
  - τ 0.8: U 0.937, CI (0.927, 0.937);
  - τ 0.5: U 0.750, CI (0.590, 0.817).

  The design is unchanged, and the architecture's percentile CI is implemented as frozen. If the real CI looks lopsided, a DECISION may be needed before Step 7: for example, also report the bootstrap mean, or use a basic or BCa interval. RESULTS.md already carries a one-line caveat.
- **Step 8 (service).** Build the bundle once at start-up with `load_bundle(cfg, taxonomy_path, gated=True)` and pass `bundle.tax`. Live gating costs M extra `pred_contribs` and margin calls on one row per request (M ≈ 40). Step 8's latency bench should measure this.
- **Step 5/6.** Coarse reasons carry the group's `aliases` and no tips. Generic carries the generic aliases. A family merged into a coarse group is recorded only through the first family's `source_family`; C11 has no field for the merged ones. Add one only if the audit needs it.
- **Step 7.5.** `tau_tradeoff.csv` and `eps_sensitivity.csv` carry U, U_lo and U_hi per setting for the "sensitive to settings" grid. When the reference is outside the set at some ε, U is NaN by design.
- **Step 3's unsayable audit** still reads `contribs_ref.npy`, which the gated run rewrites identically. The gated run overwrites the ungated `reasons.jsonl` in the same tag folder. The ungated reasons can be regenerated at any time without `--gated`.
- The smoke and mutation folders are in the session scratchpad only. Nothing was written to `/tmp` or the Git root.

## Round 1 fixes (review `docs/reviews/step-04-round-1.md`)
| id | resolution |
|---|---|
| R1-01 | **Fixed per D-006 (Vishnu chose B).** The percentile CI is unchanged; `bootstrap_replicates` was split out and `bootstrap_members` keeps its API. `ci_summary` adds the verdict hull [min(lo, U), max(hi, U)], the bootstrap mean and the bias (mean − U) for both U and U1. These reach `summary.json` (`U_hull`, `U_boot_mean`, `U_boot_bias`, and the same for U1) and the τ and ε tables (`*_hull_lo/hi`, `*_boot_mean`, `*_boot_bias`). The plot shades the hull. RESULTS.md states the rule. Tests: `test_ci_summary_hand_case_hull_mean_and_bias` (replicates 0.1/0.2/0.3/0.6 with point 0.5 give CI (0.175, 0.375), hull (0.175, 0.5), mean 0.3, bias −0.2); `test_verdict_hull_always_contains_the_point_estimate` (τ 0.5–1.0; the data includes a CI that misses U); plus hull and bias asserts on `summary.json`, the τ table and the ε table. Mutants on a scratchpad copy (`mutate_d006.py`, run on `test_stability.py` and `test_engine.py`): D1 hull dropped → 2 failed, KILLED; D2 bias sign flipped → 4 failed, KILLED; files restored and checked with `cmp`. Full suite at that point (after D-006, before round 2; historical): `pytest -q` → 227 passed in 40.15s; ruff check and format clean. |
| R1-02 | **Fixed.** Three tests were added: `test_run_summary_uses_the_set_members_not_all_candidates` (`run_summary` on `gated_study`, with 5 of 6 candidates; U and U1 recomputed from `family_shap.npy[members]`), `test_u_and_ci_gives_u1_its_own_top1_interval` (U1_ci equals a direct `bootstrap_members` call on the top-1 mask, and differs from U_ci), and candidate 0's threshold equals `fit_threshold(ref PD on valid, reject_share)` in `test_train_candidates_writes_the_run_folder`. On a scratchpad copy, K13, K14 and K18 each now fail 1 test (output below). |
| R1-03 | **Fixed.** The module docstring, the `bootstrap_members` docstring and RESULTS.md now say the same sentence: "the reference's top-k mask is fixed; all M models, the reference included, are resampled". This matches the code. If R1-01 changes the method, the sentence will be revisited with it. |
| R1-04 | **Fixed.** The `U_lo <= U <= U_hi` assertion was removed from `test_tau_sweep_...`, and only `U_lo <= U_hi` is kept, with a comment explaining why. If R1-01 = B, the hull makes the property guaranteed, and the assertion can come back. |
| R1-05 | **Fixed.** `run_engine(gated=True)` uses the tag kind `reasons-gated` and the CURRENT key `reasons_gated`. The ungated run is unchanged (`reasons`, which the Step 3 unsayable audit reads). New test: `test_gated_and_ungated_runs_use_separate_tag_folders`. Its mutant (R05) fails 3 tests. |
| R1-06 | **Fixed.** `compute_shap` now loads one booster at a time and saves each model's `F` and `pd` to `shap_parts/<model>.npz`. Each part is written to a temporary file and then renamed, so a disconnect never leaves a half-written part. A rerun skips the existing parts. Parts made for another taxonomy file, threshold or applicant set are deleted and redone (`shap_parts/plan.json`). New test: `test_compute_shap_resumes_from_saved_parts` (no recompute on rerun; a deleted part is the only one redone; output identical). Its mutant (R06) fails 1 test. The Step 8 note (build the DMatrix once per request) stays a note for Step 8. |
| R1-07 | **Accepted.** `grid_only` is kept with its `n_models`. RESULTS.md Table 11 now says a member-bootstrap CI over fewer than 10 models is not meaningful. |

```
pytest tests/test_rashomon.py tests/test_stability.py tests/test_engine.py -q   -> 45 passed (after R1-02)
pytest tests/test_engine.py tests/test_audit.py tests/test_stability.py -q     -> 62 passed (after R1-03/04/05)
pytest tests/test_engine.py tests/test_stability.py -q                         -> 37 passed (after R1-06)
```
Mutants were run on a fresh copy in `<scratch>/mut` with `PYTHONPATH` pointed at the copy, using `<scratch>/mutate_r1.py` on the five Step 4 test files (69 tests). Each file was restored from the repo and checked with `filecmp`; a final `cmp` showed all three files identical to the repo.
```
K13 U1 CI uses ref_topk              -> 1 failed, 68 passed   KILLED
K14 summary on all candidates        -> 1 failed, 68 passed   KILLED
K18 threshold fitted on test         -> 1 failed, 68 passed   KILLED
R05 gated reuses the ungated tag     -> 3 failed, 66 passed   KILLED
R06 parts never reused               -> 1 failed, 68 passed   KILLED
```
Full checks after round 1 (2026-12-05, before CR-01 and the D-006 change; historical):
```
pytest -q                 -> 217 passed, 1 skipped in 36.03s
ruff check .              -> All checks passed!
ruff format --check .     -> 63 files already formatted
```
One escape slip was caught during the fixes. A scripted edit wrote a raw newline inside `"
"` in `compute_shap`; ruff reported it as a syntax error, and it was corrected with Edit. A grep then confirmed that every `+ "
"` in `stability.py`, `rashomon.py` and `engine.py` is the literal escape.

**Note for Step 5:** load the gated reasons from `CURRENT.json["reasons_gated"]`.

### Re-check after CR-01 (2026-12-05, before D-006; historical) (architecture v1.1, commits 21544d4 and ea63276) and the real Steps 1–3 runs
After the session break, the uncommitted Step 4 tree was re-checked:
- `git status` and `git diff`: only the intended Step 4 changes, plus `docs/STATE.md` (edited by the orchestrator). The `configs/default.yaml` diff holds only the 4 Step 4 keys.
- A fixed-string grep found every original line that a mutant had targeted present once, and no mutant text anywhere in `verireason/`. All round-1 tests are present. No file was left mutated.
- The Step 4 code does not depend on which installment features exist, so CR-01 needed no Step 4 change.
```
pytest -q                 -> 225 passed in 35.84s   (now includes CR-01's tests and the data-marked test, which runs with the real data present)
ruff check .              -> All checks passed!
ruff format --check .     -> 63 files already formatted
```

## Round 2 fixes (review `docs/reviews/step-04-round-2.md`)
| id | resolution |
|---|---|
| R2-01 | **Fixed, with a per-model fingerprint.** `shap_part` now stores the sha256 of the model file in each part and reuses the part only if it matches the file now on disk. A part with no fingerprint (the older format) counts as stale. This fingerprints the actual member models, so it also catches a retrain with the same plan on changed data, which a hash of `plan.json` would miss. The parts plan (taxonomy, threshold, applicants) still clears every part when it changes. **Tests:** `test_compute_shap_never_reuses_parts_of_retrained_models` (retrain with `--no-resume` and a new `rashomon.seed` into the same folder, resume `--compute-shap`; the result equals a recompute from empty `shap_parts/` and differs from the old SHAP) and `test_compute_shap_redoes_all_parts_when_the_taxonomy_changes` (same models, new taxonomy; this pins the plan-mismatch branch that the fingerprint alone would not catch). **Mutants** on a scratchpad copy (`mutate_r2.py`, run on the 5 Step 4 test files, baseline 74 passed): N4 (stale parts never cleared) → 1 failed, KILLED; F1 (model fingerprint ignored) → 1 failed, KILLED. |
| R2-02 | **Fixed.** `test_ci_summary_hull_extends_down_when_the_point_is_below_the_ci`: replicates 0.4/0.5/0.6/0.7 with point 0.1 at the 50% level give CI (0.475, 0.625), hull (0.1, 0.625), mean 0.55 and bias 0.45. Mutants: N1 (hull low side dropped) → 1 failed, KILLED; N5 (hull built around the mean) → 3 failed, KILLED. Each file was restored from the repo and `cmp` confirmed it identical. |
| R2-03 | **Fixed.** Every earlier count in this report is now labelled with the point at which it was taken ("historical"). The single final block below is the hand-in state. |

## Checks at hand-in (2026-12-07, after round 2; this is the final state)
```
.venv\Scripts\python -m pytest -q        -> 230 passed in 87.51s (0:01:27)
.venv\Scripts\ruff check .               -> All checks passed!
.venv\Scripts\ruff format --check .      -> 63 files already formatted
```

## Real-data run (2026-12-07, Vishnu's PC)

The orchestrator ran these; the full log is `results/runs/step04_rashomon.log`. Outputs are in `results/stability/`.

| command | time | key output |
|---|---|---|
| `python -m verireason.model.rashomon --config configs/default.yaml` | 28 min 44 s | 40 candidates; ε = 0.005 keeps all 40 (0 excluded); reference in set |
| `python -m verireason.reasons.stability --compute-shap ...` | 1 min 56 s | family SHAP for all 40 members and the 12 grid models |
| `python -m verireason.reasons.stability ...` | 9 s | see summary below |
| `python -m verireason.reasons.engine --gated ...` | 10 s | gated reasons for 9,226 rejected test applicants |
| `python -m verireason.reasons.stability --sweep ...` | 34 s | τ, ε and grid tables, plot |

**Summary** (`summary.json`, τ = 0.8, k = 3, 40 models, 9,226 rejected, 1,000 member-bootstrap resamples):
- U = 0.3685, CI [0.3538, 0.3773], bias −0.0002. In 36.9% of letters, at least one of the reference model's top-3 families is unstable.
- U1 = 0.0021, CI [0.0020, 0.0030]. The #1 reason is unstable in 0.2% of letters.
- Top-1 disagreement 4.56%; mean top-3 Jaccard 0.879.
- Multiplicity: 72.8% of the rejected are rejected by all 40 models, and 27.2% would be approved by at least one.
- τ sweep (`tau_tradeoff.csv`): U = 0.175 / 0.227 / 0.292 / 0.369 / 0.469 / 0.673 at τ = 0.5 / 0.6 / 0.7 / 0.8 / 0.9 / 1.0. Generic-only letters are 0% / 0% / 0% / 0.01% / 0.04% / 0.39%.
- ε sensitivity: ε = 0.002 keeps 39 models (U = 0.3873); ε ≥ 0.005 keeps 40 (U = 0.3685).
- Grid sensitivity: 11 in-ε grid models alone give U = 0.428 [0.354, 0.481]; members plus grid (50) give U = 0.390 [0.373, 0.408].
