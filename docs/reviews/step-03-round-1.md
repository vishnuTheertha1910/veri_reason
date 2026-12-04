# Review: step 03 (Reason engine), round 1
Verdict: CHANGES_REQUIRED
Summary: The SHAP maths, margin space, bias handling, indicator-matrix grouping, positive-only top-k, opaque/protected handling and approved→None all match C6/C11/§5.3/§5.4, and the full suite and ruff are green. Two MAJOR gaps remain. First, the batch run's applicant↔reasons alignment is only tested on line 0: three misalignment mutations stay green. Second, the additivity guard lets NaN through, so the one check that must fail closed fails open. Both fixes are small.

## Findings

### R1-01 [MAJOR] Batch alignment of applicant, PD and SHAP is tested on line 0 only; three misalignment mutations survive
Where: `tests/test_engine.py::test_run_engine_writes_one_reasons_line_per_rejected_test_applicant` (lines 193-194); `verireason/reasons/engine.py` lines 291-295.
Problem: The report says the end-to-end test covers "the row ↔ line alignment". It only checks `records[0].provenance.shap_sha256 == sha256_array(contribs[0])`. Nothing checks `applicant_id`, `pd` or `stated` for any line, and nothing checks any line after the first. I ran mutation experiments on a scratch copy of the code, using the 4 Step 3 test files with 50 tests. All three mutations stayed green:
- M1: `ref = str(applicant)` became `ref = str(X_rej.index[0])`. Every letter then carries the first applicant's id. Result: 50 passed.
- M2: `pd_rej[row]` became `pd_test[row]`. The PD now comes from the unfiltered test array, which is the wrong applicant. Result: 50 passed.
- M3: `F[row]` became `F[-row]`. Line 0 stays correct and every other line gets another applicant's reasons. Result: 50 passed.

In the real run, any of these would attach roughly 9.2k sets of reasons to the wrong people while every hash still looked consistent. This is the core correctness claim of `reasons.jsonl`, and of the audit trail (O8) built on it.
Fix: In that test, check every line, not just the first:
- rebuild `X_test`, `pd_test` and the rejected mask from `load_split_matrices` and `predict_pd`;
- assert `[r.applicant_id for r in records] == [str(i) for i in X_rej.index]`;
- assert `[r.pd for r in records] ≈ pd_test[rejected]`;
- assert `[r.provenance.shap_sha256 for r in records] == [sha256_array(c, d) for c in contribs]`;
- for each line, assert `[s.reason_id for s in r.stated]` equals `stated_reasons(F[i], tax, k)`, where F comes from `group_to_families(contribs, NAMES, tax)`.

Better still, assert that `build_reasons(ref, ref, X_rej.iloc[[i]], ...)` gives the same `stated`, `pd` and `shap_sha256` as line i for a few rows. That pins the module docstring's claim that the service and the batch "can never disagree". I checked that batch and single-row `pred_contribs` are bit-identical on this machine (300 rows, max |diff| = 0.0), so an exact equality assert is safe.
Interview risk: "How do you know the reasons in line 4,000 belong to applicant 4,000?" Today the honest answer is "line 0 is tested".

### R1-02 [MAJOR] `check_additivity` fails open on NaN and crashes unhelpfully on empty input
Where: `verireason/reasons/shap_groups.py` lines 87-96 (`check_additivity`).
Problem: `max_error > tol` is False when `max_error` is NaN. A single NaN in F, bias or margin turns `additivity_error(...).max()` into NaN, so the whole batch check passes silently and returns NaN. I ran this:
```
check_additivity(F=[[nan, 0.1]], bias=[0.], margin=[0.1], tol=1e-3)  -> nan   (no exception)
check_additivity(empty arrays)  -> ValueError: zero-size array to reduction operation maximum which has no identity
```
`run_engine` would then write `"max_additivity_error": NaN` into the manifest, and a NaN value is not valid JSON. The Step 3 "Done when" criterion ("≤ 1e-3 on every rejected test applicant") would be unverified while the run reports success. This is the guard whose only job is to fail closed. NaN contributions are unlikely from XGBoost, but this guard exists precisely for the unexpected case, and fixing it costs one token. With zero rejected rows, for example after a threshold or path mix-up, the run dies with a numpy reduction error instead of a clear message.
Fix:
- Use `if not np.isfinite(max_error) or max_error > tol: raise ShapAdditivityError(...)`. Equivalently, `if not (max_error <= tol)`.
- Raise a clear `ValueError("no rows to explain")` when `len(F) == 0`. Alternatively, have `run_engine` refuse `n_rejected == 0` explicitly.
- Add `test_nan_contribution_raises` and `test_empty_batch_raises` to `tests/test_shap_groups.py`.

### R1-03 [MINOR] `sha256_array` docstring and test overstate what rounding buys
Where: `verireason/artifacts.py` lines 35-45; `tests/test_schemas.py::test_sha256_array_ignores_noise_below_the_rounding_and_the_zero_sign`.
Problem: The docstring says rounding means "noise far below the rounding (a different BLAS, a different CPU) does not change the hash". Rounding gives no tolerance: any noise that crosses a rounding boundary changes the hash. I measured this on random float32 rows of 133 values (scale 0.1, 2,000 trials each):
- a 1-ulp change in every element changed the hash in **62%** of rows;
- a 1-ulp change in a single element changed it in 0.2%.

The test only proves the cherry-picked pair 0.1234561 and 0.1234562, which round to the same value. On one machine, batch and single-row contributions are bit-identical (see R1-01), so the hash works as an identity fingerprint of the stored row. It is not a cross-platform reproducibility check. The hashing itself follows the frozen C11 rule, so the code is fine. Only the claim is wrong.
Fix:
- Reword the docstring: "fingerprint of the stored row; rounding removes the -0.0 and sub-1e-6 representation differences of this row, but two runs on different hardware may still differ in the last digit. Verify by recomputing contribs and comparing with np.allclose(atol=1e-5), not by hash equality."
- Rename the test to say what it shows: same-after-rounding values give the same hash.
- Record a note for Step 8 (audit endpoint) and Step 4: compare recomputed SHAP with a tolerance, never by `shap_sha256` across machines.
Interview risk: "Your docstring says a different CPU won't change the hash. Show me." That claim cannot be defended.

### R1-04 [MINOR] Two more mutations survive: the writer's tips and the reject boundary at engine level
Where: `tests/test_engine.py::test_writer_input_keeps_wording_and_drops_every_number`; `engine.build_reasons` line 230.
Problem: Both mutations stayed green (50 passed):
- M4: `to_writer_input` emits `allowed_tips=[]`. The LLM would then never see the approved tips.
- M5: `build_reasons` uses `pd > threshold` instead of `decide(...)`. This changes who gets reasons at exactly PD == threshold.

`decide` itself is tested in Step 1, so M5 matters only if someone inlines the comparison. M4 is a real gap, because tips are part of the WriterInput contract.
Fix:
- Add `assert [r.allowed_tips for r in writer_input.reasons] == [s.allowed_tips for s in reasons.stated]`.
- Add a tiny test that builds a `ModelBundle` with `threshold = predict_pd(x)[0]` exactly and asserts that `build_reasons` returns a `Reasons`, not None.

### R1-05 [MINOR] `ModelBundle.taxonomy_sha256` is not tied to the `tax` object actually used
Where: `engine.py` `ModelBundle` (lines 64-77), `load_bundle` (line 103), `build_reasons(..., bundle, tax, cfg)`.
Problem: The bundle hashes a taxonomy file, but `build_reasons` and `assemble_reasons` take `tax` as a separate argument. A caller, such as the Step 8 service, can load the bundle from one taxonomy path and pass a different `Taxonomy`. Provenance would then certify a hash that does not describe the wording in the letter. `run_engine` avoids this only because it happens to use the same path twice.
Fix: Load the `Taxonomy` inside `load_bundle` and store it on the bundle as `bundle.tax`, so one object carries both the rules and their hash. Then drop the separate `tax` parameter, or assert that it `is bundle.tax`. The architecture's `build_reasons(..., models, tax, cfg)` signature permits this, since only the bundle's contents are unspecified. This is a small change to an undefined helper, not a design change.

### R1-06 [MINOR] Traceability gaps in the report and RESULTS.md
Where: `docs/steps/step-03-report.md`, "Commands run"; `docs/RESULTS.md`.
Problem:
- The line `rows 1000 max_err 1.3113021850585938e-06 nan_F1 137 nan_REGION 106` has no command or script shown. Per the "no invented numbers" rule, every number needs its command.
- The demo uses `<scratch>/cfg.yaml`, but the overrides it applied (paths, 5,000 rows, FAST_XGB?) are not listed.
- Task 3.4 lists `docs/RESULTS.md` among the files to touch, but it has no Step 3 section with PENDING REAL RUN rows for `n_rejected`, max additivity error, % top-1 opaque, % any-top-3 opaque and % top-1 other.
Fix:
- Paste the exact snippet or command for the 1,000-row line, or delete the line, since the pytest result already proves the acceptance criterion.
- List the scratch-config overrides.
- Add a Step 3 block to RESULTS.md with PENDING markers, matching the Step 2 block.

### R1-07 [SUGGESTION] Small simplification and a Step 4 runtime note
Where: `engine.stated_reasons`, `engine.run_engine`.
- Efficiency at about 9.2k × 132 is not a risk. `contribs` is 9.2k × 133 × 4 B ≈ 4.9 MB, and F is about 0.5 MB. The only row loop does a 13-entry `family_index` and dict rebuild plus one Pydantic dump per row, which takes about a second in total. `load_split_matrices` loads all three splits, which was already measured in Step 1. No change is needed.
- `pred_contribs` is the cost: TreeSHAP is O(T·L·D²) per row. Step 4 runs it for 40 Rashomon models, so record the real `runtime_seconds` from notebook 04 and use it to budget Step 4 (about 40× this cell) before Task 4.x starts.
- Optional: compute `ranked_positive(F, k)` once for the batch and pass each row's ranks in. This removes the per-row 1-row argsort, but the gain is cosmetic.

### R1-08 [SUGGESTION] Make the "ungated" provenance self-checking
Where: `service/schemas.py` `Provenance`; `engine.py` `UNGATED_*` constants.
Assessment: `tau=0.0`, `n_models=1` and `rashomon_set_version="none"` is **acceptable and not misleading**. With M = 1 and τ = 0, §5.3's gate keeps exactly the ref top-k, which is the ungated behaviour. `stability=None` and `"none"` make the state visible, and using `cfg.stability.tau=0.8` would have been the misleading choice.
- Optional: add a `model_validator` on `Provenance` that requires `rashomon_set_version == "none"` ⇔ (`tau == 0.0` and `n_models == 1`). Step 4 then cannot ship a gated record with ungated fields, or the reverse.
- Step 4 metrics such as `pct_reasons_specific` should state whether opaque families stated at level `specific` count as specific, because they carry a generic-sounding label.

## Builder's deviations: assessment
| deviation | verdict |
|---|---|
| `WriterReason` typed model instead of `list[dict]` | Accepted. Same JSON keys, and it makes "no float to the LLM" structural. `contains_float` recurses into nested models and `float \| None`, which I verified by reading `annotation_types`. |
| `k` read from `cfg.stability.top_k` | Accepted. This removes a magic 3, and `top_k` is recorded in the output. |
| shared `ranked_positive` | Accepted. It keeps the audit identical to the engine. The stable-sort tie rule is tested (reversing the tie order fails 1 test). Swapping `stable` for `quicksort` is an equivalent mutant at K ≤ 16, where numpy uses insertion sort, so it is not a gap. Step 4's `topk_positive` should reuse it. |
| new config keys (`shap.hash_decimals`, `reasons.version`, `letter.*`) | Accepted. The placeholders are clearly fake (`.example` reserved TLD, no digits, so verifier R5 is not triggered), and "Example Finance Ltd" matches C11. |
| `--sample` not implemented | Accepted for this step. The engine's work is small and the synthetic CLI demo covers the path. |
| opaque families ranked and stated with their own label, no tips | Correct per §5.3 ("opaque f → its generic family label") and §5.4, and confirmed by the orchestrator. |

## Correctness checks that passed (no finding)
- **Contributions.** `pred_contribs` is in margin space, with the last column as the bias (`contribs[:, p]`). Moving the bias to column 0 fails 8 tests.
- **Booster.** The model is the early-stopping slice `booster[: best_iteration + 1]` (`train.py`:92), so `predict_pd`, `pred_contribs` and `output_margin` all use the same trees.
- **Grouping.** F = C[:, :p] @ M with a p × K 0/1 matrix in `family_index` order. The hand example and the column-order tests are real, not tautological.
- **Additivity.** The check compares against `output_margin=True`, summed in float64. The categorical + NaN test asserts that NaN is present and that the categorical column has a non-zero contribution.
- **Ranking.** Only positive families are ranked (`> 0`, so 0 is excluded), with -1 padding masked in the audit (`present & opaque[ranked]`). An all-negative row gives the single generic reason.
- **Protected families.** They are never stated: `family_index` excludes them and `map_features` raises if any model feature maps to one.
- **Approved applicants.** They get None, with `decide` using `>=`.
- **Unsayable audit.** It rebuilds F from `contribs_ref.npy` with the manifest's feature order and refuses a different taxonomy hash. `.gitattributes` forces LF, so the taxonomy hash is the same on Windows and Colab.
- **Secrets.** The notebook reads secrets via `userdata`, prints presence only and scrubs the token from the clone URL.

## Commands run
```
.venv/Scripts/python -m pytest -q                → 164 passed, 1 skipped in 19.29s
.venv/Scripts/ruff check .                      → All checks passed!
.venv/Scripts/ruff format --check .             → 55 files already formatted
```
Mutation experiments ran on a scratch copy of `verireason/`, `tests/`, `configs/` and `pyproject.toml`, with `PYTHONPATH` set to the copy (I confirmed `verireason.__file__` pointed at the copy). Each run used `pytest tests/test_engine.py tests/test_audit.py tests/test_shap_groups.py tests/test_schemas.py`, and the baseline was 50 passed. The copy was restored from the repo after each mutation, and `cmp` confirmed the restores. Repo files were never touched.
```
M1 engine: ref = str(X_rej.index[0])                    → 50 passed (SURVIVES)
M2 engine: pd_rej[row] -> pd_test[row]                  → 50 passed (SURVIVES)
M3 engine: F[row] -> F[-row]                            → 50 passed (SURVIVES)
M4 engine: to_writer_input allowed_tips=[]              → 50 passed (SURVIVES)
M5 engine: decide(...) -> pd > threshold                → 50 passed (SURVIVES)
G1 shap_groups: kind="stable" -> "quicksort"            → 50 passed (equivalent mutant at K<=16)
G2 shap_groups: ties to higher index                    → 1 failed  (caught)
G3 shap_groups: bias = contribs[:, 0]                   → 8 failed  (caught)
A1 audit: opaque_mask inverted                          → 3 failed  (caught)
S1 artifacts: drop "+ 0.0" (-0.0 normalisation)         → 1 failed  (caught)
S2 artifacts: decimals + 2                              → 1 failed  (caught)
```
Probes (`.venv/Scripts/python -c ...`):
```
check_additivity(NaN in F)                   → returns nan, no exception
check_additivity(empty arrays)               → ValueError: zero-size array to reduction operation maximum ...
sha256_array, 1-ulp noise on all 133 values  → hash changes in 0.6205 of 2,000 rows
sha256_array, 1-ulp noise on one value       → hash changes in 0.002 of 2,000 rows
batch vs single-row feature_contribs (300 rows, synthetic) → max |diff| 0.0, bitwise equal True
```
Housekeeping: a stray backup file `/tmp_e.bak` was created at the Git-Bash root (`<Git install dir>/tmp_e.bak`) by my first mutation attempt. It is a copy of `engine.py` and is safe to delete. The safety check blocked me from deleting it.
