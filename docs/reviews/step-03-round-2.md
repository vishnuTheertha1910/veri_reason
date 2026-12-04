# Review: step 03 (Reason engine), round 2
Verdict: APPROVED
Summary: All six round-1 findings are resolved, and every round-1 surviving mutant (M1–M5), plus the NaN and empty guards, now fails at least one test. The R1-05 taxonomy check is a single `is` identity test, simple and correct. Of 7 new mutants, 5 are caught and 2 survive; both are MINOR and can be fixed later without blocking Step 4.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | The end-to-end test now checks every line: `applicant_id`, `request_ref`, `pd`, `shap_sha256` and the stated ids against `stated_reasons(F[i])`. It also compares the batch with `build_reasons` on the first, middle and last rows. M1, M2 and M3 each now fail 1 test (my rerun on a scratch copy). |
| R1-02 | resolved | The code now raises when the max is not finite or is above `tol`, and raises a clear `ValueError` on an empty batch. Both new tests exist, and both guard mutants (M6, M7) now fail. |
| R1-03 | resolved | The docstring now calls the hash a fingerprint of the stored row, not a cross-machine check, cites the measured 62%, and says to verify recomputations with `np.allclose`. The test has been renamed honestly. |
| R1-04 | resolved | The tips equality assert and `test_pd_exactly_at_the_threshold_is_rejected` were added. M4 and M5 now fail. |
| R1-05 | resolved | `ModelBundle.tax` is loaded from the same file that is hashed. `assemble_reasons` raises if `tax is not bundle.tax`, and because both the batch and the single path go through it, one check covers both. Disabling the check (N1) fails 1 test. The `build_reasons` signature is unchanged. |
| R1-06 | resolved | The 1,000-row command is now shown, the scratch overrides are listed, and RESULTS.md has a Step 3 section (Tables 5–7) with every value marked PENDING REAL RUN. |
| R1-07 | resolved (note accepted; rejection of batch pre-ranking accepted) | Using one code path for the service and the batch is a valid reason. |
| R1-08 | deferred to Step 4, accepted | This is a reasonable deferral, since Step 4 changes `Provenance`. Step 4 review will check it. |

## Findings

### R2-01 [MINOR] The C11 hash byte format is not pinned by any test (mutant N3 survives)
Where: `verireason/artifacts.py` `sha256_array`; `tests/test_schemas.py`.
Problem: Removing the `.astype(np.float32)`, so that float64 bytes are hashed, keeps all 54 tests green. Every test compares `sha256_array` with itself, so the C11 formula `np.round(row, 6).astype(float32).tobytes()` is never fixed. A later refactor could silently change every `shap_sha256` and break comparisons with stored `reasons.jsonl` and audit records.
Fix: Add one golden-value test. Hash a fixed small array, for example `np.array([0.1234564, -0.0, 1.0])` with 6 decimals, and assert the hex digest equals a literal, computed once as `hashlib.sha256(np.array([0.123456, 0.0, 1.0], dtype=np.float32).tobytes()).hexdigest()`.

### R2-02 [MINOR] `letter_numbers_allowed = [request_ref]` is untested (mutant N7 survives)
Where: `engine.assemble_reasons` (`letter_numbers_allowed=[request_ref]`); `tests/test_engine.py`.
Problem: Setting `letter_numbers_allowed=[]` keeps all 54 tests green. In Step 6, verifier R5 would then flag the application reference in every letter as an unjustified number. The 1,000-letter natural false-alarm rate (§7.1) would be inflated, and nothing here would catch it.
Fix: In `test_writer_input_keeps_wording_and_drops_every_number`, assert `reasons.letter_numbers_allowed == ["ref-9"]` and `writer_input.numbers_allowed == ["ref-9"]`.

## Commands run
```
.venv/Scripts/python -m pytest -q          → 168 passed, 1 skipped in 19.22s
.venv/Scripts/ruff check .                → All checks passed!
.venv/Scripts/ruff format --check .       → 55 files already formatted
```
Mutation experiments: repo code copied to `<scratchpad>/mut2`, `PYTHONPATH` set to that copy, and the file restored from the repo after each mutant. A final `cmp` confirmed all three files were restored. No backups were written outside the scratchpad, and repo files were not touched. Each run used `pytest tests/test_engine.py tests/test_audit.py tests/test_shap_groups.py tests/test_schemas.py`; the baseline was 54 passed.
```
M1 ref = str(X_rej.index[0])                      → 1 failed   (was surviving)
M2 pd_rej[row] -> pd_test[row]                    → 1 failed   (was surviving)
M3 F[row] -> F[-row]                              → 1 failed   (was surviving)
M4 to_writer_input allowed_tips=[]                → 1 failed   (was surviving)
M5 decide(...) -> pd > threshold                  → 1 failed   (was surviving)
M6 drop isfinite guard                            → 1 failed
M7 drop empty-batch guard                         → 1 failed
N1 tax identity check disabled                    → 1 failed
N2 shap hash drops the bias column                → 2 failed
N3 hash float64 bytes (no float32 cast)           → 54 passed  (SURVIVES, R2-01)
N4 F = contribs[:, 1:] @ M (off-by-one columns)   → 10 failed
N5 stated label_en = family.id                    → 1 failed
N6 ref_rank starts at 0                           → 1 failed
N7 letter_numbers_allowed = []                    → 54 passed  (SURVIVES, R2-02)
```
Note: the builder applied its own mutation re-check to the real `engine.py`, with a backup in the scratchpad and a `cmp` restore. The files are identical to what I reviewed, so this had no effect. Guideline §3 asks for mutation runs on a copy, so future steps should use a copy.
