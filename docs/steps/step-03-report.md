# Step 03: Reason engine
Status: DONE-PENDING-COLAB. The code, tests and checkpoints are done. All real-data numbers are PENDING REAL RUN because there is no Kaggle data yet (P3 → P9 → P10).

| item | status |
|---|---|
| Task 3.1: `shap_groups.py` (contribs, family grouping, additivity) | DONE |
| Task 3.1 (optional): cross-check against `shap.TreeExplainer` | optional Colab cell, `RUN_SHAP_CHECK = False`, PENDING if wanted |
| Task 3.2: schemas and `sha256_array` | DONE |
| Checkpoint 3-A | DONE |
| Task 3.3: `engine.py` (ungated) and CLI | DONE on synthetic data; real run PENDING REAL RUN |
| Task 3.4: `unsayable_audit`, `family_top1_counts`, `--unsayable` | DONE on synthetic data; real run PENDING REAL RUN |
| Checkpoint 3-B (pytest, ruff, CI marker, mutation check) | DONE |
| Real: rejected count, max additivity error, `reasons.jsonl`, `contribs_ref.npy`, `unsayable.json`, `family_top1.csv` | PENDING REAL RUN (notebook 04) |

## What was built
| file | purpose |
|---|---|
| `verireason/reasons/shap_groups.py` (new) | `feature_contribs` and `predict_margin` (XGBoost native `pred_contribs` / `output_margin`). `family_matrix` builds the p×K 0/1 feature×family matrix. `group_to_families` computes F = C[:, :p] @ M. `additivity_error` and `check_additivity` raise `ShapAdditivityError`. `ranked_positive` gives the vectorised top-k positive families, with ties going to the lower family index. |
| `verireason/service/schemas.py` (new) | `StatedReason`, `Provenance`, `Reasons`, `WriterReason`, `WriterInput` (no float anywhere) and `Letter` (`language: Literal["en"]`). All use `extra="forbid"`. |
| `verireason/artifacts.py` (edit) | `sha256_array(values, decimals)`: round, cast to float32, normalise -0.0, then sha256. |
| `verireason/reasons/engine.py` (new) | `ModelBundle`, `load_bundle` (refuses a `baseline.json` made for another model tag), `stated_reasons` (ungated), `generic_reason`, `assemble_reasons`, `build_reasons`, `to_writer_input`, and `run_engine` plus the CLI. The CLI writes `reasons.jsonl`, `contribs_ref.npy` and `manifest.json` (which includes `feature_names`), then sets `CURRENT.json["reasons"]`. |
| `verireason/reasons/audit.py` (edit) | `opaque_mask`, `unsayable_audit(F_ref, tax, k)`, `family_top1_counts(F_ref, tax)`, `run_unsayable`, and the `--unsayable` CLI flag. Writes `results/audit/unsayable.json` and `results/reasons/family_top1.csv`. |
| `configs/default.yaml` (edit) | `shap.hash_decimals: 6`; `reasons.version: 1`; `letter.lender_name` and `letter.grievance_contact` placeholders, with no digits so that verifier rule R5 is not triggered. |
| `tests/fixtures/synthetic.py` (edit) | `mini_taxonomy_dict` / `write_mini_taxonomy`: 4 non-protected families (2 sayable, 2 opaque, one of them `other`) plus 1 protected family, for the F1/F2/REGION synthetic table. |
| `tests/test_shap_groups.py`, `tests/test_schemas.py`, `tests/test_engine.py` (new); `tests/test_audit.py` (edit) | tests |
| `notebooks/04_reasons.ipynb` (new) | Thin Colab notebook. Setup cells are copied from 03; then it restores `baseline.json`, runs the engine and `audit --unsayable`, copies results to Drive, and has the optional shap cross-check. |

## Key implementation choices
- **Native `pred_contribs`, no `shap` dependency.** This is what ARCHITECTURE C6 specifies. Grouping is a single matrix product (`shap_groups.group_to_families`), and nothing loops over rows. The only row loop is in `run_engine`, which writes one Pydantic record per JSONL line, and that loop is unavoidable.
- **Additivity is summed in float64** (`additivity_error`). The check then measures XGBoost's float32 error, not rounding introduced by our own sum.
- **Ranking includes opaque families (an assumption; see below).** `stated_reasons` ranks all non-protected families (the `family_index` columns). An opaque family in the top-k is stated as `specific`, with its own generic label and no tips. This follows ARCHITECTURE §5.3 ("opaque f → its generic family label") and §5.4. Filtering opaque families out before ranking would make the letter claim reasons that are not the model's top reasons, and Step 4's `topk_positive` ranks over all K families anyway.
- **Ungated provenance: `tau=0.0`, `n_models=1`, `rashomon_set_version="none"`.** With τ=0, every top-k family passes the gate, which is exactly the ungated behaviour. Using `cfg.stability.tau=0.8` here would claim that a gate ran when it did not.
- **Generic fallback when no family is positive.** It uses `reason_id="generic"`, `level="generic"`, `source_family="generic"`, `ref_rank=0` and `family_shap=0.0`. C11 ranks start at 1, so 0 means "not ranked" (`engine.generic_reason`).
- **`letter_numbers_allowed = [request_ref]`.** No grievance-days number is invented; the config has none.
- **`WriterReason` typed model instead of `list[dict]`.** See Deviations.
- **`load_bundle` takes the threshold from `results/model/baseline.json`** and raises if its `model_tag` differs from `CURRENT.json["ref_model"]`.
- **`run_unsayable` rebuilds F from `contribs_ref.npy`** using the feature order saved in the reasons manifest. It refuses a taxonomy file whose sha256 differs from the one the engine used.
- **`unsayable_audit` reports percentages of all rejected applicants.** An applicant with no positive family counts as "not opaque" and is reported in `n_no_positive`.

## Assumptions (stated, not silently picked)
1. The orchestrator's wording "only sayable, positive families become stated reasons" is read as "non-protected, positive families", with opaque ones stated under their own generic label. This is the frozen ARCHITECTURE §5.3/§5.4 rule. If the orchestrator meant "exclude opaque families from ranking", that would be an architecture change and needs a change request.
2. `ModelBundle` is not defined in the architecture. It holds only the booster, the threshold, the model tag and hash, the feature schema version and the taxonomy hash.
3. `pct_any_top3_opaque` keeps its architecture name even though the function takes `k`. `top_k` is recorded alongside it in the output.

## Commands run and real outputs
All on synthetic data. There is no Kaggle data.

```
.venv/Scripts/python -m pytest tests/test_shap_groups.py -q
6 passed in 1.43s
```
Synthetic additivity, measured on 1,000 held-out rows with a categorical column and NaN. It uses the same booster and rows as the `model_and_data` fixture in `tests/test_shap_groups.py`. The command was re-run in round 1 (R1-06) and gave the same output:
```
cd tests && ../.venv/Scripts/python -c "
import test_shap_groups as t
from fixtures.synthetic import mini_taxonomy_dict
from verireason.reasons.taxonomy import Taxonomy
from verireason.reasons.shap_groups import additivity_error, feature_contribs, group_to_families, predict_margin
tax = Taxonomy.model_validate(mini_taxonomy_dict())
b, X = t.model_and_data.__wrapped__()  # the same booster and rows as the pytest fixture
F, bias = group_to_families(feature_contribs(b, X), t.NAMES, tax)
e = additivity_error(F, bias, predict_margin(b, X))
print('rows', len(X), 'max_err', e.max(), 'nan_F1', X.F1.isna().sum(), 'nan_REGION', X.REGION.isna().sum())
"
rows 1000 max_err 1.3113021850585938e-06 nan_F1 137 nan_REGION 106
```
```
.venv/Scripts/python -m pytest tests/test_schemas.py tests/test_config.py -q
17 passed in 0.21s
```
Checkpoint 3-A:
```
pytest tests/test_shap_groups.py tests/test_schemas.py tests/test_train.py tests/test_config.py -q
34 passed in 3.71s
ruff check .   -> All checks passed!
ruff format --check .  -> 1 file would be reformatted (tests/test_shap_groups.py) -> ruff format -> 52 files already formatted
```
```
.venv/Scripts/python -m pytest tests/test_engine.py -q
10 passed in 5.75s
.venv/Scripts/python -m pytest tests/test_audit.py -q
26 passed in 9.16s
```
End-to-end CLI demo on a synthetic 5,000-row table. A scratchpad script, `setup.py`, wrote `<scratch>/cfg.yaml` as `configs/default.yaml` with only these overrides (R1-06):
- `paths.data_dir`, `paths.artifact_dir` and `paths.results_dir` point to `<scratch>/data`, `<scratch>/artifacts` and `<scratch>/results`;
- `xgb` is updated with `FAST_XGB` (`learning_rate: 0.1`, `num_boost_round: 300`, `early_stopping_rounds: 20`).

All other keys are unchanged: the 20% reject share, top_k 3, the 1e-3 tolerance, hash_decimals 6, and the seeds. The script also wrote the processed tables from `synthetic_table(5000, seed=11)` via `write_processed`, and the mini taxonomy as `<scratch>/tax.yaml` via `write_mini_taxonomy`.
```
python -m verireason.model.train  --config <scratch>/cfg.yaml
python -m verireason.model.policy --config <scratch>/cfg.yaml
  "threshold": 0.7303739786148071, test: "n": 750, "n_rejected": 168
python -m verireason.reasons.engine --config <scratch>/cfg.yaml --taxonomy <scratch>/tax.yaml
  "tag": "reasons-v1-8e01ed2", "n_test": 750, "n_rejected": 168,
  "max_additivity_error": 1.3113021850585938e-06, "additivity_tol": 0.001,
  "n_generic_only": 0, "n_with_k_reasons": {"1": 90, "2": 78, "3": 0}, "runtime_seconds": 0.2
python -m verireason.reasons.audit --unsayable --config <scratch>/cfg.yaml --taxonomy <scratch>/tax.yaml
  "n_rejected": 168, "top_k": 3, "opaque_families": ["score", "other"],
  "pct_top1_opaque": 0.0, "pct_any_top3_opaque": 46.42857142857143, "pct_top1_other": 0.0, "n_no_positive": 0
  family sayable n_top1 pct_top1:  fam_a True 168 100.0 | fam_b 0 | score 0 | other 0 | none 0
```
In the demo, at most 2 reasons are ever stated, because only `fam_a` and `other` have features in the synthetic table. The first `reasons.jsonl` line states `fam_a` (rank 1, with a tip) and then `other` (rank 2, label "other information", `allowed_tips: []`), with `stability: null`, `tau: 0.0` and `n_models: 1`.

Checkpoint 3-B:
```
.venv/Scripts/python -m pytest -q                                         -> 164 passed, 1 skipped in 19.40s
.venv/Scripts/ruff check .                                               -> All checks passed!  (an E501 in notebook 04 was fixed first)
.venv/Scripts/ruff format --check .                                      -> 55 files already formatted
.venv/Scripts/python -m pytest -m "not data and not nli and not llm" -q  -> 164 passed, 1 deselected in 19.44s
```
The 1 skip is the existing Step 2 `data` test, which needs the real CSV.

Mutation self-check: each mutation was applied to the real file with a backup in the scratchpad, then restored. `cmp` confirmed each restore was byte-identical. A usage-limit interruption hit just after the 7th mutation. On resume, both files were checked against their backups (identical), and the suite was re-run green (164 passed, 1 skipped) before the 8th mutation.

| mutation | tests run | result |
|---|---|---|
| additivity: drop `+ bias` | shap_groups, engine | 5 failed (caught) |
| additivity: tolerance ×1e6 | shap_groups | 1 failed (caught) |
| positive filter `> 0` → `>= 0` | shap_groups, engine, audit | 3 failed (caught) |
| positive filter removed | shap_groups, engine, audit | 5 failed (caught) |
| top-k slice `:k` → `:k+1` | shap_groups, engine, audit | 3 failed (caught) |
| approved→None inverted | engine | 4 failed (caught) |
| approved→None removed | engine | 1 failed (caught) |
| audit: padding mask `present &` removed | audit | 2 failed (caught) |

## Tests
`pytest tests/test_shap_groups.py` → 6 passed; `tests/test_schemas.py` → 8 passed; `tests/test_engine.py` → 10 passed; `tests/test_audit.py` → 26 passed (5 of them new). The full suite gives 164 passed and 1 skipped.
After round 1: `test_shap_groups` → 8 passed, `test_schemas` → 8, `test_engine` → 12, `test_audit` → 26, which is 54 across the four Step 3 files. The full suite gives 168 passed and 1 skipped (commands under "Review fixes").

What the new tests cover:
- the hand 3-feature/2-family grouping;
- the column order matches `family_index`;
- the contribs width check;
- additivity ≤ 1e-3 with categoricals and NaN;
- broken additivity raises;
- ranking: ties, all-negative rows, and k;
- JSON round-trip with `stability` None and 0.85;
- `WriterInput` has no float, checked recursively through nested models;
- extra keys are rejected;
- `sha256_array` is stable, changes on a 1e-5 change, and ignores sub-rounding noise and -0.0;
- an approved applicant gives None;
- a rejected applicant gets 1–3 positive, descending reasons;
- opaque reasons carry their label and no tips;
- the generic fallback;
- provenance hashes are stable and `shap_sha256` equals the hash of the contribs row;
- `to_writer_input` drops every number;
- the `run_engine` end to end, including the row ↔ line alignment;
- `load_bundle` refuses a foreign `baseline.json`;
- the unsayable percentages on a hand-made F (k=3 and k=2);
- `family_top1_counts` on hand counts;
- `run_unsayable` writes both files and refuses an edited taxonomy.

## Results (numbers)
| number | value | source |
|---|---|---|
| synthetic max additivity error (1,000 rows, cat + NaN) | 1.31e-6 | command above |
| synthetic demo: rejected test applicants / max additivity error | 168 / 1.31e-6 | engine CLI demo above |
| **real** rejected test count | PENDING REAL RUN | notebook 04 |
| **real** max additivity error | PENDING REAL RUN | notebook 04 |
| **real** % top-1 opaque, % any-top-3 opaque, % top-1 other | PENDING REAL RUN | notebook 04 |
| optional max \|pred_contribs − shap\| | PENDING (optional) | notebook 04, last cell |

## Colab instructions ("Vishnu: please run")
Prerequisites: P3 → P9 (01_eda, 02_train) → P10 (03_audit) are done, so Drive holds `data/processed`, `artifacts/models/ref/...`, `artifacts/CURRENT.json` and `results/model/baseline.json`. The real taxonomy must be the signed-off version (P11). If `configs/taxonomy.yaml` changes later, rerun this notebook.

1. Push this code to GitHub (P5) and open `notebooks/04_reasons.ipynb` in Colab. Set `REPO_URL`.
2. Run all cells in order. Setup is the same as notebook 03. The restore cell copies `results/model/` from Drive into the clone.
3. **PASTE** the engine cell output: the whole JSON (`n_rejected`, `max_additivity_error`, `n_generic_only`, `n_with_k_reasons`, `runtime_seconds`, `peak_rss_mb`) and the `%%time` line. If it stops with `ShapAdditivityError`, paste the error.
4. **PASTE** the `audit --unsayable` cell output: `unsayable.json` and the `family_top1` table.
5. Optional: set `RUN_SHAP_CHECK = True` in the last cell and paste the two max |diff| lines, or the error if `shap` cannot read categorical splits.

Expected runtime: unmeasured. The work is one `pred_contribs` call on roughly 9.2k rows (an estimate from DATA_PLAN §4.2), plus loading `features.parquet`. Time is not filled in; the `%%time` line will give it.

Files that stay on Drive: `artifacts/reasons/<tag>/` (`reasons.jsonl`, `contribs_ref.npy`, `manifest.json`), which are never committed. The cell copies `results/audit/unsayable.json` and `results/reasons/family_top1.csv` to Drive; these are committable.

## Deviations from plan
- **`WriterInput.reasons` is `list[WriterReason]`, not `list[dict]`.** The JSON is identical, with the same four keys (`reason_id`, `level`, `label`, `allowed_tips`). The typed model makes "no float reaches the writer" a structural guarantee and rejects extra keys such as `pd`. This is a type tightening, not a design change.
- **`unsayable_audit(F_ref, tax, k)` takes `k`** (from `cfg.stability.top_k`) instead of hard-coding 3.
- **`ranked_positive` was added to `shap_groups.py`.** It is not in the C6 function list. Tasks 3.3 and 3.4 both need the same ranking, and one shared function keeps the audit consistent with the engine.
- **New config keys:** `shap.hash_decimals`, `reasons.version` and the `letter.*` placeholders (no magic numbers in code).
- **`--sample` is not implemented** for the engine CLI. The synthetic end-to-end demo served as the small-data proof.

## Notes for later steps
- **Step 4 (gate):**
  - `topk_positive` can be derived from `ranked_positive`, which already implements the C9 tie rule.
  - `generic_reason` uses the `ref_rank=0` / `source_family="generic"` convention; the gate's all-dropped case should reuse it.
  - Provenance must switch from `tau=0.0`, `n_models=1` to the real τ, M and Rashomon tag.
- **ARCHITECTURE §5.3 vs §5.4 opaque-unstable conflict** (noted in STATE 2026-12-02): it is still to be pinned by a gate test in Step 4.
- **Step 6 (verifier R5):** `letter_numbers_allowed` holds only `request_ref`. A uuid-like ref contains digits, so the number extractor must treat the whole reference as one allowed token.
- **Step 8 (service):** `build_reasons` raises `ShapAdditivityError`, and the service maps it to `fallback_reason="shap_error"`. `family_matrix` is rebuilt per call (cheap); cache it in the bundle if latency needs it.
- **Steps 4 and 8 (from R1-03):** never compare `shap_sha256` across machines. To check a recomputation, compare the recomputed contributions with `np.allclose` (atol ≈ 1e-5). The hash only identifies the stored row.
- **Step 4 budget (from R1-07):** use the real `runtime_seconds` of the notebook 04 engine cell to budget the 40-model `pred_contribs` runs, roughly 40× that cell.
- **Step 4 (from R1-08):** when the gate replaces the ungated fields, consider a `Provenance` validator requiring `rashomon_set_version == "none"` ⇔ (`tau == 0.0` and `n_models == 1`). Also state whether opaque families stated at level `specific` count towards `pct_reasons_specific`.
- **`ModelBundle` now carries `tax` (R1-05):** callers, including the Step 8 service, must pass `bundle.tax` as the `tax` argument. Any other object raises `ValueError`.
- **Audit fixture:** `tests/test_audit.py` imports `run_engine` for its end-to-end fixture, which retrains on synthetic data. It takes about 9 s, which is acceptable.

## Review fixes

### Round 1 fixes (`docs/reviews/step-03-round-1.md`)
| id | severity | resolution |
|---|---|---|
| R1-01 | MAJOR | **Fixed.** `test_run_engine_writes_one_reasons_line_per_rejected_test_applicant` now checks **every** line against its rejected row. It rebuilds `X_test`, `pd_test` and the reject mask, then checks per line: `applicant_id`, `request_ref`, `pd` (approx), `shap_sha256` against each `contribs_ref.npy` row, and the stated reason ids against `stated_reasons(F[i])`. It also checks that the batch equals `build_reasons` on the first, middle and last rows (exact `stated`, `pd` and `shap_sha256`). The reviewer's M1, M2 and M3 now fail (table below). |
| R1-02 | MAJOR | **Fixed.** `check_additivity` raises `ShapAdditivityError` when the max is not finite or above tol, and raises `ValueError("no rows to explain ...")` on empty input. New tests: `test_nan_contribution_raises` and `test_empty_batch_raises`. |
| R1-03 | MINOR | **Fixed.** The `sha256_array` docstring now says it fingerprints the stored row and is not a cross-machine check, cites the measured 62%, and says to verify recomputations with `np.allclose`. The test is renamed `test_values_equal_after_rounding_and_signed_zero_give_the_same_hash`. A note for Steps 4 and 8 is added. |
| R1-04 | MINOR | **Fixed.** The writer-input test now asserts that the tips equal the stated tips, and that fam_a's tip arrives. New `test_pd_exactly_at_the_threshold_is_rejected` builds a bundle whose threshold is exactly the row's PD and expects a `Reasons`. M4 and M5 now fail. |
| R1-05 | MINOR | **Fixed, using the simplest option.** `ModelBundle` gains `tax: Taxonomy`, loaded by `load_bundle` from the same file it hashes. `assemble_reasons`, used by both `build_reasons` and the batch, raises `ValueError` if `tax is not bundle.tax`. `run_engine` uses `bundle.tax`. The architecture's `build_reasons(..., bundle, tax, cfg)` signature is kept. New test: `test_a_different_taxonomy_object_is_refused`. |
| R1-06 | MINOR | **Fixed.** The 1,000-row additivity command is shown and was re-run with identical output. The scratch-config overrides are listed. `docs/RESULTS.md` gains a Step 3 section (Tables 5–7) with every value marked PENDING REAL RUN. |
| R1-07 | SUGGESTION | **Accepted (note only).** A Step 4 budget note is added: about 40× the notebook 04 engine `runtime_seconds`. **Rejected:** precomputing `ranked_positive` for the whole batch, because the gain is cosmetic (about 9.2k cheap 1-row sorts) and one code path for service and batch is clearer. |
| R1-08 | SUGGESTION | **Deferred to Step 4 (note added).** The `Provenance` validator ties the ungated fields together, and those fields only change when the gate lands. Adding it now would constrain a schema that Step 4 is about to change. The `pct_reasons_specific` opaque-counting question is also noted for Step 4. |

Mutation re-check. The reviewer's mutants were applied to the real `engine.py` with a backup at `<scratchpad>/bak/engine.py`, then restored and checked with `cmp`. Tests run: `tests/test_engine.py tests/test_audit.py tests/test_shap_groups.py tests/test_schemas.py` (54 tests).
```
M1 ref = str(X_rej.index[0])                 -> 1 failed, 53 passed   restored
M2 pd_rej[row] -> pd_test[row]               -> 1 failed, 53 passed   restored
M3 F[row] -> F[-row]                         -> 1 failed, 53 passed   restored
M4 to_writer_input allowed_tips=[]           -> 1 failed, 53 passed   restored
M5 decide(...) -> pd_values > threshold      -> 1 failed, 53 passed   restored
G  shap_groups: drop isfinite + empty guard  -> 2 failed, 6 passed (test_shap_groups.py)   restored
```
Commands for round 1:
```
.venv/Scripts/python -m pytest tests/test_shap_groups.py -q                                          -> 8 passed in 1.44s
.venv/Scripts/python -m pytest tests/test_engine.py tests/test_schemas.py tests/test_audit.py -q   -> 46 passed in 13.35s
.venv/Scripts/python -m pytest -q                                                                   -> 168 passed, 1 skipped in 19.08s
.venv/Scripts/ruff check .                                                                          -> All checks passed!
.venv/Scripts/ruff format --check .                                                                 -> 55 files already formatted
.venv/Scripts/python -m pytest -m "not data and not nli and not llm" -q                             -> 168 passed, 1 deselected in 19.14s
```
Housekeeping: the reviewer reports a stray `/tmp_e.bak` at the Git-Bash root, created by the reviewer's own mutation attempt and holding a copy of `engine.py`. It is not from this builder and was not touched. Vishnu can delete it.

## Real-data run (2026-12-05, Vishnu's PC)

The orchestrator ran these; logs are in `results/runs/step03_reasons.log`.
- `python -m verireason.reasons.engine --config configs/default.yaml`: 9,226 rejected test applicants; max additivity error 5.71e-06 against a tolerance of 1e-3; 5.5 s.
- `python -m verireason.reasons.audit --unsayable --config configs/default.yaml`: top-1 reason is opaque for **65.6%**; an opaque family appears in the top 3 for **85.7%**; top-1 is `other` for 1.2%; 0 applicants have no positive family. The top-1 family counts are in `results/reasons/family_top1.csv`. The largest are credit_bureau_score 64.4%, loan_vs_income 15.4%, employment_stability 6.5% and repayment_history 5.3%.
