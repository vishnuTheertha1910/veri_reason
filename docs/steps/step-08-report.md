# Step 08: Service (Tasks 8.1–8.5)
Status: DONE-PENDING (list prices only). The code, tests, Docker image, local and container benchmarks are DONE and were run here. Only the list-price ₹ per 1,000 letters is PENDING: Vishnu supplies the prices (DEC-13). Not committed.

## What was built
| file | purpose |
|---|---|
| `verireason/service/audit.py` | 8.1: SQLite `letters` table (§8.3 schema incl. `letter_ref TEXT UNIQUE`), WAL, append-only UPDATE/DELETE triggers; `connect`, `init_db`, `insert_record`, `get_record`, `letter_ref_taken`. |
| `verireason/service/schemas.py` | + `LetterRequest` (exactly one input), `LetterResponse`, `AuditRecord` (field order = column order). |
| `verireason/service/auth.py` | 8.2 (D-001): `load_keys` (env `VERIREASON_API_KEYS`, blanks dropped), `key_id` = sha256[:8], `require_api_key` (bytes `hmac.compare_digest` against every key, no early exit, 401 `{"detail":"Unauthorized"}`, fail closed). |
| `verireason/service/api.py` | 8.3: `/health` (open), `POST /v1/letters`, `GET /v1/letters/{id}/audit`. Startup loads the gated bundle (40 Rashomon members), schema, `test_features.parquet`, rule context and template in a lifespan hook (not at import). Raw path = `downcast` → `build_application_features` → `apply_schema` (the training code). Fallbacks to the template for writer errors. |
| `verireason/service/bench.py` | 8.5: `letter_cost_inr`, `percentiles`, `cost_per_1000`, `summarise`, `run_bench`, `machine_spec`; CLI `--n-template/--n-llm` and `--replay N --mode template`. |
| `configs/default.yaml` | `service.{gated, writer: groq, audit_db_path, required_fields}` (127 = 113 raw + 14 aggregates). |
| `Dockerfile`, `.dockerignore` | 8.4: `python:3.12-slim`, lock as constraints, `xgboost` → `xgboost-cpu==3.3.0`, core deps from pyproject, `pip install --no-deps .`, non-root uid 10001, urllib HEALTHCHECK. Allow-list `.dockerignore` (no data, artefacts, results, `.env`). |
| `.github/workflows/ci.yml` | + `docker` job: build, print size, fail if `pip list` shows torch/transformers/minicheck. |
| `.gitignore` | + `*.db-wal`, `*.db-shm` (SQLite WAL side files can hold applicant ids). |
| tests | `test_audit_store.py` (8), `test_auth.py` (10), `test_api.py` (30, incl. the 5 D-001 tests), `test_parity.py` (2, `data`), `test_bench.py` (7); fixture `tests/fixtures/service_world.py` (real column names + real taxonomy/verifier/template, tiny XGBoost). |

## Key implementation choices
1. **Raw-field parity via `downcast`.** The service applies `data.load.downcast` before `build_application_features`, so raw floats become float32 as in `data/interim` and the ratios are bit-identical to training. Without it, float64 ratios would differ from training by about 1 float32 ulp. (`api.features_from_application`)
2. **`required_fields` cannot drift.** At startup, a null probe row goes through `build_application_features`, and its columns must equal `feature_schema.json`. A protected field in the list also raises. (`api.check_required_fields`)
3. **letter_ref is checked before it is used, not on IntegrityError (deviation, see below).**
4. **The approval path** computes the PD once with `predict_pd` + `decide`, and calls `build_reasons` only for a rejection, so the approve audit row still has `pd`.
5. **Fallbacks used only by the service** (`api.write_letter`):
   - an `openai.APIError` raised by the client (e.g. 401 or a connection error) → template, `fallback_reason="api_error"`;
   - no writer key → template, `"writer_unavailable"`.
   Errors the client returns, `server_error` included, go to the template through the existing `produce_letter` (STATE note).
6. **`LockedClient`** serialises LLM calls, because `LLMClient`'s throttle state is not thread-safe and the sync handlers run in a thread pool.
7. **`Annotated[..., Depends(...)]`.** Auth runs before body validation, so an unauthenticated caller gets a 401 rather than a schema error (tested).

## Commands run and real outputs
```
pytest tests/test_audit_store.py -q            -> 8 passed
pytest tests/test_auth.py -q                   -> 10 passed
pytest tests/test_parity.py tests/test_api.py -q -m "data or not data"   -> 32 passed
pytest tests/test_bench.py -q                  -> 7 passed
```
Local service (`uvicorn verireason.service.api:app --port 8000`, throwaway key in env, never printed):
```
GET /health -> {"status":"ok","model_version":"ref-v1-ea63276","taxonomy_version":"tax-1.0"}
template POST 200 reject template None
reasons [('credit_bureau_score','specific'), ('documents_verification','specific'), ('employment_stability','specific')]
audit {'rashomon_set_version':'rashomon-v1-a4bde47','tau':0.8,'n_null_fields':2,'latency_ms_reasons':1449.6,'latency_ms_total':1452.5}
letter_ref in letter: True
application POST 200 reject same reasons: True
protected key -> 422      no key -> 401
llm POST 200 llm None failed: [] writer: openai/gpt-oss-120b tokens: 635 268 writer_ms: 1102.4 verifier_ms: 8.2 total_ms: 2553.9
llm POST 200 llm None failed: [] writer: openai/gpt-oss-120b tokens: 542 208 writer_ms: 869.4 verifier_ms: 3.1 total_ms: 2281.5
```
`python -m verireason.service.bench --n-template 200 --n-llm 0 --out results/service/bench_local.json` (native Windows uvicorn), as recorded in `results/service/bench_local.json`:
```
template client_wall_ms n=200 p50=1485.4 p95=1820.2 ; latency_ms_reasons p50=1475.7 p95=1810.4
```
Docker (`docker info` worked):
```
docker build -t verireason .                         -> exit=0; xgboost_cpu-3.3.0 manylinux wheel installed
docker image inspect verireason --format '{{.Size}}' -> 255632465   (docker images: 1.12GB)
docker run --rm verireason pip list | grep torch|transformers|minicheck|xgboost|nvidia -> only "xgboost-cpu 3.3.0"
docker run -d --env-file .env -e VERIREASON_API_KEYS -v artifacts:ro -v data/processed:ro -v results/model:ro -p 8001:8000 verireason
GET /health -> {"status":"ok","model_version":"ref-v1-ea63276","taxonomy_version":"tax-1.0"}
```
`python -m verireason.service.bench --base-url http://127.0.0.1:8001 --n-template 200 --n-llm 1 --out results/service/bench.json` (the deployed container), as recorded in `results/service/bench.json` (date 2026-12-08T05:15:37Z):
```
template: client p50=982.4 p95=1172.0 ; reasons p50=968.0 p95=1158.2 ; total p50=968.5 p95=1159.2 ; 200/200 template
llm (n=1): client 2323.8 ; reasons 970.2 ; writer 1337.6 ; verifier 5.0 ; path llm ; cost actual 0.0, list_price null (PENDING)
machine: AMD64 Family 25 Model 68, 16 logical CPUs, 15.8 GB RAM, Windows 11 host (container in Docker Desktop's Linux VM)
```
Key leak check: `grep -c -F -f apikey.txt container.log uvicorn.log results/service/audit.db` → 0, 0, 0 (the container log had 415 lines).

Real LLM calls: **3 of the 5 allowed** (2 smoke + 1 bench), all Groq.

## Tests
- `pytest -q` → **584 passed, 1 skipped** (83.9 s; no test is marked `llm`, so it made no real calls).
- `pytest -m "not data and not nli and not llm"` (CI set) → 581 passed, 4 deselected.
- `ruff check .` → All checks passed. `ruff format --check .` → 109 files already formatted.
- Import graph: `tests/test_model_check.py -k service` → 2 passed. The service loads no model_check, torch or transformers.

Mutants (scratch copy only; `git status` and greps confirm the repo sources are unchanged):
| id | mutation | result |
|---|---|---|
| M1 | auth keeps blank key entries | KILLED (2 failed) |
| M2 | auth returns the raw key as key id | KILLED (3 failed) |
| M3 | fallback catches only `APIStatusError` | KILLED (1 failed) |
| M4 | UPDATE trigger removed | KILLED (1 failed) |
| M5 | `INSERT OR REPLACE` (it bypasses the delete trigger) | KILLED (1 failed) |

## Results (numbers)
| metric | value | source |
|---|---|---|
| template p50 / p95, deployed container, client | 982.4 / 1172.0 ms | bench.json |
| template p50 / p95, native Windows uvicorn | 1485.4 / 1820.2 ms | bench_local.json |
| LLM path (Groq, rules-only), n=1 | 2323.8 ms client; writer 1337.6; verifier 5.0 | bench.json |
| image size (unpacked, on disk) | **1.12 GB** (`docker system df -v`; 725 MB of it is the dependency layer). Not the 255.6 MB from `image inspect`, which is the compressed layer content (the push/pull size under Docker Desktop's containerd snapshotter) | docker |
| ₹ per 1,000, actual | 0.0 | bench.json |
| ₹ per 1,000, list price | **PENDING** (prices null) | bench.json |
| parity | 100 real test applicants, all 132 features equal | test_parity |

**Finding:** latency is dominated by the live gate (40 members × `pred_contribs` on one row, about 1 s). The verifier takes about 5 ms. The LLM p50/p95 rests on n=1, so it is only an illustration. A run with n_llm=100 is not done (quota).

## Deviations from plan
1. **letter_ref uniqueness.** CR-02 says "regenerate once on IntegrityError". The ref is printed in the letter and audit rows cannot be updated, so the handler checks `letter_ref_taken` before writing the letter and redraws once. A second clash raises. The UNIQUE constraint still backs it.
2. **Docker run** also mounts `results/model` read-only, because `load_bundle` reads `results/model/baseline.json` (the threshold). This was not in the plan's command.
3. **Unknown keys include `WEEKDAY_/HOUR_APPR_PROCESS_START`** (the dropped columns), so a full raw `application_train` row is refused with a 422. The protected keys are refused by name.
4. **ShapAdditivityError** is not turned into a generic letter. It gives a 500, because it has never been observed (engine docstring). Noted, not built.
5. **`bench --n-llm 100` was not run** (budget of 5 calls). It is n=1.

## Vishnu: please run
1. Fill in `pricing:` in `configs/default.yaml`: Groq (and Gemini) `price_in/out_usd_per_1m`, `source_url`, `retrieved_on`, plus `usd_inr` with its source. Then rerun the bench with `--n-llm` per §2.1 quota (e.g. 100):
   `docker run ... verireason` (command below), then `python -m verireason.service.bench --base-url http://127.0.0.1:8001 --n-template 200 --n-llm 100`
2. Add `VERIREASON_API_KEYS=<your key>` to `.env` (it is not there now; I used a throwaway key from the environment).
3. Optional: `python -m verireason.service.bench --base-url http://127.0.0.1:8001 --replay 500 --mode template` to fill a dashboard audit DB. Mount a host folder at `/app/results/service` if the DB must outlive the container.
4. Push and check that the CI `docker` job passes.

Docker run (PowerShell). Pass only the two variables the service needs, not the whole `.env` (least privilege; R1-07). Set them in the shell first, e.g. `$env:GROQ_API_KEY=...`; `-e NAME` with no value passes the value through without showing it:
```
docker build -t verireason .
docker run -e GROQ_API_KEY -e VERIREASON_API_KEYS -v ${PWD}/artifacts:/app/artifacts:ro -v ${PWD}/data/processed:/app/data/processed:ro -v ${PWD}/results/model:/app/results/model:ro -p 8000:8000 verireason
```
(The round-0 container run used `--env-file .env`, so the container's environment also held the Kaggle and Gemini keys. Do not repeat that.)

## How to call the API (PowerShell)
```
$h = @{ "X-API-Key" = "<YOUR_KEY>" }
Invoke-RestMethod http://localhost:8000/health
$r = Invoke-RestMethod -Method Post http://localhost:8000/v1/letters -Headers $h -ContentType "application/json" -Body '{"applicant_id":"369836","mode":"template"}'
$r.decision; $r.final_letter
Invoke-RestMethod "http://localhost:8000/v1/letters/$($r.letter_id)/audit" -Headers $h
```

## Notes for later steps
- Step 9: the dashboard reads `results/service/audit.db`, read-only and in WAL mode. The container's DB lives inside the container unless a folder is mounted at `/app/results/service`.
- On the applicant path, `n_null_fields` counts NaN in the stored *feature* row, so the 365243 placeholder counts as null there but not on the raw path (docstring).
- One real Groq letter passed all rules without quoting the reference number. R4/R7 do not require the ref. This is a Step 6/7 question, not a Step 8 one.
- `downcast` on a 1-row, 127-column frame emits a pandas PerformanceWarning (fragmentation). It is harmless and not silenced.
- For the orchestrator or architect: the ARCHITECTURE §10 wording "append-only by trigger" should say that the triggers stop casual SQL edits only. Production tamper evidence needs a hash chain or WORM storage (now stated in the `audit.py` docstring; the builder does not edit architecture files).
- README (Step 10): the audit route returns any client's row to any valid key. Per-client scoping by `client_key_id` belongs to the multi-tenant production path.

## Round 1 fixes (review `docs/reviews/step-08-round-1.md`)
| finding | resolution |
|---|---|
| R1-01 MAJOR | Fixed. New trigger `letters_no_replace` (BEFORE INSERT, on an existing `letter_id` or non-NULL `letter_ref`), plus `PRAGMA recursive_triggers=ON` in `connect()`. Tests: a raw `INSERT OR REPLACE` from a plain connection on the same id, and on the same ref, raises, and the row stays `reject`. The docstring now states the limit (DROP TRIGGER or file replacement) and the production path (hash chain or WORM). Mutant MR (trigger disabled) KILLED (2 failed). |
| R1-02 | Fixed. `docs_url`, `redoc_url` and `openapi_url` set to None. A test asserts the routes are exactly `/health` + 2 keyed routes, and that `/docs`, `/redoc` and `/openapi.json` give 404. |
| R1-03 | Fixed. Real-data parity is now exact (NaN = NaN, else `==`) and also asserts an equal PD. **Finding:** mutant MA (no `downcast`) still SURVIVED exact parity. The parity inputs come from float32 data, and for float32-representable inputs, float64 division rounded to float32 gives the same result as float32 division. New CI test `test_ratios_use_float32_inputs_like_training` uses an amount pair where the two differ (136876.1715 / 54131.9089 → 2.528567 vs 2.5285673). MA KILLED. |
| R1-04 | Fixed. `test_letter_ref_clash_is_redrawn_once` covers both the redraw and the raise on two clashes. The race is documented in the `fresh_letter_ref` docstring. Mutant MC KILLED. |
| R1-05 | Fixed. `application` values are `FiniteFloat`. A NaN or Infinity input crashed FastAPI's default 422 body, because it echoes the `nan` input and that is not valid JSON. A custom 422 handler now returns loc, msg and type only, never the caller's values. Test: NaN, Infinity and -Infinity give 422 with type `finite_number`. |
| R1-06 | Fixed. The protected test asserts the detail starts with "protected attributes are not accepted" (mutant MD KILLED). New fresh-interpreter test: the service modules never load `verireason.reasons.audit`, and no service source names `protected.parquet` or `load_table("protected"`. |
| R1-07 | Fixed in this report. The run command passes only `-e GROQ_API_KEY -e VERIREASON_API_KEYS`. Image size reported as 1.12 GB unpacked, with what the 255.6 MB means. |
| R1-08 | Cheap items done: `letter_cost_inr` moved to `service/cost.py` (the service no longer imports `bench`); `bench` uses `auth.load_keys`; the CI grep also fails on `xgboost ` and `nvidia-`; the multi-tenant note is under Notes. Not done: pinning the base image by digest. |

Commands, round 1:
- `pytest -q` → **593 passed, 1 skipped** (198.5 s). No `llm`-marked tests exist, so no real calls; still 3 of 5 used.
- `ruff check .` → All checks passed. `ruff format --check .` → 110 files already formatted (after fixing one missing space).
- Mutants on the scratch copy: MA KILLED (1 failed), MC KILLED (1 failed), MD KILLED (1 failed), MR KILLED (2 failed). `git status` shows the repo sources were not mutated.
