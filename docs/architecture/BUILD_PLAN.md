# VeriReason: build plan

Version: **v1.2** · Date: 2026-12-07 · Companion to `ARCHITECTURE.md` v1.2 and `DATA_PLAN.md` v1.2 (CR-01 / D-005 split Task 1.4 into 1.4a and 1.4b; about +4.5 h builder time, an estimate, taken from the buffer).

**Changes in v1.2** (CR-02 / D-008, `docs/architecture/CR-02-writer-reasoning-tokens.md` rev 3):
- §2.1 budget at about 1,100 tokens per call (reasoning models), letters per day per provider;
- Tasks 5.2, 5.3, 5.5: per-provider `max_tokens`/`reasoning_effort`, Groq cap-hit handling, `gen_settings` guard, headroom rule, `letter_refs.parquet` and the privacy guard;
- stored-ref notes on Tasks 6.5, 6.6, 7.1–7.4, 8.1, 8.3, 8.5.

**Changes in v0.4.1** (round-4 MINORs, wording only):
- the Step 7 and Step 8 headers, the Step 7 goal bullet and the teacher bullet [R4-01];
- natural-subset recall with n and a Wilson CI in 7.5 [R4-02];
- Groq RPD and TPD from the console in 0.5 and §2.1 [R4-03].

**Changes in v0.4** (Vishnu's DECISIONS applied; no review findings):
- **DEC-01:** Python 3.12.
- **DEC-08 = B:** Task 5.4 is now the Groq writer config; there is no Ollama or Colab writer.
- **DEC-09 = C:** MiniCheck is offline only, and the service is rules-only (6.4, 8.5).
- **DEC-10 = A:** 7.2 is now a second template set, with no rewriter and no spot-check.
- **DEC-16 = A:** 35 h/week × 7; hours ≈ 211, buffer ≈ 34 h. B1–B11 are not applied.
- **DEC-15** is reframed, and the §2.1 budget now covers two quota-bound writers.

**Changes in v0.3** (review round 2):
- Vishnu's manual hours are in the table, and DEC-16 B is a sized cut package (§4) [R2-01];
- calibration is ordered and frozen: dev injectors move to Task 6.6, and calibration becomes Task 7.1 [R2-02].
Format: `docs/ENGINEERING_GUIDELINES.md` §2. Steps 0–10 are kept from the brief. Each step is split into tasks.

**Changes since v0.1** (review round 1; finding ids in brackets):
- 3 h of teaching per step, recomputed schedule, spread buffer and DEC-16 [R1-09];
- LLM call budget and quota decision rule [R1-06];
- taxonomy and gate fixes [R1-01];
- ρ/η/V proxy audit [R1-07];
- member bootstrap and settings grid [R1-02];
- adjudication task 6.6 and claim-sentence scope [R1-03];
- `missing_reason` and `omitted_secondary_reason` [R1-04];
- label spot-check with 5 per type [R1-05];
- raw-field API with a parity test [R1-08];
- schema fixes [R1-10];
- uv lock and Windows [R1-11];
- annotator bias [R1-12];
- English-only schemas [R1-13];
- grid sensitivity [R1-14];
- `xgboost-cpu` Docker image and TreeSHAP cross-check [R1-15].

## Conventions
- Each command is tagged **[local]** or **[Colab]**.
  - [local] means Vishnu's **Windows 11** laptop, with commands given for PowerShell.
  - [Colab] means Colab, or Kaggle notebooks as a fallback. The builder prepares the notebook; Vishnu runs it and pastes the output back.
- Every number in a step report comes from a command shown there.
- **Hours are estimates.** Each step includes **3 h for teaching**: the lesson, the checkpoint, the "Your turn" exercise, grading and re-explaining [R1-09]. Weekly availability is **35 h/week for 7 weeks = 245 h** (DEC-16 = A, confirmed by Vishnu).
- **Checkpoint** means three things: `pytest -q` is green, `ruff check . && ruff format --check .` is clean, and the step's demo command runs.
- Sizes: XS ≤ 1 h · S ≈ 1–3 h · M ≈ 3–6 h. Nothing is L or XL.
- **Dependencies across steps** refer to task ids (e.g. "1.6").

---

## 1. Dependency graph

```
   DEC-01 (Python), DEC-16 (hours) ─┐
 S0 Setup ──────────────────────────┴► S1 Data+baseline ──► S2 Taxonomy+proxy audit ──► S3 Reason engine ──► S4 Rashomon+gate
   │ 0.5 quota → DEC-15 (default writer)     │ (1.6 RAM/time probe sets S4 budget)                                   │
   │                                         │                                                                       ▼
   │                                         │                                              S5 Writer+template ◄─────┘ (gated reasons.jsonl)
   │                                         │                                                     │ (5.5 may continue in background: DEC-12)
   │                                         │                                                     ▼
   │                                         │                                              S6 Verifier (+6.6 dev injectors) ──► S7 Evaluation (7.1 calibration) ──┐
   │                                         │                                                     │                         (7.5 may close later: DEC-12)
   │                                         └──────────── shared feature code (apply_schema) ──► S8 Service (needs S3,S4,S5,S6)
   │                                                                                               │                          │
   │                                                                                               ▼                          ▼
   └── annotator named ──────────────────────────────────────────────────────────────────► S9 Dashboard ──────────────► S10 Write-up
 External long poles (start early, run in background):
   • API quota (0.5) → natural letters (5.5) — budget in §2.1
   • Teammate annotator named in Week 1 → labels during Weeks 5–6 (7.4 → 7.5)
```

**Bottom-up order:** config and artefact helpers → data → model → taxonomy → SHAP → stability → writer → verifier → evaluation → service → dashboard → docs.

**High-risk work comes early:**
- Colab RAM and time probe (1.1, 1.6) in Week 1;
- LLM quota and the DEC-15 rule (0.5) on day 1;
- stability study (S4) in Weeks 2–3, before any LLM work.

---

## 2. Schedule, critical path and buffer

### Hours per step
Build time plus 3 h of teaching for each step.

| step | build | teach | total |
|---|---|---|---|
| S0 | 6 | 3 | 9 |
| S1 | 19.5 | 3 | 22.5 |
| S2 | 12.5 | 3 | 15.5 |
| S3 | 9.5 | 3 | 12.5 |
| S4 | 22 | 3 | 25 |
| S5 | 16 (v0.3: 17.5; 5.4 Ollama notebook → Groq config, −1.5) | 3 | 19 |
| S6 | 22.5 (6.1–6.5 = 17.5; 6.6 dev injectors = 5) | 3 | 25.5 |
| S7 | 29 (7.1 calibration incl. manual = 9.5; 7.2 test templates = 2, v0.3: 4 with rewrites and spot-check; 7.3–7.5 = 13.5; Vishnu's 150 labels = 4) | 3 | 32 (of which 7.5 analysis 5 h + labels 4 h run during Step 8 under DEC-12) |
| S8 | 18 (v0.3: 19.5; no model-check on/off variants in 8.3/8.5, −1.5) | 3 | 21 |
| S9 | 9.5 | 3 | 12.5 |
| S10 | 13.5 | 3 | 16.5 |
| **total** | **178** | **33** | **≈ 211 h** |

### Vishnu's manual work [R2-01]
These hours are included above. All are estimates, assuming about 1.5 min per letter, including reading the supplied reasons.

| item | task | letters | hours |
|---|---|---|---|
| Dev-clean adjudication | 7.1 step 1 | ≤ 100 | ≈ 2.5 |
| Eval-failure adjudication | 7.1 step 4 | ≤ 100 per writer (≤ 200) | ≈ 5 |
| Human-eval labels (Vishnu's share) | 7.5 | 150 | ≈ 4 |
| Taxonomy sign-off | 2.3 | — | ≈ 0.5 (inside 2.3) |

The teammate's 150 labels (≈ 4 h) are not in Vishnu's total.

### Capacity (DEC-16 = A, decided 2026-12-02)
| option | available | planned work | buffer |
|---|---|---|---|
| **A: 35 h/week × 7 (chosen)** | 245 h | ≈ 211 h | **≈ 34 h (14%)** |

- The B1–B11 package is **not applied**. §4.2 keeps it only as a menu of cuts in case of overruns.
- If Vishnu's weekly hours fall below 35, the orchestrator reopens DEC-16 with him.

### Week plan (DEC-16 = A)
| week | work | est. hours |
|---|---|---|
| 1 | S0 (9), S1 (22.5) | 31.5 |
| 2 | S2 (15.5), S3 (12.5), S4 start (4.1, about 5) | 33 |
| 3 | S4 rest (20), **buffer A (5)**, S5 start (5.1–5.2, about 10) | 35 |
| 4 | S5 rest (9), S6 (25.5) | 34.5 |
| 5 | S7 7.1–7.4 plus teaching (23), **buffer B (5)**, S8 start (7) | 35 |
| 6 | S8 rest (14), Vishnu's labels (4), 7.5 analysis (5), S9 (12) | 35 |
| 7 | S9 rest (0.5), S10 (16.5), remaining buffer (18) | 35 |

- Buffer A and buffer B are placed where the external waits land: the Rashomon Colab run, and the quota and labels [R1-09].
- Weeks 1, 2 and 4 also have about 6 h of slack. Total buffer = 5 + 5 + 6 + 18 = 34 h, which matches the capacity row.
- **Critical path:** the one-step-at-a-time rule makes S0→S1→…→S10 serial. The external long poles are the API quota (5.5) and the human labels (7.4 → 7.5). DEC-12 lets both finish in the background.
- **Overrun rule:** if any step overruns its estimate by more than 50%, the orchestrator asks Vishnu for a cut from §4.

### 2.1 LLM call budget [R1-06; v0.4: both writers quota-bound, DEC-08 = B]
Estimates:
- retries ≤ 10% (replaced by measured values after 5.2);
- **about 1,100 tokens per call**, prompt plus output including hidden reasoning [CR-02]. Measured once on Groq at `reasoning_effort=low`: 616 in + 481 out = 1,097. Gemini at `low` is unmeasured; 1,100 is used for it as an estimate until 5.2. Both are replaced by the measured means after 5.2. A Groq 400 call is charged `tokens_in + max_tokens` (estimate, flagged).

| purpose | task | API calls, Gemini | API calls, Groq |
|---|---|---|---|
| quota smoke | 0.5 | ≤ 5 | ≤ 5 |
| prompt smoke | 5.2 | 5 | 5 |
| natural letters (N = 1,000 target, 300 floor) | 5.5 | ≤ 1,100 (floor ≤ 330) | ≤ 1,100 (floor ≤ 330) |
| test injections | 7.2 | 0 (templates, DEC-10 = A) | 0 |
| benchmark, LLM path | 8.5 | 100 if default, else 0 | 100 if default, else 0 |
| dashboard replay (500) | 8.5 | 0 (template mode) | 0 |
| **total** | | **≈ 1,110–1,210 calls; ≈ 1.22–1.33M tokens** | **same** |

(Arithmetic: 1,110 × 1,100 = 1,221,000; 1,210 × 1,100 = 1,331,000. It was 0.95–1.0M at 850 tokens, before CR-02.)

**Rule in Task 0.5 (feeds DEC-15; see ARCHITECTURE §12):**
1. For each provider p, measure RPD_p and TPD_p. For Gemini, read AI Studio. For Groq, Vishnu reads RPD and TPD for the chosen model from the logged-in **Groq console limits page**, because the free-plan limits are not published (UNVERIFIED). The `x-ratelimit-*-requests` headers are only a cross-check of RPD; the `*-tokens` headers report tokens per minute, not per day [R4-03].
2. `days_p = max(calls_p ÷ RPD_p, tokens_p ÷ TPD_p)`.
3. Recommend DEC-15 A (default = the provider with the smaller `days_p`), with N = 1,000 for each provider whose `days_p ≤ 10`, otherwise the 300 floor.
4. If neither fits at N = 1,000, recommend DEC-15 B (both at 300, benchmark at 50).
5. Paid tier (C) only with Vishnu's OK.

**Letters per day per provider** [CR-02]. Each letter costs 1.1 calls on average (the ≤ 10% retry estimate), so 1,100 × 1.1 = **1,210 tokens per letter**.

*Groq `openai/gpt-oss-120b`.* RPD = 1,000 and TPM = 8,000 come from the Task 0.5 `x-ratelimit-*` headers. **TPD is PENDING** (Groq console).
- Requests: 1,000 calls/day ÷ 1.1 = **≈ 909 letters/day**.
- Tokens per minute: 8,000 ÷ 1,100 = 7.27 calls/min. Over 24 h that is ≈ 10,470 calls/day, so TPM does **not** bind the day; it only paces the run (≈ 7 calls/min).
  - If Groq reserves the full `max_tokens` against TPM before the call (UNVERIFIED), the pace is 8,000 ÷ (616 + 1,200) = 4.4 calls/min, still ≈ 6,340 calls/day, so the conclusion holds.
- Tokens per day: **letters/day = TPD ÷ 1,210** (PENDING). For illustration only:
  - at the Developer-plan base of 200K TPD for this model ([Groq rate limits](https://console.groq.com/docs/rate-limits)), 200,000 ÷ 1,210 ≈ **165 letters/day** (it was ≈ 213 at 850 tokens + 10%);
  - at the config placeholder of 100,000, ≈ **82 letters/day** (it was ≈ 107).
- So on Groq, TPD binds before RPD whenever TPD < 1,000 × 1,100 = 1.1M tokens.
- Days for the full budget: `days = 1.33M ÷ TPD`. At 200K, ≈ 6.7 days; at 100K, ≈ 13.3 days (above the 10-day rule, so the 300 floor applies). N = 1,000 fits the 10-day rule only if **TPD ≥ 133K**. At the floor (≤ 440 calls: 5 + 5 + 330 + 100) the need is ≈ 0.48M tokens, ≈ 2.4 days at 200K or ≈ 4.8 days at 100K.
- Each truncated Groq letter is charged up to 2 × (616 + 1,200) ≈ 3.6K tokens (2 calls, estimate), so a high truncation rate shows up directly as fewer letters per day.

*Gemini `gemini-3.5-flash`.* **RPD, RPM and TPM are all PENDING** (AI Studio). Gemini publishes no per-day token cap, so requests bind.
- **letters/day = RPD ÷ 1.1.** At the unverified community figure of 20 RPD: ≈ 18 letters/day; N = 1,000 (≤ 1,210 calls) ≈ 60.5 days; the 5.5 floor (≤ 330 calls) ≈ 16.5 days.
- The higher token count per letter does not change Gemini's days while RPD binds. It only matters through TPM (calls/min = TPM ÷ 1,100, PENDING).

---

## 3. Steps and tasks

### Step 0: Setup (Week 1, est. 9 h)
**Goal:** a repo skeleton that installs, is tested and is linted, both on Windows and on Colab; the data downloaded; and the external limits that can kill the plan checked (rules, LLM quota, annotator).

**Depends on:** DEC-01 = Python 3.12 and DEC-16 = A (both answered 2026-12-02).

**Teacher covers:**
- why a package plus thin notebooks beats a pile of notebooks;
- `pyproject.toml`, editable installs and constraint files;
- env-var secrets;
- what CI is for.

**Done when:**
- `pip install -c requirements-lock.txt -e ".[dev]"` and `pytest -q` pass on Windows **and** on Colab;
- CI is green;
- the 5 raw files are present with their sha256 manifest;
- the step report records the Kaggle rules clause, the Python version, the RAM total, the quota and the DEC-15 recommendation.

#### Task 0.1: Repo skeleton and packaging
Description: create:
- `pyproject.toml`, with core dependencies and the extras `dev`, `nli`, `dashboard` and `kaggle`, each with a one-line justification comment;
- the `verireason/` package, with empty subpackages following the brief §6 layout;
- `.gitignore` (DATA_PLAN §6);
- `.env.example`;
- a README stub.

Acceptance criteria:
- `pip install -e ".[dev]"` succeeds on Python 3.12 in PowerShell; `pyproject.toml` declares `requires-python = ">=3.12,<3.13"` and `xgboost>=3.3,<3.4`.
- `python -c "import verireason; print(verireason.__version__)"` prints `0.1.0`.
- `ruff check .` is clean.

Verification: [local] `pip install -e ".[dev]"; ruff check .`
Dependencies: None
Files likely touched: `pyproject.toml`, `verireason/__init__.py`, `.gitignore`, `.env.example`, `README.md`
Size: S

Dependency justification (copied into `pyproject.toml` comments):

| dependency | why |
|---|---|
| numpy, pandas | arrays and tables |
| pyarrow | Parquet and fast CSV |
| xgboost | model plus native TreeSHAP (`pred_contribs`); `xgboost-cpu` in Docker only |
| scikit-learn | split, AUC, κ |
| scipy | χ² for Cramér's V (already a scikit-learn dependency; declared explicitly) |
| pyyaml | configs |
| pydantic | schemas |
| fastapi, uvicorn | service |
| httpx | FastAPI TestClient |
| openai | one client for the Gemini and Groq OpenAI-compatible endpoints (DEC-08 = B) |
| python-dotenv | `.env` |
| matplotlib | τ plot |
| `[dashboard]` streamlit | O9 |
| `[kaggle]` kaggle | download |
| `[nli]` minicheck (pinned commit), torch, transformers | DEC-09 = C: **offline evaluation only** (Steps 6–7); never installed in the service image |
| `[dev]` pytest, ruff, psutil, uv | tests, lint, RSS logging, lock generation |

#### Task 0.2: Config loader and smoke test
Description: write `verireason/config.py`:
- `load_config(path: str | Path) -> dict` reads YAML and applies the `VERIREASON_DATA_DIR` and `VERIREASON_ARTIFACT_DIR` overrides;
- `config_sha256(cfg) -> str`.

Also create `configs/default.yaml` with all sections from ARCHITECTURE §9, including `eval.default_writer` (set after DEC-15) and `service.required_fields`.

Acceptance criteria:
- `load_config("configs/default.yaml")["seed"] == 42`.
- An env override changes `paths.data_dir`.
- `config_sha256` is stable across calls.

Verification: [local] `pytest tests/test_config.py -q`
Dependencies: 0.1
Files likely touched: `verireason/config.py`, `configs/default.yaml`, `tests/test_config.py`, `tests/test_smoke.py`
Size: S

**Checkpoint 0-A** (after 0.2).

#### Task 0.3: Kaggle download script
Description: write `verireason/data/download.py`:
- `download(cfg) -> None` fetches the 5 files one by one (DATA_PLAN §1.4) and unzips them;
- `write_manifest(raw_dir: Path) -> Path` writes `data/raw/MANIFEST.json`.

On a 403, it prints "accept the competition rules at …/rules". Kaggle credentials on Windows live at `%USERPROFILE%\.kaggle\kaggle.json`.

Acceptance criteria:
- The 5 files exist, and the manifest lists bytes and sha256 for each.
- A rerun skips existing files and verifies their hashes.

Verification: [local or Colab] `python -m verireason.data.download --config configs/default.yaml`. Vishnu accepts the rules on kaggle.com first and pastes the rules clause into the report.
Dependencies: 0.2
Files likely touched: `verireason/data/download.py`, `verireason/data/__init__.py`
Size: S

#### Task 0.4: Lock file, Colab bootstrap and CI
Description:
1. Generate `requirements-lock.txt` with `uv pip compile pyproject.toml --universal --all-extras -o requirements-lock.txt`. It is generated from `pyproject.toml` only, never with `pip freeze` [R1-11].
2. Create `notebooks/00_colab_setup.ipynb`, which:
   - mounts Drive;
   - clones the repo and runs `pip install -c requirements-lock.txt -e ".[dev,kaggle]"`;
   - sets env vars from Colab Secrets;
   - prints the Python version and `psutil.virtual_memory().total`;
   - runs `pytest -q`.
3. Create `.github/workflows/ci.yml`, which installs with the same `-c` constraint, then runs ruff and `pytest -m "not data and not nli and not llm"`.

Acceptance criteria:
- The lock installs cleanly on Windows (PowerShell), on Colab and in CI.
- The notebook runs top to bottom on Colab, with the pytest output pasted.
- CI is green. The report states "local OS = Windows 11; commands verified in PowerShell".

Verification: [local] `uv pip compile ...; pip install -c requirements-lock.txt -e ".[dev]"; pytest -q`; [Colab] run all cells; [local] `git push` → GitHub Actions green.
Dependencies: 0.2
Files likely touched: `requirements-lock.txt`, `notebooks/00_colab_setup.ipynb`, `.github/workflows/ci.yml`, `pyproject.toml` (`[tool.pytest]` markers)
Size: S

#### Task 0.5: External-limit check and quota decision rule (fail-fast)
Description: this task writes no package code.
- **Gemini:** Vishnu opens the AI Studio rate-limit page and records, with the date, the exact Gemini Flash and Flash-Lite model IDs and their free RPM, RPD and TPM.
- **Groq:** Vishnu reads RPM, RPD, TPM and **TPD** for the chosen **production** model (not preview), e.g. `llama-3.3-70b-versatile` or `openai/gpt-oss-120b`, from the logged-in Groq console limits page, and its exact ID is recorded. The builder captures the `x-ratelimit-*` headers from one call **only as a cross-check of RPD**. The token headers give tokens per minute, not tokens per day [R4-03].
- The builder makes one call per provider through the `openai` SDK (Gemini and Groq OpenAI-compatible base URLs). It records latency, token usage and whether `response_format` JSON schema is accepted.
- The builder fills in the §2.1 budget for **both** providers with the measured RPD and TPD, applies the rule there, and writes the DEC-15 recommendation for the orchestrator to put to Vishnu.
- Vishnu names the teammate annotator and confirms they are available in Weeks 5–6.

Acceptance criteria:
- For both providers, the model IDs, limits (RPD and TPD) and date are recorded, and `days_p` is computed.
- One successful API response per provider is shown (no key in it).
- The annotator is named, or their absence is flagged; DEC-15 is ready to ask.

Verification: [local] snippet output; manual check of the AI Studio page and the Groq console
Dependencies: 0.1
Files likely touched: `docs/steps/step-00-report.md` only
Size: XS

**Checkpoint 0-B** (after 0.5).

---

### Step 1: Data and baseline model (Week 1, est. 22.5 h)
**Goal:** typed Parquet data; a feature table without protected attributes, built by one shared code path that serving will reuse; a stratified split; a tuned reference XGBoost; the approval policy; and Colab RAM and fit time that have been **measured**.

**Depends on:** Step 0; DEC-02, DEC-03 and the DEC-04 default.

**Teacher covers:**
- PD vs decision threshold, and why the policy decides who gets a letter;
- stratified splits;
- `hist` trees and early stopping;
- native categoricals and fixed category lists;
- float32;
- train/serve skew.

**Done when:**
- `results/model/baseline.json` holds the test AUC with its CI, the approval rate and the default rates;
- the peak RSS of each heavy stage is ≤ 6 GB, or a mitigation is noted;
- `fit_seconds` is recorded.

#### Task 1.1: CSV → typed Parquet with RAM logging
Description: write `verireason/data/load.py`:
- `csv_to_parquet(name: str, cfg) -> Path`;
- `load_table(name: str, columns: list[str] | None, cfg) -> pd.DataFrame`;
- `peak_rss_mb() -> float`.

It converts the 4 data tables and splits off `protected.parquet`.

Acceptance criteria:
- A fixture CSV round-trips with the expected dtypes.
- Real row counts are recorded vs DATA_PLAN §1.1.
- Peak RSS is recorded per table.

Verification: [local] `pytest tests/test_load.py -q`; [Colab] `python -m verireason.data.load --config configs/default.yaml`
Dependencies: 0.3, 0.4
Files likely touched: `verireason/data/load.py`, `tests/test_load.py`, `tests/fixtures/mini_application.csv`
Size: M

#### Task 1.2: EDA summary
Description: write `verireason/data/eda.py` with `summarize(app: pd.DataFrame) -> dict`. It reports the target rate, the top 20 columns by missingness, the count of `DAYS_EMPLOYED == 365243`, and the dtype counts. A thin `notebooks/01_eda.ipynb` calls it.

Acceptance criteria:
- `results/eda/summary.json` is written.
- The target rate comes from a real run.

Verification: [local or Colab] `python -m verireason.data.eda --config configs/default.yaml`; `pytest tests/test_eda.py -q`
Dependencies: 1.1
Files likely touched: `verireason/data/eda.py`, `notebooks/01_eda.ipynb`, `tests/test_eda.py`
Size: S

#### Task 1.3: Application features and shared schema step
Description: in `verireason/data/features.py`, write:
- `build_application_features(app: pd.DataFrame, cfg) -> pd.DataFrame`, which drops protected, ID and process columns, applies the anomaly fix and flag, adds the 4 ratios, and converts object columns to category;
- `apply_schema(df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, dict]`, which casts to training dtypes and category lists and returns `{n_null_fields, n_unseen_categories}`.

The same pair of functions is used by training, batch scoring and the service [R1-08].

Acceptance criteria:
- No protected column appears in the output; the anomaly becomes NaN with flag = 1; division by zero gives NaN, never inf (tests).
- `apply_schema` maps an unseen category to NaN and counts it (test).

Verification: [local] `pytest tests/test_features.py -q`
Dependencies: 1.1
Files likely touched: `verireason/data/features.py`, `tests/test_features.py`
Size: S

**Checkpoint 1-A** (after 1.3).

Task 1.4 was split into 1.4a and 1.4b by CR-01 (D-005, architecture v1.1). The original Task 1.4 code (bureau and previous aggregates, `build_feature_table`, the DAYS_* check) is already built and approved; 1.4a and 1.4b change only the installment aggregates and the EDA check.

#### Task 1.4a: History aggregates per instalment (CR-01)
Description: in `features.py`:
- add `INSTALMENT_KEY = ["SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT"]`;
- add `instalment_level(inst: pd.DataFrame, rel_tol: float, abs_tol: float) -> pd.DataFrame`, moved from `eda.py` and trimmed to ARCHITECTURE §4.2 installment rules 3–6;
- change the signature to `aggregate_installments(inst: pd.DataFrame, rel_tol: float, abs_tol: float) -> pd.DataFrame` (rule 7);
- add `SK_ID_PREV` and `NUM_INSTALMENT_NUMBER` to `INSTALLMENT_INPUTS`;
- `build_feature_table` passes `features.inst_amount_rel_tol` and `features.inst_amount_abs_tol`.

In `configs/default.yaml`:
- add the two tolerances (1.0e-6 and 1.0);
- remove `eda.split_check.amount_rel_tol`;
- set `features.schema_version: 2`;
- rewrite the false "far below one cent" comment as given in CR-01 §4.1.

In `load.py`, edit only the comment at lines 49–50. In the fixture, add the 100002 split instalment from CR-01 §5.1.

Acceptance criteria:
- Each of the 14 aggregates matches a hand-computed value on the mini tables, **including a split-payment instalment**. 100002 expects INST_COUNT 2, INST_LATE_SHARE 0.5, INST_UNDERPAID_SHARE 0.0, INST_MAX_DAYS_LATE 50.0.
- Tests pin each case: float32 split (with `abs_tol=0`), the 1-unit floor (short by 0.5 gives 0; short by 1.5 gives 1), zero due, no payment (counted, but left out of the shares), and the last part deciding "late". INST_MAX_DAYS_LATE equals the per-row formula on the fixture.
- Mutation checks: reverting to the per-row rule fails `test_split_payment_counts_once`, and dropping `abs_tol` fails `test_shortfall_within_one_unit_is_not_underpaid`.

Verification: [local] `pytest tests/test_aggregates.py -q`; `pytest -q`; `ruff check .`
Dependencies: 1.3
Files likely touched: `verireason/data/features.py`, `tests/test_aggregates.py`, `tests/fixtures/mini_side_tables.py`, `configs/default.yaml`, `verireason/data/load.py` (comment only)
Size: S

#### Task 1.4b: EDA check on the new definition (CR-01)
Description: in `eda.py`:
- import `INSTALMENT_KEY` and `instalment_level` from `features`, so the per-instalment definition is never redefined;
- keep the old per-row formula only as the diagnostic `row_level_shares`, so the CR-01 evidence stays reproducible, and keep the D-004 fields;
- add these fields to `installment_split_check.json`: `n_underpaid_instalments`, `share_applicants_underpaid_nonzero`, `n_instalments_due_varies`, `n_prev_number_pairs`, `n_instalments_no_payment`, `n_applicants_no_payment`.

Then run the real feature build.

Acceptance criteria:
- `tests/test_eda.py` asserts the new fields on `SPLIT_ROWS` (hand values, including one no-payment instalment).
- The real EDA run reproduces the CR-01 §1 numbers (12,862,309 instalments; 0.9975 false share; underpaid Spearman 0.102; late Spearman 0.9991).
- The real run matches the reviewer-measured counts exactly:

  | field | expected |
  |---|---|
  | `n_underpaid_instalments` | **2,806** |
  | applicants with a non-zero share, among the 307,511 application rows | **2,372 (0.77%)** |
  | `n_instalments_due_varies` | **89,584** |
  | `n_prev_number_pairs` | **12,861,994** |
  | `n_instalments_no_payment` | **2,891** |
  | `n_applicants_no_payment` | **1,249** |

  Any mismatch goes back to the reviewer before Task 1.5.
- `python -m verireason.data.features` prints the "peak RSS after the installments aggregates" line. The estimate is ≤ about 3.5 GiB; the target is ≤ 6 GB.

Verification: [local] `pytest tests/test_eda.py -q`; [local or Colab] `python -m verireason.data.eda --config configs/default.yaml`, then `python -m verireason.data.features --config configs/default.yaml`
Dependencies: 1.4a
Files likely touched: `verireason/data/eda.py`, `tests/test_eda.py`
Size: XS

#### Task 1.5: Stratified split
Description: write `make_splits(df, cfg) -> pd.DataFrame`. It saves `splits.parquet` and `test_features.parquet`.

Acceptance criteria:
- The splits are disjoint and complete (test).
- The target rate per split is within 0.5 percentage points of overall (real run).
- The split is identical across runs.

Verification: [local] `pytest tests/test_split.py -q`
Dependencies: 1.4b
Files likely touched: `verireason/data/features.py`, `tests/test_split.py`
Size: XS

**Checkpoint 1-B** (after 1.5).

#### Task 1.6: Train, tune and probe Colab cost
Description: write `verireason/model/train.py`:
- `train_xgb(X_tr, y_tr, X_va, y_va, params: dict, seed: int) -> xgb.Booster`;
- `tune(cfg) -> dict`, running the 12-config grid and **saving all 12 boosters**, which 4.5 reuses for the grid sensitivity [R1-14];
- `evaluate_auc`;
- `bootstrap_auc_ci(y, p, n, seed)`.

Also write `verireason/artifacts.py` with `sha256_file` and `write_manifest`.

Acceptance criteria:
- AUC > 0.7 on synthetic data, and training is deterministic (test).
- `tuning.csv`, the 12 grid models and the reference manifest exist.
- The report states the measured `fit_seconds` and the projected Rashomon hours.

Verification: [local] `pytest tests/test_train.py -q`; [Colab] `python -m verireason.model.train --config configs/default.yaml`
Dependencies: 1.5
Files likely touched: `verireason/model/train.py`, `verireason/artifacts.py`, `tests/test_train.py`, `tests/conftest.py`, `notebooks/02_train.ipynb`
Size: M

#### Task 1.7: Approval policy and baseline report
Description: write `verireason/model/policy.py` with `fit_threshold`, `decide` and `policy_report`. It writes `baseline.json` and a line for the 10% sensitivity.

Acceptance criteria:
- The quantile is correct and a tie means reject (tests).
- `baseline.json` comes from a real run.

Verification: [local] `pytest tests/test_policy.py -q`; [local or Colab] `python -m verireason.model.policy --config configs/default.yaml`
Dependencies: 1.6
Files likely touched: `verireason/model/policy.py`, `tests/test_policy.py`
Size: S

**Checkpoint 1-C** (after 1.7).

---

### Step 2: Reason taxonomy and lawful-reason audit (Week 2, est. 15.5 h)
**Goal:** a validated taxonomy in which no family label misdescribes its members, and a proxy audit that covers every type combination.

**Depends on:** 1.4a, 1.4b and 1.5; DEC-04 = A and DEC-14 = B (both decided 2026-12-02).

The unsayable audit moves to Step 3 (Task 3.4), because it needs SHAP.

**Teacher covers:**
- "faithful but unlawful" vs "lawful but unfaithful";
- why social-circle features are not the applicant's record;
- why opaque families cannot borrow a coarse label;
- proxies, and the measures |ρ|, η and Cramér's V;
- recoverability.

**Done when:**
- the taxonomy tests are green;
- the proxy files exist from a real run;
- Vishnu's written sign-off covers: (a) each `sayable` flag; (b) each coarse label being true for every member family; (c) `REGION_RATING_CLIENT*` are confirmed in `other` and appear in the proxy table (DEC-14 = B) [R1-01].

#### Task 2.1: Taxonomy YAML and loader
Description: write `configs/taxonomy.yaml`, with 13 families, 3 coarse groups, generic and `dropped_columns`. Opaque families get `coarse_group: null`, and `*_SOCIAL_CIRCLE` goes in `other`. Also write `verireason/reasons/taxonomy.py`:
- `load_taxonomy(path) -> Taxonomy`;
- `map_features(names, tax) -> dict[str, str]`;
- `family_index(tax) -> list[str]`.

Acceptance criteria:
- Every model feature maps to exactly one family. Every application_train column is a feature, protected or dropped (test).
- Aliases are unique. Opaque families have no tips and a null group. **No `*_SOCIAL_CIRCLE` column is in a sayable family.** The protected family has no features (tests).
- Bad YAML raises `TaxonomyError` (test).

Verification: [local] `pytest tests/test_taxonomy.py -q`
Dependencies: 1.4a
Files likely touched: `configs/taxonomy.yaml`, `verireason/reasons/taxonomy.py`, `tests/test_taxonomy.py`
Size: M

#### Task 2.2: Proxy audit (ρ / η / V) and recoverability
Description: write `verireason/reasons/audit.py`:
- `proxy_audit(features, protected, tax, cfg) -> pd.DataFrame`, which applies the ARCHITECTURE C7 type-pair table on a 50k stratified sample and flags pairs with `value ≥ cfg.audit.assoc_flag` [R1-07];
- `correlation_ratio(cat, num) -> float`;
- `cramers_v(a, b) -> float`;
- `recoverability(features, target, cfg) -> dict`.

Acceptance criteria:
- A planted numeric proxy **and** a planted categorical proxy are flagged, and noise is not. η and V match hand values on a 6-row table (tests).
- A real run writes `proxy_audit.csv` and `recoverability.json`, with runtime and RSS.

Verification: [local] `pytest tests/test_audit.py -q`; [Colab or local] `python -m verireason.reasons.audit --config configs/default.yaml`
Dependencies: 2.1
Files likely touched: `verireason/reasons/audit.py`, `tests/test_audit.py`
Size: M

#### Task 2.3: Audit summary and sign-off
Description: write `proxy_summary_by_family(df) -> pd.DataFrame` and the RESULTS.md "Lawful reasons" section. Record Vishnu's three-part sign-off. DEC-04 and DEC-14 are already decided; the section reports the association of `REGION_RATING_CLIENT*` with the protected attributes (DEC-14 = B).

Acceptance criteria:
- The RESULTS.md section is traceable to 2.2 output.
- The sign-off is recorded, and the `REGION_RATING_CLIENT*` rows appear in the RESULTS.md proxy table.

Verification: manual review; [local] `pytest -q`
Dependencies: 2.2
Files likely touched: `verireason/reasons/audit.py`, `docs/RESULTS.md`, `configs/taxonomy.yaml`
Size: S

**Checkpoint 2** (after 2.3).

---

### Step 3: Reason engine (Week 2, est. 12.5 h)
**Goal:** family SHAP for every rejected test applicant, with the additivity check; the `reasons.json` schema with provenance; and the unsayable audit.

**Depends on:** 1.7 and 2.1.

**Teacher covers:**
- what SHAP measures and what it does not;
- **path-dependent vs interventional TreeSHAP**;
- log-odds space;
- additivity;
- hashes as provenance.

**Done when:**
- the additivity max error is ≤ 1e-3 on every rejected test applicant;
- `reasons.jsonl` (ungated) and `unsayable.json` exist.

#### Task 3.1: Feature contributions and family grouping
Description: write `verireason/reasons/shap_groups.py` with `feature_contribs`, `group_to_families` and `additivity_error`. Optionally, run a one-off Colab cross-check against `shap.TreeExplainer` (path-dependent, no data) on 100 rows, with `shap` installed ad hoc and not added as a dependency [R1-15].

Acceptance criteria:
- Additivity holds within 1e-3 on a synthetic model with categoricals and NaN (test).
- The hand-computed 3-feature/2-family example passes (test).
- (Optional) The max |difference| vs `shap` is reported.

Verification: [local] `pytest tests/test_shap_groups.py -q`; [Colab, optional] the cross-check cell
Dependencies: 2.1
Files likely touched: `verireason/reasons/shap_groups.py`, `tests/test_shap_groups.py`
Size: S

#### Task 3.2: Schemas and provenance
Description: write the Pydantic models in `verireason/service/schemas.py`: `StatedReason` (`stability: float | None`), `Provenance`, `Reasons` (`request_ref`, `applicant_id: str | None`), `WriterInput` and `Letter` (`language: Literal["en"]`) [R1-10, R1-13]. Add `sha256_array` to `artifacts.py`.

Acceptance criteria:
- JSON round-trip, including `stability=None` (test).
- `WriterInput` has no float field (test).
- The SHAP hash is stable and changes on a 1e-5 perturbation (test).

Verification: [local] `pytest tests/test_schemas.py -q`
Dependencies: 3.1
Files likely touched: `verireason/service/schemas.py`, `verireason/artifacts.py`, `tests/test_schemas.py`
Size: S

**Checkpoint 3-A** (after 3.2).

#### Task 3.3: Engine (ungated) and batch run
Description: write `verireason/reasons/engine.py`:
- `build_reasons(request_ref, applicant_id, x, bundle, tax, cfg) -> Reasons | None`, where every stated reason is `specific` with `stability=None` until 4.4;
- `to_writer_input`;
- a CLI that writes `reasons.jsonl` and `contribs_ref.npy`.

Acceptance criteria:
- An approved applicant gives None, and a rejected one has 1–3 positive reasons (tests).
- A real run reports the rejected count and the max additivity error.

Verification: [local] `pytest tests/test_engine.py -q`; [local or Colab] `python -m verireason.reasons.engine --config configs/default.yaml`
Dependencies: 3.2
Files likely touched: `verireason/reasons/engine.py`, `tests/test_engine.py`
Size: M

#### Task 3.4: Unsayable audit
Description: add `unsayable_audit(F_ref, tax)` and `family_top1_counts(F_ref, tax)` to `audit.py`.

Acceptance criteria:
- A hand-made F gives the known percentages (test).
- A real run reports % top-1 opaque and % any-top-3 opaque.

Verification: [local] `pytest tests/test_audit.py -q`; [local] `python -m verireason.reasons.audit --unsayable --config configs/default.yaml`
Dependencies: 3.3
Files likely touched: `verireason/reasons/audit.py`, `tests/test_audit.py`, `docs/RESULTS.md`
Size: S

**Checkpoint 3-B** (after 3.4).

---

### Step 4: Stability study and gate (Weeks 2–3, est. 25 h) ← research core, high risk, early
**Goal:**
- a retraining-variation set of at least 30 models;
- stability metrics with **member-bootstrap CIs**;
- a gate with three wording levels, where opaque families fall to generic;
- τ, ε and tuning-grid sensitivities.

**Depends on:** 1.6 and 3.3; DEC-05 and DEC-06.

**Teacher covers:**
- the Rashomon effect, and why our set is a **lower bound** (retraining variation only);
- predictive multiplicity vs reason instability, and why approving models still count;
- Jaccard;
- the bootstrap over models vs over applicants;
- the τ trade-off;
- why coarse wording is faithful only when the label is true.

**Done when:**
- `set.json` has ≥ 30 members and `n_excluded_by_eps`, or the shortfall is reported;
- `summary.json` has U and U1, each with a member-bootstrap CI;
- the τ, ε and grid tables exist;
- `reasons.jsonl` has been regenerated with the gate.

#### Task 4.1: Rashomon trainer (resumable)
Description: write `verireason/model/rashomon.py`:
- `sample_perturbations(n, cfg) -> list[dict]`;
- `train_candidates(cfg, resume=True) -> pd.DataFrame`;
- `select_rashomon(candidates, eps) -> dict`, which includes `n_excluded_by_eps` and `ref_in_set`.

Acceptance criteria:
- Perturbations are deterministic and within range (test).
- Resume skips existing models (test, 2,000-row synthetic set).
- Selection respects ε and reports the exclusions (test).

Verification: [local] `pytest tests/test_rashomon.py -q`; [local] `python -m verireason.model.rashomon --sample 5000 --n 3`
Dependencies: 1.6
Files likely touched: `verireason/model/rashomon.py`, `tests/test_rashomon.py`
Size: M

#### Task 4.2: Full Rashomon run and SHAP for all members (Colab)
Description: write a thin `notebooks/04_rashomon.ipynb` that runs `train_candidates` and then computes `family_shap.npy` and `pd.npy` for all candidates and for the 12 grid models. Vishnu runs it.

Acceptance criteria:
- `candidates.csv` (40–60 rows) and `set.json` exist.
- The actual runtime and peak RSS are reported.

Verification: [Colab] `python -m verireason.model.rashomon --config configs/default.yaml`; then `python -m verireason.reasons.stability --compute-shap --config configs/default.yaml`
Dependencies: 4.1
Files likely touched: `notebooks/04_rashomon.ipynb`, `verireason/reasons/stability.py` (SHAP batch entry point only)
Size: S (code); the run time is as projected in 1.6

**Checkpoint 4-A** (after 4.2). If there are fewer than 30 members or the reference is not in the set, **stop** and raise a change request.

#### Task 4.3: Stability metrics with member bootstrap
Description: in `stability.py`, write `topk_positive`, `inclusion_prob`, `group_inclusion_prob` (sayable families only), `top1_agreement`, `mean_topk_jaccard`, `multiplicity`, `family_instability` and `bootstrap_members(F_all, ref_idx, stat_fn, n_boot, seed)` [R1-02].

Acceptance criteria:
- A hand-made 3×2×4 array gives known answers for each function, including ties.
- `bootstrap_members` with identical models gives a zero-width CI (tests).
- A real run writes `summary.json` with U, U1, their CIs and the borderline-family count.

Verification: [local] `pytest tests/test_stability.py -q`; [local] `python -m verireason.reasons.stability --config configs/default.yaml`
Dependencies: 4.2
Files likely touched: `verireason/reasons/stability.py`, `tests/test_stability.py`
Size: M

#### Task 4.4: Gate and engine integration
Description: write `verireason/reasons/gate.py` with `apply_gate(ref_F_row, P_row, Pg_row, tax, tau, k) -> tuple[list[StatedReason], list[str]]`. Wire it into `build_reasons`, computing live for single rows and from precomputed values in batch. Regenerate `reasons.jsonl`.

Acceptance criteria:
- Tests cover: specific; coarse; generic; dedup by group; **unstable opaque → generic, never coarse** [R1-01]; P == τ.
- Live and batch reasons are identical for 200 applicants.

Verification: [local] `pytest tests/test_gate.py tests/test_engine.py -q`; [local] `python -m verireason.reasons.engine --gated --config configs/default.yaml`
Dependencies: 4.3
Files likely touched: `verireason/reasons/gate.py`, `verireason/reasons/engine.py`, `tests/test_gate.py`, `tests/test_engine.py`
Size: M

**Checkpoint 4-B** (after 4.4).

#### Task 4.5: τ, ε and grid sensitivities and results
Description: write:
- `tau_sweep(...) -> pd.DataFrame`, which includes U and U_ci at each τ, so that 7.5 can compute grid verdicts;
- `eps_sensitivity(candidates, eps_list) -> pd.DataFrame`, which includes `n_excluded_by_eps`;
- `grid_sensitivity(grid_F, ...) -> dict`, computing U and U1 with the in-ε tuning-grid models [R1-14];
- the plot;
- the RESULTS.md "Stability" section, which uses the wording "retraining-variation set; a lower bound".

Acceptance criteria:
- `tau_tradeoff.csv/.png`, `eps_sensitivity.csv` and `grid_sensitivity.json` come from real runs.
- The RESULTS.md table is traceable to commands.

Verification: [local] `pytest tests/test_stability.py -q`; [local] `python -m verireason.reasons.stability --sweep --config configs/default.yaml`
Dependencies: 4.4
Files likely touched: `verireason/reasons/stability.py`, `docs/RESULTS.md`, `tests/test_stability.py`
Size: S

**Checkpoint 4-C** (after 4.5). Buffer A (about 5 h) follows here.

---

### Step 5: Letter writer and template (Weeks 3–4, est. 19 h)
**Goal:** a deterministic template; one LLM client for both API writers (Gemini and Groq); natural letters per writer, with tokens and latency logged; and dev and eval applicant partitions.

**Depends on:** 4.4 and 0.5; DEC-08 = B (decided); DEC-15 (answered after 0.5).

**Teacher covers:**
- structured input vs free generation;
- JSON-schema output;
- temperature;
- why the template is the floor;
- rate limits, backoff and caching.

**Done when:**
- the template snapshot tests pass;
- `generation_stats.json` holds real numbers;
- each writer has at least the 300-letter floor. Under DEC-12 B, generation may continue in the background up to the target.

#### Task 5.1: Template letter
Description: write `verireason/writer/template.py` with `render_template(w: WriterInput) -> Letter`, and `configs/letter_template.yaml` (English).

Acceptance criteria:
- The output is deterministic and contains all labels, the verbatim tips and the grievance contact (tests).
- It stays within `max_words` for 3 reasons with tips (test).

Verification: [local] `pytest tests/test_template.py -q`
Dependencies: 4.4
Files likely touched: `verireason/writer/template.py`, `configs/letter_template.yaml`, `tests/test_template.py`
Size: S

#### Task 5.2: Prompt and LLM client
Description: write:
- `verireason/writer/prompts.py`, with `build_messages(w)` and `PROMPT_VERSION`;
- `verireason/writer/llm_client.py`, with `LLMClient(provider_cfg).generate(messages) -> LLMResult`, including throttle, 429 backoff, one malformed-output retry, timeout and token usage.

Acceptance criteria:
- Fake-transport tests cover: 429 then success; malformed twice; timeout.
- The snapshot test of `build_messages` passes.
- A real smoke run of 5 letters per writer is in the report, and the measured retry rate updates §2.1.
- [CR-02] The client sends the provider's `max_tokens` and `reasoning_effort` (config `writer.providers.<p>`; the global `writer.max_tokens` is removed). A Groq 400 whose `failed_generation` starts "max completion tokens reached" or is empty gives `finish_reason="length"` and tokens charged `tokens_in + max_tokens` (`tokens_in`: last measured, else last cached row's, else `max_tokens`), flagged `tokens_estimated` and counted by the throttle (tests, MockTransport). `scripts/check_llm_limits.py` reads the per-provider settings.
- [CR-02] Smoke acceptance: all 10 smoke letters have `error is None` and `finish_reason = stop`. The Gemini smoke starts with `--n 1` as the confirm call for `low`; if it fails, delete the row, set Gemini `reasoning_effort: minimal` and retry once; a second failure goes back to the architect.
- [CR-02, D-008] Headroom rule: on any truncation, set that provider's `max_tokens` to 2,400 once and rerun its smoke (a further truncation needs a new CR); otherwise, if the max `tokens_out` > 720, set `max_tokens = min(2,400, ceil(2.5 × max / 100) × 100)`. Record it in the report and delete that provider's smoke rows.

Verification: [local] `pytest tests/test_llm_client.py tests/test_prompts.py -q`; [local] `python -m verireason.writer.batch --writer gemini --n 1`, then `--writer gemini --n 5` and `--writer groq --n 5`
Dependencies: 5.1, 0.5
Files likely touched: `verireason/writer/prompts.py`, `verireason/writer/llm_client.py`, `tests/test_llm_client.py`, `tests/test_prompts.py`, `configs/default.yaml`, `scripts/check_llm_limits.py` (CR-02)
Size: M

**Checkpoint 5-A** (after 5.2).

#### Task 5.3: Partitions and batch generation with cache
Description: write `verireason/writer/batch.py`:
- `make_partitions(applicant_ids, n_dev: int, seed) -> pd.DataFrame`, with 100 dev applicants [R1-03];
- `generate_batch(reasons_path, writer, n, cfg) -> Path`, where both writers get the same applicants and a resumable JSONL cache is used.

Acceptance criteria:
- An interrupted rerun does not duplicate rows or re-call the API (test, fake client).
- Both writers get the same sample, and the partitions are disjoint and deterministic (tests).
- [CR-02] `make_letter_refs(applicant_ids) -> pd.DataFrame` writes `artifacts/letters/letter_refs.parquet` with exclusive create (`"xb"`; read on `FileExistsError`), appends missing ids with fresh unique refs (`new_letter_ref()`), never changes existing rows. Both writers use the same ref per applicant via `to_writer_input(r, cfg, letter_ref)`. Tests: create twice gives the same refs; extension keeps old refs; a forced collision redraws.
- [CR-02] Rows store `letter_ref`, `gen_settings = {model, temperature, max_tokens, reasoning_effort}` and `tokens_estimated`. `generate_batch` refuses a cache whose `gen_settings` differ (replaces the `model_requested` check) or whose row `letter_ref` differs from the table, and raises before each call if `w.application_ref == r.request_ref` or `r.request_ref in w.numbers_allowed` (tests; the fake client sees no applicant id).

Verification: [local] `pytest tests/test_batch.py tests/test_engine.py -q`
Dependencies: 5.2
Files likely touched: `verireason/writer/batch.py`, `verireason/reasons/engine.py` (`new_letter_ref`, `to_writer_input`), `tests/test_batch.py`, `tests/test_engine.py`
Size: S

#### Task 5.4: Groq writer configuration (DEC-08 = B; replaces the v0.3 Ollama/Colab notebook)
Description: add the `groq` provider to `configs/default.yaml`: `base_url: https://api.groq.com/openai/v1`, the exact production `model` ID from 0.5, `api_key_env: GROQ_API_KEY`, and `rpm`/`tpm` throttles set from the measured limits. Add a TPD-aware daily stop to `generate_batch`: when the measured daily token budget is reached, the run pauses and resumes the next day from the cache. No new code path is needed, because it is the same `LLMClient`.

Acceptance criteria:
- At least 20 real Groq letters are generated, with the per-letter latency and tokens recorded, and the model ID is logged on every row.
- The daily-stop logic pauses at a configured token cap (test, fake client).
- A preview model ID is rejected by config validation (test).

Verification: [local] `pytest tests/test_batch.py -q`; [local] `python -m verireason.writer.batch --writer groq --n 20`
Dependencies: 5.3
Files likely touched: `configs/default.yaml`, `verireason/writer/batch.py`, `tests/test_batch.py`
Size: S

#### Task 5.5: Generation runs and stats
Description: run both writers towards N (1,000 target, 300 floor) within the §2.1 budget. Write `results/writer/generation_stats.json`, with these fields per writer: n, malformed rate, tokens, latency p50/p95, and wall-clock days; plus `n_truncated` (both providers, CR-02) and `n_rows_tokens_estimated`. The writer settings (`max_tokens`, `reasoning_effort`) are reported with the stats.

Acceptance criteria:
- The stats come from real runs, and each writer has at least 300 letters.
- Any N below 1,000 is explained using the measured quota. Under DEC-12 B, background continuation is noted, and later counts are added in 7.3.

Verification: [local] `python -m verireason.writer.batch --writer gemini --n 1000`; [local] `python -m verireason.writer.batch --writer groq --n 1000`; [local] `python -m verireason.writer.batch --stats`. All are local API runs, with no Colab.
Dependencies: 5.3, 5.4
Files likely touched: `results/writer/generation_stats.json` (output), `docs/RESULTS.md`
Size: S (hands-on time; the wall-clock time is longer)

**Checkpoint 5-B** (after 5.5).

*Stretch Task 5.6 (Indian language, DEC-11).* This runs only after Step 9, and only if the buffer is at least 4 days. It:
- widens `language` to the chosen code;
- adds `label_<lang>`, a translated template, `aliases_<lang>` and protected terms;
- generates 50 letters;
- gets a native-reader check.

Size: M. This is cut first.

---

### Step 6: Verifier (Weeks 4–5, est. 25.5 h)
**Goal:**
- 8 tested rules, with no predictable false alarms;
- the model check scoped to claim sentences;
- `verify()` and the fallback pipeline;
- the template invariant;
- the dev injection set that Step 7 needs to calibrate θ.

**Depends on:** 5.1–5.3 (and enough letters from 5.5); DEC-09.

**Teacher covers:**
- precision vs recall for a safety gate;
- rules first, then the model check;
- word boundaries;
- grounding/NLI;
- why false alarms need a human-defined clean set;
- the two circularities.

**Done when:**
- every rule has passing and failing tests, including the R1-03 cases;
- `template_invariant.json` shows 0 failures;
- the model check latency is measured;
- `dev.parquet` (dev injections) exists.

#### Task 6.1: Text utilities, lexicons and cues
Description: write `verireason/verifier/text.py`:
- `normalize`;
- `sentences`;
- `find_aliases`;
- `allowed_alias_set(w, tax)` [R1-03];
- `extract_numbers`, with the unit-word rule for number words;
- `is_claim_sentence(s, cues, tax)`.

Also create `configs/protected_terms.yaml` and `configs/verifier_cues.yaml`.

Acceptance criteria:
- "mortgage" does not match "age", and "single payment" is allowed (tests).
- `extract_numbers` finds both numbers in "₹1,00,000 and 5%", and nothing in "one of the main factors" or "three main factors" (tests).
- `is_claim_sentence` is False for "Thank you for your interest in Example Finance." (test).

Verification: [local] `pytest tests/test_text.py -q`
Dependencies: 5.1
Files likely touched: `verireason/verifier/text.py`, `configs/protected_terms.yaml`, `configs/verifier_cues.yaml`, `tests/test_text.py`
Size: M

#### Task 6.2: Rules R1–R4
Description: in `rules.py`, write `missing_reason` (all stated reasons, detail top or non-top) [R1-04], `invented_family` (foreign aliases only), `protected_mention` and `direction_reversal`, as defined in ARCHITECTURE §6.2.

Acceptance criteria:
- At least 2 passing and 2 failing tests per rule.
- An omitted 2nd reason fails R1; "your credit history" next to a specific `repayment_history` passes R2 [R1-03]; a specific alias when the gate chose coarse fails R2.

Verification: [local] `pytest tests/test_rules.py -q`
Dependencies: 6.1
Files likely touched: `verireason/verifier/rules.py`, `tests/test_rules.py`
Size: M

#### Task 6.3: Rules R5–R8
Description: write `unsupported_number`, `disallowed_advice`, `families_cited_mismatch` (counting each reason's own aliases only) and `missing_required_element`.

Acceptance criteria:
- At least 2 passing and 2 failing tests per rule.
- The template letter passes R1–R8 for 50 fixture reasons (test).

Verification: [local] `pytest tests/test_rules.py -q`
Dependencies: 6.2
Files likely touched: `verireason/verifier/rules.py`, `tests/test_rules.py`
Size: M

**Checkpoint 6-A** (after 6.3).

#### Task 6.4: Model check (claim sentences only)
Description: write `verireason/verifier/model_check.py`:
- `render_grounding(w) -> str`;
- `ModelChecker(cfg).check(letter, w) -> ModelCheckResult`, which scores **claim sentences only** and has a fake-scorer adapter.

**DEC-09 = C: offline evaluation only.** If the `nli` extra is missing, an evaluation run stops; it does not silently skip.

Acceptance criteria:
- Fake-scorer tests cover pass, fail and "courtesy sentence not scored". The `-m nli` integration test flags "This proves you will default."
- **No module under `verireason/service/` imports `model_check`, torch or transformers** (an import-graph test).
- Latency per letter (CPU and Colab GPU) is reported, labelled "offline only, not in service p95".

Verification: [local] `pytest tests/test_model_check.py -q`; [Colab] `pytest -m nli -q` and `python -m verireason.verifier.model_check --bench 50`
Dependencies: 6.3
Files likely touched: `verireason/verifier/model_check.py`, `tests/test_model_check.py`
Size: M

#### Task 6.5: verify() and fallback pipeline
Description: write `verireason/verifier/verify.py` with `verify(letter, w, cfg, force_all=False) -> Verdict`, and `verireason/writer/pipeline.py` with `produce_letter(r, mode, cfg) -> LetterOutcome`. Batch-verify all template letters (the invariant) and all natural letters. The natural-letter verdicts here use the **provisional** θ = 0.5 and `verifier_version` = `v-prov`. They are for debugging only: no reported number uses them, and they are superseded by 7.1 step 3.
CR-02 note: builds `w` with the stored `letter_ref` (`letter_refs.parquet`); the fallback template shows the same ref as the rejected draft. Test: a cached LLM letter verified with its own `w` passes R5 on the ref.

Acceptance criteria:
- Rule fail → template; LLM error → template; pass → LLM letter. With `in_service=false` the service verdict is rules-only, with `model_check_skipped=true` (tests, fake LLM).
- `template_invariant.json` shows 0 failures over all rejected test applicants (real run).

Verification: [local] `pytest tests/test_verify.py tests/test_pipeline.py -q`; [local] `python -m verireason.verifier.verify --all --config configs/default.yaml`
Dependencies: 6.4
Files likely touched: `verireason/verifier/verify.py`, `verireason/writer/pipeline.py`, `tests/test_verify.py`, `tests/test_pipeline.py`
Size: M

#### Task 6.6: Template injectors (dev split), moved from v0.2 Task 7.1 [R2-02]
Description: write `verireason/verifier/inject.py`, with the 9 `inject_<type>` functions, including `omitted_secondary_reason` [R1-04], plus `build_injected_set(clean, split, cfg)`. The templates go in `configs/injection_dev.yaml`. Source letters come from the **dev partition** only.
CR-02 note: builds `w` with the stored `letter_ref`.

This task moved into Step 6 because θ calibration (7.1) needs the dev injections. In v0.2 they were built after the tuning that used them.

Acceptance criteria:
- Per type: the text changes and the span is present; the omitted types leave no alias of the removed reason; secondary omission returns None on single-reason letters (tests).
- `dev.parquet` has 50 per type from a real run, and every source letter is in the dev partition (test).

Verification: [local] `pytest tests/test_inject.py -q`; [local] `python -m verireason.verifier.inject --split dev`
Dependencies: 6.5
Files likely touched: `verireason/verifier/inject.py`, `configs/injection_dev.yaml`, `tests/test_inject.py`
Size: M

**Checkpoint 6-B** (after 6.6).

---

### Step 7: Evaluation (Weeks 5–6, est. 32 h; 23 h before Step 8, 9 h after under DEC-12)
**Goal:**
- θ calibrated on a human-checked clean pool, then frozen;
- adjudicated verifier precision on natural letters;
- recall per error type (9 types) on a held-out template set (upper bound, DEC-10 A);
- the human-eval pack, with all its natural letters from the default writer;
- later: κ, verifier vs humans, and the headline verdict over the settings grid.

**Depends on:** 6.6 and 4.5; DEC-10 and DEC-12.

**Teacher covers:**
- error injection as testing the tester;
- why template recall is an upper bound;
- "any check" vs "expected check";
- Wilson intervals;
- κ and why raw agreement is not enough;
- annotator bias;
- the pre-registered rule and its robustness grid.

**Done when:**
- θ is frozen with a bumped `verifier_version`, and `adjudication.json` exists, built from frozen-version verdicts only;
- `recall_by_type.csv` (with caveats) and `natural_fail.csv` exist;
- the label pack has been sent;
- (7.5) `kappa.json`, `verifier_vs_humans.json`, `specificity.json`, `natural_error_rate.json` and `headline.json` exist.

#### Task 7.1: Calibrate θ, freeze, re-verify, then adjudicate [R1-03, R2-02]
CR-02 note: builds `w` with the stored `letter_ref`.
Description: write `verireason/eval/adjudicate.py`:
- `sample_dev(letters, n=100, seed) -> pd.DataFrame`;
- `tune_theta(dev_injected, dev_clean, grid) -> float`;
- `freeze_theta(cfg_path, theta) -> str`, which writes θ and bumps `verifier.version`, returning the new version;
- `sample_failures(verdicts, writer, n=100, seed, frozen_version) -> pd.DataFrame`;
- `summarize_adjudication(df) -> dict`, giving precision_natural with a Wilson CI and `L_verifier_adj`.

Draft `docs/human_eval_guidelines.md`, covering the 9 types, here; it is finalised in 7.4. The work runs **strictly in this order**:
1. Vishnu adjudicates up to 100 seeded dev-partition natural letters as clean or erroneous, giving `dev_adjudication.csv`. Dev injections from erroneous sources are dropped.
2. `tune_theta` runs on the dev injections plus the dev-clean letters (no template letters, no test data). `freeze_theta` then writes θ and the new `verifier_version`.
3. All eval-partition natural letters are re-verified with the frozen verifier into a new verdicts file.
4. `sample_failures` draws up to 100 per writer from the step-3 verdicts. Vishnu adjudicates them, and `summarize_adjudication` writes `adjudication.json`.

Acceptance criteria:
- **Order is enforced in code and in the artefacts.** `freeze_theta` refuses to run without `dev_adjudication.csv`. **`sample_failures` raises if any verdict's `verifier_version` ≠ the frozen version** (guard test, including the `v-prov` case). The manifests show the timestamps in the order step 1 < 2 < 3 < 4.
- `tune_theta` selects the expected θ on a toy pool, and the summary math is correct on toy data (tests).
- Real outputs exist: `dev_adjudication.csv`, `theta_tuning.csv` (dev curve), the frozen θ and version in config, and `adjudication.json` (≤ 100 per writer).

Verification: [local] `pytest tests/test_adjudicate.py -q`; [local] `python -m verireason.eval.adjudicate --sample-dev` → Vishnu fills the CSV → `--tune-freeze` → `python -m verireason.verifier.verify --all --partition eval` → `--sample-failures` → Vishnu fills the CSV → `--summarize`
Dependencies: 6.6
Files likely touched: `verireason/eval/__init__.py`, `verireason/eval/adjudicate.py`, `tests/test_adjudicate.py`, `configs/default.yaml`, `docs/human_eval_guidelines.md`
Size: S for the code (≈ 2 h). Plus ≈ 7.5 h of Vishnu's manual adjudication, in two sittings (step 1 ≈ 2.5 h, step 4 ≈ 5 h; estimates).

#### Task 7.2: Held-out test template set (DEC-10 = A; replaces the v0.3 rewrite and spot-check)
CR-02 note: builds `w` with the stored `letter_ref`.
Description: write `configs/injection_test.yaml`, a **second template set** for the 9 types. Its sentence patterns and wording are disjoint from `injection_dev.yaml`, for example different verbs, sentence positions and phrasings for each type. Commit it, and record the commit hash in the step report **before** any test recall is computed. Then build `test.parquet` with the existing `build_injected_set(..., split="test")`, using as sources eval-partition letters from both writers that pass the **frozen** verifier. There is no LLM, no Colab and no spot-check, because template labels are exact by construction.

Acceptance criteria:
- No template string, and no 5-gram, from `injection_dev.yaml` appears in `injection_test.yaml` (test).
- `test.parquet` has 50 per type, or the shortfall is reported, with `template_id` recorded.
- The commit hash of `injection_test.yaml` predates the first run of 7.3 (checked in the step report).

Verification: [local] `pytest tests/test_inject.py -q`; [local] `python -m verireason.verifier.inject --split test`
Dependencies: 7.1
Files likely touched: `configs/injection_test.yaml`, `tests/test_inject.py`
Size: S (≈ 2 h)

**Checkpoint 7-A** (after 7.2).

#### Task 7.3: Automatic evaluation
CR-02 note: builds `w` with the stored `letter_ref`.
Description: write `verireason/eval/verifier_eval.py`:
- `recall_by_type(verdicts, injected) -> pd.DataFrame`, covering:
  - rules alone, labelled as **deployed service**;
  - model alone and combined, labelled **offline only** (DEC-09 = C);
  - "any check" and "expected check";
  - per source writer;
  - Wilson CIs;
  - a fixed caveat field, "template errors written by the rule author; likely upper bound" (DEC-10 = A).
- `natural_fail(verdicts_natural) -> pd.DataFrame`;
- `wilson(k, n)`.

Report dev and test recall side by side.

Acceptance criteria:
- The `wilson` function and the recall, any/expected and caveat logic are correct on toy data (tests).
- Real `recall_by_type.csv` and `natural_fail.csv` exist, and RESULTS.md "Verifier" is filled in.

Verification: [local] `pytest tests/test_verifier_eval.py -q`; [local] `python -m verireason.eval.verifier_eval --config configs/default.yaml`
Dependencies: 7.2
Files likely touched: `verireason/eval/verifier_eval.py`, `tests/test_verifier_eval.py`, `docs/RESULTS.md`
Size: M

#### Task 7.4: Human-eval pack
Description: write `build_pack(natural, injected, cfg) -> tuple[Path, Path]`. It contains 75 natural letters, **all from `eval.default_writer`**, drawn from the eval partition, and 75 injected letters from the test template split, about 8 per type. It is shuffled with a seed and blinded. Finalise `docs/human_eval_guidelines.md`, covering the 9 types. Send the pack.
CR-02 note: builds `w` with the stored `letter_ref`; the pack (committed under `data/human_eval/`) never contains `applicant_id` or `request_ref`.

Acceptance criteria:
- The pack has 150 rows, the key is separate, there is no `SK_ID_CURR`, and the natural rows are 100% from the default writer (tests).
- The guidelines exist, and the annotators have received the pack (date recorded).

Verification: [local] `pytest tests/test_human_eval.py -q`; [local] `python -m verireason.eval.human_eval --build-pack`
Dependencies: 7.3
Files likely touched: `verireason/eval/human_eval.py`, `docs/human_eval_guidelines.md`, `tests/test_human_eval.py`, `data/human_eval/pack.csv`
Size: S

**Checkpoint 7-B** (after 7.4). Buffer B (about 5 h) follows. Under DEC-12 B, Step 8 may start here.

#### Task 7.5: Human-eval analysis and headline verdict
Description: in `human_eval.py`, write:
- `kappa(a, b) -> dict`, with pairwise κ, raw agreement, a bootstrap CI, **and each annotator vs consensus**;
- `consensus(...)`;
- `verifier_vs_humans(consensus, verdicts) -> dict`, for the mixed set **and** the natural subset, plus specificity [R1-12]. It includes **natural-subset recall on human-identified errors, with n = the number of consensus errors among the 75 natural letters and a Wilson CI** [R4-02].

In `verireason/eval/headline.py`, write `headline(cfg) -> dict`. It applies ARCHITECTURE §1.4: U_ci from the member bootstrap, L_human Wilson with n = 75, a verdict ∈ {supported, not_supported, inconclusive}, and the grid verdicts with the `sensitive_to_settings` flag. Fill in RESULTS.md "Human evaluation" and "Headline", including the annotator-bias statement.

Acceptance criteria:
- κ is checked against a hand calculation (test).
- All 3 verdict outcomes and the "sensitive" flag are tested on synthetic inputs.
- Real outputs exist, and the verdict is stated exactly as computed.

Verification: [local] `pytest tests/test_human_eval.py tests/test_headline.py -q`; [local] `python -m verireason.eval.headline --config configs/default.yaml`
Dependencies: 7.4 plus the returned labels. This includes Vishnu's own 150 labels (≈ 4 h, counted in §2) and the teammate's.
Files likely touched: `verireason/eval/human_eval.py`, `verireason/eval/headline.py`, `tests/test_headline.py`, `docs/RESULTS.md`
Size: M

**Checkpoint 7-C** (after 7.5).

---

### Step 8: Service (Weeks 5–6, est. 21 h)
**Goal:**
- FastAPI with D-001 auth;
- a raw-field input path with no train/serve skew;
- an append-only SQLite audit log;
- a slim Docker image and CI;
- measured p50/p95 and ₹ per 1,000 letters.

**Depends on:** 1.3, 4.4 and 6.5 (and 7.4 under DEC-12 B); DEC-13; D-001.

**Teacher covers:**
- request validation, and "absent" vs "null";
- train/serve skew;
- dependency injection;
- constant-time comparison;
- append-only triggers;
- percentiles;
- what a container includes.

**Done when:**
- the D-001 tests and the parity test pass;
- the container answers `/health` and a real POST;
- `bench.json` has p50/p95 per path and ₹ per 1,000 letters, with the price source and date.

#### Task 8.1: Audit store
Description: write `verireason/service/audit.py`, with `init_db`, `insert_record` and `get_record`. Add `AuditRecord` to `schemas.py`, including `request_ref`, a nullable `applicant_id`, `mode`, `n_null_fields` and `n_unseen_categories` [R1-10]. Turn on WAL and create the triggers.
CR-02 note: add `letter_ref TEXT UNIQUE` (nullable). Test: two approve rows with NULL `letter_ref` insert fine.

Acceptance criteria:
- The round-trip works, including a NULL `applicant_id` (test).
- UPDATE and DELETE raise (tests).

Verification: [local] `pytest tests/test_audit_store.py -q`
Dependencies: 6.5
Files likely touched: `verireason/service/audit.py`, `verireason/service/schemas.py`, `tests/test_audit_store.py`
Size: S

#### Task 8.2: API-key auth (D-001)
Description: write `verireason/service/auth.py`, with `load_keys`, `key_id` and `require_api_key`.

Acceptance criteria:
- The five D-001 tests pass.
- The key never appears in the DB or the logs (test).

Verification: [local] `pytest tests/test_auth.py -q`
Dependencies: 8.1
Files likely touched: `verireason/service/auth.py`, `tests/test_auth.py`
Size: S

**Checkpoint 8-A** (after 8.2).

#### Task 8.3: Endpoints and raw-field path [R1-08]
Description: write `verireason/service/api.py`.
CR-02 note: the handler calls `new_letter_ref()` for each rejection, regenerates once on an `IntegrityError` for `letter_ref`, builds `w` with it, and runs the same privacy guard as `generate_batch` before the writer call.
- On startup it loads the bundle from `artifacts/CURRENT.json`.
- `POST /v1/letters` accepts `applicant_id` or `application` (raw fields plus the aggregates). The `application` path goes through `build_application_features` and `apply_schema`.
- It also serves `GET /v1/letters/{id}/audit` and `GET /health`.

Acceptance criteria:
- TestClient with a fake LLM covers: reject → letter plus an audit row; approve → no letter; protected key → 422; **absent required key → 422; null value accepted and counted**; both or neither input → 422; LLM failure → template.
- **Parity test:** the service-path feature vectors equal the batch `features.parquet` rows for 100 test applicants (marked `data`, run locally).

Verification: [local] `pytest tests/test_api.py -q`; [local] `pytest -m data tests/test_parity.py -q`; [local] `uvicorn verireason.service.api:app` plus one `Invoke-RestMethod` call with a real key from `.env`
Dependencies: 8.2, 1.3
Files likely touched: `verireason/service/api.py`, `verireason/service/schemas.py`, `tests/test_api.py`, `tests/test_parity.py`
Size: M

#### Task 8.4: Docker
Description: write the `Dockerfile` and `.dockerignore`.
- It uses base `python:3.12-slim` (DEC-01).
- It installs the core dependencies from the lock with `xgboost` swapped for `xgboost-cpu` at the same version, then runs `pip install --no-deps .` [R1-15]. **No `nli` extra, torch, transformers or MiniCheck** (DEC-09 = C).
- It runs as a non-root user.
- The HEALTHCHECK uses python urllib [R1-10].
- CI also runs `docker build`.

Acceptance criteria:
- The build succeeds locally and in CI, and the image size is reported. `pip list` inside the image shows no torch, transformers or minicheck (a CI step).
- `docker run` with read-only mounts answers `/health` and one real POST.

Verification: [local, PowerShell] `docker build -t verireason .; docker run --env-file .env -v ${PWD}/artifacts:/app/artifacts:ro -v ${PWD}/data/processed:/app/data/processed:ro -p 8000:8000 verireason`
Dependencies: 8.3
Files likely touched: `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`
Size: S

**Checkpoint 8-B** (after 8.4).

#### Task 8.5: Benchmark, cost and replay
CR-02 note: bench letters take their ref from the service audit row, not from `letter_refs.parquet`.
Description: write `verireason/service/bench.py`:
- `run_bench(base_url, n_template, n_llm, key) -> dict`;
- `percentiles`;
- `cost_per_1000(rows, pricing)`;
- `--replay N --mode template`, which never uses the API quota [R1-06].

Fill in `pricing:` with the source URL and date (DEC-13). `n_llm` follows the §2.1 budget.

Acceptance criteria:
- The math is checked on toy data (test).
- A real `bench.json` holds p50/p95 for the **deployed** service per path: template, and LLM (default writer) with **rules-only** verification, plus the per-stage split (reasons / writer / verifier). It also holds ₹ per 1,000 letters for each writer at list price and actual, the machine spec and the date. MiniCheck's offline per-letter latency from 6.4 sits in a separate field labelled "offline only, not in service p95".

Verification: [local] `pytest tests/test_bench.py -q`; [local] `python -m verireason.service.bench --n-template 200 --n-llm 100`; `python -m verireason.service.bench --replay 500 --mode template`
Dependencies: 8.4
Files likely touched: `verireason/service/bench.py`, `configs/default.yaml`, `tests/test_bench.py`, `docs/RESULTS.md`
Size: M

**Checkpoint 8-C** (after 8.5).

---

### Step 9: Ops dashboard (Week 6, est. 12.5 h)
**Goal:** a password-gated Streamlit dashboard over the real audit DB and the stability results.

**Depends on:** 8.5 and 4.5.

**Teacher covers:**
- Streamlit's rerun model;
- `session_state`;
- fail-closed design;
- read-only connections;
- which chart answers which ops question.

**Done when:**
- the panels render from real data (screenshots);
- the gate tests pass;
- the dashboard refuses to start with no password.

#### Task 9.1: Password gate and data layer
Description: write:
- `dashboard/auth.py`, with `check_password(given, expected) -> bool`;
- `dashboard/data.py`, with `connect_ro`, `fallback_by_day` (filtering on `mode='llm'`), `failed_check_counts`, `reason_counts` and `get_letter`;
- `dashboard/app.py`, with the gate.

Acceptance criteria:
- `check_password` treats None as a refusal and uses compare_digest (tests).
- The queries return correct frames on a fixture DB (tests).
- The app stops when the env var is unset (manual).

Verification: [local] `pytest tests/test_dashboard.py -q`; [local] `streamlit run dashboard/app.py`
Dependencies: 8.5
Files likely touched: `dashboard/auth.py`, `dashboard/data.py`, `dashboard/app.py`, `tests/test_dashboard.py`
Size: S

#### Task 9.2: Ops panels
Description: in `app.py`, build the panels for fallback over time, error types caught, reason distribution and the stability heat-map. All four panels are built (DEC-16 = A).

Acceptance criteria: the panels render from the real DB and results (screenshots).

Verification: [local] `streamlit run dashboard/app.py` (manual)
Dependencies: 9.1
Files likely touched: `dashboard/app.py`
Size: S

#### Task 9.3: Applicant explorer
Description: in `app.py`, build the explorer: family SHAP → P vs τ → LLM draft → verdict → final letter → audit record.

Acceptance criteria: for one LLM-path letter and one fallback letter, every stage is shown (screenshots).

Verification: [local] manual
Dependencies: 9.2
Files likely touched: `dashboard/app.py`
Size: S

**Checkpoint 9** (after 9.3).

---

### Step 10: Write-up and demo (Week 7, est. 16.5 h)
**Goal:** a README with real headline numbers, honest limitations and the prior art; a demo; and interview preparation.

**Depends on:** all earlier steps.

**Teacher covers:**
- presenting a negative, inconclusive or "sensitive to settings" result;
- citing prior art without overclaiming;
- the brief §4 wording rules.

**Done when:**
- every README number links to RESULTS.md, which links to a step report;
- the brief §4 fact check passes.

#### Task 10.1: RESULTS.md consolidation and README
Description: write the README in the brief's order. The limitations section must cover:
- the data is not Indian;
- SHAP is not causal, and the TreeSHAP used is path-dependent;
- the instability is a **lower bound** (retraining variation only);
- the human set is small, and **Vishnu was not a blind annotator**;
- the precision on the mixed set does not transfer to real traffic;
- **template-only recall (DEC-10 = A):** test errors are templates written by the rule author, so recall is likely an upper bound for real LLM errors;
- **rules-only online checking (DEC-09 = C):** the deployed service verifies with the 8 rules only; MiniCheck numbers are offline, and the "rules alone" recall is the service's figure;
- both writers are free-tier APIs whose limits vary, and N per writer is reported.

Acceptance criteria:
- A cross-check table shows every README number is in RESULTS.md.
- The brief §4 checklist is ticked.

Verification: manual review by the reviewer
Dependencies: 7.5, 8.5, 9.3
Files likely touched: `README.md`, `docs/RESULTS.md`
Size: M

#### Task 10.2: Demo GIF and 2-minute video script
Description: record the GIF (dashboard explorer plus one API call) and write `docs/demo_script.md`.

Acceptance criteria: the GIF is embedded, and the script is ≤ 300 words.

Verification: manual
Dependencies: 10.1
Files likely touched: `docs/demo_script.md`, `docs/assets/demo.gif`, `README.md`
Size: S

#### Task 10.3: Interview Q&A and resume bullets
Description: write `docs/interview_prep.md`, with 10 questions and answers. These must include "which TreeSHAP?", "how do you prevent train/serve skew?", "isn't your Rashomon set just seed noise?" and "why trust recall on synthetic errors?". Add 3 resume bullets with real numbers.

Acceptance criteria: every numeric claim is traceable to RESULTS.md.

Verification: manual (the teacher checkpoint uses these questions)
Dependencies: 10.1
Files likely touched: `docs/interview_prep.md`
Size: S

*Optional Task 10.4: a 4-page stability note.* Size: M. Cut first.

**Checkpoint 10** (after 10.3).

---

## 4. Cuts

### 4.1 Never planned (zero hours in the §2 table)
- Task 10.4 (arXiv note).
- Task 5.6 (Indian language, DEC-11).
- The DEC-06 seed-only sensitivity.

These run only if the buffer allows.

### 4.2 The B1–B11 cut menu: **NOT applied** (DEC-16 = A)
This was DEC-16 option B. Vishnu chose A, so none of these cuts is taken up front. The table is kept **only** as the ordered menu for §4.3 if a step overruns.

Status after the v0.4 decisions:
- **B3** (model check evaluation-only) is **already in effect** through DEC-09 = C.
- **B5** (templates-only test injections) is **already in effect** through DEC-10 = A.
- Their hours are already removed from §2, so they are not available as further savings.
- **B10's** note about an "open model" rewriter no longer applies.

Hours saved are estimates, sized against the task estimates in §3 (v0.3).

| id | cut | hours saved | objective weakened, and how |
|---|---|---|---|
| B1 | Drop the tuning-grid sensitivity in 4.5 | 1 | O4: there is no hyperparameter-diversity check, so the README says the instability comes from retraining noise only |
| B2 | Reduce Step 9 to the password gate, panel 2 (error types), panel 3 (reasons) and the applicant explorer; drop panel 1 (fallback over time) and panel 4 (heat-map) | 4 | O9: no trend view and no stability view in the dashboard; the stability results stay in RESULTS.md |
| B3 | Model check evaluation-only (DEC-09 C): not in the Docker image, and no "model check on/off" benchmark variant | 2 | O6: the online guarantee is rules only, and the service p95 excludes the model check |
| B4 | `applicant_id`-only API: drop the raw `application` path, the `required_fields` 422s and the parity test (`apply_schema` stays for batch) | 3 | O8: the service cannot score a new applicant; the README states this limitation (the alternative accepted in R1-08) |
| B5 | Test injections from templates only (DEC-10 A): no rewriter, no 45-item spot-check | 4 | O6: test recall shares the circularity of the rule lexicons with the templates; it is reported with that caveat, and the dev and test splits use disjoint template sets |
| B6 | Eval-failure adjudication capped at 50 per writer (from 100) | 2.5 | O6: the CI on precision_natural and `L_verifier_adj` widens |
| B7 | Drop the recoverability model in 2.2 (keep the pairwise ρ/η/V audit) | 1.5 | O3: no "how predictable is gender from everything else" figure |
| B8 | Drop the demo GIF (keep the 2-minute script) | 1.5 | O10: a less visual README |
| B9 | Dev-clean adjudication capped at 60 letters (from 100) | 1 | O6: θ is tuned on a smaller clean pool |
| B10 | Single writer (DEC-08 C): keep only `eval.default_writer`, drop the other writer's generation, notebook, stats and adjudication | 4 | O5/O6: no between-writer comparison. If the open model is the one dropped, B5 is forced, because there is no rewriter |
| B11 | Teaching cut from 3 h to 2 h on the lighter steps S0, S3, S9 and S10 | 4 | The "understand" half of the goal: less time for re-explaining gaps on those four steps. The teacher's checkpoint still gates each step |
| | **total** | **≈ 28.5** | buffer at 210 h ≈ 22.5 h (≈ 10.5%) |

### 4.3 Cuts if a step overruns
1. N per writer from 1,000 to 300 (DEC-12 floor). This saves wall-clock time and quota, not hands-on hours.
2. Then, with Vishnu's OK each time, the remaining B items in this order: B1, B8, B7, B2, B9, B6, B4, B10, B11. B3 and B5 are already in effect.

**Never cut:**
- the stability study and gate (O4);
- the rule verifier and template fallback (O5/O6);
- injection recall per type on the disjoint test template set, with its caveat (O6);
- adjudicated precision (O6);
- κ (O7);
- the audit log and D-001 auth (O8);
- an honest README (O10).

## 5. Open questions for Vishnu
These are in addition to the still-open DEC-11 and DEC-15.
- Who is the second annotator, and are they free in Weeks 5–6? They label 150 letters.
- Will the primary heavy-compute platform be Colab or Kaggle notebooks? The plan assumes Colab, with Kaggle as the RAM fallback. The heavy runs are training, the Rashomon set, SHAP and offline MiniCheck. The writers are now APIs.
