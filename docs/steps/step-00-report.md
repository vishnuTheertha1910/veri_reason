# Step 00: Setup
Status: **DONE-PENDING-COLAB**, with several items **BLOCKED ON VISHNU**. Python 3.12 has been resolved since round 0; see "Round 1 fixes". Still blocked: Kaggle token and rules, a valid Groq key, a Gemini key, GitHub remote, Colab run, console limits, annotator). Everything the builder can do locally is done and green. See "Vishnu: please do" at the end.

Date: 2026-12-03. Local OS = Windows 11; checkpoint commands were verified in PowerShell 5.1. Round 0 ran on a Python 3.13.3 stand-in. Since round 1, everything runs on **Python 3.12.10** in Vishnu's venv. The latest results are in "Round 2 fixes": 29 passed, ruff clean.

## What was built
| file | task | purpose |
|---|---|---|
| `pyproject.toml` | 0.1 | Package metadata. `requires-python = ">=3.12,<3.13"` (DEC-01) and `xgboost>=3.3,<3.4`. Core dependencies plus the extras `nli`, `dashboard`, `kaggle` and `dev`, each with a one-line reason (BUILD_PLAN 0.1 table). Also holds the pytest markers (`data`, `nli`, `llm`) and the ruff settings. |
| `verireason/__init__.py` | 0.1 | `__version__ = "0.1.0"`. Every reasons.json later records it as `engine_version`. |
| `verireason/{data,model,reasons,writer,verifier,service,eval}/__init__.py` | 0.1 | Empty subpackages, each with a one-line docstring naming its components. The layout follows brief §6, plus `eval/` from ARCHITECTURE §3. |
| `.gitignore` | 0.1 | The orchestrator's file was kept as is. The DATA_PLAN §6 entries were appended: `data/*`, `!data/human_eval/`, `artifacts/`, `*.ubj`, `*.npy`, `!tests/fixtures/*.parquet` and `.ipynb_checkpoints/`. `*.egg-info/` was added because the editable install creates it. |
| `.env.example` | 0.1 | Names only, all values empty: Kaggle, Gemini, Groq, API keys, dashboard password, path overrides. |
| `README.md` | 0.1 | A short project stub with install commands for PowerShell. It is prepended above the existing kit README, which is unchanged. |
| `verireason/config.py` | 0.2 | `load_config(path)` reads the YAML and applies the `VERIREASON_DATA_DIR` / `VERIREASON_ARTIFACT_DIR` overrides. `config_sha256(cfg)` gives a stable fingerprint for artefact manifests. |
| `configs/default.yaml` | 0.2 | Every section in ARCHITECTURE §9, with values copied from the architecture and a section reference next to each. Undecided values are `null` and name the task that sets them (e.g. `eval.default_writer`, writer model IDs and limits, `service.required_fields`, pricing). |
| `tests/conftest.py`, `tests/test_config.py`, `tests/test_smoke.py` | 0.2 | Config acceptance tests and an import smoke test. |
| `verireason/data/download.py` | 0.3 | `download(cfg)`, `write_manifest(raw_dir, name)` (records one file's entry; changed from `write_manifest(raw_dir)` in round 2), `read_manifest`, `sha256_of`, `fetch_file`, `unzip_if_needed`, `discard_untrusted` and `explain_kaggle_error`. CLI: `python -m verireason.data.download --config configs/default.yaml`. |
| `tests/test_download.py` | 0.3 | 18 tests (after round 2; `pytest --collect-only -q tests/test_download.py` → `18 tests collected`) that need no network. They cover:<br>• manifest content;<br>• fetching only missing files;<br>• skip-and-verify on re-run;<br>• a changed file detected;<br>• refetching untrusted files;<br>• a manifest write per fetch;<br>• a drifted file not being re-blessed;<br>• stray CSVs not being recorded;<br>• the auth and 403 messages;<br>• unzip, a bad zip and an interrupted unzip;<br>• `fetch_file` with `subprocess.run` faked. |
| `requirements-lock.txt` | 0.4 | Generated with `uv pip compile pyproject.toml --universal --all-extras` (435 lines). |
| `notebooks/00_colab_setup.ipynb` | 0.4 | A thin notebook (12 cells after round 1, no outputs) that mounts Drive, clones safely with an optional token (round 1), lists core packages before and after the install, installs with `-c`, loads secrets as presence-only, prints the Python version and RAM, runs pytest, and has an optional download cell. |
| `.github/workflows/ci.yml` | 0.4 | Ubuntu with Python 3.12. Installs with `-c requirements-lock.txt -e ".[dev]"`, then runs `ruff check`, `ruff format --check` and `pytest -m "not data and not nli and not llm"`. |
| `scripts/check_llm_limits.py` | 0.5 | Makes one call per provider through the `openai` SDK. It prints latency, tokens, whether the `json_schema` response format is accepted, and the `x-ratelimit-*` headers. It never prints the key. |

## Key implementation choices
| choice | alternatives | why | where |
|---|---|---|---|
| `config_sha256` leaves out the `paths` section | hash everything | The same experiment run locally and on Colab has different folders but identical settings, so it should get the same fingerprint. Keys are sorted, so YAML key order does not matter. | `verireason/config.py` |
| An **empty** env var does not override the path | any set value overrides | `.env.example` has `VERIREASON_DATA_DIR=` empty. If it is copied to `.env` as is, `load_dotenv` would otherwise set the data dir to `""`. | `load_config`, `test_empty_env_var_keeps_yaml_value` |
| `load_config` does **not** call `load_dotenv`; the CLIs do | load `.env` inside `load_config` | This keeps the loader pure, so tests are not affected by a real `.env`. Only the entry points (`download.main`, the check script) read `.env`. | `download.main`, `scripts/check_llm_limits.py` |
| Kaggle CLI called as `sys.executable -m kaggle` via `subprocess` | `shutil.which("kaggle")`, or the Kaggle Python API | **Found in a real run:** `shutil.which` failed when the venv was not activated (the first run printed "Kaggle CLI not found" although it was installed). `python -m kaggle` always uses the same environment as our package. The Python API authenticates at import time, which makes errors harder to explain. | `fetch_file` |
| A re-run re-hashes files that are in the manifest | trust file presence | Acceptance criterion: "a rerun skips existing files and verifies their hashes". A mismatch raises `DownloadError`, because raw data must not drift silently. | `download` |
| The manifest records one file at a time (round 2). Entries for files this run did not fetch are copied unchanged, so their `downloaded_at` and sha256 are kept. | rebuild the manifest from a folder listing (rounds 0–1) | A rebuild re-hashed unverified files and could record a drifted file as good (R2-01). | `write_manifest(raw_dir, name)` |
| Task 0.5 is a **script**, not a pasted snippet | a snippet in the report | Multi-line Python in PowerShell needs fragile here-strings, and Vishnu must re-run it for Gemini and possibly a second Groq model. It lives in `scripts/`, not the package, because Task 0.5 adds no package code. | `scripts/check_llm_limits.py` |
| The check script tries `json_schema` first, and falls back to `json_object` only on 400/422 | always try both | A 401 or 429 would fail the fallback too, so a second call would only waste quota. **This was fixed after a real run** in which a 401 triggered the pointless fallback. | `main()` in the script |
| `ruff` excludes `docs/` | none | `ruff format` 0.17.6 formats Python snippets inside Markdown, and it flagged the frozen ARCHITECTURE.md and the lesson file. Those are frozen documents, not code. | `pyproject.toml [tool.ruff]` |
| `six` added to the `kaggle` extra | pin an older kaggle | **Found in a real run:** `kaggle --version` crashed with `ModuleNotFoundError: No module named 'six'`. kaggle 2.2.5 imports `six` (`kaggle/models/upload_file.py:22`) but does not declare it. **New tiny dependency: needs Vishnu's OK** (see Deviations). | `pyproject.toml` |
| MiniCheck pinned to commit `b58b9fa69acbd1015ec970fa65dd752413a053d2` | `@main` | ARCHITECTURE §10 says "pinned to a commit hash". The hash is the current `main` from `git ls-remote` (output below). | `pyproject.toml [nli]` |

## Commands run and real outputs
All commands ran from `D:\veri_reason`. Shell commands ran in Git Bash unless marked PowerShell.

**Python versions available (0.1 prerequisite)**
```
$ py -0p
 -V:3.13 *        C:\Users\vishnu\AppData\Local\Programs\Python\Python313\python.exe
 -V:3.11          C:\Users\vishnu\AppData\Local\Programs\Python\Python311\python.exe
$ python --version
Python 3.11.0
PS> py -3.12 --version
No suitable Python runtime found
```
**Python 3.12 is not installed.** As instructed, I did not install it. I built and tested in a **Python 3.13.3** venv as a stand-in.

**Credential presence (presence test only, values never printed)**
```
ls: cannot access 'C:\Users\vishnu/.kaggle': No such file or directory
KAGGLE_USERNAME: not set
KAGGLE_KEY: not set
GEMINI_API_KEY: not set
GROQ_API_KEY: set
ls: cannot access '/d/veri_reason/.env': No such file or directory
```

**The version pin works (3.13 is refused)**
```
$ .venv/Scripts/python.exe -m pip install -e ".[dev]"
ERROR: Package 'verireason' requires a different Python: 3.13.3 not in '<3.13,>=3.12'
```

**Stand-in install on 3.13, for local verification only**
```
$ .venv/Scripts/python.exe -m pip install --ignore-requires-python -e ".[dev]"
Successfully installed ... uv-0.13.12 uvicorn-0.55.0 verireason-0.1.0 xgboost-3.3.0
$ python -c "import verireason; print(verireason.__version__)"
0.1.0
$ python -c "import xgboost, pandas, numpy; print(xgboost.__version__, pandas.__version__, numpy.__version__)"
3.3.0 3.1.2 2.5.5
```

**MiniCheck commit for the `nli` pin**
```
$ git ls-remote https://github.com/Liyan06/MiniCheck.git HEAD refs/heads/main
b58b9fa69acbd1015ec970fa65dd752413a053d2	HEAD
b58b9fa69acbd1015ec970fa65dd752413a053d2	refs/heads/main
```

**Lock generation (0.4)**
```
$ uv --version
uv 0.13.12 (093e301bd 2026-12-01 x86_64-pc-windows-msvc)
$ uv pip compile pyproject.toml --universal --all-extras -o requirements-lock.txt
real 0m3.375s
$ wc -l requirements-lock.txt
435 requirements-lock.txt
$ grep -nE "^(torch|transformers|minicheck|numpy|pandas|kaggle|xgboost|six)" requirements-lock.txt
kaggle==2.2.5 · minicheck @ git+...@b58b9fa6... · numpy==2.5.5 · pandas==3.1.2
six==1.17.0 · torch==2.15.0 · transformers==5.25.1 · xgboost==3.3.0
```
`torch` and `transformers` appear only because `--all-extras` resolves the `nli` extra. Nothing from `nli` was installed locally.

**Kaggle CLI bug found, fixed by adding `six`**
```
$ kaggle --version
  File "...\kaggle\models\upload_file.py", line 22, in <module>
    import six
ModuleNotFoundError: No module named 'six'
$ python -c "import importlib.metadata as m; print(m.requires('kaggle'))"
bleach, certifi>=2026.10.19, jupytext, kagglesdk<1.0,>=0.1.38, packaging, protobuf,
python-dateutil, python-dotenv, python-slugify, requests, tqdm, urllib3>=1.15.1   (no six)
# after adding six to the [kaggle] extra and re-locking:
$ kaggle --version
Kaggle CLI 2.2.5
```

**The lock installs as a constraint file (Windows, 3.13 stand-in)**
```
$ pip install --ignore-requires-python -c requirements-lock.txt -e ".[dev,kaggle]"
Successfully installed verireason-0.1.0      (only a setuptools "Editable installation" BuildBackendWarning)
$ pip check
No broken requirements found.
```

**The lock resolves for Python 3.12 on Linux (CI/Colab) and on Windows.** This is a resolution check only, not an install.
```
$ UV_PYTHON_DOWNLOADS=never uv pip compile pyproject.toml --extra dev --extra kaggle \
    -c requirements-lock.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 ...
Resolved 79 packages in 133ms      ... kaggle==2.2.5 numpy==2.5.5 pandas==3.1.2 six==1.17.0 uv==0.13.12 xgboost==3.3.0
$ (same with --python-platform x86_64-pc-windows-msvc)
Resolved 79 packages in 133ms      ... same pins
```
Side effect to report: my **first** attempt ran without `UV_PYTHON_DOWNLOADS=never`, and uv tried to download a managed CPython 3.12.16. It printed `warning: A managed Python download is available for Python 3.12, but an error occurred when attempting to download it`. About 69 MB was left in `%APPDATA%\uv\python` (`du -sh` → `69M`). My attempt to delete it was **denied by the permission system**, so it is still there. Vishnu decides (item 10 below). The same run also left a stray file named `-` in the repo (from `-o -`), which I deleted.

**Notebook validity**
```
$ python -c "import nbformat; nb = nbformat.read('notebooks/00_colab_setup.ipynb', 4); nbformat.validate(nb); ..."
cells 9 outputs 0
```

**CI workflow (validated locally as far as possible)**
```
$ python -c "import yaml; w = yaml.safe_load(open('.github/workflows/ci.yml')); ..."
['name', True, 'jobs']          # 'on' parses as True in YAML 1.1; GitHub reads it correctly
['actions/checkout@v4', 'actions/setup-python@v5', 'Install (lock file as constraint)', 'Lint', 'Test']
```
**CI: not yet run (no remote).**

**Download script, real run without credentials (0.3)**

First run, before the fix:
```
$ .venv/Scripts/python.exe -m verireason.data.download --config configs/default.yaml
ERROR: Kaggle CLI not found. Install it with: pip install -e ".[kaggle]"
```
The CLI was installed, but the venv was not on PATH. That run led to the switch to `python -m kaggle`.

After the fix:
```
fetch  application_train.csv
ERROR: Kaggle download failed:
Authentication required to call the Kaggle API.
...
Recommended: log in with OAuth via a web-based authorization flow.
    kaggle auth login
If you'd rather not use OAuth, generate an API token at
  https://www.kaggle.com/settings/api  (click "Generate New Token" under "API")
  Option A: Environment variable   export KAGGLE_API_TOKEN=...
  Option B: API token file         Save the token to ~/.kaggle/access_token
exit=1
```
The CLI text appears twice in the real output, once from stdout and once from stderr; it is trimmed here.

**What worked for auth** (DATA_PLAN §1.4 marked this UNVERIFIED). Kaggle CLI 2.2.5 tries an access token first (`KAGGLE_API_TOKEN` or `~/.kaggle/access_token`), then the legacy API key (`kaggle.json`, or `KAGGLE_USERNAME` + `KAGGLE_KEY`). I read this in the installed source, `kaggle_api_extended.py`: "1. An active access token  2. A legacy API key." The 401 hint and `.env.example` now name both options.

Side effect: running the CLI created an empty `%USERPROFILE%\.kaggle\` folder (timestamp 10:01).

**No data was downloaded. The 5 files and MANIFEST.json do not exist yet.**

**LLM check (0.5), real runs**
```
$ python scripts/check_llm_limits.py --provider groq --model llama-3.3-70b-versatile
provider=groq model=llama-3.3-70b-versatile base_url=https://api.groq.com/openai/v1
response_format=json_schema: REJECTED status=401 Error code: 401 - Invalid API Key
response_format=json_object: REJECTED status=401 Error code: 401 - Invalid API Key
No successful call.
```
After the fix (no fallback on 401):
```
$ python scripts/check_llm_limits.py --provider groq --model llama-3.3-70b-versatile
response_format=json_schema: REJECTED status=401 Error code: 401 - Invalid API Key
No successful call.
$ python scripts/check_llm_limits.py --provider gemini --model gemini-flash-latest
GEMINI_API_KEY is not set; put it in .env. No call made.
```
Groq calls made: 3, all 401. A 401 is rejected before any model runs, so no quota should be consumed, but this is not verified. Gemini calls made: 0.

**The `GROQ_API_KEY` in this machine's environment is invalid.** It is set outside `.env`, at the Windows user or system level. Note: `load_dotenv()` does not override variables that already exist, so a stale Windows-level variable would **win over** a correct value in `.env`.

**Mutation check of the tests**

I made two mutations in copies of the code, ran the suite, then restored the originals:
- `if actual != previous[...]` → `if actual == "never"`;
- `if value:` → `if value is not None:`.
```
FAILED tests/test_config.py::test_empty_env_var_keeps_yaml_value
FAILED tests/test_download.py::test_rerun_detects_changed_file
2 failed, 16 passed
# originals restored:
18 passed in 0.36s
```

## Tests (checkpoint 0-A and 0-B), PowerShell
```
PS> .venv\Scripts\Activate.ps1
PS> $PSVersionTable.PSVersion.ToString()   → 5.1.26100.9818
PS> python --version                        → Python 3.13.3
PS> python -c "import verireason; print(verireason.__version__)"  → 0.1.0
PS> pytest -q                               → 18 passed in 0.20s
PS> ruff check .                            → All checks passed!
PS> ruff format --check .                   → 25 files already formatted
PS> pytest -m "not data and not nli and not llm" -q  → 18 passed in 0.28s
```
`pytest -q` → **18 passed, 0 failed** (Python 3.13.3 stand-in).

## Results (numbers)
| item | value | source |
|---|---|---|
| Python version used locally | 3.13.3 (stand-in); **3.12 not installed** | `py -0p`, PowerShell output above |
| xgboost resolved/installed | 3.3.0 | install output, lock |
| Lock size | 435 lines; 79 packages for `[dev,kaggle]` on Python 3.12 (Linux and Windows) | `wc -l`, uv resolve output |
| Tests | 18 passed in round 0 (Python 3.13.3); **29 passed after round 2 (Python 3.12.10)** | PowerShell `pytest -q`; "Round 2 fixes" |
| Kaggle rules clause | **PENDING (Vishnu)** | — |
| 5 raw files + sha256 manifest | **PENDING (no Kaggle credentials)** | — |
| Colab Python version, RAM total | **PENDING — run on Colab** | — |
| CI | **not yet run (no remote)** | — |
| Gemini model IDs, RPM/RPD/TPM/TPD | **NOT YET MEASURED** (no key; AI Studio page not read) | — |
| Groq model ID, RPM/RPD/TPM/TPD | **NOT YET MEASURED** (key in env returns 401) | — |
| `days_p` per provider (§2.1 rule) | **NOT YET COMPUTED** | — |
| DEC-15 recommendation | **PENDING** (needs the four limits above) | — |
| Annotator | **PENDING (Vishnu)** | — |

## Colab instructions (Task 0.4, and optionally 0.3)
Prerequisite: the repo is on GitHub (item 6 below). For a private repo, use a URL with a fine-grained read-only token from Colab Secrets, or make the repo public.
1. Open `notebooks/00_colab_setup.ipynb` in Colab (File → Open notebook → GitHub). Runtime → Change runtime type → CPU is enough.
2. In the Secrets panel (key icon), add `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`), `GEMINI_API_KEY` and `GROQ_API_KEY`, and switch on notebook access for each.
3. In cell 3, set `REPO_URL`. Then use Runtime → Run all.
4. If pip changes Colab's preinstalled numpy or pandas and Colab asks you to **restart the session**, restart, then run again from the secrets cell down. The lock pins numpy 2.5.5 and pandas 3.1.2; Colab's own versions are unknown to me.
5. Expected runtime: a few minutes, mostly the pip install. This is an estimate, not measured.
6. **Paste back:**
   - the output of `git log -1` (cell 3);
   - the tail of the pip install (cell 4);
   - the secrets cell (present/MISSING only);
   - `python ...` and `ram_total_bytes ...` (cell 6);
   - the full pytest output (cell 7);
   - if you ran it, the download cell output and the contents of `/content/drive/MyDrive/verireason/data/raw/MANIFEST.json`. These are file names, byte counts and hashes; no data.
7. Nothing needs to be downloaded back from Colab for Step 0.

## Deviations from plan
1. **Python 3.13.3 instead of 3.12 for local verification**, with `--ignore-requires-python`. 3.12 is not installed, and I was told not to install it. The 0.1 acceptance criterion "`pip install -e ".[dev]"` succeeds on Python 3.12" is therefore **not yet met**. The pin itself is proven: it refuses 3.13. The `.venv` must be recreated with 3.12 (item 1).
2. **New dependency `six` in the `[kaggle]` extra**, because of the upstream kaggle 2.2.5 packaging bug shown above. It is a tiny pure-Python package, but the rules say new dependencies need Vishnu's OK. The alternative is pinning an older `kaggle`.
3. **`ruff` excludes `docs/`** (tool behaviour; see choices). No documents were modified.
4. **Kaggle auth.** The plan names `kaggle.json`. Kaggle CLI 2.2.5 prefers a new access token (`KAGGLE_API_TOKEN` / `~/.kaggle/access_token`) but still accepts the legacy key. Both are documented; no code depends on which one is used.
5. **README.** The project stub is prepended to the existing kit README rather than replacing it.

## Notes for later steps
- **Step 1 (Task 1.1):** replace DATA_PLAN §1.1's community-reported sizes with the `bytes` values from `MANIFEST.json` once it exists.
- **Task 5.2:** `writer.timeout_s` is `null` in the config and must be set there. The check script shows how to read the `x-ratelimit-*` headers.
- **Task 8.3:** fill `service.required_fields`.
- **Step 8:** fill `pricing.*`; add `docker build` to `ci.yml` (Task 8.4).
- `verifier.version` starts at `v0`. Task 7.1 bumps it when θ is frozen; the starting label is my choice, since the architecture does not name one.
- All seeds in `default.yaml` are 42 (`seed`, `rashomon.seed`, `inject.seed`, `human_eval.seed`). The architecture asks only that each stream has its own explicit seed or generator, not that the values differ.

## Vishnu: please do
1. **Install Python 3.12** (DEC-01). Run either `winget install -e --id Python.Python.3.12`, or the 3.12 Windows installer from python.org. Then recreate the venv in PowerShell:
   ```powershell
   cd D:\veri_reason
   Remove-Item -Recurse -Force .venv
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -c requirements-lock.txt -e ".[dev,kaggle]"
   pytest -q ; ruff check . ; ruff format --check .
   ```
   Paste the output.
2. **Kaggle rules.** While logged in, open https://www.kaggle.com/competitions/home-credit-default-risk/rules, accept the rules, and **paste the clause on data use and redistribution** into this report.
3. **Kaggle token.** At https://www.kaggle.com/settings/api, click "Generate New Token". Then do **one** of these:
   - save the token as `%USERPROFILE%\.kaggle\access_token`;
   - put `KAGGLE_API_TOKEN=...` in `D:\veri_reason\.env`;
   - for a legacy `kaggle.json`, put it at `%USERPROFILE%\.kaggle\kaggle.json`.

   Then run `python -m verireason.data.download --config configs/default.yaml` and run it a **second** time to show the skip-and-verify path. Paste both outputs and `data\raw\MANIFEST.json`.
4. **API keys.**
   - The `GROQ_API_KEY` already set in your Windows environment returns **401 Invalid API Key**. Create a new key at console.groq.com, and either update the Windows variable or delete it and put the key in `.env`. A stale Windows variable overrides `.env`.
   - Create a Gemini key in AI Studio and put `GEMINI_API_KEY=...` in `.env`.
   - Never paste keys into chat.
5. **Console limits (Task 0.5).**
   - **AI Studio** rate-limit page: write down, with today's date, the exact Gemini Flash and Flash-Lite model IDs and their free RPM, RPD and TPM.
   - **Groq console** limits page (logged in): pick a **production** model (e.g. `llama-3.3-70b-versatile` or `openai/gpt-oss-120b`), then write down its exact ID and its RPM, RPD, TPM and **TPD**.
   - Then run:
     ```powershell
     python scripts\check_llm_limits.py --provider groq   --model <groq-id>
     python scripts\check_llm_limits.py --provider gemini --model <gemini-id>
     ```
     Paste the outputs. The builder then fills in §2.1 `days_p`, and the DEC-15 recommendation follows.
6. **GitHub remote.** Create an empty repo, then run `git remote add origin <url>` and `git push -u origin <branch>`, after the orchestrator's commit. Report whether the Actions run is green.
7. **Colab.** Run `notebooks/00_colab_setup.ipynb` as described above, and paste the Python version, `ram_total_bytes` and the pytest output.
8. **Annotator.** Name the teammate who will label 150 letters, and confirm they are free in Weeks 5–6.
9. **Approve or reject the `six` dependency** (Deviation 2).
10. **uv leftover.** About 69 MB of a partial CPython 3.12.16 download is in `%APPDATA%\uv\python`, from my first uv check. You can keep it, or remove it with `Remove-Item -Recurse -Force $env:APPDATA\uv\python`. It is not used by anything here.

## Round 1 fixes
Review: `docs/reviews/step-00-round-1.md`. Date: 2026-12-03.

### Python 3.12: Task 0.1's install criterion is now met on Windows
Vishnu installed Python 3.12.10, deleted the 3.13 `.venv`, and recreated it with `pip install -c requirements-lock.txt -e ".[dev,kaggle]"`. His install output: "Successfully installed ... verireason-0.1.0 ... xgboost-3.3.0". I confirmed the installed packages:
```
$ .venv/Scripts/python.exe -m pip list | grep -iE "^(verireason|xgboost|pytest|ruff|kaggle|six|uv|nbformat) "
kaggle 2.2.5 · nbformat 5.11.1 · pytest 9.2.0 · ruff 0.17.6 · six 1.17.0 · uv 0.13.12
verireason 0.1.0 (D:\veri_reason) · xgboost 3.3.0
```
- Every check in this section ran in that venv. `--ignore-requires-python` is no longer used anywhere.
- This **supersedes Deviation 1 and "Vishnu: please do" item 1**.
- Still open: the Colab and CI legs of "installs on Windows **and** Colab"; see items 6 and 7.

### Findings → fixes → evidence
| finding | fix | evidence |
|---|---|---|
| **R1-01** [MAJOR]: files present but not in the manifest were trusted; extraction wrote straight to the final name; the manifest was written only once, at the end | Fixed in `verireason/data/download.py`:<br>(1) New `discard_untrusted(raw_dir, name)` deletes a file that is not in the manifest, together with its `.zip`/`.part` leftovers, **before** the fetch loop. `write_manifest` (which lists every CSV) can then only record verified or freshly fetched files.<br>(2) `write_manifest` now runs **after each** successful `fetch_file`, so "in the manifest" means "a fetch completed".<br>(3) `unzip_if_needed` streams into `<name>.part`, then calls `os.replace` onto `<name>`.<br>(4) `zipfile.BadZipFile` is wrapped in `DownloadError(...) from err`. | New tests:<br>`test_present_file_without_manifest_entry_is_refetched`<br>`test_manifest_written_after_each_fetch`<br>`test_bad_zip_raises_download_error`<br>`test_interrupted_unzip_leaves_no_final_file`<br>The new mutations M6, M7 and M8 are each caught (table below). |
| **R1-02** [MAJOR]: no tests for the Kaggle CLI boundary; M1–M4 survived | Added:<br>• `test_fetch_file_builds_command_and_unzips`: fakes `dl.subprocess.run` and asserts `-m kaggle`, `-c`, `-f` and `-p`, plus the unzip;<br>• `test_fetch_file_raises_on_nonzero_exit`;<br>• `test_fetch_file_raises_if_file_missing_after_success`;<br>• a sentinel `downloaded_at` (`2000-01-01T00:00:00+00:00`) in `test_rerun_skips_existing_files_and_keeps_timestamp`;<br>• `test_sha256_ignores_key_order`.<br>A `kaggle_installed` fixture fakes `find_spec`, so these tests also run in CI, which installs only `[dev]`. | Mutation table below: M1–M4 now each **fail**. |
| **R1-03** [MAJOR]: a private-repo token would end up in the notebook and in `.git/config` | The repo-visibility choice is **left open for Vishnu**. The notebook is now safe either way:<br>• the clone cell reads an optional `GITHUB_TOKEN` from Colab Secrets;<br>• it clones with `subprocess.run(..., capture_output=True)`, so the URL is never echoed;<br>• it redacts the token from any error text;<br>• it then runs `git remote set-url origin REPO_URL` to scrub the token from `.git/config`, and deletes the variables.<br>The next cell prints `git remote get-url origin`, which must show no token. A public repo needs no token. The intro cell says "never type a token into a cell" and "clear outputs before saving to GitHub". | `nbformat.validate` → `cells 12 outputs 0`. The secret scan of the repo (excluding `.venv` and `.git`) gives `no matches`. |
| **R1-04** [MINOR]: the 401 hint never fired on the real Kaggle text | `explain_kaggle_error` now also matches `"Authentication required"`, the real kaggle 2.2.5 text seen in the Step 0 run. The message is reworded to "Kaggle could not authenticate you…". A docstring note says the 403 text is assumed (community-reported). The test now uses the real first line. | `explain_kaggle_error('Authentication required to call the Kaggle API.', 'u')` → `Kaggle could not authenticate you. Generate a new token at h…` |
| **R1-05** [MINOR]: the Colab pip step replaces the preinstalled stack invisibly | Added a `pip list \| grep -iE "^(numpy\|pandas\|scikit-learn\|scipy\|xgboost\|pyarrow) "` cell before and after the install. | Notebook cells 5 and 7. Vishnu pastes both (see the updated Colab paste-back below). |
| **R1-06** [MINOR]: all four seed streams were 42 | `seed: 42`, `rashomon.seed: 4201`, `inject.seed: 4202`, `human_eval.seed: 4203`, with a comment saying they differ on purpose. Added `test_seed_streams_are_distinct`. This supersedes the "all seeds are 42" note in "Notes for later steps". | The test passes; it is in the 27 below. |
| **R1-07** [SUGGESTION]: CI hardening | **Accepted.** Added `permissions: contents: read`, `python -m pip install --upgrade pip`, and `cache: pip`. | `.github/workflows/ci.yml`. CI is still not run (no remote). |
| **R1-08** [SUGGESTION]: `kaggle>=1.6` is too loose | **Accepted.** Changed to `kaggle>=2.2`. The `six` comment now says "remove when kaggle declares it". Re-locked: the diff is annotation comments only (`#   httpx2`, `#   referencing`, `#   starlette`), with **no version pin changes**. | `diff lock.old requirements-lock.txt` → 3 comment lines added. |
| **R1-09** [SUGGESTION]: redact the key in printed error bodies | **Accepted.** `message = err.message.replace(api_key, "***")` before printing. | `scripts/check_llm_limits.py` |
| P8 `six` | The reviewer recommends approving it. That is still Vishnu's call (item 9). | — |

### Incidents during this round (reported as they happened)
1. **Broken test strings.** My first edit script was a shell heredoc. The tool layer unescaped `\n` inside it, so several test strings in `tests/test_download.py` contained real newlines. Vishnu ran `pytest -q; ruff check .` at that moment and saw 23 errors. I fixed every affected string with direct edits: lines 85, 99–101, 168–174, 198–200 and 211–213 in the old numbering. I grepped `verireason/`, `tests/` and `scripts/` for the pattern and found no other case. This is the same cause as the `\a` control-character slip in round 0. From now on, I make edits with backslashes only through the Edit tool.
2. **CRLF line endings.** My Python edits used `Path.write_text`, which writes CRLF on Windows. I normalised `download.py`, `test_config.py`, `default.yaml`, `ci.yml`, `pyproject.toml` and `check_llm_limits.py` back to LF.
3. **Two genuine test bugs found by running on 3.12.** `fake_fetch` wrote in text mode, so Windows wrote CRLF and the expected hash differed; it now writes bytes. And one `match=` was case-sensitive against "Accept…"; it now uses `(?i)`. Both were fixed before the results below.

### Mutation experiments (reviewer's M1–M5 plus new M6–M8)
The script `scratchpad/mutate.py` applies one textual mutation, runs `pytest -q`, and restores the original bytes:
```
M1 keep-timestamp inverted: 1 failed, 26 passed in 0.46s
M2 returncode check inverted: 3 failed, 24 passed in 0.45s
M3 post-fetch exists check inverted: 2 failed, 25 passed in 0.44s
M4 sort_keys=False: 1 failed, 26 passed in 0.41s
M5 skip hash verification: 1 failed, 26 passed in 0.40s
M6 trust present-but-unmanifested files: 1 failed, 26 passed in 0.41s
M7 manifest only at end of loop: 1 failed, 26 passed in 0.39s
M8 extract straight to final name: 3 failed, 24 passed in 0.43s
restored: 27 passed in 0.29s
```

### Checkpoint after fixes (Python 3.12.10, Vishnu's venv)
In Git Bash:
```
== python --version
Python 3.12.10
== pytest -q
27 passed in 0.28s
== ruff check .
All checks passed!
== ruff format --check .
25 files already formatted
== CI marker: pytest -m "not data and not nli and not llm" -q
27 passed in 0.24s
```
In PowerShell (`.venv\Scripts\Activate.ps1`):
```
Python 3.12.10
27 passed in 0.26s
All checks passed!
25 files already formatted
```

### Colab paste-back, updated (replaces step 6 of "Colab instructions")
Paste back:
- the output of the clone cell (`cloned; private-repo token used: True/False`);
- `git log -1` and `git remote get-url origin` (it must be token-free);
- the **before** and **after** `pip list` cells, plus any `pip's dependency resolver ... incompatible` lines;
- the secrets cell (present/MISSING only);
- the Python version and `ram_total_bytes`;
- the full pytest output.

For a private repo, add `GITHUB_TOKEN` (fine-grained, read-only, this repo only) in Colab Secrets. A public repo needs nothing.

### Still pending (unchanged)
- Kaggle rules clause and token, then the two download runs with `MANIFEST.json`.
- A valid Groq key, a Gemini key, the console limits, `days_p` and DEC-15.
- GitHub remote and CI.
- The Colab run.
- The annotator.
- The `six` approval.
- The uv leftover decision.

## Round 2 fixes
Review: `docs/reviews/step-00-round-2.md`. Date: 2026-12-03. Everything below ran in Vishnu's **Python 3.12.10** `.venv`. I made all edits with the Edit tool (no shell heredocs), then checked escapes, as recorded in the table.

| finding | fix | evidence |
|---|---|---|
| **R2-01** [MAJOR]: the per-fetch `write_manifest` re-hashed every CSV on disk, so a drifted `b.csv` was re-recorded with its bad hash while `a.csv` was being fetched. The next run then said "sha256 verified". | Reviewer's option 1, in `verireason/data/download.py`:<br>• `write_manifest(raw_dir, name)` now **upserts one entry**: it hashes only the file just fetched and copies every other entry unchanged. It never lists the folder.<br>• CSVs that the run did not fetch or verify (strays) never enter the manifest.<br>• The trailing `write_manifest` after the loop is **removed**.<br>Point 4 of the review: kept `.part` in `discard_untrusted` and added the test instead (`test_present_file_without_manifest_entry_is_refetched` now plants and checks a stale `.part`). A stale `.part` of the 690 MB file would otherwise sit on Drive forever. | New tests:<br>• `test_drifted_file_is_not_reblessed_when_another_file_is_fetched`: a missing, b drifted. Run 2 raises "Checksum mismatch for b.csv", and the manifest keeps b's original hash. Run 3 **raises again**.<br>• `test_stray_csv_is_never_recorded`.<br>The reviewer's two surviving mutations now fail: M9 (`.part` not discarded) → 1 failed; M11, recast as "manifest rebuilt from the folder glob" because the final call no longer exists → 2 failed (table below). |
| **R2-02** [MINOR]: `result.args` in the clone cell kept the token URL | `del token, clone_url, result`, with a comment saying why. | Regenerated notebook, last two lines of the clone cell: `['# result.args holds the token URL too, so it goes as well.', 'del token, clone_url, result']`. `nbformat.validate` → `cells 12 outputs 0`. |
| **R2-03** [MINOR]: stale report lines | Updated:<br>• line 4: round 0 was on 3.13.3, and 3.12.10 is used since round 1;<br>• the "What was built" rows for `download.py` (new signature, `discard_untrusted`), `test_download.py` (18 tests) and the notebook (12 cells);<br>• the `write_manifest` row in "Key implementation choices";<br>• the Tests row in "Results".<br>The round-0 command transcripts are left as they were, because they are historical records. | `pytest --collect-only -q tests/test_download.py` → `18 tests collected in 0.05s`. My first draft said 20; I corrected it to the measured 18. |
| **R2-04** [SUGGESTION]: pin line endings | **Accepted.** New `.gitattributes`: `* text=auto eol=lf`. No renormalize and no commit were run. | `git check-attr eol text -- README.md verireason/config.py` → `eol: lf`, `text: auto` for both. |

**Escape and line-ending check after editing** (the same check as round 1):
```
verireason/data/download.py CR bytes: 0 multi-line non-docstring literals at: [92]
tests/test_download.py CR bytes: 0 multi-line non-docstring literals at: []
33:    (raw_dir / name).write_bytes(f"col\n{name}\n".encode())
86:    (raw_dir / "a.csv").write_text("col\n", encoding="utf-8")  # truncated leftover
88:    (raw_dir / "a.csv.part").write_bytes(b"col\n")  # leftover from a cut extraction
notebook clone cell: '    raise RuntimeError("git clone failed:\\n" + message)'   (escape kept)
```
`download.py:92` is the intentional implicit concatenation in the auth message. It is the same hit the reviewer reported at old line 99.

**Mutation experiments.** Each mutation is applied to the file, `pytest -q` runs, and the original bytes are restored. M1 is gone, because the timestamp-keeping code no longer exists: an entry is either untouched or freshly written. The sentinel test still checks that a verified file's entry is not rewritten.
```
M9 discard_untrusted leaves .part: 1 failed, 28 passed in 0.41s
M11 manifest rebuilt from folder glob (old behaviour): 2 failed, 27 passed in 0.43s
M15 other entries dropped on write: 2 failed, 27 passed in 0.40s
M2 returncode check inverted: 3 failed, 26 passed in 0.43s
M3 post-fetch exists check inverted: 2 failed, 27 passed in 0.41s
M4 sort_keys=False: 1 failed, 28 passed in 0.41s
M5 skip hash verification: 2 failed, 27 passed in 0.40s
M6 trust present-but-unmanifested files: 1 failed, 28 passed in 0.40s
M7 no manifest write after a fetch: 7 failed, 22 passed in 0.38s
M8 extract straight to final name: 3 failed, 26 passed in 0.41s
restored: 29 passed in 0.27s
```

**Checkpoint after round 2.** In Git Bash, Vishnu's venv:
```
== python --version
Python 3.12.10
== pytest -q
29 passed in 0.36s
== ruff check .
All checks passed!
== ruff format --check .
25 files already formatted
```
In PowerShell (`.venv\Scripts\Activate.ps1`):
```
Python 3.12.10
29 passed in 0.29s
All checks passed!
25 files already formatted
```

**Note for P3 (Kaggle download).** The reviewer asked that the two real download runs happen only after R2-01 is fixed. R2-01 is now fixed, so they can go ahead.

## Task 0.5 real checks (2026-12-07, orchestrator, Vishnu's keys from .env)

These calls used `scripts/check_llm_limits.py`, with the stale Windows env var unset (`env -u`). No key was printed.

**Groq**
- `llama-3.3-70b-versatile`: 404, model does not exist. It has been retired. The available models include `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`.
- `openai/gpt-oss-120b`: 200, json_schema ACCEPTED, latency 844 ms, 173 tokens in / 77 out. Headers: `x-ratelimit-limit-requests` 1000 (per day), `x-ratelimit-limit-tokens` 8000 (per minute). Tokens per day is not in the headers; Vishnu needs to read it from the console.

**Gemini**
- `gemini-3.5-flash`: 200, json_schema ACCEPTED, latency 2,951 ms.
- `gemini-3.8-flash`: 200, but latency 306,893 ms.
- Gemini returns no rate-limit headers, so its RPD, RPM and TPM have to be read from the AI Studio rate-limit page.

**Pending:** Vishnu reads the console limits, the §2.1 budget gets filled in, and then DEC-15 is decided.
