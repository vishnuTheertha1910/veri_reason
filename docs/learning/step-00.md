# Lesson step 00: Setup, the foundation of the project

**Level:** beginner. You know random forest, gradient boosting and train/test split. Every other word is explained here, with an example first and the name second.

**Sources:** `docs/steps/step-00-report.md`, reviews `step-00-round-1.md`, `round-2.md`, `round-3.md`, `BUILD_PLAN.md` Step 0, and the code itself.

**Status of Step 0:** the code is **APPROVED** (review round 3). The step is **not fully done**. These are still pending, and **no number exists for them yet**:

| pending | why |
|---|---|
| Kaggle data (5 files + `MANIFEST.json`) | needs your Kaggle token and the rules accepted |
| LLM quotas (Groq, Gemini) | your Groq key returns 401; there is no Gemini key yet |
| CI (GitHub Actions) | the repo is not on GitHub yet |
| Colab run | not run yet |
| `six` dependency | waits for your OK |
| annotator | waits for a name |

Real numbers you **can** quote: **29 tests pass** on **Python 3.12.10**, ruff is clean, **xgboost 3.3.0**, a lock file of **435 lines**.

---

## 1. Why this step exists

- Every later step (model, SHAP, letters, service) needs a place to live, a way to install, and a way to test. Step 0 builds that.
- The data must be **the same bytes** every time. If a file is half-downloaded, the model trains on broken data and nobody notices.
- The project runs in two places: your Windows laptop and Google Colab. The same code and the same settings must work in both.
- Secret keys (Kaggle, Groq, Gemini) must never end up in the code or on GitHub.
- External limits (Kaggle rules, free LLM quota) can kill the plan, so we check them first.

---

## 2. The big picture: a package, not a pile of notebooks

**Analogy.** A pile of notebooks is like cooking from notes scattered on 10 pieces of paper. Each paper copies some steps from another one. When you fix a mistake on one paper, the others still have the mistake. A **package** is one cookbook. Every kitchen (Windows, Colab, the test machine) uses the same book.

| pile of notebooks | package + thin notebooks |
|---|---|
| code is copied between notebooks | code lives once, in `verireason/` |
| hard to test (cells depend on run order) | `pytest` imports a function and tests it |
| `git diff` of a notebook is unreadable JSON | `git diff` of a `.py` file is clean |
| Colab and Windows drift apart | both run `pip install -e .` on the same code |

A **thin notebook** holds no logic. It only calls the package. Our `notebooks/00_colab_setup.ipynb` has 12 cells: mount Drive, clone, install, load secrets, print Python version and RAM, run pytest, and an optional download.

### The repo tree

```
veri_reason/
├── verireason/            the package (all real code)
│   ├── __init__.py        __version__ = "0.1.0"
│   ├── config.py          reads configs/default.yaml
│   ├── data/download.py   downloads Kaggle files + writes MANIFEST.json
│   └── model/, reasons/, writer/, verifier/, service/, eval/   empty for now
├── configs/default.yaml   every number and setting
├── tests/                 29 tests (download 18, config 9, smoke 2)
├── notebooks/             thin Colab notebook
├── scripts/check_llm_limits.py   one real call to an LLM, to read its limits
├── .github/workflows/ci.yml      the CI recipe
├── pyproject.toml         what the package is and what it needs
├── requirements-lock.txt  exact versions of every package
├── .env.example           names of secrets, all values empty
├── .gitignore             files git must never save
└── .gitattributes         store text files with LF line endings
```

---

## 3. Installing: pyproject.toml, virtual environment, editable install, lock file

### Virtual environment (`.venv`)
**Analogy:** a separate toolbox for one project. Packages you install for VeriReason go into `D:\veri_reason\.venv`, not into your main Python. Another project can use other versions without a fight.
You "open" the toolbox with `.venv\Scripts\Activate.ps1`.

### `pyproject.toml`
**Analogy:** the label on a box: name, version, which Python, and what is needed inside. Ours says:
- `name = "verireason"`, `version = "0.1.0"`;
- `requires-python = ">=3.12,<3.13"`: only Python 3.12 (decision DEC-01: Colab uses 3.12, and xgboost 3.3 needs at least 3.12). This was **proven**: on Python 3.13 the install was refused with `requires a different Python: 3.13.3 not in '<3.13,>=3.12'`;
- **core dependencies** with a comment on each, e.g. `"xgboost>=3.3,<3.4",  # model + native TreeSHAP`;
- **extras**: optional groups you ask for in square brackets:
  - `[dev]` pytest, ruff, psutil, uv (tools for us);
  - `[kaggle]` the Kaggle downloader;
  - `[nli]` torch and MiniCheck (heavy, used only in Steps 6–7);
  - `[dashboard]` streamlit.

### Editable install: `pip install -e ".[dev]"`
- `.` means "the package in this folder". `[dev]` adds the dev extra.
- `-e` means **editable**: Python does not copy the code. It points to your folder. You change `config.py`, and the next `import` sees the change. No reinstall.
- Proof from the report: `pip list` shows `verireason 0.1.0 (D:\veri_reason)`. The folder in brackets is the editable link.

### Lock file and constraint file
`pyproject.toml` says only "at least" (`numpy>=2.0`). Today that might give numpy 2.5.5; next month a newer one. Results could change.

`requirements-lock.txt` lists the **exact** version of every package, e.g. `xgboost==3.3.0`, `numpy==2.5.5`, `pandas==3.1.2`, `kaggle==2.2.5`.

How it was made (its first two lines say so):
```
# This file was autogenerated by uv via the following command:
#    uv pip compile pyproject.toml --universal --all-extras -o requirements-lock.txt
```
- `uv` is a fast tool that works out a set of versions that fit together.
- `--universal` means "find versions that work on Windows **and** Linux (Colab, CI)".
- `--all-extras` includes every extra, so torch is in the lock even though you never installed it.

How it is used: `pip install -c requirements-lock.txt -e ".[dev,kaggle]"`.
- `-c` means **constraint**: "**if** you install this package, use this exact version". It does **not** install everything in the list.
- So the lock contains torch, but `[dev]` does not ask for torch, so torch is not installed. One lock file serves every combination of extras.
- `-r` (requirements) would install all 435 lines, including torch. That is why we use `-c`.

---

## 4. config.py: one place that reads the settings

**Rule from the brief:** every number lives in `configs/default.yaml`, never inside the code. So the code needs exactly one reader.

### `load_config(path) -> dict`
- **In:** `"configs/default.yaml"`. **Out:** a dict, e.g. `cfg["seed"] == 42`, `cfg["paths"]["data_dir"] == "data"`.
- Important lines:
  ```python
  for env_name, key in PATH_OVERRIDES.items():
      value = os.environ.get(env_name)
      if value:
          cfg["paths"][key] = value
  ```
- **Why:** on Windows the data is in `data/`. On Colab it must be on Google Drive, so it survives a disconnect. Instead of a second YAML file, Colab sets an **environment variable** (a named value the operating system gives to every program), `VERIREASON_DATA_DIR=/content/drive/MyDrive/verireason/data`, and the same YAML works.
- **Edge case:** `if value:` and not `if value is not None:`. `.env.example` has the line `VERIREASON_DATA_DIR=` with nothing after it. If you copy it to `.env`, the variable exists but is empty `""`. Without this guard the data folder would become `""`. Test: `test_empty_env_var_keeps_yaml_value`. The builder's own mutation `if value is not None:` made this test fail, so the test really guards it.
- `load_config` does **not** read `.env`. Only the entry points (`download.main`, the check script) call `load_dotenv()`. This keeps tests clean: a real `.env` on your laptop cannot change a test result.

### `config_sha256(cfg) -> str`
- **In:** the config dict. **Out:** a 64-character fingerprint (see sha256 in section 6).
- Later, every saved model will record this fingerprint, so you can prove which settings made it.
- Two choices:
  - `paths` is removed first. The same experiment on Windows and Colab has different folders but the same settings, so it should get the same fingerprint.
  - `sort_keys=True`: `{"b":1,"a":2}` and `{"a":2,"b":1}` give the same text, so the same hash.
- Tests: `test_sha256_ignores_paths_but_not_settings` (changing `data_dir` keeps the hash, changing `seed` to 7 changes it) and `test_sha256_ignores_key_order`.

### `configs/default.yaml`
All sections from ARCHITECTURE §9 (paths, data, split, xgb, policy, shap, rashomon, writer, verifier, ...). A value not decided yet is `null` with a note naming the task that will set it. The four random seeds are different on purpose: `seed: 42`, `rashomon.seed: 4201`, `inject.seed: 4202`, `human_eval.seed: 4203` (review finding R1-06: equal seeds would make two samplers pick the same positions).

---

## 5. download.py: getting the data safely

The 5 files we use: `application_train.csv`, `bureau.csv`, `previous_application.csv`, `installments_payments.csv`, `HomeCredit_columns_description.csv`. We download one file at a time (`-f <file>`), because the full competition has 10 files.

Run: `python -m verireason.data.download --config configs/default.yaml`

### Functions, in the order data flows

| function | in → out | why it exists |
|---|---|---|
| `main()` | command line → runs `download` | reads `.env` (`load_dotenv()`), loads config, prints `ERROR: ...` and exits with code 1 on a `DownloadError` |
| `download(cfg)` | config → files + manifest | the main loop (below) |
| `read_manifest(raw_dir)` | folder → `{"a.csv": {...}}` or `{}` | what we trusted last time |
| `discard_untrusted(raw_dir, name)` | deletes `name`, `name.zip`, `name.part` | a file not in the manifest may be half-written |
| `sha256_of(path)` | file → 64-character hash | reads 1 MiB at a time, so a ~690 MB file never fills RAM |
| `fetch_file(competition, name, raw_dir, rules_url)` | runs the Kaggle CLI | the only place we talk to Kaggle |
| `explain_kaggle_error(text, rules_url)` | Kaggle error text → a human instruction | "403" → accept the rules; "401" or "Authentication required" → make a token |
| `unzip_if_needed(raw_dir, name)` | `name.zip` → `name` | Kaggle may send a zip |
| `write_manifest(raw_dir, name)` | adds one entry to `MANIFEST.json` | the record of trusted bytes |

### What `download(cfg)` does
1. Read the old manifest.
2. For each of the 5 files **not** in the manifest: delete it and its `.zip`/`.part` leftovers (`discard_untrusted`).
3. For each of the 5 files:
   - **present** (so it is in the manifest): hash it. Same hash → `skip   a.csv (present, sha256 verified)`. Different hash → stop with `Checksum mismatch`.
   - **missing**: `fetch_file`, then `write_manifest(raw_dir, name)` for **that one file**.

A manifest entry looks like this (real values from `test_manifest_lists_bytes_and_sha256`):
```json
{"file": "a.csv", "bytes": 8,
 "sha256": "81bf9fa83c6f7f151bd491a98cd7d933de3965289e3ebd77c6c425f7eaa16392",
 "downloaded_at": "..."}
```

### `fetch_file`: running another program (subprocess)
**subprocess** = Python starts another program, like you typing a command in PowerShell, and reads what it printed and its **exit code** (0 = success, anything else = failure).
```python
command = [sys.executable, "-m", "kaggle", "competitions", "download",
           "-c", competition, "-f", name, "-p", str(raw_dir)]
result = subprocess.run(command, capture_output=True, text=True)
if result.returncode != 0:
    raise DownloadError(explain_kaggle_error(result.stdout + result.stderr, rules_url))
```
- `sys.executable -m kaggle` = "run Kaggle with **this same** Python". **Found in a real run:** the first version looked for a `kaggle` command on PATH and printed "Kaggle CLI not found", although it was installed, because the venv was not activated. `python -m kaggle` always uses the right environment.
- After success, it unzips and then checks the file really exists. If Kaggle said "OK" but no file arrived → `DownloadError("... is not in ...")`.

---

## 6. The story: how a broken download is caught

### sha256 = a fingerprint of a file
sha256 reads every byte of a file and produces 64 characters. Same bytes → same 64 characters, always. Change **one** byte → a completely different result. The teacher ran this:

| content | sha256 (first 16 characters) |
|---|---|
| `x,y\n1,2\n` | `81bf9fa83c6f7f15...` |
| `x,y\n1,3\n` (one digit changed) | `50a4639650373f77...` |

So if we save the fingerprint right after a good download, we can check later: "are these still exactly the bytes we downloaded?" The file that stores the fingerprints is the **manifest** (`data/raw/MANIFEST.json`).

The trap: **a manifest only helps if it records only good bytes.** If it records a fingerprint of a broken file, it will "prove" the broken file is fine, forever. Two review rounds found two ways this could happen.

### Round 1 bug (R1-01): the Colab disconnect
Scenario:
1. Colab is unzipping `installments_payments.csv` (about 690 MB; this size is community-reported, we have not downloaded it yet) to Google Drive.
2. Colab disconnects halfway. A **half file** now sits under the final name.
3. The old code wrote the manifest only once, at the very end. So the half file is "present, but not in the manifest".
4. You re-run. The old code said "present, not in manifest yet" → **skip**. Then at the end it recorded the **half file's** hash.
5. Every future run says "sha256 verified". Step 1 trains on a cut-off file. pandas can still read it; the last row just gets empty values. Nobody notices.

Fix (three parts):
- **Write to a temporary name, then rename.** `unzip_if_needed` writes to `installments_payments.csv.part` and at the end calls `os.replace(part, final)`. **Analogy:** a cook prepares the plate in the kitchen and only puts it on the table when it is finished. A rename on the same disk is **atomic**: it happens all at once or not at all, so the final name is never half-written.
- **Do not trust what the manifest does not know.** `discard_untrusted` deletes such a file (and its `.zip`/`.part`) and it is downloaded again.
- **Write the manifest after each file**, not at the end. So "in the manifest" means "this download finished".

Tests: `test_present_file_without_manifest_entry_is_refetched`, `test_interrupted_unzip_leaves_no_final_file`, `test_manifest_written_after_each_fetch`, `test_bad_zip_raises_download_error`.

### Round 2 bug (R2-01): b.csv's bad hash got recorded
The round-1 fix created a new hole. At that time, `write_manifest` re-hashed **every** CSV in the folder each time it ran.

Scenario, with two files:
1. Run 1: `a.csv` and `b.csv` download fine and are recorded.
2. Then `a.csv` is deleted, and `b.csv` changes (for example, opened and saved in Excel).
3. Run 2: `a.csv` is missing → fetch it → `write_manifest` re-hashes **all** CSVs, so it records **b's changed hash**. Then the loop reaches `b.csv` and raises "Checksum mismatch". It looks safe…
4. Run 3 (the natural reaction to an error is to run again): the manifest now holds b's **bad** hash, so it prints `skip b.csv (present, sha256 verified)`. **The broken file is accepted.**

The reviewer reproduced it with the real code: `run3: NO ERROR -> corrupt b.csv accepted as verified`.

Fix: `write_manifest(raw_dir, name)` now **updates one entry only**: it hashes the file just downloaded and copies every other entry unchanged. It never lists the folder.
```python
entries = read_manifest(raw_dir)
path = raw_dir / name
entries[name] = {"file": name, "bytes": path.stat().st_size,
                 "sha256": sha256_of(path), "downloaded_at": ...}
```
The test that proves it, `test_drifted_file_is_not_reblessed_when_another_file_is_fetched`:
- runs once, saves b's good hash;
- deletes `a.csv`, writes `b"opened and saved in Excel\n"` into `b.csv`;
- run 2 must raise "Checksum mismatch for b.csv", **and** the manifest must still hold b's good hash;
- run 3 must raise **again**.

Round 3 reviewer, same reproduction after the fix: `manifest b sha changed to corrupt hash: False` and `run3: DownloadError: Checksum mismatch for b.csv`. Verdict: APPROVED.

How to recover from a real mismatch: delete that file and re-run. A file listed in the manifest but missing is downloaded again and its entry is overwritten.

---

## 7. Tests, and how we test the tests

### A test
A small function that runs your code on a tiny example and checks the answer with `assert`. `pytest` finds every `test_*` function in `tests/` and runs it. 29 of them run in about 0.3 seconds, with no internet.

Two pytest tools you will see everywhere in our tests:
- **fixture** = a helper pytest prepares and hands to a test by its name. `tmp_path` is a fresh empty folder for each test, so tests never touch your real `data/`. Our `default_config_path` (in `tests/conftest.py`) gives the path to the real YAML.
- **monkeypatch** = swap something for the length of one test, then put it back automatically. Examples:
  - `monkeypatch.setenv("VERIREASON_DATA_DIR", "")` sets an env var only for this test;
  - `monkeypatch.setattr(dl, "fetch_file", fake_fetch)` replaces the real Kaggle download with a fake that writes a tiny CSV. No network, no key needed;
  - `monkeypatch.setattr(dl.subprocess, "run", fake_run)` fakes the Kaggle program itself, to test `fetch_file`.

### A mutation test
A test passing proves little if it would **also pass when the code is wrong**. So the reviewer **breaks the code on purpose** (a "mutation"), in a copy, and runs the tests:
- tests fail → good, the mutation is "caught";
- tests still pass → the mutation "survived" → a test is missing.

Real example, review round 1 (18 tests at that time):

| mutation | result |
|---|---|
| M1 the old "keep the timestamp" check inverted | 18 passed, **survived** |
| M2 `returncode != 0` → `== 0` in `fetch_file` | 18 passed, **survived** |
| M3 "file exists after download" check inverted | 18 passed, **survived** |
| M4 `sort_keys=True` → `False` in `config_sha256` | 18 passed, **survived** |
| M5 skip the hash check | 1 failed, caught |

**4 of 5 survived.** Why M2 survived: every download test replaced `fetch_file` with a fake, so the real `fetch_file` was never tested. Even "Kaggle failed = success" went unnoticed.

The fix added tests that fake `subprocess.run` (not `fetch_file`), e.g. `test_fetch_file_raises_on_nonzero_exit` and `test_fetch_file_builds_command_and_unzips`, plus `test_sha256_ignores_key_order`. After the fix: M2 → 3 failed, M3 → 2 failed, M4 → 1 failed. In round 3, the reviewer ran 14 mutations; 13 were caught. The one that "survived" (M19) changes nothing real, because `fetch_file` already raises if the file is missing.

### ruff
A spell-checker and tidy-up tool for Python. `ruff check .` finds likely bugs and unused imports. `ruff format --check .` checks that the layout is standard. Current result: `All checks passed!` and `25 files already formatted`.

---

## 8. CI: a robot that runs the tests on every push

**CI (Continuous Integration):** every time you push code to GitHub, a fresh computer installs the project from zero and runs the checks. **GitHub Actions** is GitHub's free service that does it. The recipe is `.github/workflows/ci.yml`.

Why: "it works on my laptop" is not proof. A clean machine catches a forgotten dependency or a file that exists only on your disk.

Our recipe, on Ubuntu with Python 3.12:
1. install: `pip install -c requirements-lock.txt -e ".[dev]"`;
2. lint: `ruff check .` and `ruff format --check .`;
3. test: `pytest -m "not data and not nli and not llm"`. The **markers** skip tests that need the Kaggle files, the heavy NLI model, or a paid LLM call. CI has none of those.

`permissions: contents: read` means the robot can read the code but cannot change anything.
**Status: CI has never run.** There is no GitHub remote yet.

---

## 9. Secrets

**Rule:** keys live only in environment variables or in `.env`. Never in code, never in a notebook cell, never in git.

- `.env` is a text file of `NAME=value` lines on your laptop. `.gitignore` lists `.env`, so git never saves it.
- `.env.example` is committed. It has the **names** only, with empty values, so a teammate knows what to fill in.
- `load_dotenv()` copies `.env` into the environment when a script starts.
- **On Colab:** the **Secrets panel** (key icon) stores keys outside the notebook. Cell 7 reads them with `userdata.get(name)` into env vars and prints only `set` or `MISSING`, never the value.
- The LLM check script also replaces the key with `***` in any error text before printing it.

### Why a Windows env var beats `.env` (your Groq key)
`load_dotenv()` by default does **not** overwrite a variable that already exists. The real run showed:
```
response_format=json_schema: REJECTED status=401 Error code: 401 - Invalid API Key
```
`GROQ_API_KEY` was set in **Windows itself** (user or system settings), not in `.env`, and that key is invalid. If you now put a new, correct key in `.env`, Python still sees the **old Windows value**, because it was there first. So: update or delete the Windows variable, then put the new key in `.env`. And never paste a key into chat.

---

## 10. Small files you should still be able to explain

- **`scripts/check_llm_limits.py`:** makes **one** real call to Groq or Gemini and prints latency, tokens, and the `x-ratelimit-*` headers (how many calls per minute/day you may make). It tries `json_schema` first. It does **not** retry on 401 (bad key) or 429 (too many calls), because the retry would fail too and waste quota. That was fixed after a real run where a 401 caused a useless second call.
- **`.gitignore`:** data, artefacts, `.env`, `.venv`, model files (`*.ubj`, `*.npy`). Data is big, and the Kaggle licence does not let us republish it.
- **`.gitattributes`:** `* text=auto eol=lf`. Windows tools write line endings as CRLF; Linux uses LF. This line makes git store all text files with LF, so diffs do not show fake changes on every line.
- **`notebooks/00_colab_setup.ipynb`:** for a private repo, it reads `GITHUB_TOKEN` from Colab Secrets, clones without printing the URL, then removes the token from `.git/config` and deletes the variables (including `result`, whose `args` still held the token URL; review R2-02).

---

## 11. Decisions in this step, one line each

| decision | choice | why |
|---|---|---|
| Python version (DEC-01) | 3.12 only | Colab uses 3.12; xgboost 3.3 needs ≥ 3.12 |
| `six` in `[kaggle]` | added, **waits for your OK** | kaggle 2.2.5 imports `six` but does not list it; `kaggle --version` crashed without it. Reviewer recommends approving |
| lock file tool | `uv pip compile --universal` | `pip freeze` only lists what is installed on **this** Windows laptop; uv finds versions for Windows **and** Linux, for every extra |
| install style | `-c` lock (constraint) | pins versions without installing every package in the lock |
| how to call Kaggle | `python -m kaggle` via subprocess | a real run showed the PATH lookup fails when the venv is not activated |
| manifest writing | update one entry per finished download | rebuilding from the folder re-blessed a changed file (R2-01) |
| untrusted file | delete and re-download | a file the manifest does not know may be half-written (R1-01) |
| `.env` reading | only in entry points | tests stay independent of your real `.env` |
| empty env var | ignored | an empty line copied from `.env.example` must not wipe the data path |
| config fingerprint | ignores `paths`, sorts keys | same settings on Windows and Colab = same fingerprint |
| seeds | 42 / 4201 / 4202 / 4203 | independent random streams (R1-06) |
| public vs private repo | **open, your choice** | reviewer recommends public (nothing secret is committed); the notebook is safe either way |
| ruff skips `docs/` | yes | ruff tried to reformat code examples inside the frozen design docs |

---

## 12. Interview answers

**"Why a package and not notebooks?"**
"All logic lives once in a Python package, and notebooks only call it. That lets me unit-test every function. VeriReason has 29 tests that run in under a second without internet. The same code installs on Windows, Colab and CI with one command and one lock file, so the three cannot drift apart."

**"How do you know your data is not corrupted?"**
"Each raw file gets a sha256 fingerprint in a manifest, written only right after that file's download finishes. Extraction goes to a `.part` file with an atomic rename, so a disconnect never leaves a half file under the real name. A file the manifest does not know is deleted and downloaded again. Every re-run re-hashes the files and stops on any mismatch. A reviewer found a case where a changed file could get re-recorded; I fixed it so the manifest only updates the file just downloaded, and a regression test proves the run fails again on every retry. Honest limit: the real Kaggle download has not run yet, so the manifest itself does not exist yet."

**"What is a mutation test?"**
"I break the code on purpose and check that a test fails. In round 1, 4 of 5 mutations survived because every test faked the whole download function. We added tests that fake only the subprocess call, and those mutations are now caught."

**Resume line:** Built a tested Python 3.12 package skeleton (29 unit tests, ruff-clean, CI recipe, exact lock file) with a sha256-verified, crash-safe data downloader, hardened through 3 code-review rounds and mutation testing.

---

## Check yourself

Answer each in 1–2 lines, in your own words.

1. **Why** does `download()` delete a file that is on disk but not in `MANIFEST.json`, instead of just hashing it and recording it?
2. **What happens if** your Windows settings still have the old `GROQ_API_KEY`, and you put the new, correct key in `.env`?
3. **Point to the code:** which function writes the manifest, and how many files does it hash each time it is called?

### Your turn (about 10 minutes, PowerShell)

Goal: break one line on purpose, **predict** what fails, see it fail, and restore the file exactly. Your Step 0 files are **not committed to git yet**, so `git checkout` cannot restore them. We make a backup copy first and use sha256 (`Get-FileHash`) to prove the restore is exact.

```powershell
cd D:\veri_reason
.venv\Scripts\Activate.ps1
pytest tests\test_download.py -q                 # expect: 18 passed

# 1. Backup, and the fingerprint of the original
Copy-Item verireason\data\download.py $env:TEMP\download.py.bak
Get-FileHash verireason\data\download.py         # write down the first 8 characters of Hash

# 2. Break it
notepad verireason\data\download.py
```
In Notepad, find line 193:
```python
            if actual != previous[name]["sha256"]:
```
Replace it with this (keep the 12 spaces at the start), then save:
```python
            if False:
```
**Before running, write down your prediction:** how many tests will fail, and what are their names? (Hint: which tests change a file after it was downloaded?)

```powershell
# 3. Run
pytest tests\test_download.py -q

# 4. Restore and prove it is exact
Copy-Item $env:TEMP\download.py.bak verireason\data\download.py -Force
Get-FileHash verireason\data\download.py         # must match step 1
pytest -q                                        # expect: 29 passed
```

Send back: your prediction, the pytest result line from step 3, and whether the two hashes matched.

---

<details>
<summary>Open only after answering</summary>

**Q1.** A file the manifest does not know may be half-written, for example from a Colab disconnect during unzip. If we hashed and recorded it, the manifest would "prove" a broken file is good, and every later run would say "verified". Deleting it forces a clean download.

**Q2.** Python still uses the old, invalid Windows key, and Groq answers 401. `load_dotenv()` does not overwrite a variable that already exists. Fix: update or delete the Windows variable.

**Q3.** `write_manifest(raw_dir, name)` in `verireason/data/download.py`. It hashes **one** file, the one just downloaded, and copies every other entry unchanged. It is called once, right after `fetch_file` succeeds.

**Your turn: expected result.** The teacher ran the same change on a scratch copy:
```
FAILED tests/test_download.py::test_drifted_file_is_not_reblessed_when_another_file_is_fetched
FAILED tests/test_download.py::test_rerun_detects_changed_file - Failed: DID ...
2 failed, 16 passed
```
Why these two: both change a file after it was downloaded and expect `Checksum mismatch`. With `if False:` the hash is computed but never compared, so the run says "verified" and no error is raised. pytest reports `DID NOT RAISE`. The other 16 tests never change a downloaded file, so they still pass. This is the reviewer's mutation M5. After the restore, the two `Get-FileHash` values must be identical. That is the same fingerprint idea the manifest uses.

</details>
