# Review: step 00, round 1
Verdict: CHANGES_REQUIRED
Summary: The skeleton, config, lock, CI and LLM-check script are sound, and no secret is printed, logged or committed. Three MAJOR findings remain. (1) The downloader trusts a file that is present but not in the manifest, so it can permanently bless a truncated CSV. (2) The Kaggle CLI boundary (`fetch_file`) has no test, and 4 of the 5 mutations I tried stayed green. (3) The Colab instructions for a private repo would put a GitHub token into a committed or saved notebook. The items blocked on Vishnu are listed separately and do not count against this verdict.

## Scope of this verdict
I judged: (a) the code, tests and configs that exist; (b) whether the instructions for Vishnu's pending runs are correct and sufficient.

**Pending Vishnu (not failures of this step):**

| # | item | acceptance criterion it closes |
|---|---|---|
| P1 | Install Python 3.12, recreate `.venv`, then run `pip install -c requirements-lock.txt -e ".[dev,kaggle]"`, `pytest -q` and ruff | 0.1: "succeeds on Python 3.12"; Done-when: Windows |
| P2 | Accept the Kaggle rules and paste the data-use/redistribution clause | 0.3 verification; DATA_PLAN §1.3 |
| P3 | Kaggle token, then 2 download runs (fetch, then skip-and-verify) and `MANIFEST.json` | 0.3 both criteria |
| P4 | A valid Groq key, a Gemini key, console limits, one successful call per provider, `days_p`, DEC-15 | 0.5 all criteria |
| P5 | GitHub remote and a green Actions run | 0.4 "CI is green" |
| P6 | Colab run of `00_colab_setup.ipynb` (Python version, RAM, pytest) | 0.4 Colab criteria |
| P7 | Name the annotator | 0.5 |
| P8 | Approve or reject `six` in `[kaggle]` (my assessment is below) | dependency rule |

**On `six` (P8):** it is justified. I confirmed it myself: `importlib.metadata.requires('kaggle')` for kaggle 2.2.5 lists no `six`, and `kaggle/models/upload_file.py:22` has `import six` and uses `six.iteritems` at line 130. The builder's `kaggle --version` crash shows that this module loads at CLI start-up, so every download needs `six`. It is a small pure-Python package confined to the optional `[kaggle]` extra, and it is never in the service image. Pinning an older kaggle instead would lose the access-token auth that the docs now describe. **Recommendation: approve.** Add "remove when kaggle declares six" to the pyproject comment.

**On `.gitignore`:** I checked it with `git check-ignore -v --no-index`, and it behaves as intended. See "Commands run".
- `tests/fixtures/tiny.parquet` is **not** ignored: the negation on line 36 wins.
- `tests/fixtures/sub/tiny.parquet`, `results/a.parquet` and `data/human_eval/x.parquet` **are** ignored by `*.parquet`. That matches DATA_PLAN §6, and human-eval files are CSV.
- `data/human_eval/labels.csv` is not ignored.
- `data/raw/*`, `data/foo.csv`, `artifacts/*`, `.env`, `.env.local`, `.ipynb_checkpoints/` and `*.egg-info/` are ignored.
- `.env.example` is not ignored.

There is no finding here. Lines 17–19 (`data/raw/`, `data/interim/`, `data/processed/`) are redundant with `data/*`, but they are harmless.

**Secret scan:** I grepped the repo outside `.venv`/`.git` for Groq (`gsk_`), Google (`AIza`) and Kaggle-style key patterns, with zero hits. No `.env` file exists. The notebook has 0 outputs.

## Findings

### R1-01 [MAJOR] The downloader trusts "present but not in manifest" files, so an interrupted run leaves a truncated CSV that a re-run blesses with a hash
Where: `verireason/data/download.py`. See `download()`: the `else: print("skip ... (present, not in manifest yet)")` branch. Also `unzip_if_needed()` (`zf.extract(name, raw_dir)`), and the single `write_manifest` call at the end of `download()`.

Problem:
- The manifest is written only once, after the whole loop, so a file whose fetch finished has no manifest entry until every file is done. In the next run, "present but not in manifest" therefore covers two cases that the code cannot tell apart:
  - a fully downloaded file from an earlier run that failed on a later file;
  - a partial file.
- The code treats both as good: it skips the file without any check, and `write_manifest` then records its sha256 as the reference. From then on, the "verified" path protects the corrupt bytes.
- There are concrete ways to get a partial file:
  - `zf.extract` writes straight to the final `<name>` path. If it is interrupted (Ctrl-C, or a Colab disconnect while writing the ~690 MB `installments_payments.csv` to Drive), a partial CSV and the `.zip` are both left behind.
  - If Kaggle serves the CSV unzipped, the kaggle 2.2.5 CLI writes it directly to `outfile`. I read `download_file` in `.venv/Lib/site-packages/kaggle/api/kaggle_api_extended.py` around line 6355: it opens the file in `"ab"`/`"wb"` mode with no temp file.
  - The kaggle CLI's own protection (`download_needed` compares local and remote size, around line 9104) is never reached, because `fetch_file` is not called for a present file.
- A truncated CSV can still parse in pandas: the last row is short and gets NaNs. Step 1 would then silently train on it, and DATA_PLAN §1.1 "re-measures" would report the wrong row count as truth.
- A truncated `.zip` raises an unwrapped `zipfile.BadZipFile` traceback, not a `DownloadError` with an instruction.

Fix (smallest change that closes the hole):
1. In `download()`, call `write_manifest(raw_dir)` (or append one entry) right after each successful `fetch_file`. "In manifest" then means "a fetch completed".
2. Treat "present but not in manifest" as untrusted: delete the file and fetch it again. As a cheaper variant, still call `fetch_file`, because the kaggle CLI skips a complete file by size and date.
3. In `unzip_if_needed`, extract to `<name>.part` and then `os.replace` it onto `<name>`. Wrap `zipfile.BadZipFile` in `DownloadError("... delete <zip> and re-run")`.
4. Add the test `test_present_file_without_manifest_entry_is_refetched`, which fakes a partial file and asserts that `fetch_file` is called and that the final manifest hash equals the hash of the full content. Add `test_bad_zip_raises_download_error`.

Interview risk: "How do you know the 13.6M-row installments file you trained on is complete?" The current answer would be "the manifest says so", but the manifest only records whatever was on disk.

### R1-02 [MAJOR] The tests do not cover the Kaggle CLI boundary or two behaviours they claim to cover; 4 of 5 mutations survived
Where: `tests/test_download.py` and `tests/test_config.py`, against `verireason/data/download.py` and `verireason/config.py`.

Problem: I ran each mutation on a scratch copy, imported via `PYTHONPATH`, and confirmed the copy was the one imported. The originals were never touched.

| mutation | result | missing test |
|---|---|---|
| M1 `write_manifest`: `old["sha256"] == file_hash` → `!=` (the timestamp is never kept) | **18 passed** | `test_rerun_skips_existing_files_and_keeps_timestamp` is vacuous: both runs finish within the same second, so `downloaded_at` is equal even when the code restamps it. |
| M2 `fetch_file`: `result.returncode != 0` → `== 0` | **18 passed** | `fetch_file` has **no** test. Every download test monkeypatches it away. |
| M3 `fetch_file`: `if not (raw_dir / name).exists()` → `if (...)` | **18 passed** | Same: the post-fetch existence check is untested. |
| M4 `config_sha256`: `sort_keys=True` → `False` | **18 passed** | The report and docstring claim "YAML key order does not change the hash", but no test checks it. |
| M5 `download`: `if name in previous:` → `if False:` (skip hash verification) | 1 failed | covered |

The builder's own two mutations are real, but they were the easy ones. The step's only external boundary, the subprocess call to the Kaggle CLI with its exit code and file-landing check, is untested. Today its behaviour is shown only by one failing run, and the success path has never run anywhere.

Fix: no network is needed.
- `test_fetch_file_raises_on_nonzero_exit`: monkeypatch `dl.subprocess.run` to return `CompletedProcess(args, 1, "", "403 Forbidden")`, then assert a `DownloadError` that contains the rules URL.
- `test_fetch_file_unzips_on_success`: the fake `run` writes `<name>.zip` into `raw_dir` and returns 0. Assert that the CSV exists and the zip is gone.
- `test_fetch_file_raises_if_file_missing_after_success`.
- Assert that the command list contains `"-m", "kaggle"`, `"-f", name` and `"-p", str(raw_dir)`.
- Make the timestamp test real: set `downloaded_at` in the first manifest to a sentinel such as `"2000-01-01T00:00:00+00:00"`, re-run, and assert that the sentinel survives. Alternatively, monkeypatch `dl.datetime`.
- `test_sha256_ignores_key_order`: build `{"b": 1, "a": 2}` and `{"a": 2, "b": 1}` (each with a `paths` key), then assert that their hashes are equal.

### R1-03 [MAJOR] The Colab instructions for a private repo would put a GitHub token into the notebook source and into `.git/config`
Where: `notebooks/00_colab_setup.ipynb` cell 2 (`REPO_URL = "https://github.com/<your-github-user>/veri_reason.git"  # set this`), and the report's Colab instructions: "For a private repo, use a URL with a fine-grained read-only token from Colab Secrets, or make the repo public."

Problem:
- The notebook has no code path that reads a token from Colab Secrets. The only place the instruction can land is the literal `REPO_URL` string, as `https://<token>@github.com/...`.
- That string is then:
  - saved in the notebook. Colab autosaves to Drive, and "Save a copy in GitHub" commits it, which breaks the hard rule "never commit a secret";
  - written to `/content/veri_reason/.git/config` as the `origin` URL.
- This is the only secret in Step 0 that is not handled by the presence-only pattern used in cell 4.

Fix (pick one and say it plainly in the report):
- (a) **Recommended:** make the repo public. Nothing sensitive is committed, since `.gitignore` excludes data and artefacts and the secret scan is clean. Then no token is needed.
- (b) Add an optional cell:
  ```
  tok = userdata.get("GH_TOKEN")
  url = REPO_URL.replace("https://", f"https://x-access-token:{tok}@")
  ```
  Clone with `subprocess.run([...], check=True, capture_output=True)` so the URL is never echoed. Then run `git remote set-url origin {REPO_URL}` to scrub the token from `.git/config`. Never put a token in `REPO_URL`.

Also add one line to the report's instructions: "Do not save the notebook back to GitHub with outputs; outputs must be cleared (DATA_PLAN §6)."

### R1-04 [MINOR] The 401 hint never fires on the real Kaggle 2.2.5 error, and its test uses an invented string
Where: `explain_kaggle_error` in `download.py`, and `test_401_message_points_to_token`.

Problem: the real unauthenticated output in the report is "Authentication required to call the Kaggle API. ...". I confirmed it in `kaggle_api_extended.py:1089` (`print_auth_help`). It contains no "401", so the real run fell through to the generic "Kaggle download failed:" branch. The test passes on a made-up `"401 - Unauthorized"`, so it proves a branch that real usage does not reach. The pass-through text is still useful, so the impact is low. The `"403"` substring match is also unverified against real CLI output. It may never be checked, because Vishnu will accept the rules before downloading.

Fix:
- Also match `"Authentication required"` for the 401 branch.
- Use the real captured line as the test input.
- Add a comment that the 403 text is assumed (community-reported, ARCHITECTURE C1).

### R1-05 [MINOR] The Colab pip step will replace Colab's preinstalled scientific stack, and `-q` hides most of the evidence
Where: notebook cell 3 (`!pip install -q -c requirements-lock.txt -e ".[dev,kaggle]"`), ARCHITECTURE §9 ("constrains our packages without fighting Colab's own preinstalled stack"), and report Colab step 4.

Problem: the lock pins exact versions of numpy 2.5.5, pandas 3.1.2, scipy, scikit-learn, matplotlib, pyarrow, pydantic and others, which are exactly Colab's preinstalled packages. `-c` therefore *does* replace Colab's versions wherever they differ. The notebook still works, because pytest runs in a subprocess. The risk is that Colab-side packages (for example jax/tensorflow wheels built against an older numpy) will break, and that Vishnu cannot later reconstruct what changed. The builder did flag the possible restart, which is good.

Fix:
- Add one cell before and one after the install: `!pip list 2>/dev/null | grep -iE "^(numpy|pandas|scikit-learn|scipy|xgboost|pyarrow) "`.
- Ask Vishnu to paste both outputs, plus any `pip's dependency resolver ... incompatible` lines.
- No architecture change is needed. The §9 wording is optimistic, but the install pattern is still the right one.

### R1-06 [MINOR] All four seed streams are 42
Where: `configs/default.yaml` keys `seed`, `rashomon.seed`, `inject.seed` and `human_eval.seed`, and the report's "Notes for later steps".

Problem: ARCHITECTURE §9 asks for an explicit seed per stream. Using the same value makes the streams coupled, not independent. For example, `inject` and `human_eval` will both call `np.random.default_rng(42).choice(...)` on similarly sized pools, so they will pick the same index positions. That coupling is not intended, it is not analysed, and removing it costs nothing.

Fix: use distinct values, for example `seed: 42`, `rashomon.seed: 4201`, `inject.seed: 4202` and `human_eval.seed: 4203`. Add a comment saying they differ on purpose.

### R1-07 [SUGGESTION] CI hardening
Where: `.github/workflows/ci.yml`.
- Add `permissions: contents: read`; it is the least-privilege default for a workflow that needs no write access.
- Add `python -m pip install --upgrade pip` before the install. The lock contains a direct-URL constraint, `minicheck @ git+...`. It installed locally with pip 26.3, but the runner's bundled pip may be older. The upgrade removes that variable, and the Windows README already does it.
- Optionally add `cache: pip` to `setup-python`.

### R1-08 [SUGGESTION] `kaggle>=1.6` is looser than what the code and docs now assume
Where: the `[kaggle]` extra in `pyproject.toml`.

The report and `.env.example` document `KAGGLE_API_TOKEN`/`access_token` auth and the `six` workaround, both of which are specific to 2.x. The lock pins 2.2.5, so the risk exists only when installing without `-c`. Consider `kaggle>=2.2`.

### R1-09 [SUGGESTION] The "never prints the key" claim in `check_llm_limits.py` rests on provider error bodies
Where: `print(f"... {err.message}")` in `main()`.

Groq ("Invalid API Key") and Gemini error bodies do not echo the key today, so I found no leak. Some OpenAI-compatible providers echo a masked key fragment. If you want the claim to be enforced and not just assumed, redact it: `err.message.replace(api_key, "***")`. This is one line.

## What I checked and found no problem with
- **Plan scope:** no Step 1+ logic. The subpackages are empty docstring stubs. No later-step config values were invented: undecided values are `null` and name their owner task.
- **Config values vs ARCHITECTURE:** I spot-checked ε 0.005, the {0.002, 0.01} sensitivity grid, N 40 with a cap of 60, τ 0.8, borderline 0.06, `additivity_tol` 1e-3, `assoc_flag` 0.3, temperature 0.2, `max_tokens` 400, the `colsample` ±0.1 clip [0.4, 1.0], seed U{0..10^6}, the 75/75 human set and bench 200. All match.
- **`load_config`:** the empty-env guard is correct and tested. Keeping `load_dotenv` in the entry points only is a good choice. The report correctly warns that a stale Windows-level `GROQ_API_KEY` beats `.env`, because `load_dotenv` defaults to `override=False`.
- **`check_llm_limits.py`:** it uses `max_retries=0`, and it does not fall back on 401/429. It prints only the base URL, status, usage, response text and `x-ratelimit-*`/`retry-after` headers. The call count stays inside the §2.1 allowance.
- **`download.py`:** it hashes in chunks (1 MiB, so it is RAM-safe on Colab), and uses `sys.executable -m kaggle`, which is the right fix for PATH problems. It prints no credentials.
- **Lock:** generated per the plan, with `--universal --all-extras`. The MiniCheck commit is pinned.
- **Vishnu instructions P1–P7:** correct and sufficient, apart from R1-03 and R1-05.

## Commands run
All commands were run from `D:\veri_reason` in Git Bash, with the existing `.venv` (Python 3.13.3 stand-in).
```
.venv/Scripts/python.exe --version                         → Python 3.13.3
.venv/Scripts/python.exe -m pytest -q                      → 18 passed in 0.22s
.venv/Scripts/ruff.exe check .                             → All checks passed!
.venv/Scripts/ruff.exe format --check .                    → 25 files already formatted
.venv/Scripts/python.exe -m pytest -m "not data and not nli and not llm" -q → 18 passed in 0.19s
.venv/Scripts/python.exe -m pip --version                  → pip 26.3 (python 3.13)
python -c "...m.version('kaggle'), six in m.requires('kaggle')" → 2.2.5 []
grep -n "import six" .venv/.../kaggle/models/upload_file.py    → 22:import six
grep -rn "Authentication required" .venv/.../kaggle/api        → kaggle_api_extended.py:1089
git check-ignore -v --no-index <path>  (15 paths):
  data/raw/application_train.csv   → ignored (data/*)
  data/human_eval/labels.csv       → NOT IGNORED
  data/human_eval/x.parquet        → ignored (*.parquet)
  data/interim/a.parquet           → ignored (data/*)
  tests/fixtures/tiny.parquet      → matched by !tests/fixtures/*.parquet → NOT ignored
  tests/fixtures/sub/tiny.parquet  → ignored (*.parquet)
  results/a.parquet                → ignored (*.parquet)
  artifacts/m.ubj                  → ignored (artifacts/)
  .env / .env.local                → ignored
  .env.example                     → NOT IGNORED (!.env.example)
  notebooks/.ipynb_checkpoints/x.ipynb → ignored
  verireason.egg-info/PKG-INFO     → ignored
  data/foo.csv                     → ignored (data/*)
  results/x.npy                    → ignored (*.npy)
grep -rlE "gsk_…|AIza…|KGAT_|\"key\": \"<hex>\"" (excluding .venv, .git) → no matches
Notebook dump (json.load, 9 cells)                         → 0 outputs; secrets presence-only
Mutation experiments (scratch copy under the session scratchpad, imported via PYTHONPATH; originals untouched):
  M1 keep-timestamp inverted          → 18 passed   (survived)
  M2 returncode check inverted        → 18 passed   (survived)
  M3 post-fetch exists check inverted → 18 passed   (survived)
  M4 sort_keys=False                  → 18 passed   (survived)
  M5 skip hash verification           → 1 failed, 17 passed (caught)
  restored copy                       → 18 passed
```
