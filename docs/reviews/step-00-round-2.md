# Review: step 00, round 2
Verdict: CHANGES_REQUIRED
Summary: Eight of the nine round-1 findings are resolved, and I re-checked each one by experiment. R1-01 is only partially resolved: `write_manifest` runs in the middle of the loop and re-hashes every CSV on disk, including files that have not been verified yet. As a result, a file that has drifted is re-recorded with its corrupt hash, and the next run reports "sha256 verified". I reproduced this with the real module (see R2-01). There is one MAJOR finding, which has a small fix. Python 3.12 is now confirmed. The other external items are still pending Vishnu.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | **partially resolved** | Fixed: untrusted files are now discarded, `.part` + `os.replace` makes the write atomic, `BadZipFile` is wrapped, and the manifest is written after each fetch. **New hole introduced by the per-fetch `write_manifest`:** see R2-01. |
| R1-02 | resolved | I re-ran M1–M5 myself: **all five now fail**. The `fetch_file` tests fake `subprocess.run` and assert the exact argv. The sentinel timestamp makes M1 detectable. The key-order test exists. |
| R1-03 | resolved | The token is read from `userdata`, the clone runs with `capture_output`, stderr is redacted, `remote set-url` scrubs `.git/config`, and cell 3 prints `get-url` for proof. The intro says "never type a token into a cell" and to clear outputs. One small residue is R2-02. |
| R1-04 | resolved | The code matches `"Authentication required"`, which is the real kaggle 2.2.5 text (`kaggle_api_extended.py:1089`), and the test uses that line. The 403 assumption is documented in the docstring. |
| R1-05 | resolved | The notebook now has `pip list` cells before and after the install (cells 4 and 6), and the paste-back instructions are updated. |
| R1-06 | resolved | The seeds are 42/4201/4202/4203, with a comment, and `test_seed_streams_are_distinct` checks them. |
| R1-07 | resolved | CI now has `permissions: contents: read`, a pip upgrade and `cache: pip`. Per the setup-python v5 README, the default cache key file includes `pyproject.toml`, which is present. |
| R1-08 | resolved | The extra is now `kaggle>=2.2`, and the `six` comment has a removal condition. I re-resolved the lock myself and the pins reproduce exactly (see Commands). |
| R1-09 | resolved | `err.message.replace(api_key, "***")` runs before printing. |

## Pending Vishnu (not failures)
| # | item | change since round 1 |
|---|---|---|
| P1 | Python 3.12 venv on Windows | **Done locally:** `.venv` is Python 3.12.10. I confirmed it: 27 passed and ruff is clean. The Colab and CI legs are still open. |
| P2 | Kaggle rules clause | open |
| P3 | Kaggle token, then 2 download runs and `MANIFEST.json` | open. **Run this after R2-01 is fixed**, so that the manifest those runs create is trustworthy. |
| P4 | Groq and Gemini keys, console limits, `days_p`, DEC-15 | open |
| P5 | GitHub remote, green CI | open |
| P6 | Colab notebook run | open |
| P7 | Annotator | open |
| P8 | `six` approval | open. My recommendation is still to approve. |

## Findings

### R2-01 [MAJOR] The per-fetch `write_manifest` re-records hashes of files not yet verified, so a corrupt file is accepted on the next run
Where: `verireason/data/download.py`, in `download()`: the `write_manifest(raw_dir)` call inside the fetch loop and the final call. Also `write_manifest()`, which globs and re-hashes **every** `*.csv` in `raw_dir`.

Problem:
- The checksum check for a manifest-listed file happens only when the loop reaches that file. But the `write_manifest` triggered by fetching an *earlier* file has already re-hashed every CSV present and overwritten the stored hashes.
- Scenario: `a.csv` is missing (deleted, or a failed earlier fetch) and `b.csv` has drifted (for example, opened and saved in Excel, or hit by a Drive sync conflict).
  - Run 2 fetches `a`, then `write_manifest` stores b's **corrupt** hash, then raises "Checksum mismatch for b.csv".
  - Run 3 is the natural reaction to an error, and it prints "skip b.csv (present, sha256 verified)" with no error.
- This is the same guarantee R1-01 was about ("the manifest must only record verified or freshly fetched bytes"), broken by a different path.

Reproduced with the unmodified module. The script lives in the scratchpad; only `fetch_file` is faked:
```
run2: DownloadError: Checksum mismatch for b.csv: manifest has 4ccc6ba671dd3010db
manifest b sha changed to corrupt hash: True
skip   a.csv (present, sha256 verified)
skip   b.csv (present, sha256 verified)
run3: NO ERROR -> corrupt b.csv accepted as verified
```

Secondary effects of the same design:
- **(i) Cost.** Each mid-loop call re-hashes every CSV. On a first download in config order (≈159, 163, 387, 690 MB and a small file) that is ≈ 4.0 GB hashed inside the loop plus ≈ 1.4 GB in the final call, instead of 1.4 GB, and on the Drive FUSE mount. This is arithmetic from DATA_PLAN §1.1 sizes, not a measurement.
- **(ii) Stray files.** Any stray CSV in `raw_dir` that is not in `cfg["data"]["files"]` is recorded without a check.
- **(iii) Untested call.** My mutation **M11** (delete the final `write_manifest`) stays green, so that call has no tested purpose.

Fix (simpler than now, and it closes all four points):
1. Replace "rewrite from a glob" with "upsert one entry". For example, `record(raw_dir, name, entries)` hashes only the file just fetched and writes the manifest. Entries for other files are copied unchanged from the previous manifest and are never re-hashed by the writer.
2. Alternatively, keep `write_manifest` but run a **verify pass over all manifest-listed present files before the first fetch**. That pass raises on any mismatch before anything is written. Then delete the trailing `write_manifest` call.
3. Add the regression test `test_drifted_file_is_not_reblessed_when_another_file_is_fetched`: it builds the a-missing/b-drifted state, expects `DownloadError`, and then asserts that the manifest still holds b's original hash **and** that a second `download()` raises again.
4. Optional, since it is harmless today: a test that a stale `<name>.part` is removed (mutation M9 survives). Without the test, drop `.part` from the tuple in `discard_untrusted`, because `unzip_if_needed` opens it with `"wb"` anyway.

Interview risk: "Your manifest is your provenance root. Show me that it can't record bytes you never verified." Today the honest answer is "it can, if you re-run after a checksum error."

### R2-02 [MINOR] The notebook's clone cell keeps the token in `result.args`
Where: `notebooks/00_colab_setup.ipynb` cell 2, `del token, clone_url`.

Problem: `result` is a `CompletedProcess`, and `result.args` still contains the full `https://x-access-token:<token>@...` URL. Colab's Variables panel shows the repr of live variables, and a later `result` typed into a cell would print it.

Fix: change the line to `del token, clone_url, result`. Or build the argv inline and keep only `returncode` and the redacted stderr.

### R2-03 [MINOR] The report's status header contradicts its own round-1 section
Where: `docs/steps/step-00-report.md` line 4: "**but on Python 3.13.3, not 3.12** (see blocker B1)". Line 2 and "Round 1 fixes" say 3.12.10 is now in use. The "What was built" table also still says "Nine tests" and "9 cells"; the current numbers are 27 tests and 12 cells.

Fix: update line 4, and either refresh the table counts or add "(round 0; see Round 1 fixes)" to them. Numbers in the report must match the latest run.

### R2-04 [SUGGESTION] Add a `.gitattributes` to pin line endings
Where: repo root.

Evidence: `README.md` (106/106 lines) and the notebook (196/196) are CRLF in the working tree, and every other file is LF. None of them mixes endings within a file. `core.autocrlf=true` normalises to LF on commit (`git ls-files --eol`: `i/lf w/crlf` for README.md), so **nothing is broken today**. The builder's incident shows that the tooling writes CRLF by default, though, and a teammate's machine may not use autocrlf.

Fix: one line, `* text=auto eol=lf`.

## Incident check ("\n" turned into real line breaks, and CRLF)
- **String damage:** none remains.
  - I parsed all 15 `.py` files outside `.venv` with `ast` and listed every non-docstring string literal whose source spans more than one line. There was exactly one hit: `download.py:99`, which is an intentional implicit concatenation of adjacent literals, not damage.
  - All 15 remaining `\n` escapes in `verireason/`, `tests/` and `scripts/` are in the expected places: the manifest trailer, the error prefix, and the test byte strings.
  - All notebook code cells parse once the `!` and `%` lines are removed.
- **Control characters:** none in any of the 50 tracked or untracked files. I searched for bytes 0x00–0x08, 0x0B, 0x0C, 0x0E–0x1F and 0x7F, which would include a leftover `\a`.
- **Encoding:** every file is valid UTF-8. The `�` I saw for `§` was my console, not the file.
- **Trailing newline:** every non-empty file ends with one.
- **CRLF:** only `README.md` and the notebook are CRLF, each consistently. See R2-04. The six files the builder normalised are LF.

## Security
- Secret scan of every file outside `.venv`/`.git`, for Groq (`gsk_`), Google (`AIza`), Kaggle (`KGAT_`) and GitHub (`github_pat_`, `ghp_`) patterns and for `x-access-token:` followed by a literal value: **no matches**.
- No `.env` exists. The notebook has 0 outputs and no execution counts, and its Colab metadata has empty provenance.
- `check_llm_limits.py` redacts the key from error text. `download.py` prints no credentials.

## Mutation experiments
These ran on a scratch copy under the session scratchpad, imported via `PYTHONPATH`. I confirmed the copy was the module imported, and `cmp` confirms the repo files were untouched.

| id | mutation | result |
|---|---|---|
| M1 | keep-timestamp inverted | 1 failed, caught |
| M2 | `returncode != 0` → `== 0` | 3 failed, caught |
| M3 | post-fetch exists check inverted | 2 failed, caught |
| M4 | `sort_keys=False` | 1 failed, caught |
| M5 | checksum comparison disabled | 1 failed, caught |
| M9 (new, R1-01 code) | `discard_untrusted` leaves `.part` | **27 passed, survived** (harmless; see R2-01 point 4) |
| M10 (new, R1-01 code) | `discard_untrusted` leaves `.zip` | 1 failed, caught |
| M11 (new, R1-01 code) | drop the final `write_manifest` | **27 passed, survived** (redundant call; see R2-01) |
| M12 (new, R1-01 code) | `BadZipFile` not wrapped | 1 failed, caught |
| M13 (new, R1-01 code) | zip kept after extract | 2 failed, caught |
| M14 (new, R1-01 code) | discard trusted files too | 2 failed, caught |
| — | restored | 27 passed |

## Commands run
```
.venv/Scripts/python.exe --version                               → Python 3.12.10
.venv/Scripts/python.exe -m pytest -q                            → 27 passed in 0.26s
.venv/Scripts/ruff.exe check .                                   → All checks passed!
.venv/Scripts/ruff.exe format --check .                          → 25 files already formatted
.venv/Scripts/python.exe -m pytest -m "not data and not nli and not llm" -q → 27 passed in 0.27s
python <scratchpad>/r2_bless.py <scratchpad>/r2demo              → output quoted in R2-01 (run3: corrupt b.csv accepted)
mutation script (M1–M5, M9–M14) on scratch copy                  → table above; restored 27 passed; repo files cmp-identical
nbformat.read + validate, dump cells                             → 12 cells, 0 outputs, exec counts None
UV_PYTHON_DOWNLOADS=never uv pip compile pyproject.toml --universal --all-extras -o <scratchpad>/lock_check.txt
  ; diff of non-comment lines vs requirements-lock.txt           → identical ("lock pins reproduce"); kaggle==2.2.5, six==1.17.0
ast scan of 15 .py files for multi-line non-docstring literals   → 1 hit (download.py:99, intentional implicit concatenation)
grep control chars / iconv UTF-8 / trailing newline over 50 files → none / all valid / all present
grep -c $'\r' README.md, notebook                                → 106/106, 196/196 (consistent CRLF); git ls-files --eol README.md → i/lf w/crlf
git config core.autocrlf                                         → true
secret-pattern grep (excl. .venv, .git)                          → no matches
WebFetch actions/setup-python v5 README                          → pip cache default searches requirements.txt or pyproject.toml
```
