# Review: step 00, round 3
Verdict: APPROVED
Summary: R2-01 through R2-04 are all resolved. I checked each one by experiment, not by reading the report. The manifest can now record only the file the current run just fetched, and the a-missing/b-drifted scenario raises on every re-run. The tests, ruff, mutations, secret scan and escape and line-ending scans are all clean. Step 0's remaining acceptance items are external and pending Vishnu (listed below); approval covers the code, tests, configs and instructions.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | The last hole (R2-01) is now closed; see below. |
| R1-02 … R1-09 | resolved | Resolved in round 2; not re-raised. M2–M5 are re-confirmed below. |
| R2-01 | **resolved** | See "Evidence for R2-01" below. |
| R2-02 | **resolved** | Cell 2 now ends with `# result.args holds the token URL too, so it goes as well.` and then `del token, clone_url, result`. `nbformat.validate` passes, with 12 cells and 0 outputs. |
| R2-03 | **resolved** | `pytest --collect-only -q` gives 29 in total (`test_download.py` 18, `test_config.py` 9, `test_smoke.py` 2). The report matches: line 4 says "29 passed", the `test_download.py` row says 18 tests, the notebook row says 12 cells, and the Results row is updated. Round-0 transcripts are kept and labelled as historical, which is acceptable. |
| R2-04 | **resolved** | `.gitattributes` is `* text=auto eol=lf`. `git check-attr` shows `eol: lf` and `text: auto` for `README.md`, the notebook and `download.py`. |

### Evidence for R2-01
- **Single call site.** `write_manifest(raw_dir, name)` is called from exactly one place: `download.py:202`, directly after `fetch_file(...)` for the same `name`. The only other caller is a unit test.
- **Upsert, not rebuild.** It reads the previous manifest, hashes **only** `raw_dir / name`, and copies every other entry unchanged. It no longer globs the folder, so stray CSVs cannot enter the manifest.
- **No trailing rewrite.** The final rewrite after the loop is gone. Verified files are never rewritten.
- **Ordering.** `fetch_file` raises before the write on any failure, so a failed fetch is never recorded.
- **Re-ran my round-2 reproduction** against the unmodified module, with only `fetch_file` faked:
  ```
  run2: DownloadError: Checksum mismatch for b.csv: manifest has 4ccc6ba671dd3010db
  manifest b sha changed to corrupt hash: False
  skip   a.csv (present, sha256 verified)
  run3: DownloadError: Checksum mismatch for b.csv: manifest has 4ccc6ba671dd3010db
  ```
  Round 2 printed `True` and `run3: NO ERROR`.
- **Regression tests exist:** `test_drifted_file_is_not_reblessed_when_another_file_is_fetched` and `test_stray_csv_is_never_recorded`. `test_present_file_without_manifest_entry_is_refetched` now also covers a stale `.part`.

## Findings
None. Zero findings is a valid result; I am not adding nitpicks to prolong the loop.

One optional note, not a finding: the "Checksum mismatch" message could add "delete the file and re-run to fetch it again". Deleting the file already recovers correctly, because a listed-but-missing file is re-fetched and its entry overwritten.

## Pending Vishnu (external; not failures of this step)
| # | item |
|---|---|
| P2 | Accept the Kaggle rules and paste the data-use/redistribution clause into the report |
| P3 | Kaggle token, then two download runs (fetch, then skip-and-verify), then paste `MANIFEST.json`. This is now unblocked, since R2-01 is fixed. |
| P4 | Valid Groq key and a Gemini key, console limits (RPD, TPD), one successful call per provider, `days_p`, DEC-15 |
| P5 | GitHub remote and a green Actions run |
| P6 | Colab notebook run: Python version, `ram_total_bytes`, `pip list` before and after, pytest output, token-free `git remote get-url` |
| P7 | Name the annotator and confirm Weeks 5–6 |
| P8 | Approve the `six` dependency (I recommend approving it; see round 1) |

Under BUILD_PLAN "Done when", Step 0 is fully done only when P2–P6 are pasted into the report. The orchestrator should keep the step at DONE-PENDING-COLAB until then.

## Mutation experiments
Each mutation ran on a scratch copy under the session scratchpad, imported via `PYTHONPATH`. The import path was confirmed, and `cmp` confirms the repo files were untouched.

| id | mutation | result |
|---|---|---|
| M2 | `returncode != 0` → `== 0` | 3 failed, caught |
| M3 | post-fetch exists check inverted | 2 failed, caught |
| M4 | `sort_keys=False` | 1 failed, caught |
| M5 | checksum comparison disabled | 2 failed, caught |
| M9 | `discard_untrusted` leaves `.part` | 1 failed, caught (survived in round 2) |
| M10 | `discard_untrusted` leaves `.zip` | 1 failed, caught |
| M12 | `BadZipFile` not wrapped | 1 failed, caught |
| M14 | discard trusted files too | 3 failed, caught |
| M16 (new) | `write_manifest` drops other entries | 2 failed, caught |
| M17 (new) | re-introduce the glob re-hash of all CSVs (the R2-01 bug) | 2 failed, caught |
| M18 (new) | no manifest write after a fetch | 7 failed, caught |
| M19 (new) | write after fetch only if the file exists | 29 passed. **Equivalent mutant**: `fetch_file` already raises if the file is missing, so the behaviour is identical. Not a finding. |
| M20 (new) | rewrite a verified file's entry on skip | 1 failed, caught |
| M21 (new) | extract straight to the final name (no `.part`) | 1 failed, caught |
| — | restored | 29 passed |

## Other checks
- **Secrets:** I scanned every tracked and untracked file outside `.venv` and `.git` for Groq, Google, Kaggle and GitHub key patterns and for `x-access-token:` followed by a literal value. The only hit is my own round-2 review, which contains the placeholder text `x-access-token:<token>`, not a secret. No `.env` exists.
- **Escape damage:** I parsed all 15 `.py` files with `ast`. The only multi-line non-docstring literal is `download.py:92`, the intentional implicit concatenation. All notebook code cells parse.
- **Control characters:** a byte-level scan of all 52 files found none.
- **Line endings:** a byte-level scan (Python `bytes.count`) found CRLF only in `README.md` (106/106) and the notebook (197/197). Both are consistent within the file, and `.gitattributes` normalises them to LF on commit. All other files, including the edited `download.py` and `test_download.py`, are LF, which confirms the builder's "CR bytes: 0".
  - A note on my own method: a first shell `grep -c $'\r'` loop over the file list gave false positives for every file. I discarded it in favour of the byte-level count. The single-file greps I used in round 2 agree with the byte-level counts.

## Commands run
```
.venv/Scripts/python.exe --version                                   → Python 3.12.10
.venv/Scripts/python.exe -m pytest -q                                → 29 passed in 0.28s
.venv/Scripts/ruff.exe check .                                       → All checks passed!
.venv/Scripts/ruff.exe format --check .                              → 25 files already formatted
.venv/Scripts/python.exe -m pytest --collect-only -q                 → 29 tests collected
  per file: test_download.py 18, test_config.py 9, test_smoke.py 2
grep -rn "write_manifest(" verireason scripts tests                  → download.py:202 (after fetch_file), test_download.py:38
python <scratchpad>/r2_bless.py <scratchpad>/r2demo                  → run2 raises; hash unchanged (False); run3 raises again
mutation script (14 mutations) on scratch copy                       → table above; restored 29 passed; repo files cmp-identical
nbformat.read + validate                                             → 12 cells, 0 outputs; cell 2 ends with `del token, clone_url, result`
git check-attr eol text -- README.md notebooks/00_colab_setup.ipynb verireason/data/download.py → eol: lf, text: auto
python byte-level CRLF scan over git ls-files -co --exclude-standard (52 files) → README.md 106/106, notebook 197/197; all else LF
python byte-level control-char scan (52 files)                       → none
ast scan of 15 .py files                                             → 1 hit, download.py:92 (intentional concatenation)
secret-pattern grep (excl. .venv, .git)                              → only a placeholder in docs/reviews/step-00-round-2.md
```
