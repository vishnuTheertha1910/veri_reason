# Step 9: Ops dashboard (minimal, D-015)
Status: DONE

## What was built
| file | purpose |
|---|---|
| verireason/dashboard/app.py | Streamlit app (178 lines): password gate, Results, Applicant, Stability views |
| verireason/dashboard/__init__.py | package marker |
| tests/test_dashboard.py | gate, loaders, applicant privacy (4 tests) |

Reuses `load_config`, `read_reasons`, `current_reasons_path`, `letters_folders`, `read_jsonl_rows`. Read only, no LLM calls, default Streamlit styling.
Gate: `load_dotenv(override=True)`, `hmac.compare_digest`, result in `st.session_state["authed"]`; unset variable gives an error and `st.stop()` (fail closed).
Applicant view data function `applicant_view()` returns letter_ref, PD, threshold, stated reasons (label, level, stability), dropped reasons, letter text, verdict. It does not return applicant_id/SK_ID_CURR; the join on applicant_id stays inside `applicant_index()`.
The verdict shown is the stored provisional `verdicts-v-prov.jsonl` (rules only), labelled as such. The frozen verifier version has not been run yet.

## Commands and output
- `pip install streamlit` -> streamlit 1.68.0 in .venv
- `pytest -q tests/test_dashboard.py` -> 4 passed
- `pytest -q` -> 597 passed, 1 skipped (166 s)
- `ruff check .` -> All checks passed; `ruff format --check .` -> 113 files already formatted
- Smoke: `streamlit run verireason/dashboard/app.py --server.headless true --server.port 8599` with a test password: "Uvicorn server started", HTTP 200 on `/`, `/_stcore/health` returned `ok`.
- Script-level check with `streamlit.testing.v1.AppTest`: first load shows the password box with 0 exceptions; right password sets authed; Applicant and Stability views render with 0 exceptions; empty variable shows "VERIREASON_DASHBOARD_PASSWORD is not set" and no input box.

## Run it (PowerShell)
```
cd D:\veri_reason
.\.venv\Scripts\Activate.ps1
$env:VERIREASON_DASHBOARD_PASSWORD = "choose-a-password"   # or put it in .env
streamlit run verireason/dashboard/app.py
```
Open http://localhost:8501. Because of `load_dotenv(override=True)`, a value in `.env` wins over the shell variable.

## Pending
- Nothing needs Colab. Dashboard shows the provisional v-prov rules-only verdict until Step 7's frozen verifier run exists.
- The smoke test left a stray log at D:\smoke.log (outside the repo); delete it by hand.

## CI failures post-mortem
- Failure 1, `No module named 'streamlit'`: the test imports the dashboard, whose dependency lives in the `[dashboard]` extra, and CI installed only `[dev]`. My local `.venv` already had streamlit, so nothing failed. Fixed by another agent in 03c1ff0. Rule missed: when a test needs an extra, check that the CI install line includes it.
- Failure 2, `FileNotFoundError: 'artifacts/CURRENT.json'`: `test_applicant_view_never_returns_applicant_id` read the real `artifacts/`, which is git-ignored, so CI never has it. Locally it passed because the files were on disk. Rule missed: CI runs `-m "not data and not nli and not llm"`, so a test that needs real artifacts or data must carry the `data` marker or use a fixture.
- Fix: the privacy test now builds a fake artifacts tree in `tmp_path` (`tests/fixtures/dashboard_world.py`) and runs in CI. A real-artifacts version is kept with `@pytest.mark.data`.
- Prevention rule: before reporting a step done, run the tests from a clean clone with CI's exact install and marker expression (`scripts/ci_check.sh`), not only in the working `.venv`.

## Pre-push hook
- `.githooks/pre-push` runs `scripts/ci_check.sh` (clone of HEAD, then `ruff check`, `ruff format --check`, `pytest -m "not data and not nli and not llm"`). Enabled with `git config core.hooksPath .githooks`.
- Emergency bypass: `git push --no-verify`.
- The hook checks only what CI checks, on committed files (uncommitted edits are not tested); it is not a replacement for the local data tests.
