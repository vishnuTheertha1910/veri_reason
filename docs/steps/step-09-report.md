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
