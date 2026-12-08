# Review: step 09, round 1 (light)
Verdict: APPROVED
Summary: All five checks pass. Two MINOR/SUGGESTION items, no BLOCKER or MAJOR. No mutants run (the gate test already covers the fail-closed branch).

## Findings
### R1-01 [MINOR] Applicant view has no source-file labels
Where: app.py show_applicant()
Problem: Check 3 asks for a source label per number. Results and Stability views have captions; the PD/threshold line and the stated-reasons table do not name their files (reasons file, groq letters.jsonl, verdicts-v-prov.jsonl).
Fix: add one st.caption naming the three files.

### R1-02 [SUGGESTION] Privacy test covers repr(view) only
Where: tests/test_dashboard.py
Problem: letter_text is free LLM output; the test confirms the applicant_id is absent for one reference only (sorted(index)[0]).
Fix: loop over all refs.

## Check results
1. Gate: PASS. `password_ok` returns False for unset/empty, uses `hmac.compare_digest`, and `gate()` calls st.stop() when the variable is unset. The password is never written or logged. Only the input widget uses type="password".
2. Sensitive data: PASS. `applicant_view` omits applicant_id; the selector uses letter_ref; no protected field is displayed.
3. Numbers from files: PASS except R1-01. Everything is read from results/ JSON/CSV/PNG. Constants are only file names.
4. Provisional: PASS. The verdict line says "provisional v-prov, no model check".
5. Simplicity: PASS. Loaders are reused from verifier/writer; no dead code.

## Commands run
- `.venv/Scripts/python.exe -m pytest tests/test_dashboard.py -q` → 4 passed
- `.venv/Scripts/python.exe -m ruff check verireason/dashboard` → All checks passed
