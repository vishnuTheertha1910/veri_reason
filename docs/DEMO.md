# VeriReason: 5-minute demo script

Goal: show one rejected applicant end to end, the stability result, the dashboard and the API.
Every number below is in `README.md` section 3 with its source file.

## Before you start (not on the clock)

```powershell
cd D:\veri_reason
.\.venv\Scripts\Activate.ps1
$env:VERIREASON_API_KEYS = "<YOUR_KEY>"
$env:VERIREASON_DASHBOARD_PASSWORD = "<YOUR_PASSWORD>"
$env:GROQ_API_KEY = "<YOUR_GROQ_KEY>"
```

Open two PowerShell windows with these variables set. In window 1 start the API and wait for
"Application startup complete" (loading the 40 models takes a while):

```powershell
uvicorn verireason.service.api:app --port 8000
```

In window 2 start the dashboard:

```powershell
streamlit run verireason/dashboard/app.py
```

Open http://localhost:8501 in a browser and log in. Keep a third window for the API calls.

## 0:00 to 0:45 The problem

Say: RBI requires a written main reason for every rejected loan. Writing it with an LLM is risky,
because the letter can say something the model never said, and the reason itself may change
between equally accurate models.

Point at: README section 1 and the pipeline diagram in section 2.

## 0:45 to 2:15 One rejected applicant

In the dashboard sidebar choose **Applicant**. Pick any `letter_ref` from the list. Walk across
the page in this order:

1. Risk score: "PD versus threshold". The applicant is rejected because PD is above the
   threshold.
2. Stated reasons table: label, level (specific or coarser) and stability for each reason.
3. Dropped reasons line: the families that were in the model's top 3 but failed the stability
   gate, so the letter does not state them specifically.
4. Letter: the text the LLM wrote from only those gated reasons.
5. Verdict line: the rules-only verifier result. Say that it is the provisional rules-only
   verdict, and that the frozen-version verifier run is pending.

Say: if any rule failed, the service would send the fixed template letter instead. The template
letter passed all 8 rules for all 9,226 rejected test applicants.

## 2:15 to 3:15 The stability result

In the sidebar choose **Results**. Point at:

- Test AUC 0.778, n = 46,127 (the model is reasonable).
- U = 0.369: for about 37% of rejected applicants, at least one of the top 3 reasons is not
  shared by 80% of the 40 equally accurate models. Say that "unstable" means an equally good
  model would rank it differently, not that the reason is false.
- U1 = 0.0021: the top reason is almost never unstable.
- "Approved by at least one model": 27.2%. The same applicant would be approved by one of the
  other equally accurate models.

Then choose **Stability**. Point at `tau_tradeoff` (tau 0.8 was kept; see D-007) and at the
`family_instability` table (which families drop out most).

Say what is not done: the headline verdict that compares instability with the human-found error
rate is PENDING, as is verifier recall.

## 3:15 to 4:30 The API call

In the third window:

```powershell
$h = @{ "X-API-Key" = "<YOUR_KEY>" }
Invoke-RestMethod http://localhost:8000/health
$r = Invoke-RestMethod -Method Post http://localhost:8000/v1/letters -Headers $h `
  -ContentType "application/json" -Body '{"applicant_id":"369836","mode":"template"}'
$r.decision; $r.final_letter
Invoke-RestMethod "http://localhost:8000/v1/letters/$($r.letter_id)/audit" -Headers $h
```

Point at:

- `decision` is `reject` and `final_letter` is the letter.
- The audit record: model version, taxonomy version, Rashomon set version, tau, latency.
- Without the key the same call returns 401: run it once with no `-Headers` to show it.

Say: template mode takes about 1 second, which is the live stability gate over 40 models
(p50 982 ms, p95 1172 ms in the container, n = 200). Switch `"mode":"template"` to `"llm"` to
show the Groq path if the quota allows. Only 1 LLM-mode call has been measured, so there is no LLM
percentile yet.

## 4:30 to 5:00 Limits and close

Say: the data is not Indian; SHAP is not causal; the 40 models vary only seeds and sampling, so
instability is a lower bound; template recall is an upper bound; there is one human annotator;
the samples are small; the audit triggers stop casual edits only and are not tamper evidence.

Point at: README sections 6 and 7. Prior art is listed there, and the project does not claim to be
first at any of it.

## If something fails

| symptom | fix |
|---|---|
| Dashboard says the password variable is not set | set `VERIREASON_DASHBOARD_PASSWORD` in that window and restart |
| API returns 401 | the `X-API-Key` header does not match `VERIREASON_API_KEYS` |
| `mode: llm` returns the template path | Groq quota or key problem; this is the designed fallback, show the audit record |
| Applicant list is empty | the Groq letters or gated reasons files are missing under `artifacts/` |
