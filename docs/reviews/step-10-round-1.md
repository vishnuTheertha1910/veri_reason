# Review: step 10 (README.md, docs/DEMO.md), round 1
Verdict: APPROVED
Summary: Light fact review. Facts, numbers, secrets and commands all check out. Two MINOR/SUGGESTION items only.

## Findings
### R1-01 [MINOR] "Test AUC 0.778" in DEMO vs 0.7777 in README
Where: docs/DEMO.md "The stability result"
Problem: rounding only; baseline.json has 0.77772. Consistent, no action needed beyond awareness.
Fix: none required.

### R1-02 [SUGGESTION] The Groq 200 count has a second source now
Where: README section 3, row "Groq letters generated"
Problem: it cites the run log and D-010. results/writer/generation_stats.json (refreshed) now has groq n_letters = 200 (n_dev 100, n_eval 100). It is not cited.
Fix: add the file as a source.

## Checks
1. Facts. India: the README says the data is not Indian; no claim otherwise. FREE-AI: "aligned with ... not a binding direction". Prior art is listed as prior art; "ours" items are hedged "once measured" and PENDING where unmeasured. The Fair Practices Code matches brief section 4 (6 Mar 2007, all loan categories, credit cards, 2025 RBC Directions, NBFC unverified). The "arXiv IDs not re-checked" caveat is present.
2. Numbers (6 spot-checks, all match):
   - AUC 0.7777 [0.7702, 0.7856], n 46,127, 9,226 rejected: baseline.json.
   - U 0.3685 [0.3538, 0.3773] and U1 0.0021 [0.0020, 0.0030]: summary.json.
   - Approved by any model 27.2% (27.15): summary.json.
   - Top reason opaque 65.6%: unsayable.json.
   - Template invariant n_failed 0 of 9,226: template_invariant.json.
   - Latency p50 982.4 and p95 1172.0, n = 200, and the LLM n = 1 at 2324 ms: bench.json.
   Also: 13 families = 16 taxonomy ids minus 3 coarse groups, consistent with the step-02 report. Step 7 items (recall, theta, human eval, kappa, headline, cost) are all marked PENDING.
3. Secrets. Only variable names in README and DEMO; values are `<YOUR_...>` placeholders. .env.example has empty values.
4. Commands. Every module has a CLI with the flags used (`--compute-shap`, `--sweep`, `--gated`, `--unsayable`, `--writer`, `--n`, `--all --rules-only`, `--split`, `--tune-freeze`, `--analyse`, `--n-llm`). Endpoints `POST /v1/letters` and `GET /v1/letters/{id}/audit` match api.py. The header is `X-API-Key`. `mode` is `llm` or `template`. The dashboard path, extras, requirements-lock.txt and Dockerfile all exist.

## Commands run
Read-only: file reads, `python -c` JSON dumps of results/*.json, grep of the argparse flags and routes → all matched as stated above.
