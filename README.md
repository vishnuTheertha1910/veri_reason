# VeriReason

A service that turns a credit model's rejection into a written reason letter that is lawful,
stable across equally accurate models, faithful to the model's real reasons, and auditable.

## 1. The problem

The RBI Fair Practices Code (circular of 6 March 2007) says banks and financial institutions
must convey in writing the main reason(s) for rejecting a loan application. This applies to all
categories of loans irrespective of threshold, including credit cards, and is carried into RBI's
2025 Responsible Business Conduct Directions for commercial banks. Whether the NBFC directions
use the same wording is unverified, so this project makes no claim about them.

Writing that letter well is hard. The honest reason is often a score from an outside source
that cannot be explained, or a protected attribute that must not be cited. A reason that one
accurate model gives may not be given by another equally accurate model. An LLM that drafts the
letter can state something the model never said.

## 2. What VeriReason does

An XGBoost model scores the applicant and a policy rejects the top 20% by default risk. TreeSHAP
values are summed into 13 reason families (a taxonomy file), and the top three families that
push towards rejection are candidate reasons. A stability gate keeps a family as a specific
reason only if most of 40 near-equally-accurate models also rank it in their top three. An LLM
drafts the letter from the gated reasons. Eight deterministic rules check the draft. If any rule
fails, a fixed template letter is sent instead. Every decision is written to an audit log.

```
applicant row
   |
   v
[1 Score]    XGBoost -> default probability -> reject top 20%
   |
   v
[2 Reasons]  TreeSHAP -> 13 families -> top 3 -> STABILITY GATE (40 models, tau 0.8)
   |           unstable family -> coarser wording; opaque family -> generic wording
   v
[3 Writer]   LLM (Groq) drafts letter from the gated reasons
   |
   v
[4 Verifier] 8 rules -> pass: send LLM letter | fail: template letter
   |
   v
[5 Audit]    SQLite log: reasons, versions, verdict, path used, latency
```

The live service runs the rules only. A MiniCheck model check exists for offline evaluation
only (DEC-09).

## 3. Headline numbers

Data: Home Credit Default Risk (Kaggle). Test set n = 46,127; 9,226 rejected applicants.

| quantity | value | source |
|---|---|---|
| Test AUC, 95% CI | 0.7777 [0.7702, 0.7856] | `results/model/baseline.json` |
| U: rejected applicants with at least one unstable reason in the top 3 (tau 0.8, 40 models) | 0.3685 [0.3538, 0.3773] | `results/stability/summary.json` |
| U1: top reason unstable | 0.0021 [0.0020, 0.0030] | `results/stability/summary.json` |
| Multiplicity: rejected applicants approved by at least one of the 40 models | 27.2% | `results/stability/summary.json` |
| Rejected applicants whose top reason is opaque (bureau score or `other`) | 65.6% | `results/audit/unsayable.json` |
| Template letter invariant: letters failing the 8 rules, of 9,226 | 0 | `results/eval/template_invariant.json` |
| Service latency, template mode, deployed container: p50 / p95 | 982 ms / 1172 ms (n = 200) | `results/service/bench.json` |
| Groq letters generated (100 dev + 100 eval) | 200 | `results/runs/step05_groq_200.log`, D-010 |

The tau = 0.8 setting was kept after the tau sweep in `results/stability/tau_tradeoff.csv` (D-007).
The confidence intervals for U and U1 are over the 40 models, not over applicants.

Pending (not run yet):

| quantity | value | what produces it |
|---|---|---|
| Verifier recall per error type (rules alone, and rules plus model check) | PENDING | `python -m verireason.eval.verifier_eval`, then `results/eval/verifier_eval.json` |
| Verifier threshold theta | PENDING | `python -m verireason.eval.adjudicate --tune-freeze` |
| Human evaluation: error rate in natural letters, intra-rater kappa | PENDING | `python -m verireason.eval.human_eval --analyse` after Vishnu labels the 50-letter pack |
| Headline verdict (is instability a real problem for letters: supported, not supported or inconclusive) | PENDING | `python -m verireason.eval.headline`, then `results/headline.json` |
| Cost per 1,000 letters, list-price basis | PENDING | `pricing:` in `configs/default.yaml` must be filled, then `service.bench` rerun |
| Service latency, LLM mode | PENDING (one call measured, 2324 ms; not a percentile) | `python -m verireason.service.bench --n-llm 100` |

## 4. How the stability gate works

1. Train 40 XGBoost models that differ only in seed and sampling jitter, all within 0.005
   validation AUC of the best one.
2. For each rejected applicant and each reason family, compute P: the share of the 40 models
   that put that family in the applicant's top three.
3. If P is at least 0.8, the letter states the reason specifically. Below that, the gate
   falls back to coarser wording, and if nothing is stable it uses generic wording.
4. An unstable reason does not mean the reason is false. It means an equally good model would
   have ranked it differently.

## 5. How to run it

### Setup (Windows 11, PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -c requirements-lock.txt -e ".[dev,kaggle,dashboard]"
Copy-Item .env.example .env
pytest -q
ruff check .
```

Put values in `.env` (git-ignored). Names only:
`KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` and `KAGGLE_KEY`), `GROQ_API_KEY`, `GEMINI_API_KEY`,
`VERIREASON_API_KEYS` (comma-separated), `VERIREASON_DASHBOARD_PASSWORD`. Accept the Kaggle
competition rules in your browser first.

### Pipeline, in order

Each command takes `--config configs/default.yaml`. The Colab notebooks in `notebooks/` run the
same commands. The 40-model run is heavy; it was run in Colab or on a local PC.

```powershell
python -m verireason.data.download --config configs/default.yaml
python -m verireason.data.load --config configs/default.yaml
python -m verireason.data.eda --config configs/default.yaml
python -m verireason.data.features --config configs/default.yaml
python -m verireason.model.train --config configs/default.yaml
python -m verireason.model.policy --config configs/default.yaml
python -m verireason.reasons.audit --config configs/default.yaml
python -m verireason.reasons.engine --config configs/default.yaml
python -m verireason.reasons.audit --unsayable --config configs/default.yaml
python -m verireason.model.rashomon --config configs/default.yaml
python -m verireason.reasons.stability --compute-shap --config configs/default.yaml
python -m verireason.reasons.stability --config configs/default.yaml
python -m verireason.reasons.engine --gated --config configs/default.yaml
python -m verireason.reasons.stability --sweep --config configs/default.yaml
python -m verireason.writer.batch --writer groq --n 200
python -m verireason.verifier.verify --all --rules-only --config configs/default.yaml
python -m verireason.verifier.inject --split dev --config configs/default.yaml
```

The evaluation steps (adjudication, tune-freeze, verifier_eval, human_eval, headline) need
manual labelling. Their order is in `docs/steps/step-07-report.md`.

### Start the API

```powershell
$env:VERIREASON_API_KEYS = "<YOUR_KEY>"
$env:GROQ_API_KEY = "<YOUR_GROQ_KEY>"
uvicorn verireason.service.api:app --port 8000
```

In a second PowerShell window:

```powershell
$h = @{ "X-API-Key" = "<YOUR_KEY>" }
Invoke-RestMethod http://localhost:8000/health
$r = Invoke-RestMethod -Method Post http://localhost:8000/v1/letters -Headers $h `
  -ContentType "application/json" -Body '{"applicant_id":"369836","mode":"template"}'
$r.decision; $r.final_letter
Invoke-RestMethod "http://localhost:8000/v1/letters/$($r.letter_id)/audit" -Headers $h
```

`mode` is `template` (no LLM call) or `llm`. A missing or wrong key returns 401. `/health`
needs no key.

### Start the dashboard

```powershell
$env:VERIREASON_DASHBOARD_PASSWORD = "<YOUR_PASSWORD>"
streamlit run verireason/dashboard/app.py
```

Open http://localhost:8501. If the variable is unset, the dashboard refuses to start. It has
three views: Results, Applicant, Stability.

### Docker

```powershell
docker build -t verireason .
docker run -e GROQ_API_KEY -e VERIREASON_API_KEYS `
  -v ${PWD}/artifacts:/app/artifacts:ro `
  -v ${PWD}/data/processed:/app/data/processed:ro `
  -v ${PWD}/results/model:/app/results/model:ro `
  -p 8000:8000 verireason
```

The image holds no data and no model files and has no torch (rules-only service). The audit
database lives inside the container unless a folder is mounted at `/app/results/service`.

## 6. Limitations

- The data is Home Credit Default Risk from Kaggle. Its country is not documented. It is not
  Indian data, and nothing here shows how the results would carry over to Indian lenders.
- SHAP values describe the model, not causes in the world. A reason is "the model leaned on
  this", not "this caused the default".
- The 40-model set varies only seeds and sampling. Models with other hyperparameters or other
  families would differ at least as much, so the instability measured here is a lower bound.
- Template recall is an upper bound (DEC-10). The test errors are templates written by the rule
  author, so they are likely easier for the rules than real LLM errors.
- One human annotator labels the evaluation pack, with a re-label of 25 letters after at least
  7 days (D-013). Intra-rater kappa measures consistency, not correctness.
- Samples are small: 200 letters per writer, 50 letters in the human pack, at most 40 dev
  letters adjudicated (D-010, D-012). Every result should be read with its interval.
- Gemini letters are a small, illustrative sample from the tuning (dev) partition. They are not
  held out and make no headline claim (D-014).
- The audit log's SQLite triggers stop casual SQL edits only. They do not stop tampering: the
  triggers can be dropped or the file replaced. Real tamper evidence needs a hash chain or
  write-once storage, which is not built.
- The writers run on free-tier LLM quotas (Groq, Gemini). Rate limits set the sample sizes, and
  a provider outage is handled by the template fallback.
- The live service runs 8 rules only. The model check is offline.

## 7. Prior art and what is ours

Prior art. This project is not the first to do any of these:
- Explingo: an LLM narrator plus an LLM grader for SHAP narratives (arXiv 2412.05145)
- Ichmoukhamedov et al.: rank, sign and value agreement metrics for SHAP narratives (2412.10220)
- He and Martens: narrator and critic agents, with rule and LLM critics (2603.20003)
- Mermigkis et al.: two-stage explainer and verifier LLM with injected errors (2604.12543)
- Pratama and Tseng: fidelity audit of LLM adverse-action narratives in credit, recommending
  verification after generation (2608.08126)
- Geng et al.: LLMs reproduce supplied credit rankings almost perfectly and do poorly when
  ranking on their own (2602.18895)
- Lin and Wang, Risks 2025: SHAP stability across 100 XGBoost seeds in credit-card default;
  mid-importance features are unstable
- Hwang et al.: explanation multiplicity in SHAP (2601.12654)

The arXiv IDs come from the original project brief and have not been re-checked.

What is ours, once measured:
- a deployable end-to-end service aimed at India's written-reason requirement;
- per-applicant reason-family stability on Home Credit, with a stability gate;
- an audit of how often the honest reason is unsayable (opaque or protected);
- verifier recall per error type, including subtle errors (PENDING);
- cost and latency in rupees (cost PENDING).

The work is aligned with the RBI FREE-AI committee report (13 August 2025), which is a committee
report and not a binding direction.

## 8. Repo map

| folder | contents |
|---|---|
| `verireason/` | the package: `data`, `model`, `reasons`, `writer`, `verifier`, `eval`, `service`, `dashboard` |
| `configs/` | all settings and lexicons (YAML) |
| `tests/` | pytest tests |
| `notebooks/` | thin Colab notebooks that call the package |
| `results/` | committed result files, run logs, benchmark output |
| `artifacts/`, `data/` | generated models, reasons, letters, and Kaggle data (not committed) |
| `docs/` | brief, architecture, DECISIONS, step reports, RESULTS, DEMO |
| `scripts/` | helper scripts |
| `.claude/`, `prompts/` | the multi-agent build workflow |

Demo script: `docs/DEMO.md`. Decisions: `docs/DECISIONS.md`.

---

# Build workflow kit (original text)

This kit gives the VeriReason (Title 1) project a structured, multi-agent workflow in Claude Code:

> **Plan → brutal review → re-plan until approved → build one step → review the step → teach it to you → you pass the checkpoint → next step**

## What's inside

```
CLAUDE.md                     Orchestrator rules (Claude Code loads this automatically)
.claude/agents/
  architect.md                Designs the architecture, data plan and build plan
  reviewer.md                 Brutal reviewer, for both the architecture and each step
  builder.md                  Builds exactly one step, with tests and real runs
  teacher.md                  Teaches you every file and decision, then quizzes you
docs/
  PROJECT_BRIEF.md            Source of truth: pitch, objectives, facts, prior art, Steps 0–10
  DECISIONS.md                Decision log (D-001 access control already recorded)
  STATE.md                    Where the project is now; used for resuming
  PROGRESS.md                 Results per step, real numbers only
  architecture/               Architect output (ARCHITECTURE, DATA_PLAN, BUILD_PLAN, CR-xx)
  reviews/                    Reviewer verdicts for each round
  steps/                      Builder's report for each step
  learning/                   Teacher lessons and LEARNING_LOG.md
prompts/
  01-architecture.md          Starts Phase A
  02-build-step.md            Runs one build step (reuse it for each step)
  03-resume.md                Resumes in a new session, plus useful one-liners
```

## Why the main session is the orchestrator

Claude Code subagents can't start other subagents. Your main Claude Code session therefore runs the loop, following `CLAUDE.md`. It calls `architect`, `reviewer`, `builder` and `teacher` in turn and passes their work between them as files. Every handover is a file, so you can open and read each plan, review, report and lesson yourself.

## Setup (once)

1. **Create a new, empty folder** for the project, for example `D:\verireason`, and copy everything from this kit into it. Keep the `.claude` folder; it is hidden on some systems.

2. **Make it a Git repo:**
   ```powershell
   git init
   ```

3. **Open the folder in Claude Code** (desktop Code tab or CLI). Check that the agents are loaded by asking:
   `Which subagents are available in this project?`
   It should list `architect`, `reviewer`, `builder` and `teacher`.

4. **Kaggle** (needed from Step 0 onwards):
   - Log in at kaggle.com, open the *Home Credit Default Risk* competition, and accept its rules. You must do this yourself.
   - Create an API token, and keep `kaggle.json` out of the repo.

5. **Keep secrets in a `.env` file** in the project root, which the builder git-ignores in Step 0. This includes your LLM API key and, later, `VERIREASON_API_KEYS` and `VERIREASON_DASHBOARD_PASSWORD`. Never paste keys into chat.

## How to run it

1. **Paste `prompts/01-architecture.md`.**
   - The architect and reviewer loop until the reviewer approves (4 rounds at most).
   - You answer each DECISION.
   - The teacher gives you the architecture lesson and quiz.
   - Type `approve architecture` to freeze the design.
2. **Paste `prompts/02-build-step.md` with `<N>` = 0.** For that step:
   - the builder builds it, the reviewer approves it, and the teacher teaches it;
   - you answer the checkpoint and do the "Your turn" exercise;
   - type `next`.
3. **Repeat for steps 1 to 10.**
4. **New session or break?** Paste `prompts/03-resume.md`.

## What stops this being vibe coded

- **No code until the architecture has survived a hostile review** and you have made every DECISION yourself.
- **One step at a time,** in small tested pieces. The reviewer runs the tests itself and checks every number against a real command output.
- **Every step ends with a lesson:**
  - a file-by-file walkthrough, the decisions with alternatives, and interview answers;
  - 3 explain-back questions;
  - a hands-on "Your turn" exercise that you write or run yourself.
- **You can't move on with a `gap` grade.** The teacher re-explains it and asks again.
- **Every choice is recorded** in `DECISIONS.md`, the review files and the step reports. That gives you a paper trail to show in an interview: what you considered, why you chose it, and what changed after review.

## Things to know

- **Colab runs:** training 30+ models, full SHAP and batch LLM letters are prepared as scripts and notebooks. You run them on Colab or Kaggle and paste the output back. The agents are told never to fill in numbers you haven't run.
- **Cost:** the architect and reviewer use the Opus model, so the review loop uses a fair amount of usage. To save usage, change `model: opus` to `model: sonnet` in those two agent files.
- **Facts:** the prior-art arXiv IDs in `PROJECT_BRIEF.md` §4 come from your original brief and haven't been re-checked. The architect is told to verify external facts and label anything unchecked `UNVERIFIED`.
