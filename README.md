# VeriReason

A rejection-reason service: it turns a credit model's decision into a written reason that is
lawful, stable, faithful and auditable. An LLM drafts the letter, a verifier checks it, and a
deterministic template letter is the fallback. Status: **Step 0 (setup)**. Headline numbers
will appear here only after they are measured.

## Install (Windows 11, PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -c requirements-lock.txt -e ".[dev,kaggle]"
pytest -q
ruff check . ; ruff format --check .
```

Secrets go in `.env` (git-ignored); `.env.example` lists the names.
Data: `python -m verireason.data.download --config configs/default.yaml` (accept the Kaggle
competition rules first). Colab: `notebooks/00_colab_setup.ipynb`.

---

# VeriReason: Claude Code starter kit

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
