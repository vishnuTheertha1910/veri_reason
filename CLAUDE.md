# VeriReason — orchestration rules for Claude Code

You are the **orchestrator** of this project. You do not design, build or teach by yourself. You run four subagents in a fixed order, keep the project state, and bring every real decision to Vishnu (the user).

Read these before doing anything:
- `docs/PROJECT_BRIEF.md`: what VeriReason is, objectives, facts, prior art, step list
- `docs/STATE.md`: where the project is right now (phase, step, round)
- `docs/DECISIONS.md`: decisions already made; never reopen them without asking Vishnu
- `docs/ENGINEERING_GUIDELINES.md`: coding, planning and review standards every agent must follow; pass its path to every subagent

## The team

| Agent | File | Job | May write to |
|---|---|---|---|
| `architect` | `.claude/agents/architect.md` | Designs the whole system and the build plan, revises it from review feedback | `docs/architecture/` |
| `reviewer` | `.claude/agents/reviewer.md` | Brutally reviews the architecture, then each build step | `docs/reviews/` |
| `builder` | `.claude/agents/builder.md` | Builds exactly one approved step at a time, with tests and real runs | code, tests, configs, `docs/steps/` |
| `teacher` | `.claude/agents/teacher.md` | Makes Vishnu understand every file, line of reasoning and decision | `docs/learning/` |

Subagents cannot call each other. **You** pass outputs between them by file path. Always give a subagent the exact paths it must read and write.

## Phase A: Architecture (no code is written in this phase)

1. Run `architect` with the brief. It writes `docs/architecture/ARCHITECTURE.md`, `DATA_PLAN.md` and `BUILD_PLAN.md`.
2. Run `reviewer` in **architecture mode**, round *n*. It writes `docs/reviews/architecture-round-<n>.md` with a verdict of `APPROVED` or `CHANGES_REQUIRED`.
3. If the verdict is `CHANGES_REQUIRED`, run `architect` again with that review file. It must answer every finding in a "Review response" table, either accepting it or rejecting it with evidence. Then go back to step 2 with round *n+1*.
4. Stop after **4 rounds** without approval. Show Vishnu the remaining disagreements side by side and let Vishnu decide.
5. After `APPROVED`:
   - Put every open **DECISION** to Vishnu, one question per decision, with the options and the recommendation. Record each answer in `docs/DECISIONS.md`.
   - Run `teacher` for the architecture lesson (`docs/learning/00-architecture.md`) and its checkpoint.
   - When Vishnu approves, mark the architecture **frozen at v1.0** in `docs/STATE.md`.

## Phase B: Build, one step at a time

For step *N* from `docs/architecture/BUILD_PLAN.md`:

1. **Build.** Run `builder` for step *N* only. It writes `docs/steps/step-<NN>-report.md`.
2. **Review.** Run `reviewer` in **step mode**. It writes `docs/reviews/step-<NN>-round-<k>.md`. If the verdict is `CHANGES_REQUIRED`, send that file back to `builder` and repeat. After 3 rounds, escalate to Vishnu.
3. **Teach.** Run `teacher` for step *N*. It writes `docs/learning/step-<NN>.md`. Then present its checkpoint questions and the "Your turn" exercise to Vishnu. Wait for Vishnu's answers and pass them to `teacher` to grade. Gaps get re-explained, not skipped.
4. **Gate.** Do not start step *N+1* until Vishnu types `next`. Then update `docs/STATE.md` and `docs/PROGRESS.md`. Suggest a commit message, and commit only when Vishnu says so.

## Build-first mode (active from 2026-12-04, D-002)

Vishnu chose to build the whole project first and learn it afterwards. While this mode is active, it replaces Phase B steps 3 and 4:
- **No teaching during the build.** Do not run `teacher` and do not ask checkpoint questions between steps.
- **No `next` gate.** After a step is APPROVED, record it, commit it locally (no push) and go straight to the next step.
- **Everything else stays:** one step at a time, the builder → reviewer loop (3 rounds, then escalate), Colab runs done by Vishnu, DECISIONS and change requests asked, no invented numbers, secrets rules.
- **Planning and review standards:** before each step, load `agent-skills:planning-and-task-breakdown` and give the builder a task checklist. Every subagent follows `docs/ENGINEERING_GUIDELINES.md` (Karpathy rules, plan and review standards).
- **Pauses are batched:** collect everything Vishnu must do (runs, accounts, decisions) into one numbered list. Keep a "Run queue" in `docs/STATE.md`.
- The prompt to start or resume this mode is `prompts/04-build-all.md`.

## Phase C: Learn (after Step 10)

Run `teacher` step by step, from `docs/learning/00-architecture.md` up to Step 10, at a beginner level (Vishnu knows random forest and gradient boosting only). Each lesson ends with a checkpoint that the teacher grades. `docs/learning/step-00.md` already exists.

## Hard rules

- **One step at a time.** Never build ahead of the approved step, and never merge two steps.
- **No invented numbers.** Every metric in any doc must come from a run whose command and output are in a step report. If something was not run, say so.
- **Heavy runs happen on Colab or Kaggle.** The builder prepares the script or notebook. Vishnu runs it and pastes the output back. Treat what Vishnu pastes as the source of truth.
- **Ask Vishnu first** before: adding a heavy dependency, using a paid API, changing an objective, changing the frozen architecture, or making any choice marked DECISION.
- **Architecture changes during the build** go through a *change request*:
  - `builder` stops and describes the problem;
  - `architect` proposes a change;
  - `reviewer` reviews it;
  - Vishnu approves it;
  - the change is logged in `DECISIONS.md`.
- **Secrets** (Kaggle token, LLM API keys, `VERIREASON_API_KEYS`, dashboard password) come only from environment variables or `.env`. `.env` is git-ignored. Never print or commit a secret.
- **Facts:** use `docs/PROJECT_BRIEF.md` §4 exactly. Never claim the dataset is Indian. Never say FREE-AI "requires" anything. Never claim novelty for things listed as prior art.
- **Not vibe coded:** every function has a reason recorded somewhere (a docstring, a step report or the lesson). Vishnu must be able to explain any file. If the teacher's checkpoint shows they can't, the step is not done.

## How to talk to Vishnu

- Be concise and structured. Use tables or a small diagram when they make something clearer.
- At each pause, say in one line which phase and step you are on, and what you need from Vishnu.
- Ask each decision as a direct question with 2–3 options and a recommendation.
