# Prompt 4: build-first mode (build every step, learn afterwards)

Vishnu decided on 2026-12-04 (D-002) to build the whole project first and learn the components after. Paste the block below into a fresh session to start or resume the build.

```
Read CLAUDE.md (section "Build-first mode"), docs/STATE.md, docs/DECISIONS.md,
docs/ENGINEERING_GUIDELINES.md and docs/architecture/BUILD_PLAN.md.
The architecture is frozen at v1.0. We are in BUILD-FIRST MODE: build every
step from the current one to Step 10, with no teaching and no `next` gate
between steps.

Standards (every agent, every step):
- Karpathy rules (ENGINEERING_GUIDELINES §1): think before coding and state
  assumptions; simplest code that meets the acceptance criteria; surgical
  changes only; goal-driven: write `task -> verify: check` before coding and
  loop until the check passes.
- Planning (agent-skills:planning-and-task-breakdown, ENGINEERING_GUIDELINES
  §2): before each step, load that skill yourself and turn the step's
  BUILD_PLAN tasks into a short ordered checklist with acceptance criteria and
  checkpoints. Give that checklist to the builder.
- Building (agent-skills:incremental-implementation and
  agent-skills:test-driven-development): one task at a time, a test first or
  alongside, small fixture data first, then the full run.
- Review (agent-skills:code-review-and-quality, ENGINEERING_GUIDELINES §3):
  five axes, tests first, mutation experiment, severity labels, no
  rubber-stamping.
Subagents cannot load skills, so put the relevant rules in each prompt and
always pass the path docs/ENGINEERING_GUIDELINES.md.

Loop for each step N, in order (never two steps at once, never ahead):
1. PLAN: load agent-skills:planning-and-task-breakdown; write the checklist.
2. BUILD: run `builder` for step N only, with the checklist. It writes
   docs/steps/step-<NN>-report.md with every command and its real output.
3. (No orchestrator re-run: the builder and reviewer each run the checks.
   Re-run only if their outputs disagree. Builders run only the tests
   they touch while working, and the full suite once at the checkpoint.)
4. REVIEW: run `reviewer` in step mode -> docs/reviews/step-<NN>-round-<k>.md.
   If CHANGES_REQUIRED, send it to `builder`, re-verify, review again.
   After 3 rounds without APPROVED, stop and ask Vishnu.
5. RECORD: update docs/STATE.md and docs/PROGRESS.md (real numbers only),
   then commit the step with a clear message. Do not push.
6. Go straight to step N+1.

LEAN CREDIT POLICY (Vishnu, 2026-12-08)
- Run one review round per step. Run a second only if round 1 finds a
  BLOCKER or MAJOR. MINOR fixes are committed without re-review.
- Use the builder with model "sonnet" for routine tasks and re-checks. Use
  Opus for first reviews and tricky steps.
- Mutation tests: 3-5 mutants on the riskiest logic only.
- Reuse agents (SendMessage). Keep prompts short and point to files.

Only stop and ask Vishnu for:
- a heavy run (Colab/Kaggle): give the exact cells and the files to bring
  back, add it to the "Run queue" in STATE.md, and keep building the next
  step's code against small fixture data while you wait. A step whose full
  run is pending is "DONE-PENDING-COLAB", not done;
- anything needing his accounts or secrets (keys go in .env only; never ask
  him to paste a key in chat);
- a DECISION (DEC-15 after quotas are measured, DEC-11 in Week 6), a new
  heavy dependency, a paid API, or a change to the frozen architecture
  (change-request flow in CLAUDE.md);
- 3 failed review rounds.
When you stop, batch every open item for Vishnu into one short numbered list.

Hard rules that still apply: no invented numbers; secrets never printed or
committed; facts from PROJECT_BRIEF §4 only. Teaching happens after Step 10
(Phase C in CLAUDE.md), not during the build.
```
