# Engineering guidelines (all agents)

Vishnu asked (2026-12-02) that every agent follows these three sets of rules on top of `CLAUDE.md`. Where they conflict with `CLAUDE.md` or an agent file, `CLAUDE.md` wins.

---

## 1. Karpathy-style coding guidelines

These bias toward caution over speed. For trivial tasks, use judgment.

**Think before coding.** Don't assume, and don't hide confusion.
- State your assumptions explicitly. If unsure, ask (via the orchestrator).
- If there are several interpretations, list them. Don't pick one silently.
- If a simpler approach exists, say so, and push back when warranted.
- If something is unclear, stop and name what is confusing.

**Simplicity first.** Write the minimum that solves the problem.
- No features, abstractions, "flexibility" or configurability beyond what was asked.
- No error handling for impossible scenarios.
- If 200 lines could be 50, rewrite it. Would a senior engineer call it overcomplicated?

**Surgical changes.** Touch only what you must.
- Don't "improve" adjacent code, comments or formatting, and don't refactor what isn't broken.
- Match the existing style.
- Remove only the orphans your own change created. Mention pre-existing dead code; don't delete it.
- Every changed line must trace to the request.

**Goal-driven execution.** Define success criteria, then loop until they are verified.
- "Add validation" means: write tests for invalid inputs, then make them pass.
- "Fix a bug" means: write a test that reproduces it, then make it pass.
- For multi-step work, write the plan as `step → verify: check`.

**CI parity** (added 2026-12-08, after two CI failures in Step 9).
- Any test that reads `data/`, `artifacts/` or uncommitted `results/` must either build its own fixture (in `tmp_path`, or under `tests/fixtures/`) or carry the `data` marker. CI starts from a clean clone and has none of these folders.
- Any new dependency a test imports must be in an extra that `.github/workflows/ci.yml` installs.
- Before reporting a step as done, run the CI command in a clean clone: `scripts/ci_check.sh`, which is also the git pre-push hook.

---

## 2. Planning standard (from the `planning-and-task-breakdown` skill)

This applies to the `architect` writing `docs/architecture/BUILD_PLAN.md`. In this project, `BUILD_PLAN.md` is the task list; there is no `tasks/todo.md`.

- **Dependency graph first.** Show what depends on what, and build bottom-up.
- **Slice vertically where possible.** Each task leaves something working and testable end to end.
- **Each step (Steps 0–10) is split into tasks** using this format:
  ```
  #### Task <step>.<n>: <short title>
  Description: one paragraph.
  Acceptance criteria: 1–3 specific, testable bullets.
  Verification: test command(s) | local or Colab run | manual check.
  Dependencies: task ids or "None".
  Files likely touched: paths.
  Size: XS | S | M  (L must be split; XL is never allowed)
  ```
- **No task touches more than about 5 files.**
- **A checkpoint after every 2–3 tasks:** tests pass, ruff is clean, and the step's demo command works.
- **High-risk work goes early** so it fails fast (for example, the Colab RAM fit and the stability study).
- **Risks and open questions** are listed explicitly; open questions become DECISIONS for Vishnu.

---

## 3. Review standard (from the `code-review-and-quality` skill)

This applies to the `reviewer` in both modes.

- **Five axes on every review:** correctness, readability and simplicity, architecture, security, performance (including Colab RAM and time).
- **Severity mapping:** skill *Critical* = `BLOCKER`, *Required* = `MAJOR`, *Optional/Consider* = `SUGGESTION`, *Nit* = `MINOR`. The reviewer file keeps the project's labels.
- **Lead with what matters.** Correctness and security first, then structure and missed simplifications, then everything else. One structural problem *is* the review.
- **Propose the move, not just the problem.** Name the concrete restructuring (delete a layer, replace conditionals with a typed model, reuse the canonical helper).
- **Check a finding against the callers, guards and tests before reporting it.** Zero findings is a valid result; never invent one.
- **Step mode: review the tests first.** Check whether they would catch a regression by experiment: invert one condition in a copy of the code, run the suite, then restore. A mutation that stays green is a finding that names the missing test.
- **Dependencies:** prefer the standard library and what is already in the stack. Every new dependency needs a one-line reason and Vishnu's OK if it is heavy.
- **No rubber-stamping, no softening.** Quantify problems where possible.
