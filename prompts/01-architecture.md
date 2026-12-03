# Prompt 1: Phase A, architecture (paste into Claude Code)

```
Read CLAUDE.md, docs/PROJECT_BRIEF.md, docs/DECISIONS.md and docs/STATE.md. Then run Phase A, the architecture loop, exactly as CLAUDE.md describes it.

1. Run the `architect` subagent. Tell it to design the full architecture from
   docs/PROJECT_BRIEF.md and write:
   - docs/architecture/ARCHITECTURE.md
   - docs/architecture/DATA_PLAN.md
   - docs/architecture/BUILD_PLAN.md
   It must cover datasets, feature engineering, the training pipeline, the
   30+ model set, the reason engine and stability gate, the writer, the
   verifier, error injection, the evaluation, the FastAPI service with SQLite
   audit log, the Streamlit dashboard, configs, tests, CI and Docker.

2. Run the `reviewer` subagent in architecture mode, round 1. It writes
   docs/reviews/architecture-round-1.md.

3. While the verdict is CHANGES_REQUIRED, send the review file back to
   `architect` to revise. It must answer every finding in its Review response
   table. Then run `reviewer` again with the next round number. Stop after
   4 rounds and show me the remaining disagreements.

4. After every agent run, update docs/STATE.md and give me one status line:
   the round number, the verdict, and the findings count by severity.

5. When the reviewer APPROVES:
   a) Show me a 10-line summary of the architecture and what changed across
      the review rounds.
   b) Ask me each open DECISION one at a time, with the options and the
      recommendation. Record my answers in docs/DECISIONS.md.
   c) Run `teacher` for the architecture lesson (docs/learning/00-architecture.md).
      Then show me its checkpoint questions and "Your turn" exercise, and wait
      for my answers.

Do not write any application code in this phase. Do not freeze the
architecture until I say "approve architecture".
```
