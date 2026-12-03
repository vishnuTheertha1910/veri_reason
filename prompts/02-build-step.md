# Prompt 2: Phase B, build one step (paste once per step)

Replace `<N>` with the step number, starting with 0.

```
Read CLAUDE.md and docs/STATE.md. The architecture is frozen. Run step <N>
of docs/architecture/BUILD_PLAN.md through the Phase B loop:

1. Run `builder` for step <N> only. Code goes in small pieces, each with its
   own test; use small data first, then the full run. It writes
   docs/steps/step-<NN>-report.md. If it needs a DECISION or hits a design
   problem, stop and ask me.

2. Run `reviewer` in step mode. It runs the tests and ruff itself and writes
   docs/reviews/step-<NN>-round-<k>.md. If the verdict is CHANGES_REQUIRED,
   send the review to `builder` to fix, then review again. Stop after 3 rounds
   and ask me.

3. If any run needs Colab or Kaggle, give me the exact cells to run and the
   files to bring back. Wait for my pasted output. Do not fill in numbers.

4. Once the step is approved, run `teacher` for the step-<NN> lesson. Show me:
   - the lesson path;
   - the 3 checkpoint questions;
   - the "Your turn" exercise.
   Then wait for my answers.

5. Send my answers to `teacher` to grade. If the result is RETRY, re-teach
   the gaps and ask again.

6. On PASS, update docs/PROGRESS.md and docs/STATE.md, suggest a commit
   message, and wait. I will type `next` to move to step <N+1>, and say
   "commit" if I want it committed.
```
