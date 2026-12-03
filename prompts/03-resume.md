# Prompt 3: resume in a new session

Use this when you open a new Claude Code session, or after a long break.

```
Read CLAUDE.md, docs/STATE.md, docs/PROGRESS.md and docs/DECISIONS.md, and the
latest files in docs/reviews/, docs/steps/ and docs/learning/.

Tell me, in 5 lines or fewer:
- the phase and step we're on;
- what was last completed;
- what we're waiting on;
- any open decision, or any review finding not yet fixed.

Then continue from exactly that point, following CLAUDE.md. Do not redo
finished work.
```

## Useful one-liners

- **Explain a file:**
  `Ask the teacher to explain verireason/reasons/gate.py line by line, with a worked example using our real data.`
- **Quiz before the review or an interview:**
  `Ask the teacher for 10 interview questions across all finished steps, one at a time. Grade each answer and log it in LEARNING_LOG.md.`
- **Challenge a choice:**
  `Ask the reviewer to argue against decision D-00X and suggest the strongest alternative. Don't change anything.`
- **Change request:**
  `The builder hit <problem>. Run the change-request flow from CLAUDE.md: architect writes CR-<nn>.md, reviewer reviews it, then ask me.`
