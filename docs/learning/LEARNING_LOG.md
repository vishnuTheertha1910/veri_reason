# Learning log

The `teacher` appends to this file after grading each checkpoint. Re-read any `gap` entries before the review or an interview.

| Date | Lesson | Question / exercise | Grade (solid / partial / gap) | Feedback | Follow-up done? |
|---|---|---|---|---|---|
| 2026-12-03 | 00-architecture | (lesson rewritten for beginner level: RF/GBM-first, running example "Ravi", simplified checkpoint) | — | — | — |
| 2026-12-03 | 00-architecture | Exercise (5-model table, by hand) | partial | Computed repayment history 3/5, existing debt 2/5, loan vs income 5/5, all correct. Then asked for the rest; the orchestrator gave the remaining answers (group agreement, gate result). Not done by him: income level, bureau score, other, groups, gate. | no |
| 2026-12-03 | 00-architecture | Q1, Q2, Q3 (Check yourself) | not answered | He asked for the answers and the orchestrator showed them (same as the lesson's answer block). No grade possible; nothing here shows he can explain them yet. | no |
| 2026-12-03 | 00-architecture | Explain-back: "Why don't we use a 100% agreement rule? What goes wrong for the customer?" Answer: "drops useful reasons and leaves out features" | partial | Core idea right: a too-strict rule throws away real reasons. Missing: the customer loses the one reason he can act on and its advice tip, and may get only a vague reason; 80% is the balance between "steady" and "useful". Small slip: the model still uses all features; only reasons are left out of the letter. | no |

**Re-teach note (lesson 00, 100% rule).** Think of 40 teachers marking one answer sheet. If you only accept a mark that all 40 agree on, you will throw away many correct marks because one teacher was slightly different. In Ravi's case at 100%, the letter keeps only "information from external credit sources" (he cannot change this) and drops "the size of the loan compared with your income" plus its tip "a smaller loan or a longer term can help". So he learns nothing he can act on. 80% keeps reasons that most good models agree on, without throwing away useful ones.

**Follow-up question.** At 80%, Ravi's letter has 3 reasons and 1 advice tip. At 100%, how many reasons and tips does it have, and which of the 3 reasons could Ravi actually do something about?

**Decision:** explain-back PASS with gap (partial, no gap-grade). Lesson-00 checkpoint overall is NOT shown in his own words yet (Q1-Q3 unanswered, exercise half done). Recommend: ask the follow-up, and have him answer Q3 (4 places that block protected columns) in his own words before the architecture is frozen.

- 2026-12-03 | step-00 | Lesson written (`docs/learning/step-00.md`, beginner level). Checkpoint (Q1-Q3 + "break line 193 of download.py" exercise) not yet answered.
- 2026-12-08 | 01-whole-project | Combined lesson written (`docs/learning/01-whole-project.md`, D-015): 9 parts, limitations, 15 viva questions, 5 check-yourself questions. Not yet answered or graded. Step 7 numbers shown as PENDING.
