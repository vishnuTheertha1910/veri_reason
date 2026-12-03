# Review: architecture, round 3
Verdict: APPROVED
Summary: v0.3 resolves R2-01 and R2-02, and with them the two R1 findings that were only partly resolved (R1-03, R1-09). The hours arithmetic now checks out exactly. DEC-16 offers three feasible, sized options. Calibration is ordered and enforced in code. Moving the dev injectors creates no dependency or leakage problem. No new BLOCKER or MAJOR issues.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-03 | resolved | The θ pool is now the dev injections plus the dev-partition letters that were adjudicated clean. Template letters are explicitly excluded (ARCHITECTURE §6.3, line 798). False alarms are defined only by specificity and adjudication (§7.1). |
| R1-09 | resolved | 3 h of teaching per step, plus 13.5 h of Vishnu's manual work, are now in the hours table. Buffers are spread through the plan. DEC-16 must be answered before Step 0. |
| R2-01 | resolved | The arithmetic is verified: the step totals sum to 216 h (build 183 h plus 33 h of teaching), and B1–B11 sum to 28.5 h, giving 187.5 h. Buffers are A 29 h (11.8%), B 22.5 h (10.7%) and C 24 h (10%). The A week plan adds up to 239.5 h, with the 5.5 h of slack in Weeks 1–2 as stated. Every cut item names the objective it weakens and how. B is mandatory if A or C cannot be confirmed honestly, and it must be recorded in DECISIONS.md before Step 0. A rule stops item swaps from shrinking the package (the total saved must stay at least 27 h). All three options are now feasible, so deferring the choice to DEC-16 is acceptable. |
| R2-02 | resolved | Task 7.1 runs four ordered sub-steps: (1) adjudicate dev letters, (2) tune and freeze θ, (3) re-verify the eval partition, (4) sample and adjudicate failures. The order is enforced in code: `freeze_theta` requires `dev_adjudication.csv`, and `sample_failures` raises on a `verifier_version` other than the frozen one, with a guard test that includes `v-prov`. Task 6.5 verdicts are marked provisional and are never reported. |

## Checks on the v0.3 changes (no finding)
- **Moving the dev injectors (Task 6.6) is sound:**
  - 6.6 depends on 6.5, and the dev partition already exists from 5.3;
  - 7.1 depends on 6.6, so θ tuning now has its inputs before it runs;
  - source letters are restricted to the dev partition, with a test;
  - injections whose source letter turns out to be erroneous are dropped in 7.1 step 1;
  - test injections (7.2) come only from eval-partition letters that pass the *frozen* verifier;
  - θ never sees eval, test or human-set data;
  - dev and eval partitions are split by applicant, so the same applicant cannot appear in both.
- **The B1–B11 interactions are stated:**
  - B10, if it drops the open model, forces B5, because there is then no rewriter, and the plan says so;
  - B5 requires dev and test template sets that do not overlap, which keeps some held-out distance;
  - B4 keeps `apply_schema` for batch use, so no shared feature code is orphaned;
  - B6 and B9 only widen confidence intervals, and do not bias the numbers;
  - B11 is honestly labelled as weakening the "understand" goal, and the teacher checkpoint still gates each step;
  - none of the cuts touches the "never cut" list.
- **The three documents agree:** ARCHITECTURE §6.3, §7.1, R13 and DEC-16, BUILD_PLAN §2 and §4, and the DATA_PLAN artefact table (`dev_adjudication.csv`, `adjudication.csv` with `verifier_version`, `theta_tuning.csv`).
- **The plan format meets ENGINEERING_GUIDELINES §2:**
  - 6.6 and 7.1 each have 1–3 acceptance criteria, a verification, dependencies, at most 5 files and a size of M or smaller;
  - checkpoint 6-B follows 6.6 and checkpoint 7-A follows 7.2.

## Findings
None.

## Commands run
Not applicable (architecture mode). The hour totals were checked by hand-summing the BUILD_PLAN §2 and §4.2 tables, as given above.
