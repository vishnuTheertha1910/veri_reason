# Project state

The orchestrator updates this file after every agent run. It is how a new session knows where to resume.

| Field | Value |
|---|---|
| Phase | B: Build (ready to start) |
| Architecture version | v1.0 (frozen; content = v0.4.1) |
| Architecture frozen | yes, 2026-12-03 |
| Architecture review round | 4 |
| Notes for later steps | README limitations (Step 10): the SQLite triggers only stop casual SQL edits of the audit log. Real tamper evidence needs a hash chain or WORM storage (Step 8 review). Step 8: send any LLMResult with non-None `error` (incl. `server_error`) to the template fallback (5xx review P-01). |
| Current build step | Step 6 building. Step 5 APPROVED + 5xx fix APPROVED; 400-letter runs in progress (Groq throttled at conservative defaults; Gemini 503 outage, auto-retry). Earlier: Step 4 code APPROVED (R3); real Rashomon run next, then Step 5 (load gated reasons from CURRENT.json["reasons_gated"]). Earlier: Step 4 (next). Steps 0–3: code APPROVED, DONE-PENDING-COLAB (no real data yet). Step 3 MINORs R2-01 (hash literal test) and R2-02 (allowed-numbers assert) to be added at the start of Step 4 |
| Step review round | Step 1: 3 (APPROVED; 3 MINOR open). Step 2: 2 (APPROVED; R2-01 MINOR: 2 boundary tests missing; R2-02 note for Step 6: "your income" in loan-size letters is an income_level alias) |
| Mode | BUILD-FIRST (D-002, 2026-12-04): no teaching or `next` gate until Step 10; resume with prompts/04-build-all.md |
| Teacher checkpoint | deferred to Phase C. step-00 lesson written, not answered. 00-architecture: PASS with gap |
| Waiting on | Vishnu: P2 Kaggle rules clause, P3 Kaggle token + 2 download runs, P4 Groq/Gemini keys + console limits (→ DEC-15), P5 GitHub remote + CI, P6 Colab run, P7 annotator name, P8 approve `six`; then step-00 checkpoint |
| Last updated | 2026-12-03 |

## History
| Date | Event |
|---|---|
| 2026-12-02 | Kit created. D-001 (access control) already decided. |
| 2026-12-02 | Added docs/ENGINEERING_GUIDELINES.md (Karpathy + planning + review standards). Phase A started: architect round 1. |
| 2026-12-02 | Architect round 1 done: v0.1, 46 tasks, 12 open DECISIONS. Reviewer round 1 started. |
| 2026-12-02 | Review round 1: CHANGES_REQUIRED (1 BLOCKER, 8 MAJOR, 4 MINOR, 2 SUGGESTION). Architect revising to v0.2. |
| 2026-12-02 | Architect v0.2: 15/15 findings accepted, 15 open DECISIONS (DEC-01, DEC-16 needed before Step 0). Reviewer round 2 started. |
| 2026-12-02 | Review round 2: CHANGES_REQUIRED (0 BLOCKER, 2 MAJOR). 13/15 R1 resolved. Architect revising to v0.3. |
| 2026-12-02 | Architect v0.3: R2-01, R2-02 accepted; plan ≈216 h; DEC-16 B = cut package B1–B11. Reviewer round 3 started. |
| 2026-12-02 | Review round 3: APPROVED (0 findings). Architecture v0.3 approved by reviewer; not frozen. Collecting DECISIONS. |
| 2026-12-02 | Vishnu answered 12 DECISIONS (DEC-11, DEC-15 deferred by design). Non-recommended picks: DEC-08 Groq, DEC-09 offline MiniCheck, DEC-10 templates only. Architect applying them as v0.4. |
| 2026-12-02 | Architect v0.4: decisions applied (incl. DEC-14), ≈211 h vs 245 h. DEC-11, DEC-15 open by design. Reviewer round 4 started. |
| 2026-12-02 | Review round 4: APPROVED (3 MINOR, fixed as v0.4.1). Teacher architecture lesson started. |
| 2026-12-02 | Teacher wrote docs/learning/00-architecture.md. Note for Step 4: ARCHITECTURE §5.4 vs §5.3 differ on unstable opaque families (generic vs dropped_unstable); builder must pin it with a gate test. |
| 2026-12-03 | Vishnu asked for beginner-level teaching (knows RF/GBM basics only). Teacher rewrote 00-architecture.md. DECISIONS.md DEC-16 buffer corrected 29 h → 34 h (matches BUILD_PLAN §2). |
| 2026-12-03 | Checkpoint: exercise half done by hand (correct); Q1–Q3 answers shown on request; explain-back graded PASS with gap. Vishnu typed `approve architecture`: **frozen at v1.0**. Changes now need a change request. |
| 2026-12-03 | Step 0 built. Vishnu installed Python 3.12.10 (venv from lock OK). Review: R1 CHANGES_REQUIRED (3 MAJOR), R2 CHANGES_REQUIRED (1 MAJOR, manifest integrity), R3 APPROVED. 29 tests, ruff clean. Groq key in Windows env is invalid (401). Teacher step-00 lesson started. |
| 2026-12-04 | Teacher wrote docs/learning/step-00.md. Vishnu switched to build-first mode (D-002): teaching moves to Phase C after Step 10. Prompt: prompts/04-build-all.md. |
| 2026-12-04 | Step 1 built (data load, EDA, features, 14 aggregates, split, XGBoost grid, policy). Review R1 and R2 CHANGES_REQUIRED, R3 APPROVED. 83 tests, ruff clean. D-003 and D-004 recorded. All real-data numbers pending the Kaggle download (P3). |
| 2026-12-04 | Step 2 built (taxonomy: 132 features → 13 families; proxy audit; recoverability). Review R1 CHANGES_REQUIRED (1 BLOCKER: rare protected classes), R2 APPROVED. 135 tests. Education unsayable by default (Vishnu to confirm). Sign-off (a)(b)(c) pending Vishnu. |
| 2026-12-05 | Step 3 built (SHAP family grouping with additivity guard, schemas with provenance, ungated engine, unsayable audit). Builder hit the usage limit once; resumed with files verified. Review R1 CHANGES_REQUIRED (2 MAJOR), R2 APPROVED. 168 tests. Stray reviewer backup `tmp_e.bak` in the Git install root, for Vishnu to delete. |
| 2026-12-05 | Step 4 built; review R1 CHANGES_REQUIRED (2 MAJOR, incl. R1-01 bootstrap CI method = DECISION for Vishnu, unanswered). Session ended mid-fix: Step 4 builder fixes R1-02..R1-07 not confirmed. |
| 2026-12-05 | Kaggle data downloaded locally. Real runs on Vishnu's PC: `data.load` (rows: application 307,511; bureau 1,716,428; previous 1,670,214; installments 13,605,401; peak RSS 3,595.8 MB; 11.6 s; log results/runs/step01_load.log) and `data.eda` (target_rate 0.0807; DAYS_EMPLOYED anomaly 55,374; split check peak 2,849.5 MiB; log results/runs/step01_eda.log). **D-004 trigger fired:** false underpaid share 0.9975, underpaid Spearman 0.102 (late Spearman 0.999). Change request CR-01 started (architect). Features/training paused until CR-01 is decided. |

## Run queue (things only Vishnu can do)
| # | Item | For | Status |
|---|---|---|---|
| P2 | Kaggle rules clause | Step 0 | open |
| P3 | Kaggle token in `.env`, run the download twice, paste outputs and MANIFEST.json | Step 0 → blocks Step 1 full run | DONE 2026-12-05 (run locally; 5 files sha256 verified on rerun). Vishnu must rotate the token: it was shown in a tool output |
| P4 | New Groq key and Gemini key in `.env`; console limits; run `scripts\check_llm_limits.py` | Step 0 → DEC-15, Step 5 | open |
| P5 | GitHub repo created; push; CI result | Step 0 | open |
| P6 | Run notebooks/00_colab_setup.ipynb on Colab, paste Python version, RAM and pytest | Step 0 | open |
| P7 | Name the second annotator | Steps 6–7 | open |
| P8 | Approve `six` dependency | Step 0 | open |
| P9 | Run notebooks/01_eda.ipynb then 02_train.ipynb on Colab, paste outputs listed in docs/steps/step-01-report.md | Step 1 real numbers | open (needs P3) |
| P10 | Run notebooks/03_audit.ipynb, paste outputs listed in docs/steps/step-02-report.md | Step 2 real numbers | open (needs P9) |
| P12 | Run notebooks/04_reasons.ipynb, paste outputs listed in docs/steps/step-03-report.md | Step 3 real numbers | open (needs P10) |
| P13 | Push the Step 6 commit, then run notebooks/06_verifier.ipynb on Colab (T4); paste the outputs listed in docs/steps/step-06-report.md | Step 6 MiniCheck | open |
| P14 | Delete stray files `C:\Git\tmp_pipe_backup.py` and the Git-root `tmp_e.bak` | housekeeping | open |
| P11 | Taxonomy sign-off (a) sayable flags (b) coarse labels (c) REGION_RATING in `other`; education sayable? | Step 2 | open |
