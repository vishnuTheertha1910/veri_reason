# Review: architecture, round 1
Verdict: CHANGES_REQUIRED
Summary: The design is mostly sound. It traces to O1–O10, keeps validation and test apart, groups SHAP in margin space with an output_margin additivity check, and handles D-001 correctly. One taxonomy error would make letters false. Seven MAJORs weaken the headline test, the verifier evaluation, feasibility on the free tier, O3 and the service. All are fixable without restructuring the system.

Reviewed: `docs/architecture/ARCHITECTURE.md` v0.1, `DATA_PLAN.md` v0.1 and `BUILD_PLAN.md` v0.1, against `PROJECT_BRIEF.md`, `DECISIONS.md` (D-001), `CLAUDE.md` and `ENGINEERING_GUIDELINES.md` §1–§3. No earlier rounds exist.

## Findings

### R1-01 [BLOCKER] Two taxonomy mappings make letters state false reasons
Where: ARCHITECTURE C5 YAML example (line 226), the families table (line 246) and §5.4 (line 674); DATA_PLAN §3.1 (line 94).
Problem:
- **Social-circle defaults are mapped to the applicant's own repayment record.** `repayment_history.features` includes `"^DEF_.*_SOCIAL_CIRCLE$"`. In `HomeCredit_columns_description.csv`, `DEF_30/60_CNT_SOCIAL_CIRCLE` count how many people in the client's *social surroundings* defaulted. They describe other people, not the applicant. If the gate keeps this family, the letter says "your record of repaying past loans on time" when the model was reacting to the applicant's acquaintances. That breaks the "faithful" property in the pitch. It is also a guilt-by-association reason that a lender could not defend.
- **The opaque bureau score can fall back to "details in your application".** `credit_bureau_score` (EXT_SOURCE_1/2/3) has `coarse_group: application_profile`, whose label is "details in your application". §5.3 lets an unstable family fall back to its coarse group, and §5.4 says opaque families "are still gated". So an applicant whose real driver is an external score, which is the most common case according to brief §4, can be told the problem was the details in their application. §5.4 claims "coarse wording is still faithful: the group contains the true family", but here the group label does not describe the family. The same happens to `other`.
Fix:
1. Move `DEF_*_SOCIAL_CIRCLE` and `OBS_*_SOCIAL_CIRCLE` to `other` (unsayable), or drop them in `dropped_columns` and record the reason. Add a taxonomy test asserting that no `*_SOCIAL_CIRCLE` column is in a sayable family.
2. Opaque families skip the coarse level. If an opaque family fails the gate, it goes to `generic`. Implement this in `apply_gate` and add a gate test: "opaque family unstable → generic, never coarse".
3. Add a Step 2 acceptance criterion: Vishnu signs off that every coarse-group label is a true description of every member family. This sits alongside the existing `sayable` sign-off.
4. Put `REGION_RATING_CLIENT*` in the same Step 2 sign-off. "Where you live" is a classic geographic proxy, and Vishnu should decide whether it is sayable.
Interview risk: "Your letter told a customer they had a poor repayment record because their friends defaulted." That ends the faithfulness story on the spot.

### R1-02 [MAJOR] The pre-registered headline test is underpowered on the L side and over-confident on the U side
Where: ARCHITECTURE §1.4 (lines 61–66), §7.3 (lines 796–798, 808) and §7.4.
Problem:
1. **The L side has only about 37 letters.** The rule compares U against `L_human` "for the default writer". The human set has 75 natural letters split "half from each writer", so the default writer has about 37. Wilson arithmetic (run by me) gives an upper bound of 0.094 for 0/37 and 0.177 for 2/37. The verdict is therefore decided almost entirely by sample size, not by the LLM. "The default writer" is also never defined.
2. **The U side's Wilson interval measures the wrong uncertainty.** U's Wilson interval over about 9.2k applicants is tiny: about ±0.009 at U = 0.30. But U's real uncertainty comes from the finite Rashomon sample. With M = 40, the standard error of P[i,f] at 0.8 is 0.063, so many families sit within one standard error of τ. U also depends heavily on the ε, τ and perturbation choices. A Wilson interval over applicants treats a design-dependent estimate as if it were precise.
3. **The choice between U and U1 is unconstrained.** U (any of the top-3 unstable) is the variant that favours the claim. The rule should say why it is the right comparison: L also counts a letter as wrong for any misstatement.
Fix:
- Spend all 75 natural human-set letters on the default writer, and name it in config (for example `eval.default_writer: gemini`). Report the second writer from `L_verifier` with adjudication (R1-03) instead.
- Compute U_ci by a bootstrap over Rashomon members: resample M models with replacement, then recompute P and U, 1,000 times. Replace the Wilson interval for U with this.
- Pre-register (τ = 0.8, ε = 0.005, DEC-06 = B) as the primary setting. Report the verdict at every τ in the sweep and at every ε in the sensitivity table. If the verdict flips inside that grid, say "sensitive to settings".
- Keep the non-overlap rule. Optionally add a bootstrap CI of U − L_human.
Interview risk: "Your 'supported' verdict compares a 9,000-sample interval with a 37-sample interval, and the 9,000-sample one ignores model noise."

### R1-03 [MAJOR] The false-alarm rate is undefined or zero by construction, and the model check will flag polite boilerplate
Where: ARCHITECTURE §6.4 (lines 734 and 751), §6.3 (lines 720–722), §6.2 R2/R5 (lines 709 and 712) and §7.2; BUILD_PLAN Task 7.3.
Problem:
- **The clean set is undefined.** §6.4 builds injections from letters that pass the verifier, and reserves "400 clean letters for the false-alarm rate". If "clean" means "passed the verifier", the false-alarm rate is 0 by construction. If it means "natural letters", some of them contain real errors, so their failures are not false alarms. The only human-labelled clean letters are the roughly 70 natural letters in the human set.
- **θ has no clean dev data.** θ is "tuned on the dev injection split", but tuning a threshold needs clean dev letters as well as injected ones, and none are specified.
- **The design invites predictable false alarms:**
  - The model check scores every sentence against a grounding document made only of reason sentences, tips and the decision and grievance boilerplate. LLM courtesy sentences such as "Thank you for your interest in Example Finance" are unsupported by that document, so they fail at θ = 0.5.
  - R5 counts number words from zero to twenty, so "one of the main factors" or "three main factors" fail R5.
  - R2 makes every coarse-group alias illegal unless that group is stated. A natural sentence such as "your credit history shows late payments", next to a specific `repayment_history` reason, therefore fails as `invented_family`.
- **Why it matters.** These false alarms push up the fallback rate. They also inflate `L_verifier`, which is reported next to the headline.
Fix:
1. Define false alarms in two parts:
   - (a) human-labelled clean natural letters from the human set, which give the verifier's specificity with a Wilson CI;
   - (b) Vishnu adjudicates every natural-letter verifier failure, or a seeded sample of 100 per writer, as a true error or a false alarm. Report the precision of the verifier on natural letters, and an adjudicated `L_verifier_adj`.
   - Drop the "400 clean" set, or define it explicitly as a sample of natural letters that has been human-checked.
2. Tune θ on a dev pool of clean letters (adjudicated natural letters plus template letters) together with the dev injections.
3. Scope the model check to sentences that contain a reason alias, a tip or advice cue, or a causal or hedging cue. Alternatively, add a fixed courtesy-sentence list to the grounding document. State which one is used.
4. In R5, exclude the count of stated reasons, or exclude the phrase "one of". Add a test case for "one of the main factors".
5. In R2, either allow the coarse-group alias of a stated family's own group, or tell the writer prompt never to use group words. Then add a test for that case.

### R1-04 [MAJOR] An omitted second or third reason is neither checked nor injected
Where: ARCHITECTURE §6.2 R1 (line 708) and §6.4; brief §3 ("correct families present, top reason present") and the prompt rule (1) "mention every reason".
Problem: R1 checks only `w.reasons[0]`. A letter that leaves out stated reason #2 or #3 passes R1. R7 catches the omission only if the LLM still lists that reason in `families_cited`, which an LLM that dropped it will usually not do. No injection type covers this case, so the gap is also invisible in the recall table. The brief's rule list asks for "correct families present", which the design does not implement.
Fix: Generalise R1 to `missing_reason`, which fails if any stated reason has no alias in the text, and keep the detail field "top" or "non-top". Add the injection type `omitted_secondary_reason` to the dev and test splits, and add it to the human guidelines.

### R1-05 [MAJOR] The LLM-rewritten test injections have thin label checking and can introduce unintended errors
Where: ARCHITECTURE §6.4 (line 749); BUILD_PLAN Task 7.2.
Problem:
- **The spot-check is too small.** "Vishnu spot-checks 20" of 400 rewrites is 2.5 per type. Types such as `hedging` and `causal_overclaim` are exactly where an LLM may under- or over-apply the error.
- **Unintended errors inflate recall.** A rewrite can also add a second, unintended error, for example a number. A catch by R5 is then credited as recall for `hedging`.
- **Recall is wrong in both directions.** Wrongly labelled items deflate recall, and items with an accidental extra error inflate it. Neither is measured.
- **It adds an LLM the brief rules out.** The rewriter is a third LLM, but brief §2 lists "More than 2 LLMs" as a non-goal. ARCHITECTURE §1.3 quietly narrows this to "at most 2 LLM writers".
Fix:
- Use a stratified spot-check of at least 5 per type (40 in total). Report the label precision per type, and report recall only on types whose label precision is at least 0.8, or with that caveat.
- Report recall both as "caught by any check" and as "caught by an expected check" (from the §6.4 table).
- Put the third-LLM question to Vishnu explicitly inside DEC-10. Option C, hand-written errors only for the test split, avoids it entirely.

### R1-06 [MAJOR] The free-tier LLM call budget can stall the serial build at Step 5
Where: ARCHITECTURE R3 (line 1022) and §8.6 (line 958); BUILD_PLAN Tasks 0.5, 5.5, 7.2 and 8.5 (`--replay 500`) and §2.
Problem:
- **The free tier may allow only 20 requests a day.** Third-party reports from 2026 put the Gemini Flash free tier at about 20 requests per day (RPD), with Flash-Lite at about 500. Google's docs only point to AI Studio for the numbers (see the sources below).
- **The planned calls do not fit.** At 20 RPD, 1,000 letters take 50 days, and even the 300-letter floor takes 15 days.
- **Other LLM calls are not budgeted against the quota:**
  - the 400 test-injection rewrites;
  - the 100-request benchmark;
  - a 500-request replay that populates the dashboard.
- **Step 5 cannot close in time.** Step 5 cannot close until 5.5 finishes, and the one-step-at-a-time rule means Step 6 cannot start before then. Task 0.5 measures the quota on day 1, which is right, but the plan has no rule for what happens next.
Fix:
- Add an LLM call budget table to BUILD_PLAN: purpose, provider, calls, retries, and days at the measured RPD.
- Add a decision rule to Task 0.5: if the measured RPD × available days is less than the total, Vishnu chooses among a Flash-Lite model, a paid tier (a paid API needs Vishnu's OK), or the Colab open writer as the default writer.
- Make `--replay` use template mode or the open writer.
- Let 5.5 close at the 300 floor, with generation continuing in the background as a DEC-12-style exception that Vishnu approves.

### R1-07 [MAJOR] The proxy audit skips categorical features and flags by rank, not by strength
Where: ARCHITECTURE C7 algorithm (lines 303–306); BUILD_PLAN Task 2.2.
Problem:
- **Categorical features are never tested against numeric protected attributes.** Spearman runs on numeric pairs, and MI covers only *categorical protected* attributes. Pairs such as `NAME_INCOME_TYPE` against `DAYS_BIRTH`, where "Pensioner" is the textbook age proxy, are never tested pairwise. The same goes for `OCCUPATION_TYPE` against `CODE_GENDER`, which is numeric against categorical in the other direction.
- **MI flags by rank.** "Top 10 by MI" flags exactly 10 features whatever their strength, so it can flag noise. O3's "done when" requires the audit to report "which remaining features correlate strongly", and this table cannot answer that.
Fix:
- Fill all four type combinations:
  - numeric × numeric: |Spearman ρ|;
  - categorical × numeric: correlation ratio η, or `mutual_info_regression` with `discrete_features`;
  - numeric × categorical: MI;
  - categorical × categorical: Cramér's V.
- Flag on absolute thresholds kept in config, for example ρ, η or V ≥ 0.3, and normalised MI ≥ a configured value.
- Keep top-k only as a display column.
- Add a planted categorical proxy to the test.

### R1-08 [MAJOR] The `features` input path silently treats missing fields as NaN and skews training against serving
Where: ARCHITECTURE §8.1 (lines 825–845) and C2.
Problem:
- **The caller has to compute engineered features.** `features: dict[...]` is the model-feature vector after engineering. A caller must therefore send `CREDIT_INCOME`, the 14 history aggregates and the `DAYS_EMPLOYED_ANOM` flag.
- **Missing keys silently change the decision.** "Missing feature keys become NaN". A caller that sends raw `AMT_CREDIT` and `AMT_INCOME_TOTAL` but not the ratio gets a different PD and decision, with no error.
- **Out-of-range values pass through.** A raw `DAYS_EMPLOYED = 365243` is not mapped to NaN, so training and serving diverge.
- **The audit row cannot detect it.** Nothing in the audit record would show that it happened.
Fix:
- The API accepts *raw application fields* plus the aggregates. The service calls the same `build_application_features` used in training, so the ratios and the anomaly fix are computed in one place.
- Add a test that the service and the batch run produce the same feature vector for 100 test rows.
- Declare `required_features` in config and return 422 if any is missing. Record `n_missing_features` in the audit row.
- Alternatively, restrict the public API to `applicant_id` for the prototype and state that limitation.
Interview risk: "How do you prevent train/serve skew?" is a standard question, and the current answer is "we don't".

### R1-09 [MAJOR] The learning half of the goal is budgeted at about 9% of the hours
Where: BUILD_PLAN Conventions (line 9) and §2.
Problem:
- **The time allowed is far below what the teaching protocol needs.** The brief makes "understand every step well enough to defend it without notes" equally important to building. The plan gives the teacher checkpoint 1.5 h per step, which is 16.5 h of 180. The protocol has the teacher write a lesson, run a checkpoint, set a "Your turn" exercise, grade it, and re-explain any gaps. Concepts such as TreeSHAP, the Rashomon effect, Wilson intervals and κ realistically take 3–4 h per step.
- **The difference uses up the buffer.** The shortfall is about 20–25 h, close to the entire 30 h buffer. The 30 h/week assumption is itself UNVERIFIED.
Fix:
- Budget 3 h per step for teaching, and recompute the schedule.
- If the total exceeds the hours Vishnu confirms, move cuts 3–6 of §4 ahead of the build now, not in Week 7.
- Spread the buffer: about 5 h after Step 4 and about 5 h after Step 7, with the rest in Week 7. External waits (quota, labels) land mid-plan, not at the end.

### R1-10 [MINOR] Schema and spec inconsistencies that will break at build time
Where: ARCHITECTURE C11, §8.3, §8.4 and §8.6; BUILD_PLAN Task 3.3.
Problem:
1. `StatedReason.stability: float` is not Optional, but Task 3.3 emits `stability=None` before the gate exists, so Pydantic will reject it.
2. `applicant_id TEXT NOT NULL` has no value for requests on the `features` path.
3. Dashboard panel 1 filters on `mode='llm'`, but the audit table has no `mode` column.
4. `HEALTHCHECK curl /health` will fail on `python:3.12-slim`, which does not ship curl.
Fix:
1. Make the field `stability: float | None`, or let Task 3.3 write P = 1.0 with level "specific" and say so.
2. Add a generated `request_ref` and make `applicant_id` nullable.
3. Add a `mode TEXT` column.
4. Use `python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"`.

### R1-11 [MINOR] A lock file frozen from the Colab environment will not install in CI or on Windows
Where: ARCHITECTURE §9 Environment and §10 ("CI installs from the lock file"); BUILD_PLAN Task 0.4.
Problem: `pip freeze` on Colab captures hundreds of Colab-only pins: `google-colab`, TensorFlow, CUDA wheels and so on. CI on ubuntu and Vishnu's local Windows 11 machine cannot install that set reliably. The plan also never mentions Windows, although that is the local platform. Examples are the `~/.kaggle` path and `chmod 600`, and the `-v ./artifacts` mount syntax used under PowerShell.
Fix: Generate the lock from `pyproject.toml` only, for example with `pip-compile` or `uv pip compile`, and install it on Colab with `pip install -e . -c requirements-lock.txt`. Add one line to the Step 0 report: "local OS = Windows 11; commands verified in PowerShell/Git Bash".

### R1-12 [MINOR] Human-evaluation biases that are not stated
Where: ARCHITECTURE §7.3.
Problem:
- **Vishnu is not a blind annotator.** He writes the rules and the injection definitions and reviews the rewrites, so he can recognise injected items.
- **Precision does not carry over to real traffic.** Verifier precision against humans is computed on a set with about 50% prevalence, and that number does not transfer to natural traffic, where errors are rare.
Fix:
- State the annotator bias in the README.
- Report κ for the teammate against the consensus as well as for Vishnu.
- Report verifier precision on the natural subset separately from the mixed set.

### R1-13 [MINOR] Language support is built before it is needed
Where: ARCHITECTURE C11, `LetterRequest` and `Letter` (`Literal["en","hi","te"]`, `label_local`, `label_hi`).
Problem: The stretch language (DEC-11) is undecided and may be cut, yet three schemas carry `hi`/`te` from day one. This goes against Karpathy's "no flexibility beyond what was asked".
Fix: Use `Literal["en"]` until Task 5.6. Add the chosen language only if DEC-11 is A or B.

### R1-14 [SUGGESTION] Call the model set what it is, and use the tuning grid for free
Where: ARCHITECTURE §4.5.
Problem:
- **ε will probably filter nothing.** Seed plus small subsample/colsample jitter around one tuned configuration probably keeps all 40 candidates within ε = 0.005. The "Rashomon set" is then really a retraining-noise set, and the instability is a lower bound. An interviewer who knows Rashomon sets will say so.
- **Some members already exist.** The 12 tuning-grid models are already trained, and those within ε of the best are near-equally-accurate models with different hyperparameters.
Fix:
- Report how many candidates ε actually excluded.
- Describe the set as "retraining variation".
- Add a sensitivity run that computes P using the in-ε grid models. This costs only `pred_contribs` on about 9.2k rows per model.
- Also document whether a model that *approves* applicant i still contributes its top-k to P[i,f]. The current design says yes; state it as a choice.

### R1-15 [SUGGESTION] Name the TreeSHAP variant, and slim the Docker image
Where: ARCHITECTURE C6 and §8.4.
Problem and fix:
- **TreeSHAP variant.** `pred_contribs` computes path-dependent (tree-path) TreeSHAP with no background dataset, the same as `shap.TreeExplainer`'s default with no data. Say so in C6, because "which TreeSHAP?" is a likely question. Optionally, run a one-off Colab cross-check against `shap.TreeExplainer` on 100 rows, not as a project dependency.
- **Docker image size.** The standard Linux `xgboost` wheel pulls in `nvidia-nccl-cu12`, which is hundreds of MB. The XGBoost docs offer `xgboost-cpu` with a much smaller footprint, and the service only does CPU inference.

## Deviation checks and spot-checks (no finding unless noted)
| item | result |
|---|---|
| Python 3.12 instead of 3.11 (DEC-01) | **Accepted.** XGBoost 3.3.0 notes say "Bump the minimum supported Python version to 3.12" (released 17 Jun 2026). Google's runtime FAQ lists the Colab 2026.01 runtime with Python 3.12.12. The question is correctly raised as a DEC rather than decided by the architect. |
| `pred_contribs` instead of the `shap` package | **Accepted.** The 3.3.0 notes confirm the QuadratureTreeSHAP implementation and that categorical support is on by default. Contributions are in margin space and checked against `output_margin=True` (C6), which is correct. See R1-15 for naming the variant. |
| Unsayable audit moved from Step 2 to Step 3 | **Accepted.** It needs reference SHAP. The change is recorded in BUILD_PLAN Step 2. |
| Pre-registered headline rule with Wilson CIs | **Accepted in principle**: it is falsifiable and has a fallback story (R4). The statistics must change, see R1-02. |
| Leakage | None found. Splits are saved before fitting. Tuning, early stopping, ε selection and thresholds use validation only. Test is used only for reporting and as the study population. Aggregates are per-applicant groupbys, not fitted. The DAYS_* reference semantics are correctly marked UNVERIFIED and are checked in Task 1.4. |
| Near-equally-accurate set uses validation | Yes (§4.5). |
| Circularity | Same-family judging is discussed, and the dev/test injection split exists. Its weaknesses are covered in R1-03 and R1-05. |
| D-001 | Fully implemented: `X-API-Key`, comma-separated env keys, `compare_digest` with no early exit, a generic 401, an open `/health`, a key id in the audit, a fail-closed dashboard and all five tests. |
| ENGINEERING_GUIDELINES §2 format | Every task has 1–3 acceptance criteria, a verification, dependencies, files (≤ 5) and a size of M or smaller. There is a checkpoint after every 2–3 tasks. High-risk work comes early (RAM probe 1.1/1.6, quota 0.5, stability in Weeks 2–3). The plan is horizontal rather than vertically sliced, but the brief's step order forces that. Schedule realism is covered in R1-06 and R1-09. |
| Brief §4 facts | Used correctly: FREE-AI "aligned with", the CFPB circular withdrawn, the NBFC wording UNVERIFIED, the data never called Indian, and no novelty claimed for prior art. Spot-check: Circular 2023-03 is on the withdrawal list of 67 documents published 12 May 2025 (90 FR 20084), which matches the brief's "along with 66 other". MiniCheck-Flan-T5-Large's card says it is MIT-licensed, shows the documented git install, and outputs a supported or unsupported label plus a probability, all as claimed in C15. |
| Over-engineering | Mostly lean. Each added module (`config`, `artifacts`, `engine`, `eval`, `recoverability`, the ε/τ sweeps) traces to an objective and is cheap. The one YAGNI case is R1-13. |

Sources:
- [XGBoost 3.3.0 release notes](https://xgboost.readthedocs.io/en/stable/changes/v3.3.0.html)
- [Colab runtime version FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)
- [Colab Enterprise runtimes](https://docs.cloud.google.com/colab/docs/runtimes)
- [Holland & Knight: CFPB rescinds 67 guidance documents](https://www.hklaw.com/en/insights/publications/2025/05/cfpb-rescinds-67-guidance-documents)
- [NCLC: continued vitality of 67 withdrawn CFPB guidance documents](https://library.nclc.org/article/continued-vitality-67-withdrawn-cfpb-guidance-documents)
- [MiniCheck-Flan-T5-Large model card](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large)
- [Gemini API rate limits (official)](https://ai.google.dev/gemini-api/docs/rate-limits)
- [Google AI forum: Flash free tier at 20 RPD](https://discuss.ai.google.dev/t/gemini-3-8-flash-free-tier-20-rpd-is-too-limited-for-practical-evaluation/180609)
- [XGBoost installation guide (xgboost-cpu)](https://xgboost.readthedocs.io/en/stable/install.html)
