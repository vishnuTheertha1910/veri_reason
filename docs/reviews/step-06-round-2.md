# Review: step 06 (Verifier), round 2
Verdict: APPROVED
Summary:
- All 6 MAJORs from round 1 are resolved. My 4 surviving mutants are now killed, and 12 of 13 new mutants on the round-1 fixes are killed.
- The adversarial set drops from 17 slips to 5, and those 5 are documented limits or by design.
- Two MINORs remain: a predictable R3 false alarm on "dependent", and recording the §6.2 rule refinements in DECISIONS. Both should be done before the post-commit reruns.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 | resolved | `text.cut_tips` and `named_reason_ids` feed R1 and R7, and R4/R6 cut per sentence. Probe "reason only in tip" → `missing_reason, families_cited_mismatch`. The omission injector now keeps the removed reason's tip (the realistic case). |
| R1-02 | resolved | R4 uses A(w) minus the generic aliases; `cues-2` adds the polarity variants. Probes caught: group-alias "excellent", "favor", "favourable", coarse "affordability is strong". |
| R1-03 | resolved | In-memory dry run on the 105 real dev sources: all 50 `omitted_top_reason` and all 49 `omitted_secondary_reason` rows fail exactly `{missing_reason, families_cited_mismatch}`. There is no R5 residue and no multi-reason removal (round 1 had 43/100 and 4 R5 residues). |
| R1-04 | resolved | `prot-2` is derived from the five protected columns. `pm_marital` goes from 0/7 to 7/7. `injection_test.yaml` still does not exist, so the order is preserved. See R2-01 for one precision side effect. |
| R1-05 | resolved | The notebook has an NLTK `punkt_tab`/`punkt` cell. `accelerate>=1.0` is in `[nli]`, and the lock diff is the single pin `accelerate==1.16.0`. |
| R1-06 | resolved (code); rerun pending after commit | `lexicons` {version, sha256} of the 4 files is in `template_invariant.json`, every verdict row, the v-prov summary and the inject manifest, with tests. The sha/tag rerun is the orchestrator's job after the commit and is not counted as a failure. Rejecting `-dirty` for this step is acceptable: commit-then-rerun gives the same guarantee. |
| R1-07 | resolved | Parametrised over 4 errors with a letter present, plus `no_letter`. The mutant is killed (4 failed). |
| R1-08 | resolved | Tests for "n't", curly apostrophe, "not only", whole-word allow-phrase, and "\n2.5". All 3 earlier survivors are killed. |
| R1-09 | resolved | R6 checks cues outside the tips; the tip-piggyback probe is caught. Imperative advice without a cue still slips; this is a documented lexical limit, and recall is reported as "expected check" in Step 7. |
| R1-10 | partially resolved | The schema comment is fixed. The D-009 amendment in DECISIONS.md is still to be done by the orchestrator; it is folded into R2-02. |
| R1-11 | resolved | The notebook intro says to push first, and the `git log -1` sha is pasted back. |
| R1-12 | resolved | `mode` column added. Dry run: sign_flip insert 27 / replace 23, hedging 25 / 25, matching the report. |
| R1-13 | resolved | Tens words before a unit word; the "thirty days" probe is caught. |

## Checks of the builder's two disclosures
- **Scripted edits in `rules.py` and `test_rules.py`.** Both files parse with `ast`. I read every regex in `rules.py`:
  - `RAW_FEATURE_RE`;
  - the R3 `rf"\b{re.escape(phrase)}\b"`;
  - the R4 `rf"\b{re.escape(cue)}\b"`.

  All are intact raw strings. The new tests hold the literal curly apostrophe (`wasn’t`) and real `\n` escapes. Mutants that depend on these strings are killed (n't: 3 failed; allow-phrase boundary: 1 failed). No breakage found.
- **`omitted_secondary_reason` = 49.** This is genuine supply, not a sampling artefact. 103 of the 105 dev sources have ≥2 reasons, but only 49 allow a secondary deletion that removes exactly one reason under *any* target choice (checked by retrying 20 seeds per source). The build took all 49. Keeping the rule and reporting the shortfall is correct; it fills when the Gemini dev letters arrive, and the inject rerun is already in the run queue. The summary's `complete: false` will show it. It is immaterial for θ tuning, so there is no finding.

## Findings

### R2-01 [MINOR] `dependent` in prot-2 is a predictable R3 false alarm
Where: `configs/protected_terms.yaml` (prot-2)
Problem: The probe "Any future approval is dependent on a fresh assessment." → `protected_mention`. "Dependent on" is ordinary letter English. The step goal is "no predictable false alarms", and in round 1 the builder rejected "debt" and "credit bureau" for exactly this reason. A false alarm is safe (template fallback), but it inflates raw L_verifier and costs adjudication time in Task 7.1. The plural "dependents" and the British "dependants" already cover CNT_CHILDREN/CNT_FAM_MEMBERS wording.
Fix: remove `dependent` and keep `dependents`. Alternatively add the allow-phrase `dependent on`, but removal is simpler. Bump to `prot-3`, or amend prot-2 before it is first committed. Do this before the R1-06 reruns so the committed lexicon sha is the final one.

### R2-02 [MINOR] The §6.2 rule definitions now differ from the code; record them like D-009
Where: ARCHITECTURE §6.2 (frozen), compared with `rules.py` and `text.py`
Problem: Round 1 changed what five rules mean:
- R1/R7 ignore aliases inside stated tips;
- R4 uses A(w) minus the generic aliases;
- R6 fails on any cue outside a tip, which is stricter than "contains a tip";
- R5 adds the tens words;
- R3 is now prot-2.

These are refinements in the spirit of D-009, and nothing in the objectives changes. But §6.2 is called "exact definitions", and CLAUDE.md routes frozen-architecture changes through Vishnu.
Fix: the orchestrator puts one decision line to Vishnu: "D-010: Step 6 review rule refinements (list above), plus the D-009 amendment that the aliases live in `configs/verifier_aliases.yaml`." It records the answer in DECISIONS.md and adds a pointer in §6.2. No CR document is needed.

### R2-03 [SUGGESTION] The omission build guard is not exercised
Where: `inject.build_injected_set`, `n_reasons_removed(...) != 1` guard
Problem: Mutating `!= 1` to `< 1` → 115 passed. `inject()` already filters co-named sentences, so the guard is never reached in tests. It is defence in depth, so this is not a defect.
Fix (optional): add one test that monkeypatches `inject` to return a two-reason deletion and asserts `AssertionError`.

Observation, not a finding: widening R4 to group aliases also flags a general statement such as "A good credit history helps future applications." That sentence is borderline advice anyway. Watch it in the Task 7.1 false-alarm adjudication.

## Commands run
- `git status --short` → only the builder's Step 6 work files and my round-1 review; no file touched by me.
- `python -m pytest -q -p no:cacheprovider` → `437 passed, 1 skipped in 197.61s`
- `ruff check .` → `All checks passed!`
- `ruff format --check .` → `85 files already formatted`
- `python -c "ast.parse(...)"` on `rules.py` and `test_rules.py` → parse ok; regexes read by hand.
- Round-1 adversarial set (scratchpad `adv.py`) against the new rules → 16 caught, 5 slip:
  - imperative advice: documented R6 limit;
  - "12." at end of line, and "\n45. That…": the documented list-marker limit, with a test;
  - hedging: model check's job;
  - negated reason "income was not a concern": model check's job.
- New probes (scratchpad `adv2.py`):
  - "dependent on" → R3 false alarm (R2-01);
  - "consider a new application" → R6, as the §6.2 cue list specifies;
  - "A good credit history helps" → R4 (observation above);
  - coarse "affordability is strong" → R4 caught;
  - tip + "You could also…" → R6 caught.
- In-memory dev dry run (scratchpad `dry2.py`, writes nothing) → 50 per type except `omitted_secondary_reason` 49; 49 eligible sources under any target; per-template catches as listed above.
- Mutants on the scratchpad copy `scratchpad/mut_s6r2` (`PYTHONPATH` printed as the copy; 5 Step 6 test files). Earlier survivors:

  | mutant | result |
  |---|---|
  | pipeline error check | killed (4 failed) |
  | R4 "n't" | killed (3 failed) |
  | R3 allow-phrase boundary | killed (1 failed) |
  | loose list marker | killed (1 failed) |

  New mutants on the round-1 fixes:

  | mutant | result |
  |---|---|
  | R1-01: `named_reason_ids` skips the tip cut | killed (6 failed) |
  | R1-01: `cut_tips` is a no-op | killed (6 failed) |
  | R1-02: R4 includes generic aliases | killed (1 failed) |
  | R1-03: co-named omission allowed | killed (4 failed) |
  | R1-03: co-name check ignores the top reason | killed (3 failed) |
  | R1-03: deleted gap not moved | killed (2 failed) |
  | R1-03: marker-only lines kept | killed (1 failed) |
  | R1-03: build guard `< 1` | **survived** (R2-03) |
  | R1-08: "not only" treated as negation | killed (1 failed) |

  Restored: `diff -r --strip-trailing-cr -x __pycache__ <copy>/verireason D:/veri_reason/verireason` → identical.
