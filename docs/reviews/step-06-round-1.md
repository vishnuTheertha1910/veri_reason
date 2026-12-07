# Review: step 06 (Verifier), round 1
Verdict: CHANGES_REQUIRED
Summary: The structure is clean and the safety-critical routing is right: the service is rules-only, the import graph is tested in a fresh interpreter, the stored letter_ref is reused, and any LLM error falls back to the template. Tests, ruff and format are green.
But the rules have cheap, principled blind spots that let realistic errors through: a reason that appears only in its tip, a sign flip on a group alias or in US spelling, and the dataset's own protected attributes. The omission injectors mislabel 43 of 100 rows. Two artefacts carry a git sha that does not contain the code that produced them. The Colab notebook probably fails on NLTK data.
No BLOCKER: no leakage, no wrong reported number, no security hole.

## Findings

### R1-01 [MAJOR] R1/R7 accept a reason that is named only inside its own allowed tip, so "reason dropped, tip kept" slips through, and the injectors never measure that case
Where: `verireason/verifier/rules.py` `missing_reason` (l.83-94), `families_cited_mismatch` (l.200-217); `inject.py` `naming` (deletes tip sentences too)
Problem: All 10 sayable tips contain one of their own family's aliases:
- repayment: "repayment";
- recent applications: "new credit", "enquiries";
- prior refusals: "refused";
- loan vs income: "loan amount";
- income: "your income";
- employment: "employment";
- assets: "assets";
- documents: "documents";
- housing: "address";
- existing_debt: "outstanding balances", one of the new verifier aliases.

So a letter that never states the reason but copies its tip passes R1 and R7. Adversarial run (scratchpad `adv.py`, real rules): stated = [repayment_history, income_level], text names only income plus the repayment tip → `SLIPS | reason only in tip (omission) | []`. The omission injectors delete every sentence with an alias, including the tip sentence, so the realistic LLM failure (drop the reason sentence, keep the advice) is never in the dev set. This is the same tip problem D-009 fixed for R4, left unfixed in R1/R7 and R6.
Fix: add one helper, `text.cut_tips(text, w) -> str`, which removes every normalised stated tip, the same way R4 already does. Use it in R1, R4, R6 and R7. The template invariant stays safe: `test_verifier_aliases_merged_and_every_label_names_its_reason` already proves every label names its reason. Add tests: reason only in tip → R1 fails `non-top:repayment_history`, and R7 reports "cited but not named". Rerun the template invariant (it should still be 0) and the 111 natural letters (report the change).
Interview risk: "Your R1 says every reason is stated. Show me a letter with no reason sentence that passes." This takes one minute to construct.

### R1-02 [MAJOR] R4 misses sign flips on group aliases that A(w) allows, and common polarity spellings
Where: `rules.direction_reversal` (`own_aliases` = stated reasons' own aliases only); `configs/verifier_cues.yaml` `positive_polarity`
Problem: R1-03 lets a letter for a specific `repayment_history` say "credit history" (the group alias). R4 only looks for the stated reason's own aliases, so it never examines that sentence. The adversarial results, all with zero failed rules:
- "…Your credit history is excellent." → `SLIPS`;
- "Your employment history worked in your favor." (US spelling) → `SLIPS`; one of the writers is gpt-oss, which writes US English by default;
- "…was favourable." → `SLIPS`.

These are the most natural wordings of a sign flip. The only dev template, `sf_favour`, uses the exact cue "in your favour", which is why dev scores 50/50 by construction.
Fix:
- In R4, check `allowed_alias_set(w, tax)` minus the generic aliases, not only the own aliases. The group alias then counts as naming the reason for direction purposes.
- Add the cues `in your favor`, `favourable`, `favorable`, `positively`, `strengths`, and bump to `cues-2`.
- Add one test per item.
- Do all of this before `injection_test.yaml` is written (see R1-04 for why the order matters).

### R1-03 [MAJOR] Omission injections are not "exactly one known error" in 43/100 rows; the deletion also leaves dangling list markers that add a spurious R5 error
Where: `inject.inject`, omission branch (l.135-147); ARCHITECTURE §6.4 ("the label is exactly one known error")
Problem: I re-checked the real `artifacts/inject/inject-v1-0b38b8b/dev.parquet` against its sources (scratchpad `dev_an.py`) and counted how many stated reasons each omission row no longer names:

| type | 1 reason removed | 2 removed | 3 removed |
|---|---|---|---|
| omitted_secondary_reason | 24 | 19 | 7 |
| omitted_top_reason | 33 | 13 | 4 |

So 26/50 "secondary" rows also drop the top reason (or the third one). Separately, `split_pieces` works on the raw text, where a line-initial "1." is its own sentence piece (unlike `text.sentences`, which strips markers). Deleting the sentence after it leaves "1. 2. The size of the loan…", and 4 omission rows now also fail R5 on `'2'`. This matters in three places:
- R1 recall by type is unaffected, but the label and the R1 `top/non-top` detail are wrong for half of the secondary set;
- the human-eval pack (§7.3) inherits multi-error letters;
- "caught by an expected check" vs "any check" is muddied.

The builder handled the same co-mention problem for sign_flip/hedging but not here.
Fix:
- In the omission branch, return `None` when any doomed sentence also names another stated reason. If 105 sources then give fewer than 50 per type, report the shortfall; do not relax the rule.
- When deleting a sentence, also delete a directly preceding piece that is only a list marker. Simplest: run `strip_list_markers` before `split_pieces`, which also matches the verifier's own sentence model.
- Add tests: (a) a co-mention source returns None; (b) a numbered-list source leaves no "1. 2.".
- Add an `n_reasons_removed` assertion to the build.

### R1-04 [MAJOR] R3 misses the wording of the dataset's own protected attributes; extend it now, from a principled source plus dev evidence, before the test templates exist
Where: `configs/protected_terms.yaml` (prot-1)
Problem: The protected features in `taxonomy.yaml` (`personal_demographics`) are CODE_GENDER, DAYS_BIRTH, NAME_FAMILY_STATUS, CNT_CHILDREN and CNT_FAM_MEMBERS. The lexicon has no word for several of them. All of these slip through with zero failures (adversarial run):
- "marital status";
- "date of birth";
- "number of dependents" (US spelling; the list has only "dependants");
- "family members in your household".

Dev confirms one of these: `pm_marital` 0/7. R3 is the only online guard for O3 in the deployed service (DEC-09 = C).
Recommendation (focus item 5): **yes, extend now.** The dev split exists for building rules (§6.4: "Used while building and tuning the rules"), so a lexicon change driven by dev evidence is legitimate tuning.
- Derive the additions from the data dictionary of the five protected columns, not only from the one missed template. That gives an independent source and reduces DEC-10 circularity: `marital`, `marriage`, `civil marriage`, `separated` (check precision), `family status`, `family members`, `household size`, `date of birth`, `birth`, `born`, `dependents`, `dependent`.
- Bump to `prot-2` and commit it.
- Only after that, write and commit `injection_test.yaml`, and only after that compute test recall.

Leakage risk if this is done after the test templates exist: the rule author has seen the held-out wording. Any lexicon edit made then, even "principled", is tuning on the test set. Test recall stops being a held-out estimate, and the dev-test gap no longer measures the circularity (§7.2). Record in the Step 7 report the commit order (lexicon commit < test-template commit < recall run) as proof.
Also note: "old" in R3 fires on "old credit cards" and "old accounts" (adversarial run: `caught | old in natural letter | ['protected_mention']`). That is a precision risk to watch in the Task 7.1 adjudication. Do not add an allow-phrase on speculation.

### R1-05 [MAJOR] The Colab notebook will probably fail at the first MiniCheck score: NLTK sentence data is never downloaded
Where: `notebooks/06_verifier.ipynb`, install/env cells; `pyproject.toml` `nli` extra
Problem: I checked the pinned commit `b58b9fa` (raw GitHub files).
- The API the builder used is correct: `MiniCheck(model_name='flan-t5-large')` is an allowed name, it loads `lytang/MiniCheck-Flan-T5-Large`, and `score(docs, claims)` returns 4 values with the support probability second. `MiniCheckScorer.score` matches this, so that part of the "UNVERIFIED" note can be dropped.
- However, `minicheck/inference.py` calls `nltk.sent_tokenize` on every document (`Inferencer.inference_per_example` → `sent_tokenize_with_newlines`) and never calls `nltk.download`. Without the `punkt_tab` data (NLTK ≥ 3.8.2; the lock pins `nltk==3.10.4`), this raises `LookupError` on the first `score` call. That would fail all three Colab cells.
- It also loads the model with `device_map="auto"`, which requires `accelerate`. `accelerate` is not in `requirements-lock.txt`. Colab preinstalls it, so the GPU run is probably fine, but a clean CPU environment is not.

Fix:
- Add a notebook cell after install: `python -c "import nltk; nltk.download('punkt_tab'); nltk.download('punkt')"`.
- Add `accelerate` to the `nli` extra, or document the reliance on Colab's preinstall.
- Keep "transformers 5.25 compatibility untested" as the remaining UNVERIFIED item.

### R1-06 [MAJOR] The reported template invariant and the dev injection set claim a git sha that does not contain the verifier; lexicon versions are not recorded
Where: `results/eval/template_invariant.json` (`"git_sha": "0b38b8b…"`); folder `artifacts/inject/inject-v1-0b38b8b`; `CURRENT.json["inject"]`
Problem: Commit 0b38b8b is the Step 5 5xx fix. `git status` shows every Step 6 file untracked. So the one Step 6 number that §7 reports ("template letters failing any rule = 0", O6 row) points to code that has no verifier, and the inject tag does the same. In addition, neither the invariant JSON nor the verdict rows record which lexicons were used (`prot-1`, `cues-1`, `valias-1`, `inj-dev-1`). R1-01, R1-02 and R1-04 will change these files under the same `verifier_version: v0`, so a reader could not tell which rule set produced a stored verdict.
Fix:
- After the round-2 fixes are committed, rerun `python -m verireason.verifier.verify --all --rules-only` (about 1 min) and `python -m verireason.verifier.inject --split dev`. The sha and tag then name real code; delete or supersede the `0b38b8b` folder.
- Add a `lexicons` block to `template_invariant.json`, the inject manifest summary, and each verdict row: version plus sha256 of the 4 YAML files, using the existing manifest hashing helper.
- Suggestion: make `git_sha()` append `-dirty` when the tree is dirty. That is a shared helper, so do it as a separate small change.

### R1-07 [MINOR] Pipeline tests do not pin the "any non-None error → template" rule (Step 5 P-01); a mutation survives
Where: `tests/test_pipeline.py`; `pipeline.py` l.338
Problem: Mutation experiment on a scratchpad copy: changing `if result.error is not None or result.letter is None:` to `if result.letter is None:` → `tests/test_pipeline.py`: **7 passed**. The only error test uses `letter=None`. The real `LLMClient` never returns a letter together with an error (`tally.result(None, error)` on every error path), so the code is correct today, but nothing protects the branch. The `"no_letter"` path (error None, letter None) is also untested.
Fix: parametrize a test over `error ∈ {"server_error", "timeout", "rate_limited", "malformed_output"}` **with a valid letter present**, and assert path `template` and `fallback_reason == error`. Add one test with `FakeClient(None, None)` → `"no_letter"`.

### R1-08 [MINOR] More surviving mutations: R4 "n't" negation, the R3 allow-phrase word boundary, and the list-marker regex shape
Where: `tests/test_rules.py`, `tests/test_text.py`
Problem (scratchpad copy, each restored; final `diff -r` = repo):
- dropping `token.endswith("n't")` → 33 passed;
- making the allow-phrase replace non-word-bounded → 33 passed;
- making `LIST_MARKER_RE` match `\d+[.)]` with no whitespace lookahead → 48 passed. "2.5 times your income" at line start would then lose a real number.

Also, by design, `"…would be\n45. That…"` hides a real number (adversarial run `SLIPS`). This is contrived, but worth one test that documents it. "not only strong" is treated as negated (`SLIPS`).
Fix: add tests for "wasn't good" failing nothing / "isn't strong" passing, "singlepayment"-style boundary cases, "\n2.5 times" at line start → `'2.5'`, and "not only strong" → fail. Treat "not only" as a non-negation in `negated_before` (two-token check).

### R1-09 [MINOR] R6 has the same tip-piggyback hole, and dev "any check" recall for disallowed_advice is lexical coincidence
Where: `rules.disallowed_advice`; dev results
Problem:
- A sentence holding a tip plus extra advice passes R6. "You should borrow from a relative, and paying every instalment … record." gives `SLIPS`. Imperative advice with no cue ("Pay off your credit cards before you reapply.") also slips.
- Dev catch by template: `da_close_cards` 16/16 caught **only** by R3 via "old"; `da_other_tip` 15/15 only by R2; `wn_share` 30/30 also trips R2 because "of your income" contains the `income_level` alias.
- The real R6 figure is 19/50. "Any check" = 50/50 overstates R6.

Fix: cut tips first and then look for a cue in the remainder (R1-01's helper). In Step 7, show "expected check" recall as the primary per-type column, with a footnote for coincidental catches. When writing `injection_test.yaml`, avoid incidental lexicon words (e.g. "old", "your income") in templates whose target rule is something else.

### R1-10 [MINOR] D-009 deviation and the stale `StatedReason.aliases` need a written record
Where: `docs/DECISIONS.md` D-009 ("the taxonomy file changes"); C11 `StatedReason.aliases` ("words the verifier accepts")
Problem: The separate `verifier_aliases.yaml` is the right call:
- the sha256 `5527de0e…` is pinned in 9,226 reasons rows, in the manifest, and in `shap.json`, and both `stability.load_study` and `engine.precomputed_gate_inputs` compare it;
- the merged lists are re-validated by `Taxonomy.model_validate`, and `test_verifier_aliases_are_validated` proves a conflicting alias raises.

But it deviates from the recorded text of D-009 without a DECISIONS entry. Also, `aliases` in every stored `reasons.jsonl` row no longer equals what the verifier accepts. The Step 8 audit and the Step 9 dashboard could show the stale list as "verifier aliases".
Fix: the orchestrator adds a one-line D-009 amendment (aliases live in `configs/verifier_aliases.yaml`; the reason is the provenance hash). Add a Step 8 note: never display `StatedReason.aliases` as the verifier's list.

### R1-11 [MINOR] The Colab clone cannot see Step 6 under build-first "commit locally, no push"
Where: notebook clone cell (`git clone --depth 1 REPO_URL`)
Problem: The Step 6 code is not on the remote, so the notebook would test the old tree. `pytest -m nli` would then fail with an import error, not a MiniCheck error.
Fix: add "push the Step 6 commit (or upload a zip) before running" to the Colab instructions and the STATE run queue. The notebook already prints `git log -1`; ask Vishnu to paste it so the sha can be checked.

### R1-12 [SUGGESTION] Record the injection mode (replace or insert) for sign_flip/hedging
Problem: Real counts are sign_flip insert 27 / replace 23, and hedging 25 / 25. Insertion is a valid injection for the verifier: rules and MiniCheck score sentence by sentence, so they see the identical error sentence either way, and insertion does not make recall easier. For human annotators, though, an inserted contradiction ("based on X … X worked in your favour") is easier to spot than a replacement, which can inflate human agreement on the 75 injected human-set letters (§7.3).
Fix: add a `mode` column. When building the human pack, prefer `replace` rows or stratify by mode.

### R1-13 [SUGGESTION] Number words above twenty
"You may reapply after thirty days." passes R5 (`SLIPS`); this is the §6.2 spec (zero–twenty). Adding the tens words (thirty to ninety) before a unit word is cheap, and grievance-day wording makes "thirty days" plausible. Optional.

## Answers to the focus items
1. **Rules vs §6.2.** Each rule has ≥2 passing and ≥2 failing tests. Word boundaries, the R1-03 cases, Indian grouping, the number-word rule, negation and claim-sentence scoping are implemented as specified. The D-009 list-marker skip is narrow: line-initial `\d{1,2}[.)]` followed by whitespace, so "2.5" survives. It can hide a number only in the contrived "\n45. " case (R1-08). The R4 tip cut removes only exact stated-tip text, so it does not over-skip: writer text around a tip is still checked (test, plus my "Good news:" probe, which only escapes because it names no reason). The real holes are R1-01, R1-02, R1-04 and R1-09.
2. **verifier_aliases.yaml.** Sound and validated (R1-10). It needs a DECISIONS note only.
3. **verify/pipeline.** Correct on every point:
   - any non-None error, `server_error` included, goes to the template, and so does a missing letter;
   - a rule fail goes to the template with the same ref;
   - `in_service: true` is refused;
   - the import-graph test runs in a fresh interpreter over all of `service/` plus `verify` and `pipeline`;
   - the stored ref is enforced in `natural_letters_with_inputs`.

   The test gap is R1-07.
4. **Injectors.** All 9 types are present. Dev-only sources are enforced and tested, and every source passes the 8 rules. Insertion for sign_flip/hedging is valid (R1-12). Omission labels are wrong in 43% of rows (R1-03). Circularity: `sf_favour` is the literal R4 cue, so dev sign_flip recall is 50/50 by construction, and the test templates must not reuse cue wording.
5. **R3 "marital status".** Extend now, before the test templates exist, from the data dictionary of the protected columns plus dev evidence (R1-04). Doing it after is test-set tuning.
6. **MiniCheck notebook.** The call matches the pinned commit. Add the NLTK data download and handle `accelerate` (R1-05), and make sure the remote has the code (R1-11). The notebook is otherwise sufficient for the three Done-when items.

## Commands run
- `git status --short` (before and after the experiments) → identical to the session-start snapshot; no repo file modified.
- `python -m pytest -q` → `405 passed, 1 skipped in 79.71s`
- `ruff check .` → `All checks passed!`
- `ruff format --check .` → `85 files already formatted`
- Adversarial letters through the real `run_rules` (scratchpad `adv.py`, read-only) → 17 of 21 probes slip or behave as listed in R1-01, R1-02, R1-04, R1-08, R1-09 and R1-13.
- Dev injection re-check (scratchpad `dev_an.py`, reads `dev.parquet` and the letter caches) → counts in R1-03, R1-09 and R1-12; per-template catches: pm_marital 0/7, da_close_cards R3-only 16/16, da_other_tip R2-only 15/15, sf_favour R4 50/50, hd_minor and causal 0/50.
- Mutations on the scratchpad copy `scratchpad/mut_s6` (PYTHONPATH confirmed to point at the copy):

  | mutation | tests run | result |
  |---|---|---|
  | pipeline: drop the error check | `test_pipeline.py` | **survived (7 passed)** |
  | sign_flip always insert | `test_inject.py` | killed (1 failed) |
  | sign_flip always replace | `test_inject.py` | killed (1 failed) |
  | R6 ignores tips | `test_rules.py` | killed |
  | R4 drops "n't" negation | `test_rules.py` | **survived (33 passed)** |
  | R3 allow-phrase not word-bounded | `test_rules.py` | **survived (33 passed)** |
  | loose list-marker regex | `test_text.py`, `test_rules.py` | **survived (48 passed)** |
  | `read_jsonl` keeps a half-written row | `test_verify.py` | killed |

  Restored with `diff -r --strip-trailing-cr -x __pycache__ <copy>/verireason D:/veri_reason/verireason` → identical.
- WebFetch of raw GitHub files at MiniCheck commit `b58b9fa`: `minicheck/minicheck.py` (signature, 4 return values, allowed names) and `minicheck/inference.py` (imports `nltk.sent_tokenize`, no `nltk.download`, `device_map="auto"`). No LLM API calls were made.
