# Step 06: Verifier (Tasks 6.1–6.6)
Status: DONE-PENDING-COLAB (the code, tests and local real runs are done; the MiniCheck parts of 6.4 and 6.5 are PENDING — run on Colab)

## What was built
| file | purpose |
|---|---|
| `verireason/verifier/text.py` | Shared reading of a letter: `normalize`, `strip_list_markers` (D-009), `sentences`, `has_phrase` / `find_aliases` (word-bounded), `all_aliases`, `reason_aliases`, `allowed_alias_set` (A(w), R1-03), `extract_numbers` (digits + number-word/unit rule), `is_claim_sentence`, `load_cues`, `load_verifier_taxonomy` (taxonomy + verifier-only aliases, re-validated) |
| `verireason/verifier/rules.py` | `RuleContext`, `load_rule_context(cfg)`, the 8 rules R1–R8 as `(letter, w, ctx) -> CheckResult`, `run_rules` (always runs all 8) |
| `verireason/verifier/model_check.py` | `render_grounding(w)`, `Scorer` protocol, `MiniCheckScorer` (lazy import; raises if the `nli` extra is missing), `ModelChecker.check` (claim sentences only), `make_model_checker`, `--bench N` CLI (offline only) |
| `verireason/verifier/verify.py` | `verify(letter, w, ctx, verifier_version, checker=None) -> Verdict`; read-only cache readers; `template_invariant`; `verify_natural` (v-prov); `--all [--rules-only]` CLI |
| `verireason/writer/pipeline.py` | `LetterOutcome`, `produce_letter(r, letter_ref, mode, cfg, ctx, template, client)`: template / LLM error → template / rule fail → template / pass → LLM; rules only (DEC-09) |
| `verireason/verifier/inject.py` | 9 injectors via `inject(...)`, `build_injected_set`, `dev_sources`, `run_dev`; `--split dev` CLI |
| `verireason/service/schemas.py` | + `CheckResult`, `ModelCheckResult`, `Verdict` (here so the service can store a Verdict without importing `model_check`) |
| `configs/protected_terms.yaml` | R3 terms (the §6.2 initial list) + allow-phrase `single payment` |
| `configs/verifier_cues.yaml` | advice, polarity, negation (+ window 3), causal/hedging cues, R5 unit words |
| `configs/verifier_aliases.yaml` | D-009 verifier-only aliases for `existing_debt` and `loan_vs_income` (see "Taxonomy-hash resolution") |
| `configs/injection_dev.yaml` | dev injection templates for the 9 types, expected checks (§6.4) |
| `configs/default.yaml` | + `verifier.{provisional_version, taxonomy_path, extra_aliases_path, protected_terms_path, cues_path, max_words_slack, model_check.minicheck_model_name}`, `inject.{version, dev_templates_path}` |
| `notebooks/06_verifier.ipynb` | thin Colab notebook: `pytest -m nli`, `--bench 50`, `verify --all` with MiniCheck |
| `tests/test_text.py`, `test_rules.py`, `test_model_check.py`, `test_verify.py`, `test_pipeline.py`, `test_inject.py`, `tests/fixtures/letters.py`, `tests/conftest.py` (+ `verifier_cfg` fixture) | tests |

## Taxonomy-hash resolution (D-009 item 3)
- **Checked:** the sha256 of `configs/taxonomy.yaml` (`5527de0e…3a28f6`) is pinned in (a) `provenance.taxonomy_sha256` of all 9,226 rows of `artifacts/reasons/reasons-gated-v1-a4bde47/reasons.jsonl` (grep count below), (b) that folder's `manifest.json` inputs, (c) `artifacts/rashomon/rashomon-v1-a4bde47/shap.json`, which `stability.load_study` ("the taxonomy changed since --compute-shap") and `engine.precomputed_gate_inputs` ("the stability SHAP used another taxonomy") both compare on load. Editing `taxonomy.yaml` would break the next Step 4 rerun and leave the stored provenance describing a different file.
- **Choice:** the simplest safe option. Verifier-only aliases live in `configs/verifier_aliases.yaml`; `text.load_verifier_taxonomy` adds them to the families and re-runs the `Taxonomy` validator (aliases unique; no label or tip contains another place's alias). `taxonomy.yaml` is unchanged (`git status` shows it unmodified), nothing was regenerated.
- **Still true to D-009:** R1 (and R2, R4, R7) read aliases from `taxonomy.yaml` (+ the verifier file) through `cfg`, never from `reasons.jsonl`. The test fixture's `StatedReason.aliases` are empty on purpose, which proves that.
- Aliases added: `existing_debt`: "credit and debt", "debt recorded", "existing debts", "outstanding balances"; `loan_vs_income`: "size of the loan", "what you earn". "debt" and "credit bureau" were **not** added (the review's examples): "debt" matches inside "debt-to-income" (a `loan_vs_income` alias), and a letter about enquiries may say "credit bureau"; both would be predictable false alarms.

## Key implementation choices
- **R5 list markers (D-009):** `strip_list_markers` removes a line-initial `1.`/`2)`/`-`/`*`/`•` followed by whitespace, inside `extract_numbers` and `sentences` (so "1." is neither a number for R5 nor a one-token claim sentence for MiniCheck). Alternative: strip only in R5; rejected because the model check would then score "1." as a claim. `text.py` `LIST_MARKER_RE`.
- **R4 tip skip (D-009):** every allowed tip of a stated reason is **cut out of the sentence** before R4 looks for aliases and polarity cues. This covers a verbatim copy alone, after a list marker, and after the template's "Steps that may help…:" intro (one sentence by the §6.2 splitter). It is slightly broader than "skip a sentence that is a verbatim copy", but text the writer adds around a tip is still checked (test `test_r4_writer_text_around_a_tip_is_still_checked`). `rules.direction_reversal`.
- **R2 raw feature names:** the §6.2 regex `\b[A-Z]{2,}(_[A-Z0-9]+)+\b` on the un-lowercased text, without cross-checking `feature_schema.json`. Any such token is wrong in a letter, so the regex is a superset and avoids loading the schema.
- **R8 contact match:** the grievance contact is compared after whitespace and case normalisation (a line break inside the address is not a failure). Length uses `len(text.split()) > max_words × 1.2` (= 180).
- **`verify` signature:** `verify(letter, w, ctx, verifier_version, checker=None)` instead of the plan's `verify(letter, w, cfg, force_all=False)`. Passing a checker *is* "force_all" (offline), and `ctx` is loaded once instead of re-reading 4 YAML files per letter. `verify.py` never imports `model_check` (only a `LetterChecker` protocol), so the service import graph cannot reach torch.
- **`produce_letter` signature:** `(r, letter_ref, mode, cfg, ctx, template, client)` instead of `(r, mode, cfg)`: CR-02 needs the stored `letter_ref`, and the client/template/ctx are passed in, not created per call. A config with `model_check.in_service: true` is refused (DEC-09).
- **Verdict files:** `verdicts-<version>.jsonl` (e.g. `verdicts-v-prov.jsonl`) next to each writer's `letters.jsonl`, instead of DATA_PLAN's single `verdicts.jsonl`, so a v-prov file and the Task 7.1 frozen-version file can never mix (DATA_PLAN: "old-version verdicts are never mixed in").
- **Read-only on the caches:** `verify.read_jsonl_rows` skips a half-written last line instead of repairing it (`batch.load_cache` repairs by rewriting the file, which a reader must not do while a writer run appends). `letter_refs.parquet` and `partitions.parquet` are only read.
- **Injection editing:** the letter is split into (sentence, following whitespace) pieces with the §6.2 boundary, so edits keep the rest of the letter byte-for-byte. `sign_flip` and `hedging` **replace** the top sentence (§6.4), except when that sentence also names another stated reason ("based on X and Y."): then the new sentence is **inserted after it**, because replacing would also delete Y and add a second (omission) error. The omission types delete every sentence naming the removed reason, as §6.4 says (if X and Y share a sentence, both go; R1/R7 are the expected catchers either way). Each type has its own generator `default_rng([inject.seed, type_index])`.
- **Injection sources:** dev-partition natural letters (partition checked against `partitions.parquet` and the row) that pass the 8 rules. The model check is offline; Task 7.1 already drops injections whose source a human finds erroneous.
- **Dev templates include lexicon-blind wording on purpose** (e.g. "marital status", "Closing old credit cards will help."), so dev recall can show where the rules are blind (DEC-10 circularity note in the YAML header).

## Commands run and real outputs
Taxonomy hash pinned (read-only checks):
```
$ sha256sum configs/taxonomy.yaml
5527de0e7fa0d9049e051128ffcd4a5ea295cf6b728562f815f4a3b72a3a28f6 *configs/taxonomy.yaml
$ grep -o '"taxonomy_sha256":"[^"]*"' artifacts/reasons/reasons-gated-v1-a4bde47/reasons.jsonl | sort | uniq -c
   9226 "taxonomy_sha256":"5527de0e7fa0d9049e051128ffcd4a5ea295cf6b728562f815f4a3b72a3a28f6"
$ cat artifacts/rashomon/rashomon-v1-a4bde47/shap.json   (excerpt)
  "taxonomy_sha256": "5527de0e7fa0d9049e051128ffcd4a5ea295cf6b728562f815f4a3b72a3a28f6",
```
Background writer runs had stopped before the real runs (read only):
```
$ tail results/runs/step05_groq_400.log     -> "groq: daily budget reached on 2026-12-07 (UTC); rerun tomorrow" (106 rows)
$ tail results/runs/step05_gemini_400.log   -> "gemini: provider still failing (server_error) after every backoff; stopped cleanly with 6 letters cached."
groq rows 106 errors [] dev 100        gemini rows 6 errors ['timeout'] dev 6
```
Task 6.5 real run (log `results/runs/step06_verify_rules_only.log`):
```
$ time python -m verireason.verifier.verify --all --rules-only --config configs/default.yaml
{ "what": "template letter of every rejected test applicant, all 8 rules (C12)",
  "reasons_tag": "reasons-gated-v1-a4bde47", "verifier_version": "v0", "template_version": "tpl-1",
  "n_applicants": 9226, "n_failed": 0, "failed_by_rule": {}, "examples": [], ... }
{ "verifier_version": "v-prov", "model_check": "skipped (--rules-only)",
  "debug_only": "never reported as a result (BUILD_PLAN Task 6.5)",
  "by_writer": { "gemini": {"n_letters": 5, "n_failed": 0, "failed_by_rule": {}},
                 "groq":   {"n_letters": 106, "n_failed": 0, "failed_by_rule": {}} } }
real    1m0.646s
```
Sanity check that the D-009 fixes are exercised by real letters (debugging only; monkeypatched counterfactuals in a one-off script, not committed):
```
letters 111 with numbered list 10 with 'good' 24
without verifier aliases: {'missing_reason': 28, 'families_cited_mismatch': 28}
without list-marker strip: {'unsupported_number': 10}
without tip exemption (R4 and R6): {'direction_reversal': 24}
template letters failing without verifier aliases: 2735 of 9226
template letters failing without tip exemption: 2236 of 9226
```
Task 6.6 real run (log `results/runs/step06_inject_dev.log`):
```
$ python -m verireason.verifier.inject --split dev --config configs/default.yaml
{ "folder": "artifacts\\inject\\inject-v1-0b38b8b", "split": "dev", "templates_version": "inj-dev-1",
  "n_sources": 105, "n_sources_by_writer": {"gemini": 5, "groq": 100},
  "source_filter": "dev partition, passes the 8 rules (model check: offline, Colab)",
  "n_per_type_target": 50,
  "n_by_type": {"sign_flip": 50, "omitted_top_reason": 50, "omitted_secondary_reason": 50,
    "invented_reason": 50, "protected_mention": 50, "wrong_number": 50, "disallowed_advice": 50,
    "hedging": 50, "causal_overclaim": 50},
  "complete": true }
```
Debugging check of the injectors (rules only, dev templates; **not a reported number**, recall is Step 7):
```
sign_flip any=50/50 expected=50/50 | omitted_top_reason 50/50 50/50 | omitted_secondary_reason 50/50 50/50
invented_reason 50/50 50/50 | protected_mention 43/50 43/50 (missed: pm_marital 7) | wrong_number 50/50 50/50
disallowed_advice any=50/50 expected=19/50 | hedging 0/50 0/50 | causal_overclaim 0/50 0/50
sources distinct: 103 rows: 450
```
(hedging and causal_overclaim are invisible to the rules by design; they are the model check's job.)

## Tests
```
$ pytest tests/test_text.py -q          -> 15 passed
$ pytest tests/test_rules.py -q         -> 33 passed
$ pytest tests/test_model_check.py -q   -> 9 passed, 1 skipped   (the skip = the nli test; no MiniCheck locally)
$ pytest tests/test_verify.py -q        -> 9 passed
$ pytest tests/test_pipeline.py -q      -> 7 passed
$ pytest tests/test_inject.py -q        -> 19 passed
$ pytest -q                                              -> 405 passed, 1 skipped in 110.97s
$ pytest -m "not data and not nli and not llm" -q        -> 404 passed, 2 deselected in 108.11s
$ ruff check .                                           -> All checks passed!
$ ruff format --check .                                  -> 84 files already formatted
```
Acceptance cases covered: mortgage≠age, "single payment", ₹1,00,000 and 5%, "one of the main factors" / "three main factors" (no number), courtesy sentence not a claim; ≥2 pass and ≥2 fail per rule; R1-03 (group alias next to specific passes R2; specific alias under coarse fails R2); omitted 2nd reason fails R1 with `non-top`; D-009 tip copy (R4) and numbered list (R5); template passes R1–R8 for 50 seeded fixture reasons; fake-scorer pass/fail/courtesy-not-scored; import graph; CR-02 stored-ref R5 case; pipeline branches; per-type injection text/span, omission leaves no alias, secondary None on 1 reason, dev-partition sources only.

Mutation self-check on a scratchpad copy (`PYTHONPATH` = the copy; the package path printed as the copy; the 6 Step 6 test files):
```
KILLED | word boundaries removed                      | 1 failed, 1 passed
KILLED | R5 list-marker skip removed                  | 1 failed, 3 passed
KILLED | R4 tip skip removed                          | 1 failed, 29 passed
KILLED | fallback-on-fail removed (always keep LLM)   | 1 failed, 59 passed
KILLED | R1-03 group alias not allowed                | 1 failed, 10 passed
KILLED | R4 negation ignored                          | 1 failed, 28 passed
KILLED | R6 tip exemption removed                     | 1 failed, 37 passed
KILLED | verifier aliases not merged                  | 1 failed, 13 passed
KILLED | verify imports model_check at top            | 1 error (circular import)
KILLED | theta boundary: fail at == theta             | 1 failed, 69 passed
KILLED | R8 slack boundary off by one                 | 1 failed, 46 passed
KILLED | dev split accepts eval sources               | 1 failed, 90 passed, 1 skipped
extra:  pipeline.py imports model_check -> FAILED test_service_import_graph_never_reaches_the_model_check
$ diff -r --strip-trailing-cr -x __pycache__ <copy>/verireason D:/veri_reason/verireason  -> copy restored == repo
```

## Results (numbers)
| what | value | source |
|---|---|---|
| Template invariant (C12), rules R1–R8 | **0 failures / 9,226** rejected test applicants | `results/eval/template_invariant.json`, verify run above |
| Dev injections | **50 per type × 9 = 450**, from 105 dev sources (Groq 100, Gemini 5) | `artifacts/inject/inject-v1-0b38b8b/dev.parquet`, inject run above |
| Natural letters, provisional rules-only (v-prov) | Groq 0 / 106 fail; Gemini 0 / 5 fail — **debugging only, never a result** | verify run above |
| Model check latency (CPU, Colab GPU) | **PENDING — run on Colab** | — |
| `pytest -m nli` (MiniCheck flags "This proves you will default.") | **PENDING — run on Colab** | — |
| Provisional natural verdicts with the model check on | **PENDING — run on Colab** | — |

## Colab instructions (Vishnu: please run)
Notebook: `notebooks/06_verifier.ipynb` (thin; no logic).
1. Upload from your PC to Drive `MyDrive/verireason/artifacts/`, same layout (private Drive only; they hold Kaggle applicant ids): `CURRENT.json`; `reasons/reasons-gated-v1-a4bde47/reasons.jsonl`; `letters/letter_refs.parquet`; `letters/partitions.parquet`; `letters/groq/p1-reasons-gated-v1-a4bde47/letters.jsonl`; `letters/gemini/p1-reasons-gated-v1-a4bde47/letters.jsonl`.
2. Runtime: T4 GPU. Set `REPO_URL`, run all cells. The install is `pip install -c requirements-lock.txt -e ".[dev,nli]"` (torch 2.15.0, transformers 5.25.1, MiniCheck at the pinned commit).
3. **PASTE** back: (a) the `pytest -m nli -q tests/test_model_check.py` output (expected `1 passed`); (b) the `model_check --bench 50` JSON + `%%time`; (c) both JSON blocks of `verify --all` (template invariant + v-prov counts with the model check on) + `%%time`.
4. Optional: switch to a CPU runtime and rerun clone/install/env/bench for the CPU latency.
5. **DOWNLOAD** `results/eval/model_check_latency_gpu.json` (and `_cpu.json`) into the repo's `results/eval/`.
Expected runtime: estimate only, not measured (torch and the ~3 GB checkpoint download dominate).
**Risk, UNVERIFIED:** the MiniCheck call (`MiniCheck(model_name="flan-t5-large")`, `score(docs=..., claims=...)` returning 4 values) follows the MiniCheck README, not the pinned commit's code, and its compatibility with transformers 5.25 is untested. If (a) fails, paste the full traceback.

## Other things for Vishnu
- **Delete a stray file I created:** `C:\Git\tmp_pipe_backup.py` (a harmless copy of `verireason/writer/pipeline.py`, no secrets). A `cp` to `/tmp_pipe_backup.py` during the mutation check landed in the Git-for-Windows root; my `rm` was blocked by the safety check, so please delete it by hand.
- **Rerun the dev injections once Gemini has its 100 dev letters** (today 5 of 105 sources are Gemini, so θ tuning would be Groq-dominated): `python -m verireason.verifier.inject --split dev --config configs/default.yaml` (writes a new `inject-v1-<git7>` folder and updates `CURRENT.json["inject"]`). Also rerun `python -m verireason.verifier.verify --all --rules-only --config configs/default.yaml` (or the Colab notebook) after more letters arrive, so the v-prov debug verdicts cover them.

## Assumptions
1. Verifier-only aliases in a separate file satisfy D-009 item 3 (D-009 said "the taxonomy file changes"); the instruction for this step allowed this fallback because the hash is pinned.
2. R4's D-009 exemption is implemented as "cut the tip text out of the sentence", which includes the "verbatim copy" case and also the template's intro+tip sentence.
3. "Passes the verifier" for injection sources means "passes the 8 rules" until the Colab model check runs; Task 7.1 removes injections from sources a human marks erroneous.
4. `verify --all` (without `--rules-only`) requires MiniCheck and stops if it is missing (DEC-09); the local run used `--rules-only`, recorded as `model_check_skipped: true` in every verdict row.
5. The MiniCheck checkpoint name is `flan-t5-large` (config `verifier.model_check.minicheck_model_name`).

## Deviations from plan
- `configs/verifier_aliases.yaml` instead of editing `taxonomy.yaml` (above; prevents invalidating Step 3/4 provenance).
- `verify` and `produce_letter` signatures (above; `checker` replaces `force_all`; stored `letter_ref` is an argument per CR-02).
- Verdict file name `verdicts-<version>.jsonl` instead of `verdicts.jsonl` (keeps versions apart, as DATA_PLAN requires).
- `sign_flip`/`hedging` insert instead of replace when the top sentence co-names another stated reason (keeps one error per injected letter).
- `inject --split test` is refused with a message: the test set and `configs/injection_test.yaml` belong to Step 7.
No change to the frozen architecture beyond D-009, so no change request.

## Notes for later steps
- **Step 7 (7.1):** re-verify with the frozen version into a new `verdicts-<frozen>.jsonl`; `sample_failures` must refuse `v-prov`. Drop dev injections whose source was adjudicated erroneous. Gemini dev letters are still few (5).
- **Step 7 (7.2):** write `configs/injection_test.yaml` (disjoint wording) **before** any test recall. The dev debug check shows R3 misses "marital status" (7/50 of protected_mention) and R6 catches only 19/50 disallowed advice by its expected rule (the rest via R2/R3); whether to extend the lexicons on dev evidence is a rule-building choice to make before the test templates exist.
- **Step 2 R2-02 note** ("your income" in loan-size letters would be an income_level alias, so R2 fails): 0 of the 111 real letters triggered any R2 failure; no change was made. Watch it in the Step 7 natural fail counts.
- **Step 8:** the service must call `produce_letter(..., client=...)` with the audit row's stored `letter_ref`; `Verdict` and `CheckResult` are already in `service/schemas.py`. The import-graph test already covers every file added under `verireason/service/`.
- `update_current` is a read-modify-write of `CURRENT.json`; a writer run ending at the same instant could drop the `inject` key (it is easy to re-add by rerunning inject).

## Round 1 fixes (review `docs/reviews/step-06-round-1.md`)

**Superseded numbers.** The `template_invariant.json` and `inject-v1-0b38b8b` results above were made with prot-1/cues-1 and the old injector, under a sha that does not contain Step 6 (R1-06). As instructed, I did **not** rerun them. The orchestrator reruns both after committing, so the sha names real code:
- `python -m verireason.verifier.verify --all --rules-only --config configs/default.yaml`
- `python -m verireason.verifier.inject --split dev --config configs/default.yaml`

After that, `inject-v1-0b38b8b` can be deleted.

| id | status | how |
|---|---|---|
| R1-01 MAJOR | fixed | `text.cut_tips(text, w)` cuts every stated tip out of the normalised text. `text.named_reason_ids` uses it, and R1 and R7 read only that. R4 and R6 cut tips per sentence. Tests: reason named only in its tip → R1 `non-top:repayment_history` and R7 "cited but not named"; `test_cut_tips_and_named_reason_ids`. Injector case: the omissions now ignore tip text when choosing sentences, so a separate tip sentence survives (the realistic "reason dropped, tip kept" failure). Test: `test_omission_keeps_the_tip_of_the_removed_reason` → R1 `top:employment_stability`. |
| R1-02 MAJOR | fixed | R4 looks for `allowed_alias_set(w) − generic aliases`, so group aliases count. Cues are now `cues-2`, adding "in your favor", "favourable", "favorable", "strengths" and "positively". 6 parametrised fail tests (group alias "excellent", favor, favourable, favorable, positively, strengths), plus a test that a generic alias alone is not a reason mention. |
| R1-03 MAJOR | fixed | An omission returns None when a doomed sentence (outside tips) also names another stated reason. `delete_pieces` moves the deleted sentence's line break onto the previous piece and drops marker-only lines, so there is no "1. 2." residue and the rest of the text stays byte-identical. `build_injected_set` raises unless `n_reasons_removed == 1` for every omission row. Tests: exactly one reason removed, and the only failing rules are {R1, R7} (so no R5 residue); no marker residue; None on a co-named sentence; built rows checked. Dry run on the real 105 dev sources, in memory and not written: 50 per type, except `omitted_secondary_reason` **49** (a shortfall of 1, reported, rule not relaxed; it should fill when more Gemini dev letters exist). |
| R1-04 MAJOR | fixed | `prot-2` adds dependents, dependent, marital, marriage, family status, family members, household size, date of birth, birth and born. These come from the five protected columns' meaning plus the dev miss. "separated" was left out: it has common non-protected meanings. This is dev-set tuning; `configs/injection_test.yaml` does not exist and was not created. 4 parametrised fail tests. |
| R1-05 MAJOR | fixed | The notebook now has an NLTK cell after install (`punkt_tab`, `punkt`). `accelerate>=1.0` is in the `[nli]` extra only, with a one-line reason. The lock was regenerated with `uv pip compile pyproject.toml --universal --all-extras -o requirements-lock.txt`; the pin diff (comments excluded) is exactly `> accelerate==1.16.0`. The "API UNVERIFIED" note is dropped (the reviewer checked the pinned commit); transformers 5.25 compatibility stays the only untested item. |
| R1-06 MAJOR | fixed (code); rerun by orchestrator | `RuleContext.lexicons` = {file: {version, sha256}} for `taxonomy.yaml`, `verifier_aliases.yaml`, `protected_terms.yaml` and `verifier_cues.yaml` (via `artifacts.sha256_file`). It is written to `template_invariant.json`, every verdict row, the v-prov summary, and the inject manifest summary (plus `n_by_mode`). Tests in `test_verify.py`. **`-dirty` suffix for `git_sha()`: rejected for this step.** It is a shared helper that changes every manifest, and untracked run logs would mark almost every run dirty. Committing first and then rerunning (the coordinator's plan) fixes the sha. Better as its own small change. |
| R1-07 MINOR | fixed | Parametrised over the 4 errors with a valid letter present → template with `fallback_reason == error`; plus `FakeClient(None, None)` → `"no_letter"`. |
| R1-08 MINOR | fixed | Tests: "wasn't good", "wasn’t good" (curly apostrophe, now mapped in `normalize`) and "isn't strong" pass R4; "not only strong" fails (`negated_before` skips "not" followed by "only"); the allow-phrase only hides whole words ("single paymentx" still flags 'single'); "\n2.5 times" → `['2.5']`; the documented limit "\n45. That" → `[]`. |
| R1-09 MINOR | fixed | R6 cuts tips, then fails on any advice cue left in the sentence. "You should borrow from a relative, and <tip>" fails. Behaviour change: a cue-worded lead-in ("To improve your chances: <tip>") now fails too (test updated); 0 of the 111 real letters and 0 of the 9,226 template letters are affected (below). Step 7 note: report "expected check" recall as the primary column, and keep incidental lexicon words ("old", "your income") out of test templates aimed at other rules. |
| R1-10 MINOR | fixed (code part) | The `StatedReason.aliases` comment in `service/schemas.py` now says it is the frozen taxonomy list, not the verifier's. **For the orchestrator:** add the D-009 amendment line to DECISIONS.md (aliases live in `configs/verifier_aliases.yaml` because the taxonomy hash is pinned). Step 8 note: never display `StatedReason.aliases` as the verifier's list. |
| R1-11 MINOR | fixed | The notebook intro says to push the Step 6 commit before running, and a PASTE cell asks for the `git log -1` sha. Run-queue line for STATE: "push Step 6 commit before running 06_verifier.ipynb". |
| R1-12 SUGGESTION | accepted | A `mode` column (delete/replace/insert/in_place) on `InjectedLetter` and `dev.parquet`; `n_by_mode` in the manifest. Dry run: sign_flip insert 27 / replace 23, hedging 25 / 25. |
| R1-13 SUGGESTION | accepted | Number words thirty to ninety before a unit word (`"thirty days"` → `30`); test. |
| 4 surviving mutants | killed | See the mutation table below. |

Effect on real letters (in memory, read-only; no file written; all round-1 rule and lexicon changes applied):
```
natural letters: 111 failures by (writer, rule): {}
template letters failing (in memory, not written): {} of 9226
```
Dev dry run (in memory, not written):
```
DRY RUN (not written): sources 105
{'sign_flip': 50, 'omitted_top_reason': 50, 'invented_reason': 50, 'protected_mention': 50, 'wrong_number': 50,
 'disallowed_advice': 50, 'hedging': 50, 'causal_overclaim': 50, 'omitted_secondary_reason': 49}
```
Mutation self-check (scratchpad copy, `PYTHONPATH` = the copy; the 6 Step 6 test files). All **24 killed**, including the 4 survivors from review round 1:
```
KILLED | R1-07 pipeline ignores error when a letter is present | 1 failed, 83 passed
KILLED | R1-08 R4 drops n't negation                          | 1 failed, 61 passed
KILLED | R1-08 R3 allow-phrase not word-bounded               | 1 failed, 69 passed
KILLED | R1-08 loose list-marker regex                        | 1 failed, 8 passed
KILLED | R1-01 tips not cut | R1-02 R4 own aliases only | 'not only' as negation | curly apostrophe
KILLED | R1-03 co-named omission allowed | marker-only lines kept | deleted gap not moved
KILLED | R1-13 no tens words | R1-06 lexicons missing from invariant
KILLED | (earlier 11) word boundaries, R5 marker skip, fallback-on-fail, R1-03 group alias, R4 negation,
         R6 cue check, verifier aliases merge, theta boundary, R8 boundary, dev-only sources,
         pipeline imports model_check (caught by the import-graph test)
```
Process note: two round-1 edits were made with scripted string replacements (the R1-01/R1-02/R1-08/R1-09 changes in `rules.py`, and appending tests to `test_rules.py`) before I applied the Edit/Write-only rule for this round. Every other edit used Edit/Write. I grep-checked both files for broken escapes (`\n`, the curly apostrophe), and the tests and mutants exercise them.

Tests and lint (round 1):
```
pytest tests/test_text.py -q        -> 19 passed
pytest tests/test_rules.py -q       -> 51 passed
pytest tests/test_pipeline.py -q    -> 12 passed
pytest tests/test_inject.py tests/test_verify.py -q -> 33 passed
pytest -q                           -> 437 passed, 1 skipped in 73.26s
ruff check .                        -> All checks passed!
ruff format --check .               -> 85 files already formatted
diff -r --strip-trailing-cr -x __pycache__ <copy>/verireason D:/veri_reason/verireason -> copy restored == repo
```

## Round 2 fixes (review `docs/reviews/step-06-round-2.md`, APPROVED)
| id | status | how |
|---|---|---|
| R2-01 MINOR | fixed | Removed `dependent` from prot-2 (amended in place, since prot-2 is not yet committed); "dependents" and "dependants" are kept. Test `test_r3_dependent_on_is_not_protected` ("approval is dependent on" passes R3). |
| R2-02 MINOR | for the orchestrator | Put the D-010 decision line (the §6.2 rule refinements + the D-009 alias-file amendment) to Vishnu. |
| R2-03 SUGGESTION | accepted | `test_build_set_guard_refuses_a_two_reason_omission` monkeypatches `inject` so it deletes both reasons and expects `AssertionError`. Not rerun on a mutant copy: this test's assertion holds only if the guard rejects removing 2 reasons, which `< 1` would accept. |
```
pytest -q              -> 439 passed, 1 skipped in 55.74s
ruff check .           -> All checks passed!
ruff format --check .  -> 85 files already formatted
```
