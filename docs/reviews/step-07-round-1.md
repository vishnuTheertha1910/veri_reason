# Review: step 07, round 1
Verdict: CHANGES_REQUIRED
Summary: The pre-registration order, the stats (Wilson, κ, the §1.4 hull rule) and the precomputed-score design are sound, and the 7.2 candidate design is accepted. There is one MAJOR: the human-eval pack can show a natural letter next to its own injected twin, which breaks blinding for L_human, the headline input. There are 4 MINORs and 2 SUGGESTIONs. Under the lean policy, round 2 only has to check R1-01; the MINORs can be fixed in the same pass or later.

## Findings

### R1-01 [MAJOR] The pack can contain a natural letter and an injected copy of the same letter
Where: `verireason/eval/human_eval.py` `build_pack`, lines 119–131. The natural rows and the injected rows are drawn independently, and nothing compares `source_letter_id`.
Problem:
- The 25 natural rows are drawn from about 100 Groq eval letters. The 25 injected rows come from `test.parquet`, whose sources are the same eval letters. Nothing excludes a natural pick's own injected variant, and nothing stops one source from appearing in several types.
- A simulation (25 of 100 natural; 25 injected from about 80 passing sources, with replacement across types) gives on average **6.2 of 25 injected rows whose source is also in the pack as a natural letter, and P(at least one) = 0.999**. It also gives about 3.4 repeated-source injected rows. This is an approximation: the real number of passing sources is unknown until the freeze. The direction is not in doubt.
- A twin pair has the same reference number and almost the same text. Diffing the two reveals the inserted sentence, which gives away the injected label. It also anchors the judgement of the natural letter ("the other one is the bad one"), which biases **L_human, the only L in the §1.4 verdict**. The same leak inflates `humans_missed_injected` and the mixed-set verifier-vs-human numbers.
- The guidelines (line 79) admit that Vishnu may recognise injected letters. That is a different and unavoidable bias. This one costs a few lines to remove.

Fix:
1. In `build_pack`, choose the natural rows first. Then drop from `injected` every row whose `source_letter_id` is a chosen natural letter, and choose the injected rows so that each source is used at most once across types. For example, keep a `used_sources` set while walking the seeded per-type permutation.
2. Add `test_pack_has_no_shared_sources` in `tests/test_human_eval.py`. Make the mini world big enough that the old code would fail it (one source with several types, and one source also among the natural picks).
3. Raise if a type then runs short. With about 90 or more eval sources and 2–3 rows per type, it should not.

Interview risk: "Your annotator saw the clean and corrupted versions of the same letter side by side; how is L_human blind?"

### R1-02 [MINOR] `wnt_ref` is the same edit as dev `wn_ref`, so wrong_number test recall is partly not held out
Where: `configs/injection_test.yaml` (wrong_number `wnt_ref`, `text: null`), `configs/injection_dev.yaml` (`wn_ref`, `text: null`), and `inject.inject` lines 204–207.
Problem:
- Both template ids run the identical code path: the last digit of the reference changes in place. The 5-gram test passes only because null texts are skipped.
- `pick` is uniform, so about 1/3 of the wrong_number test rows are a dev-identical edit, and R5 catches it by construction.
- The YAML header lists only the two omission types as "not disjoint, by construction". This one is missing.

Fix: choose one of the following.
- (a) Remove `wnt_ref` from the test set, so wrong_number test recall uses only `wnt_points` and `wnt_days`.
- (b) Keep it, add it to the "not disjoint" note, and report wrong_number test recall with and without `template_id == "wnt_ref"`. `recall_by_type` already has `template_id` in the table.

(a) is simpler. Either way, do it before `injection_test.yaml` is committed. After the commit it is a new template version.

### R1-03 [MINOR] Three guards have no test; 3 of my 5 mutants survived
Where: the tests for `human_eval.intra_rater`, `verifier_eval.run` and `model_scores.check_coverage`.
Problem (see "Commands run"):
- `gap_days = max(pass2) − max(pass1)` instead of `min(pass2) − …` survives. Each test pass has a single date, so a pass 2 that starts on day 3 and ends on day 8 would be accepted.
- `verifier_eval.run` with `frozen_version(cfg)` replaced by the version read from the log survives. That check is the **only** thing that stops test recall being recomputed with a config θ that differs from the frozen one (`offline_checker` reads θ from the config, not from the log).
- `check_coverage` with `complete = True` hard-coded survives. The function has no test.

(The fourth survivor, the writer filter in `natural_error_rate`, is an equivalent mutant: the pack is all default-writer by construction. It is not a finding.)

Fix:
- `test_intra_rater_uses_the_earliest_second_pass_date`, with pass-2 dates spread so that the first one is under 7 days.
- `test_run_refuses_a_config_theta_that_differs_from_the_frozen_one` (edit θ in the mini world after the freeze).
- `test_check_coverage_reports_missing_pairs` (delete one row from the fixture scores file).

### R1-04 [MINOR] The scores manifest is written but never checked
Where: `model_scores.offline_checker` and `check_coverage`.
Problem:
- Lookup is content-addressed by (sha256 of the document, claim). A changed letter therefore gives a `KeyError`, never a stale score. That part is correct, and I checked that `ModelChecker.check` and `verify` do not catch the error.
- But nothing locally checks that the parquet is the one the manifest describes (`scores_sha256`), or that the manifest's `minicheck_model_name` and `checker` equal the config's. A rescored file from a different MiniCheck checkpoint would be accepted silently.

Fix: in `offline_checker`, read `minicheck_scores_manifest.json` and raise if the file's sha256 or the model name does not match. Add one test. Also add the manifest's `scores_sha256` to the `theta_frozen` log entry, so θ is tied to the exact scores it was tuned on.

### R1-05 [MINOR] The dev-adjudication CSV is not checked for partition or later edits
Where: `adjudicate.run_tune_freeze` lines 351–360, and `verifier_eval.run` lines 222–225.
Problem:
- θ tuning uses whatever `letter_id`s the CSV holds. If a row is hand-edited or pasted in from an eval letter, that letter enters the dev-clean pool, and eval data then leaks into θ.
- `verifier_eval.run` re-reads the CSV to filter dev recall, but does not compare it with the `file_sha256` stamped in the order log. A later edit would change dev recall without anyone noticing.

Fix:
- In `run_tune_freeze`, raise if any labelled `letter_id` is not in the dev partition.
- In `verifier_eval.run`, raise if `sha256_file(dev_adjudication.csv)` differs from `require_step(cfg, "dev_adjudication")["file_sha256"]`.

### R1-06 [SUGGESTION] Pre-register what the n = 25 verdict table means before labelling
Where: `docs/RESULTS.md` (headline section).
Problem: with the real Step 4 hull at the primary setting, U = [0.354, 0.377], and Wilson upper bounds at n = 25 of 0.133 / 0.195 / 0.250 / 0.300 / 0.347 / 0.391 for k = 0…5:
- the verdict is "supported" only if k ≤ 4 of the 25 natural letters are labelled erroneous;
- at τ = 0.5 (hull [0.161, 0.186]) only k = 0 is "supported". So for any k from 1 to 4, `sensitive_to_settings` will be true.

That follows from D-012 and is not a bug. But writing this table into RESULTS **before** pass 1 makes the pre-registration visible and stops anyone from reading "sensitive" as a surprise.
Fix: add this k → verdict table, computed from the committed Step 4 CSVs, under "Headline" with the status PENDING.

### R1-07 [SUGGESTION] Make θ provably a function of dev data only
Where: the `theta_frozen` log entry.
Problem: the scores parquet also holds test-candidate probabilities, and `test_candidates.parquet` holds their types. A person *could* compute model-check test recall at any θ before freezing. The code guards `verifier_eval.run`, but not ad-hoc reads. The defence is reproducibility: re-running `tune_theta` on the stamped dev inputs must give the same θ.
Fix: stamp the sha256 of `dev.parquet`, the scores file (R1-04) and the dev CSV in `theta_frozen`. In RESULTS, state that θ = argmax J over those files and can be recomputed by anyone. No new code beyond the stamp.

## Answers to the focus items

**1. Pre-registration and leakage: sound, apart from R1-01, R1-02 and R1-05.**
- The order log is checked on every write: a prefix of steps, strictly increasing times, no repeats.
- `freeze_theta` refuses a missing or incomplete CSV.
- `sample_failures` checks every row's version.
- `run_reverify`, `verifier_eval.run` and `--build-pack` all require the later steps.
- `committed_sha` refuses an untracked or dirty `injection_test.yaml`. It is called by both `run_test` and `verifier_eval.run`. Small gap: it does not compare the commit with the `templates_commit` in the inject_test manifest. Worth one line with the R1-05 change.
- My own n-gram check (placeholders stripped, digits kept) finds **no shared 5-gram and no shared 4-gram** between the dev and test texts. Template ids and raw features are disjoint.
- **The candidate design (report choice 2) is accepted.** Candidates depend only on rule passes, which θ does not change. Selection keeps a seeded per-type prefix filtered by the source's frozen verdict, which depends on neither the injected content nor test recall. `injected_id` is zero-padded, so sorting by it keeps the seeded order. The tuning path reads only `dev.parquet` and dev letters; test candidates share no (document, claim) pair with the dev letters because their applicants differ. The remaining risk is someone reading the scores by hand (R1-07).

**2. Statistics: correct.**
- Wilson matches the closed form, and n = 0 → (None, None).
- κ uses `cohen_kappa_score(labels=[0, 1])`. The paired percentile bootstrap is seeded. Undefined replicates are dropped and counted (`n_boot_undefined`), so a reader can see any upward bias.
- Intra-rater only, as D-013 requires.
- The headline uses `U_hull` (D-006), not `U_ci`, and both Step 4 tables must agree with `summary.json`.
- The grid is τ-sweep × primary ε plus ε-list × primary τ, which is how the Step 4 tables were computed. That is a defensible reading of §1.4, and README must state the grid's shape.
- "Touching" intervals count as inconclusive. That is correct for the strict ">" in §1.4.

**3. Precomputed scores.** Missing pairs raise (`PrecomputedScorer`). `ModelChecker` and `verify` do not swallow the error, and `recall_by_type` refuses `model_check_skipped`. The manifest tie is weak (R1-04).

**4. Privacy: passes.**
- `pack.csv`, `recheck_pack.csv` and the label sheets contain only uid, reasons, tips, text and date.
- `key.csv` uses `(writer, letter_ref)` / `injected_id` and has no `letter_id`.
- `check_no_ids` refuses the forbidden columns and any whole-word applicant id in any cell of the pack, the re-check pack and the key.
- No `request_ref` exists in Step 7.
- Residual: the letter text holds the `letter_ref`, which an annotator could grep in `artifacts/letters/*/verdicts-*.jsonl`. Guideline line 55 already forbids opening verifier output. That is acceptable.

**5a. Groq "46 of 100".** The builder's count was a snapshot taken while the batch was still running. The read-only check now shows Groq `letters.jsonl` (modified 2026-12-08 09:17) with **200 rows: 100 dev + 100 eval, all `finish_reason = stop`, 200 unique ids**. Gemini has **6 rows: 5 dev with a letter, 1 dev without one**. `partitions.parquet` holds 9,226 applicants, **dev = 100** (sample_order 0–99) and eval = 9,126. The builder's precondition ("let the letter runs finish") is therefore met for Groq, so Colab can run once `injection_test.yaml` is committed and `--split test` is built. The open decision 2 diagnosis is confirmed: every Gemini letter is dev, because the batch walks sample order and the first 100 are dev. Recommendation: option (c), report Gemini as dev, rules only, labelled "not held out, small n". It needs no CR and no quota, and Gemini is outside the verdict anyway.

**5b. Is Youden J a sound θ objective? Yes. Accept it, and log it as a DECISION before `--tune-freeze`.**
- J = recall − false-alarm rate does not depend on prevalence. That fits here, because the dev pool's positive:negative ratio (about 200 model-check injections against ≤ 40 clean letters) is an artefact of the design, not of real traffic. F1 would depend on that ratio.
- "Recall subject to FAR ≤ X" needs one more arbitrary number to pre-register.
- The cost argument does not apply: DEC-09 keeps MiniCheck offline, so a false alarm has no customer cost, and weighting both errors equally is neutral.
- The design is paired: positives are made from the same dev letters, so J measures whether the inserted sentence falls below the clean-support distribution.
- Caveats for RESULTS:
  - with about 30–40 clean letters, the FAR moves in steps of about 3%, so the J curve is coarse; the full curve is already saved;
  - the positives are dev templates (DEC-10), so dev recall at the chosen θ is optimistic, and only test recall should be quoted.

## Commands run
- `.venv/Scripts/python.exe -m pytest -q` → `518 passed, 1 skipped in 70.85s`
- `.venv/Scripts/ruff.exe check .` → `All checks passed!`; `ruff format --check .` → `99 files already formatted`
- Independent n-gram disjointness check (inline Python over both YAMLs, placeholders stripped) → `5 0 []`, `4 0 []`; null-text templates: dev `wn_ref`, `da_other_tip`; test `wnt_ref` (R1-02)
- Letter counts, read only (inline Python over `artifacts/letters/*/…/letters.jsonl` and `partitions.parquet`) → groq 200 `{('dev', True): 100, ('eval', True): 100}`, finish `stop` × 200; gemini 6 `{('dev', True): 5, ('dev', False): 1}`; partitions `{'eval': 9126, 'dev': 100}`
- Wilson at n = 25 and the Step 4 hulls (inline Python, `verireason.eval.stats.wilson` and `results/stability/tau_tradeoff.csv`) → the values quoted in R1-06
- Overlap simulation (numpy, 10,000 draws, assumptions stated in R1-01) → mean 6.24 twin rows, P(≥ 1) = 0.9994, mean 3.40 repeated-source rows
- Mutation run: scratchpad copy `C:\Users\vishnu\AppData\Local\Temp\claude\s\925689981261\scratchpad\rev7` (probe: `…\scratchpad\rev7\verireason\__init__.py`; baseline 104 passed). Script `C:\Users\vishnu\AppData\Local\Temp\claude\s\925689981261\scratchpad\rev7_mut.py`, run on the 6 Step 7 test files with `-x`:
  - SURVIVED: intra_rater gap uses max(pass2) → 104 passed
  - SURVIVED: verifier_eval.run without the frozen-config check → 104 passed
  - KILLED: tune keeps the erroneous-source injections → 1 failed
  - SURVIVED (equivalent): L_human writer filter dropped → 104 passed
  - SURVIVED: model_scores --check complete always true → 104 passed

  The repo was not edited.
