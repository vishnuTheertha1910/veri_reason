# Lesson 01: the whole of VeriReason in one read

**Written 2026-12-08 for Phase C (D-015: one combined lesson).** You need to know random forest and gradient boosting. Every other idea starts with an everyday example, then gets its name.

**Sources:** `README.md`, `docs/DECISIONS.md`, `docs/RESULTS.md`, step reports 00-09, `results/`, and the code under `verireason/`.

**About numbers.** Every number below comes from a file in `results/` or from a step report. Step 7 results (verifier recall, human evaluation, headline verdict) are **PENDING**. Never quote a PENDING number. Never invent one.

**Three facts to say correctly, always.**
- The data is **Home Credit Default Risk** (Kaggle). Its country is not documented. **It is not Indian data.**
- RBI's FREE-AI report (13 Aug 2025) is a committee report. Say the work is **"aligned with"** it. Never say it "requires" anything.
- Most ideas here have **prior art** (Explingo, Mermigkis et al., Pratama and Tseng, Lin and Wang, and others). We claim none of them.

---

## 1. The whole system in one picture

**The problem, with an analogy.** A shop refuses a customer. The law says: "tell him the main reason in writing." A bank has the same duty (RBI Fair Practices Code, circular of 6 March 2007). But a bank's reason comes from a machine-learning model, and three things can go wrong:
1. The honest reason is "an outside score we cannot explain", or it is a protected thing such as age.
2. A second, equally accurate model would give a different reason.
3. The AI that writes the letter can say something the model never said.

**The fix, in one line each.**

```
applicant row (132 model features; 5 protected columns removed)
   |
   v
[1 SCORE]    XGBoost -> PD (probability of default) -> reject if PD >= threshold (top 20%)
   |
   v
[2 BLAME]    TreeSHAP -> blame per feature -> added into 13 reason families -> top 3 pushing to reject
   |
   v
[3 GATE]     40 near-equal models vote. Family kept as "specific" only if >= 80% of models
   |         also put it in their top 3. Else coarser wording, or dropped, or generic.
   v
[4 WRITE]    LLM (Groq) writes the letter from the small gated JSON (no raw numbers, no real ID)
   |
   v
[5 CHECK]    8 deterministic rules.  pass -> send the LLM letter.  fail -> send a fixed template letter
   |
   v
[6 AUDIT]    one row in SQLite: reasons, versions, verdict, path used, latency (edits blocked)
   |
   v
[7 WATCH]    Streamlit dashboard behind a password
```

The live service uses the 8 rules only. A second checker, MiniCheck, runs **offline** for evaluation (DEC-09).

### One applicant, end to end

Applicant `letter_ref 4666345937` (internal id hidden from the LLM). This is a dev-set applicant, real output from `artifacts/reasons/reasons-gated-v1-a4bde47/reasons.jsonl` and `artifacts/letters/groq/.../letters.jsonl`.

| Hop | What happens | Real data |
|---|---|---|
| Score | model gives PD, policy compares it with the threshold | PD **0.194**, threshold **0.118** (the 80th percentile of validation PD). 0.194 >= 0.118, so **reject** |
| Blame | family SHAP, in log-odds, for the top 3 families | rank 1 `credit_bureau_score` = **+1.037**; rank 3 `recent_credit_applications` = **+0.098**; rank 2 = `employment_stability` |
| Gate | share of 40 models that also have the family in their top 3 | bureau score **1.00**, recent applications **0.95**, `employment_stability` **below 0.80**, so dropped |
| Reasons JSON | `stated` has 2 reasons; `dropped_unstable` = `["employment_stability"]` | bureau label: "information received from external credit information sources" (no tips); recent applications gets 1 allowed tip |
| Letter | Groq `openai/gpt-oss-120b` writes it | "The decision was based on information received from external credit information sources and the number of recent credit enquiries and applications in your name. Spacing out new credit applications reduces the number of recent enquiries on your file." Plus the grievance contact. `families_cited` = those 2 families |
| Check | 8 rules run on the letter | The letter names exactly the 2 stated reasons, no protected word, no invented number, only the allowed tip. (At Step 6 all 106 cached Groq letters passed the rules, 0 failed.) |
| Audit | in the service, one row per request | `client_key_id`, `pd`, `reasons_json`, `path_used`, `verdict_json`, `final_letter`, timings |

Notice three things you can say in a viva:
- The **#1 reason is opaque**. The customer learns only "outside credit information". That is honest, and it is common: **65.6%** of rejected applicants have an opaque top reason (`results/audit/unsayable.json`).
- `employment_stability` was the model's #2 blame, but equally good models disagreed on it. The gate **dropped** it. The letter does not say something that depends on the training seed.
- The letter says nothing about age, gender or family. Those columns never entered the model.

---

## 2. Part by part

Each part: what it does, why it exists, where to point, the real result, and the one decision behind it.

### 2.1 Data and features (Step 0-1)

**Analogy.** A cook prepares ingredients before cooking. If the cook cuts vegetables one way for practice and another way for the real meal, the dish changes. So the same chopping code runs in training and in the service.

**What it does.** Reads Home Credit tables, builds one row per applicant: 11 application columns, a few ratios (like loan ÷ income), and 14 aggregates from `bureau`, `previous_application` and `installments_payments`. Removes 5 protected columns: `CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS` (DEC-04). Result: **132 model features** after one-hot encoding (the number in `results/audit/recoverability.json`).

**Point to.** `verireason/data/features.py`: `build_application_features`, `check_no_protected` (raises if a protected column is left), `apply_schema` (the service uses it to force the training layout), `instalment_level` and `aggregate_installments`.

**Test that proves it.** `tests/test_features.py` has a test that fails if protected columns are not dropped. The builder's mutant "protected columns not dropped" was killed (step-01 report).

**Real result.** Test split n = 46,127. Test AUC **0.7777** [0.7702, 0.7856] (`results/model/baseline.json`).

**CR-01, the split-payment bug (D-004, D-005).**
- *Everyday picture.* You pay your rent of 10,000 in two parts: 6,000 and 4,000. A careless clerk looks at each part alone and writes "underpaid" twice.
- *What happened.* Version 1 of the installment features looked at each payment **row**. Some instalments are paid in several rows. The Step 1 real run showed **99.77%** of per-row "underpaid" flags were false (`share_false_underpaid_rows` 0.9977 in `results/eda/installment_split_check.json`). The Spearman correlation between the per-row and per-instalment `underpaid_share` was only **0.100**.
- *Rule fixed beforehand (D-004).* A change request was to be raised if more than 10% of flags were false or the Spearman fell below 0.9. Both conditions fired.
- *Fix (D-005).* First group rows into instalments by (`SK_ID_PREV`, `NUM_INSTALMENT_NUMBER`, `DAYS_INSTALMENT`), then compute all 4 INST_* features. Underpaid means `paid < due - max(due x 1e-6, 1.0)`. After the fix: 2,806 underpaid instalments. `schema_version` went from 1 to 2.
- *Known limit.* 2,891 instalments have no recorded payment. They count as unknown and are left out of both shares.

**Decision: remove protected columns from the model (DEC-04).** Alternative: keep them and "never mention them". Vishnu first chose that, then changed it. Why: if age drives the score and the letter hides it, the letter is **unfaithful**. Removing it avoids the dilemma.
**Honest limit, measured.** The columns left can still stand in for the removed ones. A small model rebuilds `CODE_GENDER` from the 132 features with AUC **0.886**, and `DAYS_BIRTH` with R² **0.672** (`results/audit/recoverability.json`). 11 of 660 feature-attribute pairs have association 0.3 or higher. We report this. We do not hide it.

### 2.2 The model and the policy (Step 1)

**Analogy.** A teacher gives each student a risk score. The school then decides "the riskiest 20% do not get the scholarship". The score and the cut-off are two different things.

**What it does.** XGBoost gives PD. A policy turns PD into a decision.

**Point to.** `verireason/model/train.py` (reference model, tuned on validation) and `verireason/model/policy.py`:
- `fit_threshold(pd_valid, reject_share)`: the `1 - reject_share` quantile of validation PD. Uses **validation** data so the test set stays clean.
- `decide(pd_scores, threshold)`: `pd_scores >= threshold` means reject. A PD exactly at the threshold is rejected.

**Real result** (`results/model/baseline.json`):

| quantity | value |
|---|---|
| threshold (reject top 20%) | 0.1183 |
| rejected on test | 9,226 of 46,127 |
| default rate of approved / rejected | 4.49% / 22.41% |
| sensitivity: reject 10% | threshold 0.1861, rejected 4,602, default rate of rejected 29.92% |

The AUC is the same (0.7777) at both cut-offs, because AUC does not depend on the threshold.

**Decision: reject the top 20% (DEC-03).** Alternative: a fixed PD cut-off such as 0.5. With about 8% defaults a 0.5 cut-off would reject almost nobody. A share-based policy gives a known number of rejections. The cost: the cut-off is a business choice, not a result of the data. A viva answer: "Why 80%?" has two meanings. **Approve 80%** is DEC-03, a policy choice, with 10% shown as a sensitivity. **Gate at 80%** is tau, see 2.4.

### 2.3 SHAP reasons and families (Step 2-3)

**Analogy.** Five friends share a taxi bill, and you want to know who caused most of the cost. SHAP splits the final score among the features, like splitting the bill. The split always adds up exactly.

**Tiny worked example (log-odds).** The model's score is in log-odds, the thing XGBoost adds up tree by tree. Base score -2.5. Feature blames: bureau +1.0, repayment +0.4, income -0.2. Margin = -2.5 + 1.0 + 0.4 - 0.2 = -1.3. PD = 1 / (1 + e^1.3) = 0.214. That is **additivity**: base + blames = margin. The code checks it.

**Why families.** A customer cannot read "EXT_SOURCE_3". We add (sum) the blame of all features in one family. 13 families in `configs/taxonomy.yaml`: `repayment_history`, `existing_debt`, `recent_credit_applications`, `prior_refusals`, `loan_vs_income`, `income_level`, `employment_stability`, `assets`, `documents_verification`, `housing_residence`, and the opaque `credit_bureau_score` and `other`, plus the protected `personal_demographics`. Opaque families get vague wording and no advice tips.

**Why sum, not average.** Blame adds up by design. A sum keeps the family total equal to what the family really pushed on the score. An average would shrink a big family like `housing_residence` (56 features) unfairly.

**Point to.** `verireason/reasons/shap_groups.py`:
- `feature_contribs(booster, X)`: XGBoost's native `pred_contribs` (TreeSHAP) per feature.
- `family_matrix(feature_names, tax)`: a 0/1 matrix, features x families. Family SHAP is `contribs @ matrix`.
- `check_additivity(F, bias, margin, tol)`: raises `ShapAdditivityError` if base + sum of families differs from the margin by more than the tolerance (1e-3).
- `ranked_positive(F, k)`: the top k families with SHAP > 0, because only things pushing **towards reject** can be reasons.

`verireason/reasons/engine.py`: `stated_reasons`, `assemble_reasons`, `build_reasons`. These produce the `Reasons` object that is stored as `reasons.json`.

**Real result.** `family_top1.csv` shows how often each family is the #1 reason. Opaque top reason: **65.6%** of the 9,226 rejected. An opaque family somewhere in the top 3: **85.7%**. `other` as #1: 1.2%. (`results/audit/unsayable.json`.)

**Decision: native TreeSHAP, summed per family (not LIME, not a surrogate).** TreeSHAP is exact for trees and fast, and its additivity gives a check. **Limit to say out loud:** SHAP describes the **model**, not the person. "The model leaned on this" is not "this caused the default".

### 2.4 The stability study and the gate (Step 4)

**Analogy.** Forty teachers mark the same exam. If 35 of 40 give the same top mistake, you trust it. If only 20 do, the "main mistake" depends on which teacher you got.

**What it does.**
1. Train **40** XGBoost models that differ only in seed, `subsample` and `colsample_bytree` jitter, all within **0.005** validation AUC of the best one (the Rashomon set, DEC-05, DEC-06).
2. For each rejected applicant and family, P = the share of the 40 models that put that family in their top 3.
3. The gate: P >= tau (0.8) means say it **specifically**. Else if the coarse **group** (credit history, affordability, application profile) has P >= 0.8, say the group in coarser words, no tips. Else drop it. If nothing remains, use generic wording.

**Point to.** `verireason/model/rashomon.py` (trains the set), `verireason/reasons/stability.py` (computes P, U, the sweeps) and `verireason/reasons/gate.py`:
- `slot_levels(F_ref, P, Pg, groups, tau, k)`: the vectorised decision, SPECIFIC / COARSE / DROPPED / EMPTY. `P >= tau` passes, so P exactly 0.8 is stable.
- `apply_gate(...)`: for one applicant, returns `(stated, dropped_unstable)`. It merges a second family of an already-said coarse group, and returns a generic reason if nothing is stated.

**Real results** (`results/stability/summary.json`, `tau_tradeoff.csv`):

| quantity | value | meaning |
|---|---|---|
| models in the set | 40 | |
| **U**, rejected with at least 1 unstable reason in top 3 | **0.3685** [0.3538, 0.3773] | about 37% of letters would have had a reason that a near-identical model would not give |
| **U1**, top reason unstable | **0.0021** | the #1 reason is almost always stable, because it is usually the bureau score |
| mean top-3 Jaccard vs reference | 0.879 | on average the top-3 sets overlap strongly |
| top-1 family differs in fewer than half of models | 4.56% disagree | |
| **Multiplicity** | **27.2%** | 27.2% of rejected applicants would be **approved** by at least one of the 40 models |
| each model alone rejects | about 92-93% of the reference's rejections | |

The intervals are over the **40 models**, not over applicants.

**The 27% multiplicity finding, in plain words.** Many equally accurate models exist (the **Rashomon effect**). They give different answers for the same applicant. This is called **predictive multiplicity**. For about 1 in 4 rejected applicants, some equally good model would have said "approve". So even the decision is not model-independent. This is a headline finding (D-007). Say it with its limits: our 40 models differ only by seed and sampling, so this is a **lower bound**.

**Tau sweep** (`tau_tradeoff.csv`): U = 0.175 at tau 0.5, 0.369 at 0.8, 0.673 at 1.0. Generic-only letters: 0.01% at 0.8, 0.39% at 1.0.

**Decision: keep tau = 0.8 (D-007).** Alternative: 1.0 (all 40 agree). At 1.0, many sayable reasons are dropped (U jumps to 0.673) and more letters become vague. 0.8 balances "steady" with "useful". Related fix: D-006, the confidence-interval rule. The percentile bootstrap could leave U outside its own interval, so the verdict uses the **hull** [min(U_lo, U), max(U_hi, U)]. It was fixed before the real run.

**Say clearly:** unstable does **not** mean false. It means an equally good model would rank it differently.

### 2.5 The letter writer (Step 5)

**Analogy.** A clerk gets a form with the approved reasons and writes a polite letter. The clerk must not see the customer's real ID, and must not add new facts.

**What it does.** `to_writer_input` (`reasons/engine.py`) builds a small input: stated reasons, allowed tips, the `letter_ref`. No raw feature values. `verireason/writer/prompts.py` builds the messages; `llm_client.py` calls the provider; `batch.py` makes the cached letters for evaluation.

**Real result** (`results/writer/generation_stats.json`): Groq `openai/gpt-oss-120b`, **200 letters** (100 dev, 100 eval), malformed rate 0.0, timeout rate 0.0, latency p50 **1328 ms**, p95 **2426 ms**. Gemini `gemini-3.5-flash`: 23 letters, all from the dev partition. They are **illustrative only, not held out, no headline claim** (D-014). Actual cost: 0 INR (free tier). List-price cost per 1,000 letters: **PENDING**.

**CR-02 (D-008): reasoning tokens.**
- *Everyday picture.* You give a student a 400-word exam page. The student uses all 400 words for rough work and writes no final answer.
- *What happened.* Both models used `max_tokens = 400` on **hidden reasoning**, so they returned no letter.
- *Fix.* `max_tokens: 1200` and `reasoning_effort: low`, with a headroom rule (raise to 2,400 once if truncated; more needs a new change request). A Groq "max completion tokens reached" error counts as `length`. The writer settings are now part of every reported result. The real Groq letters use 395 output tokens for our example, well within 1200.

**CR-02, privacy and the `letter_ref`.** The engine had been sending the Kaggle `SK_ID_CURR` to the LLM providers. That breaks the privacy rule (ARCHITECTURE §10). Fix: each applicant gets one random 10-digit `letter_ref` (like `4666345937`), written once to `artifacts/letters/letter_refs.parquet` (exclusive create, append-only). Providers never see the real ID. `check_no_local_id` (in `writer/pipeline.py`) refuses to call the LLM if the real ID leaked into the input. Honest note: five early smoke calls had already sent one **public** Kaggle id. No personal data was involved.

**Decision: Groq as the default writer (D-012), 200 letters per writer (D-010).** Alternative: more letters (the plan said 300 or 400). Free-tier quotas (Groq about 1000 requests/day; Gemini 20/day) made that cost days. Price: wider intervals. At a 5% error rate, the Wilson 95% interval is about 2-11% at n = 100.

### 2.6 The verifier: 8 rules, then MiniCheck (Step 6)

**Analogy.** A bank clerk checks a typed letter against the file: right reasons? Wrong reasons? Forbidden word? New number? Wrong advice? If anything is off, he does not send it. He sends the standard printed letter instead.

**The 8 rules** (`verireason/verifier/rules.py`, `RULES`):

| # | Function | Fails if... |
|---|---|---|
| R1 | `missing_reason` | a stated reason is not in the letter |
| R2 | `invented_family` | the letter names a reason family that was not stated |
| R3 | `protected_mention` | gender, age, marital status, dependents etc. appear (lexicon `prot-2`) |
| R4 | `direction_reversal` | the letter says a reason helps you ("in your favour"), or negates it |
| R5 | `unsupported_number` | a number appears that is not allowed (list markers "1." are ignored) |
| R6 | `disallowed_advice` | advice is given that is not an allowed tip |
| R7 | `families_cited_mismatch` | the `families_cited` field disagrees with the text |
| R8 | `missing_required_element` | no grievance contact, or the letter is too long (more than 180 words) |

**The safety promise** is in `verireason/writer/pipeline.py`, `produce_letter`: template mode returns the template; an LLM error returns the template (`fallback_reason` = the error); a rule failure returns the template (`verifier_fail`); only a clean pass returns the LLM letter. It also raises if the config says the model check runs in service (DEC-09).

**Real result.** `results/eval/template_invariant.json`: the fixed template letter for all **9,226** rejected applicants fails **0** of the 8 rules. This matters: the fallback itself is always valid. Without the verifier aliases, 2,735 template letters would have failed, and without the tip exemption 2,236. That is why those fixes (D-009, D-011) exist.

**MiniCheck (offline only, DEC-09).** A small model that checks whether each sentence of the letter is supported by the input. It runs on Colab for evaluation. It is not in the live service. The threshold theta is tuned by Youden's J on dev data (D-014): recall minus false-alarm rate. **Theta and recall per error type are PENDING** (Step 7).

**Decisions to know.**
- *D-009, D-011:* verifier-side fixes instead of changing the writer prompt, so cached letters stay valid. Five rule refinements, all making it stricter.
- *DEC-10:* test errors are **injected templates** written by the rule author (`verireason/verifier/inject.py`). Recall on them is probably an **upper bound**, because the rules and the injections come from the same person. Said in the README, always.
- *Why not trust an LLM as the checker:* see section 4.

### 2.7 Evaluation (Step 7)

**Analogy.** Before you trust a smoke alarm, you test it with real smoke, not only with the button on the alarm.

**What it does.** `verireason/eval/` holds: `adjudicate.py` (Vishnu marks dev letters), `verifier_eval.py` (recall per error type), `human_eval.py` (the 50-letter pack), `headline.py` (the pre-registered verdict), `stats.py` (`wilson(k, n)` for confidence intervals). The question it answers: "Is instability a real problem for letters?" The rule for the answer is written **before** any label exists (RESULTS.md, headline table).

**Real results: PENDING.** Verifier recall, theta, human error rate, intra-rater kappa and the headline verdict are all PENDING. What exists: the pre-registered table. With n = 25 natural letters, "supported" needs k <= 4 erroneous letters. For k from 1 to 4 the verdict will be flagged "sensitive to settings". That follows from small n (D-012), not from a surprise.

**The single annotator (D-013).** Vishnu is the only person who labels the pack. After at least 7 days he re-labels a seeded subset of 25 letters, blind to his first labels. We report **intra-rater Cohen's kappa** (agreement with yourself, corrected for chance), not inter-annotator kappa. Limit: kappa measures **consistency, not correctness**. One person's bias sits in both passes. He also wrote the rules and the injections, so he is not blind. We rejected an LLM as second annotator because the LLM wrote the letters (circular).

### 2.8 The service and its security (Step 8)

**Analogy.** A bank counter with a ledger. You show an ID to enter. Every transaction goes into a ledger in ink.

**What it does.** FastAPI app in `verireason/service/api.py`. `POST /v1/letters` takes an `applicant_id` or an `application` dict, plus `mode` (`template` or `llm`). `GET /v1/letters/{id}/audit` returns the audit row. `GET /health` is open.

**Point to, in the order data flows.**
- `auth.py`, `require_api_key`: reads `X-API-Key`; keys come from `VERIREASON_API_KEYS` (comma-separated, so keys can rotate without downtime). Compares with `hmac.compare_digest`, in a loop that **never exits early**, so timing cannot reveal a key. Missing or wrong key gives **401** with no detail. The audit stores `key_id` = first 8 hex chars of SHA-256 of the key, never the key (D-001).
- `api.py`, `handle_letter`: features, PD, `decide`, `build_reasons`, `fresh_letter_ref`, `write_letter` (calls `produce_letter`), `audit_record`, `insert_record`. Approved applicants also get an audit row, but no letter.
- `api.py`, the **422** handler: FastAPI's default 422 body repeats each bad input value. Two problems: NaN and Infinity are not valid JSON and crashed it, and it would echo applicant data back. The custom handler returns only `loc`, `msg`, `type` (review R1-05). Protected keys in the `application` dict, and unknown keys, are refused with 422 by name.
- `audit.py`: the `letters` table with three triggers. `letters_no_update` and `letters_no_delete` raise on UPDATE and DELETE. `letters_no_replace` raises on an INSERT of an existing `letter_id` or `letter_ref` (this closed `INSERT OR REPLACE`, found in review R1-01).

**Real results.**
- Template mode on the deployed container, n = 200: client wall time p50 **982 ms**, p95 **1172 ms** (`results/service/bench.json`). Almost all of that is the reasons step (p50 968 ms).
- LLM mode: **one** call measured, 2324 ms. That is not a percentile. LLM-mode p50/p95 is **PENDING** (`--n-llm 100`).
- 597 tests passed, 1 skipped; `ruff` clean (step-09 report).
- The image holds no data, no model files and no torch (rules-only).

**Decision: API key plus password, not OAuth (D-001).** OAuth/OIDC with roles is what a real bank would use. For a student prototype, API key for machine-to-machine and a password for the demo dashboard are cheap and standard. The production path is written down.

**Limit to state first.** The audit triggers stop **casual SQL edits only**. Someone can `DROP TRIGGER` or replace the file. Real tamper evidence needs a hash chain or write-once storage. That is not built. The README says so.

### 2.9 The dashboard (Step 9)

**Analogy.** A shop manager's notice board: today's numbers, one customer's file, a chart of how steady the reasons are.

**What it does.** `verireason/dashboard/app.py`, Streamlit. Sidebar radio with three views: **Results** (headline numbers), **Applicant** (PD vs threshold, stated reasons, dropped reasons, letter text, rules verdict), **Stability** (the tau trade-off and family instability).

**Security (D-001).** A password gate sits before any page renders. The password comes from `VERIREASON_DASHBOARD_PASSWORD`, is compared with `hmac.compare_digest`, and the result is kept in `st.session_state`. If the variable is unset the dashboard **refuses to start** (fail closed). The applicant view shows only the synthetic `letter_ref`, not `SK_ID_CURR`.

**Decision: minimal Streamlit, not a custom web app (D-015).** A full web app would cost time without adding to what an examiner checks. 4 dashboard tests pass.

**Limit.** It is a demo view over committed result files. It is not a monitoring system.

---

## 3. Limitations, and how to say them in a viva

| Limitation | How to say it |
|---|---|
| Data is not Indian | "It is Home Credit Default Risk from Kaggle. Its country is not documented. I do not claim the results carry over to Indian lenders." |
| SHAP is not causal | "Our reasons describe what the model used, not what caused default in the world." |
| 40 models vary only seed and sampling | "So 37% and 27% are **lower bounds**. Other hyperparameters or model families would differ at least as much." |
| Proxies remain | "I removed 5 protected columns, but the rest can rebuild them: gender AUC 0.886, age R² 0.672. I measured it and report it. I did not claim the model is free of indirect effects." |
| Template recall is an upper bound | "The test errors are templates written by me, and the rules are written by me. Recall on them is probably higher than on real LLM errors." |
| One annotator | "Vishnu labels alone, with a re-label after 7 days. Intra-rater kappa shows consistency, not correctness, and my bias sits in both passes." |
| Small samples | "200 letters per writer, 50 in the human pack, at most 40 dev letters adjudicated. I always report n and the Wilson interval." |
| Gemini sample | "23 letters from the dev partition. Illustrative only. No claim." |
| Audit triggers | "They stop casual edits. A person with file access can drop them. Real tamper evidence needs a hash chain or write-once storage." |
| Free-tier writers | "Rate limits set the sample sizes. A provider outage falls back to the template." |
| Rules-only in service | "The online guarantee is the 8 rules. MiniCheck is offline." |
| PENDING results | "Step 7 numbers are not run yet. I do not quote them." |
| Prior-art arXiv IDs | "They come from the original brief and are not re-checked." |

---

## 4. Top 15 viva questions, with short model answers

**1. Is the data Indian?**
No. It is Home Credit Default Risk from Kaggle. Its country is not documented. I do not claim results carry over to Indian lenders. The Indian part is the **rule** we design for: RBI's requirement to give written reasons for rejection.

**2. Why 80%?** (two meanings)
*Approve 80%* (reject top 20%) is a policy choice (DEC-03), with 10% as a sensitivity. *Gate at 80%* (tau) came from the sweep: at 0.8, U = 0.3685 and 0.01% of letters are generic-only. At 1.0, U = 0.673 and more reasons are dropped. 0.8 balances steady with useful (D-007).

**3. What is SHAP?**
It splits a model's score among the features, like splitting a taxi bill. For XGBoost it works in log-odds, and base value plus all feature blames equals the score exactly. We sum feature blames into 13 families. Limit: it describes the model, not causes.

**4. Why not just trust the LLM?**
It can invent a reason, reverse a direction, add a number or give advice we did not allow. The LLM only **writes**. Reasons come from SHAP and the gate. Eight deterministic rules check the draft, and a fixed template (which fails 0 of 9,226 checks) replaces any failed draft.

**5. What is new versus prior art?**
Not new: LLM narrates SHAP and a checker checks it (Explingo, Mermigkis, Pratama and Tseng); SHAP seed-stability (Lin and Wang). Ours, once measured: stability used as a **gate on every letter** at the family level, inside a working audited service, aimed at India's written-reason rule; a count of how often the honest reason is unsayable (65.6% opaque top reason). Verifier recall per type and cost in rupees are PENDING.

**6. How do you stop gender or age reaching a letter?**
Four layers. (1) The 5 protected columns are not model inputs. (2) The API refuses them by name with 422. (3) Rule R3 fails any letter with a protected term (lexicon `prot-2`). (4) The template never contains them. Honest limit: proxies. A model can rebuild gender (AUC 0.886), and the audit reports it.

**7. What did the review process catch?**
Real bugs. CR-01: 99.77% of per-row "underpaid" flags were false because of split payments. CR-02: reasoning tokens ate the whole `max_tokens`, and the real Kaggle ID was sent to LLM providers. Step reviews also caught an `INSERT OR REPLACE` hole in the audit log, a 422 handler that crashed on NaN and echoed applicant data, and a percentile CI that could exclude its own estimate.

**8. What is the Rashomon effect, and what did you find?**
Many models are equally accurate but different inside. We trained 40 within 0.005 AUC. Result: 27.2% of rejected applicants would be approved by at least one model, and 36.9% of rejected applicants have at least one unstable reason in the top 3. Both are lower bounds, because the 40 differ only by seed and sampling.

**9. What does the gate do when a reason is unstable?**
If its coarse group is stable, it says the group in broader words, with no tips. If not, it drops the reason. If nothing is left, it says generic wording. Example: for applicant 4666345937, `employment_stability` was dropped and two stable reasons were kept.

**10. Why is the audit log not "tamper-proof"?**
SQLite triggers block UPDATE, DELETE and replacing INSERT, so casual edits fail. But a person with file access can drop the triggers or swap the file. Tamper evidence needs a hash chain or write-once storage. I state this limit in the README.

**11. Why is an LLM judge from the same family circular?**
If the same kind of model writes and judges, they share the same blind spots and style, so the judge tends to approve the writer's errors. We use deterministic rules plus MiniCheck (a separate small model), and a human for the final labels. We rejected an LLM as the second annotator for this reason (D-013).

**12. How good is the model?**
Test AUC 0.7777 [0.7702, 0.7856] on 46,127 applicants. Rejecting the top 20% gives default rates of 4.49% among approved and 22.41% among rejected. Good enough to be a realistic credit model. The point of the project is the reasons, not the AUC.

**13. Why only 200 letters and one annotator?**
It is a student project, and free-tier quotas (Groq about 1000 requests/day) make more letters cost days (D-010, D-012). So every result carries its n and Wilson interval, and the headline rule was fixed **before** labelling. With n = 25, "supported" needs 4 or fewer errors.

**14. How do you secure the service?**
API key in `X-API-Key`, keys from an environment variable, constant-time compare, 401 with no detail, key stored only as an 8-char SHA-256 id. `/health` is open. The dashboard has a password and refuses to start without one. The 422 body never echoes input. Production path: OIDC with roles (D-001).

**15. What would you do next?**
Run the PENDING Step 7 evaluation and report it with intervals. Vary hyperparameters and model families in the stability set. Replace SQLite triggers with a hash chain. Test on Indian-lender data. Add a second human annotator.

---

## 5. Check yourself

Answer in your own words, aloud or in writing. Then open the answers.

1. A rejected applicant has PD 0.194. The threshold is 0.118. What is the decision, and what does the threshold mean?
2. Why do we **sum** SHAP values inside a family, and what check proves the sums are right?
3. 27.2% multiplicity: what does it mean for a customer, and why is it only a lower bound?
4. The LLM draft says "your age was a factor". Which part of the system stops it, and what letter is sent?
5. Why do we say "the audit log is append-only by trigger" only with a warning?

<details>
<summary>Open only after answering</summary>

1. **Reject.** PD >= threshold means reject. The threshold 0.118 is not a probability the bank trusts on its own. It is the 80th percentile of validation PD, so the riskiest 20% are rejected (DEC-03). It is a policy choice. A different policy (top 10%) gives threshold 0.186.
2. Blame adds up by design, so a family's sum is what that family pushed on the score. The check is additivity: base value plus all family sums equals the model margin (log-odds) within 1e-3. The function is `check_additivity` in `verireason/reasons/shap_groups.py`; it raises `ShapAdditivityError` if it does not hold.
3. For about 1 in 4 rejected applicants (27.2%), at least one of 40 equally accurate models would approve. So even the decision depends on which good model was trained. It is a lower bound because the 40 models differ only in seed and sampling. Other hyperparameters or model types would differ more.
4. Rule R3 (`protected_mention`) fails the draft, and `produce_letter` sends the fixed template letter instead, with `fallback_reason = "verifier_fail"`. Also, age is not a model input, so it should never be a reason in the first place.
5. Because the triggers only stop casual SQL edits. Anyone with file access can drop the triggers or replace the file. Real tamper evidence needs a hash chain or write-once storage, which is not built.

</details>
