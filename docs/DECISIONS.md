# Decisions

Format: decision · options considered · choice · reason.

---

## D-001 — Access control for the service and dashboard (2026-12-02)

**Context.** VeriReason is a B2B backend service. The lender's loan system calls it, and the lender sends the letter through its own channels. Applicants never log in. The audit log, however, holds sensitive decision data, so the API and the dashboard must not be open.

**Options considered**
1. No auth: simplest, but indefensible because the audit log would be readable by anyone.
2. API key for the service + password gate for the demo dashboard: cheap and standard for machine-to-machine traffic.
3. Full OAuth2/OIDC + role-based access: what a real bank would use, but heavy for a 7-week prototype.

**Choice:** Option 2 now, with Option 3 documented as the production path.

### Step 8 additions (FastAPI service)
- Every request to `POST /v1/letters` and `GET /v1/letters/{id}/audit` must send an `X-API-Key` header.
- Valid keys come from the env var `VERIREASON_API_KEYS` (comma-separated, so a key can be rotated without downtime). Never hard-coded, never committed; `.env` is git-ignored.
- Compare keys with `hmac.compare_digest` (constant-time, so response timing can't be used to guess a key).
- Missing or wrong key → `401 Unauthorized` with no detail about which part was wrong.
- `GET /health` stays open for container health checks.
- The audit record stores a short **key id** (e.g. first 8 chars of a SHA-256 of the key) for "which client made this call", never the key itself.
- pytest: no key → 401, wrong key → 401, valid key → 200, rotated second key → 200, health → 200 without key.

### Step 9 additions (Streamlit dashboard)
- Password gate before any page renders; the password comes from env var `VERIREASON_DASHBOARD_PASSWORD` (or `st.secrets`), compared with `hmac.compare_digest`, with the result kept in `st.session_state`.
- If the env var is unset, the dashboard refuses to start (fail closed, not open).
- README note for production: use the bank's single sign-on (OIDC/SAML) plus role-based access, e.g. *customer service* sees letters and reasons; *compliance / model risk* also see audit records and SHAP provenance; *admins* manage keys.

**Reason.** It shows security awareness at near-zero cost, matches how real lenders integrate vendors (API key or mTLS between systems, SSO for staff), and gives a clean interview answer to "who can see the audit log?".

---

## D-002: Build first, learn afterwards (2026-12-04)

**Context.** Learning each step before building the next was too slow and too hard to follow for Vishnu at this stage.

**Options considered**
1. Keep the per-step teaching gate.
2. Build all steps first, then learn them in order.

**Choice:** Option 2. Teaching moves to Phase C, after Step 10. The builder → reviewer loop, Colab runs, DECISIONS and change requests are unchanged. Steps are committed locally after approval, without a `next` gate.

**Reason.** Vishnu's request. **Risk, accepted:** he will not be able to explain the code until Phase C. Phase C must finish before the viva or demo.

---

## D-015: Minimal finish for Steps 9–10 and Phase C (2026-12-08, Vishnu)

- **Step 9:** a minimal Streamlit dashboard with a D-001 password gate and three views: headline results, one applicant's reasons and letter, and stability. One builder run and a light review. The custom web app in `prompts/05-web-app.md` is **not** built.
- **Step 10:** a README (problem, how to run, headline numbers, limitations, prior art) and a short demo script.
- **Phase C:** one combined beginner-level lesson that covers the whole project, instead of one lesson per step.

**Reason.** This is a learning project. Effort goes into what examiners see and into Vishnu being able to explain the work.

---

## D-014: θ objective and Gemini reporting (2026-12-08, Vishnu: 1A, 2A)

- **θ objective: Youden's J** (recall minus false-alarm rate), measured on dev injections against Vishnu's clean dev letters, with ties going to the lower θ. This is pre-registered before `--tune-freeze`. The reviewer agreed it is sound: it does not depend on the clean/injected ratio, needs no extra arbitrary threshold, and MiniCheck runs offline only.
- **Gemini:** its letters all fall in the dev partition. They are reported rules-only and labelled "tuning set (dev), not held out, small sample, illustrative only". Gemini makes no held-out or headline claim.

---

## D-013: Single annotator with an intra-rater re-check (2026-12-08, Vishnu chose B)

**Context.** This is an individual project. No teammate annotator exists (Task 0.5's annotator item is answered "none").

**Choice.**
- Vishnu labels the 50-letter pack alone.
- After at least 7 days, Vishnu re-labels a seeded subset of 25 of the same letters, blind to the first labels.
- Report **intra-rater κ** (test–retest) with a bootstrap CI, plus raw agreement. Do not report inter-annotator κ.
- Consensus = Vishnu's first-pass labels.
- The verifier is compared against those labels.

**Limitation, stated in RESULTS and the README.** A single annotator's labels can carry one person's bias. Intra-rater κ measures consistency, not correctness.

**Rejected option.** An LLM as the second annotator, because the letters were written by LLMs and using one as the judge would be circular.

---

## D-012: DEC-15 answered; letter and human-eval scope reduced (2026-12-08, Vishnu: yes)

**Measured limits.**
- Gemini free tier, from the AI Studio screenshot: 5 RPM, 20 RPD, 250K TPM.
- Groq `openai/gpt-oss-120b`, from response headers: 1000 RPD, 8000 TPM. Tokens per day is still unread.

**Choice.**
- **Default writer: Groq** (`openai/gpt-oss-120b`). `eval.default_writer = groq`. The headline results use Groq: 200 letters (100 dev and 100 eval, per D-010).
- **Gemini** (`gemini-3.5-flash`) is a small illustrative comparison only. It generates in the background for about 2 days (≈20 per day, about 40 letters) and is reported with its n and its interval, labelled "small sample". It is never used for a headline claim.
- **Human evaluation (Step 7)** drops from 150 letters to **about 50**, with Cohen's κ reported together with its n. The pack is 25 natural Groq eval letters plus 25 injected letters from the test template set, about 3 per type.
- **Other Step 7 manual work is cut the same way.** Dev adjudication (Task 7.1 step 1) drops from 100 to **≤ 40** letters, and failure adjudication (step 4) from 100 to **≤ 30 per writer**. Natural-letter recall then has small n and is reported with its Wilson interval.

**Reason.** This is a student project meant to show understanding, not a production system. Free-tier quotas make bigger samples cost days. Every result states its n and confidence interval, and the viva covers the limitation.

---

## D-011: Verifier rule refinements from the Step 6 review (2026-12-07, Vishnu: yes)

This decision accepts five changes to the rules in ARCHITECTURE §6.2. All five came out of Step 6 review rounds 1–2, and each one makes the verifier stricter.

- **R1/R7:** an alias that appears only inside a copied tip does not count as stating that reason.
- **R4:** also checks the group aliases the letter may use, plus "in your favor/favourable".
- **R6:** stricter advice cues.
- **R5:** number words "thirty" to "ninety" count as numbers.
- **R3:** the `prot-2` lexicon, which adds marital status, date of birth, dependents/dependants and family members. It does not include "dependent", which is a known false alarm.

The lexicon was tuned on the dev set before `injection_test.yaml` existed. This decision and the D-009 amendment together cover every deviation of the verifier from §6.2.

---

## D-010: 200 letters per writer (2026-12-07, Vishnu; replaces D-009 R1-06 and the DEC-12 floor of 300)

**Context.** Groq's free daily token budget stops the run at about 100 letters a day. Gemini (`gemini-3.5-flash`) has been returning 503 for hours.

**Choice.** `--n 200` per writer: 100 dev letters and 100 eval letters.

**Cost.** The eval-set intervals are wider. Example arithmetic: at a 5% error rate, the Wilson 95% interval is about 2–11% at n = 100, against about 3–8% at n = 300. Results must report n and the interval. Any Groq vs Gemini comparison is stated as "not distinguishable" unless the intervals separate.

---

## D-009: Step 5 review R1-02 and R1-06 (2026-12-07, Vishnu chose 1A, 2A)

- **R1-02 → verifier-side fixes (A).** The writer prompt stays unchanged, so the letters already cached remain valid. Step 6 does three things:
  - rule R5 ignores list markers at the start of a line ("1.", "2.", "-");
  - rule R4 skips sentences that are a verbatim copy of an allowed tip;
  - rule R1 reads family aliases from `configs/taxonomy.yaml`, not from the frozen reasons file. Aliases are added for `existing_debt` and `loan_vs_income` (the taxonomy file changes; the labels do not).
- **Amendment (2026-12-07, Step 6 review R1-10).** The new aliases live in `configs/verifier_aliases.yaml`, not in `taxonomy.yaml`.
  - **Why:** the taxonomy sha256 `5527de0e…` is pinned in 9,226 reasons rows, the gated manifest and `shap.json`, so editing `taxonomy.yaml` would invalidate them.
  - **Validation:** the merged alias lists are re-checked by `Taxonomy.model_validate`.
  - **Caveat:** the `aliases` field in stored `reasons.jsonl` rows is the taxonomy-only list, not what the verifier accepts. Steps 8 and 9 must not label it "verifier aliases".
- **R1-06 → 300 eval letters per writer (A).** The run is `--n 400`: 100 dev letters plus 300 eval letters per writer.

---

## D-008: CR-02, writer reasoning tokens and synthetic letter refs (2026-12-07, approved by Vishnu)

**Trigger.** In real Step 5 calls, both writer models (Groq `openai/gpt-oss-120b`, Gemini `gemini-3.5-flash`) used up the frozen `max_tokens = 400` on hidden reasoning, so neither returned a letter. Separately, the engine sent the Kaggle `SK_ID_CURR` to the providers, which violates §10.

**Choice.** `docs/architecture/CR-02-writer-reasoning-tokens.md`, revision 2. Reviewed in 2 rounds and APPROVED.
- **Token cap.** Each provider gets `max_tokens: 1200` and `reasoning_effort: low`. Groq's 400 "max completion tokens reached" error counts as `length`, charged `tokens_in + max_tokens` and flagged as an estimate.
- **Headroom rule (R2-03).** On a truncated letter, set `max_tokens` to 2,400 once and rerun that provider's smoke test. Otherwise use `min(2400, ceil(2.5 × max_observed / 100) × 100)`. Going above 2,400 needs a new CR.
- **Privacy.** Each applicant gets one random 10-digit `letter_ref`, written once to `artifacts/letters/letter_refs.parquet` with exclusive create, append-only, and every cached row checked against it. That table and the service handler are the only places a ref is created. Providers never receive `SK_ID_CURR`.
- **Results.** The writer settings become part of the §1.4 primary setting and are reported with every result.

**Effect.** Architecture goes to **v1.2**. Five Step 5 smoke calls had already sent one public Kaggle `SK_ID_CURR`; no personal data was involved.

---

## D-007: Keep τ = 0.8 and report multiplicity as a key finding (2026-12-07, Vishnu, after the real stability run)

- **τ stays at 0.8.** The real τ sweep is in `results/stability/tau_tradeoff.csv`. At 0.8, U = 0.3685 and generic-only letters are 0.01%. At 1.0, U = 0.673 and generic-only letters are 0.39%.
- **Multiplicity is a headline finding.** 27.2% of rejected test applicants would be approved by at least one of the 40 equally accurate models (`results/stability/summary.json`). It goes into the RESULTS.md headline and the README.

---

## D-006: Member-bootstrap CI reporting (2026-12-05, Step 4 review R1-01, Vishnu chose B)

The frozen percentile CI stays as specified: resample all M models, the reference included, with the reference's top-k mask held fixed. On top of it:
- The **verdict interval** is the hull, [min(U_lo, U), max(U_hi, U)]. That way the point estimate always lies inside its own interval.
- `summary.json` and the τ and ε tables also report the **bootstrap mean** and the **bias** (mean − U).

**Reason.** On synthetic data the percentile CI can sit off-centre, and at τ = 1.0 U fell outside its own CI. BCa is undefined at τ = 1.0, and the basic interval can exceed 1. The method was fixed before any real stability run, which keeps the pre-registered test in §1.4 honest.

---

## D-005: CR-01, installment aggregates computed per instalment (2026-12-05, approved by Vishnu)

**Trigger.** D-004's rule fired on the real-data EDA run. 99.75% of per-row "underpaid" flags were false, and the Spearman correlation of the underpaid share was 0.102.

**Choice.** Option A in `docs/architecture/CR-01-installment-aggregates.md` (revision 2; review rounds 1–2, APPROVED).
- Payment rows are first grouped into instalments by (SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT).
- All 4 INST_* features are then computed per applicant.
- An instalment is late if its last payment date is after the due date.
- An instalment is underpaid if `paid < due − max(due × 1e-6, 1.0)`. The 1.0 is a floor of 1 currency unit.
- Instalments with no recorded payment count as unknown and are excluded from both shares. This is a known limitation: 2,891 such instalments, which Vishnu chose as option A.
- INST_COUNT now counts instalments. `schema_version` goes from 1 to 2.

**Effect.** The architecture goes to **v1.1**. The 14 aggregates, the 13 families and the letter wording are unchanged. The expected real-run count is 2,806 underpaid instalments.

---

## D-004: Split-payment change-request trigger (2026-12-04, Step 1 review R1-02, confirmed by Vishnu)

Step 1's real EDA run measures the per-row and per-instalment versions of INST_UNDERPAID_SHARE and INST_LATE_SHARE. A change request to ARCHITECTURE §4.2 is raised if either condition holds:
- more than **10%** of "underpaid" flags are false;
- the Spearman rank correlation between the two versions is **below 0.9** for either share.

Vishnu confirmed both thresholds, so the "provisional" mark in the config and report no longer applies.

---

## D-003: `family_hint` stays out of `feature_schema.json` (2026-12-04, Step 1 review R1-07)

The family mapping lives only in the Step 2 taxonomy, never in the feature schema. Adding it to the schema later would change the reference model's input hash. The orchestrator recorded this on the reviewer's recommendation. It is not an architecture change.

---

## Architecture DECISIONS (answered by Vishnu, 2026-12-02, on architecture v0.3)

Options and pros/cons are in `docs/architecture/ARCHITECTURE.md` §12. This records the choices only.

| ID | Decision | Choice | Recommended? | Note |
|---|---|---|---|---|
| DEC-01 | Python version | **3.12 everywhere** | yes | Replaces the brief's 3.11 (Colab ships 3.12; XGBoost ≥ 3.3 needs it). |
| DEC-02 | Extra-table aggregates | **~14 aggregates** (bureau, previous_application, installments) | yes | |
| DEC-03 | Approval policy | **Reject the top 20% PD**; 10% as a one-line sensitivity | yes | |
| DEC-04 | Protected attributes | **Exclude the 5 from model inputs + proxy audit** | yes | Vishnu first picked "use but never mention", then changed it after being shown that it makes letters unfaithful and needs re-review. |
| DEC-05 | Rashomon ε | **0.005 primary**; 0.002 and the bootstrap-CI ε as sensitivity | yes | |
| DEC-06 | Perturbations | **Seed + subsample/colsample jitter**; seed-only as a sensitivity if the buffer allows | yes | |
| DEC-08 | Writer models | **Gemini Flash-tier (free API) + an open model hosted on Groq's free plan** | no (rec. was Ollama on Colab) | Both writers are now quota-bound; DEC-15's options must be reframed. Check the Groq model family against the judge. |
| DEC-09 | Verifier model check | **MiniCheck, offline evaluation only**; the live service uses rules only | no (rec. was an optional extra in the service) | MiniCheck does not count as one of the 2 LLMs. The README must state that the online guarantee is rules-only. |
| DEC-10 | Test-set injection realism | **Templates only** (dev and test) | no (rec. was an open-writer rewrite) | Known circularity with the rule lexicons: test recall is likely inflated and must be reported with that caveat. |
| DEC-12 | Background-completion exceptions | **Allow the 2 named exceptions** (Task 5.5 closes at 300 letters/writer; Task 7.5 may close after Step 8 starts) | yes | An explicit, limited exception to "one step at a time". |
| DEC-13 | Cost basis | **Both actual (₹0 on the free tier) and list-price equivalent**, with source, exchange rate and date | yes | |
| DEC-14 | `REGION_RATING_CLIENT*` | **Keep in the model, move to `other` (unsayable, generic wording)**; proxy audit reports their association with protected attributes | yes | |
| DEC-16 | Hours vs scope | **A: ≥ 35 h/week for 7 weeks** (245 h, full scope, ≈ 34 h buffer per BUILD_PLAN §2) | yes | Vishnu confirms this capacity is honest. |

**Still open, by design:**
- **DEC-11** (Indian language): decided in Week 6 based on the remaining buffer.
- **DEC-15** (default writer and quota plan): decided right after Task 0.5 measures the real quotas.
