# VeriReason: project brief (source of truth)

VeriReason is a portfolio and final-year project by Vishnu, a final-year B.Tech CSE (Data Science) student. Background: Python, pandas, XGBoost, SHAP (used in a sepsis-prediction paper) and FastAPI.

**Constraints**
- About **7 weeks**.
- **Colab or Kaggle-level compute.**
- **Public data only.**

**The goal has two parts, both equally important:**
1. **Build** a working, deployable, honest system, step by step.
2. **Understand** every step well enough to defend each design decision in a hiring interview without notes.

**Commitments already made on the review slides** (keep consistent unless a recorded decision changes them):
- XGBoost on Home Credit, with TreeSHAP for each applicant.
- SHAP grouped into reason families.
- A stability gate across **30+ near-equally-accurate models**: a reason is stated only if it is in the top 3 for **at least 80%** of them.
- The LLM drafts the letter. Rule checks and AI checks verify it, and the template letter is the fallback.
- Evaluation of AUC, reason stability, and verifier recall on injected errors.
- India focus: RBI's written-reason rule, cost per letter in ₹, and Indian-language letters.
- Protected attributes are never cited.
- Every letter is traced to its model version.

---

## 1. The one-paragraph pitch (memorise this — every decision should serve it)

> When a lender rejects a loan, Indian regulation requires it to tell the applicant the main reason(s) in writing. VeriReason is a **rejection-reason service**: it turns a credit model's decision into a reason that is **lawful** (never cites protected attributes), **stable** (wouldn't change under an equally good retrained model), **faithful** (the letter says what the model actually did), **in the customer's language**, and **auditable** (every letter can be traced back to the exact model version and numbers that produced it). An LLM writes the letter; a verifier checks it; if the check fails, a deterministic template letter is sent instead.

**Headline claim the project should end up able to defend (with real numbers):**
> "Most wrong rejection reasons come from an unstable model, not from the LLM — so I built guardrails for both."

Do **not** assume this claim is true. Measure it. If the data says otherwise, we report what the data says.

---

## 2. Objectives and success criteria

| # | Objective | Done when… |
|---|---|---|
| O1 | Credit model | XGBoost on Home Credit, ROC-AUC reported on a held-out test set, approval policy defined (e.g. reject the riskiest 20%) |
| O2 | Reason engine | Every raw feature is mapped to one of ~10–14 **reason families** in a YAML taxonomy; family-level SHAP = sum of member features' SHAP (valid because SHAP is additive) |
| O3 | Lawful reasons | Protected attributes never appear as reasons; a **proxy audit** reports which remaining features correlate strongly with them |
| O4 | Stable reasons | Stability study across ≥30 near-equally-accurate models; a **stability gate** states a specific reason only if it is robust; report % of rejected applicants whose #1 reason is unstable |
| O5 | Letter writer | LLM writes a letter from structured JSON in English (+ Hindi or Telugu as stretch); deterministic template letter exists as fallback |
| O6 | Verifier | Rule checks + one model-based checker; on failure → template; **recall per error type** measured on injected errors |
| O7 | Human evaluation | ~150 letters, ~50% with injected errors, labelled by **two** people; report inter-annotator Cohen's κ and verifier precision/recall vs humans |
| O8 | Service | FastAPI + SQLite audit log + Docker + pytest; p50/p95 latency and **₹ per 1,000 letters** measured |
| O9 | Ops dashboard | Streamlit page: fallback rate, error types caught, reason distribution, single-applicant explorer |
| O10 | Write-up | README with headline numbers, honest limitations, prior-art section, 2-minute demo video script; optional short arXiv/workshop note on the stability finding |

### Non-goals (do not drift into these)
- Claiming novelty for "LLM narrates SHAP + verifier". It already exists (see §7).
- SHAP vs LIME comparisons, fancy deep models, Kaggle-leaderboard AUC chasing.
- More than 2 LLMs. More than one Indian language before English is fully done.

---

## 3. Architecture

```
Applicant row
   │
   ▼
[1] Score ─ XGBoost → probability of default (PD) → approve/reject by policy threshold
   │
   ▼
[2] Reason engine
     • TreeSHAP per applicant
     • group features → reason families (taxonomy.yaml), sum SHAP per family
     • drop protected families; mark opaque families ("generic wording only")
     • STABILITY GATE: keep a family as a specific reason only if it is in the
       top-3 for ≥ τ (start τ = 0.8) of the near-equally-accurate models;
       otherwise fall back to coarser wording
     • output: reasons.json (ranked families, direction, allowed tips, provenance)
   │
   ▼
[3] Writer ─ LLM (structured JSON in → letter text out), temperature low
   │
   ▼
[4] Verifier
     • rules: correct families present, top reason present, no invented
       families/features, no protected terms, no numbers not in input,
       advice only from allowed-tips list, no direction reversal
     • model check: small NLI fact-checker (e.g. MiniCheck/AlignScore) OR an
       LLM judge from a DIFFERENT model family than the writer
     • fail → deterministic template letter
   │
   ▼
[5] Audit log ─ store: letter_id, applicant_id, model_version, taxonomy_version,
     hash(SHAP vector), reasons.json, writer model, verifier verdict + failed
     checks, final letter, which path was used (LLM / template), latency, cost
```

---

## 4. Facts you must use correctly (do not contradict, do not embellish)

**Regulation**
- **RBI Fair Practices Code** (circular of 6 Mar 2007): for *all* categories of loans irrespective of threshold, including credit cards, banks/FIs must convey in writing the main reason(s) for rejecting a loan application. Carried into RBI's 2025 Responsible Business Conduct Directions for commercial banks. *This is our primary, binding motivation.* Whether the NBFC directions carry the same wording is **unverified** — do not claim it until checked in the PDF.
- **RBI FREE-AI** (committee report, 13 Aug 2025): 7 Sutras, 26 recommendations, including explainability ("Understandable by Design") and customers' ability to challenge AI decisions. It is a **committee report, not a binding direction**. Say "aligned with", never "required by".
- **US**: ECOA/Regulation B require specific, accurate principal reasons for adverse action. CFPB **Circular 2023-03** on AI-based denials was **withdrawn by the CFPB on 12 May 2025** along with 66 other guidance documents. Cite the regulation, not the circular, as current law.
- **EU AI Act**: creditworthiness assessment is high-risk (Annex III 5(b)); Art. 86 gives a right to explanation in some cases. Mention briefly; it is not our focus.

**Dataset (Home Credit Default Risk, Kaggle)**
- Main table `application_train.csv`: ~307k rows, `TARGET` = 1 if the client had payment difficulties.
- `EXT_SOURCE_1/2/3` are normalised scores from external data sources and dominate model importance. They are **opaque**: they map to a "credit bureau score" family with generic wording only.
- Protected / sensitive attributes present: `CODE_GENDER`, `DAYS_BIRTH` (age), `NAME_FAMILY_STATUS`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS`. **Default decision (confirm with Vishnu in Step 2):** exclude them from the model's inputs entirely (simpler and fairer than "use but never mention", which would make letters unfaithful), then run a proxy audit on the remaining features.
- Country of origin and exact feature semantics are not fully documented. Never claim the data is Indian.

**Prior art (cite in README; never claim to be first at these)**
- Explingo — LLM narrator + LLM grader for SHAP narratives (arXiv 2412.05145)
- Ichmoukhamedov et al. — rank/sign/value agreement metrics for SHAP narratives (2412.10220)
- He & Martens — narrator + critic agents, rule and LLM critics (2603.20003)
- Mermigkis et al. — two-stage explainer + verifier LLM with injected errors (2604.12543)
- Pratama & Tseng — fidelity audit of LLM adverse-action narratives in credit; recommends verification after generation (2608.08126)
- Geng et al. — LLMs reproduce supplied credit rankings almost perfectly; poor when ranking on their own (2602.18895)
- Lin & Wang, *Risks* 2025 — SHAP stability across 100 XGBoost seeds in credit-card default; mid-importance features unstable
- Hwang et al. — explanation multiplicity in SHAP (2601.12654)

**What IS ours (the claims we are allowed to make, once measured):** a deployable end-to-end service for India's written-reason requirement; per-applicant reason-family stability on Home Credit with a stability gate; an audit of how often the honest reason is unsayable (opaque/protected); verifier recall per error type, including subtle errors; cost/latency in ₹; Indian-language letters (stretch).

---

## 5. Working protocol (implemented by the agents)

The teaching protocol is built into the four subagents and the orchestrator rules in `CLAUDE.md`:

| Phase | Agent | What it does |
|---|---|---|
| Architecture | `architect` | Designs the system |
| Architecture | `reviewer` | Reviews the design until it is approved |
| Every build step | `builder` | Builds one step in small, tested pieces, using real runs only |
| Every build step | `reviewer` | Reviews the step |
| Every build step | `teacher` | Gives the brief, concept, code walkthrough, decisions and checkpoint, plus a "Your turn" exercise |
| Every build step | Vishnu | Types `next` to move on |

**Rules:**
- One step at a time.
- Never invent numbers.
- Ask Vishnu before: adding a heavy dependency, using a paid API, changing an objective, or making any choice marked **DECISION**. Each decision gets 2 or 3 options with a recommendation.
- Keep `docs/PROGRESS.md` and `docs/DECISIONS.md` updated at every step.
- If an assumption in this brief turns out to be wrong, say so plainly and adjust the story honestly.

---

## 6. Engineering standards

- Python 3.11, `pyproject.toml`, a package called `verireason/`. Notebooks are thin; they only call package code.
- Heavy runs happen in Colab by cloning the repo; code must run both locally and in Colab.
- All settings in `configs/*.yaml` (seeds, thresholds, τ, model names, paths). No magic numbers in code.
- Fixed seeds everywhere; save artefacts (models, SHAP arrays, results) with version tags.
- `pytest` for core logic (taxonomy mapping, grouping, gate, every verifier rule). `ruff` for lint. Type hints on public functions.
- Secrets (API keys) via environment variables only; `.env` in `.gitignore`.
- Memory-aware pandas (downcast dtypes); Colab has ~12 GB RAM.

Suggested repo layout:
```
verireason/
  data/        load.py, features.py
  model/       train.py, policy.py, rashomon.py
  reasons/     taxonomy.py, shap_groups.py, stability.py, gate.py
  writer/      prompts.py, llm_client.py, template.py
  verifier/    rules.py, model_check.py, inject.py
  service/     api.py, audit.py, schemas.py
configs/  taxonomy.yaml  default.yaml
notebooks/  01_eda … 07_eval
dashboard/  app.py
tests/
docs/  PROGRESS.md  DECISIONS.md  RESULTS.md
README.md  Dockerfile
```

---

## 7. Step-by-step build plan (≈7 weeks)

### Step 0 — Setup (Week 1, day 1)
Repo skeleton, environment, Kaggle API download of Home Credit, `.gitignore`, a smoke test.
**Teach:** why a package-plus-thin-notebooks layout beats a pile of notebooks.

### Step 1 — Data and baseline model (Week 1)
- Load `application_train.csv`; basic EDA (target rate, missingness, key distributions).
- **DECISION:** add a small set of aggregates from `bureau.csv` / `installments_payments.csv` / `previous_application.csv` (e.g. max days past due, number of prior refusals, overdue amount). Recommendation: yes, about 10–15 aggregates, because otherwise "repayment history" reasons barely exist.
- Train/valid/test split (stratified, fixed seed). XGBoost with `hist`; modest tuning only.
- **Approval policy (DECISION):** e.g. reject the top 20% PD. Report AUC, approval rate, and the default rate among approved applicants.
**Teach:** PD vs decision threshold; why the policy matters for who gets a letter.

### Step 2 — Reason taxonomy and lawful-reason audit (Week 1–2)
- `configs/taxonomy.yaml`: each family has `id`, `label_en` (+ `label_hi`/`label_te` later), `features` (names/regex), `sayable` (true/false), `protected` (true/false), `allowed_tips` (customer advice we can safely give), `aliases` (words the verifier will look for).
- Suggested families: repayment history, existing debt burden, loan amount vs income, recent credit applications, employment stability, income level, credit bureau score (opaque), prior refusals, document/verification gaps, housing/residence stability, other.
- **DECISION:** confirm protected-attribute handling (default: exclude from model inputs).
- Unit test: every model feature maps to exactly one family.
- **Proxy audit:** correlation / mutual information between remaining features and the protected attributes; flag strong proxies.
- **Unsayable-reason audit:** % of rejected applicants whose top-1 / top-3 family is opaque.
**Teach:** why "faithful but unlawful" and "lawful but unfaithful" are both failures.

### Step 3 — Reason engine (Week 2)
- TreeSHAP for all rejected test applicants. Group to families by summing SHAP. Keep only families pushing *towards* default (positive contribution).
- Output schema `reasons.json`: ranked families, direction, family-SHAP, allowed tips, provenance (model version, taxonomy version, SHAP hash).
- Test: family SHAP sums reconstruct the model output (additivity check, within tolerance).
**Teach:** what SHAP actually measures (and what it doesn't: it is not causal and not "the reason" in a legal sense).

### Step 4 — Stability study and gate (Week 2–3) ← the research core
- Train ≥30 models varying seed (+ small subsample/colsample perturbations). Keep the "near-equally-accurate" set: validation AUC within 0.005 of the best (**DECISION**: tolerance).
- For applicants rejected by the reference model, report:
  - % also rejected by each other model (predictive multiplicity)
  - #1-family agreement rate across models
  - mean top-3 Jaccard overlap
  - which families are most unstable
- Gate: a family is stated specifically only if it is in the top-3 for ≥ τ of models; else use coarser wording. Plot the trade-off between τ, the share of specific reasons, and stability.
- Save a results table to `docs/RESULTS.md`.
**Teach:** the Rashomon effect; why "seed noise" becomes a customer-facing problem.

### Step 5 — Letter writer and template (Week 3)
- **DECISION:** writer models. Recommendation: one API model (e.g. a Gemini Flash-tier model via free tier) + one small open model (3–8B via Ollama or HF in Colab). Low temperature.
- Prompt: role, strict rules (only the supplied families, no numbers not supplied, tips only from `allowed_tips`, plain language, under ~150 words, required RBI-style elements such as contact for grievance). Input = `reasons.json`. Output = JSON `{letter_text, families_cited}`.
- Deterministic template letter built from the same JSON (the fallback, and the baseline).
- Generate letters for ~1,000 rejected applicants per model; log tokens, latency, cost.
- Stretch (only after English is complete): Hindi or Telugu (**DECISION**).
**Teach:** structured input vs free generation; why the template is the "floor".

### Step 6 — Verifier (Week 4)
- Rule checks, each a separately tested function: `missing_top_reason`, `invented_family`, `protected_mention`, `direction_reversal`, `unsupported_number`, `disallowed_advice`, `families_cited_mismatch` (self-report vs text).
- Model check (**DECISION**): small NLI checker (MiniCheck/AlignScore) vs an LLM judge from a *different* family than the writer. Explain the circularity risk of same-family judging.
- Verdict = pass / fail + list of failed checks → fail routes to template.
**Teach:** precision vs recall for a safety gate; why rules first and the model check second.

### Step 7 — Evaluation (Week 4–5)
- **Error injection** (`verifier/inject.py`): take passing letters and create labelled corruptions: sign flip, omitted top reason, invented feature, protected mention, wrong number, disallowed advice, hedging/softening that changes meaning, causal overclaim. Report recall per error type, for rules alone, the model check alone, and combined, plus the false-alarm rate on clean letters.
- **Natural error rate:** how often each writer model fails the verifier with no injection.
- **Human set:** ~150 letters, ~50% injected, labelled independently by Vishnu and one teammate. Report inter-annotator κ, then verifier precision/recall vs the human consensus.
- Headline comparison for the claim: % of applicants with unstable reasons (Step 4) **vs** % of letters with LLM misstatements (this step).

### Step 8 — Service (Week 5)
- FastAPI: `POST /v1/letters` (applicant features or id in → letter, path used, verdict out); `GET /v1/letters/{id}/audit`.
- SQLite audit table with all provenance fields from §3. Pydantic schemas.
- Docker image; pytest in a GitHub Actions workflow.
- Benchmark: p50/p95 latency for both the template path and the LLM path; ₹ per 1,000 letters (state the token prices and exchange rate used, and the date).

### Step 9 — Ops dashboard (Week 6)
Streamlit: fallback rate over time, error types caught, reason-family distribution, stability heat-map, and an applicant explorer (SHAP families → gate → letter → verdict → audit record).

### Step 10 — Write-up and demo (Week 7)
- README order: the problem (RBI written reasons) → demo GIF → architecture → **headline numbers** → how stability gating works → verifier results → cost/latency → limitations (non-Indian data, SHAP is not causal, small human set) → prior art → how to run.
- 3 resume bullets with real numbers. A 2-minute demo video script.
- A list of 10 likely interview questions with the answers our results support.
- Optional: a 4-page note on the stability finding for arXiv or a workshop.

---

## 8. Where to start

Follow `prompts/01-architecture.md` (Phase A). No code is written until the architecture is approved by the reviewer and by Vishnu.
