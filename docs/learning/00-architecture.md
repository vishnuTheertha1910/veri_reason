# Lesson 00: how VeriReason works, from the ground up

**Rewritten 2026-12-03 for a beginner level.** You only need to know random forest, gradient boosting, train/test split and AUC. Every other idea is built here, one at a time, with small numbers first and the name second.

**Sources:** `docs/PROJECT_BRIEF.md`, `docs/DECISIONS.md`, `docs/architecture/ARCHITECTURE.md` v0.4.1, `DATA_PLAN.md`, `BUILD_PLAN.md`.

**Important about numbers.** No code has run yet. So there are **no results** in this lesson. All numbers about "Ravi" are **made up for teaching**. Design values (like "80%") are real choices from the design. Never quote a Ravi number as a result in an interview.

---

## 1. The problem, in 5 sentences

1. When a bank rejects a loan, the RBI Fair Practices Code (circular of 6 March 2007) says the bank must tell the applicant the **main reason(s) in writing**.
2. A machine-learning credit model gives a risk number, not a reason a customer can read.
3. VeriReason is a service that turns the model's decision into a short letter with reasons that are **lawful** (never about gender, age, family), **stable** (another equally good model would give the same reason), **faithful** (true to what the model did) and **auditable** (we can trace every letter later).
4. An AI language model (LLM) writes the letter, a rule checker tests it, and if the check fails, a fixed fill-in-the-blanks letter is sent instead.
5. We will **measure**, not assume, one claim: "most wrong reasons come from an unstable model, not from the LLM".

Two facts to say correctly:
- The data is the **Home Credit Default Risk** dataset from Kaggle (about 307k applicants). Its country is not documented. **It is not Indian data.** Never say it is.
- RBI's **FREE-AI** report (13 Aug 2025) is a committee report. Say the project is **"aligned with"** it. Never say FREE-AI "requires" anything.

What is new and what is not:
- "An LLM explains SHAP and a checker checks it" already exists (Explingo, Mermigkis et al., Pratama & Tseng and others). We do **not** claim it.
- Measuring SHAP changes across random seeds also exists (Lin & Wang, 2025).
- **Ours:** using that stability as a **gate on every single letter**, at the level of reason groups, inside a working, auditable service, plus a count of how often the honest reason cannot be said.

---

## 2. The whole pipeline in one picture

```
 OFFLINE (Colab/Kaggle, once)              ONLINE (one request = one applicant)

 Kaggle data                               bank system --POST /v1/letters--> API (checks API key)
    |                                                                         |
 build features (drop 5 protected cols)    1 SCORE    main model -> risk % -> reject?
    |                                                                         |
 train main XGBoost model ---------------> 2 BLAME    SHAP: blame per feature -> per family
 train 40 slightly different models -----> 3 CHECK    do >= 80% of models agree? specific / vague / drop
                                                                              |
                                           4 WRITE    LLM writes letter from a small JSON (no numbers)
                                                                              |
                                           5 TEST     8 rules check the letter
                                                      pass -> LLM letter | fail -> template letter
                                                                              |
                                           6 RECORD   one row in the audit log (cannot be edited)
                                                                              |
                                           7 WATCH    dashboard for staff (read-only)
```

| Step | What it does | Why it exists |
|---|---|---|
| Features | One row per applicant. Removes 5 protected columns. Adds a few ratios and history summaries. | Lawful inputs. The same code is used in training and in the service, so they cannot differ. |
| Score | XGBoost gives a risk %. Reject if risk is in the top 20%. | We need a decision before we need a reason. |
| Blame | SHAP gives each feature's share of the risk score. Features are added up into ~12 families like "repayment history". | A customer cannot read "EXT_SOURCE_3". |
| Check | 40 retrained models vote. A reason is said clearly only if ≥ 80% agree. | A reason that changes when you retrain is a fact about the training run, not about the person. |
| Write | An LLM (Gemini or a Groq-hosted open model) writes the letter. | Natural, readable letters. |
| Test | 8 simple rules. Fail means the template letter is used. | A bad letter never reaches the customer. |
| Record | SQLite table. Edits and deletes are blocked. | Any letter can be traced to the exact model and numbers. |
| Watch | Streamlit dashboard behind a password. | What a bank's operations or compliance team would look at. |

---

## 3. Ravi's journey, one idea at a time

Ravi applies for a loan. We follow him through every step.

### 3.1 The data row

Ravi's row (a few of the many columns, after feature building):

| feature | Ravi | plain meaning |
|---|---|---|
| AMT_INCOME_TOTAL | 135,000 | yearly income |
| AMT_CREDIT | 900,000 | loan amount asked |
| CREDIT_INCOME | 6.67 | loan ÷ income (900,000 ÷ 135,000), a ratio we add |
| INST_LATE_SHARE | 0.12 | 12% of his past instalments were paid late (from the history tables) |
| PREV_REFUSED_COUNT | 2 | 2 earlier loan applications refused |
| EXT_SOURCE_2, EXT_SOURCE_3 | 0.21, 0.18 | scores from outside sources. **We do not know how they are made** ("opaque"). |
| CODE_GENDER, DAYS_BIRTH, NAME_FAMILY_STATUS, CNT_CHILDREN, CNT_FAM_MEMBERS | **removed** | protected. The model never sees them. |

**Why remove protected columns (DEC-04)?** If the model used age, then for some people age would be the main reason. The letter would then have two bad choices: say "your age" (unlawful) or hide it and give another reason (a lie). Removing age from the model removes the problem at the start.
**Honest limit:** other columns can still carry age information (for example "income type = pensioner"). We do not hide this. A **proxy audit** measures how strongly each remaining column is linked to each protected column, and we report it.

### 3.2 From gradient boosting to a risk score

You know gradient boosting: it builds trees one after another, and each tree **adds** a small correction. For a yes/no problem, XGBoost does not add up probabilities. It adds up a **score**:

```
start value      -2.40
+ tree 1         +0.90
+ tree 2         +0.60
+ ... 500 more trees ...
= final score    -0.40      (this raw number is called the "margin" or "log-odds")
```

The score can be any number, like −3 or +2. To turn it into a probability, XGBoost uses one fixed formula, the **sigmoid**:

> probability = 1 / (1 + e^(−score))

For Ravi: e^(0.40) = 1.49, so probability = 1 / (1 + 1.49) = **0.401**, about 40%.

| score | probability |
|---|---|
| −2.40 | 0.083 |
| 0.00 | 0.500 |
| −0.40 | 0.401 |

This probability is called **PD (probability of default)**: the model's estimate that Ravi will have trouble repaying.

**Why we keep working with the score, not the probability:** scores add up nicely, probabilities do not. The same +0.5 on the score moves the probability from 0.083 to 0.130 for a safe person (−2.40 → −1.90), but from 0.401 to 0.525 for Ravi (−0.40 → +0.10). So all "blame" numbers below are on the score scale.

### 3.3 Approve or reject: the threshold

PD is a number. A **decision** needs a cut-off, called the **threshold**. Our policy (DEC-03): **reject the riskiest 20%**. On the validation set, we sort everyone by PD and take the PD of the person at the 80% mark. Say that is 0.160 (made up).
Ravi: 0.401 ≥ 0.160, so **reject**. An approved person gets no letter, but the call is still recorded.
AUC tells you how well the model **ranks** people. It does not change with the threshold. The threshold decides **who gets a letter at all**.

### 3.4 Blame per feature: SHAP

**Analogy: splitting a restaurant bill.** Five friends eat together. The bill is ₹2,000. Each friend's share is fixed so that **the shares add up exactly to the bill**.

SHAP does the same with Ravi's score. Gradient boosting already splits the score **by tree**. SHAP splits the **same score by feature** instead:

- **bias** (the starting score) = −2.40. It is the same for everyone. Think of it as "the score of a typical applicant".
- each feature gets a share. Positive share = pushed risk **up**. Negative share = pushed risk **down**.
- **bias + all shares = Ravi's score**, always. This is called **additivity**.

Ravi's shares for three features:

| feature | share |
|---|---|
| INST_LATE_SHARE | +0.31 |
| INST_MAX_DAYS_LATE | +0.20 |
| BUREAU_MAX_OVERDUE_DAYS | +0.04 |

The name: **SHAP** values (from game theory: a fair way to split a payout among players). **TreeSHAP** is the fast exact method for tree models. We compute it with XGBoost's own `pred_contribs=True` option, so no extra library is needed.

**SHAP is not cause.** It explains what **the model** did, not what is true about Ravi's life. So the letter says "the main factors in our assessment", never "you were rejected because you are…".

### 3.5 Families: from 200 features to ~12 reasons

A config file (`taxonomy.yaml`) puts every feature in **exactly one family**. Because SHAP shares add up, we can simply **add the shares inside each family**. The total does not change; we only regroup the sum.

Repayment history = 0.31 + 0.20 + 0.04 = **+0.55** (its other members are about 0 for Ravi).

| family (Ravi) | family share | can we say it? |
|---|---|---|
| credit bureau score (EXT_SOURCE_1/2/3) | +0.95 | only vaguely: "information received from external credit information sources", no advice |
| repayment history | +0.55 | yes |
| loan vs income | +0.30 | yes |
| prior refusals | +0.12 | yes |
| all 8 other families together | +0.08 | — |
| **total** | **+2.00** | |

Check: bias + total = −2.40 + 2.00 = −0.40 = Ravi's score. The code checks this for every person (error ≤ 0.001), and stops if it fails.

We keep only **positive** families (they pushed risk up). Ravi's top 3: **bureau score, repayment history, loan vs income**.

Families also belong to a **bigger group**, used for vaguer wording:
- repayment history, existing debt, recent applications, prior refusals → **"your credit history"**
- loan vs income, income level, employment, assets → **"your ability to afford the loan repayments"** (affordability)
- documents, housing → "details in your application"
- **bureau score and "other" have no group.** They are opaque. No group sentence would be true about them.

### 3.6 Many equally good models: are the reasons stable?

**Analogy: second opinions.** You see one doctor. Then 39 more doctors, all equally well trained, look at the same file. If 39 of 40 name "blood pressure" as a top-3 problem, you trust it. If only 20 of 40 do, that reason depends on which doctor you met.

You know random forest and boosting use **randomness**: random rows and random columns for each tree, set by a **seed**. Change the seed and you get a model with almost the same AUC, but slightly different trees. So the SHAP shares can change, and the top 3 can change too.

What we do (DEC-05, DEC-06):
- Train **40** models. Each has a different seed and a small change in row sampling (`subsample` 0.7–0.9) and column sampling (`colsample_bytree` ±0.1).
- Keep only the models whose validation AUC is within **0.005** of the best one ("equally good"). The plan needs **at least 30** kept.
- For Ravi, say all 40 are kept.

The name: a set of different models that are all about equally accurate is called a **Rashomon set** (from a Japanese film where four witnesses tell four different, believable stories of one event). Ours only changes seeds and sampling, so the real variety of good models is wider. Our instability numbers are therefore a **lower bound** (the true number is probably higher).

### 3.7 The stability check (the "gate")

For each of Ravi's top-3 families, count how many of the 40 models **also** put it in **their** top 3. That share is the **agreement %** (in the design: P, the "inclusion probability").
For a group, the **group agreement %** is the share of models whose top 3 contains **any** family from that group.

The rule, with **τ = 0.8** (τ, "tau", is just the name for the 80% cut-off):

1. agreement ≥ 80% → say it **specifically** (with its advice tip, if it has one);
2. else, if the family has a group **and** group agreement ≥ 80% → say the **group** (vague wording, no tip);
3. else → **drop** it (it is kept in the audit record, not in the letter);
4. if nothing is left at all → say a **generic** sentence: "the overall assessment of your credit application".

Ravi:

| rank | family | agreement | group agreement | result |
|---|---|---|---|---|
| 1 | bureau score | 40/40 = 100% | no group | **said**, but its label is already vague, no tip |
| 2 | repayment history | 28/40 = 70% | credit history 38/40 = 95% | **vague:** "your credit history" |
| 3 | loan vs income | 34/40 = 85% | (affordability 39/40 = 97.5%) | **specific**, with its tip |

Without the gate, Ravi's letter would say "your record of repaying past loans on time". But 30% of equally good models would not put that in their top 3. The gate says something **true but less detailed**: "your credit history". That is still faithful, because every family in that group is a kind of credit history. (Vishnu signs off on each group label in Step 2.)

**The trade-off of τ:** a higher τ means steadier reasons, but vaguer letters, fewer tips and more generic letters. We report a table for τ = 0.5 to 1.0.

### 3.8 How sure are we? (needed for "Check yourself" Q1)

Each agreement % is a **vote count from a small number of models**. Small vote counts are noisy, like a coin tossed 30 times.

Example (binomial arithmetic): suppose a reason's "true" agreement is exactly 80%, and we have 30 models. In about 95% of repeats, the count lands between about 20/30 and 28/30, that is 67% to 93%. It lands at 23/30 or less (fails the gate) about **39%** of the time.

So the main uncertainty in "how many letters had a shaky reason" comes from **the models**, not from the number of people.
To measure it we use a **bootstrap over models**: pick 30 models at random **with replacement** from our 30 (some twice, some not at all), recompute the result, repeat 1,000 times, and take the middle 95% of the answers. That range is the **confidence interval** (the range we believe the true value is in).
A standard formula over people (the **Wilson interval**) would give a very narrow range because there are thousands of people. That narrow range would be false comfort.

### 3.9 From reasons to a small JSON for the LLM

The engine writes `reasons.json`: the full record (PD, threshold, shares, agreement %, model version, file hashes). It is stored for audit.
The LLM gets a **much smaller** object, `WriterInput`:

```json
{"application_ref": "APP-7F3K2",
 "reasons": [
   {"reason_id": "credit_bureau_score", "level": "specific",
    "label": "information received from external credit information sources", "allowed_tips": []},
   {"reason_id": "credit_history", "level": "coarse", "label": "your credit history", "allowed_tips": []},
   {"reason_id": "loan_vs_income", "level": "specific",
    "label": "the size of the loan compared with your income",
    "allowed_tips": ["A smaller loan amount or a longer repayment term can make repayments easier to afford."]}],
 "numbers_allowed": ["APP-7F3K2", "30"],
 "lender_name": "Example Finance Ltd", "grievance_contact": "<placeholder>", "language": "en"}
```

**No PD, no shares, no feature values, no protected fields, no decimal numbers.** The LLM cannot leak a number it never sees. A test checks that this object has no decimal fields. (The `loan_vs_income` wording is a placeholder; Step 2 fixes the real text.)

### 3.10 The LLM writes the letter

The prompt gives 8 rules: mention every reason in order, no other reasons, no numbers except `numbers_allowed`, advice only by copying `allowed_tips`, never personal characteristics, do not soften or exaggerate, include the complaint (grievance) contact, max 150 words. Temperature is 0.2 (low, so the output varies little). The answer must be JSON: the letter text plus the list of reasons it says it used.

Ravi's draft (made up) ends with: *"You could also reapply after 6 months."*

### 3.11 The rule checker

Eight small Python functions. Each one passes or fails:

| rule | fails when |
|---|---|
| R1 missing reason | any given reason is not mentioned (all of them, not only #1) |
| R2 invented reason | a reason we did not give, or a raw column name like `EXT_SOURCE` |
| R3 protected mention | a word from the protected list (age, married, children, …) |
| R4 direction reversal | a reason is called good ("in your favour") |
| R5 unsupported number | a number not in `numbers_allowed` |
| R6 disallowed advice | advice that is not a copied `allowed_tips` sentence |
| R7 self-report mismatch | the LLM's list of used reasons does not match its text |
| R8 missing required part | no grievance contact, or too long |

Ravi's draft **fails R5** ("6" is not allowed) and **R6** ("You could…" is advice not in the tips).

The live service uses **only these rules** (DEC-09). A separate fact-checking model, **MiniCheck** (a small model that checks whether a sentence is supported by a source text), is used only **offline**, to measure what the rules miss.

### 3.12 The template fallback

Because the draft failed, the service sends the **template letter**: fixed sentences filled from the same reasons (greeting, decision, one sentence per reason, the tip copied exactly, grievance contact). It always passes the 8 rules (a test checks this for every rejected test applicant). It reads stiffly, but it is always safe. It is the "floor".
If the draft had passed, the LLM letter would be sent.

### 3.13 The API and the audit log

- The bank's system calls `POST /v1/letters` with an `X-API-Key` header. Keys come from an environment variable, are compared in constant time (`hmac.compare_digest`), and only a short hash of the key is stored (D-001). Built with **FastAPI**.
- Every call writes **one row** to a SQLite **audit log**: model version, taxonomy version, SHAP hash, full `reasons.json`, which writer, the rejected draft, which rules failed, which letter was sent ("template"), time taken, cost in ₹.
- Database triggers block UPDATE and DELETE. History cannot be rewritten.
- Later, compliance staff can call `GET /v1/letters/{id}/audit` and see exactly why Ravi got his letter.

### 3.14 The dashboard

A Streamlit page with a password (the app refuses to start without one). It reads the audit log only. It shows how often the template was used, which rules fail most, the most common reasons, stability per family, and a single-applicant view (Ravi: families → gate → letter → verdict → audit row).

---

## 4. How the project is tested (short)

| What | Plain meaning |
|---|---|
| **AUC** on the test set | how well the model ranks risky above safe people |
| **U** | share of rejected people where **at least one** of the top 3 reasons is shaky (agreement < 80%). This is how often a letter **without** the gate would contain a reason another good model would not give. |
| **L** | share of LLM letters with a mistake, judged by **two humans** on 75 normal letters |
| **Recall** of the checker | of all the mistakes, how many did the checker catch? Measured on letters where we **plant** known mistakes. |
| **Precision** of the checker | of all letters it failed, how many really had a mistake? |
| **Cohen's κ (kappa)** | how much the two humans agree, **after removing the agreement you would get by chance**. 1 = perfect, 0 = no better than chance. |
| p50/p95 time, ₹ per 1,000 letters | speed and cost of the service |

- **Claim test (written before any data):** "supported" only if U's lowest likely value is above L's highest likely value; the reverse is "not supported"; anything else is "inconclusive".
- **For a safety checker, recall matters most.** A missed mistake reaches a customer. A false alarm only means a safe template letter is sent instead.
- **Why not ask an LLM from the same family to judge the letters?** It shares the writer's training and blind spots, so it tends to approve the writer's own mistakes. The checker would look good exactly where it is weakest. So: no LLM judge; MiniCheck is a different kind of model.
- **Same problem with planted mistakes (DEC-10):** Vishnu writes both the rule word lists **and** the planted-mistake templates. So recall on them is an **upper bound** (the real value is probably lower). We say this every time.

---

## 5. Decisions you must defend

| ID | What we chose | Why, in one line |
|---|---|---|
| DEC-03 | Reject the riskiest 20% (10% as a side check) | Simple and stated in advance; a profit-based rule would need loss numbers we do not have. |
| DEC-04 | Remove the 5 protected columns from the model; report proxies | Otherwise letters must be unlawful ("your age") or untrue (hide the real reason). |
| DEC-05 | "Equally good" = validation AUC within 0.005 of the best | Pre-stated; 0.002 and 0.01 are re-checked for free from the saved table. |
| DEC-06 | Vary seed + small row/column sampling changes | Realistic retraining noise. Result is a lower bound on instability. |
| DEC-08 | Writers: Gemini (free API) + an open model on Groq's free plan | No GPU set-up; one code path. Cost: both have usage limits. |
| DEC-09 | MiniCheck offline only; live service = 8 rules | Small, fast, predictable service. Cost: subtle errors (softening, "proves") may pass live; we measure how many. |
| DEC-10 | Planted mistakes come from templates only | Exact labels, no extra LLM. Cost: recall is an upper bound. |
| DEC-14 | Region rating columns go to the vague "other" family | "Where you live counted against you" cannot be defended; the proxy audit reports them. |
| DEC-16 | 35 h/week × 7 weeks = 245 h | Planned work ≈ 211 h, so about 34 h spare (BUILD_PLAN §2). |
| D-001 | API key for the service, password for the dashboard | Standard for bank-to-vendor calls, near-zero cost, closed by default. |
| design | SHAP from XGBoost's `pred_contribs`, not the `shap` package | Same TreeSHAP method, by the library that owns the trees; one less dependency. |
| design | Opaque families never fall back to a group | No group sentence is true about an outside score. |
| design | LLM never sees numbers | It cannot leak what it never sees. |

---

## 6. What the reviewer changed (4 review rounds)

- The family list would have made letters **untrue**: "social circle" columns (defaults among the applicant's acquaintances) were under "your repayment record", and the bureau score could fall back to "details in your application". Fixed: both moved to unsayable/opaque, opaque families have no group.
- The uncertainty of U must come from **the models** (bootstrap over models), not from the number of people. All 75 human-checked normal letters must come from **one** writer, so the sample is not split in half.
- Rule R1 now checks **every** stated reason, not only #1.
- The MiniCheck cut-off must be fixed **before** its failures are reviewed by hand, in a strict order.

---

## 7. Honest limits (say these before the interviewer does)

- SHAP explains the model, not the person. It is not cause.
- The data is not Indian and its exact meaning is partly undocumented.
- Removing protected columns does not remove their information (proxies). We report it.
- Our model set only varies seeds and sampling, so instability is a lower bound.
- The live checker is rules only. Recall on our own planted mistakes is an upper bound. Only 75 natural letters are checked by humans, so that number has a wide range.

---

## 8. Check yourself

Answer in your own words first. Then open the answers at the end.

**Q1.**
(a) A letter counts as "shaky" if **any** of its 3 reasons is shaky, not only reason #1. Why check all three?
(b) Suppose we report "12% of letters had a shaky reason". We have 30 models and 9,200 rejected people. Which number limits how sure we can be about the 12%, and why?

**Q2.** Use a **100%** agreement rule (τ = 1.0) on this person:
- bureau score: 100% (no group);
- repayment history: 70% (group "credit history": 95%);
- loan vs income: 85% (group "affordability": 97.5%).

Which reasons appear in the letter, and is each one specific or vague? Is stricter always better? What does the customer lose?

**Q3.** The protected columns are CODE_GENDER, DAYS_BIRTH, NAME_FAMILY_STATUS, CNT_CHILDREN, CNT_FAM_MEMBERS. Follow the chain: data → model → SHAP reasons → stability check → LLM writes letter → checker → sent. Name **4 places** that block them, and how, in one line each.

### Your turn: the stability check by hand (about 15 minutes, paper and pen)

5 models (model 0 is the main model) for one rejected person. Each number is a family's SHAP share.

| model | repayment history | existing debt | loan vs income | income level | bureau score | other |
|---|---|---|---|---|---|---|
| 0 (main) | 0.40 | 0.10 | 0.35 | −0.05 | 0.30 | 0.05 |
| 1 | 0.38 | 0.12 | 0.33 | 0.02 | 0.10 | 0.20 |
| 2 | 0.15 | 0.30 | 0.36 | 0.01 | 0.28 | 0.04 |
| 3 | 0.41 | 0.05 | 0.30 | −0.02 | 0.33 | 0.06 |
| 4 | 0.20 | 0.25 | 0.31 | 0.00 | 0.12 | 0.22 |

Groups: **credit history** = repayment history OR existing debt. **Affordability** = loan vs income OR income level. Bureau score and other have **no group**.

**Worked example.** Loan vs income is in the top 3 of all 5 rows → agreement 5/5 = 100%.

**Tasks.**
1. Write the top 3 for each row (largest positive values).
2. Agreement % for the other 5 columns.
3. Group agreement % for credit history and for affordability.
4. With the 80% rule (at least 4 of 5): model 0's top 3 is repayment history, loan vs income, bureau score. Which is said **specifically**, which **vaguely** (as its group), and which is **dropped**?

**Optional, later (about 20 minutes):** code it in `D:\veri_reason\docs\learning\exercises\ex00_gate_toy.py`, using only numpy and the standard library. Fill in these functions:

```python
def topk_positive(row, k=3):
    """Return the column numbers of the k largest values that are > 0, largest first.
    If two values are equal, the lower column number comes first."""

def inclusion_prob(table, k=3):
    """For each column, return the share of rows (models) that have it in their top k."""

def group_prob(table, members, k=3):
    """Return the share of rows whose top k contains at least one column in `members`."""

def apply_gate(table, tau=0.8, k=3):
    """Go through row 0's top k in order. Return (specific, vague, dropped) lists:
    specific if agreement >= tau; else the group name if the column has a group and
    group agreement >= tau; else dropped. If nothing is said, use 'overall assessment'."""
```

Run it with:
```powershell
python D:\veri_reason\docs\learning\exercises\ex00_gate_toy.py
```
Before running, write your paper answers at the top of the file as a comment. After running, explain any difference in one line.

---

<details>
<summary><b>Open only after answering</b></summary>

### Q1
**(a)** The customer reads all three reasons, not only the first. If reason #3 is one that most equally good models would not give, the letter is still misleading. Also, the LLM side (L) counts a letter as wrong if it has **any** mistake. To compare U with L fairly, both must use the same unit: the whole letter. (Shakiness of only #1 is reported separately as U1.)

**(b)** The **30 models** limit us. Each agreement % is a vote out of only 30. A reason whose true agreement is exactly 80% shows up anywhere from about 20/30 to 28/30, and falls below 24/30 about 39% of the time (binomial arithmetic). So with a different set of 30 models, many people would switch between "shaky" and "not shaky", and the 12% would move. The 9,200 people make the range from people alone tiny: a Wilson interval for 12% of 9,200 is about 11.4% to 12.7% (arithmetic, for the made-up 12%). That range ignores the model noise, so it is falsely precise. We use a **bootstrap over the models** instead.

### Q2
Rule: specific if agreement ≥ 100%; else the group if group agreement ≥ 100%; else dropped.
- **Bureau score:** 100% ≥ 100% → said. Its level is "specific", but its wording is already **vague** ("information received from external credit information sources") and it has **no tip**.
- **Repayment history:** 70% < 100%. Group 95% < 100% → **dropped**.
- **Loan vs income:** 85% < 100%. Group 97.5% < 100% → **dropped**.
- Something was said, so no extra generic sentence is added.

The letter gives **one vague reason** only. Stricter is **not** always better. The customer loses two real reasons, including the only one he can act on (loan vs income), and loses the only advice tip ("a smaller loan amount or a longer repayment term…"). The letter may fail the spirit of "main reason(s)". Compare the 80% rule: bureau score (vague label), "your credit history" (vague), loan vs income (specific, with tip).

### Q3 (any 4)
1. **Data / feature step:** the 5 columns are moved to a separate file and never enter the model; a check fails loudly if one appears. So the model cannot use them, and **SHAP can never blame them**.
2. **Taxonomy:** the protected family must contain zero model features; the config fails to load otherwise.
3. **API:** a request that sends a protected field is refused (HTTP 422).
4. **LLM input:** `WriterInput` holds only reason labels, tips and placeholders; prompt rule 5 forbids any personal characteristic.
5. **Checker rule R3:** any protected word (age, married, children, …) fails the letter, so the template is sent.
6. **Template:** contains no protected words; a test checks every template letter passes all 8 rules.

Honest add-on: other columns can still carry this information (proxies). The proxy audit reports them.

### Your turn
Top 3 per row:
- model 0: repayment history (0.40), loan vs income (0.35), bureau score (0.30)
- model 1: repayment history (0.38), loan vs income (0.33), other (0.20)
- model 2: loan vs income (0.36), existing debt (0.30), bureau score (0.28)
- model 3: repayment history (0.41), bureau score (0.33), loan vs income (0.30)
- model 4: loan vs income (0.31), existing debt (0.25), other (0.22)

| column | in top 3 of | agreement |
|---|---|---|
| repayment history | models 0, 1, 3 | 3/5 = 60% |
| existing debt | models 2, 4 | 2/5 = 40% |
| loan vs income | all | 5/5 = 100% |
| income level | none | 0/5 = 0% |
| bureau score | models 0, 2, 3 | 3/5 = 60% |
| other | models 1, 4 | 2/5 = 40% |

Groups: **credit history 5/5 = 100%** (every model has repayment history or existing debt). **Affordability 5/5 = 100%** (every model has loan vs income).

80% rule on model 0's top 3:
- repayment history: 60% < 80%, group 100% ≥ 80% → **vague: "your credit history"**;
- loan vs income: 100% → **specific**;
- bureau score: 60% < 80%, no group → **dropped**.

The letter says, in order: your credit history, then the size of the loan compared with your income (with its tip).

### Optional code (checked by running it)
```python
import numpy as np

COLUMNS = ["repayment history", "existing debt", "loan vs income",
           "income level", "bureau score", "other"]
TABLE = np.array([
    [0.40, 0.10, 0.35, -0.05, 0.30, 0.05],   # model 0 = main model
    [0.38, 0.12, 0.33,  0.02, 0.10, 0.20],
    [0.15, 0.30, 0.36,  0.01, 0.28, 0.04],
    [0.41, 0.05, 0.30, -0.02, 0.33, 0.06],
    [0.20, 0.25, 0.31,  0.00, 0.12, 0.22],
])
GROUPS = {"credit history": [0, 1], "affordability": [2, 3]}
GROUP_OF = {0: "credit history", 1: "credit history",
            2: "affordability", 3: "affordability"}   # 4 and 5 are opaque: no group


def topk_positive(row, k=3):
    order = sorted(range(len(row)), key=lambda j: (-row[j], j))
    return [j for j in order if row[j] > 0][:k]


def inclusion_prob(table, k=3):
    counts = [0] * table.shape[1]
    for row in table:
        for j in topk_positive(row, k):
            counts[j] += 1
    return [c / len(table) for c in counts]


def group_prob(table, members, k=3):
    hits = sum(1 for row in table if set(topk_positive(row, k)) & set(members))
    return hits / len(table)


def apply_gate(table, tau=0.8, k=3):
    agree = inclusion_prob(table, k)
    specific, vague, dropped = [], [], []
    for j in topk_positive(table[0], k):
        group = GROUP_OF.get(j)
        if agree[j] >= tau:
            specific.append(COLUMNS[j])
        elif group is not None and group_prob(table, GROUPS[group], k) >= tau:
            if group not in vague:
                vague.append(group)
        else:
            dropped.append(COLUMNS[j])
    if not specific and not vague:
        vague.append("overall assessment")
    return specific, vague, dropped


if __name__ == "__main__":
    for name, p in zip(COLUMNS, inclusion_prob(TABLE)):
        print(f"{name:18s} {p:.0%}")
    for g, members in GROUPS.items():
        print(f"group {g:12s} {group_prob(TABLE, members):.0%}")
    print("80% rule :", apply_gate(TABLE, 0.8))
    print("100% rule:", apply_gate(TABLE, 1.0))
    print("60% rule :", apply_gate(TABLE, 0.6))
```
Output when the teacher ran it:
```
repayment history  60%
existing debt      40%
loan vs income     100%
income level       0%
bureau score       60%
other              40%
group credit history 100%
group affordability 100%
80% rule : (['loan vs income'], ['credit history'], ['bureau score'])
100% rule: (['loan vs income'], ['credit history'], ['bureau score'])
60% rule : (['repayment history', 'loan vs income', 'bureau score'], [], [])
```
Note: the toy returns three separate lists, so it loses the letter order. The real `apply_gate` keeps model 0's rank order.

One small open point for Step 4: ARCHITECTURE §5.4 says an unstable opaque family "goes straight to generic", but the §5.3 pseudocode **drops** it and adds the generic sentence only if nothing else is said. The toy follows §5.3. The builder should confirm this with a test.
</details>
