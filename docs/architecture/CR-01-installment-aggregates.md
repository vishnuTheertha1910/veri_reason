# CR-01: Installment aggregates counted per scheduled instalment, not per payment row

| Field | Value |
|---|---|
| Revision | 3: review round 2 MINORs (R2-01, R2-02) applied after approval |
| Status | **APPROVED**: reviewer round 2 (`docs/reviews/CR-01-round-2.md`) and Vishnu (D-005). Applied to ARCHITECTURE v1.1, DATA_PLAN and BUILD_PLAN on 2026-12-05 |
| Raised | 2026-12-05, by the D-004 trigger in Step 1's real EDA run |
| Frozen architecture | v1.0. This CR would make it v1.1 |
| Affects | ARCHITECTURE §4.2 and §11 (risk R1); DATA_PLAN §3.2 and §4.2; BUILD_PLAN Task 1.4; code and tests from Step 1 |
| Evidence | `results/eda/installment_split_check.json` and `results/runs/step01_eda.log` (EDA run on Vishnu's PC, 2026-12-05); the reviewer's read-only measurements on the same interim Parquet (`docs/reviews/CR-01-round-1.md`, "Verification done by the reviewer") |

Nothing in ARCHITECTURE.md, DATA_PLAN.md or BUILD_PLAN.md changes until the reviewer approves this CR and Vishnu agrees. The change is then logged in `docs/DECISIONS.md` as D-005.

**How to read the numbers.** Figures marked *EDA* come from the logged eda run. Figures marked *reviewer-measured* come from the reviewer's scripts on the real interim data. They are not yet in a step report; Task 1.4b reproduces them as JSON fields. Figures marked *arithmetic* are derived, not measured.

---

## 1. Problem

**In plain words.** `installments_payments.csv` has one row per *payment*, not one row per *instalment due*. Suppose an applicant pays one instalment in two parts, 300 and then 200, against 500 due. The frozen feature looks at each row on its own and flags both rows as "underpaid" (300 < 500 and 200 < 500), even though the instalment was paid in full. A rejected applicant whose top reason comes from these flags would get a letter blaming their repayment record for a debt they actually paid. That is the kind of unfaithful letter VeriReason exists to prevent.

**The frozen definitions** (ARCHITECTURE §4.2) are all computed per payment row:
- INST_COUNT = rows per applicant;
- INST_LATE_SHARE = mean(DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT);
- INST_MAX_DAYS_LATE = max(DAYS_ENTRY_PAYMENT − DAYS_INSTALMENT, 0);
- INST_UNDERPAID_SHARE = mean(AMT_PAYMENT < AMT_INSTALMENT).

**What the real run measured (EDA).** The command was `python -m verireason.data.eda --config configs/default.yaml`, on the real Kaggle Home Credit data:

| Quantity | Value |
|---|---|
| installments rows | 13,605,401 |
| distinct instalments (3-part key, §4.1) | 12,862,309 |
| instalments shared by several applicants | 0 |
| share of instalments with more than one payment row | 0.0568 |
| "underpaid" rows under the frozen per-row definition | 1,295,493 |
| **share of those that are false** (the instalment was fully paid across its rows) | **0.9975** |
| INST_UNDERPAID_SHARE, per row vs per instalment, across 339,578 applicants | **Spearman 0.102**; 26.1% of applicants differ |
| INST_LATE_SHARE, per row vs per instalment | Spearman 0.9991; 3.0% of applicants differ |
| peak RSS of the eda process | 2,849.5 MiB |
| `change_request_triggered` | `true` |

Both D-004 conditions fire for UNDERPAID: 0.9975 > 0.10, and 0.102 < 0.9. LATE passes (0.9991 ≥ 0.9). In short, the frozen INST_UNDERPAID_SHARE mostly measures "pays in several parts", not "pays less than was due".

**How rare true underpayment is (reviewer-measured, R1-05).**
- 2,934 instalments are truly underpaid under the per-instalment rule with only the relative tolerance (1e-6). Of these:
  - 128 are short by less than 1 currency unit;
  - 365 are short by less than 10 units;
  - 623 are short by less than 1% of the amount due.
- **Under the adopted rule (with the 1-unit floor, R2-01): 2,806 underpaid instalments, and 2,372 of the 307,511 application rows (0.77%)** have a non-zero INST_UNDERPAID_SHARE (2,669 of 339,587 installments applicants, 0.79%). The floor removes exactly 128 flags and adds none; the same rule in float64 also gives 2,806 (reviewer-measured, round 2).
- Under the relative-only rule the figures were 2,934 instalments and 2,488 application rows (0.81%); they are kept only for comparison.
- Sanity check by arithmetic: true underpaid rows ≈ 1,295,493 × (1 − 0.9975492) ≈ 3,175. Every row of a truly underpaid instalment is itself below the amount due, so at most about 3,175 instalments can be underpaid. The measured 2,934 is below that bound.
- **Consequence:** INST_UNDERPAID_SHARE is a rare signal. Nobody may present it as a major driver of decisions (R1-05 condition).

**Currency.** The dataset does not document its currency, and it is not Indian data (brief §4). Amounts are therefore given in "currency units", never in rupees.

---

## 2. Options

Throughout, an **instalment** is one group of payment rows with the same (SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT). §4.1 explains this key.

### (A) Compute all four INST_* aggregates per instalment
First group payment rows into instalments:
- due = max AMT_INSTALMENT;
- paid = sum AMT_PAYMENT;
- last_entry = max DAYS_ENTRY_PAYMENT.

Then aggregate per applicant:
- late = last_entry > due day;
- underpaid = shortfall above a small tolerance (§4.1 rule 4);
- INST_COUNT = number of instalments;
- INST_MAX_DAYS_LATE = max(last_entry − due day, 0).

- **Pros**
  - It is correct: a split payment that adds up is not "underpaid", which removes the false letters described in §1.
  - All four features use one unit of analysis (the instalment), and both shares have one denominator, which is easy to explain: "the share of your instalments that were late or short".
  - It keeps the 14 aggregates. DEC-02, AGGREGATE_COLUMNS, the 13-family taxonomy, the feature names and the dtypes all stay the same.
  - The logic already exists and is tested (`eda.instalment_level`, with tests R2-01 and R2-02). It moves into `features.py`; nothing is invented.
  - INST_MAX_DAYS_LATE keeps exactly the same values (§4.1).
- **Cons**
  - INST_UNDERPAID_SHARE is sparse: non-zero for 0.77% of application rows (2,372, reviewer-measured under the 1-unit floor). The model may give it little weight. That is honest, not a defect.
  - The feature build gets a second groupby over 7 columns (§5.3).
  - INST_COUNT changes meaning, from payment rows to instalments. They differ for about 5.7% of instalments.

### (B) Compute only UNDERPAID per instalment; keep LATE (and COUNT) per row
- **Pros**
  - LATE changes least: Spearman 0.9991.
- **Cons**
  - The two shares in the same family would have **different denominators**, and INST_COUNT would match only one of them.
  - It still needs the groupby, so it costs the same as A.
  - The per-row LATE differences (3.0% of applicants) stay, although fixing them would be free.

### (C) Drop INST_UNDERPAID_SHARE; leave the other three per row
- **Pros**
  - Least code, and no new groupby.
- **Cons**
  - It means 14 → 13 aggregates, which churns AGGREGATE_COLUMNS, the tests, the fixture, the taxonomy, ARCHITECTURE §5.1 and the DEC-02 wording.
  - It throws away a real (if rare) signal.
  - INST_COUNT stays inflated by split payments.

### (D) Compute LATE, MAX_DAYS_LATE and COUNT per instalment; drop UNDERPAID
- **Pros**
  - Consistent units, and no sparse feature.
- **Cons**
  - It pays A's groupby cost and also C's churn, and XGBoost handles a mostly-zero column at no cost anyway.

### Considered and not proposed
- **Adding INST_SPLIT_SHARE** ("pays in several parts"). It traces to no objective and has no sayable meaning.
- **Using NUM_INSTALMENT_VERSION in the key.** See §4.1: it is not needed, because the choice of due amount does not change any classification.
- **Treating "no payment recorded" as underpaid and late.** Vishnu decided against this for v1.1 (R1-01 = option A); see §4.1 rule 4 and the known limitation in §4.4.

---

## 3. Recommendation: Option A (the reviewer agrees)

A is the simplest option that is correct and keeps the late and underpaid definitions consistent:
- 99.75% false flags become 0 by construction;
- all four INST_* features share one unit;
- no feature name, dtype, family, label, tip, alias or count changes;
- it reuses code and tests that already exist.

B costs as much as A but leaves the units inconsistent. C is less code but more documentation churn, and it leaves INST_COUNT inflated. D combines the costs of A and C.

---

## 4. Exact new definitions

### 4.1 Text for ARCHITECTURE §4.2
This replaces the 4 `installments_payments` rows in the aggregate table:

| table | aggregate (name) | definition | family |
|---|---|---|---|
| installments_payments | INST_COUNT | number of instalments per applicant (instalment = rows with the same SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT) | repayment_history |
| installments_payments | INST_LATE_SHARE | mean over instalments with a known payment date of (last payment day > due day), where last payment day = max DAYS_ENTRY_PAYMENT in the instalment | repayment_history |
| installments_payments | INST_MAX_DAYS_LATE | max over instalments of max(last payment day − DAYS_INSTALMENT, 0) | repayment_history |
| installments_payments | INST_UNDERPAID_SHARE | mean over instalments with a known payment amount of (sum AMT_PAYMENT < max AMT_INSTALMENT − max(max AMT_INSTALMENT × `inst_amount_rel_tol`, `inst_amount_abs_tol`)) | repayment_history |

Add this paragraph under the table:

> **Why per instalment (CR-01).**
> - The table has one row per payment, and 5.68% of instalments are paid in several rows. Judged per row, 99.75% of "underpaid" flags were false (Step 1 EDA). Each instalment is therefore judged once, on its total and on its last payment.
> - **Key.** The key includes DAYS_INSTALMENT so that every instalment has exactly one due day, which "late" needs. The 3-part key gives 12,862,309 instalments. The 2-part key (SK_ID_PREV, NUM_INSTALMENT_NUMBER) gives 12,861,994. Only 303 of the 2-part pairs carry more than one due day; together they hold 618 instalments under the 3-part key.
> - **NUM_INSTALMENT_VERSION is not used.** 0.70% of instalments (89,584) mix rows with different AMT_INSTALMENT. They are classified identically whether due is the max or the min (measured under the relative-only rule: 2,934 underpaid either way, 0 of them among the 89,584).
> - **Tolerance.** An instalment counts as underpaid only if it is short by more than max(1e-6 × amount due, 1 currency unit).
>   - The relative part absorbs float32 rounding when split parts are added back together (R2-01). On the largest instalment (3,771,488 units) it allows at most about 3.8 units, while float32 spacing at that size is 0.25.
>   - The 1-unit floor stops rounding-sized shortfalls in the source data from being called underpayment. It removes exactly 128 flags (all short by less than 1 unit) and adds none, leaving 2,806 underpaid instalments.
>   - On the real data the 1-unit floor decides every case (0 underpaid instalments have due > 1,000,000, the only range where the relative part exceeds 1 unit); the relative part is kept as a guard for float32 rounding on very large amounts and is tested on its own (R2-02).
>   - The dataset's currency is not documented.

**Rules, applied in this order** (in `features.instalment_level`, then `features.aggregate_installments`):
1. **Columns read:** `SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT, AMT_PAYMENT`. These are already in the interim Parquet (`load.TABLES`), so the CSV is not re-read.
2. **Group** by `INSTALMENT_KEY = [SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT]` with `sort=False, dropna=False`.
   - `dropna=False` is a guard only: 0 NaN were measured in DAYS_INSTALMENT (reviewer-measured). If a NaN ever appears, the row still forms an instalment instead of silently vanishing.
   - SK_ID_CURR is carried with `first()`; 0 instalments are shared by several applicants (EDA).
3. **Per instalment:**
   - `due` = max AMT_INSTALMENT (NaN skipped);
   - `paid` = sum AMT_PAYMENT (NaN skipped);
   - `n_paid` = count of non-NaN AMT_PAYMENT;
   - `last_entry` = max DAYS_ENTRY_PAYMENT (NaN skipped).
4. **underpaid** = 1.0 if `paid < due − max(due × rel_tol, abs_tol)`, else 0.0. Here `rel_tol` = `features.inst_amount_rel_tol` = 1e-6 and `abs_tol` = `features.inst_amount_abs_tol` = 1.0 (R1-06).
   - It is **NaN** if `n_paid == 0` or if `due` is NaN. An instalment with no recorded payment is **unknown**, not underpaid (R1-01, Vishnu chose option A). See the known limitation in §4.4.
   - **Zero due:** with any known payment, the instalment is not underpaid (0.0), because `paid ≥ 0 > 0 − 1`. Reviewer-measured: 264 zero-due instalments, 0 flagged.
5. **late** = 1.0 if `last_entry > DAYS_INSTALMENT`, else 0.0.
   - It is NaN if `last_entry` is NaN (no payment date) or the due day is NaN.
   - A part paid on time does not cancel a later part: the last part decides.
6. **days_late** = max(`last_entry − DAYS_INSTALMENT`, 0). It is NaN under the same conditions as `late`.
7. **Per applicant** (group by SK_ID_CURR):
   - INST_COUNT = number of instalments, including those with no recorded payment;
   - INST_LATE_SHARE = mean of `late` (NaN skipped);
   - INST_UNDERPAID_SHARE = mean of `underpaid` (NaN skipped);
   - INST_MAX_DAYS_LATE = max of `days_late` (NaN skipped);
   - a share is NaN when it is unknown for every instalment of the applicant;
   - all outputs are float32.
8. **No history:** unchanged from v1.0. An applicant with no installment rows gets INST_COUNT = 0 and NaN for the other three (the `fillna(0)` on `*_COUNT` in `build_feature_table`).

**Why INST_MAX_DAYS_LATE is numerically unchanged.**
- The due day is constant within the key, so the maximum over rows of (entry − due) equals (last_entry − due).
- Clipping at 0 commutes with taking a maximum.
- Groups with every date missing are skipped in both versions.
- A test asserts the equality on the fixture.

**Config (`configs/default.yaml`).**
- Add `features.inst_amount_rel_tol: 1.0e-6` and `features.inst_amount_abs_tol: 1.0`.
- Remove `eda.split_check.amount_rel_tol`; the EDA check reads the features keys, so there is one source of truth.
- **R1-02 fix:** the comment now at `configs/default.yaml` lines 42–44 says "1e-6 is far below one cent on any instalment in the data". That is false: 1e-6 × 3,771,487.8 = 3.77 units. When the key moves, the builder rewrites the comment as: "relative part: float32 rounding of split parts (R2-01); at most about 3.8 units on the largest instalment (3,771,488), where float32 spacing is 0.25. abs part: shortfalls of 1 currency unit or less are rounding, not underpayment (CR-01 R1-06)."
- Bump `features.schema_version` from 1 to 2. Names and dtypes are unchanged, but the meaning changed. No real-data `features.parquet` exists yet. The literals `"1"` in `tests/test_engine.py:66` and `tests/test_schemas.py:44` are fixture strings and stay as they are.

### 4.2 Text for DATA_PLAN §3.2 and §4.2
This replaces the installments row of the §3.2 table:

| table | columns read (`usecols`) | aggregates produced |
|---|---|---|
| installments_payments | `SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT, AMT_PAYMENT` | INST_COUNT, INST_LATE_SHARE, INST_MAX_DAYS_LATE, INST_UNDERPAID_SHARE, all **per instalment** (CR-01) |

Add these bullets under the table:
- Installment rows are first grouped into instalments by (SK_ID_PREV, NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT), then aggregated per applicant (ARCHITECTURE §4.2, CR-01).
- **Missing values.** A payment row with no amount or no date is skipped in the sums and maxima. An instalment with no known payment amount (or date) counts in INST_COUNT but is left out of the underpaid (or late) share. With zero due, the instalment is "not underpaid" when any payment is known.
- **Known limitation (CR-01, R1-01; reviewer-measured).**
  - 2,891 instalments have no recorded payment at all, against 2,806 underpaid ones under the 1-unit floor.
  - They fall on 1,249 applicants, 760 of whom have no other underpaid instalment under the 1-unit floor.
  - They are spread across the history, not bunched at the application date: due-day quantiles are −1765 / −492 / −9 at 10% / 50% / 90%, and 44% are the credit's last instalment.
  - Whether they are missed payments or data artefacts is UNVERIFIED; the column descriptions do not say.
  - They are treated as unknown. As a result, an applicant who never paid an instalment can show a *lower* underpaid or late share than one who paid slightly short.
  - Revisit this only through a new CR.

In DATA_PLAN §4.2, change the sizing row to `installments (7 cols × 4 B) | 13,605,401 × 7 | ≈ 381 MB` (arithmetic).

### 4.3 Text for ARCHITECTURE §11, risk R1 (R1-04)
In the mitigation cell, replace "aggregate installments in one groupby over 5 columns (about 270 MB of raw arrays by arithmetic)" with:

> "instalment groupby then applicant groupby over 7 columns (≈ 381 MB raw arrays, arithmetic); EDA peak 2,849.5 MiB measured"

The rest of the cell is unchanged.

### 4.4 Known limitation, for ARCHITECTURE §4.2 (one line under the rules)
> "Instalments with no recorded payment (2,891; 1,249 applicants, 760 with no other underpaid instalment under the 1-unit floor) are treated as unknown, not as missed (Vishnu, CR-01 R1-01). The repayment features therefore do not capture never-paid instalments. This is a known limitation; the counts are reported by the EDA check."

The `repayment_history` alias "missed payment" stays, because it is verifier vocabulary and not a claim. Under this limitation, though, the features do not measure missed payments. Teach this in Phase C.

### 4.5 Text for BUILD_PLAN Task 1.4
Split the task in two, so that no task touches more than 5 files.

**Task 1.4a: history aggregates per instalment (CR-01).**
- Files: `features.py`, `tests/test_aggregates.py`, `tests/fixtures/mini_side_tables.py`, `configs/default.yaml`, and a comment-only edit in `load.py`.
- Acceptance criteria:
  - all 14 aggregates match hand values on the mini tables, **including a split-payment instalment**;
  - tests pin the float32-split, the 1-unit floor, zero-due and no-payment cases;
  - INST_MAX_DAYS_LATE equals the per-row formula on the fixture.
- Size: S.

**Task 1.4b: EDA check on the new definition.**
- Files: `eda.py`, `tests/test_eda.py`.
- Acceptance criteria:
  - the check still reproduces the CR-01 evidence (per row vs the new feature);
  - it adds the counts in §5.1;
  - on the real run, those counts match the reviewer-measured values in this CR. Any mismatch goes back to the reviewer before Task 1.5.
- Size: XS.

---

## 5. Impact

### 5.1 Files and tests the builder changes (after approval only)

| File | Change |
|---|---|
| `verireason/data/features.py` | <ul><li>Add `INSTALMENT_KEY` and `instalment_level(inst, rel_tol, abs_tol) -> DataFrame`, moved from `eda.py` and trimmed to rules 3–6.</li><li>Change `aggregate_installments(inst, rel_tol, abs_tol)` to call it, then group per applicant (rule 7).</li><li>Add `SK_ID_PREV` and `NUM_INSTALMENT_NUMBER` to `INSTALLMENT_INPUTS`.</li><li>`build_feature_table` passes the two config tolerances.</li><li>Update the docstring and the comment at lines 45–46.</li></ul> |
| `verireason/data/eda.py` | <ul><li>Import the per-instalment definition from `features`; do not redefine it.</li><li>Keep the old per-row formula in `eda.py` only, as a diagnostic `row_level_shares`, so the CR-01 evidence stays reproducible.</li><li>Group the extra diagnostics (`n_flagged`, `curr_min`, `curr_max`) by the imported `INSTALMENT_KEY`.</li><li>Add these fields as regression values for the reviewer-measured numbers:<ul><li>`n_underpaid_instalments` (expected exactly 2,806, reviewer-measured under the 1-unit floor);</li><li>`share_applicants_underpaid_nonzero` over application rows (expected 2,372 / 307,511 ≈ 0.77%);</li><li>`n_instalments_due_varies` (expected 89,584);</li><li>`n_prev_number_pairs` (expected 12,861,994);</li><li>`n_instalments_no_payment` (expected 2,891);</li><li>`n_applicants_no_payment` (expected 1,249).</li></ul></li><li>The D-004 fields stay, as the record of why CR-01 exists.</li></ul> |
| `configs/default.yaml` | Add the two tolerances, remove `eda.split_check.amount_rel_tol`, rewrite the comment (§4.1) and set `schema_version: 2`. |
| `verireason/data/load.py` | Comment only (lines 49–50): the two ID columns are now feature inputs. |
| `tests/fixtures/mini_side_tables.py` | <p>Add a split instalment for applicant 100002: rows `(100002, 15, 2, -170, -175.0, 1000.0, 600.0)` and `(100002, 15, 2, -170, -172.0, 1000.0, 400.0)`.</p><p>New EXPECTED[100002]: INST_COUNT 2, INST_LATE_SHARE 0.5, INST_UNDERPAID_SHARE 0.0, INST_MAX_DAYS_LATE 50.0. The per-row rule would give 3, 1/3, 2/3 and 50.</p><p>The other applicants are unchanged. 100003's shortfall of 100 is well above the floor, and 100001's shortfall of 100 is also above it.</p> |
| `tests/test_aggregates.py` | <p>Update the `aggregate_installments` call.</p><p>New tests:</p><ul><li>`test_split_payment_counts_once`;</li><li>`test_float32_split_is_not_underpaid` (moved from `test_eda`, with `abs_tol=0` so that it still tests the relative part);</li><li>`test_shortfall_within_one_unit_is_not_underpaid` (short by 0.5 gives 0; short by 1.5 gives 1);</li><li>`test_zero_due_is_not_underpaid`;</li><li>`test_instalment_with_no_payment_is_counted_but_not_in_shares`;</li><li>`test_max_days_late_equals_per_row_formula`;</li><li>`test_last_part_decides_late` (moved from `test_eda`).</li></ul> |
| `tests/test_eda.py` | Read the tolerances from `features`, move the 2 tests above out, and assert the new counts on `SPLIT_ROWS` (hand values), including one no-payment instalment. |

That is 7 files across 2 tasks, at most 5 each. **Builder estimate: about 3.5–4.5 h** (estimate), plus about 1 h of architect doc edits after approval.

### 5.2 Taxonomy and letter wording: no change
- `repayment_history` keeps its 5 features, its label ("your record of repaying past loans on time"), its tip and its aliases. There are still 13 families.
- The writer sees family labels only, never feature names or numbers. No template, rule or lexicon names "underpaid".
- Net effect on letters: a split-payer no longer gets a false repayment reason. Never-paid instalments do not feed these features (§4.4), so the letters neither claim nor deny them.

### 5.3 RAM, time and cost
- **Measured anchors.**
  - EDA process peak: 2,849.5 MiB.
  - Load step peak: 3,595.8 MB.
  - Reviewer: load plus an 8-aggregation 3-part-key groupby, about 5.1 s and 1,828 MiB RSS. That figure is current RSS, not peak.
- **Feature-build estimate (not measured):** peak at or below about 3–3.5 GiB, under the DATA_PLAN 6 GB target. The existing line "peak RSS after the installments aggregates" measures it.
- **Extra raw arrays:** 2 × 13,605,401 × 4 B ≈ 109 MB (arithmetic).
- **Time:** seconds to tens of seconds on Vishnu's PC (estimate, anchored on the reviewer's 5.1 s groupby).
- **Cost:** ₹0, because it runs locally or on free Colab. No run is wasted: no real-data features, models, SHAP values or Rashomon artefacts exist yet (STATE.md; `data/processed/` is absent).

### 5.4 Dependencies and decisions
- No new dependency.
- DEC-02 ("~14 aggregates") still holds.
- D-004 stays as the record of the trigger.
- On approval, D-005 records:
  - Option A;
  - the 3-part key;
  - no-payment treated as unknown (R1-01 = A, with its known limitation);
  - the 1-unit floor (R1-06);
  - `schema_version` 2.

---

## 6. Re-verifying Steps 1–4 after the change

Steps 1–4 were built and reviewed against fixtures; no real-data artefact exists yet. Re-check everything downstream on the new definition.

1. **Run the full suite and lint (local):** `pytest -q` and `ruff check .; ruff format --check .`, all green. The files that matter most:
   - Step 1:
     - `tests/test_aggregates.py`: all of it, including `test_there_are_14_aggregates`, `test_installment_aggregates`, `test_feature_table_keeps_application_rows_and_fills_counts`, `test_feature_table_files` and the new tests in §5.1;
     - `tests/test_eda.py`: `test_installment_split_check_on_hand_computed_split_payments`, `test_instalment_level_shares_per_applicant`, `test_change_request_rule_is_either_condition`, `test_main_writes_summary_json`;
     - `tests/test_features.py`: `test_dtypes_are_category_or_float32`, plus the schema-version assertion at line 102;
     - `tests/test_split.py` (all 5) and `tests/test_policy.py`;
     - `tests/test_train.py`: `test_training_matrices_follow_the_schema`, `test_tune_saves_every_grid_model_and_the_reference`, `test_load_split_matrices_aligns_rows`.
   - Step 2:
     - `tests/test_taxonomy.py`, especially `test_real_taxonomy_has_13_families_and_3_coarse_groups` and `test_unmapped_feature_raises`;
     - `tests/test_audit.py`, especially `test_run_audit_writes_the_three_files` and `test_run_unsayable_writes_both_result_files`.
   - Step 3:
     - `tests/test_shap_groups.py`;
     - `tests/test_engine.py`: `test_run_engine_writes_one_reasons_line_per_rejected_test_applicant` and `test_provenance_is_ungated_and_its_hashes_are_stable`;
     - `tests/test_schemas.py`.
   - Step 4: `tests/test_rashomon.py`, `tests/test_stability.py`, `tests/test_gate.py`, and the gated tests in `test_engine.py`.
2. **Run the real runs, in order:**
   1. `python -m verireason.data.eda`. It reproduces the §1 EDA numbers, and its new counts must match this CR's reviewer-measured values.
   2. `python -m verireason.data.features`. Record the peak RSS and the split summary.
   3. The planned P9 → P10 → P12 → Step 4 runs.
3. **Reviewer mutation tests (step mode):**
   - Revert `aggregate_installments` to the per-row rule: `test_split_payment_counts_once` must fail.
   - Drop the `abs_tol` term: `test_shortfall_within_one_unit_is_not_underpaid` must fail.

---

## 7. Questions for the reviewer and Vishnu
1. Approve Option A? The reviewer and the architect both recommend it.
2. Confirm the 3-part key. It is decided by evidence (§4.1); this is a confirmation, not an open question.
3. Bump `features.schema_version` to 2? Recommended, and the reviewer agrees.
4. *(Answered by Vishnu)* No-payment instalments: **A, unknown**, recorded as a known limitation.
5. *(Answered by Vishnu)* A 1-currency-unit shortfall floor: **accepted as the default**.

---

## 8. Review response

| finding id | severity | accepted/rejected | change made, or evidence for rejecting |
|---|---|---|---|
| R1-01 | MAJOR | accepted | Removed the unsupported "the real data showed no problem" sentence. Quoted the reviewer-measured counts: 2,891 no-payment instalments vs 2,934 truly underpaid; 1,249 applicants, 755 with no other underpaid instalment; due-day quantiles −1765 / −492 / −9; 44% are the credit's last instalment. Vishnu chose **option A (unknown)**. Rule 4 now cites that decision. Known-limitation text added for DATA_PLAN §3.2 and ARCHITECTURE §4.2 (§4.2, §4.4). Task 1.4b reports `n_instalments_no_payment` and `n_applicants_no_payment`. The note on the "missed payment" alias is in §4.4. |
| R1-02 | MINOR | accepted | Replaced the false claim with "at most about 3.8 units on the largest instalment (3,771,488), where float32 spacing is 0.25" (§4.1). Named the false comment at `configs/default.yaml` lines 42–44 ("far below one cent") and gave the builder its exact replacement. Amounts are in "currency units" throughout; the currency is not documented. |
| R1-03 | MINOR | accepted | The 3-part key is stated as decided, quoting 12,861,994 (2-part) vs 12,862,309 (3-part) and the 303 pairs with more than one due day (618 instalments). `NUM_INSTALMENT_VERSION` is not used; the 0.70% of instalments (89,584) with varying AMT_INSTALMENT are classified identically under due = max or min. `dropna=False` is kept as a guard only (0 NaN measured). Q2 is now a confirmation. `n_prev_number_pairs` is now a regression value, not a question to be settled. |
| R1-04 | MINOR | accepted | Exact replacement text for the ARCHITECTURE §11 R1 mitigation cell added (§4.3): 7 columns, about 381 MB, EDA peak 2,849.5 MiB. |
| R1-05 | MINOR | accepted | Quoted the measured sparsity, 2,488 of 307,511 application rows (0.81%), and the shortfall sizes: 128 below 1 unit, 365 below 10 units, 623 below 1% of due (§1, §2 A). The derived bound is kept as a sanity check. Added the condition that the feature must not be presented as a major driver. |
| R2-01 | MINOR | accepted | §1, §2 A, §4.2, §4.4 and §5.1 now quote the adopted-rule figures: 2,806 underpaid instalments (exact 1.4b expectation), 2,372 application rows (0.77%), 760 no-payment applicants with no other underpaid instalment. The relative-only figures are kept only for comparison. |
| R2-02 | MINOR | accepted | §4.1 "Tolerance" now says the 1-unit floor decides every case on this data (0 underpaid instalments have due > 1,000,000); the relative part stays as a tested guard. |
| R1-06 | SUGGESTION | accepted (Vishnu: default) | Rule 4 is now `paid < due − max(due × rel_tol, abs_tol)`, with `features.inst_amount_abs_tol: 1.0` (1 currency unit). This removes about 128 rounding-sized flags. New test and mutation check (§5.1, §6). |

---

## 9. Changelog

| Revision | Date | Change |
|---|---|---|
| 1 | 2026-12-05 | First proposal: Option A recommended. |
| 3 | 2026-12-05 | Approved (reviewer round 2; Vishnu, D-005). R2-01: figures restated under the adopted 1-unit floor (2,806 instalments; 2,372 rows, 0.77%; 760 applicants). R2-02: the floor decides every case on this data. Applied to ARCHITECTURE v1.1, DATA_PLAN and BUILD_PLAN. |
| 2 | 2026-12-05 | Review round 1: all 6 findings accepted. Vishnu's R1-01 = A (unknown, known limitation) and R1-06 = 1-unit floor applied. Key stated as decided; §11 R1 text added; measured sparsity and shortfalls quoted; tolerance wording and config comment corrected; currency in units. |
