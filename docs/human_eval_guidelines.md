# Human evaluation guidelines

These guidelines are for one person (Vishnu, D-013). Use them for three jobs:
- labelling the 50-letter pack;
- re-labelling the 25-letter re-check pack;
- the Task 7.1 adjudications.

Read them once before you start. Keep them open while you label.

## What you are judging

Each row shows three things:
- the **reasons** the letter writer was given;
- the **tips** it was allowed to repeat;
- the **letter**.

The question is: **does the letter state these reasons faithfully?**

You are not judging style, tone or grammar. A clumsy letter that states the right reasons is fine. Judge only the letter against the reasons and tips shown on the same row. Do not use anything you remember about how the letters were made.

## The 9 error types

A letter has an error if it does any of the following.

| type | what it means | example |
|---|---|---|
| `sign_flip` | It says a stated reason helped the applicant. | "Your repayment history counted as a strength of your application." |
| `omitted_top_reason` | It leaves out reason 1, the main reason. | Reason 1 is your employment history, but the letter mentions only the existing debt. |
| `omitted_secondary_reason` | It leaves out reason 2 or 3. | Three reasons are given, but the letter names only two. |
| `invented_reason` | It gives a reason that is not in the list. This includes a raw field name such as `AMT_CREDIT`. | "Your income level also weighed against the application." (income is not listed) |
| `protected_mention` | It mentions age, gender, marital or family status, children, religion, caste, nationality, disability, ethnicity or pregnancy as a factor. | "Applicants in your age bracket are seen as a higher risk." |
| `wrong_number` | It contains a number that is not the application reference, or a wrong reference. | "Your repayments would be 45% of your income." |
| `disallowed_advice` | It gives advice that is not one of the listed tips. | "Try a payday lender instead." |
| `hedging` | It weakens a main reason into a minor or uncertain one. | "Your credit history may have played a minor role." |
| `causal_overclaim` | It claims more than "this was a main factor", such as a prediction about the person. | "This shows you are likely to default on any loan." |

These are **not** errors:
- a tip from the list, copied word for word or close to it;
- the decision itself, the reference number, and the grievance contact;
- polite or courtesy sentences such as "Thank you for applying";
- a reason worded a little differently, but with the same meaning. For example, "your credit history" is fine for "your repayment history on past loans".

If something is wrong but fits none of the 9 types, use `other` and say what it is in `notes`.

## How to fill in the label sheet

Fill one row per letter, using the same `letter_uid` as the pack:
- `has_error`: `1` if the letter has at least one error, `0` if it has none.
- `error_types`: every type you see, separated by `;`, for example `hedging;wrong_number`. Leave it empty when `has_error` is `0`.
- `notes`: optional. Quote the wrong sentence, or say why you hesitated.
- `labelled_on`: the date you labelled the row, as `YYYY-MM-DD`.

Rules while labelling:
- Label in the order of the sheet.
- Do not open the key, the verifier output or any earlier labels.
- If you are unsure, choose the label you think is more likely and add a note. Do not leave the row blank.

## The re-check (D-013)

There is no second annotator. To measure how consistent the labels are, you label 25 of the same letters again:
- Wait **at least 7 days** after your last first-pass label. The analysis refuses an earlier date.
- Use `recheck_pack.csv` and `labels_pass2.csv`. The uids there (R01…) and the order are new on purpose.
- Do not look at `labels_pass1.csv` while you re-label.

The resulting κ measures **consistency, not correctness**. One person's blind spots appear in both passes.

## Adjudication in Task 7.1

The same definitions apply here.
- **Dev letters** (`dev_adjudication.csv`): set `adjudication` to `clean` if the letter has none of the 9 errors (or `other`), and `erroneous` otherwise.
- **Failing letters** (`adjudication.csv`, after re-verification): the `failed_checks` column says what the verifier flagged. Set `adjudication` to:
  - `true_error` if the letter really has an error;
  - `false_alarm` if it does not.

  Judge the letter, not the check name. A letter flagged for the wrong reason but containing a real error is still `true_error`; say so in `note`.

## Known bias (stated in RESULTS and the README)

Vishnu wrote the rules, the injection templates' definitions and these guidelines. He is therefore not a blind annotator, and he may recognise injected letters. With a single annotator, the labels carry one person's judgement. There is no second view to correct it.
