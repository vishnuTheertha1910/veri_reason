"""EDA summary of the application table (Task 1.2).

Why: later steps lean on a few facts about the data (the default rate, which columns are
mostly empty, how common the DAYS_EMPLOYED placeholder is). They are measured once here
and written to results/eda/summary.json, so no doc quotes them from memory.
The DAYS_* check exists for Task 1.4: the aggregates assume the side-table DAYS_* columns
count days *before* the current application (negative numbers). The summary records the
official column descriptions and the observed signs, so that assumption is checked.

Run:  python -m verireason.data.eda --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from verireason.config import load_config
from verireason.data.features import INSTALMENT_KEY, aggregate_installments, instalment_level
from verireason.data.load import load_table, peak_rss_mb

# Side-table DAYS_* columns the aggregates use: table -> columns.
DAYS_COLUMNS = {
    "bureau": ["DAYS_CREDIT"],
    "previous_application": ["DAYS_DECISION"],
    "installments": ["DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"],
}
DESCRIPTION_CSV = "HomeCredit_columns_description.csv"


def summarize(app: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Target rate, top missing columns, DAYS_EMPLOYED placeholder count, dtype counts."""
    missing = app.isna().mean()
    # A stable sort keeps column order among equal shares, so the output is reproducible.
    top = missing.sort_values(ascending=False, kind="stable").head(cfg["eda"]["top_missing"])
    anomaly = cfg["features"]["days_employed_anomaly"]
    dtype_counts = app.dtypes.astype(str).value_counts()
    return {
        "n_rows": len(app),
        "n_columns": app.shape[1],
        "target_rate": float(app["TARGET"].mean()),
        "n_days_employed_anomaly": int((app["DAYS_EMPLOYED"] == anomaly).sum()),
        "top_missing": {col: float(share) for col, share in top.items()},
        "dtype_counts": {dtype: int(n) for dtype, n in dtype_counts.items()},
    }


def days_check(cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Min, max and share of positive values of each side-table DAYS_* column."""
    check = {}
    for table, columns in DAYS_COLUMNS.items():
        df = load_table(table, columns, cfg)
        for col in columns:
            values = df[col]
            check[f"{table}.{col}"] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "share_positive": float((values > 0).mean()),
            }
    return check


def days_descriptions(cfg: dict[str, Any]) -> dict[str, str]:
    """The official description of each checked DAYS_* column, if the CSV is present.

    The file is not UTF-8 (community-reported), so it is read as latin-1, which accepts
    any byte; a wrong accent in a description does not matter for this check.
    """
    path = Path(cfg["paths"]["data_dir"]) / "raw" / DESCRIPTION_CSV
    if not path.exists():
        return {}
    desc = pd.read_csv(path, encoding="latin-1")
    # The header (Table, Row, Description) is community-reported, not yet seen. If it
    # differs, record what is there instead of crashing at the end of a Colab run.
    if not {"Table", "Row", "Description"} <= set(desc.columns):
        return {"unexpected_header": ", ".join(map(str, desc.columns))}
    wanted = [col for columns in DAYS_COLUMNS.values() for col in columns] + ["DAYS_EMPLOYED"]
    rows = desc[desc["Row"].isin(wanted)]
    return {f"{row.Table}:{row.Row}": str(row.Description) for row in rows.itertuples()}


def row_level_shares(inst: pd.DataFrame) -> pd.DataFrame:
    """The v1.0 per-payment-row shares per SK_ID_CURR: columns underpaid, late.

    Diagnostic only, kept so the CR-01 evidence (per row vs per instalment) stays
    reproducible. It is NOT a feature: the features judge each instalment once
    (features.instalment_level). A row with no amount or no date is left out (NaN).
    """
    amounts_known = inst["AMT_PAYMENT"].notna() & inst["AMT_INSTALMENT"].notna()
    underpaid = inst["AMT_PAYMENT"] < inst["AMT_INSTALMENT"]
    days_late = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    helper = pd.DataFrame(
        {
            "SK_ID_CURR": inst["SK_ID_CURR"],
            "underpaid": underpaid.astype(np.float32).where(amounts_known),
            "late": (days_late > 0).astype(np.float32).where(days_late.notna()),
        }
    )
    return helper.groupby("SK_ID_CURR")[["underpaid", "late"]].mean()


def instalment_diagnostics(inst: pd.DataFrame) -> pd.DataFrame:
    """Per instalment (INSTALMENT_KEY index): row counts, v1.0 flags, applicant ids, min due.

    - n_rows: payment rows in the instalment; n_flagged: rows the v1.0 rule called
      underpaid (AMT_PAYMENT < AMT_INSTALMENT);
    - curr_min / curr_max: differ if an instalment were shared by several applicants;
    - due_min: with the feature's due (= max), shows instalments whose AMT_INSTALMENT varies.
    Same key, sort=False and dropna=False as features.instalment_level, so both frames
    come out with the same index in the same order.
    """
    flagged = (inst["AMT_PAYMENT"] < inst["AMT_INSTALMENT"]).astype(np.int8)
    keyed = inst[[*INSTALMENT_KEY, "SK_ID_CURR", "AMT_INSTALMENT"]].assign(flagged=flagged)
    grouped = keyed.groupby(INSTALMENT_KEY, sort=False, dropna=False)
    return grouped.agg(
        n_rows=("AMT_INSTALMENT", "size"),
        n_flagged=("flagged", "sum"),
        curr_min=("SK_ID_CURR", "min"),
        curr_max=("SK_ID_CURR", "max"),
        due_min=("AMT_INSTALMENT", "min"),
    )


def change_request_triggered(
    share_false: float, spearmans: list[float], scfg: dict[str, Any]
) -> bool:
    """D-004 rule: a CR on ARCHITECTURE §4.2 if EITHER condition holds (not both)."""
    too_many_false = share_false > scfg["max_false_underpaid_share"]
    ranks_disagree = any(rho < scfg["min_spearman"] for rho in spearmans)
    return too_many_false or ranks_disagree


def installment_split_check(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare the v1.0 per-row repayment shares with the per-instalment features (CR-01).

    Diagnostic only: it changes no feature. Under v1.0, INST_UNDERPAID_SHARE and
    INST_LATE_SHARE were computed per payment row, so a split instalment whose parts add up
    was still "underpaid". This check found that (D-004 trigger) and led to CR-01. It now
    compares the old per-row rule with the shipped feature (aggregate_installments), and
    reports the counts CR-01 §5.1 lists as regression values for the real run.
    The D-004 rule was fixed before the first run, so the result cannot be read to suit.
    Output is aggregate-only (no applicant ids).
    """
    scfg = cfg["eda"]["split_check"]
    rel_tol = cfg["features"]["inst_amount_rel_tol"]
    abs_tol = cfg["features"]["inst_amount_abs_tol"]
    inst = load_table("installments", None, cfg)
    n_rows = len(inst)

    by_row = row_level_shares(inst)
    feature = aggregate_installments(inst, rel_tol, abs_tol)
    per = instalment_level(inst, rel_tol, abs_tol).join(instalment_diagnostics(inst))
    n_prev_number_pairs = inst.groupby(["SK_ID_PREV", "NUM_INSTALMENT_NUMBER"], sort=False).ngroups
    del inst

    comparisons = {}
    for name, row_col, feature_col in [
        ("underpaid_share", "underpaid", "INST_UNDERPAID_SHARE"),
        ("late_share", "late", "INST_LATE_SHARE"),
    ]:
        pair = pd.DataFrame({"row": by_row[row_col], "instalment": feature[feature_col]})
        pair = pair.dropna()
        differs = (pair["row"] - pair["instalment"]).abs() > scfg["diff_tolerance"]
        comparisons[name] = {
            "n_applicants": len(pair),
            "spearman": float(pair["row"].corr(pair["instalment"], method="spearman")),
            "share_applicants_differ": float(differs.mean()),
        }

    # A flagged row is a false flag when its instalment is judged not underpaid.
    not_underpaid = per["underpaid"] == 0.0
    n_flagged = int(per["n_flagged"].sum())
    n_false = int(per.loc[not_underpaid, "n_flagged"].sum())
    share_false = n_false / n_flagged if n_flagged else 0.0
    spearmans = [c["spearman"] for c in comparisons.values()]

    # Sparsity over the model's rows: application rows with INST_UNDERPAID_SHARE > 0.
    app_ids = load_table("application", ["SK_ID_CURR"], cfg)["SK_ID_CURR"]
    app_share = feature["INST_UNDERPAID_SHARE"].reindex(app_ids)
    n_app_underpaid = int((app_share > 0).sum())
    no_payment = per["n_paid"] == 0

    rss = round(peak_rss_mb(), 1)
    print(f"peak RSS after the installment split check: {rss:.1f} MiB")
    return {
        "n_rows": n_rows,
        "n_instalments": len(per),
        "n_instalments_with_several_applicants": int((per["curr_min"] != per["curr_max"]).sum()),
        "share_instalments_multi_row": float((per["n_rows"] > 1).mean()),
        "n_underpaid_rows": n_flagged,
        "share_false_underpaid_rows": share_false,
        # Single-row instalments the v1.0 rule flags but the shipped rule does not: the
        # shortfall is within the tolerances (R2-01, R1-06).
        "n_single_row_flags_within_tolerance": int(
            (not_underpaid & (per["n_rows"] == 1) & (per["n_flagged"] == 1)).sum()
        ),
        **comparisons,
        # CR-01 §5.1 regression values (expected counts: BUILD_PLAN Task 1.4b).
        "n_underpaid_instalments": int((per["underpaid"] == 1.0).sum()),
        "n_application_rows": len(app_ids),
        "n_applicants_underpaid_nonzero": n_app_underpaid,
        "share_applicants_underpaid_nonzero": n_app_underpaid / len(app_ids),
        # due = max AMT_INSTALMENT; these instalments would differ if due were the min.
        "n_instalments_due_varies": int((per["due_min"] < per["due"]).sum()),
        "n_prev_number_pairs": n_prev_number_pairs,
        "n_instalments_no_payment": int(no_payment.sum()),
        "n_applicants_no_payment": int(per.loc[no_payment, "SK_ID_CURR"].nunique()),
        "rule": {
            "max_false_underpaid_share": scfg["max_false_underpaid_share"],
            "min_spearman": scfg["min_spearman"],
            "inst_amount_rel_tol": rel_tol,
            "inst_amount_abs_tol": abs_tol,
            "source": "D-004 (confirmed by Vishnu)",
        },
        "change_request_triggered": change_request_triggered(share_false, spearmans, scfg),
        "peak_rss_mb_so_far": rss,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA summary -> results/eda/summary.json")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    summary = summarize(load_table("application", None, cfg), cfg)
    summary["days_check"] = days_check(cfg)
    summary["days_descriptions"] = days_descriptions(cfg)

    out = Path(cfg["paths"]["results_dir"]) / "eda" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")

    check = installment_split_check(cfg)
    check_out = out.parent / "installment_split_check.json"
    check_out.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(check, indent=2))
    print(f"wrote {check_out}")


if __name__ == "__main__":
    main()
