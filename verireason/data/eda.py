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
from verireason.data.features import INSTALLMENT_INPUTS, aggregate_installments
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


def instalment_level(inst: pd.DataFrame, rel_tol: float) -> pd.DataFrame:
    """One row per scheduled instalment: SK_ID_CURR, n_rows, n_flagged, underpaid, late.

    A scheduled instalment is the group (SK_ID_PREV, NUM_INSTALMENT_NUMBER,
    DAYS_INSTALMENT). SK_ID_CURR is not in the key: a previous credit belongs to one
    applicant, so it is carried with first(); curr_min/curr_max let the caller check that.
    Leaving it out, plus one agg() pass instead of transforms, keeps RAM down (R2-03).
    - n_flagged: rows the frozen feature flags as underpaid (AMT_PAYMENT < AMT_INSTALMENT);
    - paid in full: sum(AMT_PAYMENT) >= AMT_INSTALMENT * (1 - rel_tol). The tolerance
      absorbs float32 rounding of split parts (R2-01); without it ~11% of fully paid
      2-part instalments look underpaid;
    - underpaid = not paid in full (NaN if no payment amount is known);
    - late = max(DAYS_ENTRY_PAYMENT) > DAYS_INSTALMENT: the last part decides.
    """
    keyed = inst.assign(flagged=(inst["AMT_PAYMENT"] < inst["AMT_INSTALMENT"]).astype(np.int8))
    grouped = keyed.groupby(["SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT"], sort=False)
    per = grouped.agg(
        SK_ID_CURR=("SK_ID_CURR", "first"),
        curr_min=("SK_ID_CURR", "min"),
        curr_max=("SK_ID_CURR", "max"),
        n_rows=("AMT_INSTALMENT", "size"),
        n_flagged=("flagged", "sum"),
        paid=("AMT_PAYMENT", "sum"),
        n_paid=("AMT_PAYMENT", "count"),
        due=("AMT_INSTALMENT", "max"),
        last_entry=("DAYS_ENTRY_PAYMENT", "max"),
    )
    del keyed, grouped
    due_day = per.index.get_level_values("DAYS_INSTALMENT")
    amount_known = (per["n_paid"] > 0) & per["due"].notna()
    paid_in_full = per["paid"] >= per["due"] * (1 - rel_tol)
    per["paid_in_full"] = paid_in_full & amount_known
    per["underpaid"] = (~paid_in_full).astype(float).where(amount_known)
    late = per["last_entry"].to_numpy() > due_day.to_numpy()
    per["late"] = pd.Series(late, index=per.index).astype(float).where(per["last_entry"].notna())
    return per.reset_index(drop=True)


def change_request_triggered(
    share_false: float, spearmans: list[float], scfg: dict[str, Any]
) -> bool:
    """D-004 rule: a CR on ARCHITECTURE §4.2 if EITHER condition holds (not both)."""
    too_many_false = share_false > scfg["max_false_underpaid_share"]
    ranks_disagree = any(rho < scfg["min_spearman"] for rho in spearmans)
    return too_many_false or ranks_disagree


def installment_split_check(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare the frozen per-row repayment shares with per-instalment versions (R1-02).

    Diagnostic only: it changes no feature. ARCHITECTURE §4.2 defines INST_UNDERPAID_SHARE
    and INST_LATE_SHARE per payment row. If one scheduled instalment is paid in several
    rows, each partial row counts as "underpaid" even when the parts add up, and a letter
    would then tell the applicant they underpaid. This measures how often that happens.
    The change-request rule (D-004, cfg["eda"]["split_check"]) was fixed before the run,
    so the result cannot be read to suit. Output is aggregate-only (no applicant ids).
    """
    scfg = cfg["eda"]["split_check"]
    inst = load_table("installments", None, cfg)
    n_rows = len(inst)

    # Row level first (the frozen features, from the same function), then free its temps.
    by_row = aggregate_installments(inst[INSTALLMENT_INPUTS])
    per = instalment_level(inst, scfg["amount_rel_tol"])
    del inst
    by_instalment = per.groupby("SK_ID_CURR")[["underpaid", "late"]].mean()

    comparisons = {}
    for name, row_col, inst_col in [
        ("underpaid_share", "INST_UNDERPAID_SHARE", "underpaid"),
        ("late_share", "INST_LATE_SHARE", "late"),
    ]:
        pair = pd.DataFrame({"row": by_row[row_col], "instalment": by_instalment[inst_col]})
        pair = pair.dropna()
        differs = (pair["row"] - pair["instalment"]).abs() > scfg["diff_tolerance"]
        comparisons[name] = {
            "n_applicants": len(pair),
            "spearman": float(pair["row"].corr(pair["instalment"], method="spearman")),
            "share_applicants_differ": float(differs.mean()),
        }

    # A flagged row is a false flag when its whole instalment was paid in full.
    n_flagged = int(per["n_flagged"].sum())
    n_false = int(per.loc[per["paid_in_full"], "n_flagged"].sum())
    share_false = n_false / n_flagged if n_flagged else 0.0
    spearmans = [c["spearman"] for c in comparisons.values()]
    rss = round(peak_rss_mb(), 1)
    print(f"peak RSS after the installment split check: {rss:.1f} MiB")
    return {
        "n_rows": n_rows,
        "n_instalments": len(per),
        "n_instalments_with_several_applicants": int((per["curr_min"] != per["curr_max"]).sum()),
        "share_instalments_multi_row": float((per["n_rows"] > 1).mean()),
        "n_underpaid_rows": n_flagged,
        "share_false_underpaid_rows": share_false,
        # The frozen feature compares each row exactly. On a single-row instalment, equal
        # CSV decimals give equal float32, so there is no rounding bias; this counts flags
        # where the shortfall is below the tolerance anyway (R2-01, for the CR decision).
        "n_single_row_flags_within_tolerance": int(
            (per["paid_in_full"] & (per["n_rows"] == 1) & (per["n_flagged"] == 1)).sum()
        ),
        **comparisons,
        "rule": {
            "max_false_underpaid_share": scfg["max_false_underpaid_share"],
            "min_spearman": scfg["min_spearman"],
            "amount_rel_tol": scfg["amount_rel_tol"],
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
