"""Feature engineering: one model table, one row per applicant (ARCHITECTURE C2).

Why one module and one code path: training, batch scoring and the live service all turn
raw fields into model inputs with `build_application_features` + `apply_schema`. If the
service had its own copy, the two would drift apart (train/serve skew, R1-08).

Model dtypes are deliberately simple: every feature is either float32 or a pandas
category with a fixed category list. float32 is what XGBoost uses internally, and NaN fits
in it, so an int flag with a missing value at serving time cannot break a cast.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from verireason.artifacts import write_manifest
from verireason.config import load_config
from verireason.data.load import load_table, peak_rss_mb

logger = logging.getLogger(__name__)

# The 14 history aggregates (ARCHITECTURE §4.2, DEC-02 = A), in output column order.
BUREAU_COLUMNS = [
    "BUREAU_COUNT",
    "BUREAU_ACTIVE_COUNT",
    "BUREAU_RECENT_COUNT",
    "BUREAU_MAX_OVERDUE_DAYS",
    "BUREAU_OVERDUE_SUM",
    "BUREAU_DEBT_CREDIT_RATIO",
]
PREVIOUS_COLUMNS = ["PREV_COUNT", "PREV_REFUSED_COUNT", "PREV_REFUSED_SHARE", "PREV_RECENT_COUNT"]
INSTALLMENT_COLUMNS = [
    "INST_COUNT",
    "INST_LATE_SHARE",
    "INST_MAX_DAYS_LATE",
    "INST_UNDERPAID_SHARE",
]
AGGREGATE_COLUMNS = BUREAU_COLUMNS + PREVIOUS_COLUMNS + INSTALLMENT_COLUMNS
# The installment columns the §4.2 aggregates read (v1.1, CR-01). SK_ID_PREV and
# NUM_INSTALMENT_NUMBER are needed to group payment rows into instalments.
INSTALLMENT_INPUTS = [
    "SK_ID_CURR",
    "SK_ID_PREV",
    "NUM_INSTALMENT_NUMBER",
    "DAYS_INSTALMENT",
    "DAYS_ENTRY_PAYMENT",
    "AMT_INSTALMENT",
    "AMT_PAYMENT",
]
# One scheduled instalment = the payment rows sharing this key (ARCHITECTURE §4.2, CR-01).
# DAYS_INSTALMENT is in the key so that each instalment has exactly one due day.
INSTALMENT_KEY = ["SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT"]


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """numerator / denominator, with NaN (never inf) where the denominator is 0 or missing.

    inf would be a valid float to XGBoost and would silently land in the top bin.
    """
    return (numerator / denominator.where(denominator != 0)).astype(np.float32)


def build_application_features(app: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Application rows -> feature frame indexed by SK_ID_CURR (DATA_PLAN §3.1).

    - drops the protected columns (DEC-04 = A), the process-timing columns and TARGET;
    - DAYS_EMPLOYED == 365243 is a placeholder, not a duration: NaN + DAYS_EMPLOYED_ANOM;
    - adds 4 affordability ratios (none uses DAYS_BIRTH, which would bring age back);
    - text -> category, everything else -> float32.
    Protected columns are dropped here too, not only in load.py, because the service
    passes raw applicant fields that may include them.
    """
    fcfg = cfg["features"]
    remove = [*fcfg["protected"], *fcfg["drop"], "TARGET"]
    feats = app.drop(columns=[c for c in remove if c in app.columns]).set_index("SK_ID_CURR")

    anomaly = feats["DAYS_EMPLOYED"] == fcfg["days_employed_anomaly"]
    feats["DAYS_EMPLOYED"] = feats["DAYS_EMPLOYED"].mask(anomaly)
    feats["DAYS_EMPLOYED_ANOM"] = anomaly

    feats["CREDIT_INCOME"] = safe_divide(feats["AMT_CREDIT"], feats["AMT_INCOME_TOTAL"])
    feats["ANNUITY_INCOME"] = safe_divide(feats["AMT_ANNUITY"], feats["AMT_INCOME_TOTAL"])
    feats["CREDIT_GOODS"] = safe_divide(feats["AMT_CREDIT"], feats["AMT_GOODS_PRICE"])
    feats["CREDIT_TERM"] = safe_divide(feats["AMT_ANNUITY"], feats["AMT_CREDIT"])

    for col in feats.columns:
        if isinstance(feats[col].dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_numeric_dtype(feats[col]):
            feats[col] = feats[col].astype(np.float32)  # bool flag -> 0.0 / 1.0
        else:
            feats[col] = feats[col].astype("category")  # text from a raw caller
    return feats


def check_no_protected(columns: pd.Index, cfg: dict[str, Any]) -> None:
    """Raise if a protected column is about to be written as model data (ARCHITECTURE C2).

    Called on the final outputs (after the joins), not inside build_application_features,
    where the columns were just dropped and the check could never fire (review R1-04).
    """
    leaked = set(cfg["features"]["protected"]) & set(columns)
    if leaked:
        raise AssertionError(f"protected columns in model data: {sorted(leaked)}")


def make_schema(feats: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Record each feature's name, dtype and (for categories) the training category list.

    The category list is what makes a code mean the same label at training and serving
    time; apply_schema re-imposes it on every new frame.
    """
    features = []
    for col in feats.columns:
        if isinstance(feats[col].dtype, pd.CategoricalDtype):
            categories = [str(c) for c in feats[col].cat.categories]
            features.append({"name": col, "dtype": "category", "categories": categories})
        else:
            features.append({"name": col, "dtype": str(feats[col].dtype)})
    return {"feature_schema_version": cfg["features"]["schema_version"], "features": features}


def apply_schema(df: pd.DataFrame, schema: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cast df to the training columns, order, dtypes and category lists.

    Returns the cast frame and two counts for the audit log:
    - n_nan_features: NaN cells among the schema's *features* in df, including schema
      columns absent from df. This is not a raw-field count: one missing raw field can
      give several NaN features (e.g. AMT_GOODS_PRICE and CREDIT_GOODS), and an applicant
      with no history has NaN aggregates. A raw-field missing count belongs to Step 8,
      where service.required_fields exists (review R1-05);
    - n_unseen_categories: non-missing labels that training never saw. They become NaN
      (XGBoost's missing branch) and are counted separately from the NaN features.
    Columns not in the schema are ignored.
    """
    columns = {}
    n_nan = 0
    n_unseen = 0
    for feature in schema["features"]:
        name = feature["name"]
        if name in df.columns:
            values = df[name]
        else:
            values = pd.Series(np.nan, index=df.index)
        n_nan += int(values.isna().sum())

        if feature["dtype"] == "category":
            categories = feature["categories"]
            # object first: rebuilding from the labels (not the codes) keeps each label's
            # meaning even when the input's category order differs from training.
            labels = values.astype(object)
            known = labels.isin(categories)
            n_unseen += int((labels.notna() & ~known).sum())
            columns[name] = pd.Categorical(labels.where(known), categories=categories)
        else:
            columns[name] = values.astype(feature["dtype"])

    if n_unseen:
        logger.warning("apply_schema: %d unseen category labels set to NaN", n_unseen)
    out = pd.DataFrame(columns, index=df.index)
    return out, {"n_nan_features": n_nan, "n_unseen_categories": n_unseen}


# --- History aggregates -------------------------------------------------------------------
# DAYS_* in the side tables count days relative to the current application, so they are
# negative and "recent" means DAYS > -recent_days. This reading is community-reported;
# Task 1.2's EDA run records the official descriptions and observed signs to check it.
# Missing amounts are skipped (pandas sum/max/mean ignore NaN).


def aggregate_bureau(bureau: pd.DataFrame, recent_days: int) -> pd.DataFrame:
    """6 credit-bureau aggregates per SK_ID_CURR (families: existing debt, repayment, ...)."""
    active = bureau["CREDIT_ACTIVE"] == "Active"
    debt = bureau["AMT_CREDIT_SUM_DEBT"]
    credit = bureau["AMT_CREDIT_SUM"]
    # Debt-to-credit is over active credits only (a closed loan's limit is not credit the
    # applicant still owes against), and only over rows where BOTH amounts are known:
    # otherwise a debt with an unknown limit inflates the ratio (review R1-03).
    ratio_rows = active & debt.notna() & credit.notna()
    helper = pd.DataFrame(
        {
            "SK_ID_CURR": bureau["SK_ID_CURR"],
            "active": active,
            "recent": bureau["DAYS_CREDIT"] > -recent_days,
            "overdue_days": bureau["CREDIT_DAY_OVERDUE"],
            "overdue_amount": bureau["AMT_CREDIT_SUM_OVERDUE"],
            "ratio_debt": debt.where(ratio_rows),
            "ratio_credit": credit.where(ratio_rows),
        }
    )
    groups = helper.groupby("SK_ID_CURR")
    out = pd.DataFrame(
        {
            "BUREAU_COUNT": groups.size(),
            "BUREAU_ACTIVE_COUNT": groups["active"].sum(),
            "BUREAU_RECENT_COUNT": groups["recent"].sum(),
            "BUREAU_MAX_OVERDUE_DAYS": groups["overdue_days"].max(),
            # min_count=1: all amounts unknown gives NaN ("unknown"), not 0 ("none overdue").
            "BUREAU_OVERDUE_SUM": groups["overdue_amount"].sum(min_count=1),
            "BUREAU_DEBT_CREDIT_RATIO": safe_divide(
                groups["ratio_debt"].sum(), groups["ratio_credit"].sum()
            ),
        }
    )
    return out.astype(np.float32)


def aggregate_previous(prev: pd.DataFrame, recent_days: int) -> pd.DataFrame:
    """4 previous-application aggregates per SK_ID_CURR (prior refusals, recent applications)."""
    helper = pd.DataFrame(
        {
            "SK_ID_CURR": prev["SK_ID_CURR"],
            "refused": prev["NAME_CONTRACT_STATUS"] == "Refused",
            "recent": prev["DAYS_DECISION"] > -recent_days,
        }
    )
    groups = helper.groupby("SK_ID_CURR")
    count = groups.size()
    refused = groups["refused"].sum()
    out = pd.DataFrame(
        {
            "PREV_COUNT": count,
            "PREV_REFUSED_COUNT": refused,
            "PREV_REFUSED_SHARE": refused / count,  # count >= 1 for every group
            "PREV_RECENT_COUNT": groups["recent"].sum(),
        }
    )
    return out.astype(np.float32)


def instalment_level(inst: pd.DataFrame, rel_tol: float, abs_tol: float) -> pd.DataFrame:
    """Payment rows -> one row per scheduled instalment (ARCHITECTURE §4.2 rules 2-6).

    Why: installments_payments has one row per *payment*. An instalment paid in two parts
    (300 + 200 against 500 due) gave two "underpaid" rows under the v1.0 per-row rule, so
    99.75% of underpaid flags were false (CR-01). Each instalment is judged once here.
    - due = max AMT_INSTALMENT, paid = sum AMT_PAYMENT, n_paid = known payment amounts,
      last_entry = max DAYS_ENTRY_PAYMENT (pandas skips NaN in all four);
    - underpaid: paid < due - max(due * rel_tol, abs_tol). rel_tol absorbs float32 rounding
      when split parts are added back (R2-01); abs_tol says a shortfall of 1 currency unit
      or less is rounding, not underpayment (R1-06). NaN if no payment amount or no due
      amount is known: no payment is "unknown", not "underpaid" (Vishnu, CR-01 R1-01);
    - late: last_entry > due day, so the last part decides. NaN if either day is unknown;
    - days_late: max(last_entry - due day, 0), NaN under the same conditions.
    The result keeps INSTALMENT_KEY as its index, so eda can attach its diagnostics by key.
    SK_ID_CURR is carried with first(): no instalment is shared by applicants (EDA run).
    dropna=False is a guard: a NaN key value still forms an instalment instead of vanishing.
    """
    grouped = inst.groupby(INSTALMENT_KEY, sort=False, dropna=False)
    per = grouped.agg(
        SK_ID_CURR=("SK_ID_CURR", "first"),
        due=("AMT_INSTALMENT", "max"),
        paid=("AMT_PAYMENT", "sum"),
        n_paid=("AMT_PAYMENT", "count"),
        last_entry=("DAYS_ENTRY_PAYMENT", "max"),
    )
    del grouped

    amount_known = (per["n_paid"] > 0) & per["due"].notna()
    allowed_shortfall = np.maximum(per["due"] * rel_tol, abs_tol)
    underpaid = per["paid"] < per["due"] - allowed_shortfall
    per["underpaid"] = underpaid.astype(np.float32).where(amount_known)

    due_day = pd.Series(per.index.get_level_values("DAYS_INSTALMENT"), index=per.index)
    days_after_due = per["last_entry"] - due_day
    day_known = days_after_due.notna()  # NaN if the payment day or the due day is unknown
    per["late"] = (days_after_due > 0).astype(np.float32).where(day_known)
    per["days_late"] = days_after_due.clip(lower=0)  # paying early is not negative lateness
    return per


def aggregate_installments(inst: pd.DataFrame, rel_tol: float, abs_tol: float) -> pd.DataFrame:
    """4 instalment-repayment aggregates per SK_ID_CURR (repayment history, rule 7).

    All four use one unit, the instalment, so both shares have one denominator: "the share
    of your instalments that were late or short". An instalment with no known payment
    counts in INST_COUNT but is left out of the shares (NaN skipped by mean).
    """
    per = instalment_level(inst, rel_tol, abs_tol)
    groups = per.groupby("SK_ID_CURR")
    out = pd.DataFrame(
        {
            "INST_COUNT": groups.size(),
            "INST_LATE_SHARE": groups["late"].mean(),
            "INST_MAX_DAYS_LATE": groups["days_late"].max(),
            "INST_UNDERPAID_SHARE": groups["underpaid"].mean(),
        }
    )
    return out.astype(np.float32)


def processed_dir(cfg: dict[str, Any]) -> Path:
    """data/processed under the configured data dir (Drive on Colab)."""
    return Path(cfg["paths"]["data_dir"]) / "processed"


def build_feature_table(cfg: dict[str, Any]) -> pd.DataFrame:
    """Build and write features.parquet + feature_schema.json from the interim tables.

    Output columns: SK_ID_CURR, TARGET, then the features. One row per application row:
    the aggregates are left-joined, so side-table applicants without an application row
    are dropped and applicants without history keep their row. Missing history gives
    COUNT = 0 ("no history") and NaN for the other aggregates (DATA_PLAN §3.2).
    Side tables are loaded and aggregated one at a time, so only one is in RAM.
    """
    recent_days = cfg["features"]["recent_days"]
    app = load_table("application", None, cfg)
    target = app.set_index("SK_ID_CURR")["TARGET"]
    feats = build_application_features(app, cfg)
    del app

    bureau = aggregate_bureau(load_table("bureau", None, cfg), recent_days)
    previous = aggregate_previous(load_table("previous_application", None, cfg), recent_days)
    installments = aggregate_installments(
        load_table("installments", INSTALLMENT_INPUTS, cfg),
        cfg["features"]["inst_amount_rel_tol"],
        cfg["features"]["inst_amount_abs_tol"],
    )
    print(f"peak RSS after the installments aggregates: {peak_rss_mb():.1f} MiB")

    feats = feats.join([bureau, previous, installments], how="left")
    count_columns = [c for c in AGGREGATE_COLUMNS if c.endswith("_COUNT")]
    feats[count_columns] = feats[count_columns].fillna(0)

    schema = make_schema(feats, cfg)
    feats.insert(0, "TARGET", target)
    table = feats.reset_index()
    check_no_protected(table.columns, cfg)

    out_dir = processed_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "features.parquet", index=False)
    schema_text = json.dumps(schema, indent=2) + "\n"
    (out_dir / "feature_schema.json").write_text(schema_text, encoding="utf-8")
    return table


def make_splits(table: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Stratified 70/15/15 train/valid/test split; writes splits.parquet + test_features.

    Stratified on TARGET so that every split has the same default rate (~8% is a small
    class, and a plain random split could skew the small valid/test sets).
    Two seeded cuts: first test off the whole table, then valid off the rest, sized so
    that the final shares match cfg["split"]. Rows keep the table's order.
    test_features.parquet is what the service mounts for applicant lookup, so TARGET is
    left out of it.
    """
    shares = cfg["split"]
    ids = table["SK_ID_CURR"].to_numpy()
    target = table["TARGET"].to_numpy()
    rest_ids, test_ids, rest_target, _ = train_test_split(
        ids, target, test_size=shares["test"], stratify=target, random_state=cfg["seed"]
    )
    valid_share_of_rest = shares["valid"] / (shares["train"] + shares["valid"])
    _, valid_ids = train_test_split(
        rest_ids,
        test_size=valid_share_of_rest,
        stratify=rest_target,
        random_state=cfg["seed"],
    )

    split = np.full(len(ids), "train", dtype=object)
    split[np.isin(ids, valid_ids)] = "valid"
    split[np.isin(ids, test_ids)] = "test"
    splits = pd.DataFrame({"SK_ID_CURR": ids, "split": split})

    out_dir = processed_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(out_dir / "splits.parquet", index=False)
    test_rows = table.loc[split == "test"].drop(columns="TARGET")
    check_no_protected(test_rows.columns, cfg)
    test_rows.to_parquet(out_dir / "test_features.parquet", index=False)
    return splits


PROCESSED_FILES = [
    "features.parquet",
    "feature_schema.json",
    "splits.parquet",
    "test_features.parquet",
]


def write_processed_manifest(cfg: dict[str, Any], extra: dict[str, Any]) -> Path:
    """Hash all 4 processed files into data/processed/manifest.json (DATA_PLAN §2, R1-06).

    test_features.parquet is what the service mounts (Step 8); its hash here is how a
    stale copy on Drive or in Docker is detected.
    """
    folder = processed_dir(cfg)
    inputs = {name: folder / name for name in PROCESSED_FILES}
    return write_manifest(folder, cfg, inputs, extra)


def main() -> None:
    """Build the feature table and the split; print sizes and per-split default rates.

    The rates are the real-run check of BUILD_PLAN 1.5 (each within 0.5 points of the
    overall rate); they are also written to results/data/split_summary.json.
    """
    parser = argparse.ArgumentParser(description="Interim Parquet -> features + splits.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    table = build_feature_table(cfg)
    splits = make_splits(table, cfg)
    target = table["TARGET"].to_numpy()
    summary: dict[str, Any] = {
        "n_rows": len(table),
        "n_features": table.shape[1] - 2,
        "target_rate": float(target.mean()),
    }
    for name in ["train", "valid", "test"]:
        in_split = (splits["split"] == name).to_numpy()
        summary[name] = {"n": int(in_split.sum()), "target_rate": float(target[in_split].mean())}
    summary["peak_rss_mb"] = round(peak_rss_mb(), 1)
    write_processed_manifest(cfg, {"n_rows": len(table), "n_features": summary["n_features"]})

    out = Path(cfg["paths"]["results_dir"]) / "data" / "split_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
