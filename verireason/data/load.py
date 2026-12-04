"""Convert the raw Kaggle CSVs once into typed Parquet, and load them back (ARCHITECTURE C1).

Why Parquet: the CSVs are parsed once (the slow, RAM-hungry part). Every later step then
loads typed columns in seconds and can read only the columns it needs.
Why downcasting: DATA_PLAN §4 budgets peak RSS at 6 GB on Colab; float32 and int32 halve
the size of float64 and int64 tables.
Why protected.parquet: DEC-04 = A. The 5 protected columns leave the application table
here, at the very first step, so no later model code can read them by accident. Only the
proxy audit (Step 2) reads protected.parquet.

Run:  python -m verireason.data.load --config configs/default.yaml
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from verireason.artifacts import sha256_file
from verireason.config import load_config

# Raw file and the columns read from it (DATA_PLAN §3.2). None = every column.
TABLES: dict[str, dict[str, Any]] = {
    "application": {"csv": "application_train.csv", "usecols": None},
    "bureau": {
        "csv": "bureau.csv",
        "usecols": [
            "SK_ID_CURR",
            "CREDIT_ACTIVE",
            "DAYS_CREDIT",
            "CREDIT_DAY_OVERDUE",
            "AMT_CREDIT_SUM",
            "AMT_CREDIT_SUM_DEBT",
            "AMT_CREDIT_SUM_OVERDUE",
        ],
    },
    "previous_application": {
        "csv": "previous_application.csv",
        "usecols": ["SK_ID_CURR", "NAME_CONTRACT_STATUS", "DAYS_DECISION"],
    },
    "installments": {
        "csv": "installments_payments.csv",
        # SK_ID_PREV and NUM_INSTALMENT_NUMBER are read only for the split-payment
        # diagnostic (eda.installment_split_check, review R1-02); the features do not use them.
        "usecols": [
            "SK_ID_CURR",
            "SK_ID_PREV",
            "NUM_INSTALMENT_NUMBER",
            "DAYS_INSTALMENT",
            "DAYS_ENTRY_PAYMENT",
            "AMT_INSTALMENT",
            "AMT_PAYMENT",
        ],
    },
}
PROTECTED_FILE = "protected"  # data/interim/protected.parquet
INT32 = np.iinfo(np.int32)


def interim_dir(cfg: dict[str, Any]) -> Path:
    """data/interim under the configured data dir (Drive on Colab)."""
    return Path(cfg["paths"]["data_dir"]) / "interim"


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the DATA_PLAN §4.1 dtype rules column by column.

    - float64 -> float32;
    - integers with only 0/1 values (flags, TARGET) -> int8;
    - other integers (IDs, counts, days) -> int32, after checking that they fit;
    - text -> category (XGBoost native categoricals, one SHAP value per column).
    Integer columns with a missing value arrive as float64 from the CSV reader, so they
    become float32, which keeps NaN.
    Columns are replaced in place (no df.copy()): a copy would briefly double the 13.6M-row
    installments table, and the caller owns the freshly read frame anyway.
    """
    for col in df.columns:
        values = df[col]
        if values.dtype == np.float64:
            df[col] = values.astype(np.float32)
        elif pd.api.types.is_integer_dtype(values):
            low, high = values.min(), values.max()
            if low >= 0 and high <= 1:
                df[col] = values.astype(np.int8)
            elif low >= INT32.min and high <= INT32.max:
                df[col] = values.astype(np.int32)
            else:
                raise ValueError(f"{col} has values outside int32 ({low}..{high})")
    # In pandas 3 text columns are "str" dtype; select_dtypes also catches old "object".
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("category")
    return df


def csv_to_parquet(name: str, cfg: dict[str, Any]) -> Path:
    """Read one raw CSV (only the used columns), downcast it and write interim Parquet.

    For the application table the protected columns are written to protected.parquet
    (with SK_ID_CURR to join on) and removed from application.parquet.
    """
    spec = TABLES[name]
    raw_path = Path(cfg["paths"]["data_dir"]) / "raw" / spec["csv"]
    # The pyarrow engine is multi-threaded and much lighter on RAM than the C engine.
    df = pd.read_csv(raw_path, engine="pyarrow", usecols=spec["usecols"])
    df = downcast(df)

    out_dir = interim_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    if name == "application":
        protected = cfg["features"]["protected"]
        protected_path = out_dir / f"{PROTECTED_FILE}.parquet"
        df[["SK_ID_CURR", *protected]].to_parquet(protected_path, index=False)
        df = df.drop(columns=protected)

    out_path = out_dir / f"{name}.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def load_table(name: str, columns: list[str] | None, cfg: dict[str, Any]) -> pd.DataFrame:
    """Load an interim table ("application", "bureau", ..., or "protected").

    `columns` lets a caller read a subset; Parquet then skips the other columns on disk.
    """
    return pd.read_parquet(interim_dir(cfg) / f"{name}.parquet", columns=columns)


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MiB (DATA_PLAN §4 budget: 6 GB).

    Linux (Colab) has the true peak in getrusage, reported in KiB. Windows has no
    `resource` module; psutil's peak working set is the equivalent there. Both imports
    are local: `resource` does not exist on Windows, and psutil is a dev extra.
    """
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def parquet_entry(path: Path) -> dict[str, Any]:
    """Rows, columns, bytes and sha256 of a Parquet file, read from its footer (no reload)."""
    meta = pq.read_metadata(path)
    return {
        "rows": meta.num_rows,
        "parquet_columns": meta.num_columns,
        "parquet_bytes": path.stat().st_size,
        "parquet_sha256": sha256_file(path),
    }


def main() -> None:
    """Convert the 4 data tables one at a time and write results/data/load_summary.json.

    One at a time, with gc in between, so the peak is the largest single table rather than
    the sum. Peak RSS is a running maximum, so each entry is "peak so far".
    """
    import psutil

    parser = argparse.ArgumentParser(description="Raw CSV -> typed interim Parquet.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    summary: dict[str, Any] = {"ram_total_bytes": psutil.virtual_memory().total, "tables": []}
    for name, spec in TABLES.items():
        raw_path = Path(cfg["paths"]["data_dir"]) / "raw" / spec["csv"]
        csv_columns = len(pd.read_csv(raw_path, nrows=0).columns)  # header only
        path = csv_to_parquet(name, cfg)
        gc.collect()
        entry = {"table": name, "csv": spec["csv"], "csv_columns": csv_columns}
        entry.update(parquet_entry(path))
        entry["peak_rss_mb_so_far"] = round(peak_rss_mb(), 1)
        summary["tables"].append(entry)
        print(json.dumps(entry))

    protected_entry = {"table": PROTECTED_FILE}
    protected_entry.update(parquet_entry(interim_dir(cfg) / f"{PROTECTED_FILE}.parquet"))
    summary["tables"].append(protected_entry)

    out = Path(cfg["paths"]["results_dir"]) / "data" / "load_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
