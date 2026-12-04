"""Synthetic feature tables for the model tests (train, policy).

The real data is not available in tests (DATA_PLAN §1.3: never committed), so the model
code is exercised on a small table with the same layout as features.parquet and a
learnable signal.
"""

import json

import numpy as np
import pandas as pd

from verireason.data.features import make_schema, make_splits, processed_dir

# Small rounds keep each fit well under a second.
FAST_XGB = {"learning_rate": 0.1, "num_boost_round": 300, "early_stopping_rounds": 20}


def synthetic_table(n: int, seed: int) -> pd.DataFrame:
    """A feature table shaped like features.parquet: SK_ID_CURR, TARGET, 2 floats, 1 category."""
    rng = np.random.default_rng(seed)
    f1 = rng.normal(size=n).astype(np.float32)
    f2 = rng.normal(size=n).astype(np.float32)
    region = rng.choice(["north", "south", "east"], size=n)
    logit = -1.0 + 2.0 * f1 - 1.5 * f2 + 1.0 * (region == "north")
    target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n, dtype=np.int32),
            "TARGET": target,
            "F1": f1,
            "F2": f2,
            "REGION": pd.Categorical(region),
        }
    )


def write_processed(cfg: dict, table: pd.DataFrame) -> None:
    """features.parquet + feature_schema.json + splits.parquet, as Tasks 1.4-1.5 write them."""
    out = processed_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "features.parquet", index=False)
    schema = make_schema(table.drop(columns=["SK_ID_CURR", "TARGET"]), cfg)
    (out / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    make_splits(table, cfg)
