"""Synthetic feature tables for the model tests (train, policy).

The real data is not available in tests (DATA_PLAN §1.3: never committed), so the model
code is exercised on a small table with the same layout as features.parquet and a
learnable signal.
"""

import json

import numpy as np
import pandas as pd
import yaml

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


def mini_taxonomy_dict() -> dict:
    """A 5-family taxonomy for the synthetic tables (Step 3 tests).

    The real taxonomy maps real Home Credit columns; the synthetic tables have F1, F2 and
    REGION. Layout, in family_index order: fam_a (sayable: F1, F2), fam_b (sayable: F3,
    absent from the synthetic table, so its column is always 0), score (opaque, no
    feature in the table), other (opaque: REGION), plus a protected family (left out of
    family_index). Two opaque families let the tests tell "top-1 opaque" from
    "top-1 other" apart.
    """
    return {
        "version": "tax-test",
        "coarse_groups": [
            {"id": "grp_one", "label_en": "the first group", "aliases": ["group one"]}
        ],
        "generic": {"label_en": "the overall assessment", "aliases": ["overall assessment"]},
        "dropped_columns": ["SK_ID_CURR", "TARGET"],
        "families": [
            {
                "id": "fam_a",
                "label_en": "the first factor",
                "coarse_group": "grp_one",
                "features": ["F1", "F2"],
                "sayable": True,
                "protected": False,
                "allowed_tips": ["Tip for the first factor."],
                "aliases": ["alpha"],
            },
            {
                "id": "fam_b",
                "label_en": "the second factor",
                "coarse_group": "grp_one",
                "features": ["F3"],
                "sayable": True,
                "protected": False,
                "allowed_tips": [],
                "aliases": ["beta"],
            },
            {
                "id": "score",
                "label_en": "an external score",
                "coarse_group": None,
                "features": ["EXT"],
                "sayable": False,
                "protected": False,
                "allowed_tips": [],
                "aliases": ["external score"],
            },
            {
                "id": "other",
                "label_en": "other information",
                "coarse_group": None,
                "features": ["REGION"],
                "sayable": False,
                "protected": False,
                "allowed_tips": [],
                "aliases": ["miscellaneous"],
            },
            {
                "id": "personal",
                "label_en": "personal characteristics",
                "coarse_group": None,
                "features": ["GENDER"],
                "sayable": False,
                "protected": True,
                "allowed_tips": [],
                "aliases": [],
            },
        ],
    }


def write_mini_taxonomy(path) -> None:
    """Write mini_taxonomy_dict() as YAML, for code that takes a taxonomy file path."""
    path.write_text(yaml.safe_dump(mini_taxonomy_dict()), encoding="utf-8")
