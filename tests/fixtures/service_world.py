"""A small synthetic service world for the API tests (Step 8).

The real artefacts are never available in CI, so the tests build what load_services
would load: a raw application table with REAL column names (so the real taxonomy,
verifier and template apply), the training feature code, a tiny XGBoost, its 20%-reject
threshold, and a lookup table of held-out applicants.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from fixtures.synthetic import FAST_XGB

from verireason.artifacts import sha256_file
from verireason.data.features import apply_schema, build_application_features, make_schema
from verireason.data.load import downcast
from verireason.model.policy import decide, fit_threshold
from verireason.model.train import predict_pd, train_xgb
from verireason.reasons.engine import ModelBundle
from verireason.reasons.taxonomy import load_taxonomy
from verireason.service.api import Services
from verireason.service.audit import init_db
from verireason.verifier.rules import load_rule_context
from verireason.writer.template import load_template

# Raw fields the synthetic caller sends: 7 application fields + 2 history aggregates.
RAW_FIELDS = [
    "NAME_CONTRACT_TYPE",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_EMPLOYED",
    "EXT_SOURCE_1",
    "INST_LATE_SHARE",
    "BUREAU_COUNT",
]
N_TRAIN = 2000


def raw_table(n: int, seed: int) -> pd.DataFrame:
    """Raw rows shaped like data/interim/application.parquet plus 2 aggregates."""
    rng = np.random.default_rng(seed)
    income = rng.uniform(5e4, 3e5, n).round(1)
    credit = (income * rng.uniform(0.5, 6.0, n)).round(1)
    ext = rng.uniform(0, 1, n)
    late = rng.uniform(0, 1, n)
    days_employed = rng.integers(-8000, -10, n).astype(float)
    days_employed[rng.random(n) < 0.1] = 365243  # the placeholder value
    goods = credit * 0.9
    goods[rng.random(n) < 0.1] = np.nan  # genuinely missing
    logit = -2.0 + 0.6 * credit / income - 3.0 * ext + 2.0 * late
    table = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100000, 100000 + n),
            "TARGET": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": (credit / 20).round(1),
            "AMT_GOODS_PRICE": goods,
            "DAYS_EMPLOYED": days_employed,
            "EXT_SOURCE_1": np.where(rng.random(n) < 0.2, np.nan, ext),
            "INST_LATE_SHARE": late,
            "BUREAU_COUNT": rng.integers(0, 6, n).astype(float),
        }
    )
    return downcast(table)  # the dtype rules of data/interim (float32, category, ...)


def build_world(verifier_cfg: dict, tmp_dir: Path) -> tuple[Services, pd.DataFrame]:
    """(Services, raw held-out rows). The raw rows let a test send the `application` path."""
    cfg = copy.deepcopy(verifier_cfg)
    cfg["service"]["required_fields"] = list(RAW_FIELDS)
    cfg["service"]["gated"] = False
    table = raw_table(3000, seed=8)
    feats = build_application_features(table, cfg)
    schema = make_schema(feats, cfg)
    x, _ = apply_schema(feats, schema)
    y = table["TARGET"].to_numpy()
    params = {**cfg["xgb"], **FAST_XGB}
    booster = train_xgb(x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:], y[N_TRAIN:], params, seed=42)
    threshold = fit_threshold(predict_pd(booster, x[N_TRAIN:]), cfg["policy"]["reject_share"])
    taxonomy_path = Path(cfg["verifier"]["taxonomy_path"])
    bundle = ModelBundle(
        booster=booster,
        threshold=threshold,
        model_version="ref-v1-test",
        model_sha256="a" * 64,
        feature_schema_version=str(schema["feature_schema_version"]),
        tax=load_taxonomy(taxonomy_path),
        taxonomy_sha256=sha256_file(taxonomy_path),
    )
    lookup = feats.iloc[N_TRAIN:].copy()
    lookup.index = lookup.index.astype(str)
    db_path = tmp_dir / "audit.db"
    init_db(db_path)
    services = Services(
        cfg=cfg,
        bundle=bundle,
        schema=schema,
        lookup=lookup,
        ctx=load_rule_context(cfg),
        template=load_template(cfg["writer"]["template_path"]),
        client=None,
        db_path=db_path,
    )
    raw_held_out = table.iloc[N_TRAIN:].set_index(lookup.index)
    return services, raw_held_out


def ids_by_decision(services: Services) -> tuple[list[str], list[str]]:
    """(rejected ids, approved ids) among the lookup applicants."""
    x, _ = apply_schema(services.lookup, services.schema)
    rejected = decide(predict_pd(services.bundle.booster, x), services.bundle.threshold)
    ids = services.lookup.index.to_numpy()
    return list(ids[rejected]), list(ids[~rejected])


def application_payload(raw_row: pd.Series) -> dict:
    """A raw row as a JSON-ready `application` dict: NaN -> null, numpy -> Python."""
    payload = {}
    for name in RAW_FIELDS:
        value = raw_row[name]
        if pd.isna(value):
            payload[name] = None
        elif isinstance(value, str):
            payload[name] = value
        else:
            payload[name] = float(value)
    return payload
