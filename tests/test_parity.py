"""Train/serve parity on the REAL data (BUILD_PLAN Task 8.3, ARCHITECTURE §8.1, R1-08).

For 100 seeded test applicants: the raw application row (data/interim) plus the 14
aggregates, sent through the service's `application` path as JSON, must give the same
feature vector as the batch features.parquet row: every value exactly equal (NaN = NaN),
the same dtypes, and the same PD from the reference model.
Marked `data`: needs the local Kaggle-derived files, so CI skips it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verireason.config import load_config
from verireason.data.features import AGGREGATE_COLUMNS, apply_schema, processed_dir
from verireason.data.load import load_table
from verireason.model.train import predict_pd
from verireason.reasons.engine import load_bundle
from verireason.service.api import check_required_fields, features_from_application

pytestmark = pytest.mark.data
REPO_ROOT = Path(__file__).resolve().parents[1]
N_APPLICANTS = 100
SEED = 8  # which test applicants; any fixed value


@pytest.fixture(scope="module")
def real():
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    for key in ("data_dir", "artifact_dir", "results_dir"):
        cfg["paths"][key] = str(REPO_ROOT / cfg["paths"][key])
    folder = processed_dir(cfg)
    if not (folder / "features.parquet").exists():
        pytest.skip("real processed data not present")
    schema = json.loads((folder / "feature_schema.json").read_text(encoding="utf-8"))
    splits = pd.read_parquet(folder / "splits.parquet")
    test_ids = splits.loc[splits["split"] == "test", "SK_ID_CURR"].to_numpy()
    ids = np.random.default_rng(SEED).choice(test_ids, N_APPLICANTS, replace=False)
    feats = pd.read_parquet(folder / "features.parquet").set_index("SK_ID_CURR").loc[ids]
    raw = load_table("application", None, cfg).set_index("SK_ID_CURR").loc[ids]
    return cfg, schema, feats, raw


def to_json_value(value):
    """What a caller would send: null for missing, a string for text, else a float."""
    if pd.isna(value):
        return None
    if isinstance(value, str):
        return value
    return float(value)


def test_real_required_fields_match_the_real_schema(real):
    cfg, schema, _, _ = real
    check_required_fields(cfg["service"]["required_fields"], schema, cfg)


def test_service_path_equals_batch_features_for_100_test_applicants(real):
    cfg, schema, feats, raw = real
    bundle = load_bundle(cfg, REPO_ROOT / cfg["verifier"]["taxonomy_path"], gated=False)
    raw_fields = [f for f in cfg["service"]["required_fields"] if f not in AGGREGATE_COLUMNS]
    batch_x, _ = apply_schema(feats.drop(columns="TARGET"), schema)
    for applicant_id in feats.index:
        payload = {name: to_json_value(raw.at[applicant_id, name]) for name in raw_fields}
        for name in AGGREGATE_COLUMNS:
            payload[name] = to_json_value(feats.at[applicant_id, name])
        payload = json.loads(json.dumps(payload))  # the wire format
        x, _, _ = features_from_application(payload, schema, cfg)
        expected = batch_x.loc[[applicant_id]]
        for feature in schema["features"]:
            name = feature["name"]
            got, want = x[name].iloc[0], expected[name].iloc[0]
            if feature["dtype"] == "category":
                assert (pd.isna(got) and pd.isna(want)) or got == want, (applicant_id, name)
            else:
                # Exact, not within 1e-6: one float32 ulp can flip an XGBoost split, and
                # exactness is what proves the shared downcast path (review R1-03).
                same = (np.isnan(got) and np.isnan(want)) or got == want
                assert same, (applicant_id, name, got, want)
            assert x[name].dtype == expected[name].dtype, name
        pd_service = predict_pd(bundle.booster, x)[0]
        pd_batch = predict_pd(bundle.booster, expected)[0]
        assert pd_service == pd_batch, applicant_id
