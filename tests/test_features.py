"""Tests for build_application_features and apply_schema (Task 1.3)."""

import numpy as np
import pandas as pd
import pytest

from verireason.data.features import apply_schema, build_application_features, make_schema
from verireason.data.load import csv_to_parquet, load_table

PROTECTED = ["CODE_GENDER", "DAYS_BIRTH", "NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS"]


@pytest.fixture
def app(mini_cfg) -> pd.DataFrame:
    csv_to_parquet("application", mini_cfg)
    return load_table("application", None, mini_cfg)


@pytest.fixture
def raw_app(mini_cfg) -> pd.DataFrame:
    """The CSV as a caller might send it: protected columns included, text as str."""
    return pd.read_csv(mini_cfg["paths"]["data_dir"] + "/raw/application_train.csv")


def test_no_protected_id_label_or_process_column(raw_app, mini_cfg):
    feats = build_application_features(raw_app, mini_cfg)
    banned = set(PROTECTED) | set(mini_cfg["features"]["drop"]) | {"SK_ID_CURR", "TARGET"}
    assert not banned & set(feats.columns)
    assert feats.index.name == "SK_ID_CURR"
    assert feats.index.tolist() == [100001, 100002, 100003, 100004]


def test_days_employed_anomaly_becomes_nan_with_flag(app, mini_cfg):
    feats = build_application_features(app, mini_cfg)
    assert np.isnan(feats.loc[100002, "DAYS_EMPLOYED"])
    assert feats.loc[100002, "DAYS_EMPLOYED_ANOM"] == 1
    assert feats.loc[100001, "DAYS_EMPLOYED"] == -1500
    assert feats["DAYS_EMPLOYED_ANOM"].tolist() == [0, 1, 0, 0]


def test_ratios_and_division_by_zero_gives_nan_not_inf(app, mini_cfg):
    feats = build_application_features(app, mini_cfg)
    row = feats.loc[100001]
    assert row["CREDIT_INCOME"] == pytest.approx(400000 / 200000)
    assert row["ANNUITY_INCOME"] == pytest.approx(20000 / 200000)
    assert row["CREDIT_GOODS"] == pytest.approx(400000 / 350000)
    assert row["CREDIT_TERM"] == pytest.approx(20000 / 400000)

    assert np.isnan(feats.loc[100003, "CREDIT_INCOME"])  # 300000 / 0
    assert np.isnan(feats.loc[100003, "ANNUITY_INCOME"])  # 15000 / 0
    assert np.isnan(feats.loc[100004, "CREDIT_TERM"])  # 0 / 0
    assert np.isnan(feats.loc[100004, "CREDIT_GOODS"])  # 0 / 0
    assert np.isnan(feats.loc[100002, "CREDIT_GOODS"])  # goods price missing

    numeric = feats.select_dtypes("number")
    assert not np.isinf(numeric.to_numpy()).any()


def test_dtypes_are_category_or_float32(raw_app, mini_cfg):
    feats = build_application_features(raw_app, mini_cfg)
    for col in ["NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "OCCUPATION_TYPE"]:
        assert isinstance(feats[col].dtype, pd.CategoricalDtype), col
    others = feats.drop(columns=feats.select_dtypes("category").columns)
    assert set(others.dtypes.astype(str)) == {"float32"}


def test_apply_schema_maps_unseen_category_to_nan_and_counts(app, mini_cfg):
    schema = make_schema(build_application_features(app, mini_cfg), mini_cfg)

    new = app.head(2).copy()
    new["OCCUPATION_TYPE"] = ["Astronaut", "Laborers"]  # Astronaut was never seen
    new["EXT_SOURCE_1"] = [np.nan, 0.4]  # one NaN feature
    new = new.drop(columns=["FLAG_MOBIL"])  # an absent feature: 2 more NaN cells
    out, stats = apply_schema(build_application_features(new, mini_cfg), schema)

    assert stats["n_unseen_categories"] == 1
    assert pd.isna(out.loc[100001, "OCCUPATION_TYPE"])
    assert out.loc[100002, "OCCUPATION_TYPE"] == "Laborers"
    # NaN features: EXT_SOURCE_1 (1) + FLAG_MOBIL (2) + for 100002 AMT_GOODS_PRICE,
    # CREDIT_GOODS and the anomalous DAYS_EMPLOYED (3). This counts features, not raw
    # fields (review R1-05); the unseen category is counted separately.
    assert stats["n_nan_features"] == 6


def test_apply_schema_restores_training_dtypes_and_order(app, mini_cfg):
    feats = build_application_features(app, mini_cfg)
    schema = make_schema(feats, mini_cfg)

    shuffled = feats[feats.columns[::-1]].copy()
    shuffled["EXTRA_COLUMN"] = 1.0  # ignored: not in the schema
    # The same labels in a different category order must keep their meaning.
    shuffled["NAME_CONTRACT_TYPE"] = shuffled["NAME_CONTRACT_TYPE"].cat.reorder_categories(
        ["Revolving loans", "Cash loans"]
    )
    out, stats = apply_schema(shuffled, schema)

    assert list(out.columns) == [f["name"] for f in schema["features"]]
    assert out["NAME_CONTRACT_TYPE"].tolist() == feats["NAME_CONTRACT_TYPE"].tolist()
    assert list(out["NAME_CONTRACT_TYPE"].cat.categories) == ["Cash loans", "Revolving loans"]
    pd.testing.assert_frame_equal(out, feats)
    assert stats["n_unseen_categories"] == 0
    assert schema["feature_schema_version"] == mini_cfg["features"]["schema_version"]
