"""Tests for verireason.data.load (Task 1.1): typed Parquet and the protected split."""

import pandas as pd
import pytest
from fixtures.mini_side_tables import BUREAU

from verireason.data.load import TABLES, csv_to_parquet, downcast, load_table, peak_rss_mb

PROTECTED = ["CODE_GENDER", "DAYS_BIRTH", "NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS"]


def test_application_round_trip_with_expected_dtypes(mini_cfg):
    csv_to_parquet("application", mini_cfg)
    app = load_table("application", None, mini_cfg)

    expected_dtypes = {
        "SK_ID_CURR": "int32",  # ID
        "TARGET": "int8",  # 0/1
        "FLAG_MOBIL": "int8",  # 0/1 flag
        "DAYS_EMPLOYED": "int32",  # day count
        "HOUR_APPR_PROCESS_START": "int32",  # values above 1, so not a flag
        "AMT_INCOME_TOTAL": "float32",
        "EXT_SOURCE_1": "float32",
        "DEF_30_CNT_SOCIAL_CIRCLE": "float32",  # an empty cell makes it float
        "NAME_CONTRACT_TYPE": "category",
        "OCCUPATION_TYPE": "category",
    }
    for col, dtype in expected_dtypes.items():
        assert str(app[col].dtype) == dtype, col

    raw = pd.read_csv(mini_cfg["paths"]["data_dir"] + "/raw/application_train.csv")
    expected = raw.drop(columns=PROTECTED)
    assert list(app.columns) == list(expected.columns)
    # float32 storage keeps values to ~7 significant digits; categories keep the labels.
    pd.testing.assert_frame_equal(
        app.astype({c: "object" for c in app.select_dtypes("category").columns}),
        expected.astype({c: "object" for c in expected.select_dtypes(["object", "string"])}),
        check_dtype=False,
        rtol=1e-6,
    )
    assert app["OCCUPATION_TYPE"].isna().sum() == 1  # the empty cell is missing, not ""


def test_protected_columns_move_to_their_own_file(mini_cfg):
    csv_to_parquet("application", mini_cfg)
    app = load_table("application", None, mini_cfg)
    protected = load_table("protected", None, mini_cfg)

    assert not set(PROTECTED) & set(app.columns)
    assert list(protected.columns) == ["SK_ID_CURR", *PROTECTED]
    assert protected["SK_ID_CURR"].tolist() == app["SK_ID_CURR"].tolist()
    assert protected["CODE_GENDER"].tolist() == ["M", "F", "F", "M"]


def test_side_table_reads_only_the_used_columns(mini_cfg):
    csv_to_parquet("bureau", mini_cfg)
    bureau = load_table("bureau", None, mini_cfg)

    assert list(bureau.columns) == TABLES["bureau"]["usecols"]
    assert "SK_ID_BUREAU" not in bureau.columns
    assert len(bureau) == len(BUREAU)
    assert str(bureau["CREDIT_ACTIVE"].dtype) == "category"


def test_load_table_column_subset(mini_cfg):
    csv_to_parquet("previous_application", mini_cfg)
    prev = load_table("previous_application", ["SK_ID_CURR", "DAYS_DECISION"], mini_cfg)
    assert list(prev.columns) == ["SK_ID_CURR", "DAYS_DECISION"]


def test_downcast_refuses_ints_that_do_not_fit_int32():
    df = pd.DataFrame({"SK_ID_CURR": [1, 2**31]})
    with pytest.raises(ValueError, match="int32"):
        downcast(df)


def test_peak_rss_is_positive():
    assert peak_rss_mb() > 0
