"""Tests for the 14 history aggregates and build_feature_table (Task 1.4).

Expected values are hand-computed in tests/fixtures/mini_side_tables.py.
"""

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from fixtures.mini_side_tables import EXPECTED

from verireason.data.features import (
    AGGREGATE_COLUMNS,
    aggregate_bureau,
    aggregate_installments,
    aggregate_previous,
    build_feature_table,
)
from verireason.data.load import TABLES, csv_to_parquet, load_table

WITH_HISTORY = [100001, 100002, 100003]
RECENT_DAYS = 365  # the window the hand-computed values assume (configs/default.yaml)


def assert_matches(frame: pd.DataFrame, applicant: int, column: str) -> None:
    expected = EXPECTED[applicant][column]
    actual = float(frame.loc[applicant, column])
    if math.isnan(expected):
        assert math.isnan(actual), (applicant, column, actual)
    else:
        assert actual == pytest.approx(expected, rel=1e-6), (applicant, column)


@pytest.fixture
def interim(mini_cfg) -> dict:
    for name in TABLES:
        csv_to_parquet(name, mini_cfg)
    return mini_cfg


def test_there_are_14_aggregates():
    assert len(AGGREGATE_COLUMNS) == 14
    assert set(AGGREGATE_COLUMNS) == set(EXPECTED[100001])


@pytest.mark.parametrize("applicant", WITH_HISTORY)
def test_bureau_aggregates(interim, applicant):
    agg = aggregate_bureau(load_table("bureau", None, interim), RECENT_DAYS)
    for column in agg.columns:
        assert_matches(agg, applicant, column)
    assert len(agg.columns) == 6


@pytest.mark.parametrize("applicant", WITH_HISTORY)
def test_previous_aggregates(interim, applicant):
    agg = aggregate_previous(load_table("previous_application", None, interim), RECENT_DAYS)
    for column in agg.columns:
        assert_matches(agg, applicant, column)
    assert len(agg.columns) == 4


@pytest.mark.parametrize("applicant", WITH_HISTORY)
def test_installment_aggregates(interim, applicant):
    agg = aggregate_installments(load_table("installments", None, interim))
    for column in agg.columns:
        assert_matches(agg, applicant, column)
    assert len(agg.columns) == 4


def test_feature_table_keeps_application_rows_and_fills_counts(interim):
    table = build_feature_table(interim)

    assert len(table) == 4  # one row per application row; 100099 adds none
    assert table["SK_ID_CURR"].tolist() == [100001, 100002, 100003, 100004]
    assert table["TARGET"].tolist() == [1, 0, 0, 1]
    indexed = table.set_index("SK_ID_CURR")
    for applicant in EXPECTED:  # includes 100004: COUNT = 0, the rest NaN
        for column in AGGREGATE_COLUMNS:
            assert_matches(indexed, applicant, column)


def test_protected_column_in_the_final_table_raises(interim, monkeypatch):
    """The guard sits on the written output, after the joins (review R1-04)."""

    def leaky_bureau(bureau, recent_days):
        agg = aggregate_bureau(bureau, recent_days)
        agg["CODE_GENDER"] = 1.0  # e.g. a future aggregate that drags a protected column in
        return agg

    monkeypatch.setattr("verireason.data.features.aggregate_bureau", leaky_bureau)
    with pytest.raises(AssertionError, match="CODE_GENDER"):
        build_feature_table(interim)
    assert not (Path(interim["paths"]["data_dir"]) / "processed" / "features.parquet").exists()


def test_feature_table_files(interim):
    table = build_feature_table(interim)
    processed = Path(interim["paths"]["data_dir"]) / "processed"

    on_disk = pd.read_parquet(processed / "features.parquet")
    pd.testing.assert_frame_equal(on_disk, table)
    schema = json.loads((processed / "feature_schema.json").read_text(encoding="utf-8"))
    names = [f["name"] for f in schema["features"]]
    assert names == list(table.columns[2:])  # everything except SK_ID_CURR and TARGET
    occupation = next(f for f in schema["features"] if f["name"] == "OCCUPATION_TYPE")
    assert occupation["categories"] == ["Core staff", "Laborers"]
