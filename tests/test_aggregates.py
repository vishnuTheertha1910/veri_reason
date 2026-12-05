"""Tests for the 14 history aggregates and build_feature_table (Tasks 1.4 and 1.4a, CR-01).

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
    instalment_level,
)
from verireason.data.load import TABLES, csv_to_parquet, downcast, load_table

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


def tolerances(cfg: dict) -> tuple[float, float]:
    """The configured underpaid tolerances (rel_tol, abs_tol), CR-01 rule 4."""
    return cfg["features"]["inst_amount_rel_tol"], cfg["features"]["inst_amount_abs_tol"]


def installment_frame(rows: list[tuple]) -> pd.DataFrame:
    """Installment rows with the interim dtypes (float32 amounts), as the features see them."""
    columns = TABLES["installments"]["usecols"]
    return downcast(pd.DataFrame(rows, columns=columns))


@pytest.mark.parametrize("applicant", WITH_HISTORY)
def test_installment_aggregates(interim, applicant):
    inst = load_table("installments", None, interim)
    agg = aggregate_installments(inst, *tolerances(interim))
    for column in agg.columns:
        assert_matches(agg, applicant, column)
    assert len(agg.columns) == 4


def test_split_payment_counts_once(mini_cfg):
    """CR-01: 300 + 200 against 500 due is ONE instalment, paid in full.

    The v1.0 per-row rule gave INST_COUNT 2 and INST_UNDERPAID_SHARE 1.0 here.
    """
    inst = installment_frame(
        [
            # id, prev, instalment no., due day, paid day, due amount, paid amount
            (1, 10, 1, -100, -110.0, 500.0, 300.0),
            (1, 10, 1, -100, -105.0, 500.0, 200.0),
        ]
    )
    agg = aggregate_installments(inst, *tolerances(mini_cfg))
    assert agg.loc[1, "INST_COUNT"] == 1.0
    assert agg.loc[1, "INST_UNDERPAID_SHARE"] == 0.0
    assert agg.loc[1, "INST_LATE_SHARE"] == 0.0


def test_float32_split_is_not_underpaid():
    """R2-01: the parts add up exactly in decimal (55409.775 + 72659.042 = 128068.817), but
    their float32 sum is a few ulps below float32(due). abs_tol = 0 so that only the
    relative part is tested (the 1-unit floor would otherwise hide it).
    """
    inst = installment_frame(
        [
            (4, 40, 1, -10, -10.0, 128068.817, 55409.775),
            (4, 40, 1, -10, -10.0, 128068.817, 72659.042),
        ]
    )
    assert inst["AMT_PAYMENT"].sum() < inst["AMT_INSTALMENT"].iloc[0]  # the float32 shortfall

    assert instalment_level(inst, 1e-6, 0.0)["underpaid"].tolist() == [0.0]
    # Without any tolerance the fully paid instalment would be misjudged.
    assert instalment_level(inst, 0.0, 0.0)["underpaid"].tolist() == [1.0]


def test_shortfall_within_one_unit_is_not_underpaid(mini_cfg):
    """R1-06: short by 0.5 is rounding (0); short by 1.5 is underpayment (1).

    Short by exactly 1.0 is not underpaid: the rule is "short by MORE than 1 unit", a
    strict `<` (review CR01 R1-01). 500 and 499 are exact in float32.
    """
    inst = installment_frame(
        [
            (1, 10, 1, -100, -100.0, 500.0, 499.5),
            (1, 10, 2, -70, -70.0, 500.0, 498.5),
            (1, 10, 3, -40, -40.0, 500.0, 499.0),
        ]
    )
    per = instalment_level(inst, *tolerances(mini_cfg))
    assert per["underpaid"].tolist() == [0.0, 1.0, 0.0]


def test_unknown_due_day_still_forms_an_instalment(mini_cfg):
    """dropna=False guard (rule 2, review CR01 R1-02): a NaN DAYS_INSTALMENT must not make
    the instalment vanish. It counts, its lateness is unknown, its amounts still judge it."""
    inst = installment_frame(
        [
            (1, 10, 1, -100, -100.0, 500.0, 500.0),
            (1, 10, 2, math.nan, -70.0, 500.0, 400.0),  # due day unknown, short by 100
        ]
    )
    agg = aggregate_installments(inst, *tolerances(mini_cfg))
    assert agg.loc[1, "INST_COUNT"] == 2.0
    assert agg.loc[1, "INST_UNDERPAID_SHARE"] == 0.5  # the NaN-day instalment is underpaid
    assert agg.loc[1, "INST_LATE_SHARE"] == 0.0  # its lateness is NaN, left out of the mean


def test_zero_due_is_not_underpaid(mini_cfg):
    """With 0 due and any known payment, paid >= 0 > 0 - 1, so never underpaid."""
    inst = installment_frame(
        [
            (1, 10, 1, -100, -100.0, 0.0, 0.0),
            (1, 10, 2, -70, -70.0, 0.0, 25.0),
        ]
    )
    per = instalment_level(inst, *tolerances(mini_cfg))
    assert per["underpaid"].tolist() == [0.0, 0.0]


def test_instalment_with_no_payment_is_counted_but_not_in_shares(mini_cfg):
    """R1-01 (Vishnu: option A): no recorded payment is unknown, not underpaid or late."""
    inst = installment_frame(
        [
            (1, 10, 1, -100, -90.0, 500.0, 500.0),  # 10 days late, paid in full
            (1, 10, 2, -70, math.nan, 500.0, math.nan),  # no payment recorded
            (2, 20, 1, -50, math.nan, 800.0, math.nan),  # applicant 2: only no payment
        ]
    )
    agg = aggregate_installments(inst, *tolerances(mini_cfg))
    assert agg.loc[1].tolist() == [2.0, 1.0, 10.0, 0.0]  # COUNT, LATE, MAX_DAYS, UNDERPAID
    assert agg.loc[2, "INST_COUNT"] == 1.0
    shares = ["INST_LATE_SHARE", "INST_MAX_DAYS_LATE", "INST_UNDERPAID_SHARE"]
    assert agg.loc[2, shares].isna().all()


def test_last_part_decides_late(mini_cfg):
    """A part paid on time does not cancel a later part, whatever the row order."""
    rows = [
        (1, 10, 1, -100, -105.0, 500.0, 250.0),  # on time
        (1, 10, 1, -100, -95.0, 500.0, 250.0),  # 5 days late
    ]
    for ordered in [rows, rows[::-1]]:
        per = instalment_level(installment_frame(ordered), *tolerances(mini_cfg))
        assert per["late"].tolist() == [1.0]
        assert per["days_late"].tolist() == [5.0]


def test_max_days_late_equals_per_row_formula(interim):
    """CR-01 §4.1: the due day is constant within an instalment, so the per-instalment
    INST_MAX_DAYS_LATE equals the v1.0 per-row max(entry - due, 0)."""
    inst = load_table("installments", None, interim)
    per_row = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    expected = per_row.groupby(inst["SK_ID_CURR"]).max().astype("float32")
    actual = aggregate_installments(inst, *tolerances(interim))["INST_MAX_DAYS_LATE"]
    pd.testing.assert_series_equal(actual, expected, check_names=False)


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
