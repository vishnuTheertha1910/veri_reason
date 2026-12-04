"""Tests for verireason.data.eda (Task 1.2)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from verireason.data.eda import (
    change_request_triggered,
    days_check,
    days_descriptions,
    installment_split_check,
    instalment_level,
    main,
    summarize,
)
from verireason.data.load import TABLES, csv_to_parquet, downcast, load_table


def test_summarize_on_the_mini_application(mini_cfg):
    csv_to_parquet("application", mini_cfg)
    app = load_table("application", None, mini_cfg)
    summary = summarize(app, mini_cfg)

    assert summary["n_rows"] == 4
    assert summary["target_rate"] == 0.5  # TARGET = 1, 0, 0, 1
    assert summary["n_days_employed_anomaly"] == 1  # applicant 100002
    # 3 columns have one missing cell each (1/4); the order among ties is column order.
    assert list(summary["top_missing"].items())[:3] == [
        ("AMT_GOODS_PRICE", 0.25),
        ("EXT_SOURCE_1", 0.25),
        ("OCCUPATION_TYPE", 0.25),
    ]
    assert len(summary["top_missing"]) == min(mini_cfg["eda"]["top_missing"], app.shape[1])
    assert sum(summary["dtype_counts"].values()) == app.shape[1]
    assert summary["dtype_counts"]["category"] == 4


def test_days_check_reports_signs(mini_cfg):
    for name in TABLES:
        csv_to_parquet(name, mini_cfg)
    check = days_check(mini_cfg)

    assert check["bureau.DAYS_CREDIT"] == {"min": -2000.0, "max": -5.0, "share_positive": 0.0}
    assert check["installments.DAYS_ENTRY_PAYMENT"]["max"] == -25.0


# id, prev, instalment no., due day, paid day, due amount, paid amount
SPLIT_ROWS = [
    (1, 10, 1, -100, -100.0, 500.0, 300.0),  # A1 paid 300 + 200 = 500 (last part late):
    (1, 10, 1, -100, -95.0, 500.0, 200.0),  # both rows are FALSE "underpaid" flags
    (1, 10, 2, -70, -75.0, 500.0, 400.0),  # A2 truly underpaid, early
    (2, 20, 1, -50, -40.0, 1000.0, 1000.0),  # B1 late, full
    (2, 20, 2, -20, -25.0, 1000.0, 1000.0),  # B2 and B3 are due the same day: 2 separate
    (2, 20, 3, -20, -25.0, 1000.0, 1000.0),  # instalments, told apart by their number
    (3, 30, 1, -30, -31.0, 300.0, 100.0),  # C1 paid 100 + 100 = 200 < 300:
    (3, 30, 1, -30, -30.0, 300.0, 100.0),  # both rows are TRUE underpaid flags
    # D1: the parts add up exactly in decimal (55409.775 + 72659.042 = 128068.817), but
    # their float32 sum is a few ulps below float32(due): only the tolerance (R2-01)
    # recognises it as paid in full. Both rows are FALSE flags.
    (4, 40, 1, -10, -10.0, 128068.817, 55409.775),
    (4, 40, 1, -10, -10.0, 128068.817, 72659.042),
]


def split_frame() -> pd.DataFrame:
    """SPLIT_ROWS with the interim dtypes (float32 amounts), as the real check sees them."""
    return downcast(pd.DataFrame(SPLIT_ROWS, columns=TABLES["installments"]["usecols"]))


def test_installment_split_check_on_hand_computed_split_payments(mini_cfg):
    """4 applicants, 7 scheduled instalments, 3 of them paid in two rows (R1-02, R2-02)."""
    interim = Path(mini_cfg["paths"]["data_dir"]) / "interim"
    interim.mkdir(parents=True)
    split_frame().to_parquet(interim / "installments.parquet")

    check = installment_split_check(mini_cfg)

    assert check["n_rows"] == 10
    assert check["n_instalments"] == 7  # A1 A2 B1 B2 B3 C1 D1: B2 and B3 stay separate
    assert check["n_instalments_with_several_applicants"] == 0
    assert check["share_instalments_multi_row"] == pytest.approx(3 / 7)
    assert check["n_underpaid_rows"] == 7  # A: 300, 200, 400; C: 100, 100; D: both parts
    assert check["share_false_underpaid_rows"] == pytest.approx(4 / 7)  # A1's 2 + D1's 2
    assert check["n_single_row_flags_within_tolerance"] == 0  # A2's 400 < 500 is real
    # underpaid, row vs instalment: 1: 1 vs 1/2, 2: 0 vs 0, 3: 1 vs 1, 4: 1 vs 0.
    # Ranks [3, 1, 3, 3] vs [3, 1.5, 4, 1.5] -> rho = 2 / sqrt(13.5).
    assert check["underpaid_share"]["spearman"] == pytest.approx(2 / np.sqrt(13.5))
    assert check["underpaid_share"]["share_applicants_differ"] == pytest.approx(2 / 4)
    # late, row vs instalment: 1: 1/3 vs 1/2, 2: 1/3 vs 1/3, 3: 0 vs 0, 4: 0 vs 0.
    # Ranks [3.5, 3.5, 1.5, 1.5] vs [4, 3, 1.5, 1.5] -> rho = 4 / sqrt(18).
    assert check["late_share"]["spearman"] == pytest.approx(4 / np.sqrt(18))
    assert check["late_share"]["share_applicants_differ"] == pytest.approx(1 / 4)
    assert check["change_request_triggered"] is True  # 4/7 false flags > 10%
    assert check["rule"]["source"] == "D-004 (confirmed by Vishnu)"
    assert check["peak_rss_mb_so_far"] > 0


def test_instalment_level_shares_per_applicant(mini_cfg):
    """The per-instalment side, asserted directly (R2-02: catches max -> min for 'late')."""
    per = instalment_level(split_frame(), mini_cfg["eda"]["split_check"]["amount_rel_tol"])
    shares = per.groupby("SK_ID_CURR")[["underpaid", "late"]].mean()
    assert shares["underpaid"].tolist() == [0.5, 0.0, 1.0, 0.0]
    # A1's last part (day -95) is after its due day (-100), so A1 is late: 1 = 1/2.
    assert shares["late"].tolist() == pytest.approx([0.5, 1 / 3, 0.0, 0.0])


def test_fully_paid_float32_split_is_not_underpaid(mini_cfg):
    """R2-01: the float32 parts of D1 sum below due, but D1 is paid in full."""
    d1 = split_frame().tail(2)
    assert d1["AMT_PAYMENT"].sum() < d1["AMT_INSTALMENT"].iloc[0]  # the float32 shortfall

    per = instalment_level(d1, mini_cfg["eda"]["split_check"]["amount_rel_tol"])
    assert per["paid_in_full"].tolist() == [True]
    assert per["underpaid"].tolist() == [0.0]
    exact = instalment_level(d1, 0.0)  # without the tolerance the case would be misjudged
    assert exact["underpaid"].tolist() == [1.0]


def test_change_request_rule_is_either_condition(mini_cfg):
    """D-004: one condition alone triggers it (R2-02: catches `or` -> `and`)."""
    scfg = mini_cfg["eda"]["split_check"]
    assert change_request_triggered(0.05, [0.95, 0.85], scfg) is True  # only rho too low
    assert change_request_triggered(0.20, [0.95, 0.95], scfg) is True  # only too many false
    assert change_request_triggered(0.05, [0.95, 0.95], scfg) is False
    assert change_request_triggered(0.10, [0.90, 0.90], scfg) is False  # bounds are strict


def test_days_descriptions_reads_the_official_text(mini_cfg):
    raw = mini_cfg["paths"]["data_dir"] + "/raw/HomeCredit_columns_description.csv"
    with open(raw, "w", encoding="latin-1") as f:
        f.write(",Table,Row,Description,Special\n")
        f.write('1,bureau.csv,DAYS_CREDIT,"How many days before current application",time only\n')
        f.write("2,bureau.csv,AMT_ANNUITY,Annuity,\n")
    assert days_descriptions(mini_cfg) == {
        "bureau.csv:DAYS_CREDIT": "How many days before current application"
    }


def test_main_writes_summary_json(mini_cfg, tmp_path, monkeypatch):
    for name in TABLES:
        csv_to_parquet(name, mini_cfg)
    # YAML, not JSON: json.dumps writes 1e-06, which YAML 1.1 reads back as a string.
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["eda", "--config", str(config_path)])
    main()

    out = tmp_path / "results" / "eda" / "summary.json"
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["target_rate"] == 0.5
    assert summary["days_descriptions"] == {}  # no description CSV in the fixture
    check = json.loads((out.parent / "installment_split_check.json").read_text(encoding="utf-8"))
    assert check["share_instalments_multi_row"] == 0.0  # the main fixture has no split rows
