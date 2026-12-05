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
    main,
    summarize,
)
from verireason.data.features import instalment_level
from verireason.data.load import TABLES, csv_to_parquet, downcast, load_table

NAN = float("nan")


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
    (5, 50, 1, -60, NAN, 700.0, NAN),  # E1 no payment recorded: unknown, in no share
    (5, 50, 1, -45, -50.0, 700.0, 700.0),  # E2 same (prev, number) as E1, other due day
    (5, 50, 2, -30, -31.0, 700.0, 700.0),  # E3 due varies (700, then 750); paid
    (5, 50, 2, -30, -30.0, 750.0, 50.0),  # 700 + 50 = 750 = max due: 50 < 750 is FALSE
]
APPLICATION_IDS = [1, 2, 3, 4, 5, 6]  # 6 has no installment rows


def split_frame() -> pd.DataFrame:
    """SPLIT_ROWS with the interim dtypes (float32 amounts), as the real check sees them."""
    return downcast(pd.DataFrame(SPLIT_ROWS, columns=TABLES["installments"]["usecols"]))


def test_installment_split_check_on_hand_computed_split_payments(mini_cfg):
    """5 applicants, 10 instalments, 4 of them paid in two rows (R1-02, R2-02, CR-01)."""
    interim = Path(mini_cfg["paths"]["data_dir"]) / "interim"
    interim.mkdir(parents=True)
    split_frame().to_parquet(interim / "installments.parquet")
    pd.DataFrame({"SK_ID_CURR": APPLICATION_IDS}).to_parquet(interim / "application.parquet")

    check = installment_split_check(mini_cfg)

    assert check["n_rows"] == 14
    assert check["n_instalments"] == 10  # A1 A2 B1 B2 B3 C1 D1 E1 E2 E3
    assert check["n_instalments_with_several_applicants"] == 0
    assert check["share_instalments_multi_row"] == pytest.approx(4 / 10)  # A1 C1 D1 E3
    # A: 300, 200, 400; C: 100, 100; D: both parts; E3: 50 < 750.
    assert check["n_underpaid_rows"] == 8
    assert check["share_false_underpaid_rows"] == pytest.approx(5 / 8)  # A1 2, D1 2, E3 1
    assert check["n_single_row_flags_within_tolerance"] == 0  # A2's 400 < 500 is real
    # underpaid, row vs feature: 1: 1 vs 1/2, 2: 0 vs 0, 3: 1 vs 1, 4: 1 vs 0, 5: 1/3 vs 0.
    # Ranks [4, 1, 4, 4, 2] vs [4, 2, 5, 2, 2] -> rho = 5 / sqrt(8 * 8).
    assert check["underpaid_share"]["n_applicants"] == 5
    assert check["underpaid_share"]["spearman"] == pytest.approx(5 / 8)
    assert check["underpaid_share"]["share_applicants_differ"] == pytest.approx(3 / 5)
    # late, row vs feature: 1: 1/3 vs 1/2, 2: 1/3 vs 1/3, 3, 4, 5: 0 vs 0.
    # Ranks [4.5, 4.5, 2, 2, 2] vs [5, 4, 2, 2, 2] -> rho = 7.5 / sqrt(7.5 * 8).
    assert check["late_share"]["spearman"] == pytest.approx(7.5 / np.sqrt(60))
    assert check["late_share"]["share_applicants_differ"] == pytest.approx(1 / 5)
    # CR-01 §5.1 counts.
    assert check["n_underpaid_instalments"] == 2  # A2 and C1
    assert check["n_application_rows"] == 6
    assert check["n_applicants_underpaid_nonzero"] == 2  # 1 and 3; 6 has no history
    assert check["share_applicants_underpaid_nonzero"] == pytest.approx(2 / 6)
    assert check["n_instalments_due_varies"] == 1  # E3
    assert check["n_prev_number_pairs"] == 9  # E1 and E2 share (50, 1)
    assert check["n_instalments_no_payment"] == 1  # E1
    assert check["n_applicants_no_payment"] == 1
    assert check["change_request_triggered"] is True  # 5/8 false flags > 10%
    assert check["rule"]["source"] == "D-004 (confirmed by Vishnu)"
    assert check["rule"]["inst_amount_abs_tol"] == mini_cfg["features"]["inst_amount_abs_tol"]
    assert check["peak_rss_mb_so_far"] > 0


def test_instalment_level_shares_per_applicant(mini_cfg):
    """The per-instalment side, asserted directly (R2-02: catches max -> min for 'late')."""
    fcfg = mini_cfg["features"]
    per = instalment_level(split_frame(), fcfg["inst_amount_rel_tol"], fcfg["inst_amount_abs_tol"])
    shares = per.groupby("SK_ID_CURR")[["underpaid", "late"]].mean()
    assert shares["underpaid"].tolist() == [0.5, 0.0, 1.0, 0.0, 0.0]  # E1 left out
    # A1's last part (day -95) is after its due day (-100), so A1 is late: 1 = 1/2.
    assert shares["late"].tolist() == pytest.approx([0.5, 1 / 3, 0.0, 0.0, 0.0])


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
    # The main fixture has 8 instalments; one of them, 100002's (15, 2), is paid in 2 rows.
    assert check["share_instalments_multi_row"] == pytest.approx(1 / 8)
    assert check["n_application_rows"] == 4
