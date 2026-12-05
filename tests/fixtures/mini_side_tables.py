"""Mini side tables for 3 applicants with history, plus hand-computed aggregates.

Applicants 100001-100003 have history; 100004 is in mini_application.csv but has no rows
in any side table, so its COUNT aggregates must be 0 and every other aggregate NaN.
Applicant 100099 has a bureau row but is NOT in the application table: it must not add
a row to the feature table.

Every expected value below is worked out by hand from the rows above it, with
recent_days = 365 (configs/default.yaml).
"""

import math
from pathlib import Path

import pandas as pd

NAN = math.nan

# SK_ID_BUREAU is not in the usecols list, so loading must drop it.
BUREAU = pd.DataFrame(
    [
        # id, bureau id, CREDIT_ACTIVE, DAYS_CREDIT, OVERDUE_DAYS, SUM, DEBT, SUM_OVERDUE
        (100001, 1, "Active", -100, 0, 1000.0, 400.0, 0.0),
        (100001, 2, "Closed", -800, 0, 2000.0, 0.0, 0.0),
        (100001, 3, "Active", -364, 10, 3000.0, 1100.0, 50.0),
        (100002, 4, "Closed", -365, 30, 500.0, NAN, NAN),  # -365 is not > -365
        (100003, 5, "Active", -2000, 0, 1000.0, 1000.0, NAN),
        (100003, 6, "Active", -10, 5, NAN, 200.0, 20.0),
        (100099, 7, "Active", -5, 0, 100.0, 0.0, 0.0),  # not an application row
    ],
    columns=[
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "CREDIT_ACTIVE",
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_OVERDUE",
    ],
)

PREVIOUS = pd.DataFrame(
    [
        # id, prev id, NAME_CONTRACT_STATUS, DAYS_DECISION
        (100001, 11, "Approved", -50),
        (100001, 12, "Refused", -400),
        (100001, 13, "Refused", -200),
        (100001, 14, "Canceled", -10),
        (100002, 15, "Approved", -1000),
        (100003, 16, "Refused", -364),
    ],
    columns=["SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_STATUS", "DAYS_DECISION"],
)

INSTALLMENTS = pd.DataFrame(
    [
        # id, prev id, instalment no., DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT,
        # AMT_PAYMENT. One row per payment: instalment (15, 2) is paid in two rows (CR-01).
        (100001, 11, 1, -100, -105.0, 500.0, 500.0),  # 5 days early, paid in full
        (100001, 11, 2, -70, -60.0, 500.0, 400.0),  # 10 days late, short by 100
        (100001, 11, 3, -40, -40.0, 500.0, 500.0),  # on the day
        (100001, 11, 4, -10, NAN, 500.0, NAN),  # no payment recorded: left out of the means
        (100002, 15, 1, -200, -150.0, 1000.0, 1000.0),  # 50 days late
        (100002, 15, 2, -170, -175.0, 1000.0, 600.0),  # split: 600 + 400 = 1000, paid in
        (100002, 15, 2, -170, -172.0, 1000.0, 400.0),  # full; last part 2 days early
        (100003, 16, 1, -30, -35.0, 300.0, 300.0),
        (100003, 16, 2, -20, -25.0, 300.0, 200.0),  # early but underpaid
    ],
    columns=[
        "SK_ID_CURR",
        "SK_ID_PREV",
        "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT",
        "AMT_PAYMENT",
    ],
)

EXPECTED = {
    100001: {
        "BUREAU_COUNT": 3,
        "BUREAU_ACTIVE_COUNT": 2,
        "BUREAU_RECENT_COUNT": 2,  # -100 and -364; -800 is older than a year
        "BUREAU_MAX_OVERDUE_DAYS": 10,
        "BUREAU_OVERDUE_SUM": 50.0,
        "BUREAU_DEBT_CREDIT_RATIO": 0.375,  # active only: (400 + 1100) / (1000 + 3000)
        "PREV_COUNT": 4,
        "PREV_REFUSED_COUNT": 2,
        "PREV_REFUSED_SHARE": 0.5,
        "PREV_RECENT_COUNT": 3,  # -50, -200, -10
        "INST_COUNT": 4,  # the no-payment instalment counts here
        "INST_LATE_SHARE": 1 / 3,  # 1 late of 3 instalments with a payment date
        "INST_MAX_DAYS_LATE": 10.0,
        "INST_UNDERPAID_SHARE": 1 / 3,  # 1 underpaid of 3 instalments with a payment amount
    },
    100002: {
        "BUREAU_COUNT": 1,
        "BUREAU_ACTIVE_COUNT": 0,
        "BUREAU_RECENT_COUNT": 0,
        "BUREAU_MAX_OVERDUE_DAYS": 30,
        "BUREAU_OVERDUE_SUM": NAN,  # its only overdue amount is unknown: NaN, not 0
        "BUREAU_DEBT_CREDIT_RATIO": NAN,  # no active credit: 0 / 0
        "PREV_COUNT": 1,
        "PREV_REFUSED_COUNT": 0,
        "PREV_REFUSED_SHARE": 0.0,
        "PREV_RECENT_COUNT": 0,
        # 2 instalments (3 payment rows). The per-row rule would give 3, 1/3, 50 and 2/3:
        # both parts of the split instalment would count as "underpaid".
        "INST_COUNT": 2,
        "INST_LATE_SHARE": 0.5,  # (15, 1) late; (15, 2) last paid on day -172 < -170
        "INST_MAX_DAYS_LATE": 50.0,
        "INST_UNDERPAID_SHARE": 0.0,  # 600 + 400 = 1000 = due
    },
    100003: {
        "BUREAU_COUNT": 2,
        "BUREAU_ACTIVE_COUNT": 2,
        "BUREAU_RECENT_COUNT": 1,
        "BUREAU_MAX_OVERDUE_DAYS": 5,
        "BUREAU_OVERDUE_SUM": 20.0,  # the NaN overdue amount is skipped
        # Only row 5 has both amounts: 1000 / 1000. Row 6 (debt 200, limit unknown) is left
        # out of both sums; mixing it in would give a misleading (1000 + 200) / 1000 = 1.2.
        "BUREAU_DEBT_CREDIT_RATIO": 1.0,
        "PREV_COUNT": 1,
        "PREV_REFUSED_COUNT": 1,
        "PREV_REFUSED_SHARE": 1.0,
        "PREV_RECENT_COUNT": 1,
        "INST_COUNT": 2,
        "INST_LATE_SHARE": 0.0,
        "INST_MAX_DAYS_LATE": 0.0,  # both early: lateness is clipped at 0
        "INST_UNDERPAID_SHARE": 0.5,
    },
    100004: {  # no history anywhere: counts are 0, everything else NaN
        "BUREAU_COUNT": 0,
        "BUREAU_ACTIVE_COUNT": 0,
        "BUREAU_RECENT_COUNT": 0,
        "BUREAU_MAX_OVERDUE_DAYS": NAN,
        "BUREAU_OVERDUE_SUM": NAN,
        "BUREAU_DEBT_CREDIT_RATIO": NAN,
        "PREV_COUNT": 0,
        "PREV_REFUSED_COUNT": 0,
        "PREV_REFUSED_SHARE": NAN,
        "PREV_RECENT_COUNT": 0,
        "INST_COUNT": 0,
        "INST_LATE_SHARE": NAN,
        "INST_MAX_DAYS_LATE": NAN,
        "INST_UNDERPAID_SHARE": NAN,
    },
}

FIXTURE_DIR = Path(__file__).resolve().parent


def write_raw_csvs(raw_dir: Path) -> None:
    """Write the 4 data tables under their real Kaggle file names into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    app_bytes = (FIXTURE_DIR / "mini_application.csv").read_bytes()
    (raw_dir / "application_train.csv").write_bytes(app_bytes)
    BUREAU.to_csv(raw_dir / "bureau.csv", index=False)
    PREVIOUS.to_csv(raw_dir / "previous_application.csv", index=False)
    INSTALLMENTS.to_csv(raw_dir / "installments_payments.csv", index=False)
