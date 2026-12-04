"""Tests for the proxy audit and recoverability (ARCHITECTURE C7, BUILD_PLAN Tasks 2.2-2.3)."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verireason.config import load_config
from verireason.reasons.audit import (
    correlation_ratio,
    cramers_v,
    proxy_audit,
    proxy_summary_by_family,
    recoverability,
    run_audit,
    stratified_sample,
)
from verireason.reasons.taxonomy import load_taxonomy

REPO_ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = REPO_ROOT / "configs" / "taxonomy.yaml"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(TAXONOMY_PATH)


@pytest.fixture
def cfg():
    return load_config(REPO_ROOT / "configs" / "default.yaml")


def planted_data(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features with planted proxies, and the protected attributes they leak.

    Real column names are used so that the real taxonomy maps them:
    - DAYS_EMPLOYED   = age + noise                 (numeric proxy of DAYS_BIRTH)
    - OCCUPATION_TYPE = gender 90% of the time      (categorical proxy of CODE_GENDER),
      split into 4 labels (2 per gender) so that a third gender class changes the
      table's smaller side from 2 to 3, the case where V deflates (R1-01)
    - NAME_INCOME_TYPE = age band                   (categorical proxy of DAYS_BIRTH)
    - AMT_CREDIT, NAME_CONTRACT_TYPE                (independent noise)
    """
    rng = np.random.default_rng(seed)
    age = rng.uniform(-25000, -7000, size=n)
    gender = rng.choice(["F", "M"], size=n)
    flip = rng.random(n) < 0.1
    occupation = np.where(flip, np.where(gender == "F", "M", "F"), gender)
    age_band = pd.cut(age, bins=[-25001, -19000, -13000, -6999], labels=["old", "mid", "young"])
    features = pd.DataFrame(
        {
            "DAYS_EMPLOYED": (age + rng.normal(0, 1500, size=n)).astype(np.float32),
            "NAME_INCOME_TYPE": pd.Categorical(np.asarray(age_band, dtype=object)),
            "AMT_CREDIT": rng.normal(500000, 100000, size=n).astype(np.float32),
            "NAME_CONTRACT_TYPE": pd.Categorical(rng.choice(["Cash", "Revolving"], size=n)),
        }
    )
    subtype = rng.choice(["1", "2"], size=n)  # drawn last: earlier draws stay as they were
    occupation_label = np.char.add(np.char.add("occ_", occupation), subtype)
    features.insert(1, "OCCUPATION_TYPE", pd.Categorical(occupation_label))
    protected = pd.DataFrame(
        {"DAYS_BIRTH": age.astype(np.int32), "CODE_GENDER": pd.Categorical(gender)}
    )
    return features, protected


def audit_row(audit: pd.DataFrame, feature: str, attr: str) -> pd.Series:
    row = audit[(audit["feature"] == feature) & (audit["protected_attr"] == attr)]
    assert len(row) == 1
    return row.iloc[0]


# --- hand-computed measures on 6 rows -----------------------------------------------------


def test_correlation_ratio_matches_hand_value():
    # group means 1.5, 3.5, 5.5 around 3.5: between SS = 2*4 + 0 + 2*4 = 16,
    # total SS = 6.25 + 2.25 + 0.25 + 0.25 + 2.25 + 6.25 = 17.5, eta = sqrt(16 / 17.5)
    cat = pd.Series(["a", "a", "b", "b", "c", "c"])
    num = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert correlation_ratio(cat, num) == pytest.approx(math.sqrt(16 / 17.5))


def test_correlation_ratio_drops_missing_numbers_and_keeps_missing_category():
    # Row 5 (num NaN) is dropped; eta works on ranks (R1-05), so 1,2,3,4,6 -> ranks 1..5.
    # The NaN category forms its own group {5}: mean rank 3; groups {1,2} {3,4} {5}
    # with means 1.5, 3.5, 5. between = 2*1.5^2 + 2*0.5^2 + 1*2^2 = 4.5 + 0.5 + 4 = 9;
    # total = 4 + 1 + 0 + 1 + 4 = 10; group "c" is empty after the drop.
    cat = pd.Series(["a", "a", "b", "b", "c", None])
    num = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan, 6.0])
    assert correlation_ratio(cat, num) == pytest.approx(math.sqrt(9 / 10))


def test_correlation_ratio_ignores_one_extreme_value():
    """eta on ranks (R1-05): one huge income cannot swamp the total sum of squares."""
    cat = pd.Series(["a", "a", "a", "b", "b", "b"])
    num = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    extreme = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 1e9])
    assert correlation_ratio(cat, extreme) == pytest.approx(correlation_ratio(cat, num))


def test_cramers_v_matches_hand_value():
    # table x:(p=2, q=1), y:(p=0, q=3); expected 1, 2, 1, 2 -> chi2 = 1 + 0.5 + 1 + 0.5 = 3,
    # V = sqrt(chi2 / (n * (min(r, c) - 1))) = sqrt(3 / 6)
    a = pd.Series(["x", "x", "x", "y", "y", "y"])
    b = pd.Series(["p", "p", "q", "q", "q", "q"])
    assert cramers_v(a, b) == pytest.approx(math.sqrt(0.5))


def test_cramers_v_non_square_hand_value():
    """3x2, the shape of every real categorical x gender table (R1-02)."""
    # table x:(p=2, q=0), y:(1, 1), z:(0, 2); every expected count is 1, so
    # chi2 = 1 + 1 + 0 + 0 + 1 + 1 = 4, k = min(3, 2) - 1 = 1, V = sqrt(4 / (6 * 1))
    a = pd.Series(["x", "x", "y", "y", "z", "z"])
    b = pd.Series(["p", "p", "p", "q", "q", "q"])
    assert cramers_v(a, b) == pytest.approx(math.sqrt(4 / 6))


def test_cramers_v_of_identical_columns_is_one():
    a = pd.Series(["x", "y", "z", "x", "y", "z"])
    assert cramers_v(a, a) == pytest.approx(1.0)


# --- proxy audit --------------------------------------------------------------------------


def test_planted_proxies_are_flagged_and_noise_is_not(tax, cfg):
    features, protected = planted_data(n=3000, seed=0)
    audit = proxy_audit(features, protected, tax, cfg)

    assert len(audit) == 5 * 2  # every feature x every protected attribute
    numeric_proxy = audit_row(audit, "DAYS_EMPLOYED", "DAYS_BIRTH")
    assert numeric_proxy["metric"] == "spearman"
    assert numeric_proxy["flagged"]
    categorical_proxy = audit_row(audit, "OCCUPATION_TYPE", "CODE_GENDER")
    assert categorical_proxy["metric"] == "cramers_v"
    assert categorical_proxy["flagged"]
    band_proxy = audit_row(audit, "NAME_INCOME_TYPE", "DAYS_BIRTH")
    assert band_proxy["metric"] == "eta"
    assert band_proxy["flagged"]

    flagged_rows = audit[audit["flagged"]]
    flagged = set(zip(flagged_rows["feature"], flagged_rows["protected_attr"], strict=True))
    assert flagged == {
        ("DAYS_EMPLOYED", "DAYS_BIRTH"),
        ("OCCUPATION_TYPE", "CODE_GENDER"),
        ("NAME_INCOME_TYPE", "DAYS_BIRTH"),
    }
    noise = audit[audit["feature"].isin(["AMT_CREDIT", "NAME_CONTRACT_TYPE"])]
    assert (noise["value"] < 0.1).all()


def test_negative_numeric_proxy_is_flagged(tax, cfg):
    """|rho|, not rho (R1-02): a feature that falls as age rises is just as much a proxy."""
    features, protected = planted_data(n=2000, seed=10)
    rng = np.random.default_rng(10)
    age = protected["DAYS_BIRTH"].to_numpy(dtype=np.float64)
    features["DAYS_EMPLOYED"] = (-age + rng.normal(0, 1500, size=len(age))).astype(np.float32)
    row = audit_row(proxy_audit(features, protected, tax, cfg), "DAYS_EMPLOYED", "DAYS_BIRTH")
    assert row["metric"] == "spearman"
    assert row["value"] > 0.9
    assert row["flagged"]


def test_rare_protected_class_does_not_change_v(tax, cfg):
    """R1-01: one stray "XNA" row must not add a column to the gender tables."""
    features, protected = planted_data(n=3000, seed=0)
    clean = audit_row(proxy_audit(features, protected, tax, cfg), "OCCUPATION_TYPE", "CODE_GENDER")

    gender = protected["CODE_GENDER"].astype(object)
    gender.iloc[0] = "XNA"
    with_rare = protected.assign(CODE_GENDER=pd.Categorical(gender))
    audit = proxy_audit(features, with_rare, tax, cfg)
    row = audit_row(audit, "OCCUPATION_TYPE", "CODE_GENDER")
    assert row["value"] == pytest.approx(clean["value"], abs=0.01)
    assert row["flagged"]
    assert row["dropped_classes"] == "XNA"
    assert (audit.loc[audit["protected_attr"] == "DAYS_BIRTH", "dropped_classes"] == "").all()


def test_metric_follows_the_type_pair_table(tax, cfg):
    features, protected = planted_data(n=500, seed=1)
    audit = proxy_audit(features, protected, tax, cfg)
    assert audit_row(audit, "AMT_CREDIT", "DAYS_BIRTH")["metric"] == "spearman"  # num x num
    assert audit_row(audit, "NAME_CONTRACT_TYPE", "DAYS_BIRTH")["metric"] == "eta"  # cat x num
    assert audit_row(audit, "AMT_CREDIT", "CODE_GENDER")["metric"] == "eta"  # num x cat
    assert audit_row(audit, "NAME_CONTRACT_TYPE", "CODE_GENDER")["metric"] == "cramers_v"


def test_audit_rows_carry_family_and_rank(tax, cfg):
    features, protected = planted_data(n=500, seed=2)
    audit = proxy_audit(features, protected, tax, cfg)
    assert audit_row(audit, "DAYS_EMPLOYED", "DAYS_BIRTH")["family"] == "employment_stability"
    assert audit_row(audit, "AMT_CREDIT", "DAYS_BIRTH")["family"] == "loan_vs_income"
    # rank 1 = strongest association with that protected attribute
    assert audit_row(audit, "DAYS_EMPLOYED", "DAYS_BIRTH")["rank"] == 1
    assert audit_row(audit, "OCCUPATION_TYPE", "CODE_GENDER")["rank"] == 1


def test_flag_threshold_is_inclusive(tax, cfg):
    """value >= assoc_flag is flagged (ARCHITECTURE C7), including the exact boundary."""
    features, protected = planted_data(n=500, seed=3)
    value = audit_row(proxy_audit(features, protected, tax, cfg), "AMT_CREDIT", "DAYS_BIRTH")[
        "value"
    ]
    cfg["audit"]["assoc_flag"] = float(value)
    assert audit_row(proxy_audit(features, protected, tax, cfg), "AMT_CREDIT", "DAYS_BIRTH")[
        "flagged"
    ]
    cfg["audit"]["assoc_flag"] = float(value) + 1e-9
    assert not audit_row(proxy_audit(features, protected, tax, cfg), "AMT_CREDIT", "DAYS_BIRTH")[
        "flagged"
    ]


def test_misaligned_rows_raise(tax, cfg):
    features, protected = planted_data(n=100, seed=4)
    with pytest.raises(ValueError, match="aligned"):
        proxy_audit(features, protected.iloc[::-1], tax, cfg)


# --- sampling and recoverability ----------------------------------------------------------


def test_stratified_sample_keeps_size_and_target_rate():
    rng = np.random.default_rng(5)
    table = pd.DataFrame({"TARGET": (rng.random(10000) < 0.08).astype(np.int8)})
    sample = stratified_sample(table, n_rows=2000, stratify_col="TARGET", seed=42)
    assert len(sample) == 2000
    assert sample["TARGET"].mean() == pytest.approx(table["TARGET"].mean(), abs=0.002)
    again = stratified_sample(table, n_rows=2000, stratify_col="TARGET", seed=42)
    assert sample.index.equals(again.index)  # seeded
    assert len(stratified_sample(table, n_rows=50000, stratify_col="TARGET", seed=42)) == 10000


def test_recoverability_binary_categorical_and_rare_class(cfg):
    features, protected = planted_data(n=2000, seed=6)
    gender = protected["CODE_GENDER"].astype(object)
    gender.iloc[:3] = "XNA"  # 3 rows < min_class_rows: dropped and reported
    result = recoverability(features, gender, cfg)
    assert result["task"] == "binary"
    assert result["metric"] == "auc"
    assert result["value"] > 0.8  # OCCUPATION_TYPE leaks gender 90% of the time
    assert result["dropped_classes"] == ["XNA"]
    assert result["n_train"] + result["n_valid"] == 2000 - 3


def test_recoverability_numeric_target(cfg):
    features, protected = planted_data(n=2000, seed=7)
    result = recoverability(features, protected["DAYS_BIRTH"], cfg)
    assert result["task"] == "regression"
    assert result["metric"] == "r2"
    assert result["value"] > 0.5  # DAYS_EMPLOYED is age + noise


def test_recoverability_multiclass(cfg):
    features, protected = planted_data(n=2000, seed=8)
    band = features["NAME_INCOME_TYPE"].astype(object)
    result = recoverability(features.drop(columns="NAME_INCOME_TYPE"), band, cfg)
    assert result["task"] == "multiclass"
    assert result["metric"] == "auc_ovr_macro"
    assert result["value"] > 0.8  # DAYS_EMPLOYED still carries the age band
    assert set(result["per_class_auc"]) == {"old", "mid", "young"}
    assert all(auc > 0.8 for auc in result["per_class_auc"].values())
    assert sum(result["class_prevalence"].values()) == pytest.approx(1.0)
    assert result["majority_share"] == max(result["class_prevalence"].values())


def test_recoverability_is_held_out(cfg):
    """R1-02: on pure noise a depth-4, 200-round model fits its training rows almost
    perfectly; only a held-out score comes out near chance."""
    rng = np.random.default_rng(11)
    n = 2000
    noise = pd.DataFrame({f"N{i}": rng.normal(size=n).astype(np.float32) for i in range(5)})
    target = pd.Series(rng.choice(["a", "b"], size=n)).astype("category")
    result = recoverability(noise, target, cfg)
    assert result["task"] == "binary"
    assert abs(result["value"] - 0.5) < 0.1
    low, high = result["value_ci"]
    assert low <= result["value"] <= high


def test_recoverability_reports_baselines(cfg):
    """R1-07: a number needs a reference point (base rate, R2 of predicting the mean)."""
    features, protected = planted_data(n=2000, seed=12)
    binary = recoverability(features, protected["CODE_GENDER"], cfg)
    assert set(binary["class_prevalence"]) == {"F", "M"}
    assert 0.4 < binary["majority_share"] < 0.6
    numeric = recoverability(features, protected["DAYS_BIRTH"], cfg)
    assert abs(numeric["baseline_r2"]) < 0.02  # train mean predicts held-out rows ~ R2 0
    low, high = numeric["value_ci"]
    assert low < numeric["value"] < high


# --- summary and end-to-end -----------------------------------------------------------------


def test_proxy_summary_by_family():
    audit = pd.DataFrame(
        {
            "feature": ["A", "A", "B", "C"],
            "family": ["f1", "f1", "f1", "f2"],
            "protected_attr": ["DAYS_BIRTH", "CODE_GENDER", "DAYS_BIRTH", "DAYS_BIRTH"],
            "metric": ["spearman", "eta", "spearman", "spearman"],
            "value": [0.5, 0.1, 0.35, 0.05],
            "flagged": [True, False, True, False],
        }
    )
    summary = proxy_summary_by_family(audit).set_index("family")
    assert summary.loc["f1", "n_features"] == 2
    assert summary.loc["f1", "n_flagged_pairs"] == 2
    assert summary.loc["f1", "flagged_features"] == "A, B"
    assert summary.loc["f1", "max_value"] == 0.5
    assert summary.loc["f1", "max_feature"] == "A"
    assert summary.loc["f1", "max_protected_attr"] == "DAYS_BIRTH"
    assert summary.loc["f2", "n_flagged_pairs"] == 0
    assert summary.loc["f2", "flagged_features"] == ""
    assert list(summary.index) == ["f1", "f2"]  # strongest family first


def test_run_audit_writes_the_three_files(tmp_path, cfg):
    features, protected = planted_data(n=1500, seed=9)
    rng = np.random.default_rng(9)
    ids = np.arange(100000, 100000 + len(features), dtype=np.int32)
    table = features.copy()
    table.insert(0, "TARGET", (rng.random(len(table)) < 0.1).astype(np.int8))
    table.insert(0, "SK_ID_CURR", ids)
    full_protected = protected.assign(
        SK_ID_CURR=ids,
        NAME_FAMILY_STATUS=pd.Categorical(rng.choice(["Married", "Single"], size=len(ids))),
        CNT_CHILDREN=rng.integers(0, 3, size=len(ids)).astype(np.int32),
        CNT_FAM_MEMBERS=rng.integers(1, 5, size=len(ids)).astype(np.float32),
    )
    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    (data_dir / "interim").mkdir(parents=True)
    table.to_parquet(data_dir / "processed" / "features.parquet", index=False)
    full_protected.to_parquet(data_dir / "interim" / "protected.parquet", index=False)
    cfg["paths"] = {
        "data_dir": str(data_dir),
        "artifact_dir": str(tmp_path / "artifacts"),
        "results_dir": str(tmp_path / "results"),
    }
    cfg["audit"]["sample_rows"] = 1000

    run_audit(cfg, TAXONOMY_PATH)

    out = tmp_path / "results" / "audit"
    audit = pd.read_csv(out / "proxy_audit.csv")
    assert len(audit) == 5 * 5
    assert pd.read_csv(out / "proxy_summary_by_family.csv")["family"].iloc[0] in {
        "employment_stability",
        "income_level",
    }
    recov = json.loads((out / "recoverability.json").read_text(encoding="utf-8"))
    assert set(recov["by_attribute"]) == set(cfg["features"]["protected"])
    assert recov["n_rows_sample"] == 1000
    assert recov["runtime_seconds"] > 0
    assert recov["peak_rss_mb"] > 0
    assert len(recov["taxonomy_sha256"]) == 64  # R1-08: which YAML made the family column
    assert "git_sha" in recov
