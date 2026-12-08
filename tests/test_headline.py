"""Tests for verireason.eval.headline (Task 7.5, ARCHITECTURE §1.4, D-006).

Synthetic inputs only: each of the 3 verdicts, the touching-interval boundary, the
"sensitive to settings" flag, and the guards on the primary setting and the writer.
"""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from verireason.eval.headline import decide, headline, headline_from, primary_setting

SETTING = {
    "tau": 0.8,
    "eps": 0.005,
    "eps_sensitivity": [0.002, 0.01],
    "top_k": 3,
    "default_writer": "groq",
}


def summary(hull: tuple[float, float]) -> dict:
    """A summary.json at the primary setting; U sits inside its own hull (D-006)."""
    u = (hull[0] + hull[1]) / 2
    return {
        "tau": 0.8,
        "eps": 0.005,
        "top_k": 3,
        "U": u,
        "U_ci": list(hull),
        "U_hull": list(hull),
        "U1": 0.002,
        "U1_ci": [0.001, 0.003],
    }


def tau_table(hulls: dict[float, tuple[float, float]]) -> pd.DataFrame:
    rows = [
        {"tau": tau, "U_hull_lo": lo, "U_hull_hi": hi, "expected_false_specific": 0.01}
        for tau, (lo, hi) in hulls.items()
    ]
    return pd.DataFrame(rows)


def eps_table(hulls: dict[float, tuple[float, float]]) -> pd.DataFrame:
    rows = [{"eps": eps, "U_hull_lo": lo, "U_hull_hi": hi} for eps, (lo, hi) in hulls.items()]
    return pd.DataFrame(rows)


L_HUMAN = {"writer": "groq", "k": 2, "n": 25, "L_human": 0.08, "L_human_ci": [0.02, 0.25]}
ADJ = {"by_writer": {"groq": {"L_verifier_adj": 0.05}, "gemini": {"L_verifier_adj": None}}}
HIGH = (0.35, 0.38)  # entirely above L_human's [0.02, 0.25]


def stable_grid(hull=HIGH):
    taus = {t: hull for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}
    eps = {0.002: hull, 0.005: hull, 0.008: (0.0, 1.0), 0.01: hull}  # 0.008 = bootstrap eps
    return tau_table(taus), eps_table(eps)


def test_decide_three_outcomes_and_touching_intervals():
    assert decide(0.30, 0.40, 0.05, 0.20) == "supported"
    assert decide(0.01, 0.04, 0.05, 0.20) == "not_supported"
    assert decide(0.10, 0.30, 0.05, 0.20) == "inconclusive"  # overlap
    assert decide(0.20, 0.30, 0.05, 0.20) == "inconclusive"  # touching is not "above"
    assert decide(0.01, 0.05, 0.05, 0.20) == "inconclusive"  # touching is not "below"


def test_headline_supported_and_not_sensitive():
    taus, eps = stable_grid()
    out = headline_from(summary(HIGH), taus, eps, L_HUMAN, ADJ, SETTING)
    assert out["verdict"] == "supported"
    assert out["sensitive_to_settings"] is False
    assert len(out["grid_verdicts"]) == 6 + 2  # 6 taus, + eps 0.002 and 0.01
    assert "tau=0.8,eps=0.008" not in out["grid_verdicts"]  # bootstrap eps is not in §1.4
    assert out["L_human_n"] == 25 and out["L_verifier_adj"] == {"gemini": None, "groq": 0.05}
    assert out["U_hull"] == list(HIGH)


def test_headline_not_supported():
    low = (0.005, 0.015)
    taus, eps = stable_grid(low)
    assert headline_from(summary(low), taus, eps, L_HUMAN, ADJ, SETTING)["verdict"] == (
        "not_supported"
    )


def test_headline_inconclusive():
    overlap = (0.20, 0.30)
    taus, eps = stable_grid(overlap)
    assert headline_from(summary(overlap), taus, eps, L_HUMAN, ADJ, SETTING)["verdict"] == (
        "inconclusive"
    )


def test_one_grid_cell_flips_the_sensitive_flag():
    taus, eps = stable_grid()
    taus.loc[taus["tau"] == 0.5, ["U_hull_lo", "U_hull_hi"]] = [0.15, 0.19]  # overlaps L
    out = headline_from(summary(HIGH), taus, eps, L_HUMAN, ADJ, SETTING)
    assert out["verdict"] == "supported"
    assert out["grid_verdicts"]["tau=0.5,eps=0.005"] == "inconclusive"
    assert out["sensitive_to_settings"] is True
    taus, eps = stable_grid()
    eps.loc[eps["eps"] == 0.002, ["U_hull_lo", "U_hull_hi"]] = [0.10, 0.30]
    out = headline_from(summary(HIGH), taus, eps, L_HUMAN, ADJ, SETTING)
    assert out["grid_verdicts"]["tau=0.8,eps=0.002"] == "inconclusive"
    assert out["sensitive_to_settings"] is True


def test_headline_uses_the_hull_not_the_percentile_ci():
    """D-006: U can sit outside its percentile CI (tau = 1.0); the hull is what counts."""
    taus, eps = stable_grid()
    record = summary(HIGH)
    record["U_ci"] = [0.10, 0.20]  # would be "inconclusive" if used
    assert headline_from(record, taus, eps, L_HUMAN, ADJ, SETTING)["verdict"] == "supported"


def test_headline_guards_setting_writer_and_empty_labels():
    taus, eps = stable_grid()
    off = {**summary(HIGH), "tau": 0.9}
    with pytest.raises(ValueError, match="primary setting"):
        headline_from(off, taus, eps, L_HUMAN, ADJ, SETTING)
    with pytest.raises(ValueError, match="default writer"):
        headline_from(summary(HIGH), taus, eps, {**L_HUMAN, "writer": "gemini"}, ADJ, SETTING)
    empty = {**L_HUMAN, "n": 0, "L_human_ci": [None, None]}
    with pytest.raises(ValueError, match="no labelled"):
        headline_from(summary(HIGH), taus, eps, empty, ADJ, SETTING)
    mismatch, _ = stable_grid((0.01, 0.02))
    with pytest.raises(ValueError, match="disagrees"):
        headline_from(summary(HIGH), mismatch, eps, L_HUMAN, ADJ, SETTING)


def test_headline_reads_the_files_and_writes_headline_json(verifier_cfg, tmp_path):
    cfg = copy.deepcopy(verifier_cfg)
    results = tmp_path / "results"
    cfg["paths"] = {"data_dir": "", "artifact_dir": "", "results_dir": str(results)}
    for folder in ("stability", "human", "eval"):
        (results / folder).mkdir(parents=True)
    taus, eps = stable_grid()
    (results / "stability" / "summary.json").write_text(json.dumps(summary(HIGH)))
    taus.to_csv(results / "stability" / "tau_tradeoff.csv", index=False)
    eps.to_csv(results / "stability" / "eps_sensitivity.csv", index=False)
    (results / "human" / "natural_error_rate.json").write_text(json.dumps(L_HUMAN))
    (results / "eval" / "adjudication.json").write_text(json.dumps(ADJ))
    out = headline(cfg)
    saved = json.loads(Path(results / "headline.json").read_text(encoding="utf-8"))
    assert saved["verdict"] == out["verdict"] == "supported"
    assert saved["setting"]["default_writer"] == "groq"
    assert saved["setting"]["max_tokens"] == 1200 and saved["setting"]["reasoning_effort"] == "low"


def test_primary_setting_comes_from_the_config(verifier_cfg):
    setting = primary_setting(verifier_cfg)
    assert (setting["tau"], setting["eps"], setting["top_k"]) == (0.8, 0.005, 3)
    assert setting["default_writer"] == "groq"
