"""Approval policy: turn a probability of default into approve / reject (ARCHITECTURE C4).

Why a policy at all: a model only gives a PD. Who gets a rejection letter (and so who
needs reasons) is decided by a threshold. DEC-03 = A: reject the riskiest 20%; 10% is
reported as a one-line sensitivity.
Why the threshold is fitted on valid: test is never used to choose anything (§4.1). So
the test approval rate is close to, not exactly, 1 - reject_share.

Run:  python -m verireason.model.policy --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from verireason.config import load_config
from verireason.model.train import load_split_matrices, predict_pd


def fit_threshold(pd_valid: np.ndarray, reject_share: float) -> float:
    """The (1 - reject_share) quantile of validation PD: the riskiest share lies above it."""
    return float(np.quantile(pd_valid, 1 - reject_share))


def decide(pd_scores: np.ndarray, threshold: float) -> np.ndarray:
    """True = reject. A PD exactly at the threshold is rejected (ARCHITECTURE C4)."""
    return pd_scores >= threshold


def policy_report(y: np.ndarray, pd_scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """AUC, approval rate and the default rate among approved and among rejected."""
    reject = decide(pd_scores, threshold)
    return {
        "auc": float(roc_auc_score(y, pd_scores)),
        "n": int(len(y)),
        "n_rejected": int(reject.sum()),
        "approval_rate": float(1 - reject.mean()),
        "default_rate_approved": float(y[~reject].mean()),
        "default_rate_rejected": float(y[reject].mean()),
    }


def baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply the policy to the current reference model; write results/model/baseline.json.

    Main line at policy.reject_share, plus the sensitivity line at
    policy.reject_share_sensitivity. Each threshold is fitted on valid and reported on test.
    The test-AUC CI is copied from the model manifest (computed once, in tune()).
    """
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    folder = artifact_dir / "models" / "ref" / current["ref_model"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    booster = xgb.Booster(model_file=folder / "model.ubj")

    data = load_split_matrices(cfg)
    pd_valid = predict_pd(booster, data["valid"][0])
    pd_test = predict_pd(booster, data["test"][0])
    y_test = data["test"][1]

    lines = {}
    for key in ["reject_share", "reject_share_sensitivity"]:
        share = cfg["policy"][key]
        threshold = fit_threshold(pd_valid, share)
        lines[key] = {
            "reject_share": share,
            "threshold": threshold,
            "test": policy_report(y_test, pd_test, threshold),
        }

    result = {"model_tag": current["ref_model"]}
    result.update(lines["reject_share"])
    result["test_auc_ci"] = manifest["test_auc_ci"]
    result["ci_level"] = manifest["ci_level"]
    result["sensitivity"] = lines["reject_share_sensitivity"]

    out = Path(cfg["paths"]["results_dir"]) / "model" / "baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Approval policy -> results/model/baseline.json")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    print(json.dumps(baseline(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
