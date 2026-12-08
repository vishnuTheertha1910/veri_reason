"""The pre-registered headline test: are unstable model reasons more common than LLM
misstatements? (ARCHITECTURE §1.4, §7.4)

The rule was fixed before any data was seen, so this module only applies it:
- U: the share of rejected test applicants with at least one unstable top-3 reason
  (Step 4). Its interval is the D-006 verdict HULL [min(U_lo, U), max(U_hi, U)] of the
  member bootstrap, which always contains U itself.
- L_human: the human error rate on the default writer's natural letters (Step 7.5),
  with a Wilson interval on the ACTUAL number of natural letters labelled (25 under
  D-012, not the 75 of the original plan).
- supported      if U's lower bound > L_human's upper bound;
  not_supported  if U's upper bound < L_human's lower bound;
  inconclusive   otherwise (the intervals overlap or touch).
- Robustness: the same rule at every tau of the sweep (at the primary eps) and every
  eps of the sensitivity list (at the primary tau), reusing the same L_human. If any
  cell differs from the primary verdict, the result is "sensitive to settings".
L_verifier_adj of both writers is reported next to it as supporting evidence only; it
never enters the verdict (§1.4).

Run (after the human labels are analysed):
    python -m verireason.eval.headline --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from verireason.artifacts import git_sha
from verireason.config import load_config
from verireason.eval.adjudicate import now_iso

CAVEAT = (
    '"Unstable" means an equally good model would rank the reason differently; it does '
    "not mean the reason is false. The comparison is of rates of customer-facing reason "
    "changes, not of the same kind of error."
)


def decide(u_low: float, u_high: float, l_low: float, l_high: float) -> str:
    """The §1.4 decision rule on two intervals."""
    if u_low > l_high:
        return "supported"
    if u_high < l_low:
        return "not_supported"
    return "inconclusive"


def grid_verdicts(
    tau_table: pd.DataFrame,
    eps_table: pd.DataFrame,
    primary_tau: float,
    eps_values: list[float],
    l_ci: tuple[float, float],
) -> dict[str, str]:
    """{"tau=<t>,eps=<e>": verdict} over the tau sweep (at the primary eps, eps_values[0])
    and the eps values (at the primary tau), as the Step 4 tables were computed.

    Only the eps values named in the config are used: eps_sensitivity.csv also holds a
    row for the bootstrap-CI eps (DEC-05), which is not in the §1.4 grid. The primary
    cell appears in both tables; it is the same U, so the same verdict.
    """
    cells = {}
    for row in tau_table.itertuples(index=False):
        key = f"tau={row.tau:g},eps={eps_values[0]:g}"
        cells[key] = decide(row.U_hull_lo, row.U_hull_hi, *l_ci)
    for value in eps_values:
        match = eps_table[eps_table["eps"] == value]
        if len(match) != 1:
            raise ValueError(f"eps_sensitivity.csv has {len(match)} rows for eps {value}")
        row = match.iloc[0]
        cells[f"tau={primary_tau:g},eps={value:g}"] = decide(
            row["U_hull_lo"], row["U_hull_hi"], *l_ci
        )
    return cells


def headline_from(
    summary: dict[str, Any],
    tau_table: pd.DataFrame,
    eps_table: pd.DataFrame,
    l_human: dict[str, Any],
    adjudication: dict[str, Any],
    setting: dict[str, Any],
) -> dict[str, Any]:
    """The headline record from the already-computed inputs (no file reading here)."""
    if (summary["tau"], summary["eps"], summary["top_k"]) != (
        setting["tau"],
        setting["eps"],
        setting["top_k"],
    ):
        raise ValueError("summary.json is not at the pre-registered primary setting")
    if l_human["writer"] != setting["default_writer"]:
        raise ValueError("L_human must come from the default writer's letters (§1.4)")
    if l_human["n"] == 0 or None in l_human["L_human_ci"]:
        raise ValueError("L_human has no labelled natural letters")
    l_ci = tuple(l_human["L_human_ci"])
    u_hull = summary["U_hull"]
    verdict = decide(u_hull[0], u_hull[1], *l_ci)
    eps_values = [setting["eps"], *setting["eps_sensitivity"]]
    cells = grid_verdicts(tau_table, eps_table, setting["tau"], eps_values, l_ci)
    # The primary cell is in both Step 4 tables; each must agree with summary.json.
    tau_row = tau_table[tau_table["tau"] == setting["tau"]].iloc[0]
    eps_row = eps_table[eps_table["eps"] == setting["eps"]].iloc[0]
    for name, row in (("tau_tradeoff.csv", tau_row), ("eps_sensitivity.csv", eps_row)):
        if decide(row["U_hull_lo"], row["U_hull_hi"], *l_ci) != verdict:
            raise ValueError(f"{name} disagrees with summary.json at the primary setting")
    residual = tau_table.loc[tau_table["tau"] == setting["tau"], "expected_false_specific"]
    by_writer = adjudication["by_writer"]
    return {
        "setting": setting,
        "U": summary["U"],
        "U_ci": summary["U_ci"],
        "U_hull": u_hull,
        "U1": summary["U1"],
        "U1_ci": summary["U1_ci"],
        "L_human": l_human["L_human"],
        "L_human_ci": list(l_ci),
        "L_human_n": l_human["n"],
        "L_verifier_adj": {w: by_writer[w]["L_verifier_adj"] for w in sorted(by_writer)},
        "L_verifier_adj_note": "supporting evidence only; not in the verdict (§1.4)",
        "verdict": verdict,
        "grid_verdicts": cells,
        "sensitive_to_settings": any(cell != verdict for cell in cells.values()),
        "post_gate_expected_false_specific": float(residual.iloc[0]),
        "default_writer": setting["default_writer"],
        "caveat": CAVEAT,
    }


def primary_setting(cfg: dict[str, Any]) -> dict[str, Any]:
    """The §1.4 primary setting, read from the config (CR-02 writer settings included)."""
    writer = cfg["eval"]["default_writer"]
    provider = cfg["writer"]["providers"][writer]
    return {
        "tau": cfg["stability"]["tau"],
        "eps": cfg["rashomon"]["eps"],
        "eps_sensitivity": cfg["rashomon"]["eps_sensitivity"],
        "top_k": cfg["stability"]["top_k"],
        "perturbation": "DEC-06 = B (seed + subsample/colsample jitter)",
        "default_writer": writer,
        "writer_model": provider["model"],
        "max_tokens": provider["max_tokens"],
        "reasoning_effort": provider["reasoning_effort"],
    }


def headline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read the Step 4 and Step 7 results, apply §1.4, write results/headline.json."""
    results = Path(cfg["paths"]["results_dir"])

    def read_json(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    record = headline_from(
        read_json(results / "stability" / "summary.json"),
        pd.read_csv(results / "stability" / "tau_tradeoff.csv"),
        pd.read_csv(results / "stability" / "eps_sensitivity.csv"),
        read_json(results / "human" / "natural_error_rate.json"),
        read_json(results / "eval" / "adjudication.json"),
        primary_setting(cfg),
    )
    record["git_sha"] = git_sha()
    record["created_at"] = now_iso()
    (results / "headline.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="The pre-registered headline test (§1.4).")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    print(json.dumps(headline(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
