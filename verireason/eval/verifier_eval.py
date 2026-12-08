"""Task 7.3: how often the frozen verifier catches known errors, and how often it fails
natural letters (ARCHITECTURE §7.1-7.2, O6).

Recall (recall_by_type): for each injected error type, the share of corrupted letters
the verifier fails, reported
- for three configurations: rules alone (= the DEPLOYED SERVICE, DEC-09 = C), the model
  check alone and both combined (OFFLINE ONLY: the service never runs MiniCheck);
- two ways: "any" (failed by any check of that configuration) and "expected" (failed by
  a check the §6.4 table expects for that type, e.g. R3 for a protected mention). "Any"
  can credit a lucky catch by an unrelated rule; "expected" cannot;
- per source writer and for all writers, with a Wilson CI (n is about 50 per type);
- for the dev split (templates the rules were built against) next to the test split
  (held-out templates); the gap is a measure of the lexicon-template circularity;
- always with the DEC-10 = A caveat: the errors are templates written by the rule
  author, so recall is likely an upper bound for real LLM errors.

Natural fail rates (natural_fail): per writer, the share of eval natural letters failing
any check (raw L_verifier), each rule, the model check only, and the service fallback
rate (rules only). Every number uses frozen-version verdicts only.

Run (after Task 7.1 step 3, and after configs/injection_test.yaml is committed):
    python -m verireason.eval.verifier_eval --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from verireason.artifacts import git_sha, sha256_file
from verireason.config import load_config
from verireason.eval.adjudicate import (
    DEV_LABELS,
    dev_adjudication_path,
    frozen_version,
    now_iso,
    read_labels,
    read_verdicts,
    require_step,
)
from verireason.eval.model_scores import current_folder, injected_items, offline_checker
from verireason.eval.stats import rate, wilson
from verireason.verifier.inject import ERROR_TYPES, committed_sha
from verireason.verifier.rules import RULES, load_rule_context
from verireason.verifier.verify import natural_letters_with_inputs, verify

CAVEAT = "template errors written by the rule author; likely upper bound"
MODEL_CHECK = "model_check"
COMPONENTS = ("rules", "model", "combined")
COMPONENT_LABEL = {
    "rules": "deployed service (rules only)",
    "model": "offline only (DEC-09)",
    "combined": "offline only (DEC-09)",
}


def fired(failed_checks: list[str], component: str) -> set[str]:
    """The failed checks that belong to one configuration of the verifier."""
    failed = set(failed_checks)
    if component == "rules":
        return failed - {MODEL_CHECK}
    if component == "model":
        return failed & {MODEL_CHECK}
    return failed


def recall_by_type(verdicts: pd.DataFrame, injected: pd.DataFrame, level: float) -> pd.DataFrame:
    """Recall per (split, writer, error type, configuration, criterion) with a Wilson CI.

    verdicts: injected_id, failed_checks (list), model_check_skipped.
    injected: injected_id, split, writer, error_type, expected_checks (list).
    A verdict made without the model check would make the "model" and "combined"
    columns look like misses, so it is refused (DEC-09: stop, never skip).
    """
    if verdicts["model_check_skipped"].any():
        raise ValueError("a verdict skipped the model check; recall needs both components")
    table = injected.merge(verdicts, on="injected_id", how="left", validate="one_to_one")
    if table["failed_checks"].isna().any():
        raise ValueError("an injected letter has no verdict")
    rows = []
    for (split, error_type), group in table.groupby(["split", "error_type"], sort=True):
        writers = ["all"] + sorted(set(group["writer"]))
        for writer in writers:
            subset = group if writer == "all" else group[group["writer"] == writer]
            for component in COMPONENTS:
                for criterion in ("any", "expected"):
                    caught = 0
                    for failed, expected in zip(
                        subset["failed_checks"], subset["expected_checks"], strict=True
                    ):
                        hits = fired(failed, component)
                        if criterion == "expected":
                            hits = hits & set(expected)
                        caught += bool(hits)
                    n = len(subset)
                    low, high = wilson(caught, n, level)
                    rows.append(
                        {
                            "split": split,
                            "writer": writer,
                            "error_type": error_type,
                            "component": component,
                            "label": COMPONENT_LABEL[component],
                            "criterion": criterion,
                            "k": caught,
                            "n": n,
                            "recall": rate(caught, n),
                            "ci_low": low,
                            "ci_high": high,
                            "caveat": CAVEAT,
                        }
                    )
    return pd.DataFrame(rows)


def natural_fail(verdicts_natural: pd.DataFrame, level: float) -> pd.DataFrame:
    """Per writer: fail rates of the eval natural letters, each with a Wilson CI.

    Metrics: any_check (raw L_verifier, both components), service_fallback (any rule:
    what the deployed, rules-only service would send to the template), model_check_only
    (failed by MiniCheck and no rule), and one row per rule plus the model check.
    """
    check_names = [rule.__name__ for rule in RULES] + [MODEL_CHECK]
    rows = []
    for writer in sorted(set(verdicts_natural["writer"])):
        mine = verdicts_natural[verdicts_natural["writer"] == writer]
        failed_lists = [set(failed) for failed in mine["failed_checks"]]
        counts = {
            "any_check": sum(bool(failed) for failed in failed_lists),
            "service_fallback": sum(bool(failed - {MODEL_CHECK}) for failed in failed_lists),
            "model_check_only": sum(failed == {MODEL_CHECK} for failed in failed_lists),
        }
        for name in check_names:
            counts[f"check:{name}"] = sum(name in failed for failed in failed_lists)
        n = len(mine)
        for metric, k in counts.items():
            low, high = wilson(k, n, level)
            rows.append(
                {
                    "writer": writer,
                    "metric": metric,
                    "k": k,
                    "n": n,
                    "rate": rate(k, n),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def select_test_set(
    candidates: pd.DataFrame, passed_source_ids: set[str], n_per_type: int
) -> pd.DataFrame:
    """The final test set: per type, the first n_per_type candidates (seeded order, i.e.
    injected_id order) whose source letter passed the FROZEN verifier (Task 7.2)."""
    kept = candidates[candidates["source_letter_id"].isin(passed_source_ids)]
    parts = []
    for _, group in kept.groupby("error_type", sort=False):
        parts.append(group.sort_values("injected_id").head(n_per_type))
    return pd.concat(parts, ignore_index=True)


def source_writer(letter_id: str) -> str:
    """letter ids are <writer>-<prompt version>-<applicant id> (batch.make_row)."""
    return letter_id.split("-")[0]


def verify_injected(cfg: dict[str, Any], table: pd.DataFrame, version: str) -> pd.DataFrame:
    """Frozen verdicts (rules + model check from the Colab scores) for injected letters."""
    ctx = load_rule_context(cfg)
    checker = offline_checker(cfg, ctx)
    w_by_letter = {row["letter_id"]: w for row, _, w in natural_letters_with_inputs(cfg)}
    rows = []
    for injected_id, letter, w in injected_items(table, w_by_letter):
        verdict = verify(letter, w, ctx, version, checker)
        rows.append(
            {
                "injected_id": injected_id,
                "verifier_version": version,
                "failed_checks": verdict.failed_checks,
                "model_check_skipped": verdict.model_check_skipped,
            }
        )
    return pd.DataFrame(rows)


def with_writer(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out["writer"] = [source_writer(letter_id) for letter_id in out["source_letter_id"]]
    out["expected_checks"] = [list(checks) for checks in out["expected_checks"]]
    return out


def injected_verdicts_path(cfg: dict[str, Any], version: str) -> Path:
    """Verdicts of the injected letters, also read by the human evaluation (7.5)."""
    return Path(cfg["paths"]["artifact_dir"]) / "eval" / f"verdicts-injected-{version}.jsonl"


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Finalise test.parquet, verify dev and test injections, write both result tables."""
    version = frozen_version(cfg)
    require_step(cfg, "eval_reverified")
    templates_commit = committed_sha(Path(cfg["inject"]["test_templates_path"]))
    level = cfg["eval"]["ci_level"]
    natural = read_verdicts(cfg, version)

    # The test set: candidates whose source passed the frozen verifier.
    test_folder = current_folder(cfg, "inject_test")
    test_path = test_folder / "test.parquet"
    if not test_path.exists():
        candidates = pd.read_parquet(test_folder / "test_candidates.parquet")
        passed = set(natural.loc[natural["passed"].astype(bool), "letter_id"])
        select_test_set(candidates, passed, cfg["inject"]["n_per_type_test"]).to_parquet(
            test_path, index=False
        )
    test = pd.read_parquet(test_path)

    # Dev injections, minus those whose source Vishnu found erroneous (as in tuning). The
    # sheet must be the one theta was tuned on (R1-05): a later edit would shift dev recall.
    dev_sheet = dev_adjudication_path(cfg)
    if sha256_file(dev_sheet) != require_step(cfg, "dev_adjudication")["file_sha256"]:
        raise ValueError("dev_adjudication.csv changed after theta was frozen")
    labels = read_labels(dev_sheet, DEV_LABELS)
    erroneous = set(labels.loc[labels["adjudication"] == "erroneous", "letter_id"])
    dev = pd.read_parquet(current_folder(cfg, "inject") / "dev.parquet")
    dev = dev[~dev["source_letter_id"].isin(erroneous)]

    injected = pd.concat([with_writer(dev), with_writer(test)], ignore_index=True)
    verdicts = verify_injected(cfg, injected, version)
    out = injected_verdicts_path(cfg, version)
    out.parent.mkdir(parents=True, exist_ok=True)
    verdicts.to_json(out, orient="records", lines=True, force_ascii=False)

    results_dir = Path(cfg["paths"]["results_dir"]) / "eval"
    results_dir.mkdir(parents=True, exist_ok=True)
    recall = recall_by_type(verdicts, injected, level)
    recall.insert(0, "verifier_version", version)
    recall.to_csv(results_dir / "recall_by_type.csv", index=False)
    fail = natural_fail(natural, level)
    fail.insert(0, "verifier_version", version)
    fail.to_csv(results_dir / "natural_fail.csv", index=False)
    n_per_type = cfg["inject"]["n_per_type_test"]
    test_counts = {t: int((test["error_type"] == t).sum()) for t in ERROR_TYPES}
    summary = {
        "verifier_version": version,
        "injection_test_yaml_commit": templates_commit,
        "test_n_by_type": test_counts,
        "test_shortfall_by_type": {t: n_per_type - n for t, n in test_counts.items()},
        "dev_n_injections": len(dev),
        "caveat": CAVEAT,
        "git_sha": git_sha(),
        "created_at": now_iso(),
    }
    (results_dir / "verifier_eval.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 7.3: recall and natural fail rates.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
