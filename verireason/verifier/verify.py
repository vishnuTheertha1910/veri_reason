"""verify(): run every rule (and, offline, the model check) on one letter (C16, §6.2-6.3).

Why it exists: the pipeline (service) and the evaluation (batch) must judge letters the
same way, so both call this one function.

Service vs evaluation (DEC-09 = C):
- the service calls verify() without a checker: the verdict is rules only and says so
  (model_check_skipped = True);
- an offline evaluation passes a ModelChecker. This module never imports
  verifier/model_check.py (it only knows the small LetterChecker protocol below), so the
  service's import graph never reaches torch (tests/test_model_check.py checks this).

Batch run (Task 6.5):
    python -m verireason.verifier.verify --all --config configs/default.yaml
    python -m verireason.verifier.verify --all --rules-only --config configs/default.yaml
1. Template invariant (C12): the template letter of EVERY rejected test applicant must
   pass all 8 rules -> results/eval/template_invariant.json. A failure means a rule or
   the template is wrong.
2. Natural letters: every cached LLM letter, verified with the PROVISIONAL version
   (verifier.provisional_version = "v-prov", theta from config = 0.5) ->
   artifacts/letters/<writer>/<tag>/verdicts-v-prov.jsonl. Debugging only: no reported
   number uses these verdicts; Task 7.1 re-verifies with the frozen version.
   Without --rules-only the model check runs and the nli extra is required (the run
   stops if it is missing, DEC-09). --rules-only writes verdicts with
   model_check_skipped = True, which is explicit in every row, not a silent skip.

Read-only on the letters caches: the writer runs may still be appending to them, so
this module reads letters.jsonl and letter_refs.parquet without ever writing them.
"""

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from verireason.artifacts import git_sha
from verireason.config import load_config
from verireason.reasons.engine import to_writer_input
from verireason.service.schemas import Letter, ModelCheckResult, Verdict, WriterInput
from verireason.verifier.rules import RuleContext, load_rule_context, run_rules
from verireason.writer.batch import WRITERS, current_reasons_path, read_reasons
from verireason.writer.template import load_template, render_template


class LetterChecker(Protocol):
    """What verify() needs from a model checker (verifier/model_check.ModelChecker)."""

    def check(self, letter: Letter, w: WriterInput) -> ModelCheckResult: ...


def verify(
    letter: Letter,
    w: WriterInput,
    ctx: RuleContext,
    verifier_version: str,
    checker: LetterChecker | None = None,
) -> Verdict:
    """All 8 rules, then the model check if a checker is given (offline evaluation only).

    The letter passes only if every rule passes and, when it ran, the model check passes.
    """
    checks = run_rules(letter, w, ctx)
    failed = [check.name for check in checks if not check.passed]
    model_result = None
    if checker is not None:
        model_result = checker.check(letter, w)
        if not model_result.passed:
            failed.append("model_check")
    return Verdict(
        passed=not failed,
        failed_checks=failed,
        checks=checks,
        model_check=model_result,
        model_check_skipped=checker is None,
        verifier_version=verifier_version,
    )


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """The complete rows of a JSONL file, read only.

    A writer run may be appending right now, so a last line without its newline is a
    row still being written: it is skipped, never repaired (batch.load_cache repairs by
    rewriting the file, which a reader must not do).
    """
    data = path.read_text(encoding="utf-8")
    lines = data.split("\n")
    complete = lines[:-1]  # the part after the last newline is "" or a half-written row
    return [json.loads(line) for line in complete if line]


def stored_refs(cfg: dict[str, Any]) -> dict[str, str]:
    """applicant_id -> letter_ref from letter_refs.parquet, read only (CR-02 stored-ref rule)."""
    path = Path(cfg["paths"]["artifact_dir"]) / "letters" / "letter_refs.parquet"
    table = pd.read_parquet(path)
    return dict(zip(table["applicant_id"], table["letter_ref"], strict=True))


def letters_folders(cfg: dict[str, Any]) -> dict[str, Path]:
    """writer -> its current letters folder, from CURRENT.json["letters_<writer>"]."""
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    folders = {}
    for writer in WRITERS:
        tag = current.get(f"letters_{writer}")
        if tag is not None:
            folders[writer] = artifact_dir / "letters" / writer / tag
    return folders


def natural_letters_with_inputs(
    cfg: dict[str, Any],
) -> list[tuple[dict[str, Any], Letter, WriterInput]]:
    """(cache row, letter, w) for every cached LLM letter of every writer.

    w is rebuilt with the applicant's STORED letter_ref (CR-02), so the letter's own
    reference passes R5. Rows with an error (malformed, timeout) carry no letter and are
    left out: in the pipeline they go to the template before any verification.
    """
    reasons = read_reasons(current_reasons_path(cfg))
    refs = stored_refs(cfg)
    out = []
    for folder in letters_folders(cfg).values():
        for row in read_jsonl_rows(folder / "letters.jsonl"):
            if row["letter"] is None:
                continue
            if row["letter_ref"] != refs[row["applicant_id"]]:
                raise ValueError(f"{row['letter_id']} has a letter_ref that is not the stored one")
            w = to_writer_input(reasons[row["applicant_id"]], cfg, row["letter_ref"])
            out.append((row, Letter.model_validate(row["letter"]), w))
    return out


def template_invariant(cfg: dict[str, Any], ctx: RuleContext) -> dict[str, Any]:
    """Verify the template letter of every rejected test applicant (C12 invariant).

    Uses the stored letter_ref of each applicant, as every consumer must (CR-02). The
    summary keeps reason ids and rule details for the first failures, never applicant ids
    (results/ is committed).
    """
    template = load_template(cfg["writer"]["template_path"])
    reasons_path = current_reasons_path(cfg)
    reasons = read_reasons(reasons_path)
    refs = stored_refs(cfg)
    failed_by_rule: Counter[str] = Counter()
    examples = []
    n_failed = 0
    for applicant_id, r in reasons.items():
        w = to_writer_input(r, cfg, refs[applicant_id])
        verdict = verify(render_template(w, template), w, ctx, cfg["verifier"]["version"])
        if verdict.passed:
            continue
        n_failed += 1
        failed_by_rule.update(verdict.failed_checks)
        if len(examples) < 5:
            examples.append(
                {
                    "reasons": [(x.reason_id, x.level) for x in w.reasons],
                    "failed": [c.model_dump() for c in verdict.checks if not c.passed],
                }
            )
    summary = {
        "what": "template letter of every rejected test applicant, all 8 rules (C12)",
        "reasons_tag": reasons_path.parent.name,
        "verifier_version": cfg["verifier"]["version"],
        "lexicons": ctx.lexicons,  # which rule vocabulary produced this (review R1-06)
        "template_version": template["version"],
        "n_applicants": len(reasons),
        "n_failed": n_failed,
        "failed_by_rule": dict(failed_by_rule),
        "examples": examples,
        "git_sha": git_sha(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out = Path(cfg["paths"]["results_dir"]) / "eval" / "template_invariant.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def verify_natural(
    cfg: dict[str, Any], ctx: RuleContext, checker: LetterChecker | None
) -> dict[str, Any]:
    """Provisional verdicts for every cached natural letter (Task 6.5; debugging only).

    Writes verdicts-<provisional_version>.jsonl next to each writer's letters and returns
    per-writer counts of failures by rule. These counts are for debugging the rules; they
    are never reported as results (Task 7.1 re-verifies with the frozen version).
    """
    version = cfg["verifier"]["provisional_version"]
    rows_by_writer: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, dict[str, Any]] = {}
    for row, letter, w in natural_letters_with_inputs(cfg):
        verdict = verify(letter, w, ctx, version, checker)
        writer = row["writer"]
        verdict_row = {
            "letter_id": row["letter_id"],
            "verifier_version": version,
            "lexicons": ctx.lexicons,  # review R1-06: the rule vocabulary behind the verdict
            "verdict": verdict.model_dump(),
        }
        rows_by_writer.setdefault(writer, []).append(verdict_row)
        if writer not in counts:
            counts[writer] = {"n_letters": 0, "n_failed": 0, "failed_by_rule": Counter()}
        stats = counts[writer]
        stats["n_letters"] += 1
        stats["n_failed"] += not verdict.passed
        stats["failed_by_rule"].update(verdict.failed_checks)
    folders = letters_folders(cfg)
    for writer, rows in rows_by_writer.items():
        path = folders[writer] / f"verdicts-{version}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for stats in counts.values():
        stats["failed_by_rule"] = dict(stats["failed_by_rule"])
    return {
        "verifier_version": version,
        "lexicons": ctx.lexicons,
        "model_check": "skipped (--rules-only)" if checker is None else "on",
        "debug_only": "never reported as a result (BUILD_PLAN Task 6.5)",
        "by_writer": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-verify template and natural letters.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--all", action="store_true", help="template invariant + natural letters")
    parser.add_argument(
        "--rules-only",
        action="store_true",
        help="natural letters without the model check (recorded in every verdict)",
    )
    args = parser.parse_args()
    if not args.all:
        parser.error("give --all")
    cfg = load_config(args.config)
    ctx = load_rule_context(cfg)
    checker = None
    if not args.rules_only:
        # Imported only here: the evaluation needs MiniCheck, the service never does.
        from verireason.verifier.model_check import make_model_checker

        checker = make_model_checker(cfg, ctx.cues, ctx.tax)
    print(json.dumps(template_invariant(cfg, ctx), indent=2))
    print(json.dumps(verify_natural(cfg, ctx, checker), indent=2))


if __name__ == "__main__":
    main()
