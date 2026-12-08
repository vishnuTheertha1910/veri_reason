"""MiniCheck scores computed once on Colab, then reused by every Step 7 command (DEC-09).

Why this module exists: theta tuning (7.1), the frozen re-verification (7.1), recall
(7.3) and the human-set verdicts (7.5) all need the model check, but MiniCheck needs
torch and a GPU (the `nli` extra), which DEC-09 keeps off the laptop. The model's
answer depends only on (grounding document, claim sentence), never on theta, so one
Colab run can score every claim Step 7 will ever ask about and save the probabilities.
Locally, PrecomputedScorer answers the same questions from that file, and the existing
ModelChecker applies whatever theta the config holds. A claim that was not scored
RAISES: an evaluation with a silently skipped check would overstate recall (DEC-09).

The four letter sets scored (all needed before any manual step can use them):
- natural_dev: dev-partition natural letters (the dev-clean pool for theta, 7.1 step 2);
- natural_eval: eval-partition natural letters (the frozen re-verification, 7.1 step 3);
- dev_injections: CURRENT.json["inject"]/dev.parquet (theta tuning and dev recall);
- test_candidates: CURRENT.json["inject_test"]/test_candidates.parquet (test recall;
  the final test set is chosen from these after theta is frozen, see verifier_eval).

Runs:
    python -m verireason.eval.model_scores --score --config configs/default.yaml  # Colab
    python -m verireason.eval.model_scores --check --config configs/default.yaml  # local
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from verireason.artifacts import git_sha, sha256_file
from verireason.service.schemas import Letter, WriterInput
from verireason.verifier.model_check import ModelChecker, Scorer
from verireason.verifier.rules import RuleContext, load_rule_context
from verireason.verifier.verify import letters_folders, natural_letters_with_inputs

SCORE_SETS = ("natural_dev", "natural_eval", "dev_injections", "test_candidates")

LetterItem = tuple[str, Letter, WriterInput]  # (letter_id or injected_id, letter, w)


def doc_key(document: str) -> str:
    """sha256 of a grounding document: the scores file stores this, not the document,
    which repeats the applicant's letter_ref."""
    return hashlib.sha256(document.encode("utf-8")).hexdigest()


class RecordingScorer:
    """Wraps the real scorer on Colab: scores each (document, claim) pair once and keeps
    every answer, so they can be saved. Injected letters share most sentences with their
    source letter, so most pairs are already known when an injected letter is scored."""

    def __init__(self, inner: Scorer) -> None:
        self.inner = inner
        self.scores: dict[tuple[str, str], float] = {}

    def score(self, document: str, claims: list[str]) -> list[float]:
        key = doc_key(document)
        new_claims = []
        for claim in claims:
            if (key, claim) not in self.scores and claim not in new_claims:
                new_claims.append(claim)
        if new_claims:
            probabilities = self.inner.score(document, new_claims)
            for claim, probability in zip(new_claims, probabilities, strict=True):
                self.scores[(key, claim)] = float(probability)
        return [self.scores[(key, claim)] for claim in claims]

    def table(self) -> pd.DataFrame:
        """The scores as rows (doc_sha256, claim, prob), for the Parquet file."""
        rows = [
            {"doc_sha256": key, "claim": claim, "prob": prob}
            for (key, claim), prob in self.scores.items()
        ]
        return pd.DataFrame(rows, columns=["doc_sha256", "claim", "prob"])


class PrecomputedScorer:
    """The local stand-in for MiniCheck: looks each pair up in the Colab scores file."""

    def __init__(self, table: pd.DataFrame) -> None:
        self.scores: dict[tuple[str, str], float] = {}
        for row in table.itertuples(index=False):
            self.scores[(row.doc_sha256, row.claim)] = float(row.prob)

    def score(self, document: str, claims: list[str]) -> list[float]:
        key = doc_key(document)
        out = []
        for claim in claims:
            if (key, claim) not in self.scores:
                raise KeyError(
                    f"no MiniCheck score for the claim {claim!r}: the letter is newer than "
                    "the Colab scores file; rerun notebooks/07_eval.ipynb (DEC-09: the "
                    "evaluation stops rather than skip the model check)"
                )
            out.append(self.scores[(key, claim)])
        return out


def scores_path(cfg: dict[str, Any]) -> Path:
    """artifacts/eval/minicheck_scores.parquet (artifact_dir follows the env override, so
    the Colab run and the laptop find it in their own artefact folders)."""
    return Path(cfg["paths"]["artifact_dir"]) / "eval" / "minicheck_scores.parquet"


def manifest_path(cfg: dict[str, Any]) -> Path:
    return scores_path(cfg).with_name("minicheck_scores_manifest.json")


def save_scores(cfg: dict[str, Any], table: pd.DataFrame, info: dict[str, Any]) -> dict[str, Any]:
    """Write the scores file and its manifest; the manifest names the exact file (sha256)
    and the checker that produced it, so a local run can refuse anything else (R1-04)."""
    out = scores_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    model_cfg = cfg["verifier"]["model_check"]
    manifest = {
        "what": "MiniCheck support probability per (grounding document, claim sentence)",
        "checker": model_cfg["checker"],
        "minicheck_model_name": model_cfg["minicheck_model_name"],
        **info,
        "n_pairs": len(table),
        "scores_sha256": sha256_file(out),
        "git_sha": git_sha(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest_path(cfg).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def checked_scores_sha256(cfg: dict[str, Any]) -> str:
    """The scores file's sha256, after checking it against its manifest (R1-04).

    Raises if the file is not the one the manifest describes, or if the manifest's
    checker or MiniCheck model differs from the config: scores from another checkpoint
    must never be read as this verifier's.
    """
    manifest = json.loads(manifest_path(cfg).read_text(encoding="utf-8"))
    actual = sha256_file(scores_path(cfg))
    if actual != manifest["scores_sha256"]:
        raise ValueError("minicheck_scores.parquet is not the file its manifest describes")
    model_cfg = cfg["verifier"]["model_check"]
    expected = (model_cfg["checker"], model_cfg["minicheck_model_name"])
    if (manifest["checker"], manifest["minicheck_model_name"]) != expected:
        raise ValueError(
            f"the scores come from {manifest['minicheck_model_name']!r}, not {expected}"
        )
    return actual


def offline_checker(cfg: dict[str, Any], ctx: RuleContext) -> ModelChecker:
    """The model check with the config's theta, answered from the checked scores file."""
    checked_scores_sha256(cfg)
    table = pd.read_parquet(scores_path(cfg))
    return ModelChecker(cfg["verifier"]["model_check"], ctx.cues, ctx.tax, PrecomputedScorer(table))


def current_folder(cfg: dict[str, Any], key: str) -> Path:
    """artifacts/inject/<CURRENT.json[key]>, e.g. key "inject" (dev) or "inject_test"."""
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    if key not in current:
        raise FileNotFoundError(f"CURRENT.json has no {key!r}: build that injection set first")
    return artifact_dir / "inject" / current[key]


def injected_items(table: pd.DataFrame, w_by_letter: dict[str, WriterInput]) -> list[LetterItem]:
    """(injected_id, corrupted letter, w of its source letter) for each injected row.

    The source's w is the right grounding: an injection corrupts the letter, never the
    reasons the writer was given.
    """
    items = []
    for row in table.itertuples(index=False):
        letter = Letter(
            letter_text=row.letter_text, families_cited=list(row.families_cited), language="en"
        )
        items.append((row.injected_id, letter, w_by_letter[row.source_letter_id]))
    return items


def scoring_sets(cfg: dict[str, Any]) -> dict[str, list[LetterItem]]:
    """The four letter sets of the module doc, each as (id, letter, w)."""
    natural = natural_letters_with_inputs(cfg)
    w_by_letter = {row["letter_id"]: w for row, _, w in natural}
    sets: dict[str, list[LetterItem]] = {"natural_dev": [], "natural_eval": []}
    for row, letter, w in natural:
        sets[f"natural_{row['partition']}"].append((row["letter_id"], letter, w))
    dev = pd.read_parquet(current_folder(cfg, "inject") / "dev.parquet")
    sets["dev_injections"] = injected_items(dev, w_by_letter)
    candidates = pd.read_parquet(current_folder(cfg, "inject_test") / "test_candidates.parquet")
    sets["test_candidates"] = injected_items(candidates, w_by_letter)
    return sets


def scoring_inputs(cfg: dict[str, Any]) -> dict[str, Path]:
    """The files the scores were computed from, hashed into the scores manifest."""
    inputs = {}
    for writer, folder in letters_folders(cfg).items():
        inputs[f"letters_{writer}.jsonl"] = folder / "letters.jsonl"
    inputs["dev.parquet"] = current_folder(cfg, "inject") / "dev.parquet"
    test_file = current_folder(cfg, "inject_test") / "test_candidates.parquet"
    inputs["test_candidates.parquet"] = test_file
    return inputs


def run_scoring(cfg: dict[str, Any]) -> dict[str, Any]:
    """Colab only: score every claim sentence of the four sets with MiniCheck and save.

    Writes artifacts/eval/minicheck_scores.parquet and minicheck_scores_manifest.json.
    """
    # Imported here: only this Colab command needs MiniCheck (DEC-09).
    from verireason.verifier.model_check import make_model_checker

    ctx = load_rule_context(cfg)
    checker = make_model_checker(cfg, ctx.cues, ctx.tax)
    recorder = RecordingScorer(checker.scorer)
    checker.scorer = recorder
    counts = {}
    for name, items in scoring_sets(cfg).items():
        for _, letter, w in items:
            checker.check(letter, w)
        counts[name] = len(items)
    inputs = {name: sha256_file(path) for name, path in scoring_inputs(cfg).items()}
    return save_scores(cfg, recorder.table(), {"n_letters_by_set": counts, "inputs": inputs})


def check_coverage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Local: load the scores brought back from Colab and count, per set, the letters
    whose every claim has a score. Anything missing must be rescored before Step 7 runs.
    """
    ctx = load_rule_context(cfg)
    checker = offline_checker(cfg, ctx)
    report: dict[str, Any] = {"scores_file": str(scores_path(cfg))}
    for name, items in scoring_sets(cfg).items():
        missing = []
        for item_id, letter, w in items:
            try:
                checker.check(letter, w)
            except KeyError:
                missing.append(item_id)
        report[name] = {"n_letters": len(items), "n_missing": len(missing)}
    report["complete"] = all(report[name]["n_missing"] == 0 for name in SCORE_SETS)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniCheck scores for Step 7 (offline).")
    parser.add_argument("--config", default="configs/default.yaml")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--score", action="store_true", help="Colab: compute and save scores")
    action.add_argument("--check", action="store_true", help="local: coverage of the scores")
    args = parser.parse_args()
    from verireason.config import load_config

    cfg = load_config(args.config)
    result = run_scoring(cfg) if args.score else check_coverage(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
