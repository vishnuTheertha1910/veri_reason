"""The model check: is each claim sentence supported by what we told the writer? (C15, §6.3)

Why a second check after the rules: rules see words, not meaning. "Your income may have
played a minor role" names the right reason with no banned word, yet it weakens a main
reason into a minor one. A grounding model (MiniCheck) reads the sentence against a
document and returns the probability that the document supports it.

DEC-09 = C, offline only: MiniCheck needs torch and transformers (the `nli` extra). It
runs in Steps 6-7 evaluation on Colab, never in the service. No module under
verireason/service/ may import this file (tests/test_model_check.py checks the import
graph), and the README states that the online guarantee is rules only. If the checker
cannot load, an evaluation run STOPS: silently skipping it would understate recall.

What is scored (§6.3, R1-03): only claim sentences (text.is_claim_sentence). Courtesy
sentences are not scored, because a grounding model would call "Thank you for your
interest" unsupported and fail every letter.

The document is rendered from WriterInput alone, deterministically: one sentence per
reason ("A main factor in the assessment was {label}."), the allowed tips verbatim, and
the fixed facts every letter may state (the decision and the grievance contact).

Run (Colab, with the nli extra):
    python -m verireason.verifier.model_check --bench 50 --config configs/default.yaml
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Protocol

from verireason.config import load_config
from verireason.reasons.taxonomy import Taxonomy
from verireason.service.schemas import Letter, ModelCheckResult, WriterInput
from verireason.verifier.rules import load_rule_context
from verireason.verifier.text import Cues, is_claim_sentence, sentences
from verireason.verifier.verify import natural_letters_with_inputs

GROUNDING_DECISION = (
    "{lender_name} has declined the loan application with reference {application_ref}."
)
GROUNDING_REASON = "A main factor in the assessment was {label}."
GROUNDING_GRIEVANCE = (
    "The applicant may ask about or challenge this decision by contacting {grievance_contact}."
)


class Scorer(Protocol):
    """Anything that gives one support probability per claim, given one document.

    The real one wraps MiniCheck; the tests pass a fake, so the logic around the model
    is tested without torch.
    """

    def score(self, document: str, claims: list[str]) -> list[float]: ...


class MiniCheckScorer:
    """MiniCheck-Flan-T5-Large through the `nli` extra (pyproject, pinned commit).

    The import is inside __init__, so importing this module never needs torch. A
    missing extra raises: an offline evaluation must stop, not skip (DEC-09 = C).
    The call follows the MiniCheck README (`MiniCheck(model_name=...)`, then
    `score(docs=[...], claims=[...])` returning labels and probabilities); the Colab run
    of `pytest -m nli` is what confirms it against the pinned commit.
    """

    def __init__(self, model_name: str) -> None:
        try:
            from minicheck.minicheck import MiniCheck
        except ImportError as err:
            raise RuntimeError(
                'the model check needs the nli extra: pip install -e ".[nli]" '
                "(offline evaluation stops rather than skip the check, DEC-09)"
            ) from err
        self.model = MiniCheck(model_name=model_name)

    def score(self, document: str, claims: list[str]) -> list[float]:
        """One support probability per claim, all against the same document."""
        _, probabilities, _, _ = self.model.score(docs=[document] * len(claims), claims=claims)
        return [float(p) for p in probabilities]


def render_grounding(w: WriterInput) -> str:
    """The document every claim is checked against, built from WriterInput only (§6.3)."""
    lines = [
        GROUNDING_DECISION.format(lender_name=w.lender_name, application_ref=w.application_ref)
    ]
    for reason in w.reasons:
        lines.append(GROUNDING_REASON.format(label=reason.label))
    for reason in w.reasons:
        lines.extend(reason.allowed_tips)
    lines.append(GROUNDING_GRIEVANCE.format(grievance_contact=w.grievance_contact))
    return " ".join(lines)


class ModelChecker:
    """Scores a letter's claim sentences; fails it if any is below theta (§6.3)."""

    def __init__(
        self, model_check_cfg: dict[str, Any], cues: Cues, tax: Taxonomy, scorer: Scorer
    ) -> None:
        self.name = model_check_cfg["checker"]
        self.theta = model_check_cfg["theta"]
        self.cues = cues
        self.tax = tax
        self.scorer = scorer

    def check(self, letter: Letter, w: WriterInput) -> ModelCheckResult:
        """Score the claim sentences of one letter.

        A letter with no claim sentence passes with min_support_prob 1.0: there is
        nothing to support (it would still fail rule R1 for naming no reason).
        """
        start = time.perf_counter()
        claims = []
        for sentence in sentences(letter.letter_text):
            if is_claim_sentence(sentence, self.cues, self.tax):
                claims.append(sentence)
        probabilities = self.scorer.score(render_grounding(w), claims) if claims else []
        unsupported = []
        for claim, probability in zip(claims, probabilities, strict=True):
            if probability < self.theta:
                unsupported.append(claim)
        return ModelCheckResult(
            checker=self.name,
            passed=not unsupported,
            min_support_prob=min(probabilities, default=1.0),
            unsupported_sentences=unsupported,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )


def make_model_checker(cfg: dict[str, Any], cues: Cues, tax: Taxonomy) -> ModelChecker:
    """The real checker (MiniCheck), for offline evaluation runs only."""
    model_check_cfg = cfg["verifier"]["model_check"]
    scorer = MiniCheckScorer(model_check_cfg["minicheck_model_name"])
    return ModelChecker(model_check_cfg, cues, tax, scorer)


def bench(cfg: dict[str, Any], n: int) -> dict[str, Any]:
    """Time the model check on n cached natural letters (Task 6.4).

    Offline only: this latency is NOT part of the service p95 (DEC-09 = C). The first
    letter is reported separately because it includes the model's warm-up.
    """
    ctx = load_rule_context(cfg)
    checker = make_model_checker(cfg, ctx.cues, ctx.tax)
    pairs = natural_letters_with_inputs(cfg)[:n]
    if len(pairs) < 2:
        raise ValueError(f"need at least 2 cached letters to time, found {len(pairs)}")
    latencies = [checker.check(letter, w).latency_ms for _, letter, w in pairs]
    try:
        import torch  # present only with the nli extra, which the checker already needed

        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "unknown"
    after_first = latencies[1:]
    stats = {
        "label": "offline only, not in service p95 (DEC-09 = C)",
        "checker": checker.name,
        "device": device,
        "platform": platform.platform(),
        "n_letters": len(latencies),
        "first_letter_ms": latencies[0],
        "median_ms_after_first": statistics.median(after_first),
        "max_ms_after_first": max(after_first),
    }
    # A CPU run and a GPU run write separate files, so both can be reported.
    kind = "cpu" if device in ("cpu", "unknown") else "gpu"
    out = Path(cfg["paths"]["results_dir"]) / "eval" / f"model_check_latency_{kind}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline model check (MiniCheck) benchmark.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--bench", type=int, required=True, help="number of letters to time")
    args = parser.parse_args()
    print(json.dumps(bench(load_config(args.config), args.bench), indent=2))


if __name__ == "__main__":
    main()
