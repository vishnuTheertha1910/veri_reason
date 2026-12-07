"""produce_letter(): write with the LLM, verify, fall back to the template (C16).

Why this module exists: it is the one place where the service decides which letter an
applicant receives. The rule is simple and must stay simple, because it is the
system's safety promise:

    template mode           -> the template letter
    LLM error (any)         -> the template letter, fallback_reason = the error
    LLM letter fails rules  -> the template letter, fallback_reason = "verifier_fail"
    LLM letter passes       -> the LLM letter

Rules only (DEC-09 = C): verify() is called without a model checker, so the verdict is
rules only and says so (model_check_skipped = True). A config asking for the model check
in the service is refused, because no such path exists by design.

Stored ref (CR-02): w is built with the applicant's stored letter_ref, so a fallback
template letter shows the same reference as the rejected LLM draft.
"""

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from verireason.reasons.engine import to_writer_input
from verireason.service.schemas import Letter, Reasons, Verdict
from verireason.verifier.rules import RuleContext
from verireason.verifier.verify import verify
from verireason.writer.batch import LetterClient, check_no_local_id
from verireason.writer.llm_client import LLMResult
from verireason.writer.prompts import build_messages
from verireason.writer.template import render_template


class LetterOutcome(BaseModel):
    """Which letter was sent, by which path, and why (C16)."""

    model_config = ConfigDict(extra="forbid")
    final_letter: Letter
    path_used: Literal["llm", "template"]
    fallback_reason: str | None  # None when the path is the one asked for
    llm_output: LLMResult | None
    verdict: Verdict | None  # the verdict on the LLM letter, when one was verified
    timings_ms: dict[str, float]


def elapsed_ms(start: float) -> float:
    """Milliseconds since `start` (a time.perf_counter() value), rounded to 0.1 ms."""
    return round((time.perf_counter() - start) * 1000, 1)


def produce_letter(
    r: Reasons,
    letter_ref: str,
    mode: Literal["llm", "template"],
    cfg: dict[str, Any],
    ctx: RuleContext,
    template: dict[str, Any],
    client: LetterClient | None = None,
) -> LetterOutcome:
    """The final letter for one rejected applicant (see the module doc for the rule).

    letter_ref is the applicant's stored ref; client is needed only in "llm" mode.
    """
    if cfg["verifier"]["model_check"]["in_service"]:
        raise ValueError("DEC-09 = C: the service verifies with rules only (in_service: false)")
    start = time.perf_counter()
    w = to_writer_input(r, cfg, letter_ref)
    fallback = render_template(w, template)
    if mode == "template":
        return LetterOutcome(
            final_letter=fallback,
            path_used="template",
            fallback_reason=None,
            llm_output=None,
            verdict=None,
            timings_ms={"total": elapsed_ms(start)},
        )
    if client is None:
        raise ValueError("llm mode needs a client")

    check_no_local_id(w, r)
    llm_start = time.perf_counter()
    result = client.generate(build_messages(w, cfg["writer"]["max_words"]))
    timings = {"llm": elapsed_ms(llm_start)}
    if result.error is not None or result.letter is None:
        timings["total"] = elapsed_ms(start)
        return LetterOutcome(
            final_letter=fallback,
            path_used="template",
            fallback_reason=result.error or "no_letter",
            llm_output=result,
            verdict=None,
            timings_ms=timings,
        )

    verify_start = time.perf_counter()
    verdict = verify(result.letter, w, ctx, cfg["verifier"]["version"])
    timings["verify"] = elapsed_ms(verify_start)
    timings["total"] = elapsed_ms(start)
    if verdict.passed:
        final, path, reason = result.letter, "llm", None
    else:
        final, path, reason = fallback, "template", "verifier_fail"
    return LetterOutcome(
        final_letter=final,
        path_used=path,
        fallback_reason=reason,
        llm_output=result,
        verdict=verdict,
        timings_ms=timings,
    )
