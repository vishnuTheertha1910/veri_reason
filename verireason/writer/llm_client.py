"""One LLM client for both API writers, Gemini and Groq (ARCHITECTURE C13, DEC-08 = B).

Why one client: both providers serve an OpenAI-compatible endpoint, so the `openai` SDK
talks to both and only base_url, model, key env var and limits differ (all in
configs/default.yaml). Two writers, one code path, one set of tests.

What it adds on top of the SDK (the SDK's own retries are switched off, max_retries=0,
so every retry is ours, counted and logged):
- a client-side throttle at the provider's requests and tokens per minute, so a batch
  stays under the free-tier limits instead of hitting them;
- HTTP 429, and the transient server errors 500/502/503/504: exponential backoff
  1, 2, 4, 8 s (writer.max_retries, one shared count), then error="rate_limited" or
  error="server_error" (a Gemini 503 crashed a real 400-letter run before this);
- bad JSON or a schema mismatch: one retry with the same prompt, then
  error="malformed_output";
- timeout (writer.timeout_s): error="timeout", no retry;
- token usage and latency summed over every call made for the letter, because every
  call spends quota;
- per-provider max_tokens and reasoning_effort (CR-02): both writers are reasoning
  models whose hidden reasoning counts against max_tokens, so 400 left no room for the
  letter. max_tokens is a cost cap, not the length limit (that is prompt rule 8).
Any other API error (401, other 4xx and 5xx) is raised: it needs a person, not a retry.
"""

import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from verireason.service.schemas import Letter
from verireason.writer.prompts import LETTER_JSON_SCHEMA

REPO_ROOT = Path(__file__).resolve().parents[2]
MALFORMED_ATTEMPTS = 2  # the first call plus "one retry with the same prompt" (C13)
# Groq's failed_generation text when the output hit max_tokens (Step 5 real call 3).
GROQ_CAP_HIT = "max completion tokens reached"
WINDOW_S = 60.0  # rpm and tpm are per-minute limits

# 429 = too many requests; 500/502/503/504 = the provider is briefly down or overloaded.
# All are worth waiting for; anything else is not (it would fail the same way again).
RETRYABLE_STATUS = (429, 500, 502, 503, 504)

LLMError = Literal["malformed_output", "timeout", "rate_limited", "server_error"]


class LLMResult(BaseModel):
    """What one generate() call produced (C13 LLMResult), plus what the stats need.

    letter is None exactly when error is set. tokens and latency cover every API call
    made for this letter (n_calls), retries included.
    """

    raw_text: str  # the last response text, kept so a malformed output can be inspected
    letter: Letter | None
    model_id: str  # the model the provider reports, logged on every row (Task 5.4)
    tokens_in: int
    tokens_out: int  # every output token billed, hidden reasoning included
    latency_ms: float  # time spent inside API calls; throttle and backoff waits excluded
    n_calls: int
    # The FINAL call's finish_reason; "length" = max_tokens cut it (both providers).
    finish_reason: str | None
    error: LLMError | None
    tokens_estimated: bool = False  # True if a Groq 400 was charged an estimate (CR-02)
    # Calls cut by max_tokens, counted per call, so a truncation that a retry recovered
    # is not lost when finish_reason is overwritten (Step 5 review R1-01).
    n_truncated_calls: int = 0


def api_key_from_env(provider_cfg: dict[str, Any], dotenv_path: Path | None = None) -> str:
    """Read the provider's API key, with the repo's .env taking precedence.

    override=True: a stale, invalid GROQ_API_KEY was found in the Windows user
    environment (Step 0), and without override it silently beats the valid key in .env.
    This is simpler than asking every run to unset the variable (PowerShell has no
    `env -u`). On Colab there is no .env, so the Secrets-panel variable is used as is.
    The key is returned, never printed.
    """
    load_dotenv(dotenv_path or REPO_ROOT / ".env", override=True)
    key = os.environ.get(provider_cfg["key_env"])
    if not key:
        raise RuntimeError(f"{provider_cfg['key_env']} is not set; put it in .env")
    return key


def make_openai_client(
    provider_cfg: dict[str, Any],
    api_key: str,
    timeout_s: float | None = None,
    http_client: httpx.Client | None = None,
) -> OpenAI:
    """The SDK client for one provider. max_retries=0: retries are ours (see module doc).

    http_client lets the tests plug in an httpx.MockTransport, so the real SDK parsing
    and the real SDK exceptions are exercised without any network call.
    """
    return OpenAI(
        base_url=provider_cfg["base_url"],
        api_key=api_key,
        max_retries=0,
        timeout=timeout_s,
        http_client=http_client,
    )


def validate_provider(provider_cfg: dict[str, Any]) -> None:
    """Refuse a missing or preview model ID (Task 5.4).

    Preview models can change or disappear without notice (Groq retired
    llama-3.3-70b-versatile between planning and Task 0.5), and the letters of one
    writer must all come from one stable model.
    """
    model = provider_cfg.get("model")
    if not model:
        raise ValueError("writer provider has no model ID in configs/default.yaml")
    if "preview" in model.lower():
        raise ValueError(f"model {model!r} is a preview model; use a production model ID")


def schema_failure_text(err: openai.BadRequestError) -> str | None:
    """The rejected text if a 400 is a server-side schema failure, else None.

    Groq validates json_schema output itself and answers 400 with code
    "json_validate_failed" (and the text in "failed_generation") instead of returning
    the bad JSON. Seen on the first Step 5 smoke call.
    """
    body = err.body if isinstance(err.body, dict) else {}
    if body.get("code") != "json_validate_failed":
        return None
    return body.get("failed_generation") or ""


def parse_letter(text: str) -> Letter | None:
    """The Letter in a response, or None if it is not valid JSON matching the schema."""
    try:
        return Letter.model_validate_json(text)
    except ValidationError:
        return None


class LLMClient:
    """Generate letters from one provider, within its limits (C13)."""

    def __init__(
        self,
        provider_cfg: dict[str, Any],
        writer_cfg: dict[str, Any],
        api_key: str,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """sleep and clock are injectable so the tests run the backoff and throttle
        logic in zero real time."""
        validate_provider(provider_cfg)
        self.provider_cfg = provider_cfg
        self.writer_cfg = writer_cfg
        self.client = make_openai_client(
            provider_cfg, api_key, writer_cfg["timeout_s"], http_client
        )
        self.sleep = sleep
        self.clock = clock
        self.window: deque[tuple[float, int]] = deque()  # (call start, tokens) in last 60 s
        self.expected_tokens = 0  # tokens of the last answered call: the next one's estimate
        self.last_tokens_in: int | None = None  # last measured prompt size (CR-02 estimate)

    def wait_for_capacity(self) -> None:
        """Sleep until one more call fits the provider's rpm and tpm (null = no limit).

        The token check uses the last call's size as the estimate for the next one,
        because letters are all of similar length and the real size is only known after.
        """
        rpm = self.provider_cfg.get("rpm")
        tpm = self.provider_cfg.get("tpm")
        while True:
            now = self.clock()
            while self.window and self.window[0][0] <= now - WINDOW_S:
                self.window.popleft()
            if not self.window:
                return
            used_tokens = sum(tokens for _, tokens in self.window)
            requests_ok = rpm is None or len(self.window) < rpm
            tokens_ok = tpm is None or used_tokens + self.expected_tokens <= tpm
            if requests_ok and tokens_ok:
                return
            self.sleep(self.window[0][0] + WINDOW_S - now)

    def estimated_tokens_in(self, cached_tokens_in: int | None) -> int:
        """Prompt size to charge for a call that reported no usage (CR-02).

        First available of: this client's last measured tokens_in; the last cached row's
        tokens_in (passed in by generate_batch); else max_tokens, a deliberate over-count
        so the first call of a fresh cache is never charged 0. Over-counting only makes
        the daily stop pause early, which is the safe direction.
        """
        if self.last_tokens_in is not None:
            return self.last_tokens_in
        if cached_tokens_in is not None:
            return cached_tokens_in
        return self.provider_cfg["max_tokens"]

    def call_api(self, messages: list[dict[str, str]]) -> Any:
        """One chat call with this provider's settings (CR-02: its own cap and effort)."""
        return self.client.chat.completions.create(
            model=self.provider_cfg["model"],
            messages=messages,
            temperature=self.writer_cfg["temperature"],
            max_tokens=self.provider_cfg["max_tokens"],
            reasoning_effort=self.provider_cfg["reasoning_effort"],
            response_format={"type": "json_schema", "json_schema": LETTER_JSON_SCHEMA},
        )

    def charge(self, tally: "CallTally", start: float, tokens_in: int, tokens_out: int) -> None:
        """Add one call's tokens to the letter's totals and to the throttle window."""
        tally.tokens_in += tokens_in
        tally.tokens_out += tokens_out
        self.window.append((start, tokens_in + tokens_out))
        self.expected_tokens = tokens_in + tokens_out

    def record_schema_400(
        self, tally: "CallTally", start: float, rejected_text: str, cached_tokens_in: int | None
    ) -> None:
        """Account for a Groq 400 json_validate_failed: the provider refused its own output.

        A cap hit says so, or leaves failed_generation empty (Step 5 real calls 3 and 2):
        both are truncation, like Gemini's finish_reason="length". No usage is returned,
        so the call is charged tokens_in + max_tokens and flagged as an estimate (CR-02).
        """
        tally.latency_ms += (self.clock() - start) * 1000
        tally.raw_text = rejected_text
        if rejected_text == "" or rejected_text.startswith(GROQ_CAP_HIT):
            tally.finish_reason = "length"
            tally.n_truncated_calls += 1
        else:
            tally.finish_reason = None
        estimate_in = self.estimated_tokens_in(cached_tokens_in)
        self.charge(tally, start, estimate_in, self.provider_cfg["max_tokens"])
        tally.tokens_estimated = True

    def record_completion(self, tally: "CallTally", start: float, completion: Any) -> Letter | None:
        """Account for an answered call and return its Letter, or None if malformed."""
        tally.latency_ms += (self.clock() - start) * 1000
        usage = completion.usage
        tokens_in = usage.prompt_tokens if usage else 0
        # total - prompt, not completion_tokens: Gemini leaves its hidden thinking tokens
        # out of completion_tokens but counts them in total_tokens (Step 5 smoke:
        # completion 0, total 896, prompt 511). Every one of them uses quota.
        tokens_out = usage.total_tokens - usage.prompt_tokens if usage else 0
        self.charge(tally, start, tokens_in, tokens_out)
        self.last_tokens_in = tokens_in
        tally.model_id = completion.model or tally.model_id
        choice = completion.choices[0]
        tally.raw_text = choice.message.content or ""
        tally.finish_reason = choice.finish_reason
        if choice.finish_reason == "length":
            tally.n_truncated_calls += 1
        return parse_letter(tally.raw_text)

    def generate(
        self, messages: list[dict[str, str]], cached_tokens_in: int | None = None
    ) -> LLMResult:
        """One letter: call, classify the answer, then retry or return (C13).

        429 or 500/502/503/504 -> back off and retry (up to max_retries, one shared
        count); timeout -> give up; a malformed
        answer (bad JSON, or Groq's schema 400) -> one retry with the same prompt.
        cached_tokens_in is the last cached row's tokens_in for this writer, used only to
        estimate the cost of a Groq 400 before this client has measured anything.
        """
        tally = CallTally(model_id=self.provider_cfg["model"])
        n_retried = n_malformed = 0
        while True:
            self.wait_for_capacity()
            start = self.clock()
            tally.n_calls += 1
            try:
                completion = self.call_api(messages)
            except (openai.RateLimitError, openai.InternalServerError) as err:
                if err.status_code not in RETRYABLE_STATUS:
                    raise
                tally.latency_ms += (self.clock() - start) * 1000
                self.window.append((start, 0))  # a refused call still counts as a request
                if n_retried == self.writer_cfg["max_retries"]:
                    error = "rate_limited" if err.status_code == 429 else "server_error"
                    return tally.result(None, error)
                self.sleep(self.writer_cfg["backoff_base_s"] * 2**n_retried)
                n_retried += 1
                continue
            except openai.APITimeoutError:
                tally.latency_ms += (self.clock() - start) * 1000
                return tally.result(None, "timeout")
            except openai.BadRequestError as err:
                rejected_text = schema_failure_text(err)
                if rejected_text is None:
                    raise
                self.record_schema_400(tally, start, rejected_text, cached_tokens_in)
                letter = None
            else:
                letter = self.record_completion(tally, start, completion)

            if letter is not None:
                return tally.result(letter, None)
            n_malformed += 1
            if n_malformed == MALFORMED_ATTEMPTS:
                return tally.result(None, "malformed_output")


@dataclass
class CallTally:
    """Running totals over every API call made for one letter (becomes the LLMResult)."""

    model_id: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    n_calls: int = 0
    n_truncated_calls: int = 0
    tokens_estimated: bool = False
    raw_text: str = ""
    finish_reason: str | None = None

    def result(self, letter: Letter | None, error: LLMError | None) -> LLMResult:
        return LLMResult(
            raw_text=self.raw_text,
            letter=letter,
            model_id=self.model_id,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            latency_ms=round(self.latency_ms, 1),
            n_calls=self.n_calls,
            finish_reason=self.finish_reason,
            error=error,
            tokens_estimated=self.tokens_estimated,
            n_truncated_calls=self.n_truncated_calls,
        )
