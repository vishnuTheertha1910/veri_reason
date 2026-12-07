"""Tests for verireason.writer.llm_client (BUILD_PLAN Task 5.2).

No network: every test plugs an httpx.MockTransport into the real openai SDK, so the
SDK's own parsing and exceptions (RateLimitError, APITimeoutError) are exercised.
A fake clock makes backoff and throttle waits instant and checkable.
"""

import json

import httpx
import openai
import pytest

from verireason.writer.llm_client import (
    LLMClient,
    api_key_from_env,
    validate_provider,
)

GOOD_LETTER = {"letter_text": "Dear Applicant, ...", "families_cited": ["x"], "language": "en"}
WRITER_CFG = {
    "temperature": 0.2,
    "max_retries": 4,
    "backoff_base_s": 1,
    "timeout_s": 60,
}
MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "{}"}]


def provider(**limits) -> dict:
    cfg = {
        "base_url": "http://fake.example/v1",
        "key_env": "FAKE_API_KEY",
        "model": "fake-model",
        "max_tokens": 1200,
        "reasoning_effort": "low",
        "rpm": None,
        "tpm": None,
    }
    cfg.update(limits)
    return cfg


class FakeClock:
    """Time that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def completion(content: str, tokens_in: int = 100, tokens_out: int = 50) -> httpx.Response:
    body = {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "fake-model-2026",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    }
    return httpx.Response(200, json=body)


def rate_limited() -> httpx.Response:
    return httpx.Response(429, json={"error": {"message": "rate limit"}})


def make_client(responses: list, provider_cfg: dict | None = None):
    """A client whose transport returns `responses` in order (an exception is raised).

    Returns (client, fake clock, list of request bodies the SDK sent).
    """
    queue = list(responses)
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    fake = FakeClock()
    client = LLMClient(
        provider_cfg or provider(),
        WRITER_CFG,
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=fake.sleep,
        clock=fake.clock,
    )
    return client, fake, sent


def test_success_records_tokens_model_and_request_settings():
    client, fake, sent = make_client([completion(json.dumps(GOOD_LETTER), 120, 80)])
    result = client.generate(MESSAGES)
    assert result.error is None
    assert result.letter.families_cited == ["x"]
    assert (result.tokens_in, result.tokens_out, result.n_calls) == (120, 80, 1)
    assert result.model_id == "fake-model-2026"  # what the provider reports
    assert result.finish_reason == "stop"
    body = sent[0]
    assert body["model"] == "fake-model"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 1200  # the provider's own cap (CR-02)
    assert body["reasoning_effort"] == "low"
    assert result.tokens_estimated is False
    assert body["response_format"]["type"] == "json_schema"
    assert fake.sleeps == []


def test_429_then_success_backs_off_once():
    client, fake, _ = make_client([rate_limited(), completion(json.dumps(GOOD_LETTER))])
    result = client.generate(MESSAGES)
    assert result.error is None
    assert result.n_calls == 2
    assert fake.sleeps == [1]
    assert (result.tokens_in, result.tokens_out) == (100, 50)  # the 429 used no tokens


def test_429_every_time_gives_up_after_max_retries():
    client, fake, _ = make_client([rate_limited() for _ in range(5)])
    result = client.generate(MESSAGES)
    assert result.error == "rate_limited"
    assert result.letter is None
    assert result.n_calls == 5  # first call + max_retries (4)
    assert fake.sleeps == [1, 2, 4, 8]


def test_malformed_twice_gives_malformed_output_and_counts_both_calls():
    responses = [completion("not json", 100, 30), completion('{"a": 1}', 100, 40)]
    client, fake, _ = make_client(responses)
    result = client.generate(MESSAGES)
    assert result.error == "malformed_output"
    assert result.letter is None
    assert result.n_calls == 2
    assert (result.tokens_in, result.tokens_out) == (200, 70)
    assert result.raw_text == '{"a": 1}'
    assert fake.sleeps == []


def test_malformed_once_then_valid_is_kept():
    client, _, sent = make_client([completion("{bad"), completion(json.dumps(GOOD_LETTER))])
    result = client.generate(MESSAGES)
    assert result.error is None
    assert result.n_calls == 2
    assert sent[0]["messages"] == sent[1]["messages"]  # same prompt on the retry


def schema_rejected(text: str = "") -> httpx.Response:
    """Groq's answer when its own output fails the json_schema (seen in Step 5)."""
    error = {
        "message": "Failed to validate JSON.",
        "type": "invalid_request_error",
        "code": "json_validate_failed",
        "failed_generation": text,
    }
    return httpx.Response(400, json={"error": error})


CAP_HIT = "max completion tokens reached before generating a valid document"


def test_server_side_schema_failure_twice_is_malformed_output():
    client, _, _ = make_client([schema_rejected(), schema_rejected("cut off")])
    result = client.generate(MESSAGES)
    assert result.error == "malformed_output"
    assert result.n_calls == 2
    assert result.raw_text == "cut off"
    assert result.finish_reason is None  # "cut off" is not Groq's cap-hit text


def test_groq_cap_hit_400_is_length_and_charged_an_estimate():
    """Step 5 real call 3. No usage returned: charge tokens_in + max_tokens per call."""
    client, _, _ = make_client([schema_rejected(CAP_HIT), schema_rejected(CAP_HIT)])
    result = client.generate(MESSAGES)
    assert result.error == "malformed_output"
    assert result.finish_reason == "length"
    assert result.tokens_estimated is True
    # fresh client, no cached row: tokens_in falls back to max_tokens (over-count)
    assert (result.tokens_in, result.tokens_out) == (2 * 1200, 2 * 1200)


def test_groq_empty_failed_generation_400_is_length():
    """Step 5 real call 2: a 400 with empty failed_generation is a cap hit."""
    client, _, _ = make_client([schema_rejected(""), schema_rejected("")])
    result = client.generate(MESSAGES)
    assert result.finish_reason == "length"
    assert result.tokens_estimated is True


def test_estimate_uses_the_cached_rows_tokens_in():
    client, _, _ = make_client([schema_rejected(CAP_HIT), schema_rejected(CAP_HIT)])
    result = client.generate(MESSAGES, cached_tokens_in=616)
    assert (result.tokens_in, result.tokens_out) == (2 * 616, 2 * 1200)


def test_estimate_prefers_the_clients_last_measured_tokens_in():
    responses = [completion(json.dumps(GOOD_LETTER), 500, 300), schema_rejected(CAP_HIT)]
    responses.append(completion(json.dumps(GOOD_LETTER), 500, 300))
    client, _, _ = make_client(responses)
    client.generate(MESSAGES)
    result = client.generate(MESSAGES, cached_tokens_in=616)
    assert result.error is None
    assert result.tokens_estimated is True
    assert (result.tokens_in, result.tokens_out) == (500 + 500, 1200 + 300)


def test_estimated_tokens_count_in_the_throttle():
    """A 400 is charged 1200 + 1200; a retry of that size would pass tpm 2500, so it waits."""
    responses = [schema_rejected(CAP_HIT), completion(json.dumps(GOOD_LETTER), 100, 50)]
    client, fake, _ = make_client(responses, provider(tpm=2500))
    client.generate(MESSAGES)
    assert fake.sleeps == [60.0]


def test_server_side_schema_failure_then_valid_is_kept():
    client, _, _ = make_client([schema_rejected(), completion(json.dumps(GOOD_LETTER))])
    result = client.generate(MESSAGES)
    assert result.error is None
    assert result.n_calls == 2


def test_other_bad_requests_are_raised():
    bad = httpx.Response(400, json={"error": {"message": "unknown model", "code": "other"}})
    client, _, _ = make_client([bad])
    with pytest.raises(openai.BadRequestError):
        client.generate(MESSAGES)


def test_hidden_reasoning_tokens_are_counted():
    """Gemini: completion_tokens 0 but total_tokens includes the thinking (Step 5 smoke)."""
    response = completion(json.dumps(GOOD_LETTER))
    body = json.loads(response.content)
    body["usage"] = {"prompt_tokens": 511, "completion_tokens": 0, "total_tokens": 896}
    client, _, _ = make_client([httpx.Response(200, json=body)])
    result = client.generate(MESSAGES)
    assert (result.tokens_in, result.tokens_out) == (511, 385)


def length_cut() -> httpx.Response:
    """Gemini's cap hit: a 200 with finish_reason "length" and cut-off JSON."""
    response = completion('{"letter_text": "Dear Appl', 500, 1200)
    body = json.loads(response.content)
    body["choices"][0]["finish_reason"] = "length"
    return httpx.Response(200, json=body)


def test_gemini_length_then_valid_still_counts_the_truncation():
    """Review R1-01: the retry's "stop" must not erase the first call's truncation."""
    client, _, _ = make_client([length_cut(), completion(json.dumps(GOOD_LETTER))])
    result = client.generate(MESSAGES)
    assert result.error is None
    assert result.finish_reason == "stop"  # the final call's
    assert result.n_truncated_calls == 1


def test_gemini_length_twice_is_malformed_with_final_length():
    client, _, _ = make_client([length_cut(), length_cut()])
    result = client.generate(MESSAGES)
    assert result.error == "malformed_output"
    assert result.finish_reason == "length"
    assert result.n_truncated_calls == 2


def test_groq_cap_hit_then_valid_still_counts_the_truncation():
    client, _, _ = make_client([schema_rejected(CAP_HIT), completion(json.dumps(GOOD_LETTER))])
    result = client.generate(MESSAGES)
    assert result.error is None
    assert result.n_truncated_calls == 1


def test_non_cap_schema_failure_is_not_a_truncation():
    client, _, _ = make_client([schema_rejected("bad"), completion(json.dumps(GOOD_LETTER))])
    assert client.generate(MESSAGES).n_truncated_calls == 0


def test_a_429_counts_against_rpm():
    """Review R1-03: a refused call is still a request in the provider's minute."""
    responses = [rate_limited(), completion(json.dumps(GOOD_LETTER))]
    responses.append(completion(json.dumps(GOOD_LETTER)))
    client, fake, _ = make_client(responses, provider(rpm=2))
    client.generate(MESSAGES)  # 429 at t=1000, backoff 1 s, success at t=1001
    client.generate(MESSAGES)  # 2 requests in the window: wait until t=1060
    assert fake.sleeps == [1, 59.0]


def test_timeout_is_passed_to_the_sdk():
    client, _, _ = make_client([])
    assert client.client.timeout == WRITER_CFG["timeout_s"]


def server_error(status: int = 503) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": "unavailable"}})


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_5xx_then_success_backs_off_once(status):
    """A real Gemini 503 crashed a 400-letter run: transient 5xx are retried like 429."""
    client, fake, _ = make_client([server_error(status), completion(json.dumps(GOOD_LETTER))])
    result = client.generate(MESSAGES)
    assert result.error is None
    assert result.n_calls == 2
    assert fake.sleeps == [1]


def test_5xx_every_time_gives_server_error_after_max_retries():
    client, fake, _ = make_client([server_error() for _ in range(5)])
    result = client.generate(MESSAGES)
    assert result.error == "server_error"
    assert result.letter is None
    assert result.n_calls == 5
    assert fake.sleeps == [1, 2, 4, 8]


def test_429_and_503_share_one_retry_count():
    responses = [rate_limited(), server_error(), rate_limited(), server_error(), server_error()]
    client, fake, _ = make_client(responses)
    result = client.generate(MESSAGES)
    assert result.error == "server_error"  # named after the last refusal
    assert fake.sleeps == [1, 2, 4, 8]


def test_other_5xx_is_raised():
    client, _, _ = make_client([server_error(501)])
    with pytest.raises(openai.InternalServerError):
        client.generate(MESSAGES)


def test_timeout_gives_timeout_without_retry():
    client, fake, _ = make_client([httpx.ReadTimeout("slow")])
    result = client.generate(MESSAGES)
    assert result.error == "timeout"
    assert result.n_calls == 1
    assert fake.sleeps == []


def test_other_api_errors_are_raised():
    client, _, _ = make_client([httpx.Response(401, json={"error": {"message": "bad key"}})])
    with pytest.raises(openai.AuthenticationError):
        client.generate(MESSAGES)


def test_throttle_waits_for_rpm():
    responses = [completion(json.dumps(GOOD_LETTER)) for _ in range(3)]
    client, fake, _ = make_client(responses, provider(rpm=2))
    for _ in range(3):
        client.generate(MESSAGES)
    assert fake.sleeps == [60.0]  # the third call waits until the first leaves the window


def test_throttle_waits_for_tpm():
    responses = [completion(json.dumps(GOOD_LETTER), 40, 20) for _ in range(2)]
    client, fake, _ = make_client(responses, provider(tpm=100))
    client.generate(MESSAGES)
    client.generate(MESSAGES)
    assert fake.sleeps == [60.0]  # 60 used + 60 expected > 100


@pytest.mark.parametrize("model", [None, "", "gemini-3.5-flash-preview-09-2026", "x-Preview"])
def test_missing_or_preview_model_is_rejected(model):
    with pytest.raises(ValueError):
        validate_provider(provider(model=model))


def test_production_model_is_accepted():
    validate_provider(provider(model="openai/gpt-oss-120b"))


def test_dotenv_key_overrides_a_stale_environment_key(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "stale-invalid")
    dotenv = tmp_path / ".env"
    dotenv.write_text("FAKE_API_KEY=fresh-from-dotenv\n", encoding="utf-8")
    assert api_key_from_env(provider(), dotenv) == "fresh-from-dotenv"


def test_missing_key_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FAKE_API_KEY"):
        api_key_from_env(provider(), tmp_path / "absent.env")
