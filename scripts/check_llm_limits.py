"""Task 0.5: one real call to an LLM provider, to confirm the endpoint and read its limits.

Why a script and not a snippet pasted into PowerShell: multi-line Python in PowerShell
needs here-strings that break easily, and Vishnu must re-run this later (for Gemini once
the key exists, or for a second Groq model). It lives in scripts/, not the package,
because Task 0.5 adds no package code.

It prints latency, token usage, whether `response_format` with a JSON schema is accepted,
and every `x-ratelimit-*` header. It never prints the API key. Each run costs 1 call,
or 2 if the JSON-schema call is rejected and the `json_object` fallback is tried
(BUILD_PLAN §2.1 allows <= 5 calls per provider for this task).

Run (PowerShell):
    python scripts/check_llm_limits.py --provider groq --model llama-3.3-70b-versatile
"""

import argparse
import json
import sys
import time

import openai
from openai import OpenAI

from verireason.config import load_config
from verireason.writer.llm_client import api_key_from_env, make_openai_client

# A tiny schema: we only test that the provider accepts and honours json_schema.
PING_SCHEMA = {
    "name": "ping",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    },
}
MESSAGES = [
    {"role": "system", "content": "Reply only with JSON."},
    {"role": "user", "content": 'Return {"answer": "pong"}.'},
]


def call_once(
    client: OpenAI, model: str, response_format: dict, writer_cfg: dict, provider_cfg: dict
) -> dict:
    """Make one chat call and return what we want to record (no secrets in it).

    max_tokens and reasoning_effort come from the provider's config (CR-02): both
    writer models reason first, and a smaller cap could end even this ping at "length".
    """
    start = time.perf_counter()
    raw = client.chat.completions.with_raw_response.create(
        model=model,
        messages=MESSAGES,
        temperature=writer_cfg["temperature"],
        max_tokens=provider_cfg["max_tokens"],
        reasoning_effort=provider_cfg["reasoning_effort"],
        response_format=response_format,
    )
    latency_ms = (time.perf_counter() - start) * 1000
    completion = raw.parse()
    text = completion.choices[0].message.content or ""

    try:
        parsed_ok = json.loads(text).get("answer") is not None
    except (json.JSONDecodeError, AttributeError):
        parsed_ok = False

    rate_headers = {
        name: value
        for name, value in raw.headers.items()
        if name.lower().startswith("x-ratelimit-") or name.lower() == "retry-after"
    }
    usage = completion.usage
    return {
        "status": raw.status_code,
        "model_returned": completion.model,
        "latency_ms": round(latency_ms, 1),
        "tokens_in": usage.prompt_tokens if usage else None,
        "tokens_out": usage.completion_tokens if usage else None,
        "response_text": text,
        "valid_json_with_answer": parsed_ok,
        "rate_limit_headers": rate_headers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="One LLM call per provider (Task 0.5).")
    parser.add_argument("--provider", required=True, choices=["gemini", "groq"])
    parser.add_argument("--model", required=True, help="exact model ID to test")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    provider_cfg = cfg["writer"]["providers"][args.provider]
    # Shared with the writer (Step 5): .env wins over a stale environment variable.
    try:
        api_key = api_key_from_env(provider_cfg)
    except RuntimeError as err:
        print(f"{err}. No call made.")
        sys.exit(1)

    # max_retries=0 inside: a 429 here is information about the quota, not something to hide.
    client = make_openai_client(provider_cfg, api_key)
    print(f"provider={args.provider} model={args.model} base_url={provider_cfg['base_url']}")

    attempts = [
        ("json_schema", {"type": "json_schema", "json_schema": PING_SCHEMA}),
        ("json_object", {"type": "json_object"}),
    ]
    for mode, response_format in attempts:
        try:
            result = call_once(client, args.model, response_format, cfg["writer"], provider_cfg)
        except openai.APIStatusError as err:
            # Redact in case a provider ever echoes the key in its error body.
            message = err.message.replace(api_key, "***")
            print(f"response_format={mode}: REJECTED status={err.status_code} {message}")
            # Only a 400/422 can mean "this response_format is unsupported"; a 401 or 429
            # would fail the fallback too, so stop instead of spending another call.
            if err.status_code in (400, 422):
                continue
            break
        print(f"response_format={mode}: ACCEPTED")
        print(json.dumps(result, indent=2))
        return
    print("No successful call.")
    sys.exit(1)


if __name__ == "__main__":
    main()
