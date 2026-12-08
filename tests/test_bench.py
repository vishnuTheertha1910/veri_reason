"""Tests for the benchmark math in verireason.service.bench (BUILD_PLAN Task 8.5, §8.5)."""

import pytest

from verireason.service.bench import cost_per_1000, percentiles, summarise
from verireason.service.cost import letter_cost_inr

PRICING = {
    "usd_inr": 80.0,
    "usd_inr_source_url": "https://example.test/fx",
    "groq": {
        "price_in_usd_per_1m": 0.5,
        "price_out_usd_per_1m": 2.0,
        "source_url": "https://example.test/price",
        "retrieved_on": "2026-12-08",
    },
}


def test_percentiles_on_1_to_100():
    """numpy linear interpolation: p50 of 1..100 is 50.5, p95 is 95.05."""
    out = percentiles([float(v) for v in range(1, 101)])
    assert out == {"n": 100, "p50": 50.5, "p95": 95.0}  # 95.05 rounded to 0.1 ms


def test_percentiles_of_nothing_is_none():
    assert percentiles([]) == {"n": 0, "p50": None, "p95": None}


def test_letter_cost_by_hand():
    # (1000 * 0.5 + 500 * 2.0) / 1e6 USD = 0.0015 USD = 0.12 INR at 80
    assert letter_cost_inr(1000, 500, PRICING["groq"], PRICING) == pytest.approx(0.12)


def test_letter_cost_is_none_while_any_price_is_pending():
    pending = {**PRICING["groq"], "price_out_usd_per_1m": None}
    assert letter_cost_inr(1000, 500, pending, PRICING) is None
    assert letter_cost_inr(1000, 500, PRICING["groq"], {**PRICING, "usd_inr": None}) is None


def test_cost_per_1000_counts_fallbacks_and_skips_template_rows():
    rows = [
        {"tokens_in": 1000, "tokens_out": 500},  # 0.12 INR
        {"tokens_in": 2000, "tokens_out": 1000},  # 0.24 INR, e.g. a verifier_fail fallback
        {"tokens_in": None, "tokens_out": None},  # template path: no LLM call
    ]
    out = cost_per_1000(rows, PRICING, "groq")
    assert out["n_llm_letters"] == 2
    assert out["list_price_inr_per_1000"] == pytest.approx(1000 * 0.18)
    assert out["actual_inr_per_1000"] == 0.0
    assert out["price_source_url"] == "https://example.test/price"


def test_cost_per_1000_is_null_while_pricing_is_pending():
    pending = {"usd_inr": None, "groq": {"price_in_usd_per_1m": None, "price_out_usd_per_1m": None}}
    out = cost_per_1000([{"tokens_in": 10, "tokens_out": 5}], pending, "groq")
    assert out["list_price_inr_per_1000"] is None and out["actual_inr_per_1000"] == 0.0


def test_summarise_skips_untimed_stages():
    rows = [
        {
            "latency_ms_reasons": 10.0,
            "latency_ms_writer": None,
            "latency_ms_verifier": None,
            "latency_ms_total": 12.0,
            "path_used": "template",
            "fallback_reason": None,
        }
    ]
    out = summarise([15.0], rows)
    assert out["client_wall_ms"] == {"n": 1, "p50": 15.0, "p95": 15.0}
    assert out["latency_ms_writer"]["n"] == 0
    assert out["path_used"] == {"llm": 0, "template": 1}
