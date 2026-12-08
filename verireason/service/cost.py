"""The §8.5 per-letter cost formula, shared by the service (audit cost_inr) and the bench.

Its own module so that the service does not import the benchmark CLI (review R1-08).
"""

from typing import Any


def letter_cost_inr(
    tokens_in: int, tokens_out: int, writer_pricing: dict[str, Any], pricing: dict[str, Any]
) -> float | None:
    """List-price INR for one letter's tokens, or None while any price is PENDING (null).

    cost = (tokens_in * price_in + tokens_out * price_out) / 1e6 * usd_inr, prices in USD
    per 1M tokens (DEC-13). Never a guess: a null price gives a null cost.
    """
    price_in = writer_pricing.get("price_in_usd_per_1m")
    price_out = writer_pricing.get("price_out_usd_per_1m")
    usd_inr = pricing.get("usd_inr")
    if price_in is None or price_out is None or usd_inr is None:
        return None
    return (tokens_in * price_in + tokens_out * price_out) / 1e6 * usd_inr
