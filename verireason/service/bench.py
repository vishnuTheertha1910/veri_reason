"""Latency benchmark, cost per 1,000 letters, and template replay (ARCHITECTURE §8.5, C22).

Why it measures the RUNNING service over HTTP: the number that matters is what a caller
sees (client-side wall time), not the speed of one function. The per-stage split
(reasons / writer / verifier) is read back from each letter's audit row, which the
service timed on the server side.

Cost (DEC-13): actual cost on the free tier is 0. The list-price equivalent uses
    cost per letter (INR) = (tokens_in * price_in + tokens_out * price_out) / 1e6 * usd_inr
with prices in USD per 1M tokens from configs/default.yaml `pricing:` (each with its
source URL and date). While a price is null the cost is null, never a guess.

Runs (the service must be up, e.g. `uvicorn verireason.service.api:app`):
    python -m verireason.service.bench --n-template 200 --n-llm 0
    python -m verireason.service.bench --replay 500 --mode template
--replay only fills the audit log (for the dashboard) and never spends LLM quota: the
mode is fixed to template (R1-06).
The API key is read from VERIREASON_API_KEYS (the first key), never printed.
"""

import argparse
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from verireason.config import load_config
from verireason.data.features import apply_schema, processed_dir
from verireason.model.policy import decide
from verireason.model.train import predict_pd
from verireason.reasons.engine import load_bundle
from verireason.service.auth import API_KEYS_ENV, load_keys
from verireason.service.cost import letter_cost_inr

STAGES = ("latency_ms_reasons", "latency_ms_writer", "latency_ms_verifier", "latency_ms_total")


def percentiles(values: list[float]) -> dict[str, float | int | None]:
    """n, p50 and p95 (numpy's default linear interpolation); None when there are no values."""
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    return {
        "n": len(values),
        "p50": round(float(np.percentile(values, 50)), 1),
        "p95": round(float(np.percentile(values, 95)), 1),
    }


def cost_per_1000(
    rows: list[dict[str, Any]], pricing: dict[str, Any], writer: str
) -> dict[str, Any]:
    """Actual and list-price INR per 1,000 letters from audit rows that called the LLM.

    Every row that made an LLM call counts, fallbacks included: the call was paid for
    (§8.5). Rows without tokens (template path) are not LLM letters and are skipped.
    """
    llm_rows = [row for row in rows if row.get("tokens_in") is not None]
    list_price = None
    if llm_rows:
        costs = [
            letter_cost_inr(row["tokens_in"], row["tokens_out"], pricing[writer], pricing)
            for row in llm_rows
        ]
        if None not in costs:
            list_price = 1000 * float(np.mean(costs))
    return {
        "writer": writer,
        "n_llm_letters": len(llm_rows),
        "actual_inr_per_1000": 0.0,  # free tier (DEC-13)
        "list_price_inr_per_1000": list_price,  # null = pricing PENDING
        "price_source_url": pricing[writer].get("source_url"),
        "price_retrieved_on": pricing[writer].get("retrieved_on"),
        "usd_inr": pricing.get("usd_inr"),
        "usd_inr_source_url": pricing.get("usd_inr_source_url"),
    }


def rejected_test_ids(cfg: dict[str, Any], n: int, seed: int) -> list[str]:
    """n random REJECTED test applicants (only they get a letter), seeded.

    The decision is made with the service's own model and threshold, read the same way
    the service reads them (engine.load_bundle, ungated: the gate does not decide).
    """
    bundle = load_bundle(cfg, cfg["verifier"]["taxonomy_path"], gated=False)
    folder = processed_dir(cfg)
    schema = json.loads((folder / "feature_schema.json").read_text(encoding="utf-8"))
    rows = pd.read_parquet(folder / "test_features.parquet")
    ids = rows.pop("SK_ID_CURR").astype(str).to_numpy()
    x, _ = apply_schema(rows, schema)
    rejected = ids[decide(predict_pd(bundle.booster, x), bundle.threshold)]
    rng = np.random.default_rng(seed)
    return [str(i) for i in rng.choice(rejected, size=min(n, len(rejected)), replace=False)]


def send(client: httpx.Client, applicant_id: str, mode: str) -> tuple[float, dict[str, Any]]:
    """(client wall ms, audit row) for one POST; raises on any non-200."""
    start = time.perf_counter()
    response = client.post("/v1/letters", json={"applicant_id": applicant_id, "mode": mode})
    wall_ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    letter_id = response.json()["letter_id"]
    audit = client.get(f"/v1/letters/{letter_id}/audit")
    audit.raise_for_status()
    return wall_ms, audit.json()


def summarise(wall_ms: list[float], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Client p50/p95 plus the server-side p50/p95 of each stage that was timed."""
    out: dict[str, Any] = {"client_wall_ms": percentiles(wall_ms)}
    for stage in STAGES:
        values = [row[stage] for row in rows if row.get(stage) is not None]
        out[stage] = percentiles(values)
    out["path_used"] = {p: sum(row["path_used"] == p for row in rows) for p in ("llm", "template")}
    reasons = {row["fallback_reason"] for row in rows if row["fallback_reason"]}
    out["fallback_reasons"] = sorted(reasons)
    return out


def run_bench(base_url: str, n_template: int, n_llm: int, key: str, cfg: dict[str, Any]) -> dict:
    """Time n_template template-mode and n_llm llm-mode requests against a running service."""
    ids = rejected_test_ids(cfg, max(n_template, n_llm), cfg["seed"])
    result: dict[str, Any] = {}
    with httpx.Client(base_url=base_url, headers={"X-API-Key": key}, timeout=120) as client:
        for mode, n in (("template", n_template), ("llm", n_llm)):
            if n == 0:
                continue
            wall, rows = [], []
            for applicant_id in ids[:n]:
                ms, row = send(client, applicant_id, mode)
                wall.append(ms)
                rows.append(row)
            result[mode] = summarise(wall, rows)
            if mode == "llm":
                writer = cfg["service"]["writer"]
                result[mode]["cost"] = cost_per_1000(rows, cfg["pricing"], writer)
    result["template_cost"] = "LLM cost 0 INR; compute reported as CPU-ms only (§8.5)"
    return result


def machine_spec() -> dict[str, Any]:
    """CPU, cores, RAM, OS and Python, recorded next to every benchmark (§8.5)."""
    spec: dict[str, Any] = {
        "processor": platform.processor(),
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
    }
    try:
        import psutil  # a dev extra, so imported only here, where it is optional

        spec["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        spec["ram_gb"] = None
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark or replay a running service.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--n-template", type=int)
    parser.add_argument("--n-llm", type=int)
    parser.add_argument("--replay", type=int, help="N template requests to fill the audit log")
    parser.add_argument("--mode", choices=["template"], default="template")
    parser.add_argument("--out", default="results/service/bench.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    load_dotenv()
    keys = load_keys()  # the same blank-entry rule as the service (review R1-08)
    if not keys:
        raise SystemExit(f"{API_KEYS_ENV} is not set")

    if args.replay is not None:
        ids = rejected_test_ids(cfg, args.replay, cfg["seed"] + 1)  # other applicants than bench
        with httpx.Client(base_url=args.base_url, headers={"X-API-Key": keys[0]}, timeout=120) as c:
            for applicant_id in ids:
                send(c, applicant_id, args.mode)
        print(f"replayed {len(ids)} template requests")
        return

    n_template = cfg["bench"]["n_template"] if args.n_template is None else args.n_template
    n_llm = cfg["bench"]["n_llm"] if args.n_llm is None else args.n_llm
    result = run_bench(args.base_url, n_template, n_llm, keys[0], cfg)
    result["machine"] = machine_spec()
    result["network"] = f"client and service on the same machine ({args.base_url})"
    result["date_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    result["model_check_offline_ms"] = "offline only, not in service p95: see Step 6 report"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
