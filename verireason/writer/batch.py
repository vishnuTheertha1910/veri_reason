"""Batch letter generation with a resumable cache, partitions and stats (C13, Tasks 5.3-5.5).

Why this module exists: both writers are free-tier APIs with daily quotas, so a corpus
of hundreds of letters takes several days. Every finished letter is appended to a JSONL
cache straight away, keyed by (applicant_id, writer, PROMPT_VERSION), so a run can be
stopped at any point (Ctrl+C, a 429 storm, the daily budget) and restarted without
duplicating a row or paying for a call twice.

Sample and partitions (ARCHITECTURE §7.1): all rejected test applicants from the gated
reasons file are put in one seeded random order. The first eval.dev_partition_size (100)
are the dev partition (verifier tuning), the rest are eval (every reported number). A run
with --n N writes letters for the first N applicants in that order, so:
- both writers get exactly the same applicants;
- a bigger N extends a smaller run (5 -> 20 -> 300 -> 1,000) instead of redrawing.

Privacy (CR-02, ARCHITECTURE §10): the writers never see SK_ID_CURR. Each applicant gets
one random 10-digit letter_ref, stored once in artifacts/letters/letter_refs.parquet and
shared by both writers (and later the template, injections and the human-eval pack).
A runtime guard refuses any WriterInput that carries the applicant's own id.

Runs:
    python -m verireason.writer.batch --writer groq --n 20
    python -m verireason.writer.batch --stats
"""

import argparse
import hashlib
import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from verireason.artifacts import update_current, write_manifest
from verireason.config import load_config
from verireason.reasons.engine import new_letter_ref, to_writer_input
from verireason.service.schemas import Reasons, WriterInput
from verireason.writer.llm_client import LLMClient, LLMResult, api_key_from_env
from verireason.writer.prompts import PROMPT_VERSION, build_messages, system_message

WRITERS = ("gemini", "groq")


class LetterClient(Protocol):
    """Anything with LLMClient's generate(); the tests pass a fake that counts calls."""

    def generate(
        self, messages: list[dict[str, str]], cached_tokens_in: int | None = None
    ) -> LLMResult: ...


def make_partitions(applicant_ids: list[str], n_dev: int, seed: int) -> pd.DataFrame:
    """One seeded order over all applicants; the first n_dev are "dev", the rest "eval".

    The ids are sorted before shuffling, so the result depends only on the set of ids
    and the seed, not on the order of the reasons file. Columns: applicant_id,
    partition, sample_order (0 = first to be written).
    """
    ids = sorted(applicant_ids)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    shuffled = [ids[i] for i in order]
    partition = ["dev" if i < n_dev else "eval" for i in range(len(shuffled))]
    return pd.DataFrame(
        {"applicant_id": shuffled, "partition": partition, "sample_order": range(len(shuffled))}
    )


def read_reasons(reasons_path: Path) -> dict[str, Reasons]:
    """applicant_id -> Reasons, from a reasons.jsonl written by the engine (Step 4 gated)."""
    reasons = {}
    with open(reasons_path, encoding="utf-8") as f:
        for line in f:
            record = Reasons.model_validate_json(line)
            reasons[record.applicant_id] = record
    return reasons


def make_letter_refs(applicant_ids: list[str], taken: set[str] | None = None) -> pd.DataFrame:
    """One fresh, unique synthetic letter_ref per applicant (CR-02).

    Collisions are guarded, not assumed away: at 9,226 refs of 9e9 possible the chance
    of at least one clash is about 0.47% (CR-02 §2.3), so a ref already in `taken` or
    already drawn is redrawn. This is one of only two callers of new_letter_ref (the
    other is the Step 8 service handler).
    """
    used = set(taken or ())
    refs = []
    for _ in applicant_ids:
        ref = new_letter_ref()
        while ref in used:
            ref = new_letter_ref()
        used.add(ref)
        refs.append(ref)
    return pd.DataFrame({"applicant_id": list(applicant_ids), "letter_ref": refs})


def load_letter_refs(path: Path, applicant_ids: list[str]) -> dict[str, str]:
    """applicant_id -> letter_ref from letter_refs.parquet: created once, append-only.

    The refs are random, so unlike partitions the table can never be rebuilt; losing or
    rewriting it would break the link between letters and applicants. Hence:
    - create with exclusive mode ("xb"): if two writer runs start together, the second
      gets FileExistsError and reads the first one's table;
    - ids missing from the table (a new reasons run) are appended with fresh unique
      refs, via a temporary file and os.replace; existing rows never change.
    Known limit (Step 5 review R1-05): two runs that EXTEND the table at the same time
    can each draw refs and the last os.replace wins; the loser's cached rows then fail
    check_cache ("not the stored one"). Detected, not silent. Rule: after a new reasons
    run, start one writer first and the second only once the first has begun writing.
    """
    ids = sorted(applicant_ids)
    if not path.exists():
        table = make_letter_refs(ids)
        try:
            with open(path, "xb") as f:
                table.to_parquet(f, index=False)
        except FileExistsError:
            pass  # another run created it first; its refs win
    table = pd.read_parquet(path)
    known = set(table["applicant_id"])
    missing = [applicant_id for applicant_id in ids if applicant_id not in known]
    if missing:
        extra = make_letter_refs(missing, set(table["letter_ref"]))
        table = pd.concat([table, extra], ignore_index=True)
        tmp = path.with_name(path.name + ".tmp")
        table.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return dict(zip(table["applicant_id"], table["letter_ref"], strict=True))


def gen_settings(provider_cfg: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """The generation settings stored on every row and checked on resume (CR-02).

    A Gemini run lasts weeks; a config edit in the middle (model, temperature, cap,
    effort) would otherwise mix two populations silently in the Task 5.5 rates. The
    hash of the rendered system message covers the config values the prompt contains
    (max_words, lender_name, grievance_contact), which PROMPT_VERSION does not (R1-04).
    """
    system = system_message(
        cfg["letter"]["lender_name"], cfg["letter"]["grievance_contact"], cfg["writer"]["max_words"]
    )
    return {
        "model": provider_cfg["model"],
        "temperature": cfg["writer"]["temperature"],
        "max_tokens": provider_cfg["max_tokens"],
        "reasoning_effort": provider_cfg["reasoning_effort"],
        "system_prompt_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
    }


def check_cache(
    rows: list[dict[str, Any]], settings: dict[str, Any], refs: dict[str, str], path: Path
) -> None:
    """Refuse a cache written with other settings or with a ref not in the table."""
    for row in rows:
        if row["gen_settings"] != settings:
            raise ValueError(
                f"{path} holds letters made with {row['gen_settings']}, but the config "
                f"asks for {settings}: one writer's letters must share one setting"
            )
        if row["letter_ref"] != refs[row["applicant_id"]]:
            raise ValueError(f"{row['letter_id']} has a letter_ref that is not the stored one")


def check_no_local_id(w: WriterInput, r: Reasons) -> None:
    """Raise if the applicant's own id is about to reach a provider (CR-02, §10).

    Field-level, not a substring search; a raise, not an assert, so `python -O`
    cannot strip it.
    """
    for local_id in (r.request_ref, r.applicant_id):
        if w.application_ref == local_id or local_id in w.numbers_allowed:
            raise RuntimeError("WriterInput carries the applicant's own id; refusing to send")


def letters_dir(cfg: dict[str, Any], writer: str, reasons_path: Path) -> Path:
    """artifacts/letters/<writer>/<PROMPT_VERSION>-<reasons tag>/ (DATA_PLAN §5).

    The folder name is the cache identity: a new prompt version or a new reasons run
    starts a new cache. It deliberately has no git hash (unlike other artefact tags),
    because a commit in the middle of a multi-day run must not start a new cache.
    """
    tag = f"{PROMPT_VERSION}-{reasons_path.parent.name}"
    return Path(cfg["paths"]["artifact_dir"]) / "letters" / writer / tag


def load_cache(path: Path) -> list[dict[str, Any]]:
    """The rows already written, after cutting off a half-written last line.

    A run killed during a write can leave a line without its newline; appending after
    it would glue two rows together, so the file is truncated to its last full line.
    """
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
        path.write_bytes(data)
    rows = []
    for line in data.decode("utf-8").splitlines():
        rows.append(json.loads(line))
    return rows


def usage_on(rows: list[dict[str, Any]], day: date) -> tuple[int, int]:
    """(API calls, tokens) spent on `day` (UTC) by the cached rows."""
    calls = tokens = 0
    for row in rows:
        if datetime.fromisoformat(row["created_at"]).date() == day:
            calls += row["n_calls"]
            tokens += row["tokens_in"] + row["tokens_out"]
    return calls, tokens


def daily_budget_reached(
    rows: list[dict[str, Any]], provider_cfg: dict[str, Any], day: date
) -> bool:
    """True if one more letter today could pass the provider's rpd or tpd (null = none).

    Task 5.4: Groq can bind on tokens per day before requests, Gemini on requests per
    day. The next letter is assumed to cost as much as the last one. Days are UTC dates;
    if a provider resets at another hour, its 429s still stop the run (generate_batch).
    Rows charged an estimate for a Groq 400 carry those estimated tokens (CR-02), so
    they count here too.
    """
    calls, tokens = usage_on(rows, day)
    rpd = provider_cfg.get("rpd")
    tpd = provider_cfg.get("tpd")
    next_tokens = rows[-1]["tokens_in"] + rows[-1]["tokens_out"] if rows else 0
    if rpd is not None and calls + 1 > rpd:
        return True
    if tpd is not None and tokens + next_tokens > tpd:
        return True
    return False


def make_row(
    applicant_id: str,
    letter_ref: str,
    partition: str,
    writer: str,
    settings: dict[str, Any],
    result: LLMResult,
) -> dict[str, Any]:
    """One cache row (DATA_PLAN §5 "Letters"), plus the retry and finish facts."""
    return {
        "letter_id": f"{writer}-{PROMPT_VERSION}-{applicant_id}",
        "applicant_id": applicant_id,
        "letter_ref": letter_ref,
        "partition": partition,
        "writer": writer,
        "gen_settings": settings,
        "model_id": result.model_id,
        "prompt_version": PROMPT_VERSION,
        "letter": result.letter.model_dump() if result.letter else None,
        "raw_text": result.raw_text,
        "tokens_in": result.tokens_in,
        "tokens_out": result.tokens_out,
        "tokens_estimated": result.tokens_estimated,
        "n_truncated_calls": result.n_truncated_calls,
        "latency_ms": result.latency_ms,
        "n_calls": result.n_calls,
        "finish_reason": result.finish_reason,
        "error": result.error,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def generate_batch(
    reasons_path: Path,
    writer: str,
    n: int,
    cfg: dict[str, Any],
    client: LetterClient | None = None,
) -> Path:
    """Letters for the first n applicants in the sample order, resuming from the cache.

    Stops early, keeping everything written so far, when:
    - the daily request or token budget is reached (rerun the next day);
    - the provider still answers 429 or 500/502/503/504 after every backoff (the result
      is NOT cached, so that applicant is retried on the next run).
    Malformed and timed-out letters ARE cached: they are measured outcomes (Task 5.5
    malformed rate), and retrying them forever would spend quota on the hard cases.
    Returns the letters.jsonl path.
    """
    provider_cfg = cfg["writer"]["providers"][writer]
    if client is None:
        client = LLMClient(provider_cfg, cfg["writer"], api_key_from_env(provider_cfg))
    reasons = read_reasons(reasons_path)
    partitions = make_partitions(
        list(reasons), cfg["eval"]["dev_partition_size"], cfg["eval"]["partition_seed"]
    )
    letters_root = Path(cfg["paths"]["artifact_dir"]) / "letters"
    letters_root.mkdir(parents=True, exist_ok=True)
    partitions.to_parquet(letters_root / "partitions.parquet", index=False)
    refs = load_letter_refs(letters_root / "letter_refs.parquet", list(reasons))
    settings = gen_settings(provider_cfg, cfg)

    folder = letters_dir(cfg, writer, reasons_path)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "letters.jsonl"
    rows = load_cache(path)
    check_cache(rows, settings, refs, path)
    done = {row["applicant_id"] for row in rows}
    sample = partitions.head(n)
    todo = sample[~sample["applicant_id"].isin(done)]
    print(f"{writer}: {len(done)} cached, {len(todo)} to write, target n={n}")

    max_words = cfg["writer"]["max_words"]
    n_new = 0
    with open(path, "a", encoding="utf-8") as out:
        for applicant_id, partition in zip(todo["applicant_id"], todo["partition"], strict=True):
            today = datetime.now(UTC).date()
            if daily_budget_reached(rows, provider_cfg, today):
                print(f"{writer}: daily budget reached on {today} (UTC); rerun tomorrow")
                break
            letter_ref = refs[applicant_id]
            w = to_writer_input(reasons[applicant_id], cfg, letter_ref)
            check_no_local_id(w, reasons[applicant_id])
            cached_tokens_in = rows[-1]["tokens_in"] if rows else None
            result = client.generate(build_messages(w, max_words), cached_tokens_in)
            # Still refused after every backoff: stop cleanly. The letter is NOT cached,
            # so the next run retries this applicant; the cache stays as it is.
            if result.error in ("rate_limited", "server_error"):
                print(
                    f"{writer}: provider still failing ({result.error}) after every backoff; "
                    f"stopped cleanly with {len(rows)} letters cached. Rerun the same "
                    "command later."
                )
                break
            row = make_row(applicant_id, letter_ref, partition, writer, settings, result)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()  # a crash loses at most the letter being written
            rows.append(row)
            n_new += 1
            status = result.error or "ok"
            print(
                f"  {len(rows)}/{n} {row['letter_id']} {status} finish={result.finish_reason} "
                f"tokens={result.tokens_in}+{result.tokens_out} "
                f"latency_ms={result.latency_ms} calls={result.n_calls}"
            )

    write_manifest(
        folder,
        cfg,
        {"reasons.jsonl": reasons_path},
        {"writer": writer, "gen_settings": settings, "n_rows": len(rows), "n_new": n_new},
    )
    update_current(cfg, f"letters_{writer}", folder.name)
    return path


def writer_stats(rows: list[dict[str, Any]], pricing: dict[str, Any] | None) -> dict[str, Any]:
    """Task 5.5 numbers for one writer, from its cache rows.

    Rates are per letter row (one row = one applicant). retry_rate counts extra API
    calls per row (429 and malformed retries). Latency is time inside API calls.
    Known under-count (Step 5 review R1-07): calls of a letter that ended rate_limited
    are not cached (that applicant is retried later), and calls made outside the batch
    (diagnostics) never reach the cache, so api_calls and retry_rate are lower bounds.
    Cost (DEC-13): actual cost on the free tier is 0; the list-price equivalent uses
    ARCHITECTURE §8.5's formula and stays null until pricing is filled in with sources.
    """
    n_rows = len(rows)
    errors = [row["error"] for row in rows]
    calls = sum(row["n_calls"] for row in rows)
    tokens_in = [row["tokens_in"] for row in rows]
    tokens_out = [row["tokens_out"] for row in rows]
    latency = [row["latency_ms"] for row in rows]
    days = sorted({datetime.fromisoformat(row["created_at"]).date().isoformat() for row in rows})

    list_price = None
    if pricing and pricing.get("price_in_usd_per_1m") is not None:
        per_letter_usd = [
            (t_in * pricing["price_in_usd_per_1m"] + t_out * pricing["price_out_usd_per_1m"]) / 1e6
            for t_in, t_out in zip(tokens_in, tokens_out, strict=True)
        ]
        list_price = 1000 * float(np.mean(per_letter_usd)) * pricing["usd_inr"]

    return {
        "n_rows": n_rows,
        "n_letters": errors.count(None),
        "n_dev": sum(row["partition"] == "dev" for row in rows),
        "n_eval": sum(row["partition"] == "eval" for row in rows),
        "malformed_rate": errors.count("malformed_output") / n_rows,
        "timeout_rate": errors.count("timeout") / n_rows,
        "retry_rate": (calls - n_rows) / n_rows,
        # rows with ANY call cut by max_tokens, even if a retry then succeeded (R1-01)
        "n_truncated": sum(row["n_truncated_calls"] > 0 for row in rows),
        "n_truncated_calls_total": sum(row["n_truncated_calls"] for row in rows),
        "n_rows_tokens_estimated": sum(row["tokens_estimated"] for row in rows),
        "api_calls": calls,
        "tokens_in_total": sum(tokens_in),
        "tokens_out_total": sum(tokens_out),
        "tokens_per_row_mean": (sum(tokens_in) + sum(tokens_out)) / n_rows,
        "latency_ms_p50": float(np.percentile(latency, 50)),
        "latency_ms_p95": float(np.percentile(latency, 95)),
        "wall_clock_days": len(days),
        "first_day_utc": days[0],
        "last_day_utc": days[-1],
        "gen_settings": rows[0]["gen_settings"],  # one per cache, enforced by check_cache
        "model_ids_reported": sorted({row["model_id"] for row in rows}),
        "prompt_version": sorted({row["prompt_version"] for row in rows}),
        "cost_actual_inr": 0.0,  # free tier (DEC-13)
        "cost_list_price_inr_per_1000": list_price,  # null = pricing PENDING (Step 8)
    }


def write_stats(cfg: dict[str, Any]) -> Path:
    """results/writer/generation_stats.json from each writer's current cache (Task 5.5)."""
    current_path = Path(cfg["paths"]["artifact_dir"]) / "CURRENT.json"
    current = json.loads(current_path.read_text(encoding="utf-8"))
    pricing = cfg.get("pricing", {})
    stats: dict[str, Any] = {}
    for writer in WRITERS:
        key = f"letters_{writer}"
        if key not in current:
            continue
        path = Path(cfg["paths"]["artifact_dir"]) / "letters" / writer / current[key]
        rows = load_cache(path / "letters.jsonl")
        if not rows:
            continue
        writer_pricing = None
        if pricing.get(writer) and pricing.get("usd_inr") is not None:
            writer_pricing = {**pricing[writer], "usd_inr": pricing["usd_inr"]}
        stats[writer] = {"letters_tag": current[key], **writer_stats(rows, writer_pricing)}
    out = Path(cfg["paths"]["results_dir"]) / "writer" / "generation_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return out


def current_reasons_path(cfg: dict[str, Any]) -> Path:
    """The gated reasons file named by CURRENT.json["reasons_gated"] (Step 4)."""
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    return artifact_dir / "reasons" / current["reasons_gated"] / "reasons.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LLM letters (resumable).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--writer", choices=WRITERS)
    parser.add_argument("--n", type=int, help="number of applicants, in sample order")
    parser.add_argument("--stats", action="store_true", help="write generation_stats.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.stats:
        print(json.dumps(json.loads(write_stats(cfg).read_text(encoding="utf-8")), indent=2))
        return
    if args.writer is None or args.n is None:
        parser.error("give --writer and --n, or --stats")
    path = generate_batch(current_reasons_path(cfg), args.writer, args.n, cfg)
    print(f"letters: {path}")


if __name__ == "__main__":
    main()
