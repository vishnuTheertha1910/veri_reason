"""Small Reasons records and a mini letters cache for the Step 6 verifier tests.

Shaped like the real artefacts (gated reasons.jsonl, letter_refs.parquet, a writer's
letters.jsonl and CURRENT.json), so verify/inject read them through the same code path
as the real run, without any real data.
"""

import json
from pathlib import Path

import pandas as pd

from verireason.service.schemas import Provenance, Reasons, StatedReason

REASONS_TAG = "reasons-gated-v1-test"
LETTERS_TAG = "p1-" + REASONS_TAG


def stated(reason_id: str, level: str, label: str, tips: list[str], rank: int) -> StatedReason:
    return StatedReason(
        reason_id=reason_id,
        level=level,
        source_family=reason_id,
        ref_rank=rank,
        family_shap=0.5,
        stability=0.9,
        group_stability=None,
        label_en=label,
        allowed_tips=tips,
        aliases=[],  # the verifier must NOT read these (D-009); empty proves it
    )


def make_reasons(applicant_id: str, reasons: list[tuple[str, str, str, list[str]]]) -> Reasons:
    """A gated Reasons record; `reasons` holds (reason_id, level, label, tips) in order."""
    return Reasons(
        schema_version="1.0",
        request_ref=applicant_id,
        applicant_id=applicant_id,
        decision="reject",
        pd=0.3,
        threshold=0.12,
        stated=[stated(*reason, rank=i + 1) for i, reason in enumerate(reasons)],
        dropped_unstable=[],
        letter_numbers_allowed=[applicant_id],
        provenance=Provenance(
            model_version="ref-v1-test",
            model_sha256="0" * 64,
            rashomon_set_version="rashomon-v1-test",
            n_models=40,
            tau=0.8,
            top_k=3,
            taxonomy_version="tax-1.0",
            taxonomy_sha256="0" * 64,
            feature_schema_version="2",
            shap_sha256="0" * 64,
            engine_version="0.1.0",
            created_at="2026-12-07T00:00:00+00:00",
        ),
    )


def write_artifacts(
    cfg: dict,
    reasons: list[Reasons],
    refs: dict[str, str],
    letters: dict[str, list[dict]],
) -> Path:
    """Write CURRENT.json, the reasons file, letter_refs.parquet and each writer's cache.

    `letters` maps writer -> list of cache rows (dicts as batch.make_row writes them).
    Returns the artifact dir.
    """
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    reasons_dir = artifact_dir / "reasons" / REASONS_TAG
    reasons_dir.mkdir(parents=True, exist_ok=True)
    with open(reasons_dir / "reasons.jsonl", "w", encoding="utf-8") as f:
        for r in reasons:
            f.write(r.model_dump_json() + "\n")
    letters_root = artifact_dir / "letters"
    letters_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"applicant_id": list(refs), "letter_ref": list(refs.values())}).to_parquet(
        letters_root / "letter_refs.parquet", index=False
    )
    current = {"reasons_gated": REASONS_TAG}
    for writer, rows in letters.items():
        folder = letters_root / writer / LETTERS_TAG
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "letters.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        current[f"letters_{writer}"] = LETTERS_TAG
    (artifact_dir / "CURRENT.json").write_text(json.dumps(current), encoding="utf-8")
    return artifact_dir


def cache_row(
    writer: str,
    applicant_id: str,
    letter_ref: str,
    text: str,
    cited: list[str],
    partition: str = "dev",
) -> dict:
    """One letters.jsonl row with only the fields the verifier and injector read."""
    return {
        "letter_id": f"{writer}-p1-{applicant_id}",
        "applicant_id": applicant_id,
        "letter_ref": letter_ref,
        "partition": partition,
        "writer": writer,
        "letter": {"letter_text": text, "families_cited": cited, "language": "en"},
        "error": None,
    }
