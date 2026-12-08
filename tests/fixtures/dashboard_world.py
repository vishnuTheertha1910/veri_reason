"""A tiny fake artifacts/ tree for the dashboard tests (CI has no artifacts/)."""

import json
from pathlib import Path
from typing import Any

APPLICANT_ID = "987654"  # fake id; the test checks it never reaches the view
LETTER_REF = "5550001111"
TAG = "fake-v1"


def write_fake_artifacts(root: Path) -> dict[str, Any]:
    """Write CURRENT.json, one reasons record, one letter and one verdict; return a config."""
    (root / "reasons" / TAG).mkdir(parents=True)
    (root / "letters" / "groq" / TAG).mkdir(parents=True)
    current = {"reasons_gated": TAG, "letters_groq": TAG}
    (root / "CURRENT.json").write_text(json.dumps(current), encoding="utf-8")
    reasons = {
        "schema_version": "1.0",
        "request_ref": APPLICANT_ID,
        "applicant_id": APPLICANT_ID,
        "decision": "reject",
        "pd": 0.3,
        "threshold": 0.12,
        "stated": [
            {
                "reason_id": "credit_bureau_score",
                "level": "specific",
                "source_family": "credit_bureau_score",
                "ref_rank": 1,
                "family_shap": 0.5,
                "stability": 1.0,
                "group_stability": None,
                "label_en": "information from external credit sources",
                "allowed_tips": [],
                "aliases": [],
            }
        ],
        "dropped_unstable": ["employment_stability"],
        "letter_numbers_allowed": [APPLICANT_ID],
        "provenance": {
            "model_version": "ref-fake",
            "model_sha256": "0",
            "rashomon_set_version": "rashomon-fake",
            "n_models": 2,
            "tau": 0.8,
            "top_k": 3,
            "taxonomy_version": "tax-fake",
            "taxonomy_sha256": "0",
            "feature_schema_version": "2",
            "shap_sha256": "0",
            "engine_version": "0.1.0",
            "created_at": "2026-01-01T00:00:00+00:00",
        },
    }
    (root / "reasons" / TAG / "reasons.jsonl").write_text(
        json.dumps(reasons) + "\n", encoding="utf-8"
    )
    letter_row = {
        "letter_id": "groq-p1-fake",
        "applicant_id": APPLICANT_ID,
        "letter_ref": LETTER_REF,
        "writer": "groq",
        "letter": {
            "letter_text": "Dear Applicant, fake letter.",
            "families_cited": [],
            "language": "en",
        },
    }
    verdict_row = {
        "letter_id": "groq-p1-fake",
        "verdict": {"passed": True, "failed_checks": []},
    }
    folder = root / "letters" / "groq" / TAG
    (folder / "letters.jsonl").write_text(json.dumps(letter_row) + "\n", encoding="utf-8")
    (folder / "verdicts-v-prov.jsonl").write_text(json.dumps(verdict_row) + "\n", encoding="utf-8")
    return {"paths": {"artifact_dir": str(root)}}
