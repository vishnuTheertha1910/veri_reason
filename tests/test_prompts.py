"""Tests for verireason.writer.prompts (BUILD_PLAN Task 5.2).

The snapshot pins the exact prompt text for PROMPT_VERSION. If you change the prompt on
purpose, bump PROMPT_VERSION and write a new snapshot file; the cache key then keeps
old and new letters apart. Regenerate by calling write_snapshot() with tests/ on
sys.path, e.g. python -c "import sys; sys.path.insert(0, 'tests'); import test_prompts as
t; t.write_snapshot()".
"""

import json
from pathlib import Path

from verireason.service.schemas import Letter, WriterInput, WriterReason
from verireason.writer.prompts import LETTER_JSON_SCHEMA, PROMPT_VERSION, build_messages

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SNAPSHOT = FIXTURES / f"prompt_{PROMPT_VERSION}.json"
MAX_WORDS = 150  # configs/default.yaml writer.max_words


def fixed_input() -> WriterInput:
    """A fixed two-reason input: one specific reason with a tip, one coarse without."""
    return WriterInput(
        application_ref="REF-0001",
        reasons=[
            WriterReason(
                reason_id="loan_vs_income",
                level="specific",
                label="the size of the loan and its repayments compared with what you earn",
                allowed_tips=["A smaller loan amount lowers the repayments."],
            ),
            WriterReason(
                reason_id="credit_history",
                level="coarse",
                label="your credit history",
                allowed_tips=[],
            ),
        ],
        numbers_allowed=["REF-0001"],
        lender_name="Example Finance Ltd",
        grievance_contact="the Grievance Officer at grievance@example.example",
        language="en",
    )


def write_snapshot() -> None:
    """Write the snapshot for the current PROMPT_VERSION (run by hand after a bump)."""
    messages = build_messages(fixed_input(), MAX_WORDS)
    SNAPSHOT.write_text(json.dumps(messages, indent=2) + "\n", encoding="utf-8")


def test_build_messages_matches_snapshot():
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert build_messages(fixed_input(), MAX_WORDS) == expected


def test_user_message_is_exactly_the_writer_input():
    w = fixed_input()
    user = build_messages(w, MAX_WORDS)[1]
    assert user["role"] == "user"
    assert WriterInput.model_validate_json(user["content"]) == w


def test_system_message_carries_the_placeholders():
    w = fixed_input()
    system = build_messages(w, MAX_WORDS)[0]["content"]
    assert w.lender_name in system
    assert w.grievance_contact in system
    assert f"at most {MAX_WORDS} words" in system


def test_json_schema_matches_letter_fields():
    schema = LETTER_JSON_SCHEMA["schema"]
    assert set(schema["properties"]) == set(Letter.model_fields)
    assert set(schema["required"]) == set(Letter.model_fields)
    assert schema["additionalProperties"] is False
