"""The writer prompt (ARCHITECTURE §6.1, PROMPT_VERSION "p1").

Why the prompt is built here, in one function: every LLM letter must be traceable to
the exact instructions that produced it. The letters cache is keyed by PROMPT_VERSION,
and a snapshot test fails if the text changes without a version bump, so two letters
with the same version were always written under the same rules.

Why structured input: the model sees only the WriterInput JSON (labels, verbatim tips,
placeholders), never raw data or scores. It is asked to *word* reasons we already chose,
not to find reasons, so every rule below can be checked later by the verifier.
"""

import json

from verireason.service.schemas import WriterInput

PROMPT_VERSION = "p1"

# Rules (1)-(8) of ARCHITECTURE §6.1, in the same order and numbering, so a verifier
# failure in Step 6 can be traced back to the rule the writer was given.
# One list item per line of the prompt; long lines are split only to fit the code width.
SYSTEM_LINES = [
    "You write loan-rejection letters for {lender_name}.",
    "",
    "The user message is a JSON object describing one rejected application. Follow every rule:",
    '1. Mention every reason in "reasons", in the given order, using the meaning of its "label".',
    "2. Mention no other reason, factor, data field or score.",
    '3. Use no numbers except those in "numbers_allowed".',
    '4. Give advice only by copying sentences from a reason\'s "allowed_tips" word for word. '
    'If a reason\'s "allowed_tips" is empty, give no advice for it.',
    "5. Never mention gender, age, marital or family status, children, religion, caste or "
    "any other personal characteristic.",
    "6. Do not soften or exaggerate: the reasons were the main factors in the assessment. "
    "Do not say they caused a default or prove anything.",
    "7. Include this grievance contact exactly as written: {grievance_contact}",
    "8. Use plain language, at most {max_words} words, in English.",
    "",
    "Reply with a JSON object only, with these keys:",
    '- "letter_text": the full letter;',
    '- "families_cited": the "reason_id" of every reason the letter mentions;',
    '- "language": "en".',
]
SYSTEM_TEMPLATE = "\n".join(SYSTEM_LINES)

# The Letter schema as a strict JSON schema (C13). Written out by hand instead of
# Letter.model_json_schema(): Pydantic emits "const" and "title" keywords for these
# fields, and strict-mode support for them differs by provider; this plain form is
# the subset Task 0.5 saw both providers accept. A test keeps it in sync with Letter.
LETTER_JSON_SCHEMA = {
    "name": "letter",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "letter_text": {"type": "string"},
            "families_cited": {"type": "array", "items": {"type": "string"}},
            "language": {"type": "string", "enum": ["en"]},
        },
        "required": ["letter_text", "families_cited", "language"],
        "additionalProperties": False,
    },
}


def system_message(lender_name: str, grievance_contact: str, max_words: int) -> str:
    """The rendered rules. The same for every applicant under one config, so its hash
    can guard the letters cache against a mid-run config edit (Step 5 review R1-04)."""
    return SYSTEM_TEMPLATE.format(
        lender_name=lender_name, grievance_contact=grievance_contact, max_words=max_words
    )


def build_messages(w: WriterInput, max_words: int) -> list[dict[str, str]]:
    """The chat messages for one letter: the fixed rules, then the WriterInput as JSON.

    max_words comes from cfg.writer.max_words (150), so the number in the prompt and the
    one the verifier (rule R8) and the template test enforce are the same setting.
    """
    system = system_message(w.lender_name, w.grievance_contact, max_words)
    # Compact JSON (no indent): both writers are quota-bound on tokens (BUILD_PLAN §2.1).
    user = json.dumps(w.model_dump(mode="json"), ensure_ascii=False)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
