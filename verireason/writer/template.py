"""The template letter: the deterministic floor (ARCHITECTURE C12).

Why it exists: an LLM letter can be malformed, time out or fail the verifier. The service
then needs a letter that is correct by construction, so the template is the fallback.
It is also the baseline the LLM letters are compared with.

Why pure string formatting: the template must be deterministic (same input, same
letter, every time) and must only ever contain the stated labels, the verbatim tips and
the fixed sentences in configs/letter_template.yaml. Nothing is generated, so nothing
can be invented.
"""

from pathlib import Path
from typing import Any

import yaml

from verireason.service.schemas import Letter, WriterInput


def load_template(path: str | Path) -> dict[str, Any]:
    """Read configs/letter_template.yaml (its own file, so a wording change is one diff)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def capitalise(text: str) -> str:
    """Upper-case only the first character: labels start lower-case ("your income ...")
    because they are written to sit inside a sentence, but each reason line starts one."""
    return text[:1].upper() + text[1:]


def render_template(w: WriterInput, template: dict[str, Any]) -> Letter:
    """Fill the fixed template for one rejected applicant.

    Order: greeting, decision, one line per stated reason (label in the stated order),
    the allowed tips copied verbatim (only if any reason has tips), the grievance
    sentence with the exact grievance_contact, then the closing. Paragraphs are separated
    by a blank line. families_cited is every stated reason_id, because the template
    states every reason (C12).
    """
    if len(w.reasons) == 1:
        intro = template["reasons_intro_one"]
    else:
        intro = template["reasons_intro_many"]
    reason_lines = [intro]
    for reason in w.reasons:
        reason_lines.append(template["reason_line"].format(label=capitalise(reason.label)))

    tips = []
    for reason in w.reasons:
        tips.extend(reason.allowed_tips)

    paragraphs = [
        template["greeting"],
        template["decision"].format(application_ref=w.application_ref, lender_name=w.lender_name),
        "\n".join(reason_lines),
    ]
    if tips:
        tip_lines = [template["tips_intro"]]
        for tip in tips:
            tip_lines.append(template["tip_line"].format(tip=tip))
        paragraphs.append("\n".join(tip_lines))
    paragraphs.append(template["grievance"].format(grievance_contact=w.grievance_contact))
    paragraphs.append(
        template["closing"] + "\n" + template["signature"].format(lender_name=w.lender_name)
    )

    return Letter(
        letter_text="\n\n".join(paragraphs),
        families_cited=[reason.reason_id for reason in w.reasons],
        language="en",
    )
