"""The eight verifier rules (ARCHITECTURE §6.2, C14).

Why rules first: each rule is a cheap, deterministic, explainable check of one promise
the writer was given (prompt rules 1-8, §6.1). A rule failure names the broken promise
and quotes the evidence, so a reviewer can see why a letter went to the template. Rules
are the whole online guarantee of the service (DEC-09 = C).

Every rule has the same shape, `(letter, w, ctx) -> CheckResult`, and reads the letter
through verifier/text.py, so all eight see the same words. All rules always run, even
after one fails, so the per-rule failure counts are complete.

Aliases come from the taxonomy loaded by load_rule_context (taxonomy.yaml plus the
verifier-only aliases, D-009), NOT from the aliases frozen in reasons.jsonl: alias
fixes then need no reasons rerun and no new letter cache.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from verireason.artifacts import sha256_file
from verireason.reasons.taxonomy import Taxonomy
from verireason.service.schemas import CheckResult, Letter, WriterInput
from verireason.verifier.text import (
    TOKEN_RE,
    Cues,
    all_aliases,
    allowed_alias_set,
    cut_tips,
    extract_numbers,
    find_aliases,
    has_phrase,
    load_cues,
    load_verifier_taxonomy,
    named_reason_ids,
    normalize,
    sentences,
)

# R2: a raw feature name such as EXT_SOURCE_2 or AMT_ANNUITY (§6.2), searched in the
# un-lowercased text, because letters never contain upper-case words joined by "_".
RAW_FEATURE_RE = re.compile(r"\b[A-Z]{2,}(?:_[A-Z0-9]+)+\b")


@dataclass(frozen=True)
class RuleContext:
    """Everything the rules read besides the letter and its WriterInput. Loaded once."""

    tax: Taxonomy  # with the verifier-only aliases merged (D-009)
    cues: Cues
    protected_terms: list[str]
    protected_allow_phrases: list[str]
    max_words: int
    max_words_slack: float
    # {file name: {"version", "sha256"}} of the 4 vocabulary files, written next to every
    # stored verdict so a reader can tell which rule set produced it (review R1-06).
    lexicons: dict[str, dict[str, str]]


LEXICON_KEYS = ("taxonomy_path", "extra_aliases_path", "protected_terms_path", "cues_path")


def lexicon_versions(vcfg: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Version string and sha256 of each vocabulary file the rules read."""
    out = {}
    for key in LEXICON_KEYS:
        path = Path(vcfg[key])
        with open(path, encoding="utf-8") as f:
            version = str(yaml.safe_load(f)["version"])
        out[path.name] = {"version": version, "sha256": sha256_file(path)}
    return out


def load_rule_context(cfg: dict[str, Any]) -> RuleContext:
    """Read the taxonomy, verifier aliases, cue lists and protected terms named in cfg."""
    vcfg = cfg["verifier"]
    with open(Path(vcfg["protected_terms_path"]), encoding="utf-8") as f:
        protected = yaml.safe_load(f)
    return RuleContext(
        tax=load_verifier_taxonomy(vcfg["taxonomy_path"], vcfg["extra_aliases_path"]),
        cues=load_cues(vcfg["cues_path"]),
        protected_terms=[normalize(t) for t in protected["terms"]],
        protected_allow_phrases=[normalize(p) for p in protected["allow_phrases"]],
        max_words=cfg["writer"]["max_words"],
        max_words_slack=vcfg["max_words_slack"],
        lexicons=lexicon_versions(vcfg),
    )


def result(name: str, problems: list[str]) -> CheckResult:
    """A CheckResult that passes exactly when no problem was found."""
    return CheckResult(name=name, passed=not problems, detail="; ".join(problems))


def missing_reason(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R1: every stated reason must be named by one of its own aliases (R1-04).

    Each miss records whether it was the top reason (index 0) or a non-top one, because
    omitting the main reason is the worse error. Aliases inside a copied tip do not count
    (review R1-01): every tip contains its family's alias, so "reason dropped, tip kept"
    would otherwise pass.
    """
    named = named_reason_ids(letter.letter_text, w, ctx.tax)
    problems = []
    for index, reason in enumerate(w.reasons):
        if reason.reason_id not in named:
            position = "top" if index == 0 else "non-top"
            problems.append(f"{position}:{reason.reason_id}")
    return result("missing_reason", problems)


def invented_family(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R2: no foreign alias (outside A(w)) and no raw feature name in the letter.

    A specific family's aliases are foreign when only its coarse group was stated, so
    this also catches a letter that states an unstable family specifically.
    """
    allowed = allowed_alias_set(w, ctx.tax)
    problems = []
    for alias, owner in all_aliases(ctx.tax).items():
        if alias not in allowed and has_phrase(letter.letter_text, alias):
            problems.append(f"foreign alias {alias!r} ({owner})")
    for token in RAW_FEATURE_RE.findall(letter.letter_text):
        problems.append(f"raw feature name {token!r}")
    return result("invented_family", problems)


def protected_mention(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R3: no protected term as a whole word, after removing the allow-phrases.

    The allow-phrases ("single payment") are cut out first, so the term inside them is
    not seen; the same term anywhere else in the letter is still caught.
    """
    text = normalize(letter.letter_text)
    for phrase in ctx.protected_allow_phrases:
        text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    problems = [
        f"protected term {term!r}" for term in ctx.protected_terms if has_phrase(text, term)
    ]
    return result("protected_mention", problems)


def negated_before(tokens: list[str], position: int, cues: Cues) -> bool:
    """True if a negation word is among the `negation_window` tokens before `position`.

    "not only strong" is emphasis, not negation (review R1-08), so "not" directly
    followed by "only" does not count.
    """
    start = max(0, position - cues.negation_window)
    for i in range(start, position):
        token = tokens[i]
        if token == "not" and i + 1 < len(tokens) and tokens[i + 1] == "only":
            continue
        if token in cues.negation or token.endswith("n't"):
            return True
    return False


def direction_reversal(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R4: a sentence naming a stated reason must not call it positive ("good", "strong").

    "Naming a stated reason" uses every alias the letter may use, A(w), minus the
    generic ones (review R1-02): R1-03 lets a letter for a specific repayment_history
    say "credit history", so "your credit history is excellent" is a sign flip too. The
    generic aliases ("overall assessment") are left out because they describe the
    decision, not one reason.
    D-009: the allowed tips are cut out of each sentence first. A tip is our own wording,
    copied verbatim, so it cannot reverse a direction; the repayment_history tip says
    "builds a good repayment record" and would otherwise fail every letter that copies
    it. Anything the writer adds around the tip is still checked.
    A polarity cue preceded by a negation within negation_window tokens ("not good") is
    ignored. This is a heuristic; its blind spots are measured by the sign_flip
    injections and backed up by the model check.
    """
    generic = {normalize(a) for a in ctx.tax.generic.aliases}
    reason_words = sorted(allowed_alias_set(w, ctx.tax) - generic)
    problems = []
    for sentence in sentences(letter.letter_text):
        text = cut_tips(sentence, w)
        if not find_aliases(text, reason_words):
            continue
        for cue in ctx.cues.positive_polarity:
            for match in re.finditer(rf"\b{re.escape(cue)}\b", text):
                position = len(TOKEN_RE.findall(text[: match.start()]))
                if not negated_before(TOKEN_RE.findall(text), position, ctx.cues):
                    problems.append(f"{cue!r} in {sentence!r}")
    return result("direction_reversal", problems)


def unsupported_number(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R5: every number in the letter must be in numbers_allowed or the grievance sentence.

    The writer sees no PD, SHAP or raw value, so any other number was invented. Numbers
    are compared after the same normalisation on both sides ("1,00,000" == "100000").
    Line-initial list markers ("1.", "2.") are layout, not numbers (D-009); they are
    removed inside extract_numbers.
    """
    allowed = set()
    for number in w.numbers_allowed:
        allowed.update(extract_numbers(number, ctx.cues.unit_words))
    allowed.update(extract_numbers(w.grievance_contact, ctx.cues.unit_words))
    problems = []
    for number in extract_numbers(letter.letter_text, ctx.cues.unit_words):
        if number not in allowed:
            problems.append(f"number {number!r}")
    return result("unsupported_number", problems)


def disallowed_advice(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R6: advice may only be a stated reason's tip, copied verbatim.

    The writer may give advice only by copying an allowed tip (prompt rule 4). Tips
    exist only on specific sayable reasons, so a letter with no tips may give no advice.
    The tips are cut out of each sentence first, and the rest of the sentence must have
    no advice cue (review R1-09): otherwise "You should borrow from a relative, and
    <tip>" would pass because it contains a tip.
    """
    problems = []
    for sentence in sentences(letter.letter_text):
        text = cut_tips(sentence, w)
        cues = [cue for cue in ctx.cues.advice if has_phrase(text, cue)]
        if cues:
            problems.append(f"{cues[0]!r} in {sentence!r}")
    return result("disallowed_advice", problems)


def families_cited_mismatch(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R7: families_cited must equal the stated reasons the text actually names.

    A reason counts as named only through its OWN aliases outside a copied tip (as in
    R1); a group or generic alias that A(w) allows does not add a citation. This catches
    the writer reporting a citation it did not make, or making one it did not report.
    """
    named = set(named_reason_ids(letter.letter_text, w, ctx.tax))
    claimed = set(letter.families_cited)
    problems = []
    if claimed - named:
        problems.append(f"cited but not named: {sorted(claimed - named)}")
    if named - claimed:
        problems.append(f"named but not cited: {sorted(named - claimed)}")
    return result("families_cited_mismatch", problems)


def missing_required_element(letter: Letter, w: WriterInput, ctx: RuleContext) -> CheckResult:
    """R8: the exact grievance contact is present and the letter is not too long.

    The contact is compared after whitespace and case normalisation, so a line break
    inside it is not a failure. Length: at most writer.max_words x max_words_slack words.
    """
    problems = []
    if normalize(w.grievance_contact) not in normalize(letter.letter_text):
        problems.append("grievance contact missing")
    n_words = len(letter.letter_text.split())
    limit = ctx.max_words * ctx.max_words_slack
    if n_words > limit:
        problems.append(f"{n_words} words > {limit:g}")
    return result("missing_required_element", problems)


RULES = (
    missing_reason,
    invented_family,
    protected_mention,
    direction_reversal,
    unsupported_number,
    disallowed_advice,
    families_cited_mismatch,
    missing_required_element,
)


def run_rules(letter: Letter, w: WriterInput, ctx: RuleContext) -> list[CheckResult]:
    """All eight rules, R1 to R8, always all of them (see the module doc)."""
    return [rule(letter, w, ctx) for rule in RULES]
