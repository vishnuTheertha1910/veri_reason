"""Text utilities shared by the verifier rules and the model check (ARCHITECTURE §6.2-6.3).

Why one module: every rule must read a letter the same way. If R1 lower-cased the text
and R7 did not, one rule could see an alias the other misses, and their verdicts would
contradict each other. So normalising, sentence splitting, alias search and number
extraction live here, once.

Matching rules (§6.2):
- NFKC, lower case, whitespace collapsed (`normalize`);
- aliases and cue phrases match as whole words (`\\b...\\b`), so "age" is not found
  inside "mortgage";
- sentences end at ".", "!" or "?" followed by whitespace.

List markers (D-009): writers number or bullet their reasons ("1. ...", "- ..."). A
line-initial marker is layout, not content, so `strip_list_markers` removes it before
sentences are split and before numbers are extracted. Otherwise "1." would be an
unsupported number (R5) and a one-token "sentence" for the model check.
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

from verireason.reasons.taxonomy import Taxonomy, TaxonomyError
from verireason.service.schemas import WriterInput

GENERIC_ID = "generic"

# A line-initial list marker: "1." / "2)" (one or two digits) or a bullet "-", "*", "•",
# followed by whitespace. Only the marker is removed; the rest of the line stays.
LIST_MARKER_RE = re.compile(r"^[ \t]*(?:\d{1,2}[.)]|[-*•])(?=\s)", re.MULTILINE)
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
# A digit-based number, with Indian or Western grouping and decimals: 5, 1,00,000, 2.5.
# Currency signs and "%" around it do not change its value, so they are not captured.
DIGIT_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|%")
# Words a writer might use for small numbers. Vocabulary, not a tunable setting.
NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    # Tens above twenty (review R1-13): "thirty days" is a plausible invented deadline.
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


@dataclass(frozen=True)
class Cues:
    """The cue lists of configs/verifier_cues.yaml, already normalised."""

    advice: list[str]
    positive_polarity: list[str]
    negation: list[str]
    negation_window: int
    causal_hedging: list[str]
    unit_words: list[str]


def load_cues(path: str | Path) -> Cues:
    """Read configs/verifier_cues.yaml; every phrase is normalised once, here."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Cues(
        advice=[normalize(p) for p in data["advice"]],
        positive_polarity=[normalize(p) for p in data["positive_polarity"]],
        negation=[normalize(p) for p in data["negation"]],
        negation_window=int(data["negation_window"]),
        causal_hedging=[normalize(p) for p in data["causal_hedging"]],
        unit_words=[normalize(p) for p in data["unit_words"]],
    )


def load_verifier_taxonomy(taxonomy_path: str | Path, extra_aliases_path: str | Path) -> Taxonomy:
    """The taxonomy with the verifier-only aliases of D-009 added to its families.

    Why not edit taxonomy.yaml: its sha256 is pinned in the Step 3/4 provenance (see
    configs/verifier_aliases.yaml). Why re-validate: the merged lists must still obey the
    taxonomy's alias rules (unique everywhere; no label or tip contains another place's
    alias), and Taxonomy.model_validate is where those rules already live.
    """
    with open(taxonomy_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    with open(extra_aliases_path, encoding="utf-8") as f:
        extra = yaml.safe_load(f)["extra_aliases"]

    family_ids = [family["id"] for family in data["families"]]
    unknown = [family_id for family_id in extra if family_id not in family_ids]
    if unknown:
        raise TaxonomyError(f"verifier aliases name unknown families: {unknown}")
    for family in data["families"]:
        family["aliases"] = family["aliases"] + extra.get(family["id"], [])
    try:
        return Taxonomy.model_validate(data)
    except ValueError as err:
        raise TaxonomyError(f"verifier aliases break the taxonomy rules: {err}") from err


def normalize(text: str) -> str:
    """NFKC, lower case, whitespace collapsed to single spaces (§6.2).

    NFKC turns look-alike characters (non-breaking spaces, full-width letters) into
    their plain form, so a writer cannot dodge a rule with an unusual code point. NFKC
    keeps the curly apostrophe, so it is mapped to "'" by hand: "wasn’t" must read as
    the negation "wasn't" (R4).
    """
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    return " ".join(text.split())


def cut_tips(text: str, w: WriterInput) -> str:
    """The normalised text with every stated reason's allowed tip cut out.

    Tips are our own wording and each contains its family's alias ("Paying every
    instalment ... repayment record."). Without this cut, a letter that drops a reason
    but copies its tip would pass R1/R7 (review R1-01), and a tip next to writer-added
    advice would pass R6. R4 cuts tips for the same reason (D-009).
    """
    text = normalize(text)
    for reason in w.reasons:
        for tip in reason.allowed_tips:
            text = text.replace(normalize(tip), " ")
    return text


def named_reason_ids(text: str, w: WriterInput, tax: Taxonomy) -> list[str]:
    """The stated reasons the text names by one of their OWN aliases, outside the tips.

    This is what R1 (every reason named) and R7 (citations match) both read, and what the
    omission injectors use to check that exactly one reason was removed.
    """
    body = cut_tips(text, w)
    return [r.reason_id for r in w.reasons if find_aliases(body, reason_aliases(r.reason_id, tax))]


def strip_list_markers(text: str) -> str:
    """Remove line-initial list markers ("1.", "2)", "-", "*", "•"); see the module doc."""
    return LIST_MARKER_RE.sub("", text)


def sentences(text: str) -> list[str]:
    """The letter's sentences, list markers removed, NFKC and whitespace-collapsed.

    Case is KEPT, because the model check reads these sentences and a grounding model
    should see the text as written. Rules that need lower case call normalize() on each.
    """
    text = unicodedata.normalize("NFKC", strip_list_markers(text))
    text = " ".join(text.split())
    return [part for part in SENTENCE_END_RE.split(text) if part]


def has_phrase(text: str, phrase: str) -> bool:
    """True if the phrase occurs in the text as whole words, case-insensitive.

    Both sides are normalised, so callers may pass raw or normalised strings.
    """
    pattern = rf"\b{re.escape(normalize(phrase))}\b"
    return re.search(pattern, normalize(text)) is not None


def find_aliases(text: str, aliases: list[str]) -> list[str]:
    """The aliases (from `aliases`) that occur in the text as whole words, in list order."""
    return [alias for alias in aliases if has_phrase(text, alias)]


def all_aliases(tax: Taxonomy) -> dict[str, str]:
    """{normalised alias: owner id} for every family, coarse group and the generic reason."""
    owner = {}
    for family in tax.families:
        for alias in family.aliases:
            owner[normalize(alias)] = family.id
    for group in tax.coarse_groups:
        for alias in group.aliases:
            owner[normalize(alias)] = group.id
    for alias in tax.generic.aliases:
        owner[normalize(alias)] = GENERIC_ID
    return owner


def reason_aliases(reason_id: str, tax: Taxonomy) -> list[str]:
    """The aliases that name one stated reason: a family, a coarse group, or "generic"."""
    if reason_id == GENERIC_ID:
        return list(tax.generic.aliases)
    for family in tax.families:
        if family.id == reason_id:
            return list(family.aliases)
    for group in tax.coarse_groups:
        if group.id == reason_id:
            return list(group.aliases)
    raise KeyError(f"{reason_id!r} is not a family, coarse group or 'generic'")


def allowed_alias_set(w: WriterInput, tax: Taxonomy) -> set[str]:
    """A(w): the aliases a letter for w may use without inventing a reason (§6.2, R1-03).

    - every stated reason's own aliases;
    - the coarse-group aliases of each stated SPECIFIC sayable family, because the group
      label is true of every family in it ("your credit history shows late payments" is
      fine next to a specific repayment_history);
    - the generic aliases, which are true of any rejection.
    Everything else is foreign (R2).
    """
    by_id = {family.id: family for family in tax.families}
    groups = {group.id: group for group in tax.coarse_groups}
    allowed = set()
    for reason in w.reasons:
        allowed.update(normalize(a) for a in reason_aliases(reason.reason_id, tax))
        family = by_id.get(reason.reason_id)
        if reason.level == "specific" and family is not None and family.sayable:
            allowed.update(normalize(a) for a in groups[family.coarse_group].aliases)
    allowed.update(normalize(a) for a in tax.generic.aliases)
    return allowed


def extract_numbers(text: str, unit_words: list[str]) -> list[str]:
    """Every number the letter states, normalised so equal values compare equal (R5).

    (a) Digit-based numbers, commas removed: "₹1,00,000" -> "100000", "5%" -> "5".
    (b) A number word from zero to twenty, only when the next token is a unit word:
        "three months" -> "3", but "three main factors" and "one of the main factors"
        are not numbers (R1-03).
    Line-initial list markers are removed first (D-009).
    """
    text = normalize(strip_list_markers(text))
    numbers = [match.replace(",", "") for match in DIGIT_NUMBER_RE.findall(text)]
    tokens = TOKEN_RE.findall(text)
    for i in range(len(tokens) - 1):
        if tokens[i] in NUMBER_WORDS and tokens[i + 1] in unit_words:
            numbers.append(str(NUMBER_WORDS[tokens[i]]))
    return numbers


def is_claim_sentence(sentence: str, cues: Cues, tax: Taxonomy) -> bool:
    """True if the model check must score this sentence (§6.3 scope rule, R1-03).

    A claim sentence names a reason (any alias), gives advice, states a number (a digit)
    or makes a causal or hedging statement. Courtesy sentences ("Thank you for your
    interest") contain none of these and are not scored: an overclaim without any of
    these words is a known blind spot, measured by the hedging and causal_overclaim
    injections.
    """
    if any(ch.isdigit() for ch in sentence):
        return True
    phrases = list(all_aliases(tax)) + cues.advice + cues.causal_hedging
    return any(has_phrase(sentence, phrase) for phrase in phrases)
