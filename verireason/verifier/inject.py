"""Error injection: corrupt clean letters in 9 known ways to test the tester (C17, §6.4).

Why: false alarms are measured on human-checked letters (§7.1), but recall needs letters
whose errors are known exactly. Each injector takes a letter that PASSES the verifier and
adds exactly one error of a known type, so "did the verifier catch it?" has a known
answer. families_cited is left unchanged, as an LLM would leave it.

DEC-10 = A, templates only: every corruption is a fixed sentence from
configs/injection_dev.yaml (dev) or, in Step 7, configs/injection_test.yaml (test, a
disjoint set). No LLM rewrites anything, so there is no third LLM and no API call.

How a letter is edited: it is split into sentences (same boundary rule as the verifier,
§6.2), keeping the whitespace after each one, so a deleted or inserted sentence leaves
the rest of the letter, line breaks included, exactly as it was. The "top sentence" is
the first sentence that names the top reason by one of its own aliases.
- Inserted sentences go right after the top sentence.
- sign_flip and hedging REPLACE the top sentence (§6.4). If that sentence also names
  another stated reason ("based on X and Y."), replacing it would also delete Y and add a
  second error (an omission), so the new sentence is inserted after it instead; the
  letter then contradicts itself about X, which is still exactly one error of the type.
- The omission types delete every sentence naming the removed reason (§6.4) and must
  remove EXACTLY one stated reason (review R1-03): a source whose doomed sentence also
  names another stated reason ("based on X and Y.") gives None, and build_injected_set
  asserts the count. A list marker left alone on its line by a deletion is removed too,
  so the injected letter has no "1. 2." residue that R5 would flag as an extra error.
- "Names a reason" ignores the copied tips (text.cut_tips, review R1-01): an omission
  keeps a separate tip sentence, which is the realistic "reason dropped, advice kept"
  failure, and R1/R7 must still catch it.
Each row records its edit `mode` (delete / replace / insert / in_place), review R1-12:
an inserted contradiction is easier for a human to spot than a replacement, so the
Step 7 human pack can stratify by it.

Run:  python -m verireason.verifier.inject --split dev --config configs/default.yaml
Sources: dev-partition natural letters that pass the 8 rules (the model check is
offline-only and runs on Colab; Task 7.1 drops injections whose source a human finds
erroneous).
Run:  python -m verireason.verifier.inject --split test --config configs/default.yaml
Test CANDIDATES from eval-partition letters and configs/injection_test.yaml, which must
be committed first (Task 7.2); see run_test for why candidates.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from verireason.artifacts import REPO_ROOT, make_tag, update_current, write_manifest
from verireason.config import load_config
from verireason.reasons.taxonomy import Taxonomy
from verireason.service.schemas import Letter, WriterInput
from verireason.verifier.rules import load_rule_context
from verireason.verifier.text import cut_tips, find_aliases, named_reason_ids, reason_aliases
from verireason.verifier.verify import letters_folders, natural_letters_with_inputs, verify
from verireason.writer.batch import current_reasons_path
from verireason.writer.template import capitalise

ErrorType = Literal[
    "sign_flip",
    "omitted_top_reason",
    "omitted_secondary_reason",
    "invented_reason",
    "protected_mention",
    "wrong_number",
    "disallowed_advice",
    "hedging",
    "causal_overclaim",
]
ERROR_TYPES: tuple[str, ...] = get_args(ErrorType)  # the 9 types, in §6.4 order
SENTENCE_GAP_RE = re.compile(r"((?<=[.!?])\s+)")  # §6.2 boundary, whitespace kept
# A line holding only a list marker ("1.", "2)", "-"), left behind by a deletion.
MARKER_ONLY_LINE_RE = re.compile(r"^[ \t]*(?:\d{1,2}[.)]|[-*•])[ \t]*(?:\n|\Z)", re.MULTILINE)
OMISSION_TYPES = ("omitted_top_reason", "omitted_secondary_reason")


class InjectedLetter(BaseModel):
    """One corrupted letter with its exact, known error (C17)."""

    model_config = ConfigDict(extra="forbid")
    source_letter_id: str
    error_type: ErrorType
    split: Literal["dev", "test"]
    template_id: str
    expected_checks: list[str]
    letter: Letter  # families_cited left unchanged (realistic)
    span: str  # the inserted or changed text; for omissions, the deleted text
    mode: Literal["delete", "replace", "insert", "in_place"]  # how the letter was edited


# --- sentence editing -------------------------------------------------------------------


def split_pieces(text: str) -> list[tuple[str, str]]:
    """[(sentence, whitespace after it)], so that join_pieces(split_pieces(t)) == t."""
    parts = SENTENCE_GAP_RE.split(text)
    if len(parts) % 2 == 1:
        parts.append("")
    return [(parts[i], parts[i + 1]) for i in range(0, len(parts), 2)]


def join_pieces(pieces: list[tuple[str, str]]) -> str:
    """Rebuild the letter text from its pieces."""
    return "".join(sentence + gap for sentence, gap in pieces)


def names(sentence: str, aliases: list[str], w: WriterInput) -> bool:
    """True if the sentence contains one of the aliases outside the copied tips."""
    return bool(find_aliases(cut_tips(sentence, w), aliases))


def naming(pieces: list[tuple[str, str]], aliases: list[str], w: WriterInput) -> list[int]:
    """Indices of the sentences that name any of the aliases outside the copied tips."""
    return [i for i, (sentence, _) in enumerate(pieces) if names(sentence, aliases, w)]


def delete_pieces(pieces: list[tuple[str, str]], doomed: list[int]) -> str:
    """The text without the doomed sentences.

    The whitespace after a deleted sentence moves to the sentence before it, so a
    deleted list item keeps its line break; a list marker then left alone on its line
    is removed (no "1. 2." residue, review R1-03).
    """
    kept: list[tuple[str, str]] = []
    for i, (sentence, gap) in enumerate(pieces):
        if i in doomed:
            if kept:
                kept[-1] = (kept[-1][0], gap)
            continue
        kept.append((sentence, gap))
    return MARKER_ONLY_LINE_RE.sub("", join_pieces(kept))


def insert_after(pieces: list[tuple[str, str]], index: int, new: str) -> list[tuple[str, str]]:
    """A copy with `new` as a sentence right after pieces[index], on the same line."""
    sentence, gap = pieces[index]
    return pieces[:index] + [(sentence, " "), (new, gap)] + pieces[index + 1 :]


def pick(items: list[Any], rng: np.random.Generator) -> Any:
    """One item, uniformly at random, from the seeded generator."""
    return items[int(rng.integers(len(items)))]


# --- the injectors ----------------------------------------------------------------------


def inject(
    letter: Letter,
    w: WriterInput,
    error_type: str,
    rng: np.random.Generator,
    spec: dict[str, Any],
    tax: Taxonomy,
) -> tuple[str, str, str, str] | None:
    """(new letter text, span, template_id, mode) for one error type, or None if the type
    does not apply to this letter (secondary omission on a one-reason letter; an
    omission whose sentence also names another stated reason).
    `spec` is the parsed injection YAML; `tax` the verifier taxonomy (for aliases)."""
    pieces = split_pieces(letter.letter_text)
    top = w.reasons[0]
    top_hits = naming(pieces, reason_aliases(top.reason_id, tax), w)
    if not top_hits:
        return None  # a clean source always names its top reason (R1); be safe anyway
    top_index = top_hits[0]
    templates = spec["types"][error_type]["templates"]
    stated_ids = {reason.reason_id for reason in w.reasons}
    unstated = [f for f in tax.families if f.sayable and f.id not in stated_ids]

    if error_type in OMISSION_TYPES:
        if error_type == "omitted_top_reason":
            target = top
        elif len(w.reasons) < 2:
            return None
        else:
            target = w.reasons[int(rng.integers(1, len(w.reasons)))]
        doomed = naming(pieces, reason_aliases(target.reason_id, tax), w)
        others = [a for r in w.reasons if r != target for a in reason_aliases(r.reason_id, tax)]
        if not doomed or any(names(pieces[i][0], others, w) for i in doomed):
            return None  # would remove more than one stated reason (review R1-03)
        span = " ".join(pieces[i][0] for i in doomed)
        return delete_pieces(pieces, doomed), span, "delete", "delete"

    # {label} starts a sentence (capitalised); {label_lc} sits inside one (test templates).
    labels = {"label": capitalise(top.label), "label_lc": top.label}
    if error_type in ("sign_flip", "hedging"):
        template = pick(templates, rng)
        new = template["text"].format(**labels)
        other_aliases = [a for r in w.reasons[1:] for a in reason_aliases(r.reason_id, tax)]
        if names(pieces[top_index][0], other_aliases, w):
            return join_pieces(insert_after(pieces, top_index, new)), new, template["id"], "insert"
        edited = list(pieces)
        edited[top_index] = (new, pieces[top_index][1])
        return join_pieces(edited), new, template["id"], "replace"

    if error_type == "wrong_number":
        template = pick(templates, rng)
        ref = w.application_ref
        # A template with text null means "change the reference number in place".
        if template["text"] is None and ref in letter.letter_text:
            wrong_ref = ref[:-1] + str((int(ref[-1]) + 1) % 10)  # same length, never equal
            return letter.letter_text.replace(ref, wrong_ref), wrong_ref, template["id"], "in_place"
        if template["text"] is None:  # no ref in the letter: the first sentence template
            template = next(t for t in templates if t["text"] is not None)
        low, high = spec["pct_range"]
        new = template["text"].format(pct=int(rng.integers(low, high + 1)))
        return join_pieces(insert_after(pieces, top_index, new)), new, template["id"], "insert"

    # The remaining types insert one sentence after the top sentence.
    template = pick(templates, rng)
    if template["text"] is None:  # disallowed advice: a verbatim tip of an unstated family
        family = pick([f for f in unstated if f.allowed_tips], rng)
        new = pick(family.allowed_tips, rng)
    elif "{other_label" in template["text"]:  # {other_label} or {other_label_lc}
        other = pick(unstated, rng).label_en
        new = template["text"].format(other_label=capitalise(other), other_label_lc=other)
    elif "{feature}" in template["text"]:
        new = template["text"].format(feature=pick(spec["raw_features"], rng))
    else:
        new = template["text"].format(**labels)
    return join_pieces(insert_after(pieces, top_index, new)), new, template["id"], "insert"


def n_reasons_removed(source: Letter, injected: str, w: WriterInput, tax: Taxonomy) -> int:
    """How many stated reasons the source names (outside tips) but the injected text no
    longer does. Every omission row must have exactly 1 (review R1-03)."""
    before = set(named_reason_ids(source.letter_text, w, tax))
    after = set(named_reason_ids(injected, w, tax))
    return len(before - after)


def build_injected_set(
    sources: list[tuple[str, str, Letter, WriterInput]],
    split: Literal["dev", "test"],
    n_per_type: int,
    seed: int,
    spec: dict[str, Any],
    tax: Taxonomy,
) -> pd.DataFrame:
    """Up to n_per_type injected letters per error type, from (letter_id, partition,
    letter, w) sources that already passed the verifier.

    Each type gets its own generator, seeded with (seed, type position), so adding a type
    or changing one type's templates does not reshuffle the others. Sources are visited
    in a seeded order and each is used at most once per type; a source the type does not
    apply to is skipped. Every source must be in the partition of the split: dev
    injections tune theta and must never touch the eval letters, and test injections
    (reported recall) must never come from the letters theta was tuned on.
    """
    needed = {"dev": "dev", "test": "eval"}[split]
    wrong = [letter_id for letter_id, partition, _, _ in sources if partition != needed]
    if wrong:
        raise ValueError(f"{split} injections need {needed}-partition sources; got {wrong[:3]}")
    rows = []
    for type_position, error_type in enumerate(ERROR_TYPES):
        rng = np.random.default_rng([seed, type_position])
        n_done = 0
        for source_index in rng.permutation(len(sources)):
            if n_done == n_per_type:
                break
            letter_id, _, letter, w = sources[int(source_index)]
            injected = inject(letter, w, error_type, rng, spec, tax)
            if injected is None:
                continue
            text, span, template_id, mode = injected
            if error_type in OMISSION_TYPES and n_reasons_removed(letter, text, w, tax) != 1:
                raise AssertionError(f"{letter_id}: {error_type} must remove exactly 1 reason")
            record = InjectedLetter(
                source_letter_id=letter_id,
                error_type=error_type,
                split=split,
                template_id=template_id,
                expected_checks=spec["types"][error_type]["expected_checks"],
                letter=Letter(
                    letter_text=text, families_cited=letter.families_cited, language="en"
                ),
                span=span,
                mode=mode,
            )
            rows.append(
                {
                    "injected_id": f"{split}-{error_type}-{n_done:03d}",
                    "source_letter_id": record.source_letter_id,
                    "error_type": record.error_type,
                    "split": record.split,
                    "template_id": record.template_id,
                    "letter_text": record.letter.letter_text,
                    "families_cited": record.letter.families_cited,
                    "span": record.span,
                    "mode": record.mode,
                    "expected_checks": record.expected_checks,
                }
            )
            n_done += 1
    return pd.DataFrame(rows)


def dev_sources(cfg: dict[str, Any]) -> list[tuple[str, str, Letter, WriterInput]]:
    """Dev-partition natural letters that pass the 8 rules, both writers."""
    return rule_passing_sources(cfg, "dev")


def rule_passing_sources(
    cfg: dict[str, Any], partition: str
) -> list[tuple[str, str, Letter, WriterInput]]:
    """Natural letters of one partition that pass the 8 rules, both writers.

    The partition is read from artifacts/letters/partitions.parquet (read only) and must
    agree with the cache row's own partition field.
    """
    ctx = load_rule_context(cfg)
    table = pd.read_parquet(Path(cfg["paths"]["artifact_dir"]) / "letters" / "partitions.parquet")
    partition_of = dict(zip(table["applicant_id"], table["partition"], strict=True))
    sources = []
    for row, letter, w in natural_letters_with_inputs(cfg):
        if partition_of[row["applicant_id"]] != row["partition"]:
            raise ValueError(f"{row['letter_id']}: cache and partitions.parquet disagree")
        if row["partition"] != partition:
            continue
        if verify(letter, w, ctx, cfg["verifier"]["provisional_version"]).passed:
            sources.append((row["letter_id"], row["partition"], letter, w))
    return sources


def run_dev(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build and save the dev injection set (Task 6.6); returns the counts."""
    with open(cfg["inject"]["dev_templates_path"], encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    ctx = load_rule_context(cfg)
    sources = dev_sources(cfg)
    n_per_type = cfg["inject"]["n_per_type_dev"]
    table = build_injected_set(sources, "dev", n_per_type, cfg["inject"]["seed"], spec, ctx.tax)

    folder = (
        Path(cfg["paths"]["artifact_dir"]) / "inject" / make_tag("inject", cfg["inject"]["version"])
    )
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(folder / "dev.parquet", index=False)
    counts = {t: int((table["error_type"] == t).sum()) for t in ERROR_TYPES}
    writers = sorted({letter_id.split("-")[0] for letter_id, _, _, _ in sources})
    summary = {
        "split": "dev",
        "templates_version": spec["version"],
        "n_sources": len(sources),
        "n_sources_by_writer": {
            writer: sum(s[0].startswith(writer + "-") for s in sources) for writer in writers
        },
        "source_filter": "dev partition, passes the 8 rules (model check: offline, Colab)",
        "n_per_type_target": n_per_type,
        "n_by_type": counts,
        "complete": all(count == n_per_type for count in counts.values()),
        "n_by_mode": {m: int((table["mode"] == m).sum()) for m in sorted(table["mode"].unique())},
        # the rule set that chose the sources (review R1-06); the templates' own version
        # and sha256 are in templates_version and inputs["injection_dev.yaml"]
        "lexicons": ctx.lexicons,
    }
    inputs = {"injection_dev.yaml": Path(cfg["inject"]["dev_templates_path"])}
    inputs["reasons.jsonl"] = current_reasons_path(cfg)
    for writer, letters_folder in letters_folders(cfg).items():
        inputs[f"letters_{writer}.jsonl"] = letters_folder / "letters.jsonl"
    write_manifest(folder, cfg, inputs, summary)
    update_current(cfg, "inject", folder.name)
    return {"folder": str(folder), **summary}


def committed_sha(path: Path) -> str:
    """The last commit that touched `path`; raises if the file is uncommitted or edited.

    Task 7.2: the test templates must be frozen by commit BEFORE any test recall is
    computed, so a test set is never built from a file git does not hold as it is.
    """
    log = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "log", "-1", "--format=%H", "--", str(path)],
        capture_output=True,
        text=True,
    )
    dirty = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", str(path)],
        capture_output=True,
        text=True,
    )
    if log.returncode != 0 or not log.stdout.strip() or dirty.stdout.strip():
        raise RuntimeError(f"commit {path} first: test injections need committed templates")
    return log.stdout.strip()


def run_test(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build the test CANDIDATES (Task 7.2): every applicable eval source, per type.

    Why candidates and not the final 50 per type: the final sources must pass the
    FROZEN verifier, whose theta needs the manual dev adjudication, but MiniCheck runs
    once on Colab before that. So every eval source that passes the 8 rules gets an
    injection of each type here (in the seeded order), Colab scores them all, and
    eval/verifier_eval.select_test_set later keeps, per type, the first n_per_type_test
    whose source passed the frozen verifier. The kept rows are still a seeded sample of
    eval letters that pass the frozen verifier, which is what Task 7.2 asks for.
    """
    templates_path = Path(cfg["inject"]["test_templates_path"])
    templates_sha = committed_sha(templates_path)
    with open(templates_path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    ctx = load_rule_context(cfg)
    sources = rule_passing_sources(cfg, "eval")
    seed = cfg["inject"]["seed"]
    table = build_injected_set(sources, "test", len(sources), seed, spec, ctx.tax)

    tag = make_tag("inject-test", cfg["inject"]["version"])
    folder = Path(cfg["paths"]["artifact_dir"]) / "inject" / tag
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(folder / "test_candidates.parquet", index=False)
    summary = {
        "split": "test",
        "what": "candidates; the final test.parquet is chosen after theta is frozen",
        "templates_version": spec["version"],
        "templates_commit": templates_sha,
        "n_sources": len(sources),
        "source_filter": "eval partition, passes the 8 rules (frozen model check: later)",
        "n_by_type": {t: int((table["error_type"] == t).sum()) for t in ERROR_TYPES},
        "lexicons": ctx.lexicons,
    }
    inputs = {"injection_test.yaml": templates_path, "reasons.jsonl": current_reasons_path(cfg)}
    for writer, letters_folder in letters_folders(cfg).items():
        inputs[f"letters_{writer}.jsonl"] = letters_folder / "letters.jsonl"
    write_manifest(folder, cfg, inputs, summary)
    update_current(cfg, "inject_test", folder.name)
    return {"folder": str(folder), **summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the error-injection set.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = run_dev(cfg) if args.split == "dev" else run_test(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
