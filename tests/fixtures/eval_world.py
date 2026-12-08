"""A tiny Step 7 world on disk: letters caches, partitions, dev injections, test
candidates and a Colab-style MiniCheck scores file made with a fake scorer.

Shaped like the real artefacts, so adjudicate / verifier_eval / human_eval read them
through the same code as the real run, with no real data and no MiniCheck.
"""

import copy
import json
from pathlib import Path

import pandas as pd
import yaml
from fixtures.letters import cache_row, make_reasons, write_artifacts

from verireason.eval.model_scores import RecordingScorer, save_scores
from verireason.reasons.engine import to_writer_input
from verireason.service.schemas import Letter
from verireason.verifier.inject import build_injected_set
from verireason.verifier.model_check import ModelChecker
from verireason.verifier.rules import load_rule_context

REPO_ROOT = Path(__file__).resolve().parents[2]
EMPLOY = (
    "employment_stability",
    "specific",
    "your employment history and the type of work you do",
    [],
)
DEBT = (
    "existing_debt",
    "specific",
    "the credit and debt recorded in your name at the credit bureau",
    [],
)
CITED = ["employment_stability", "existing_debt"]
# The fake MiniCheck doubts any sentence holding one of these words, and trusts the rest.
DOUBTFUL_WORDS = ("favour", "minor", "proves", "default", "strength", "small", "marginal")


class FakeMiniCheck:
    """prob 0.2 for a doubtful sentence, else 0.9: a clean letter passes at theta 0.5."""

    def score(self, document, claims):
        return [0.2 if any(w in c.lower() for w in DOUBTFUL_WORDS) else 0.9 for c in claims]


def letter_text(ref: str, contact: str, extra: str = "") -> str:
    """The Groq shape: a numbered list of the two reasons; `extra` goes after item 2."""
    return (
        f"Dear Applicant,\n\nYour loan application (reference {ref}) has been declined. The "
        "decision was based on the following factors:\n\n1. Your employment history and the "
        "type of work you do.\n2. The credit and debt recorded in your name at the credit "
        f"bureau.{extra}\n\nIf you wish to discuss this decision, please contact "
        f"{contact}.\n\nSincerely,\nExample Finance Ltd"
    )


def ref_of(applicant_id: str) -> str:
    """A 10-digit synthetic ref per applicant (digits only, as CR-02 refs are)."""
    return str(1000000000 + int(applicant_id[1:]) * 7919)


def make_world(verifier_cfg: dict, tmp_path: Path, n_dev: int = 12, n_eval: int = 12) -> dict:
    """Write the world under tmp_path and return a cfg pointing at it.

    Eval letters every 4th one carry a protected mention (rule failure); every 4th + 1
    a hedge the fake MiniCheck doubts (model-check failure only). Gemini gets 3 eval
    letters. A copy of configs/default.yaml is written to tmp_path/config.yaml, with
    the verifier paths absolute, so freeze_theta can edit it.
    """
    cfg = copy.deepcopy(verifier_cfg)
    cfg["paths"] = {
        "data_dir": str(tmp_path / "data"),
        "artifact_dir": str(tmp_path / "artifacts"),
        "results_dir": str(tmp_path / "results"),
    }
    cfg["inject"]["test_templates_path"] = str(REPO_ROOT / "configs" / "injection_test.yaml")
    contact = cfg["letter"]["grievance_contact"]
    ids = [f"a{i}" for i in range(n_dev + n_eval)]
    refs = {a: ref_of(a) for a in ids}
    partition = {a: ("dev" if i < n_dev else "eval") for i, a in enumerate(ids)}
    reasons = [make_reasons(a, [EMPLOY, DEBT]) for a in ids]
    rows: dict[str, list[dict]] = {"groq": [], "gemini": []}
    for i, a in enumerate(ids):
        extra = ""
        if partition[a] == "eval" and i % 4 == 0:
            extra = " Your age was also considered."
        elif partition[a] == "eval" and i % 4 == 1:
            extra = " Your employment history may have played a minor role."
        text = letter_text(refs[a], contact, extra)
        rows["groq"].append(cache_row("groq", a, refs[a], text, CITED, partition[a]))
    for a in ids[n_dev : n_dev + 3]:
        text = letter_text(refs[a], contact)
        rows["gemini"].append(cache_row("gemini", a, refs[a], text, CITED, "eval"))
    artifact_dir = write_artifacts(cfg, reasons, refs, rows)
    pd.DataFrame({"applicant_id": ids, "partition": [partition[a] for a in ids]}).to_parquet(
        artifact_dir / "letters" / "partitions.parquet", index=False
    )

    ctx = load_rule_context(cfg)
    by_id = {r.applicant_id: r for r in reasons}
    w_by_letter = {}
    sources = {"dev": [], "eval": []}  # letters with no planted error
    for writer_rows in rows.values():
        for row in writer_rows:
            w = to_writer_input(by_id[row["applicant_id"]], cfg, row["letter_ref"])
            w_by_letter[row["letter_id"]] = w
            letter = Letter.model_validate(row["letter"])
            if letter.letter_text == letter_text(row["letter_ref"], contact):
                sources[row["partition"]].append((row["letter_id"], row["partition"], letter, w))
    with open(cfg["inject"]["dev_templates_path"], encoding="utf-8") as f:
        dev_spec = yaml.safe_load(f)
    with open(cfg["inject"]["test_templates_path"], encoding="utf-8") as f:
        test_spec = yaml.safe_load(f)
    dev = build_injected_set(sources["dev"], "dev", 3, 5, dev_spec, ctx.tax)
    test = build_injected_set(sources["eval"], "test", len(sources["eval"]), 6, test_spec, ctx.tax)
    for tag, name, table in (("inject-dev-t", "dev", dev), ("inject-test-t", "test", test)):
        folder = artifact_dir / "inject" / tag
        folder.mkdir(parents=True, exist_ok=True)
        file_name = "dev.parquet" if name == "dev" else "test_candidates.parquet"
        table.to_parquet(folder / file_name, index=False)
    current_path = artifact_dir / "CURRENT.json"
    current = json.loads(current_path.read_text(encoding="utf-8"))
    current.update({"inject": "inject-dev-t", "inject_test": "inject-test-t"})
    current_path.write_text(json.dumps(current), encoding="utf-8")

    # The Colab step, with the fake model: record every claim of every letter.
    recorder = RecordingScorer(FakeMiniCheck())
    checker = ModelChecker(cfg["verifier"]["model_check"], ctx.cues, ctx.tax, recorder)
    for writer_rows in rows.values():
        for row in writer_rows:
            checker.check(Letter.model_validate(row["letter"]), w_by_letter[row["letter_id"]])
    for table in (dev, test):
        for row in table.itertuples(index=False):
            letter = Letter(
                letter_text=row.letter_text, families_cited=list(row.families_cited), language="en"
            )
            checker.check(letter, w_by_letter[row.source_letter_id])
    save_scores(cfg, recorder.table(), {"note": "fake MiniCheck (tests)"})

    config_copy = tmp_path / "config.yaml"
    text = (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    config_copy.write_text(text, encoding="utf-8")
    cfg["_config_path"] = str(config_copy)
    return cfg


def fill(path: Path, labels: dict[str, str], default: str) -> None:
    """Play Vishnu: label every row of an adjudication sheet (default unless named)."""
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    sheet["adjudication"] = [labels.get(i, default) for i in sheet["letter_id"]]
    sheet.to_csv(path, index=False)


def frozen_world(verifier_cfg: dict, tmp_path: Path) -> dict:
    """The mini world after Task 7.1 steps 1-3 (one dev letter marked erroneous)."""
    from verireason.eval import adjudicate

    cfg = make_world(verifier_cfg, tmp_path)
    sheet = adjudicate.sample_dev(adjudicate.natural_table(cfg), 40, 1)
    adjudicate.write_new_csv(sheet, adjudicate.dev_adjudication_path(cfg))
    fill(adjudicate.dev_adjudication_path(cfg), {"groq-p1-a3": "erroneous"}, "clean")
    adjudicate.run_tune_freeze(cfg, cfg["_config_path"])
    cfg = reload_frozen(cfg)
    adjudicate.run_reverify(cfg)
    return cfg


def reload_frozen(cfg: dict) -> dict:
    """cfg with the verifier version and theta re-read from the edited config copy."""
    with open(cfg["_config_path"], encoding="utf-8") as f:
        written = yaml.safe_load(f)["verifier"]
    fresh = copy.deepcopy(cfg)
    fresh["verifier"]["version"] = written["version"]
    fresh["verifier"]["model_check"]["theta"] = written["model_check"]["theta"]
    return fresh
