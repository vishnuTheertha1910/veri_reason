"""Task 7.1: calibrate theta on human-checked dev letters, freeze it, re-verify, adjudicate.

Why the strict order (ARCHITECTURE §7.1, R2-02): theta decides which letters the model
check fails. If theta were tuned after looking at eval failures, or the failures were
sampled from verdicts of an older theta, the reported precision would describe a
verifier that never existed. So the four steps run strictly in this order, and the code
refuses any other order:
1. Vishnu adjudicates <= eval.n_dev_adjudication seeded DEV natural letters as clean or
   erroneous (artifacts/letters/dev_adjudication.csv). Dev injections whose source he
   marks erroneous are dropped (their "one known error" label would be wrong).
2. tune_theta on the dev injections + the dev-clean letters only; freeze_theta writes
   theta into the config and bumps verifier.version.
3. Every EVAL natural letter is re-verified with the frozen verifier into a new
   verdicts-<frozen version>.jsonl per writer.
4. sample_failures draws <= eval.n_failures_per_writer failing letters per writer from
   the step-3 verdicts only (it raises on any other version, v-prov included); Vishnu
   adjudicates them; summarize_adjudication writes results/eval/adjudication.json.
Each step is stamped in results/eval/calibration_order.json, and record_step refuses a
step whose predecessor is missing or whose time is not later (timestamps 1 < 2 < 3 < 4).

The model check is answered from the Colab scores file (eval/model_scores.py), because
MiniCheck is not installed locally (DEC-09).

Runs (in this order):
    python -m verireason.eval.adjudicate --sample-dev        -> Vishnu fills the CSV
    python -m verireason.eval.adjudicate --tune-freeze
    python -m verireason.eval.adjudicate --reverify
    python -m verireason.eval.adjudicate --sample-failures   -> Vishnu fills the CSV
    python -m verireason.eval.adjudicate --summarize
"""

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from verireason.artifacts import git_sha, sha256_file
from verireason.config import load_config
from verireason.eval.model_scores import (
    checked_scores_sha256,
    current_folder,
    injected_items,
    offline_checker,
)
from verireason.eval.stats import rate, wilson
from verireason.service.schemas import WriterInput
from verireason.verifier.model_check import ModelChecker
from verireason.verifier.rules import load_rule_context
from verireason.verifier.verify import (
    letters_folders,
    natural_letters_with_inputs,
    read_jsonl_rows,
    verify,
)

CALIBRATION_STEPS = ("dev_adjudication", "theta_frozen", "eval_reverified", "failures_sampled")
DEV_LABELS = ("clean", "erroneous")
FAILURE_LABELS = ("true_error", "false_alarm")
# What Vishnu reads to judge a letter; the label columns he fills come first.
READING_COLUMNS = ["reasons_plain", "tips_plain", "letter_text"]


# --- paths --------------------------------------------------------------------------------


def dev_adjudication_path(cfg: dict[str, Any]) -> Path:
    """DATA_PLAN §5: not committed (letter ids contain the applicant id)."""
    return Path(cfg["paths"]["artifact_dir"]) / "letters" / "dev_adjudication.csv"


def failure_adjudication_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["artifact_dir"]) / "letters" / "adjudication.csv"


def order_log_path(cfg: dict[str, Any]) -> Path:
    """Committed: it holds times, counts and hashes, no letter ids."""
    return Path(cfg["paths"]["results_dir"]) / "eval" / "calibration_order.json"


def now_iso() -> str:
    """Microseconds, so two steps run by a script in the same second still differ."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


# --- the order log ------------------------------------------------------------------------


def read_order_log(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check_order(log: dict[str, Any]) -> None:
    """Raise unless the recorded steps are a prefix of CALIBRATION_STEPS with strictly
    increasing times. Run on every write, so a hand-edited log is caught too."""
    previous_at = None
    for index, step in enumerate(CALIBRATION_STEPS):
        if step not in log:
            later = [s for s in CALIBRATION_STEPS[index + 1 :] if s in log]
            if later:
                raise ValueError(f"step {later[0]!r} is recorded but {step!r} is not")
            return
        at = datetime.fromisoformat(log[step]["at"])
        if previous_at is not None and at <= previous_at:
            raise ValueError(f"step {step!r} is not later than the step before it")
        previous_at = at


def record_step(path: Path, step: str, info: dict[str, Any], at: str | None = None) -> None:
    """Stamp one calibration step; refuse a repeat, a skipped step or an earlier time."""
    log = read_order_log(path)
    if step in log:
        raise ValueError(f"step {step!r} is already recorded in {path}; steps run once")
    log[step] = {"at": at or now_iso(), **info}
    check_order(log)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")


def require_step(cfg: dict[str, Any], step: str) -> dict[str, Any]:
    """The log entry of a step that must already be done, or a clear error."""
    log = read_order_log(order_log_path(cfg))
    check_order(log)
    if step not in log:
        raise ValueError(f"run the {step!r} step first (Task 7.1 order, ARCHITECTURE §7.1)")
    return log[step]


def frozen_version(cfg: dict[str, Any]) -> str:
    """The verifier version every reported number must use: the one frozen in step 2.

    Also checks that the config still holds it, so a later config edit cannot slip a
    different theta into an evaluation.
    """
    frozen = require_step(cfg, "theta_frozen")
    model_cfg = cfg["verifier"]["model_check"]
    if cfg["verifier"]["version"] != frozen["verifier_version"] or (
        model_cfg["theta"] != frozen["theta"]
    ):
        raise ValueError("the config's verifier version or theta differs from the frozen ones")
    return frozen["verifier_version"]


# --- letter tables ------------------------------------------------------------------------


def plain_reasons(w: WriterInput) -> tuple[str, str]:
    """The supplied reasons and tips in plain English, for a human reader (§7.3).

    It shows only what the writer was given (labels and tips), never ids or numbers.
    """
    reasons = [f"{i}. {reason.label}" for i, reason in enumerate(w.reasons, start=1)]
    tips = [f"- {tip}" for reason in w.reasons for tip in reason.allowed_tips]
    return "\n".join(reasons), "\n".join(tips) if tips else "(no tips supplied)"


def natural_table(cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per cached natural letter: ids, partition and what a reader needs."""
    rows = []
    for row, letter, w in natural_letters_with_inputs(cfg):
        reasons_plain, tips_plain = plain_reasons(w)
        rows.append(
            {
                "letter_id": row["letter_id"],
                "writer": row["writer"],
                "partition": row["partition"],
                "letter_ref": row["letter_ref"],
                "reasons_plain": reasons_plain,
                "tips_plain": tips_plain,
                "letter_text": letter.letter_text,
            }
        )
    return pd.DataFrame(rows)


def seeded_sample(table: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to n rows in a seeded random order. Sorting by letter_id first makes the draw
    depend only on which letters exist, not on the order they were cached in."""
    ordered = table.sort_values("letter_id").reset_index(drop=True)
    order = np.random.default_rng(seed).permutation(len(ordered))
    return ordered.iloc[order[: min(n, len(ordered))]].reset_index(drop=True)


def write_new_csv(table: pd.DataFrame, path: Path) -> None:
    """Write a CSV Vishnu will fill by hand; never overwrite one (it may hold his work)."""
    if path.exists():
        raise FileExistsError(f"{path} exists and may hold manual labels; move it away first")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8")


# --- step 1: dev adjudication -------------------------------------------------------------


def sample_dev(letters: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to n seeded DEV-partition natural letters, as a blank adjudication sheet.

    Dev only: theta must never be tuned on a letter that is later reported (§6.3).
    """
    dev = letters[letters["partition"] == "dev"]
    sample = seeded_sample(dev, n, seed)
    sheet = sample[["letter_id", "writer"]].copy()
    sheet["adjudication"] = ""
    sheet["note"] = ""
    for column in READING_COLUMNS:
        sheet[column] = sample[column]
    return sheet


def read_labels(path: Path, allowed: tuple[str, ...]) -> pd.DataFrame:
    """A filled adjudication CSV; raises if any row is blank or has an unknown label."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    labels = table["adjudication"].str.strip()
    bad = table.loc[~labels.isin(allowed), "letter_id"].tolist()
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows not labelled {allowed}, e.g. {bad[:3]}")
    table["adjudication"] = labels
    return table


# --- step 2: tune and freeze theta --------------------------------------------------------


def theta_curve(
    dev_injected: pd.DataFrame, dev_clean: pd.DataFrame, grid: list[float]
) -> pd.DataFrame:
    """For each theta: how many model-check targets fail, and how many clean letters do.

    A letter fails the model check when its lowest claim support is below theta (the
    same strict "<" as ModelChecker). Targets are the dev injections whose type lists
    "model_check" among its expected checks (§6.4): the omission, number and protected
    types add nothing a grounding model can see, so counting them would only shrink the
    recall side of the trade-off.
    """
    is_target = [("model_check" in checks) for checks in dev_injected["expected_checks"]]
    targets = dev_injected.loc[is_target, "min_support_prob"].to_numpy()
    clean = dev_clean["min_support_prob"].to_numpy()
    if len(targets) == 0 or len(clean) == 0:
        raise ValueError("theta tuning needs model-check injections and dev-clean letters")
    rows = []
    for theta in grid:
        caught = int((targets < theta).sum())
        false_alarms = int((clean < theta).sum())
        recall = caught / len(targets)
        false_alarm_rate = false_alarms / len(clean)
        rows.append(
            {
                "theta": theta,
                "n_targets": len(targets),
                "n_caught": caught,
                "recall": recall,
                "n_clean": len(clean),
                "n_false_alarms": false_alarms,
                "false_alarm_rate": false_alarm_rate,
                "youden_j": recall - false_alarm_rate,
            }
        )
    return pd.DataFrame(rows)


def tune_theta(dev_injected: pd.DataFrame, dev_clean: pd.DataFrame, grid: list[float]) -> float:
    """The theta with the largest Youden J (recall - false-alarm rate) on the dev pool.

    Youden J weighs a missed error and a false alarm equally, and needs no extra
    threshold to pre-register. Ties go to the LOWEST theta: it fails fewer letters, so
    of equally good settings we pick the one with fewer false alarms.
    """
    curve = theta_curve(dev_injected, dev_clean, grid)
    best = curve["youden_j"].max()
    tied = curve[np.isclose(curve["youden_j"], best)]
    return float(tied["theta"].min())


VERIFIER_LINE = re.compile(r"^verifier:")
TOP_LEVEL_LINE = re.compile(r"^[^\s#]")
VERSION_LINE = re.compile(r"^(  version: )(\S+)(.*)$")
MODEL_CHECK_LINE = re.compile(r"^  model_check:")
SECOND_LEVEL_LINE = re.compile(r"^  [^\s#]")
THETA_LINE = re.compile(r"^(    theta: )(\S+)(.*)$")


def bumped(version: str) -> str:
    """v0 -> v1, v1 -> v2. Anything else (e.g. v-prov) is refused."""
    match = re.fullmatch(r"v(\d+)", version)
    if match is None:
        raise ValueError(f"cannot bump verifier version {version!r}; expected v<number>")
    return f"v{int(match.group(1)) + 1}"


def freeze_theta(cfg_path: str | Path, theta: float, dev_adjudication: str | Path) -> str:
    """Write theta into verifier.model_check.theta, bump verifier.version, return it.

    Refuses to run before step 1 (no or incomplete dev_adjudication.csv). The YAML is
    edited line by line, not re-dumped, so every comment in the config survives; the
    result is re-read to prove both values landed.
    """
    dev_adjudication = Path(dev_adjudication)
    if not dev_adjudication.exists():
        raise FileNotFoundError(
            f"{dev_adjudication} is missing: theta is frozen only after the dev "
            "adjudication (Task 7.1 step 1)"
        )
    read_labels(dev_adjudication, DEV_LABELS)
    cfg_path = Path(cfg_path)
    # newline="": keep the file's own line endings; a trailing "\r" stays in group 3.
    with open(cfg_path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    in_verifier = in_model_check = False
    new_version = None
    n_theta = 0
    for i, line in enumerate(lines):
        if TOP_LEVEL_LINE.match(line):
            in_verifier = bool(VERIFIER_LINE.match(line))
            in_model_check = False
            continue
        if not in_verifier:
            continue
        if SECOND_LEVEL_LINE.match(line):
            in_model_check = bool(MODEL_CHECK_LINE.match(line))
        version_match = VERSION_LINE.match(line)
        if version_match and not in_model_check:
            new_version = bumped(version_match.group(2))
            lines[i] = version_match.group(1) + new_version + version_match.group(3)
        theta_match = THETA_LINE.match(line)
        if theta_match and in_model_check:
            lines[i] = theta_match.group(1) + repr(float(theta)) + theta_match.group(3)
            n_theta += 1
    if new_version is None or n_theta != 1:
        raise ValueError(f"{cfg_path}: did not find exactly one verifier version and theta")
    with open(cfg_path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines))
    written = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["verifier"]
    if written["version"] != new_version or written["model_check"]["theta"] != float(theta):
        raise RuntimeError(f"{cfg_path}: the frozen values did not round-trip")
    return new_version


def min_support(checker: ModelChecker, items: list) -> list[float]:
    """The lowest claim support of each (id, letter, w): independent of theta."""
    return [checker.check(letter, w).min_support_prob for _, letter, w in items]


def run_tune_freeze(cfg: dict[str, Any], cfg_path: str | Path) -> dict[str, Any]:
    """Step 2: tune on the dev pool, write theta_tuning.csv, freeze, stamp steps 1 and 2."""
    log = read_order_log(order_log_path(cfg))
    if "theta_frozen" in log:
        raise ValueError("theta is already frozen; it is tuned once (§6.3)")
    adjudication_file = dev_adjudication_path(cfg)
    if not adjudication_file.exists():
        raise FileNotFoundError(f"{adjudication_file} is missing: run --sample-dev and fill it")
    labels = read_labels(adjudication_file, DEV_LABELS)
    clean_ids = set(labels.loc[labels["adjudication"] == "clean", "letter_id"])
    erroneous_ids = set(labels.loc[labels["adjudication"] == "erroneous", "letter_id"])

    ctx = load_rule_context(cfg)
    checker = offline_checker(cfg, ctx)
    natural = natural_letters_with_inputs(cfg)
    # R1-05: only dev letters may tune theta; a pasted-in eval letter would leak eval data.
    partition_of = {row["letter_id"]: row["partition"] for row, _, _ in natural}
    not_dev = [i for i in labels["letter_id"] if partition_of.get(i) != "dev"]
    if not_dev:
        raise ValueError(f"dev_adjudication.csv holds non-dev letters, e.g. {not_dev[:3]}")
    w_by_letter = {row["letter_id"]: w for row, _, w in natural}
    clean_items = [(row["letter_id"], letter, w) for row, letter, w in natural]
    clean_items = [item for item in clean_items if item[0] in clean_ids]
    dev_clean = pd.DataFrame({"min_support_prob": min_support(checker, clean_items)})

    dev_injections_file = current_folder(cfg, "inject") / "dev.parquet"
    injected = pd.read_parquet(dev_injections_file)
    kept = injected[~injected["source_letter_id"].isin(erroneous_ids)].reset_index(drop=True)
    kept["min_support_prob"] = min_support(checker, injected_items(kept, w_by_letter))

    grid = cfg["eval"]["theta_grid"]
    curve = theta_curve(kept, dev_clean, grid)
    theta = tune_theta(kept, dev_clean, grid)
    curve_path = Path(cfg["paths"]["results_dir"]) / "eval" / "theta_tuning.csv"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(curve_path, index=False)

    old_version = cfg["verifier"]["version"]
    new_version = freeze_theta(cfg_path, theta, adjudication_file)
    saved_at = datetime.fromtimestamp(adjudication_file.stat().st_mtime, UTC)
    log_path = order_log_path(cfg)
    record_step(
        log_path,
        "dev_adjudication",
        {
            "file_sha256": sha256_file(adjudication_file),
            "n_letters": len(labels),
            "n_clean": len(clean_ids),
            "n_erroneous": len(erroneous_ids),
            "n_by_writer": labels["writer"].value_counts().to_dict(),
            "time_is": "the CSV's last save (file modification time)",
        },
        at=saved_at.isoformat(timespec="microseconds"),
    )
    summary = {
        "theta": theta,
        "verifier_version": new_version,
        "previous_version": old_version,
        "n_dev_clean": len(dev_clean),
        "n_dev_injections_kept": len(kept),
        "n_dev_injections_dropped": len(injected) - len(kept),
        "objective": "max Youden J on model-check targets; ties -> lowest theta",
        "curve": str(curve_path),
        # R1-07: theta is a function of exactly these dev inputs; anyone can recompute it.
        "inputs_sha256": {
            "dev_adjudication.csv": sha256_file(adjudication_file),
            "dev.parquet": sha256_file(dev_injections_file),
            "minicheck_scores.parquet": checked_scores_sha256(cfg),
        },
        "git_sha": git_sha(),
    }
    record_step(log_path, "theta_frozen", summary)
    return summary


# --- step 3: re-verify the eval letters with the frozen verifier --------------------------


def verdicts_file(folder: Path, version: str) -> Path:
    return folder / f"verdicts-{version}.jsonl"


def run_reverify(cfg: dict[str, Any]) -> dict[str, Any]:
    """Step 3: every eval natural letter, rules + model check at the frozen theta.

    Writes a NEW verdicts-<frozen>.jsonl per writer (never over an existing file), so
    frozen and provisional verdicts can never mix (DATA_PLAN §5).
    """
    version = frozen_version(cfg)
    if "eval_reverified" in read_order_log(order_log_path(cfg)):
        raise ValueError("the eval letters are already re-verified; this step runs once")
    folders = letters_folders(cfg)
    for folder in folders.values():  # check every file before writing any
        if verdicts_file(folder, version).exists():
            raise FileExistsError(f"{verdicts_file(folder, version)} exists; runs once")
    ctx = load_rule_context(cfg)
    checker = offline_checker(cfg, ctx)
    rows_by_writer: dict[str, list[dict[str, Any]]] = {}
    for row, letter, w in natural_letters_with_inputs(cfg):
        if row["partition"] != "eval":
            continue
        verdict = verify(letter, w, ctx, version, checker)
        rows_by_writer.setdefault(row["writer"], []).append(
            {
                "letter_id": row["letter_id"],
                "writer": row["writer"],
                "partition": row["partition"],
                "letter_ref": row["letter_ref"],
                "verifier_version": version,
                "lexicons": ctx.lexicons,
                "verdict": verdict.model_dump(),
            }
        )
    files = {}
    for writer, rows in rows_by_writer.items():
        path = verdicts_file(folders[writer], version)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        files[writer] = sha256_file(path)
    info = {
        "verifier_version": version,
        "n_letters_by_writer": {writer: len(rows) for writer, rows in rows_by_writer.items()},
        "verdict_files_sha256": files,
        "git_sha": git_sha(),
    }
    record_step(order_log_path(cfg), "eval_reverified", info)
    return info


def read_verdicts(cfg: dict[str, Any], version: str) -> pd.DataFrame:
    """All writers' verdicts-<version>.jsonl as one table, one row per letter.

    Rows are taken as written (their own verifier_version included), so that
    sample_failures can check them rather than trust the file name.
    """
    rows = []
    for folder in letters_folders(cfg).values():
        path = verdicts_file(folder, version)
        if not path.exists():
            continue
        for row in read_jsonl_rows(path):
            rows.append(
                {
                    "letter_id": row["letter_id"],
                    "writer": row["writer"],
                    "letter_ref": row["letter_ref"],
                    "verifier_version": row["verifier_version"],
                    "passed": row["verdict"]["passed"],
                    "failed_checks": row["verdict"]["failed_checks"],
                    "model_check_skipped": row["verdict"]["model_check_skipped"],
                }
            )
    return pd.DataFrame(rows)


# --- step 4: sample and summarise the failures --------------------------------------------


def sample_failures(
    verdicts: pd.DataFrame, writer: str, n: int, seed: int, frozen_version: str
) -> pd.DataFrame:
    """Up to n seeded failing letters of one writer, as a blank adjudication sheet.

    Raises if ANY verdict is from another verifier version (e.g. "v-prov"): a failure
    found by a provisional theta says nothing about the frozen verifier's precision.
    """
    versions = sorted(set(verdicts["verifier_version"]))
    wrong = [version for version in versions if version != frozen_version]
    if wrong:
        raise ValueError(f"verdicts from version(s) {wrong}; only {frozen_version!r} may be used")
    failing = verdicts[(verdicts["writer"] == writer) & (~verdicts["passed"].astype(bool))]
    sample = seeded_sample(failing, n, seed)
    sheet = sample[["letter_id", "writer", "verifier_version"]].copy()
    sheet["failed_checks"] = [";".join(checks) for checks in sample["failed_checks"]]
    sheet["adjudication"] = ""
    sheet["note"] = ""
    return sheet


def run_sample_failures(cfg: dict[str, Any]) -> dict[str, Any]:
    """Step 4: the adjudication sheet for every writer, from the frozen verdicts only."""
    version = require_step(cfg, "eval_reverified")["verifier_version"]
    verdicts = read_verdicts(cfg, version)
    letters = natural_table(cfg).set_index("letter_id")
    n = cfg["eval"]["n_failures_per_writer"]
    sheets = []
    for writer in sorted(set(verdicts["writer"])):
        sheet = sample_failures(verdicts, writer, n, cfg["eval"]["adjudication_seed"], version)
        sheets.append(sheet)
    table = pd.concat(sheets, ignore_index=True)
    for column in READING_COLUMNS:
        table[column] = [letters.loc[letter_id, column] for letter_id in table["letter_id"]]
    write_new_csv(table, failure_adjudication_path(cfg))
    info = {
        "verifier_version": version,
        "n_sampled_by_writer": table["writer"].value_counts().to_dict(),
        "n_per_writer_cap": n,
    }
    record_step(order_log_path(cfg), "failures_sampled", info)
    return info


def summarize_adjudication(
    adjudicated: pd.DataFrame, verdicts: pd.DataFrame, level: float
) -> dict[str, Any]:
    """Per writer: raw L_verifier, adjudicated precision (Wilson CI), L_verifier_adj.

    - raw L_verifier = failing eval letters / all eval letters (both components on);
    - precision_natural = true errors / adjudicated failures;
    - L_verifier_adj = raw L_verifier x precision_natural (§7.1). It inherits the
      uncertainty of both factors, so it is reported as a point, next to both CIs.
    """
    out: dict[str, Any] = {}
    for writer in sorted(set(verdicts["writer"])):
        mine = verdicts[verdicts["writer"] == writer]
        n_letters = len(mine)
        n_failed = int((~mine["passed"].astype(bool)).sum())
        judged = adjudicated[adjudicated["writer"] == writer]
        n_judged = len(judged)
        n_true = int((judged["adjudication"] == "true_error").sum())
        raw = rate(n_failed, n_letters)
        precision = rate(n_true, n_judged)
        out[writer] = {
            "n_letters": n_letters,
            "n_failed": n_failed,
            "L_verifier_raw": raw,
            "L_verifier_raw_ci": list(wilson(n_failed, n_letters, level)),
            "n_adjudicated": n_judged,
            "n_true_error": n_true,
            "n_false_alarm": n_judged - n_true,
            "precision_natural": precision,
            "precision_natural_ci": list(wilson(n_true, n_judged, level)),
            "L_verifier_adj": raw * precision if precision is not None else None,
        }
    return out


def run_summarize(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write results/eval/adjudication.json from the filled failure sheet."""
    version = require_step(cfg, "failures_sampled")["verifier_version"]
    adjudicated = read_labels(failure_adjudication_path(cfg), FAILURE_LABELS)
    if set(adjudicated["verifier_version"]) != {version}:
        raise ValueError("the adjudication sheet holds verdicts of another verifier version")
    verdicts = read_verdicts(cfg, version)
    summary = {
        "verifier_version": version,
        "ci": f"Wilson {cfg['eval']['ci_level']}",
        "note": "small n by design (D-012: <= 30 adjudicated failures per writer)",
        "by_writer": summarize_adjudication(adjudicated, verdicts, cfg["eval"]["ci_level"]),
        "git_sha": git_sha(),
        "created_at": now_iso(),
    }
    out = Path(cfg["paths"]["results_dir"]) / "eval" / "adjudication.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 7.1: calibrate, freeze, adjudicate.")
    parser.add_argument("--config", default="configs/default.yaml")
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--sample-dev", "--tune-freeze", "--reverify", "--sample-failures"):
        action.add_argument(flag, action="store_true")
    action.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.sample_dev:
        sheet = sample_dev(
            natural_table(cfg), cfg["eval"]["n_dev_adjudication"], cfg["eval"]["adjudication_seed"]
        )
        write_new_csv(sheet, dev_adjudication_path(cfg))
        result: dict[str, Any] = {
            "sheet": str(dev_adjudication_path(cfg)),
            "n_letters": len(sheet),
            "n_by_writer": sheet["writer"].value_counts().to_dict(),
        }
    elif args.tune_freeze:
        result = run_tune_freeze(cfg, args.config)
    elif args.reverify:
        result = run_reverify(cfg)
    elif args.sample_failures:
        result = run_sample_failures(cfg)
    else:
        result = run_summarize(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
