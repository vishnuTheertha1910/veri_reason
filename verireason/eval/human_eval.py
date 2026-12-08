"""Tasks 7.4-7.5: the human-evaluation pack and its analysis (ARCHITECTURE §7.3, O7).

The pack (D-012, D-013): 50 blinded letters, labelled by Vishnu alone:
- 25 natural letters, ALL from eval.default_writer (Groq) and the eval partition, so
  L_human is the default writer's human-judged error rate (§1.4);
- 25 injected letters from the held-out TEST template split, spread over the 9 types
  (2 or 3 each), so the labels can also check the verifier and the labeller.
The reader sees only a letter_uid, the plain-English reasons and tips, and the letter. No
source, type, verdict, applicant id or request_ref: a label must come from the letter.

The re-check (D-013): with no second annotator, agreement is measured test-retest. A
seeded subset of 25 of the same letters goes into a SEPARATE pack, with new uids and its
own shuffled order, so the second pass cannot be matched to the first by position or
uid. It is labelled at least human_eval.min_recheck_days after the first pass. kappa on
that overlap is INTRA-rater agreement: it measures consistency, not correctness, and
one person's bias is shared by both passes (the limitation stated in RESULTS/README).

Consensus = the first-pass labels (D-013); the verifier is compared against them.

Where the files go:
- data/human_eval/ (committed, no ids): pack.csv, recheck_pack.csv, and the two label
  sheets Vishnu fills, labels_pass1.csv and labels_pass2.csv;
- artifacts/human_eval/ (git-ignored): key.csv and recheck_key.csv, which reveal the
  answers. They stay out of the working folder until the second pass is done; the
  analysis then copies them to data/human_eval/ for the record (DATA_PLAN §5).

Runs:
    python -m verireason.eval.human_eval --build-pack --config configs/default.yaml
    python -m verireason.eval.human_eval --analyse --config configs/default.yaml
"""

import argparse
import json
import re
import shutil
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from verireason.artifacts import git_sha
from verireason.config import load_config
from verireason.eval.adjudicate import (
    natural_table,
    now_iso,
    plain_reasons,
    read_verdicts,
    require_step,
)
from verireason.eval.model_scores import current_folder
from verireason.eval.stats import rate, wilson
from verireason.eval.verifier_eval import fired, injected_verdicts_path, source_writer
from verireason.verifier.inject import ERROR_TYPES
from verireason.verifier.verify import natural_letters_with_inputs

PACK_COLUMNS = ["letter_uid", "reasons_plain", "tips_plain", "letter_text"]
LABEL_COLUMNS = ["letter_uid", "has_error", "error_types", "notes", "labelled_on"]
ERROR_LABELS = (*ERROR_TYPES, "other")
FORBIDDEN_COLUMNS = {"applicant_id", "request_ref", "SK_ID_CURR", "letter_id"}


# --- 7.4: the pack ------------------------------------------------------------------------


def pack_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["data_dir"]) / "human_eval"


def key_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["artifact_dir"]) / "human_eval"


def per_type_counts(n_injected: int, rng: np.random.Generator) -> dict[str, int]:
    """n_injected spread over the 9 types as evenly as possible; the types that get one
    extra letter (25 = 9 x 2 + 7) are drawn with the seed, not taken in list order."""
    base, extra = divmod(n_injected, len(ERROR_TYPES))
    lucky = set(rng.permutation(len(ERROR_TYPES))[:extra].tolist())
    return {t: base + (i in lucky) for i, t in enumerate(ERROR_TYPES)}


def check_no_ids(table: pd.DataFrame, applicant_ids: set[str]) -> None:
    """Raise if a blinded file could identify an applicant (CR-02, DATA_PLAN §5).

    Checks both the columns and, word-bounded, every cell: a 10-digit letter_ref may
    contain an applicant id's digits inside it, which is not a leak.
    """
    bad_columns = FORBIDDEN_COLUMNS & set(table.columns)
    if bad_columns:
        raise ValueError(f"a blinded file must not have the columns {sorted(bad_columns)}")
    if not applicant_ids:
        return
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(applicant_ids))) + r")\b")
    for column in table.columns:
        for value in table[column].astype(str):
            if pattern.search(value):
                raise ValueError(f"an applicant id appears in column {column!r}")


def build_pack(
    natural: pd.DataFrame, injected: pd.DataFrame, cfg: dict[str, Any]
) -> dict[str, Path]:
    """Write the blinded pack, the re-check pack, their keys and the blank label sheets.

    natural: natural_table rows (+ applicant_id); injected: test.parquet rows with
    writer, reasons_plain, tips_plain (+ source applicant_id). Natural rows are drawn
    first; then each injected row needs a source (source_letter_id) not yet in the pack,
    so no letter appears twice in any form (R1-01). Returns the written paths.
    Refuses to overwrite: a pack that has been labelled must never change.
    """
    he = cfg["human_eval"]
    out_dir, hidden_dir = pack_dir(cfg), key_dir(cfg)
    if (out_dir / "pack.csv").exists() or (hidden_dir / "key.csv").exists():
        raise FileExistsError(f"a pack already exists in {out_dir}; it is built once")
    rng = np.random.default_rng(he["seed"])

    writer = cfg["eval"]["default_writer"]
    pool = natural[(natural["writer"] == writer) & (natural["partition"] == "eval")]
    pool = pool.sort_values("letter_ref").reset_index(drop=True)
    if len(pool) < he["n_natural"]:
        raise ValueError(f"only {len(pool)} eval {writer} letters, need {he['n_natural']}")
    chosen_natural = pool.iloc[rng.permutation(len(pool))[: he["n_natural"]]]

    # Blinding (review R1-01): every source letter appears at most once in the pack. A
    # natural letter next to its own injected twin would give the injection away by a
    # diff and anchor the judgement of the natural one (L_human, the headline input).
    used_sources = set(chosen_natural["letter_id"])
    parts = []
    for error_type, count in per_type_counts(he["n_injected"], rng).items():
        of_type = injected[injected["error_type"] == error_type].sort_values("injected_id")
        taken = []
        for position in rng.permutation(len(of_type)):
            if len(taken) == count:
                break
            row = of_type.iloc[int(position)]
            if row["source_letter_id"] in used_sources:
                continue
            used_sources.add(row["source_letter_id"])
            taken.append(row)
        if len(taken) < count:
            raise ValueError(f"only {len(taken)} unused-source test injections of {error_type}")
        parts.append(pd.DataFrame(taken))
    chosen_injected = pd.concat(parts)

    rows = []
    for row in chosen_natural.itertuples(index=False):
        rows.append(
            {
                "source": "natural",
                "writer": row.writer,
                "error_type": "",
                "injected_id": "",
                "letter_ref": row.letter_ref,
                "mode": "",
                "reasons_plain": row.reasons_plain,
                "tips_plain": row.tips_plain,
                "letter_text": row.letter_text,
            }
        )
    for row in chosen_injected.itertuples(index=False):
        rows.append(
            {
                "source": "injected",
                "writer": row.writer,
                "error_type": row.error_type,
                "injected_id": row.injected_id,
                "letter_ref": "",
                "mode": row.mode,
                "reasons_plain": row.reasons_plain,
                "tips_plain": row.tips_plain,
                "letter_text": row.letter_text,
            }
        )
    table = pd.DataFrame(rows).iloc[rng.permutation(len(rows))].reset_index(drop=True)
    table.insert(0, "letter_uid", [f"L{i + 1:02d}" for i in range(len(table))])

    # The re-check: its own seed, new uids, its own order (D-013).
    recheck_rng = np.random.default_rng(he["recheck_seed"])
    picked = table.iloc[recheck_rng.permutation(len(table))[: he["n_recheck"]]]
    recheck = picked[PACK_COLUMNS].reset_index(drop=True)
    recheck_key = pd.DataFrame(
        {
            "recheck_uid": [f"R{i + 1:02d}" for i in range(len(recheck))],
            "letter_uid": recheck["letter_uid"],
        }
    )
    recheck["letter_uid"] = recheck_key["recheck_uid"]

    pack = table[PACK_COLUMNS]
    applicant_ids = set(natural["applicant_id"]) | set(injected["applicant_id"])
    check_no_ids(pack, applicant_ids)
    check_no_ids(recheck, applicant_ids)
    key = table[["letter_uid", "source", "writer", "error_type", "injected_id", "letter_ref"]]
    key = key.assign(mode=table["mode"])
    check_no_ids(key, applicant_ids)

    out_dir.mkdir(parents=True, exist_ok=True)
    hidden_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pack": out_dir / "pack.csv",
        "recheck_pack": out_dir / "recheck_pack.csv",
        "labels_pass1": out_dir / "labels_pass1.csv",
        "labels_pass2": out_dir / "labels_pass2.csv",
        "key": hidden_dir / "key.csv",
        "recheck_key": hidden_dir / "recheck_key.csv",
    }
    pack.to_csv(paths["pack"], index=False, encoding="utf-8")
    recheck.to_csv(paths["recheck_pack"], index=False, encoding="utf-8")
    for name, uids in (
        ("labels_pass1", pack["letter_uid"]),
        ("labels_pass2", recheck["letter_uid"]),
    ):
        sheet = pd.DataFrame({column: "" for column in LABEL_COLUMNS}, index=range(len(uids)))
        sheet["letter_uid"] = list(uids)
        sheet.to_csv(paths[name], index=False, encoding="utf-8")
    key.to_csv(paths["key"], index=False, encoding="utf-8")
    recheck_key.to_csv(paths["recheck_key"], index=False, encoding="utf-8")
    return paths


def pack_inputs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The natural table and the final test injections, with reasons for the reader."""
    natural = natural_table(cfg)
    natural["applicant_id"] = [lid.split("-", 2)[2] for lid in natural["letter_id"]]
    w_by_letter = {row["letter_id"]: w for row, _, w in natural_letters_with_inputs(cfg)}
    injected = pd.read_parquet(current_folder(cfg, "inject_test") / "test.parquet")
    injected["writer"] = [source_writer(lid) for lid in injected["source_letter_id"]]
    injected["applicant_id"] = [lid.split("-", 2)[2] for lid in injected["source_letter_id"]]
    plain = [plain_reasons(w_by_letter[lid]) for lid in injected["source_letter_id"]]
    injected["reasons_plain"] = [reasons for reasons, _ in plain]
    injected["tips_plain"] = [tips for _, tips in plain]
    return natural, injected


# --- 7.5: labels, kappa, consensus --------------------------------------------------------


def read_label_sheet(path: Path) -> pd.DataFrame:
    """A filled label sheet: has_error 0/1 on every row, known error types, a date."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = table.loc[~table["has_error"].str.strip().isin(["0", "1"]), "letter_uid"].tolist()
    if bad:
        raise ValueError(f"{path}: has_error must be 0 or 1; check {bad[:5]}")
    table["has_error"] = table["has_error"].str.strip().astype(int)
    types = []
    for value in table["error_types"]:
        chosen = [t.strip() for t in value.split(";") if t.strip()]
        unknown = [t for t in chosen if t not in ERROR_LABELS]
        if unknown:
            raise ValueError(f"{path}: unknown error types {unknown}")
        types.append(chosen)
    table["error_types"] = types
    table["labelled_on"] = [date.fromisoformat(d.strip()) for d in table["labelled_on"]]
    return table


def kappa(a: list[int], b: list[int], n_boot: int, seed: int, level: float) -> dict[str, Any]:
    """Cohen's kappa of two binary label lists on the same letters, raw agreement, and a
    percentile bootstrap CI (resampling letters).

    Raw agreement alone flatters: if 90% of letters are clean, two random labellers
    agree often. Kappa subtracts the agreement expected by chance from the label rates.
    A bootstrap sample where kappa is undefined (one label only: chance agreement 1) is
    skipped and counted; with n = 25 that can happen.
    """
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if len(a_arr) != len(b_arr) or len(a_arr) == 0:
        raise ValueError("kappa needs two non-empty label lists of the same length")

    def one_kappa(x: np.ndarray, y: np.ndarray) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # sklearn warns, then returns nan, if undefined
            return float(cohen_kappa_score(x, y, labels=[0, 1]))

    point = one_kappa(a_arr, b_arr)
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(n_boot):
        index = rng.integers(0, len(a_arr), len(a_arr))
        value = one_kappa(a_arr[index], b_arr[index])
        if not np.isnan(value):
            replicates.append(value)
    tail = (1 - level) / 2
    ci = [None, None]
    if replicates:
        ci = [float(np.quantile(replicates, tail)), float(np.quantile(replicates, 1 - tail))]
    return {
        "n": len(a_arr),
        "kappa": None if np.isnan(point) else point,
        "kappa_ci": ci,
        "ci_method": f"percentile bootstrap over letters, {n_boot} resamples",
        "n_boot_undefined": n_boot - len(replicates),
        "raw_agreement": float((a_arr == b_arr).mean()),
    }


def intra_rater(
    pass1: pd.DataFrame, pass2: pd.DataFrame, recheck_key: pd.DataFrame, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Test-retest agreement on the re-checked letters (D-013), plus the time gap.

    Refuses a second pass dated less than min_recheck_days after the last first-pass
    label: a fresh memory of the first answers would inflate kappa.
    """
    he = cfg["human_eval"]
    gap_days = (min(pass2["labelled_on"]) - max(pass1["labelled_on"])).days
    if gap_days < he["min_recheck_days"]:
        raise ValueError(
            f"the re-check is {gap_days} days after pass 1; need {he['min_recheck_days']}"
        )
    # Pass 2 is labelled under re-check uids (R01...); map them back to pack uids (L01...).
    second = pass2.rename(columns={"letter_uid": "recheck_uid"})
    second = second.merge(recheck_key, on="recheck_uid", validate="one_to_one")
    both = second.merge(pass1, on="letter_uid", suffixes=("_2", "_1"), validate="one_to_one")
    if len(both) != len(recheck_key):
        raise ValueError("every re-check letter needs a label in both passes")
    result = kappa(
        both["has_error_1"].tolist(),
        both["has_error_2"].tolist(),
        he["n_boot"],
        he["boot_seed"],
        cfg["eval"]["ci_level"],
    )
    per_type = {}
    for error_type in ERROR_LABELS:
        same = [
            (error_type in t1) == (error_type in t2)
            for t1, t2 in zip(both["error_types_1"], both["error_types_2"], strict=True)
        ]
        per_type[error_type] = float(np.mean(same))
    return {
        "what": "intra-rater (test-retest) agreement on has_error, one annotator (D-013)",
        "limitation": "measures consistency, not correctness; one person's bias is shared",
        "days_between_passes": gap_days,
        **result,
        "per_type_raw_agreement": per_type,
    }


def consensus(pass1: pd.DataFrame) -> pd.DataFrame:
    """D-013: the consensus label of each letter IS the first-pass label."""
    return pass1[["letter_uid", "has_error", "error_types"]].copy()


# --- 7.5: verifier vs humans --------------------------------------------------------------


def confusion(truth: list[int], flagged: list[bool], level: float) -> dict[str, Any]:
    """Precision, recall (with Wilson CIs), F1 and specificity of the verifier flags
    against human labels (1 = has an error)."""
    tp = sum(t == 1 and f for t, f in zip(truth, flagged, strict=True))
    fp = sum(t == 0 and f for t, f in zip(truth, flagged, strict=True))
    fn = sum(t == 1 and not f for t, f in zip(truth, flagged, strict=True))
    tn = sum(t == 0 and not f for t, f in zip(truth, flagged, strict=True))
    precision, recall = rate(tp, tp + fp), rate(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "n": len(truth),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "precision_ci": list(wilson(tp, tp + fp, level)),
        "recall": recall,
        "recall_n": tp + fn,
        "recall_ci": list(wilson(tp, tp + fn, level)),
        "f1": f1,
        "specificity": rate(tn, tn + fp),
        "specificity_n": tn + fp,
        "specificity_ci": list(wilson(tn, tn + fp, level)),
    }


def verifier_vs_humans(
    consensus_labels: pd.DataFrame, key: pd.DataFrame, verdicts: pd.DataFrame, level: float
) -> dict[str, Any]:
    """The frozen verifier against the human labels, for rules alone (deployed service)
    and combined (offline), on the mixed set and on the natural subset separately.

    verdicts: letter_uid, failed_checks. Mixed-set precision rests on a ~50% error rate
    that real traffic does not have, so the natural subset is reported on its own; its
    recall, on human-found errors, is the only recall not built from our own templates
    (R4-02), and its n is small.
    """
    table = key.merge(consensus_labels, on="letter_uid", validate="one_to_one")
    table = table.merge(verdicts, on="letter_uid", how="left", validate="one_to_one")
    if table["failed_checks"].isna().any():
        raise ValueError("a pack letter has no frozen verdict")
    out: dict[str, Any] = {}
    for component in ("rules", "combined"):
        flags = [bool(fired(failed, component)) for failed in table["failed_checks"]]
        natural = (table["source"] == "natural").tolist()
        nat_truth = [t for t, is_nat in zip(table["has_error"], natural, strict=True) if is_nat]
        nat_flags = [f for f, is_nat in zip(flags, natural, strict=True) if is_nat]
        out[component] = {
            "label": "deployed service (rules only)" if component == "rules" else "offline only",
            "mixed": confusion(table["has_error"].tolist(), flags, level),
            "natural": confusion(nat_truth, nat_flags, level),
        }
    injected = table[table["source"] == "injected"]
    missed = int((injected["has_error"] == 0).sum())
    out["humans_missed_injected"] = {
        "k": missed,
        "n": len(injected),
        "rate": rate(missed, len(injected)),
        "ci": list(wilson(missed, len(injected), level)),
        "note": "a check on the labeller, not on the verifier (§7.3 item 5)",
    }
    return out


def natural_error_rate(
    consensus_labels: pd.DataFrame, key: pd.DataFrame, writer: str, level: float
) -> dict[str, Any]:
    """L_human: the share of the default writer's natural letters with a human-found
    error, with a Wilson CI; n is the actual number of natural letters labelled."""
    table = key.merge(consensus_labels, on="letter_uid", validate="one_to_one")
    natural = table[(table["source"] == "natural") & (table["writer"] == writer)]
    k, n = int(natural["has_error"].sum()), len(natural)
    return {
        "writer": writer,
        "k": k,
        "n": n,
        "L_human": rate(k, n),
        "L_human_ci": list(wilson(k, n, level)),
    }


def pack_verdicts(cfg: dict[str, Any], key: pd.DataFrame, version: str) -> pd.DataFrame:
    """letter_uid -> failed_checks of the frozen verifier, for every pack letter."""
    natural = read_verdicts(cfg, version)
    by_ref = {
        (w, ref): f
        for w, ref, f in zip(
            natural["writer"], natural["letter_ref"], natural["failed_checks"], strict=True
        )
    }
    injected = pd.read_json(
        injected_verdicts_path(cfg, version),
        orient="records",
        lines=True,
        dtype={"injected_id": str},
    )
    by_injected = dict(zip(injected["injected_id"], injected["failed_checks"], strict=True))
    failed = []
    for row in key.itertuples(index=False):
        if row.source == "natural":
            failed.append(by_ref[(row.writer, str(row.letter_ref))])
        else:
            failed.append(by_injected[row.injected_id])
    return pd.DataFrame({"letter_uid": key["letter_uid"], "failed_checks": failed})


def run_analysis(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read both label passes and the hidden keys; write results/human/*.json."""
    version = require_step(cfg, "eval_reverified")["verifier_version"]
    level = cfg["eval"]["ci_level"]
    out_dir, hidden_dir = pack_dir(cfg), key_dir(cfg)
    pass1 = read_label_sheet(out_dir / "labels_pass1.csv")
    pass2 = read_label_sheet(out_dir / "labels_pass2.csv")
    key = pd.read_csv(hidden_dir / "key.csv", dtype=str, keep_default_na=False)
    recheck_key = pd.read_csv(hidden_dir / "recheck_key.csv", dtype=str)
    labels = consensus(pass1)
    if set(labels["letter_uid"]) != set(key["letter_uid"]):
        raise ValueError("labels_pass1.csv must label exactly the pack letters")

    results = {
        "kappa.json": intra_rater(pass1, pass2, recheck_key, cfg),
        "verifier_vs_humans.json": verifier_vs_humans(
            labels, key, pack_verdicts(cfg, key, version), level
        ),
        "natural_error_rate.json": natural_error_rate(
            labels, key, cfg["eval"]["default_writer"], level
        ),
    }
    specificity = {
        component: results["verifier_vs_humans.json"][component]["natural"]
        for component in ("rules", "combined")
    }
    results["specificity.json"] = {
        component: {
            "specificity": block["specificity"],
            "n": block["specificity_n"],
            "ci": block["specificity_ci"],
        }
        for component, block in specificity.items()
    }
    stamp = {
        "verifier_version": version,
        "annotators": "one (Vishnu), D-013",
        "git_sha": git_sha(),
        "created_at": now_iso(),
    }
    results_dir = Path(cfg["paths"]["results_dir"]) / "human"
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, body in results.items():
        (results_dir / name).write_text(
            json.dumps({**body, **stamp}, indent=2) + "\n", encoding="utf-8"
        )
    # Labelling is finished: the keys may now sit next to the pack, for the record.
    shutil.copy(hidden_dir / "key.csv", out_dir / "key.csv")
    shutil.copy(hidden_dir / "recheck_key.csv", out_dir / "recheck_key.csv")
    return {name: str(results_dir / name) for name in results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Tasks 7.4-7.5: human evaluation.")
    parser.add_argument("--config", default="configs/default.yaml")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build-pack", action="store_true")
    action.add_argument("--analyse", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.build_pack:
        require_step(cfg, "eval_reverified")  # the test set needs the frozen verifier
        natural, injected = pack_inputs(cfg)
        result = {name: str(path) for name, path in build_pack(natural, injected, cfg).items()}
    else:
        result = run_analysis(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
