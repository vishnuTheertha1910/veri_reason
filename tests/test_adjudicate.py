"""Tests for verireason.eval.adjudicate (BUILD_PLAN Task 7.1, ARCHITECTURE §7.1).

The order guards are the point of this task: freeze_theta refuses to run without a
complete dev_adjudication.csv; sample_failures refuses any verdict that is not from the
frozen version (v-prov included); the calibration log refuses steps out of order or
with times that do not increase (1 < 2 < 3 < 4).
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fixtures.eval_world import fill, frozen_world, make_world, reload_frozen

from verireason.artifacts import sha256_file
from verireason.eval import adjudicate
from verireason.eval.adjudicate import (
    CALIBRATION_STEPS,
    bumped,
    check_order,
    freeze_theta,
    read_labels,
    record_step,
    sample_dev,
    sample_failures,
    summarize_adjudication,
    theta_curve,
    tune_theta,
)
from verireason.eval.model_scores import scores_path

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID = [0.1, 0.3, 0.5, 0.7, 0.9]


def letters_table(n_dev: int, n_eval: int) -> pd.DataFrame:
    rows = []
    for i in range(n_dev + n_eval):
        rows.append(
            {
                "letter_id": f"groq-p1-{i:03d}",
                "writer": "groq",
                "partition": "dev" if i < n_dev else "eval",
                "letter_ref": str(1000000000 + i),
                "reasons_plain": "1. a reason",
                "tips_plain": "(no tips supplied)",
                "letter_text": f"letter {i}",
            }
        )
    return pd.DataFrame(rows)


# --- step 1 -------------------------------------------------------------------------------


def test_sample_dev_takes_only_dev_letters_up_to_n_and_is_seeded():
    letters = letters_table(n_dev=30, n_eval=30)
    sheet = sample_dev(letters, n=10, seed=4206)
    assert len(sheet) == 10
    dev_ids = set(letters.loc[letters["partition"] == "dev", "letter_id"])
    assert set(sheet["letter_id"]) <= dev_ids
    assert sheet["letter_id"].is_unique
    assert list(sheet.columns[:4]) == ["letter_id", "writer", "adjudication", "note"]
    assert (sheet["adjudication"] == "").all()
    again = sample_dev(letters.sample(frac=1, random_state=1), n=10, seed=4206)
    pd.testing.assert_frame_equal(sheet, again)  # cache order does not matter
    assert len(sample_dev(letters, n=100, seed=1)) == 30  # all of them if fewer


def test_read_labels_rejects_blank_or_unknown_rows(tmp_path):
    path = tmp_path / "adj.csv"
    pd.DataFrame({"letter_id": ["x", "y"], "adjudication": ["clean", ""]}).to_csv(path)
    with pytest.raises(ValueError, match="1 rows not labelled"):
        read_labels(path, ("clean", "erroneous"))
    pd.DataFrame({"letter_id": ["x", "y"], "adjudication": ["clean", " Erroneous"]}).to_csv(path)
    with pytest.raises(ValueError):
        read_labels(path, ("clean", "erroneous"))
    pd.DataFrame({"letter_id": ["x", "y"], "adjudication": ["clean", " erroneous "]}).to_csv(path)
    assert list(read_labels(path, ("clean", "erroneous"))["adjudication"]) == [
        "clean",
        "erroneous",
    ]


# --- step 2 -------------------------------------------------------------------------------


def toy_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Targets mostly below 0.5, clean letters mostly above it; one omission row (not a
    model-check target) sits at 0.05 and must not move the choice."""
    injected = pd.DataFrame(
        {
            "min_support_prob": [0.05, 0.2, 0.25, 0.4, 0.6, 0.05],
            "expected_checks": [["model_check"]] * 5 + [["missing_reason"]],
        }
    )
    clean = pd.DataFrame({"min_support_prob": [0.35, 0.8, 0.85, 0.9, 0.95]})
    return injected, clean


def test_theta_curve_counts_targets_and_false_alarms_with_strict_less_than():
    injected, clean = toy_pool()
    curve = theta_curve(injected, clean, GRID).set_index("theta")
    assert curve.loc[0.5, "n_targets"] == 5  # the omission row is not a target
    assert curve.loc[0.5, "n_caught"] == 4  # 0.05, 0.2, 0.25, 0.4
    assert curve.loc[0.5, "n_false_alarms"] == 1  # 0.35
    assert curve.loc[0.5, "youden_j"] == pytest.approx(4 / 5 - 1 / 5)
    boundary = theta_curve(injected, clean, [0.2]).iloc[0]
    assert boundary["n_caught"] == 1  # 0.2 is not < 0.2


def test_tune_theta_picks_the_best_youden_j():
    injected, clean = toy_pool()
    # J: 0.1 -> 0.2, 0.3 -> 0.6, 0.5 -> 0.6, 0.7 -> 1.0 - 0.2 = 0.8, 0.9 -> 1.0 - 0.6 = 0.4
    assert tune_theta(injected, clean, GRID) == 0.7


def test_tune_theta_breaks_ties_towards_the_lower_theta():
    injected, clean = toy_pool()
    assert tune_theta(injected, clean, [0.3, 0.5]) == 0.3  # both J = 0.6


def test_tune_theta_needs_both_pools():
    injected, clean = toy_pool()
    with pytest.raises(ValueError):
        tune_theta(injected, clean.iloc[:0], GRID)


def filled_dev_csv(path: Path) -> Path:
    pd.DataFrame(
        {"letter_id": ["groq-p1-1"], "writer": ["groq"], "adjudication": ["clean"], "note": [""]}
    ).to_csv(path, index=False)
    return path


def config_copy(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    shutil.copy(REPO_ROOT / "configs" / "default.yaml", path)
    return path


def test_freeze_theta_refuses_without_dev_adjudication(tmp_path):
    cfg_path = config_copy(tmp_path)
    before = cfg_path.read_bytes()
    with pytest.raises(FileNotFoundError, match="dev adjudication"):
        freeze_theta(cfg_path, 0.35, tmp_path / "dev_adjudication.csv")
    assert cfg_path.read_bytes() == before


def test_freeze_theta_refuses_an_unfinished_dev_adjudication(tmp_path):
    cfg_path = config_copy(tmp_path)
    before = cfg_path.read_bytes()
    csv = tmp_path / "dev_adjudication.csv"
    pd.DataFrame({"letter_id": ["a", "b"], "adjudication": ["clean", ""]}).to_csv(csv)
    with pytest.raises(ValueError):
        freeze_theta(cfg_path, 0.35, csv)
    assert cfg_path.read_bytes() == before


def test_freeze_theta_writes_theta_bumps_version_and_keeps_everything_else(tmp_path):
    cfg_path = config_copy(tmp_path)
    before = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    before_lines = cfg_path.read_bytes().split(b"\n")
    version = freeze_theta(cfg_path, 0.35, filled_dev_csv(tmp_path / "dev.csv"))
    after = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert version == bumped(before["verifier"]["version"])
    assert after["verifier"]["version"] == version
    assert after["verifier"]["model_check"]["theta"] == 0.35
    assert after["verifier"]["provisional_version"] == "v-prov"  # untouched
    after["verifier"]["version"] = before["verifier"]["version"]
    after["verifier"]["model_check"]["theta"] = before["verifier"]["model_check"]["theta"]
    assert after == before  # nothing else changed
    after_lines = cfg_path.read_bytes().split(b"\n")
    assert len(after_lines) == len(before_lines)
    pairs = zip(before_lines, after_lines, strict=True)
    changed = [i for i, (a, b) in enumerate(pairs) if a != b]
    assert len(changed) == 2  # only the two value lines; every comment is kept


def test_bumped_refuses_the_provisional_version():
    assert bumped("v0") == "v1" and bumped("v9") == "v10"
    with pytest.raises(ValueError):
        bumped("v-prov")


# --- the order log ------------------------------------------------------------------------


def test_record_step_enforces_the_order_and_increasing_times(tmp_path):
    log = tmp_path / "order.json"
    with pytest.raises(ValueError, match="'dev_adjudication' is not"):
        record_step(log, "theta_frozen", {}, at="2026-01-10T00:00:00+00:00")
    record_step(log, "dev_adjudication", {}, at="2026-01-10T00:00:00+00:00")
    with pytest.raises(ValueError, match="not later"):
        record_step(log, "theta_frozen", {}, at="2026-01-10T00:00:00+00:00")
    with pytest.raises(ValueError, match="already recorded"):
        record_step(log, "dev_adjudication", {}, at="2026-01-11T00:00:00+00:00")
    record_step(log, "theta_frozen", {}, at="2026-01-10T00:00:01+00:00")
    with pytest.raises(ValueError, match="'eval_reverified' is not"):
        record_step(log, "failures_sampled", {}, at="2026-01-12T00:00:00+00:00")
    record_step(log, "eval_reverified", {})
    record_step(log, "failures_sampled", {})
    stamps = json.loads(log.read_text(encoding="utf-8"))
    assert list(stamps) == list(CALIBRATION_STEPS)
    times = [stamps[step]["at"] for step in CALIBRATION_STEPS]
    assert times == sorted(times) and len(set(times)) == 4


def test_check_order_catches_a_hand_edited_log():
    good = {
        "dev_adjudication": {"at": "2026-01-10T00:00:00+00:00"},
        "theta_frozen": {"at": "2026-01-10T01:00:00+00:00"},
    }
    check_order(good)
    swapped = {**good, "theta_frozen": {"at": "2026-01-09T00:00:00+00:00"}}
    with pytest.raises(ValueError):
        check_order(swapped)
    gap = {"dev_adjudication": good["dev_adjudication"], "eval_reverified": {"at": "x"}}
    with pytest.raises(ValueError):
        check_order(gap)


# --- step 4 -------------------------------------------------------------------------------


def verdicts_table(version: str = "v1") -> pd.DataFrame:
    rows = []
    for i in range(20):
        writer = "groq" if i < 15 else "gemini"
        failed = [] if i % 3 else ["protected_mention"]
        rows.append(
            {
                "letter_id": f"{writer}-p1-{i:03d}",
                "writer": writer,
                "letter_ref": str(1000000000 + i),
                "verifier_version": version,
                "passed": not failed,
                "failed_checks": failed,
                "model_check_skipped": False,
            }
        )
    return pd.DataFrame(rows)


def test_sample_failures_takes_failing_letters_of_one_writer_up_to_n():
    verdicts = verdicts_table()
    sheet = sample_failures(verdicts, "groq", n=3, seed=4206, frozen_version="v1")
    assert len(sheet) == 3
    failing = set(verdicts.loc[~verdicts["passed"] & (verdicts["writer"] == "groq"), "letter_id"])
    assert set(sheet["letter_id"]) <= failing
    assert (sheet["failed_checks"] == "protected_mention").all()
    assert (sheet["verifier_version"] == "v1").all()
    everything = sample_failures(verdicts, "groq", n=30, seed=4206, frozen_version="v1")
    assert len(everything) == len(failing) == 5
    again = sample_failures(verdicts, "groq", n=3, seed=4206, frozen_version="v1")
    pd.testing.assert_frame_equal(sheet, again)


@pytest.mark.parametrize("stray_version", ["v-prov", "v0", "v2"])
def test_sample_failures_refuses_any_verdict_not_from_the_frozen_version(stray_version):
    """Even one stray row (here a passing one of another writer) is refused."""
    verdicts = verdicts_table()
    verdicts.loc[19, "verifier_version"] = stray_version
    with pytest.raises(ValueError, match=stray_version):
        sample_failures(verdicts, "groq", n=3, seed=1, frozen_version="v1")


def test_sample_failures_refuses_a_whole_provisional_file():
    with pytest.raises(ValueError, match="v-prov"):
        sample_failures(verdicts_table("v-prov"), "groq", n=3, seed=1, frozen_version="v1")


def test_summarize_adjudication_math():
    """groq: 5 of 15 fail, 4 of 5 adjudicated are true -> L_adj = 5/15 * 4/5 = 0.2667."""
    verdicts = verdicts_table()
    groq_failing = verdicts.loc[~verdicts["passed"] & (verdicts["writer"] == "groq"), "letter_id"]
    adjudicated = pd.DataFrame(
        {
            "letter_id": list(groq_failing),
            "writer": "groq",
            "adjudication": ["true_error"] * 4 + ["false_alarm"],
        }
    )
    out = summarize_adjudication(adjudicated, verdicts, level=0.95)
    groq = out["groq"]
    assert (groq["n_letters"], groq["n_failed"], groq["n_adjudicated"]) == (15, 5, 5)
    assert groq["L_verifier_raw"] == pytest.approx(5 / 15)
    assert groq["precision_natural"] == pytest.approx(0.8)
    assert groq["L_verifier_adj"] == pytest.approx(5 / 15 * 0.8)
    low, high = groq["precision_natural_ci"]
    assert low < 0.8 < high
    gemini = out["gemini"]  # 2 of 5 fail (i = 15, 18), none adjudicated: no precision, no L_adj
    assert gemini["n_failed"] == 2
    assert gemini["precision_natural"] is None and gemini["L_verifier_adj"] is None
    assert gemini["precision_natural_ci"] == [None, None]


# --- the four steps end to end, on the mini world -----------------------------------------


def test_the_four_steps_run_only_in_order_on_the_mini_world(verifier_cfg, tmp_path):
    cfg = make_world(verifier_cfg, tmp_path)
    cfg_path = cfg["_config_path"]
    config_before = Path(cfg_path).read_bytes()

    # Nothing may run before its predecessor.
    with pytest.raises(FileNotFoundError):
        adjudicate.run_tune_freeze(cfg, cfg_path)
    with pytest.raises(ValueError, match="theta_frozen"):
        adjudicate.run_reverify(cfg)
    with pytest.raises(ValueError, match="eval_reverified"):
        adjudicate.run_sample_failures(cfg)
    assert Path(cfg_path).read_bytes() == config_before

    # Step 1: the dev sheet holds dev letters only; Vishnu marks one erroneous.
    sheet = sample_dev(adjudicate.natural_table(cfg), 40, cfg["eval"]["adjudication_seed"])
    assert set(sheet["letter_id"]) == {f"groq-p1-a{i}" for i in range(12)}
    adjudicate.write_new_csv(sheet, adjudicate.dev_adjudication_path(cfg))
    with pytest.raises(FileExistsError):  # never overwrite manual labels
        adjudicate.write_new_csv(sheet, adjudicate.dev_adjudication_path(cfg))
    with pytest.raises(ValueError, match="not labelled"):  # still blank
        adjudicate.run_tune_freeze(cfg, cfg_path)
    fill(adjudicate.dev_adjudication_path(cfg), {"groq-p1-a3": "erroneous"}, "clean")

    # Step 2: tune on the fake scores; the doubtful injections fall at 0.2, clean at 0.9.
    frozen = adjudicate.run_tune_freeze(cfg, cfg_path)
    assert frozen["verifier_version"] == "v1" and 0.2 < frozen["theta"] <= 0.9
    assert frozen["n_dev_injections_dropped"] == int(
        (
            pd.read_parquet(
                Path(cfg["paths"]["artifact_dir"]) / "inject" / "inject-dev-t" / "dev.parquet"
            )["source_letter_id"]
            == "groq-p1-a3"
        ).sum()
    )
    with pytest.raises(ValueError, match="already frozen"):
        adjudicate.run_tune_freeze(cfg, cfg_path)
    with pytest.raises(ValueError, match="differs from the frozen"):
        adjudicate.run_reverify(cfg)  # stale in-memory config: still v0
    cfg = reload_frozen(cfg)

    # Step 3: eval letters only, both writers, a new file per writer.
    reverified = adjudicate.run_reverify(cfg)
    assert reverified["n_letters_by_writer"] == {"groq": 12, "gemini": 3}
    verdicts = adjudicate.read_verdicts(cfg, "v1")
    groq = verdicts[verdicts["writer"] == "groq"].set_index("letter_id")
    assert groq.loc["groq-p1-a12", "failed_checks"] == ["protected_mention"]  # i % 4 == 0
    assert groq.loc["groq-p1-a13", "failed_checks"] == ["model_check"]  # the hedge
    assert not groq["model_check_skipped"].any()
    with pytest.raises(ValueError, match="already re-verified"):
        adjudicate.run_reverify(cfg)

    # Step 4: a stray provisional verdict file must not be enough to sample from.
    sampled = adjudicate.run_sample_failures(cfg)
    assert sampled["n_sampled_by_writer"] == {"groq": 6}
    sheet = pd.read_csv(adjudicate.failure_adjudication_path(cfg), dtype=str)
    assert set(sheet["verifier_version"]) == {"v1"}
    fill(adjudicate.failure_adjudication_path(cfg), {}, "true_error")
    summary = adjudicate.run_summarize(cfg)
    assert summary["by_writer"]["groq"]["precision_natural"] == 1.0
    assert summary["by_writer"]["groq"]["L_verifier_raw"] == pytest.approx(6 / 12)
    assert summary["by_writer"]["gemini"]["n_failed"] == 0

    # The stamps are in order 1 < 2 < 3 < 4.
    log = json.loads(adjudicate.order_log_path(cfg).read_text(encoding="utf-8"))
    assert list(log) == list(CALIBRATION_STEPS)
    check_order(log)


def test_sample_failures_refuses_a_provisional_verdict_file_on_disk(verifier_cfg, tmp_path):
    """The v-prov case through the real reader: rows keep their own version."""
    cfg = make_world(verifier_cfg, tmp_path)
    folder = Path(cfg["paths"]["artifact_dir"]) / "letters" / "groq"
    folder = next(folder.iterdir())
    row = {
        "letter_id": "groq-p1-a12",
        "writer": "groq",
        "letter_ref": "x",
        "verifier_version": "v-prov",
        "verdict": {"passed": False, "failed_checks": ["x"], "model_check_skipped": True},
    }
    # A v-prov row slipped into the frozen file name must still be refused.
    (folder / "verdicts-v1.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    verdicts = adjudicate.read_verdicts(cfg, "v1")
    with pytest.raises(ValueError, match="v-prov"):
        sample_failures(verdicts, "groq", 30, 1, "v1")


def test_tune_freeze_refuses_an_eval_letter_in_the_dev_sheet(verifier_cfg, tmp_path):
    """R1-05: a hand-pasted eval letter must not reach the theta pool."""
    cfg = make_world(verifier_cfg, tmp_path)
    sheet = sample_dev(adjudicate.natural_table(cfg), 40, 1)
    sheet.loc[0, "letter_id"] = "groq-p1-a12"  # an eval letter
    adjudicate.write_new_csv(sheet, adjudicate.dev_adjudication_path(cfg))
    fill(adjudicate.dev_adjudication_path(cfg), {}, "clean")
    before = Path(cfg["_config_path"]).read_bytes()
    with pytest.raises(ValueError, match="non-dev letters"):
        adjudicate.run_tune_freeze(cfg, cfg["_config_path"])
    assert Path(cfg["_config_path"]).read_bytes() == before


def test_theta_freeze_stamps_its_input_hashes(verifier_cfg, tmp_path):
    """R1-07: the log names the exact dev sheet, dev injections and scores theta came from."""
    cfg = frozen_world(verifier_cfg, tmp_path)
    log = json.loads(adjudicate.order_log_path(cfg).read_text(encoding="utf-8"))
    stamped = log["theta_frozen"]["inputs_sha256"]
    assert stamped["dev_adjudication.csv"] == log["dev_adjudication"]["file_sha256"]
    assert stamped["minicheck_scores.parquet"] == sha256_file(scores_path(cfg))
    dev_file = Path(cfg["paths"]["artifact_dir"]) / "inject" / "inject-dev-t" / "dev.parquet"
    assert stamped["dev.parquet"] == sha256_file(dev_file)
