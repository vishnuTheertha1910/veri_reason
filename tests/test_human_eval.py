"""Tests for verireason.eval.human_eval (Tasks 7.4-7.5, §7.3, D-012, D-013).

Pack: 50 rows (25 natural, all default-writer eval letters; 25 injected, 2-3 per type),
blinded columns only, seeded, a separate hidden key, no applicant id anywhere; the
re-check pack has its own uids and order and no first-pass answers.
Analysis: kappa matches a hand calculation; the re-check gap is enforced; consensus is
the first pass; verifier-vs-humans counts on a toy set.
"""

import copy
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fixtures.eval_world import frozen_world

from verireason.eval import human_eval, verifier_eval
from verireason.eval.human_eval import (
    LABEL_COLUMNS,
    PACK_COLUMNS,
    build_pack,
    check_no_ids,
    consensus,
    intra_rater,
    kappa,
    natural_error_rate,
    per_type_counts,
    read_label_sheet,
    verifier_vs_humans,
)
from verireason.eval.stats import wilson
from verireason.verifier.inject import ERROR_TYPES


def natural_pool() -> pd.DataFrame:
    rows = []
    for i in range(60):
        writer = "gemini" if i >= 50 else "groq"
        partition = "dev" if i < 10 else "eval"
        applicant_id = str(100000 + i)
        rows.append(
            {
                "letter_id": f"{writer}-p1-{applicant_id}",
                "applicant_id": applicant_id,
                "writer": writer,
                "partition": partition,
                "letter_ref": str(5550000000 + i),
                "reasons_plain": "1. your employment history",
                "tips_plain": "(no tips supplied)",
                "letter_text": f"Natural letter {i}, reference {5550000000 + i}.",
            }
        )
    return pd.DataFrame(rows)


def injected_pool() -> pd.DataFrame:
    rows = []
    for t, error_type in enumerate(ERROR_TYPES):
        for j in range(5):
            applicant_id = str(200000 + t * 5 + j)  # one source per row (R1-01)
            rows.append(
                {
                    "injected_id": f"test-{error_type}-{j:03d}",
                    "source_letter_id": f"groq-p1-{applicant_id}",
                    "applicant_id": applicant_id,
                    "error_type": error_type,
                    "writer": "groq",
                    "mode": "insert",
                    "reasons_plain": "1. your employment history",
                    "tips_plain": "(no tips supplied)",
                    "letter_text": f"Injected {error_type} {j}.",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def pack_cfg(verifier_cfg, tmp_path):
    cfg = copy.deepcopy(verifier_cfg)
    cfg["paths"] = {
        "data_dir": str(tmp_path / "data"),
        "artifact_dir": str(tmp_path / "artifacts"),
        "results_dir": str(tmp_path / "results"),
    }
    return cfg


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# --- 7.4: the pack ------------------------------------------------------------------------


def test_pack_has_50_blinded_rows_and_a_separate_hidden_key(pack_cfg):
    paths = build_pack(natural_pool(), injected_pool(), pack_cfg)
    pack, key = read(paths["pack"]), read(paths["key"])
    assert len(pack) == 50 and list(pack.columns) == PACK_COLUMNS
    assert paths["key"].parent != paths["pack"].parent  # hidden from the working folder
    assert "artifacts" in str(paths["key"])
    assert list(key["letter_uid"]) == list(pack["letter_uid"]) and pack["letter_uid"].is_unique
    assert (key["source"] == "natural").sum() == 25 and (key["source"] == "injected").sum() == 25


def test_pack_natural_rows_are_all_default_writer_eval_letters(pack_cfg):
    natural = natural_pool()
    paths = build_pack(natural, injected_pool(), pack_cfg)
    key = read(paths["key"])
    chosen = key[key["source"] == "natural"]
    assert set(chosen["writer"]) == {pack_cfg["eval"]["default_writer"]} == {"groq"}
    eval_groq = natural[(natural["writer"] == "groq") & (natural["partition"] == "eval")]
    assert set(chosen["letter_ref"]) <= set(eval_groq["letter_ref"])


def test_pack_injected_rows_cover_every_type_2_or_3_times(pack_cfg):
    paths = build_pack(natural_pool(), injected_pool(), pack_cfg)
    key = read(paths["key"])
    counts = key.loc[key["source"] == "injected", "error_type"].value_counts()
    assert set(counts.index) == set(ERROR_TYPES)
    assert counts.sum() == 25 and set(counts) <= {2, 3}


def test_pack_has_no_applicant_or_request_ids(pack_cfg):
    natural, injected = natural_pool(), injected_pool()
    paths = build_pack(natural, injected, pack_cfg)
    ids = set(natural["applicant_id"]) | set(injected["applicant_id"])
    for name in ("pack", "recheck_pack", "key", "recheck_key", "labels_pass1"):
        text = paths[name].read_text(encoding="utf-8")
        for column in ("applicant_id", "request_ref", "SK_ID_CURR", "letter_id"):
            assert column not in text
        assert not any(applicant_id in text.split(",") for applicant_id in ids)


def test_check_no_ids_catches_a_leak_but_not_digits_inside_a_ref():
    table = pd.DataFrame({"letter_text": ["Your reference is 5551000009."]})
    check_no_ids(table, {"100000"})  # "5551000009" contains no word "100000"
    with pytest.raises(ValueError, match="applicant id"):
        check_no_ids(pd.DataFrame({"letter_text": ["Applicant 100000."]}), {"100000"})
    with pytest.raises(ValueError, match="columns"):
        check_no_ids(pd.DataFrame({"applicant_id": ["x"]}), set())


def test_pack_is_seeded_and_refuses_to_be_rebuilt(pack_cfg, tmp_path):
    first = build_pack(natural_pool(), injected_pool(), pack_cfg)
    with pytest.raises(FileExistsError):
        build_pack(natural_pool(), injected_pool(), pack_cfg)
    other = copy.deepcopy(pack_cfg)
    other["paths"] = {k: v + "_again" for k, v in pack_cfg["paths"].items()}
    second = build_pack(natural_pool().sample(frac=1, random_state=3), injected_pool(), other)
    for name in ("pack", "key", "recheck_pack", "recheck_key"):
        pd.testing.assert_frame_equal(read(first[name]), read(second[name]))


def test_recheck_pack_is_a_separate_reshuffled_blind_subset(pack_cfg):
    paths = build_pack(natural_pool(), injected_pool(), pack_cfg)
    pack, recheck = read(paths["pack"]), read(paths["recheck_pack"])
    recheck_key = read(paths["recheck_key"])
    assert len(recheck) == pack_cfg["human_eval"]["n_recheck"] == 25
    assert list(recheck.columns) == PACK_COLUMNS  # no label columns shipped
    assert all(uid.startswith("R") for uid in recheck["letter_uid"])
    assert list(recheck_key["recheck_uid"]) == list(recheck["letter_uid"])
    by_uid = pack.set_index("letter_uid")
    for recheck_uid, letter_uid, text in zip(
        recheck_key["recheck_uid"], recheck_key["letter_uid"], recheck["letter_text"], strict=True
    ):
        assert by_uid.loc[letter_uid, "letter_text"] == text, recheck_uid
    pack_order = [list(pack["letter_uid"]).index(uid) for uid in recheck_key["letter_uid"]]
    assert pack_order != sorted(pack_order)  # not in the first pass's order
    sheet2 = read(paths["labels_pass2"])
    assert list(sheet2.columns) == LABEL_COLUMNS
    assert (sheet2["has_error"] == "").all()  # blank: no pass-1 answers inside


def test_pack_refuses_too_few_letters(pack_cfg):
    natural = natural_pool()
    natural = natural[natural["writer"] == "gemini"]
    with pytest.raises(ValueError, match="only"):
        build_pack(natural, injected_pool(), pack_cfg)


def shared_source_pools() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every injection's source is one of the 60 Groq eval natural letters, and each
    source carries several types: drawing the two halves independently would almost
    surely put a natural letter next to its own injected twin (review R1-01)."""
    natural = natural_pool()
    extra = natural[natural["writer"] == "groq"].copy()
    extra["letter_id"] = [f"groq-p1-{300000 + i}" for i in range(len(extra))]
    extra["applicant_id"] = [str(300000 + i) for i in range(len(extra))]
    extra["letter_ref"] = [str(6660000000 + i) for i in range(len(extra))]
    extra["partition"] = "eval"
    natural = pd.concat([natural, extra], ignore_index=True)
    sources = natural.loc[
        (natural["writer"] == "groq") & (natural["partition"] == "eval"), "letter_id"
    ].tolist()
    rows = []
    for t, error_type in enumerate(ERROR_TYPES):
        for j in range(12):
            source = sources[(t * 5 + j) % len(sources)]
            rows.append(
                {
                    "injected_id": f"test-{error_type}-{j:03d}",
                    "source_letter_id": source,
                    "applicant_id": source.split("-")[2],
                    "error_type": error_type,
                    "writer": "groq",
                    "mode": "insert",
                    "reasons_plain": "1. your employment history",
                    "tips_plain": "(no tips supplied)",
                    "letter_text": f"Injected {error_type} {j}.",
                }
            )
    return natural, pd.DataFrame(rows)


def test_pack_has_no_shared_sources(pack_cfg):
    """R1-01: no injected row's source is a natural pack letter or another injected row's."""
    natural, injected = shared_source_pools()
    paths = build_pack(natural, injected, pack_cfg)
    key = read(paths["key"])
    source_of_injected = dict(
        zip(injected["injected_id"], injected["source_letter_id"], strict=True)
    )
    letter_of_ref = dict(zip(natural["letter_ref"], natural["letter_id"], strict=True))
    natural_sources = [letter_of_ref[r] for r in key.loc[key["source"] == "natural", "letter_ref"]]
    injected_sources = [
        source_of_injected[i] for i in key.loc[key["source"] == "injected", "injected_id"]
    ]
    assert len(injected_sources) == 25
    assert len(set(injected_sources)) == 25  # each source at most once across types
    assert not set(injected_sources) & set(natural_sources)  # no natural/injected twins


def test_pack_raises_when_a_type_runs_out_of_unused_sources(pack_cfg):
    natural, injected = shared_source_pools()
    one_source = injected["error_type"] == "hedging"
    injected.loc[one_source, "source_letter_id"] = injected.loc[one_source].iloc[0][
        "source_letter_id"
    ]
    with pytest.raises(ValueError, match="unused-source"):
        build_pack(natural, injected, pack_cfg)


def test_per_type_counts_sum_and_spread():
    counts = per_type_counts(25, np.random.default_rng(0))
    assert sum(counts.values()) == 25 and set(counts.values()) == {2, 3}
    assert sum(per_type_counts(9, np.random.default_rng(0)).values()) == 9


# --- 7.5: kappa ---------------------------------------------------------------------------

A = [1, 1, 0, 0, 1, 0, 1, 0, 0, 0]
B = [1, 0, 0, 0, 1, 0, 1, 1, 0, 0]


def test_kappa_matches_the_hand_calculation():
    """p_o = 8/10 = 0.8; both label 1 on 4/10, so p_e = 0.4*0.4 + 0.6*0.6 = 0.52;
    kappa = (0.8 - 0.52) / (1 - 0.52) = 0.28 / 0.48 = 0.58333."""
    result = kappa(A, B, n_boot=200, seed=1, level=0.95)
    assert result["kappa"] == pytest.approx(0.28 / 0.48)
    assert result["raw_agreement"] == pytest.approx(0.8)
    assert result["n"] == 10
    low, high = result["kappa_ci"]
    assert low < result["kappa"] < high <= 1.0


def test_kappa_perfect_and_chance_and_undefined():
    assert kappa(A, A, 50, 1, 0.95)["kappa"] == pytest.approx(1.0)
    flipped = [1 - x for x in A]
    assert kappa(A, flipped, 50, 1, 0.95)["kappa"] < 0
    constant = kappa([0] * 6, [0] * 6, 50, 1, 0.95)  # chance agreement is 1: undefined
    assert constant["kappa"] is None and constant["raw_agreement"] == 1.0
    assert constant["kappa_ci"] == [None, None] and constant["n_boot_undefined"] == 50
    with pytest.raises(ValueError):
        kappa([1, 0], [1], 10, 1, 0.95)


def test_kappa_bootstrap_is_seeded():
    assert kappa(A, B, 100, 7, 0.95) == kappa(A, B, 100, 7, 0.95)


# --- 7.5: label sheets, re-check, consensus -----------------------------------------------


def sheet(uids, has_error, day, types=None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "letter_uid": uids,
            "has_error": has_error,
            "error_types": types or [""] * len(uids),
            "notes": "",
            "labelled_on": [day.isoformat()] * len(uids),
        }
    )


def write_and_read(table, path):
    table.to_csv(path, index=False)
    return read_label_sheet(path)


def test_read_label_sheet_validates(tmp_path):
    good = write_and_read(
        sheet(["L01", "L02"], ["1", "0"], date(2026, 12, 9), ["hedging; other", ""]),
        tmp_path / "a.csv",
    )
    assert list(good["has_error"]) == [1, 0]
    assert good.loc[0, "error_types"] == ["hedging", "other"]
    with pytest.raises(ValueError, match="0 or 1"):
        write_and_read(sheet(["L01"], ["yes"], date(2026, 12, 9)), tmp_path / "b.csv")
    with pytest.raises(ValueError, match="unknown error types"):
        write_and_read(sheet(["L01"], ["1"], date(2026, 12, 9), ["typo"]), tmp_path / "c.csv")


def recheck_fixture(tmp_path, gap_days):
    pass1 = write_and_read(
        sheet([f"L{i:02d}" for i in range(1, 11)], [str(x) for x in A], date(2026, 12, 1)),
        tmp_path / "p1.csv",
    )
    # Re-check uids R01..R10 point at the pack uids in reverse order.
    recheck_key = pd.DataFrame(
        {
            "recheck_uid": [f"R{i:02d}" for i in range(1, 11)],
            "letter_uid": [f"L{i:02d}" for i in range(10, 0, -1)],
        }
    )
    second = [str(x) for x in reversed(B)]  # R01 -> L10 -> B[9], ...
    day = date(2026, 12, 1 + gap_days)
    pass2 = write_and_read(
        sheet(list(recheck_key["recheck_uid"]), second, day), tmp_path / "p2.csv"
    )
    return pass1, pass2, recheck_key


def test_intra_rater_joins_through_the_recheck_key(verifier_cfg, tmp_path):
    pass1, pass2, recheck_key = recheck_fixture(tmp_path, gap_days=7)
    result = intra_rater(pass1, pass2, recheck_key, verifier_cfg)
    assert result["kappa"] == pytest.approx(0.28 / 0.48)  # same pairs as the hand calc
    assert result["days_between_passes"] == 7 and result["n"] == 10
    assert "consistency, not correctness" in result["limitation"]


def test_intra_rater_refuses_a_recheck_too_soon(verifier_cfg, tmp_path):
    pass1, pass2, recheck_key = recheck_fixture(tmp_path, gap_days=6)
    with pytest.raises(ValueError, match="6 days"):
        intra_rater(pass1, pass2, recheck_key, verifier_cfg)


def test_intra_rater_uses_the_earliest_second_pass_date(verifier_cfg, tmp_path):
    """R1-03: a second pass that STARTS on day 3 is too soon, even if it ends on day 8."""
    pass1, pass2, recheck_key = recheck_fixture(tmp_path, gap_days=7)
    pass2.loc[0, "labelled_on"] = date(2026, 12, 4)  # first re-check row: 3 days after
    with pytest.raises(ValueError, match="3 days"):
        intra_rater(pass1, pass2, recheck_key, verifier_cfg)


def test_consensus_is_the_first_pass(tmp_path):
    pass1 = write_and_read(sheet(["L01", "L02"], ["1", "0"], date(2026, 12, 1)), tmp_path / "a")
    labels = consensus(pass1)
    assert list(labels["has_error"]) == [1, 0]


# --- 7.5: verifier vs humans --------------------------------------------------------------


def toy_human_set():
    """4 natural letters (2 human errors) and 2 injected (1 missed by the human)."""
    key = pd.DataFrame(
        {
            "letter_uid": ["L1", "L2", "L3", "L4", "L5", "L6"],
            "source": ["natural"] * 4 + ["injected"] * 2,
            "writer": "groq",
        }
    )
    labels = pd.DataFrame(
        {"letter_uid": key["letter_uid"], "has_error": [1, 1, 0, 0, 1, 0], "error_types": ""}
    )
    verdicts = pd.DataFrame(
        {
            "letter_uid": key["letter_uid"],
            "failed_checks": [
                ["protected_mention"],  # L1 human error, rule catches: TP
                ["model_check"],  # L2 human error, only MiniCheck: FN for rules
                ["unsupported_number"],  # L3 clean, rule fails: FP
                [],  # L4 clean, passes: TN
                ["direction_reversal"],  # L5 injected, human saw it: TP
                ["invented_family"],  # L6 injected, human missed it
            ],
        }
    )
    return labels, key, verdicts


def test_verifier_vs_humans_natural_subset_and_mixed_set():
    labels, key, verdicts = toy_human_set()
    out = verifier_vs_humans(labels, key, verdicts, 0.95)
    rules_nat = out["rules"]["natural"]
    assert (rules_nat["tp"], rules_nat["fn"], rules_nat["fp"], rules_nat["tn"]) == (1, 1, 1, 1)
    assert rules_nat["recall"] == 0.5 and rules_nat["recall_n"] == 2  # n = human errors
    assert rules_nat["recall_ci"] == list(wilson(1, 2))
    assert rules_nat["specificity"] == 0.5 and rules_nat["specificity_n"] == 2
    comb_nat = out["combined"]["natural"]
    assert comb_nat["recall"] == 1.0  # MiniCheck adds L2
    mixed = out["rules"]["mixed"]
    assert (mixed["tp"], mixed["fp"], mixed["fn"], mixed["tn"]) == (2, 2, 1, 1)
    assert mixed["precision"] == 0.5
    assert out["rules"]["label"] == "deployed service (rules only)"
    assert out["humans_missed_injected"]["k"] == 1 and out["humans_missed_injected"]["n"] == 2


def test_verifier_vs_humans_refuses_a_letter_without_a_verdict():
    labels, key, verdicts = toy_human_set()
    with pytest.raises(ValueError, match="no frozen verdict"):
        verifier_vs_humans(labels, key, verdicts.iloc[1:], 0.95)


def test_pack_and_analysis_end_to_end_on_the_mini_world(verifier_cfg, tmp_path, monkeypatch):
    """Frozen world -> verifier_eval -> pack -> two label passes -> results/human."""
    cfg = frozen_world(verifier_cfg, tmp_path)
    monkeypatch.setattr(verifier_eval, "committed_sha", lambda path: "f" * 40)
    verifier_eval.run(cfg)
    # The mini world has 9 eval sources that pass; R1-01 needs distinct ones.
    cfg["human_eval"].update({"n_natural": 3, "n_injected": 4, "n_recheck": 4})
    natural, injected = human_eval.pack_inputs(cfg)
    paths = build_pack(natural, injected, cfg)
    pack = read(paths["pack"])
    first = sheet(list(pack["letter_uid"]), ["1"] * len(pack), date(2026, 12, 1))
    first.to_csv(paths["labels_pass1"], index=False)
    second_uids = list(read(paths["recheck_pack"])["letter_uid"])
    second = sheet(second_uids, ["1"] * len(second_uids), date(2026, 12, 8))
    second.to_csv(paths["labels_pass2"], index=False)
    written = human_eval.run_analysis(cfg)
    rate_file = json.loads(open(written["natural_error_rate.json"], encoding="utf-8").read())
    assert (rate_file["n"], rate_file["k"], rate_file["writer"]) == (3, 3, "groq")
    kappa_file = json.loads(open(written["kappa.json"], encoding="utf-8").read())
    assert kappa_file["raw_agreement"] == 1.0 and kappa_file["days_between_passes"] == 7
    assert (paths["pack"].parent / "key.csv").exists()  # copied for the record at the end


def test_natural_error_rate_uses_the_actual_natural_count():
    labels, key, _ = toy_human_set()
    out = natural_error_rate(labels, key, "groq", 0.95)
    assert (out["k"], out["n"], out["L_human"]) == (2, 4, 0.5)
    assert out["L_human_ci"][0] < 0.5 < out["L_human_ci"][1]
