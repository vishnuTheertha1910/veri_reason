"""Tests for verireason.reasons.engine (ARCHITECTURE C11, BUILD_PLAN Task 3.3)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from fixtures.synthetic import (
    FAST_XGB,
    mini_taxonomy_dict,
    synthetic_table,
    write_mini_taxonomy,
    write_processed,
)

import verireason.reasons.stability as stability
from verireason.artifacts import sha256_array
from verireason.config import load_config
from verireason.model.policy import baseline, fit_threshold
from verireason.model.rashomon import RashomonSetError, load_set, train_candidates
from verireason.model.train import load_split_matrices, predict_pd, train_xgb, tune
from verireason.reasons.engine import (
    ModelBundle,
    assemble_reasons,
    build_reasons,
    load_bundle,
    new_letter_ref,
    run_engine,
    stated_reasons,
    to_writer_input,
)
from verireason.reasons.shap_groups import feature_contribs, group_to_families
from verireason.reasons.stability import (
    compute_shap,
    inclusion_prob,
    member_family_shap,
    run_summary,
    topk_positive,
    unstable_share,
)
from verireason.reasons.taxonomy import Taxonomy
from verireason.service.schemas import Reasons

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["F1", "F2", "REGION"]
K = 3


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.model_validate(mini_taxonomy_dict())


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(REPO_ROOT / "configs" / "default.yaml")


def make_bundle(booster, threshold: float, tax: Taxonomy) -> ModelBundle:
    """A bundle around an in-memory booster; the hashes are placeholders."""
    return ModelBundle(
        booster=booster,
        threshold=threshold,
        model_version="ref-v1-test",
        model_sha256="a" * 64,
        feature_schema_version="1",
        tax=tax,
        taxonomy_sha256="b" * 64,
    )


@pytest.fixture(scope="module")
def bundle_and_rows(cfg, tax):
    """A trained booster, its 20%-reject threshold, and the held-out rows."""
    params = dict(cfg["xgb"])
    params.update(FAST_XGB)
    table = synthetic_table(3000, seed=3).set_index("SK_ID_CURR")
    X = table[NAMES]
    y = table["TARGET"].to_numpy()
    booster = train_xgb(X[:2000], y[:2000], X[2000:], y[2000:], params, seed=42)
    threshold = fit_threshold(predict_pd(booster, X[2000:]), cfg["policy"]["reject_share"])
    return make_bundle(booster, threshold, tax), X[2000:]


# --- stated_reasons on hand-made family SHAP rows -----------------------------------------
# mini taxonomy columns: fam_a (sayable, has a tip), fam_b (sayable), score (opaque),
# other (opaque)


def test_top_positive_families_become_specific_reasons_in_order(tax):
    F_row = np.array([0.5, -0.2, 0.9, 0.1], dtype=np.float32)
    stated = stated_reasons(F_row, tax, K)
    assert [s.reason_id for s in stated] == ["score", "fam_a", "other"]
    assert [s.ref_rank for s in stated] == [1, 2, 3]
    assert [s.family_shap for s in stated] == pytest.approx([0.9, 0.5, 0.1])
    assert all(s.level == "specific" and s.stability is None for s in stated)
    assert all(s.source_family == s.reason_id for s in stated)


def test_opaque_reasons_use_their_own_label_and_never_carry_tips(tax):
    F_row = np.array([0.5, -0.2, 0.9, 0.1], dtype=np.float32)
    by_id = {s.reason_id: s for s in stated_reasons(F_row, tax, K)}
    assert by_id["score"].label_en == "an external score"
    assert by_id["score"].allowed_tips == []
    assert by_id["other"].allowed_tips == []
    assert by_id["fam_a"].allowed_tips == ["Tip for the first factor."]
    assert by_id["fam_a"].aliases == ["alpha"]


def test_at_most_k_reasons(tax):
    F_row = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32)
    assert [s.reason_id for s in stated_reasons(F_row, tax, K)] == ["fam_a", "fam_b", "score"]


def test_no_positive_family_gives_one_generic_reason(tax):
    F_row = np.array([-0.5, 0.0, -0.1, -0.2], dtype=np.float32)
    stated = stated_reasons(F_row, tax, K)
    assert len(stated) == 1
    generic = stated[0]
    assert (generic.reason_id, generic.level, generic.ref_rank) == ("generic", "generic", 0)
    assert generic.label_en == "the overall assessment"
    assert generic.allowed_tips == []


# --- build_reasons with a trained booster -------------------------------------------------


def test_an_approved_applicant_gets_no_reasons(bundle_and_rows, tax, cfg):
    bundle, X = bundle_and_rows
    pd_values = predict_pd(bundle.booster, X)
    approved = X[pd_values < bundle.threshold].iloc[[0]]
    assert build_reasons("r1", None, approved, bundle, tax, cfg) is None


def test_a_rejected_applicant_gets_1_to_3_positive_reasons(bundle_and_rows, tax, cfg):
    bundle, X = bundle_and_rows
    pd_values = predict_pd(bundle.booster, X)
    rejected = X[pd_values >= bundle.threshold]
    for position in range(20):
        x = rejected.iloc[[position]]
        reasons = build_reasons("r1", str(x.index[0]), x, bundle, tax, cfg)
        assert reasons is not None
        assert reasons.pd >= reasons.threshold
        assert 1 <= len(reasons.stated) <= K
        shap_values = [s.family_shap for s in reasons.stated]
        if reasons.stated[0].level != "generic":
            assert all(v > 0 for v in shap_values)
            assert shap_values == sorted(shap_values, reverse=True)
        assert reasons.dropped_unstable == []


def test_pd_exactly_at_the_threshold_is_rejected(bundle_and_rows, tax, cfg):
    """The engine uses the policy's tie rule: PD == threshold means reject (C4, R1-04)."""
    bundle, X = bundle_and_rows
    x = X.iloc[[0]]
    at_threshold = make_bundle(bundle.booster, float(predict_pd(bundle.booster, x)[0]), tax)
    assert build_reasons("r1", None, x, at_threshold, tax, cfg) is not None


def test_a_different_taxonomy_object_is_refused(bundle_and_rows, cfg):
    """Provenance hashes bundle.tax's file, so another Taxonomy must not be used (R1-05)."""
    bundle, X = bundle_and_rows
    x = X[predict_pd(bundle.booster, X) >= bundle.threshold].iloc[[0]]
    other = Taxonomy.model_validate(mini_taxonomy_dict())
    with pytest.raises(ValueError, match="bundle.tax"):
        build_reasons("r1", None, x, bundle, other, cfg)


def test_provenance_is_ungated_and_its_hashes_are_stable(bundle_and_rows, tax, cfg):
    bundle, X = bundle_and_rows
    pd_values = predict_pd(bundle.booster, X)
    x = X[pd_values >= bundle.threshold].iloc[[0]]
    first = build_reasons("r1", "7", x, bundle, tax, cfg)
    second = build_reasons("r1", "7", x, bundle, tax, cfg)
    p = first.provenance
    assert (p.n_models, p.tau, p.top_k, p.rashomon_set_version) == (1, 0.0, K, "none")
    expected = sha256_array(feature_contribs(bundle.booster, x)[0], cfg["shap"]["hash_decimals"])
    assert p.shap_sha256 == expected
    same = ["model_sha256", "taxonomy_sha256", "shap_sha256"]
    assert [getattr(p, f) for f in same] == [getattr(second.provenance, f) for f in same]
    assert Reasons.model_validate_json(first.model_dump_json()) == first


def test_writer_input_keeps_wording_and_drops_every_number(bundle_and_rows, tax, cfg):
    bundle, X = bundle_and_rows
    pd_values = predict_pd(bundle.booster, X)
    x = X[pd_values >= bundle.threshold].iloc[[0]]
    reasons = build_reasons("ref-9", "9", x, bundle, tax, cfg)
    writer_input = to_writer_input(reasons, cfg, "4821937065")
    # The writer sees the stored synthetic letter_ref, never request_ref (CR-02).
    assert writer_input.application_ref == "4821937065"
    # The reference is the one number a letter must quote (Step 3 review R2-02).
    assert reasons.letter_numbers_allowed == ["ref-9"]
    assert writer_input.numbers_allowed == ["4821937065"]
    assert [r.reason_id for r in writer_input.reasons] == [s.reason_id for s in reasons.stated]
    assert [r.label for r in writer_input.reasons] == [s.label_en for s in reasons.stated]
    tips = [r.allowed_tips for r in writer_input.reasons]
    assert tips == [s.allowed_tips for s in reasons.stated]
    assert ["Tip for the first factor."] in tips  # fam_a leads here: the tip must arrive
    assert writer_input.lender_name == cfg["letter"]["lender_name"]
    assert writer_input.grievance_contact == cfg["letter"]["grievance_contact"]
    dumped = json.dumps(writer_input.model_dump())
    assert str(reasons.stated[0].family_shap) not in dumped
    assert "family_shap" not in dumped and '"pd"' not in dumped


def test_writer_input_holds_neither_request_ref_nor_applicant_id(bundle_and_rows, tax, cfg):
    """CR-02 / §10: non-digit ids, so 10 random digits cannot match them by chance."""
    bundle, X = bundle_and_rows
    pd_values = predict_pd(bundle.booster, X)
    x = X[pd_values >= bundle.threshold].iloc[[0]]
    reasons = build_reasons("req-ref-x", "app-7", x, bundle, tax, cfg)
    dumped = to_writer_input(reasons, cfg, new_letter_ref()).model_dump_json()
    assert "req-ref-x" not in dumped
    assert "app-7" not in dumped


def test_new_letter_ref_is_ten_digits():
    refs = [new_letter_ref() for _ in range(200)]
    assert all(len(ref) == 10 and ref.isdigit() for ref in refs)
    assert len(set(refs)) > 1


# --- batch run, end to end on the synthetic processed tables -------------------------------


def test_run_engine_writes_one_reasons_line_per_rejected_test_applicant(mini_cfg, tmp_path):
    mini_cfg["xgb"].update(FAST_XGB)
    write_processed(mini_cfg, synthetic_table(3000, seed=5))
    tune(mini_cfg)
    policy = baseline(mini_cfg)
    taxonomy_path = tmp_path / "tax.yaml"
    write_mini_taxonomy(taxonomy_path)

    stats = run_engine(mini_cfg, taxonomy_path)

    assert stats["n_rejected"] == policy["test"]["n_rejected"]
    assert stats["max_additivity_error"] <= mini_cfg["shap"]["additivity_tol"]
    current = json.loads((Path(mini_cfg["paths"]["artifact_dir"]) / "CURRENT.json").read_text())
    folder = Path(mini_cfg["paths"]["artifact_dir"]) / "reasons" / current["reasons"]
    lines = (folder / "reasons.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == stats["n_rejected"]
    records = [Reasons.model_validate_json(line) for line in lines]
    assert all(1 <= len(r.stated) <= K for r in records)
    contribs = np.load(folder / "contribs_ref.npy")
    assert contribs.shape == (stats["n_rejected"], len(NAMES) + 1)
    assert contribs.dtype == np.float32
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["feature_names"] == NAMES

    # Every line belongs to its rejected applicant: id, PD, SHAP row and reasons (R1-01).
    bundle = load_bundle(mini_cfg, taxonomy_path)
    X_test, _ = load_split_matrices(mini_cfg)["test"]
    pd_test = predict_pd(bundle.booster, X_test)
    rejected = pd_test >= bundle.threshold
    X_rej = X_test[rejected]
    assert [r.applicant_id for r in records] == [str(i) for i in X_rej.index]
    assert [r.request_ref for r in records] == [str(i) for i in X_rej.index]
    assert [r.pd for r in records] == pytest.approx(pd_test[rejected].tolist())
    decimals = mini_cfg["shap"]["hash_decimals"]
    assert [r.provenance.shap_sha256 for r in records] == [
        sha256_array(row, decimals) for row in contribs
    ]
    F, _ = group_to_families(contribs, NAMES, bundle.tax)
    for row, record in enumerate(records):
        expected = stated_reasons(F[row], bundle.tax, K)
        assert [s.reason_id for s in record.stated] == [s.reason_id for s in expected]

    # The batch equals the single-applicant path that the service will use.
    for row in [0, len(records) // 2, len(records) - 1]:
        ref = records[row].request_ref
        single = build_reasons(ref, ref, X_rej.iloc[[row]], bundle, bundle.tax, mini_cfg)
        assert single.stated == records[row].stated
        assert single.pd == records[row].pd
        assert single.provenance.shap_sha256 == records[row].provenance.shap_sha256


def test_load_bundle_refuses_a_threshold_from_another_model(mini_cfg, tmp_path):
    mini_cfg["xgb"].update(FAST_XGB)
    write_processed(mini_cfg, synthetic_table(3000, seed=5))
    tune(mini_cfg)
    baseline(mini_cfg)
    path = Path(mini_cfg["paths"]["results_dir"]) / "model" / "baseline.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["model_tag"] = "ref-v0-older"
    path.write_text(json.dumps(record), encoding="utf-8")
    taxonomy_path = tmp_path / "tax.yaml"
    write_mini_taxonomy(taxonomy_path)
    with pytest.raises(ValueError, match="baseline.json"):
        load_bundle(mini_cfg, taxonomy_path)


# --- the gated engine (Task 4.4) ------------------------------------------------------------


@pytest.fixture(scope="module")
def gated_study(tmp_path_factory):
    """A complete synthetic Step 1-4 pipeline: reference model, policy, 6 Rashomon
    candidates, the stability SHAP batch, then the GATED batch engine run.

    8,000 rows give >= 200 rejected test applicants (15% test x ~20% rejected; 7,000 gave 190).
    With the mini taxonomy (F1 and F2 in one family) and k = 3 every P was 1.0, so the
    live-vs-batch comparison would be trivial. Splitting F1 and F2 into fam_a and fam_b,
    with k = 2, makes the members disagree: specific reasons with P < 1 (some exactly at
    tau) and coarse reasons appear (checked in the test).
    """
    root = tmp_path_factory.mktemp("gated")
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    cfg["paths"] = {
        "data_dir": str(root / "data"),
        "artifact_dir": str(root / "artifacts"),
        "results_dir": str(root / "results"),
    }
    cfg["xgb"].update(FAST_XGB)
    cfg["rashomon"].update(n_candidates=6, max_candidates=6, min_members=2, auc_bootstrap=20)
    cfg["rashomon"]["eps"] = 1.0  # keep every candidate: this test is about the gate
    cfg["stability"]["top_k"] = 2
    write_processed(cfg, synthetic_table(8000, seed=13))
    tune(cfg)
    baseline(cfg)
    train_candidates(cfg)
    # Leave the last candidate out of the set, as eps would: the gate must then use the 5
    # members only, never all 6 candidates (a deterministic stand-in for an eps exclusion).
    folder, set_record, _ = load_set(cfg)
    set_record["members"] = set_record["members"][:-1]
    (folder / "set.json").write_text(json.dumps(set_record), encoding="utf-8")
    taxonomy = mini_taxonomy_dict()
    taxonomy["families"][0]["features"] = ["F1"]  # fam_a
    taxonomy["families"][1]["features"] = ["F2", "F3"]  # fam_b
    taxonomy_path = root / "tax.yaml"
    taxonomy_path.write_text(yaml.safe_dump(taxonomy), encoding="utf-8")
    compute_shap(cfg, taxonomy_path)
    stats = run_engine(cfg, taxonomy_path, gated=True)
    return cfg, taxonomy_path, stats


def gated_records(cfg) -> list[Reasons]:
    current = json.loads((Path(cfg["paths"]["artifact_dir"]) / "CURRENT.json").read_text())
    folder = Path(cfg["paths"]["artifact_dir"]) / "reasons" / current["reasons_gated"]
    lines = (folder / "reasons.jsonl").read_text(encoding="utf-8").splitlines()
    return [Reasons.model_validate_json(line) for line in lines]


def test_gated_batch_records_carry_the_real_gate_provenance(gated_study):
    cfg, _, stats = gated_study
    records = gated_records(cfg)
    assert stats["gated"] is True and len(records) == stats["n_rejected"] >= 200
    _, set_record, _ = load_set(cfg)
    for record in records:
        p = record.provenance
        assert p.rashomon_set_version == stats["rashomon_set_version"] != "none"
        assert (p.n_models, p.tau) == (5, cfg["stability"]["tau"])  # 5 of 6 candidates
        for stated in record.stated:
            if stated.level != "generic":
                assert stated.stability is not None and 0.0 <= stated.stability <= 1.0
    assert sum(stats["n_reasons_by_level"].values()) == sum(len(r.stated) for r in records)


def test_gated_and_ungated_runs_use_separate_tag_folders(gated_study):
    """A later ungated run must not overwrite the gated reasons Step 5 reads (R1-05)."""
    cfg, taxonomy_path, gated_stats = gated_study
    ungated_stats = run_engine(cfg, taxonomy_path)
    assert gated_stats["tag"].startswith("reasons-gated-v")
    assert ungated_stats["tag"].startswith("reasons-v")
    current = json.loads((Path(cfg["paths"]["artifact_dir"]) / "CURRENT.json").read_text())
    assert (current["reasons_gated"], current["reasons"]) == (
        gated_stats["tag"],
        ungated_stats["tag"],
    )
    records = gated_records(cfg)  # still the gated content
    assert all(r.provenance.rashomon_set_version != "none" for r in records)


def test_live_and_batch_gated_reasons_are_identical_for_200_applicants(gated_study):
    cfg, taxonomy_path, _ = gated_study
    records = gated_records(cfg)
    bundle = load_bundle(cfg, taxonomy_path, gated=True)
    X_test, _ = load_split_matrices(cfg)["test"]
    X_rej = X_test[predict_pd(bundle.booster, X_test) >= bundle.threshold]
    for row in range(200):
        ref = records[row].request_ref
        single = build_reasons(ref, ref, X_rej.iloc[[row]], bundle, bundle.tax, cfg)
        assert single.stated == records[row].stated, row
        assert single.dropped_unstable == records[row].dropped_unstable, row
        assert (
            single.provenance.rashomon_set_version == records[row].provenance.rashomon_set_version
        )
    # The comparison is not trivial: the 200 records hold coarse reasons and unstable P.
    stated = [s for record in records[:200] for s in record.stated]
    assert any(s.level == "coarse" for s in stated)
    assert any(s.level == "specific" and s.stability < 1.0 for s in stated)


def test_run_summary_uses_the_set_members_not_all_candidates(gated_study):
    """The headline U is computed on the eps-filtered members only (review R1-02, K14):
    here 5 of the 6 candidates, recomputed directly from family_shap.npy."""
    cfg, taxonomy_path, _ = gated_study
    record = run_summary(cfg, taxonomy_path)
    folder, set_record, candidates = load_set(cfg)
    assert record["n_models"] == 5
    assert record["members"] == set_record["members"]
    positions = [candidates["model_id"].tolist().index(m) for m in set_record["members"]]
    F_members = np.load(folder / "family_shap.npy")[positions]
    k, tau = cfg["stability"]["top_k"], cfg["stability"]["tau"]
    P = inclusion_prob(F_members, k)
    assert record["U"] == unstable_share(P, topk_positive(F_members[0], k), tau)
    assert record["U1"] == unstable_share(P, topk_positive(F_members[0], 1), tau)
    for name in ["U", "U1"]:  # D-006 fields in summary.json
        low, high = record[f"{name}_hull"]
        assert low <= record[name] <= high
        assert record[f"{name}_boot_bias"] == record[f"{name}_boot_mean"] - record[name]


def test_compute_shap_resumes_from_saved_parts(gated_study, monkeypatch):
    """A rerun skips finished models; only a missing part is recomputed (review R1-06)."""
    cfg, taxonomy_path, _ = gated_study
    folder, _, _ = load_set(cfg)
    before = np.load(folder / "family_shap.npy")
    calls = []

    def counting(boosters, X, tax, tol):
        calls.append(len(boosters))
        return member_family_shap(boosters, X, tax, tol)

    monkeypatch.setattr(stability, "member_family_shap", counting)
    compute_shap(cfg, taxonomy_path)
    assert calls == []  # all 6 candidates + 12 grid models were already saved
    (folder / "shap_parts" / "model_003.npz").unlink()
    compute_shap(cfg, taxonomy_path)
    assert calls == [1]
    np.testing.assert_array_equal(np.load(folder / "family_shap.npy"), before)


def small_shap_study(cfg, tmp_path) -> Path:
    """Reference, policy, 3 candidates and --compute-shap on a 4,000-row synthetic table."""
    cfg["xgb"].update(FAST_XGB)
    cfg["rashomon"].update(n_candidates=3, max_candidates=3, min_members=1, auc_bootstrap=20)
    write_processed(cfg, synthetic_table(4000, seed=17))
    tune(cfg)
    baseline(cfg)
    train_candidates(cfg)
    taxonomy_path = tmp_path / "tax.yaml"
    write_mini_taxonomy(taxonomy_path)
    compute_shap(cfg, taxonomy_path)
    return taxonomy_path


def recomputed_from_scratch(cfg, taxonomy_path) -> np.ndarray:
    """family_shap.npy after deleting every saved part: the ground truth for a resume."""
    folder, _, _ = load_set(cfg)
    shutil.rmtree(folder / "shap_parts")
    compute_shap(cfg, taxonomy_path)
    return np.load(folder / "family_shap.npy")


def test_compute_shap_never_reuses_parts_of_retrained_models(mini_cfg, tmp_path):
    """Review R2-01: retrain with --no-resume into the same folder (new rashomon seed),
    then resume --compute-shap: every part of a changed model must be recomputed."""
    taxonomy_path = small_shap_study(mini_cfg, tmp_path)
    folder, _, _ = load_set(mini_cfg)
    old = np.load(folder / "family_shap.npy")

    mini_cfg["rashomon"]["seed"] += 1
    train_candidates(mini_cfg, resume=False)
    assert load_set(mini_cfg)[0] == folder  # same folder, as the error message suggests
    compute_shap(mini_cfg, taxonomy_path)
    resumed = np.load(folder / "family_shap.npy")

    assert not np.array_equal(resumed, old)  # the retrained candidates really differ
    np.testing.assert_array_equal(resumed, recomputed_from_scratch(mini_cfg, taxonomy_path))


def test_compute_shap_redoes_all_parts_when_the_taxonomy_changes(mini_cfg, tmp_path):
    """Same models, new taxonomy file: the parts plan no longer matches, so all parts are
    cleared (pins the plan check; the per-model fingerprint alone would reuse them)."""
    taxonomy_path = small_shap_study(mini_cfg, tmp_path)
    folder, _, _ = load_set(mini_cfg)
    old = np.load(folder / "family_shap.npy")

    taxonomy = mini_taxonomy_dict()
    taxonomy["families"][0]["features"] = ["F1"]  # F2 moves to fam_b
    taxonomy["families"][1]["features"] = ["F2", "F3"]
    taxonomy_path.write_text(yaml.safe_dump(taxonomy), encoding="utf-8")
    compute_shap(mini_cfg, taxonomy_path)
    resumed = np.load(folder / "family_shap.npy")

    assert not np.array_equal(resumed, old)
    np.testing.assert_array_equal(resumed, recomputed_from_scratch(mini_cfg, taxonomy_path))


def test_gated_bundle_refuses_a_set_that_failed_checkpoint_4a(gated_study):
    cfg, taxonomy_path, _ = gated_study
    folder, set_record, _ = load_set(cfg)
    path = folder / "set.json"
    original = path.read_text(encoding="utf-8")
    try:
        path.write_text(
            json.dumps({**set_record, "checkpoint_4a_problems": ["only 5 members, need >= 30"]}),
            encoding="utf-8",
        )
        with pytest.raises(RashomonSetError, match="CHECKPOINT 4-A"):
            load_bundle(cfg, taxonomy_path, gated=True)
    finally:
        path.write_text(original, encoding="utf-8")


def test_ungated_bundle_refuses_gate_inputs(bundle_and_rows, tax, cfg):
    bundle, X = bundle_and_rows
    F_row = np.array([0.5, 0.0, 0.0, 0.1], dtype=np.float32)
    with pytest.raises(ValueError, match="ungated"):
        assemble_reasons(
            "r", None, 0.5, F_row, np.zeros(4), bundle, tax, cfg, "t", np.ones(4), np.ones(1)
        )
