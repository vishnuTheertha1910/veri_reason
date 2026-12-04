"""Tests for verireason.reasons.engine (ARCHITECTURE C11, BUILD_PLAN Task 3.3)."""

import json
from pathlib import Path

import numpy as np
import pytest
from fixtures.synthetic import (
    FAST_XGB,
    mini_taxonomy_dict,
    synthetic_table,
    write_mini_taxonomy,
    write_processed,
)

from verireason.artifacts import sha256_array
from verireason.config import load_config
from verireason.model.policy import baseline, fit_threshold
from verireason.model.train import load_split_matrices, predict_pd, train_xgb, tune
from verireason.reasons.engine import (
    ModelBundle,
    build_reasons,
    load_bundle,
    run_engine,
    stated_reasons,
    to_writer_input,
)
from verireason.reasons.shap_groups import feature_contribs, group_to_families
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
    writer_input = to_writer_input(reasons, cfg)
    assert writer_input.application_ref == "ref-9"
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
