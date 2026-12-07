"""Tests for verireason.service.schemas and artifacts.sha256_array (BUILD_PLAN Task 3.2)."""

import typing

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from verireason.artifacts import sha256_array
from verireason.service.schemas import (
    Letter,
    Provenance,
    Reasons,
    StatedReason,
    WriterInput,
    WriterReason,
)

DECIMALS = 6  # configs/default.yaml shap.hash_decimals (ARCHITECTURE C11)


def make_reasons(stability: float | None = None) -> Reasons:
    stated = StatedReason(
        reason_id="repayment_history",
        level="specific",
        source_family="repayment_history",
        ref_rank=1,
        family_shap=0.42,
        stability=stability,
        group_stability=None,
        label_en="your record of repaying past loans on time",
        allowed_tips=["Paying every instalment on or before its due date builds a good record."],
        aliases=["repayment"],
    )
    provenance = Provenance(
        model_version="ref-v1-abc1234",
        model_sha256="0" * 64,
        rashomon_set_version="none",
        n_models=1,
        tau=0.0,
        top_k=3,
        taxonomy_version="tax-1.0",
        taxonomy_sha256="1" * 64,
        feature_schema_version="1",
        shap_sha256="2" * 64,
        engine_version="0.1.0",
        created_at="2026-12-04T10:00:00+00:00",
    )
    return Reasons(
        schema_version="1.0",
        request_ref="100002",
        applicant_id="100002",
        decision="reject",
        pd=0.31,
        threshold=0.12,
        stated=[stated],
        dropped_unstable=[],
        letter_numbers_allowed=["100002"],
        provenance=provenance,
    )


@pytest.mark.parametrize("stability", [None, 0.85])
def test_reasons_json_round_trip(stability):
    reasons = make_reasons(stability)
    again = Reasons.model_validate_json(reasons.model_dump_json())
    assert again == reasons
    assert again.stated[0].stability == stability


def test_decision_must_be_reject_and_language_must_be_en():
    data = make_reasons().model_dump()
    data["decision"] = "approve"
    with pytest.raises(ValidationError):
        Reasons.model_validate(data)
    with pytest.raises(ValidationError):
        Letter(letter_text="x", families_cited=[], language="hi")


def annotation_types(annotation) -> list:
    """Every type inside an annotation, e.g. list[WriterReason] -> [list, WriterReason]."""
    found = [annotation]
    for arg in typing.get_args(annotation):
        found += annotation_types(arg)
    return found


def contains_float(model: type[BaseModel]) -> bool:
    """True if any field of the model, or of a nested model, can hold a float."""
    for field in model.model_fields.values():
        for kind in annotation_types(field.annotation):
            if kind is float:
                return True
            if isinstance(kind, type) and issubclass(kind, BaseModel) and contains_float(kind):
                return True
    return False


def test_writer_input_has_no_float_field():
    """No PD, no SHAP value and no score may reach the LLM (C11)."""
    assert not contains_float(WriterInput)
    assert contains_float(Reasons)  # the checker itself does find floats


def test_contains_float_sees_an_optional_float():
    assert contains_float(StatedReason)  # stability: float | None


def test_writer_input_forbids_extra_fields():
    """An extra key such as "pd" must fail, not be silently dropped or passed on."""
    reason = {"reason_id": "generic", "level": "generic", "label": "x", "allowed_tips": []}
    with pytest.raises(ValidationError):
        WriterReason.model_validate({**reason, "family_shap": 0.4})
    base = {
        "application_ref": "1",
        "reasons": [reason],
        "numbers_allowed": [],
        "lender_name": "Example Finance Ltd",
        "grievance_contact": "x",
        "language": "en",
    }
    WriterInput.model_validate(base)
    with pytest.raises(ValidationError):
        WriterInput.model_validate({**base, "pd": 0.3})


def test_sha256_array_is_stable_and_detects_small_changes():
    rng = np.random.default_rng(0)
    row = rng.normal(size=133).astype(np.float32)
    first = sha256_array(row, DECIMALS)
    assert first == sha256_array(row.copy(), DECIMALS)
    assert len(first) == 64

    nudged = row.copy()
    nudged[5] += 1e-5
    assert sha256_array(nudged, DECIMALS) != first


def test_sha256_array_byte_format_is_pinned():
    """Golden value (Step 3 review R2-01): the C11 format is round(6) -> float32 -> bytes.

    The literal was computed independently as
    hashlib.sha256(np.array([0.123456, 0.0, 1.0], dtype=np.float32).tobytes()).hexdigest(),
    so hashing float64 bytes, or skipping the rounding, changes it.
    """
    expected = "95024a718740f80e746a68dbeec7bfb8e5056f59c8fe513703bc2d2c8b267350"
    assert sha256_array(np.array([0.1234564, -0.0, 1.0]), DECIMALS) == expected


def test_values_equal_after_rounding_and_signed_zero_give_the_same_hash():
    row = np.array([0.1234561, 0.0, 1.0], dtype=np.float64)
    tiny = np.array([0.1234562, -0.0, 1.0], dtype=np.float64)  # same after rounding to 6
    assert sha256_array(row, DECIMALS) == sha256_array(tiny, DECIMALS)


def test_provenance_ungated_fields_must_agree():
    """rashomon_set_version 'none' <=> tau 0.0 and n_models 1 (Step 3 review R1-08)."""
    base = make_reasons().provenance.model_dump()  # the ungated record: none, 0.0, 1
    Provenance.model_validate(
        {**base, "rashomon_set_version": "rashomon-v1-abc", "tau": 0.8, "n_models": 40}
    )  # a gated record is fine
    with pytest.raises(ValidationError, match="inconsistent"):
        Provenance.model_validate({**base, "tau": 0.8})  # "none" with a real tau
    with pytest.raises(ValidationError, match="inconsistent"):
        Provenance.model_validate({**base, "n_models": 40})
    with pytest.raises(ValidationError, match="inconsistent"):
        Provenance.model_validate({**base, "rashomon_set_version": "rashomon-v1-abc"})
