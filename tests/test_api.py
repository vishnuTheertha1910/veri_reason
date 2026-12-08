"""Tests for verireason.service.api (BUILD_PLAN Task 8.3, D-001, ARCHITECTURE §8.1-8.3).

A synthetic service world (fixtures/service_world.py) stands in for the real artefacts:
real column names, the real taxonomy, verifier and template, a tiny XGBoost. A fake
writer replaces the LLM, so no test makes a network call.
"""

import dataclasses
import json
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np
import openai
import pytest
from fastapi.testclient import TestClient
from fixtures.service_world import (
    RAW_FIELDS,
    application_payload,
    build_world,
    ids_by_decision,
)
from test_audit_store import make_record

import verireason.service.api as api_module
from verireason.service.api import (
    check_required_fields,
    create_app,
    features_from_applicant,
    features_from_application,
    fresh_letter_ref,
)
from verireason.service.audit import connect, init_db, insert_record
from verireason.service.auth import API_KEYS_ENV, key_id
from verireason.service.schemas import Letter, WriterInput
from verireason.writer.llm_client import LLMResult
from verireason.writer.template import render_template

REPO_ROOT = Path(__file__).resolve().parents[1]
KEY_A = "test-key-alpha-0001"
KEY_B = "test-key-bravo-0002"  # the rotated-in second key


class FakeWriter:
    """Stands in for the LLM. behaviour: pass | fail | server_error | raise.

    "pass" answers with the template letter for the WriterInput it was sent (which
    passes every rule, the C12 invariant), so the LLM path can be exercised without a
    hand-written letter. Every message list it receives is kept for the privacy test.
    """

    def __init__(self, behaviour: str, template: dict) -> None:
        self.behaviour = behaviour
        self.template = template
        self.messages: list = []

    def generate(self, messages, cached_tokens_in=None) -> LLMResult:
        self.messages.append(messages)
        if self.behaviour == "raise":
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://fake"))
        w = WriterInput.model_validate_json(messages[-1]["content"])
        letter = render_template(w, self.template)
        if self.behaviour == "fail":  # R3: a protected attribute in the letter
            text = letter.letter_text + " Your age was also considered."
            letter = Letter(letter_text=text, families_cited=letter.families_cited, language="en")
        error = "server_error" if self.behaviour == "server_error" else None
        return LLMResult(
            raw_text=letter.model_dump_json(),
            letter=None if error else letter,
            model_id="fake-model",
            tokens_in=100,
            tokens_out=50,
            latency_ms=1.0,
            n_calls=1,
            finish_reason="stop",
            error=error,
        )


@pytest.fixture(scope="module")
def world(verifier_cfg, tmp_path_factory):
    return build_world(verifier_cfg, tmp_path_factory.mktemp("service"))


@pytest.fixture(scope="module")
def ids(world):
    rejected, approved = ids_by_decision(world[0])
    assert rejected and approved
    return rejected, approved


@pytest.fixture
def services(world, tmp_path):
    """The world's services with a fresh, empty audit DB for each test."""
    db_path = tmp_path / "audit.db"
    init_db(db_path)
    return dataclasses.replace(world[0], db_path=db_path)


@pytest.fixture
def make_client(monkeypatch):
    """TestClient factory: two configured keys (rotation), app built around `services`."""
    monkeypatch.setenv(API_KEYS_ENV, f"{KEY_A},{KEY_B}")
    clients = []

    def factory(services):
        client = TestClient(create_app(services))
        client.__enter__()  # runs the lifespan hook
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def api(services, make_client):
    return make_client(services)


def post(api, body, key=KEY_A):
    headers = {"X-API-Key": key} if key is not None else {}
    return api.post("/v1/letters", json=body, headers=headers)


def db_rows(services) -> list[dict]:
    conn = sqlite3.connect(services.db_path)
    conn.row_factory = sqlite3.Row
    rows = [dict(row) for row in conn.execute("SELECT * FROM letters")]
    conn.close()
    return rows


# --- D-001: exactly the five tests --------------------------------------------------------


def test_d001_no_key_is_401(api, ids):
    response = post(api, {"applicant_id": ids[0][0], "mode": "template"}, key=None)
    assert response.status_code == 401 and response.json() == {"detail": "Unauthorized"}


def test_d001_wrong_key_is_401(api, ids):
    response = post(api, {"applicant_id": ids[0][0], "mode": "template"}, key="wrong")
    assert response.status_code == 401 and response.json() == {"detail": "Unauthorized"}


def test_d001_valid_key_is_200(api, ids):
    assert post(api, {"applicant_id": ids[0][0], "mode": "template"}).status_code == 200


def test_d001_rotated_second_key_is_200(api, ids):
    assert post(api, {"applicant_id": ids[0][0], "mode": "template"}, key=KEY_B).status_code == 200


def test_d001_health_is_open(api):
    response = api.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "ref-v1-test",
        "taxonomy_version": "tax-1.0",
    }


# --- auth on the other routes ---------------------------------------------------------------


def test_auth_is_checked_before_the_body_is_validated(api):
    """An unauthenticated caller learns nothing about the request schema."""
    assert post(api, {"nonsense": 1}, key=None).status_code == 401


def test_audit_route_needs_a_key(api):
    assert api.get("/v1/letters/x/audit").status_code == 401


def test_only_health_is_open(api):
    """R1-02: no open /docs, /redoc or /openapi.json; every other route needs the key."""
    paths = sorted(route.path for route in api.app.routes)
    assert paths == ["/health", "/v1/letters", "/v1/letters/{letter_id}/audit"]
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert api.get(path).status_code == 404


def test_service_never_reads_protected_data():
    """§10 (R1-06): the service package neither imports the protected-attribute audit
    module nor names protected.parquet. A fresh interpreter, so other tests can't hide it."""
    service_dir = REPO_ROOT / "verireason" / "service"
    modules = [f"verireason.service.{p.stem}" for p in service_dir.glob("*.py")]
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
        "print('verireason.reasons.audit' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True
    )
    assert out.stdout.strip() == "False"
    for path in service_dir.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "protected.parquet" not in source and 'load_table("protected"' not in source


def test_letter_ref_clash_is_redrawn_once(services, monkeypatch):
    """R1-04: a ref already in the audit log is never reused; two clashes in a row raise."""
    conn = connect(services.db_path)
    insert_record(conn, make_record(letter_ref="1111111111"))
    draws = iter(["1111111111", "2222222222"])
    monkeypatch.setattr(api_module, "new_letter_ref", lambda: next(draws))
    assert fresh_letter_ref(conn) == "2222222222"
    monkeypatch.setattr(api_module, "new_letter_ref", lambda: "1111111111")
    with pytest.raises(RuntimeError, match="clashes"):
        fresh_letter_ref(conn)
    conn.close()


# --- POST /v1/letters ----------------------------------------------------------------------


def test_reject_gives_a_letter_and_an_audit_row(api, services, ids):
    response = post(api, {"applicant_id": ids[0][0], "mode": "template"})
    body = response.json()
    assert body["decision"] == "reject" and body["path_used"] == "template"
    assert body["fallback_reason"] is None and body["reasons"]

    audit = api.get(f"/v1/letters/{body['letter_id']}/audit", headers={"X-API-Key": KEY_A})
    rec = audit.json()
    assert audit.status_code == 200
    assert rec["final_letter"] == body["final_letter"]
    assert rec["letter_ref"] in body["final_letter"] and len(rec["letter_ref"]) == 10
    assert rec["applicant_id"] == ids[0][0] and rec["client_key_id"] == key_id(KEY_A)
    assert rec["model_sha256"] == "a" * 64 and rec["shap_sha256"] is not None
    assert rec["latency_ms_total"] >= rec["latency_ms_reasons"] > 0
    assert len(db_rows(services)) == 1


def test_approve_gives_no_letter_but_is_audited(api, services, ids):
    body = post(api, {"applicant_id": ids[1][0], "mode": "template"}).json()
    assert body == {
        "letter_id": None,
        "decision": "approve",
        "final_letter": None,
        "path_used": None,
        "fallback_reason": None,
        "verdict": None,
        "reasons": None,
    }
    (row,) = db_rows(services)
    assert row["decision"] == "approve" and row["letter_ref"] is None
    assert row["pd"] < row["threshold"]


def test_each_rejection_gets_its_own_letter_ref(api, services, ids):
    for applicant_id in ids[0][:3]:
        post(api, {"applicant_id": applicant_id, "mode": "template"})
    refs = [row["letter_ref"] for row in db_rows(services)]
    assert len(set(refs)) == 3


def test_caller_request_ref_is_stored_but_never_in_the_letter(api, services, ids):
    request = {"applicant_id": ids[0][0], "mode": "template", "request_ref": "crm-77"}
    body = post(api, request).json()
    (row,) = db_rows(services)
    assert row["request_ref"] == "crm-77" and "crm-77" not in body["final_letter"]


def test_unknown_applicant_is_404(api):
    assert post(api, {"applicant_id": "no-such-id", "mode": "template"}).status_code == 404


def test_unknown_letter_id_audit_is_404(api):
    response = api.get("/v1/letters/no-such-id/audit", headers={"X-API-Key": KEY_A})
    assert response.status_code == 404


# --- the application (raw-field) path and its validation ------------------------------------


@pytest.fixture
def payload(world, ids):
    return application_payload(world[1].loc[ids[0][0]])


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "template"},  # neither input
        {"applicant_id": "1", "application": {}, "mode": "template"},  # both
    ],
)
def test_both_or_neither_input_is_422(api, body):
    assert post(api, body).status_code == 422


def test_protected_key_is_422_and_named(api, payload):
    """Refused by the protected check itself, not by the unknown-field check (R1-06)."""
    payload["CODE_GENDER"] = "F"
    response = post(api, {"application": payload, "mode": "template"})
    detail = response.json()["detail"]
    assert response.status_code == 422 and "CODE_GENDER" in detail
    assert detail.startswith("protected attributes are not accepted")


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_422(api, payload, literal):
    """R1-05: unknown is null; NaN/Infinity would dodge n_null_fields or reach the ratios."""
    payload["AMT_CREDIT"] = "__PLACEHOLDER__"
    body = json.dumps({"application": payload, "mode": "template"})
    body = body.replace('"__PLACEHOLDER__"', literal)  # a bare JSON literal, as a caller could send
    response = api.post(
        "/v1/letters",
        content=body.encode(),
        headers={"X-API-Key": KEY_A, "Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "finite_number"
    assert "input" not in response.json()["detail"][0]  # caller values are not echoed


def test_unknown_key_is_422(api, payload):
    payload["FAVOURITE_COLOUR"] = "blue"
    assert post(api, {"application": payload, "mode": "template"}).status_code == 422


def test_absent_required_key_is_422(api, payload):
    del payload["EXT_SOURCE_1"]
    response = post(api, {"application": payload, "mode": "template"})
    assert response.status_code == 422 and "EXT_SOURCE_1" in response.json()["detail"]


def test_text_in_a_numeric_field_is_422(api, payload):
    payload["AMT_CREDIT"] = "a lot"
    assert post(api, {"application": payload, "mode": "template"}).status_code == 422


def test_null_value_is_accepted_and_counted(api, services, payload):
    payload["EXT_SOURCE_1"] = None
    payload["AMT_GOODS_PRICE"] = None
    response = post(api, {"application": payload, "mode": "template"})
    assert response.status_code == 200
    (row,) = db_rows(services)
    assert row["n_null_fields"] == 2 and row["applicant_id"] is None


def test_unseen_category_is_counted(api, services, payload):
    payload["NAME_CONTRACT_TYPE"] = "Space loans"
    assert post(api, {"application": payload, "mode": "template"}).status_code == 200
    assert db_rows(services)[0]["n_unseen_categories"] == 1


def test_application_path_equals_the_stored_feature_row(world, ids):
    """Mini parity (CI): raw fields -> service features == the batch-built feature row,
    for 100 held-out applicants (about 10 with the 365243 placeholder, 20 with a null
    EXT_SOURCE_1). The real-data version is tests/test_parity.py."""
    services, raw = world
    for applicant_id in raw.index[:100]:
        payload = json.loads(json.dumps(application_payload(raw.loc[applicant_id])))
        x_app, _, _ = features_from_application(payload, services.schema, services.cfg)
        x_ref, _, _ = features_from_applicant(applicant_id, services)
        assert x_app.reset_index(drop=True).equals(x_ref.reset_index(drop=True)), applicant_id


def test_ratios_use_float32_inputs_like_training(world, payload):
    """Training reads raw values as float32 (load.downcast) and divides those. A caller's
    value that float32 cannot hold exactly must be rounded the same way first; dividing
    the float64 values gives a different float32 ratio for these two amounts (R1-03).
    Real-data parity cannot see this: its inputs already come from float32 data."""
    services = world[0]
    credit, income = 136876.1715, 54131.9089
    payload["AMT_CREDIT"], payload["AMT_INCOME_TOTAL"] = credit, income
    training_ratio = np.float32(np.float32(credit) / np.float32(income))
    assert training_ratio != np.float32(credit / income)  # the case is meaningful
    x, _, _ = features_from_application(payload, services.schema, services.cfg)
    assert x["CREDIT_INCOME"].iloc[0] == training_ratio


def test_required_fields_must_match_the_schema(world):
    services = world[0]
    with pytest.raises(ValueError, match="missing"):
        check_required_fields(RAW_FIELDS[:-1], services.schema, services.cfg)
    with pytest.raises(ValueError, match="extra"):
        check_required_fields([*RAW_FIELDS, "FLAG_MOBIL"], services.schema, services.cfg)
    with pytest.raises(ValueError, match="protected"):
        check_required_fields([*RAW_FIELDS, "CODE_GENDER"], services.schema, services.cfg)
    check_required_fields(RAW_FIELDS, services.schema, services.cfg)  # the real list passes


# --- llm mode: verify and fall back ----------------------------------------------------------


def llm_post(services, make_client, behaviour, applicant_id):
    writer = FakeWriter(behaviour, services.template)
    api = make_client(dataclasses.replace(services, client=writer))
    body = post(api, {"applicant_id": applicant_id, "mode": "llm"}).json()
    return body, writer


def test_llm_letter_that_passes_the_rules_is_sent(services, make_client, ids):
    body, _ = llm_post(services, make_client, "pass", ids[0][0])
    assert body["path_used"] == "llm" and body["fallback_reason"] is None
    assert body["verdict"]["passed"] and body["verdict"]["model_check_skipped"]
    (row,) = db_rows(services)
    assert row["writer_model"] == "fake-model" and row["prompt_version"] == "p1"
    assert row["tokens_in"] == 100 and row["verifier_passed"] == 1
    assert row["latency_ms_writer"] is not None and row["latency_ms_verifier"] is not None


def test_llm_letter_that_fails_a_rule_falls_back_to_the_template(services, make_client, ids):
    body, _ = llm_post(services, make_client, "fail", ids[0][0])
    assert body["path_used"] == "template" and body["fallback_reason"] == "verifier_fail"
    assert "protected_mention" in body["verdict"]["failed_checks"]
    (row,) = db_rows(services)
    assert "age was also" in row["llm_output_json"]  # the rejected draft is kept
    assert json.loads(row["failed_checks"]) == body["verdict"]["failed_checks"]


def test_llm_returned_error_falls_back_to_the_template(services, make_client, ids):
    """STATE note for Step 8: any non-None error, server_error included."""
    body, _ = llm_post(services, make_client, "server_error", ids[0][0])
    assert body["path_used"] == "template" and body["fallback_reason"] == "server_error"


def test_llm_raised_api_error_falls_back_to_the_template(services, make_client, ids):
    body, _ = llm_post(services, make_client, "raise", ids[0][0])
    assert body["path_used"] == "template" and body["fallback_reason"] == "api_error"
    assert body["final_letter"]


def test_no_writer_key_falls_back_to_the_template(api, ids):
    body = post(api, {"applicant_id": ids[0][0], "mode": "llm"}).json()
    assert body["path_used"] == "template" and body["fallback_reason"] == "writer_unavailable"


def test_writer_only_ever_sees_the_synthetic_letter_ref(services, make_client, ids):
    """§10, CR-02: no applicant_id and no caller request_ref reach the provider."""
    writer = FakeWriter("pass", services.template)
    api = make_client(dataclasses.replace(services, client=writer))
    applicant_id = ids[0][0]
    post(api, {"applicant_id": applicant_id, "mode": "llm", "request_ref": "crm-secret-ref"})
    sent = json.dumps(writer.messages)
    (row,) = db_rows(services)
    assert row["letter_ref"] in sent
    assert applicant_id not in sent and "crm-secret-ref" not in sent


# --- the key never leaves the auth layer ----------------------------------------------------


def test_api_key_is_never_in_the_db_or_the_logs(services, make_client, ids, caplog):
    caplog.set_level(logging.DEBUG)
    api = make_client(dataclasses.replace(services, client=FakeWriter("fail", services.template)))
    post(api, {"applicant_id": ids[0][0], "mode": "llm"})
    post(api, {"applicant_id": ids[1][0], "mode": "template"})
    api.get("/v1/letters/none/audit", headers={"X-API-Key": KEY_A})
    assert len(db_rows(services)) == 2
    for path in services.db_path.parent.glob("audit.db*"):  # the DB and its WAL files
        assert KEY_A.encode() not in path.read_bytes()
    assert KEY_A not in caplog.text
