"""Tests for verireason.service.auth (BUILD_PLAN Task 8.2, D-001).

The five D-001 tests run against the real service app (tests/test_api.py builds it); the
helpers below are checked here on a one-route app, so a failure points at auth itself.
"""

import hashlib

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from verireason.service.auth import API_KEYS_ENV, key_id, load_keys, require_api_key

KEY_A = "test-key-alpha-0001"
KEY_B = "test-key-bravo-0002"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(API_KEYS_ENV, f"{KEY_A}, {KEY_B},")
    app = FastAPI()

    @app.get("/who")
    def who(client_key_id: str = Depends(require_api_key)) -> dict:
        return {"key_id": client_key_id}

    return TestClient(app)


def test_load_keys_strips_and_drops_blank_entries(monkeypatch):
    monkeypatch.setenv(API_KEYS_ENV, " a ,, b ,")
    assert load_keys() == ["a", "b"]


def test_no_env_var_means_no_keys(monkeypatch):
    monkeypatch.delenv(API_KEYS_ENV, raising=False)
    assert load_keys() == []


def test_key_id_is_first_8_hex_of_sha256():
    assert key_id(KEY_A) == hashlib.sha256(KEY_A.encode()).hexdigest()[:8]
    assert len(key_id(KEY_A)) == 8 and KEY_A not in key_id(KEY_A)


def test_each_configured_key_is_accepted_and_identified(client):
    for key in (KEY_A, KEY_B):
        response = client.get("/who", headers={"X-API-Key": key})
        assert response.status_code == 200
        assert response.json() == {"key_id": key_id(key)}


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}])
def test_missing_empty_or_wrong_key_is_401_without_detail(client, headers):
    response = client.get("/who", headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized"}


def test_a_prefix_of_a_valid_key_is_refused(client):
    assert client.get("/who", headers={"X-API-Key": KEY_A[:-1]}).status_code == 401


def test_non_ascii_header_is_401_not_500(client):
    """compare_digest raises TypeError on non-ASCII str; bytes avoid a 500."""
    headers = {"X-API-Key": "kéy".encode()}  # raw bytes on the wire
    assert client.get("/who", headers=headers).status_code == 401


def test_fail_closed_when_no_keys_are_configured(client, monkeypatch):
    monkeypatch.setenv(API_KEYS_ENV, " , ")
    assert client.get("/who", headers={"X-API-Key": ""}).status_code == 401
    assert client.get("/who", headers={"X-API-Key": KEY_A}).status_code == 401
