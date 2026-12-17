import pytest
from fastapi.testclient import TestClient

from rag_eval import api as api_module
from rag_eval.api import app


@pytest.fixture(autouse=True)
def eval_api_key(monkeypatch):
    monkeypatch.setenv("EVAL_API_KEY", "test-secret")


@pytest.fixture
def client():
    return TestClient(app)


def golden_payload():
    return {
        "golden": {"cases": [{"id": 1, "question": "hi", "should_find": False}]},
        "base_url": "http://testserver",
    }


def test_health_does_not_require_auth(client):
    assert client.get("/health").status_code == 200


def test_rejects_missing_api_key(client):
    response = client.post("/eval/run", json=golden_payload())

    assert response.status_code == 401


def test_rejects_wrong_api_key(client):
    response = client.post("/eval/run", json=golden_payload(), headers={"X-API-Key": "wrong"})

    assert response.status_code == 401


def test_runs_eval_with_correct_api_key(client, monkeypatch):
    async def fake_run_eval(golden, base_url, tenant_key=None, concurrency=5):
        from rag_eval.models import CaseResult, Summary

        return Summary(
            total_cases=1,
            hit_eligible=0,
            hits=0,
            hit_rate_at_5=0.0,
            passes=1,
            pass_rate=100.0,
            latency_p50_ms=5.0,
            latency_p95_ms=5.0,
            results=[CaseResult(id=1, question="hi", should_find=False, passed=True, latency_ms=5.0)],
        )

    monkeypatch.setattr(api_module, "run_eval", fake_run_eval)

    response = client.post("/eval/run", json=golden_payload(), headers={"X-API-Key": "test-secret"})

    assert response.status_code == 200
    body = response.json()
    assert body["pass_rate"] == 100.0
    assert body["total_cases"] == 1


def test_returns_500_when_server_has_no_api_key_configured(client, monkeypatch):
    monkeypatch.delenv("EVAL_API_KEY", raising=False)

    response = client.post("/eval/run", json=golden_payload(), headers={"X-API-Key": "anything"})

    assert response.status_code == 500
