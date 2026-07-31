import importlib

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client():
    # Reload the module so each test starts with a fresh in-memory pipeline.
    import ragqa.api as api
    importlib.reload(api)
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_then_query(client):
    r = client.post("/ingest", json={"doc_id": "faq",
                                     "text": "Support hours are 9am to 5pm on weekdays."})
    assert r.status_code == 200
    assert r.json()["chunks_indexed"] >= 1

    r = client.post("/query", json={"question": "What are the support hours?"})
    assert r.status_code == 200
    body = r.json()
    assert "9am to 5pm" in body["answer"]
    assert "faq" in body["sources"]


def test_empty_inputs_rejected(client):
    assert client.post("/ingest", json={"doc_id": "x", "text": "  "}).status_code == 400
    assert client.post("/query", json={"question": ""}).status_code == 400
