"""
Integration tests for FastAPI REST API endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_analyze(client):
    res = client.post("/api/analyze", json={
        "text": "yaar ye movie sooooo awesome thi but delivery late ho gayi"
    })
    assert res.status_code == 200
    data = res.json()
    assert "language_identification" in data
    assert "sentiment" in data
    assert "toxicity" in data
    assert "intent" in data
    assert "english_translation" in data


def test_langid(client):
    res = client.post("/api/langid", json={"text": "yaar ye movie awesome thi"})
    assert res.status_code == 200
    data = res.json()
    assert "tokens" in data
    assert data["counts"]["HI"] >= 2
    assert data["counts"]["EN"] >= 1


def test_normalize(client):
    res = client.post("/api/normalize", json={"text": "nhi bhai sooo good plz"})
    assert res.status_code == 200
    data = res.json()
    assert "nahi" in data["normalized_text"]
    assert "please" in data["normalized_text"]


def test_transliterate(client):
    res = client.post("/api/transliterate", json={"text": "namaste"})
    assert res.status_code == 200
    data = res.json()
    assert "transliterated_text" in data
    assert "नम" in data["transliterated_text"]


def test_sentiment(client):
    res = client.post("/api/sentiment", json={"text": "bahut badhiya super awesome"})
    assert res.status_code == 200
    data = res.json()
    assert data["label"] == "Positive"
    assert "token_attributions" in data


def test_toxicity(client):
    res = client.post("/api/toxicity", json={"text": "b.s.d.k fraud company"})
    assert res.status_code == 200
    data = res.json()
    assert data["is_toxic"] is True


def test_intent(client):
    res = client.post("/api/intent", json={"text": "mera order abhi tak nahi aaya"})
    assert res.status_code == 200
    data = res.json()
    assert data["top_intent"] == "delivery_complaint"


def test_batch(client):
    res = client.post("/api/batch", json={"texts": [
        "bahut achha phone hai",
        "order abhi tak nahi mila refund karo"
    ]})
    assert res.status_code == 200
    data = res.json()
    assert "summary" in data
    assert len(data["items"]) == 2


def test_benchmark(client):
    res = client.get("/api/benchmark")
    assert res.status_code == 200
    data = res.json()
    assert "models" in data
    assert len(data["models"]) >= 5


def test_robustness(client):
    res = client.post("/api/robustness", json={"text": "mera order abhi tak nahi aaya"})
    assert res.status_code == 200
    data = res.json()
    assert "perturbation_curve" in data


def test_frontend_serve(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "HinglishNLP Toolkit" in res.text
