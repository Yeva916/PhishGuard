"""FastAPI endpoint, schema validation, and edge-case tests for PhishGuard."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from phishguard.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Create a TestClient with FastAPI lifespan initialized."""
    with TestClient(app) as test_client:
        yield test_client


def test_root_serves_html_ui(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "PhishGuard" in response.text
    assert "Model Performance &amp; Feature Importance" in response.text


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is True
    assert payload["f1_score"] >= 0.85
    assert payload["roc_auc"] >= 0.90


def test_metrics_endpoint(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert payload["f1"] >= 0.85
    assert payload["roc_auc"] >= 0.90
    assert {"tn", "fp", "fn", "tp"} <= set(payload["confusion_matrix"].keys())
    assert len(payload["top_features"]) >= 5
    assert len(payload["model_comparison"]) == 3
    assert sum(1 for row in payload["model_comparison"] if row["selected"]) == 1


def test_predict_safe_url(client: TestClient) -> None:
    response = client.post("/predict", json={"url": "https://www.github.com"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["url"] == "https://www.github.com"
    assert payload["is_phishing"] is False
    assert payload["label"] == "benign"
    assert 0.0 <= payload["risk_score"] < 0.35
    assert payload["risk_level"] == "low"
    assert payload["latency_ms"] >= 0.0
    assert len(payload["top_triggers"]) == 5
    assert len(payload["features"]) >= 10
    assert payload["url_anatomy"]["scheme"] == "https"
    assert payload["url_anatomy"]["hostname"] == "www.github.com"
    assert len(payload["security_findings"]) >= 1


def test_predict_phishing_url(client: TestClient) -> None:
    target = "http://192.168.1.10/secure-paypal-login-verify.xyz/update"
    response = client.post("/predict", json={"url": target})
    assert response.status_code == 200
    payload = response.json()
    assert payload["is_phishing"] is True
    assert payload["label"] == "phishing"
    assert payload["risk_score"] > 0.70
    assert payload["risk_level"] == "high"


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"url": ""},
        {"url": "    "},
        {},
        {"wrong_key": "https://example.com"},
    ],
)
def test_predict_rejects_invalid_payloads(client: TestClient, bad_payload: dict) -> None:
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "malformed_url",
    [
        "not-even-a-url",
        "http://[::1",
        "https://[invalid-ipv6]:99999/login",
        ":///broken",
    ],
)
def test_predict_handles_malformed_urls_gracefully(
    client: TestClient, malformed_url: str
) -> None:
    response = client.post("/predict", json={"url": malformed_url})
    assert response.status_code == 200
    payload = response.json()
    assert 0.0 <= payload["risk_score"] <= 1.0


def test_security_headers_and_head_root(client: TestClient) -> None:
    head_res = client.head("/")
    assert head_res.status_code == 200

    ui_res = client.get("/")
    assert ui_res.headers["x-content-type-options"] == "nosniff"
    assert ui_res.headers["x-frame-options"] == "DENY"
    assert ui_res.headers["referrer-policy"] == "no-referrer"
    assert ui_res.headers["permissions-policy"] == "geolocation=(), microphone=(), camera=()"

    pred_res = client.post("/predict", json={"url": "https://www.github.com"})
    assert pred_res.headers["cache-control"] == "no-store"
    assert pred_res.headers["x-content-type-options"] == "nosniff"


def test_predict_batch_endpoint(client: TestClient) -> None:
    response = client.post(
        "/predict/batch",
        json={
            "urls": [
                "https://www.github.com",
                "http://192.168.1.10/secure-paypal-login-verify.xyz/update",
            ]
        },
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    payload = response.json()
    assert payload["total_urls"] == 2
    assert payload["benign_count"] == 1
    assert payload["phishing_count"] == 1
    assert payload["total_latency_ms"] >= 0.0
    assert len(payload["results"]) == 2


@pytest.mark.parametrize(
    "bad_batch",
    [
        {"urls": []},
        {"urls": ["   "]},
        {"urls": ["https://www.github.com"] * 26},
    ],
)
def test_predict_batch_rejects_invalid_payloads(
    client: TestClient, bad_batch: dict
) -> None:
    response = client.post("/predict/batch", json=bad_batch)
    assert response.status_code == 422
