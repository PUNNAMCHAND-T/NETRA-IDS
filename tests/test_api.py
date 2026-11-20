"""Unit tests for the NETRA-IDS REST API (Task T6.1).

Validates:
- All 5 endpoints: /health, /predict, /explain, /report, /alerts.
- SECURITY.md §3 (Pydantic validation, extra='forbid', security headers).
- Integration with trained models, explainers, and report generator.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from ids.api.app import app
from ids.api.auth import NETRA_ADMIN_API_KEY, NETRA_VIEWER_API_KEY
from ids.api.dependencies import AlertBuffer, get_alert_buffer
from ids.data.cic_ids2017 import ALL_CLASSES

# Isolate alert buffer per test session
_test_buffer = AlertBuffer()
app.dependency_overrides[get_alert_buffer] = lambda: _test_buffer

client = TestClient(app, headers={"X-API-Key": NETRA_ADMIN_API_KEY})

# Standard 78-feature dummy flow for testing
DUMMY_78_FEATURES = [0.0] * 78


def test_health_endpoint() -> None:
    """GET /health returns 200, correct schema, and security headers."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"
    assert data["dataset"] == "CIC-IDS2017"
    assert data["num_features"] == 78
    assert "available_models" in data
    assert len(data["available_models"]) >= 7

    # Security headers verification (SECURITY.md §3)
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in resp.headers["Content-Security-Policy"]
    assert "strict-origin" in resp.headers["Referrer-Policy"]


def test_predict_endpoint_valid_flow() -> None:
    """POST /predict returns 200 with valid class and probability distribution."""
    payload = {
        "features": DUMMY_78_FEATURES,
        "model": "xgb_ova",
        "dataset": "cic_ids2017",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["predicted_class"] in ALL_CLASSES
    assert 0 <= data["predicted_index"] < len(ALL_CLASSES)
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["is_attack"], bool)
    assert data["severity"] in ["critical", "high", "medium", "low", "info"]
    assert len(data["probabilities"]) == len(ALL_CLASSES)
    assert data["model"] == "xgb_ova"
    assert "timestamp" in data


@pytest.mark.parametrize("m_name", ["rf_multi", "rf_ova", "xgb_multi", "svm_ovr", "dnn_multi"])
def test_predict_endpoint_different_models(m_name: str) -> None:
    """POST /predict runs successfully across various supported model architectures."""
    payload = {
        "features": DUMMY_78_FEATURES,
        "model": m_name,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_class"] in ALL_CLASSES
    assert data["model"] == m_name


def test_predict_rejects_invalid_feature_length() -> None:
    """POST /predict rejects payloads that do not have exactly 78 features."""
    payload = {
        "features": [1.0, 2.0, 3.0],  # Only 3 features
        "model": "xgb_ova",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_rejects_unknown_extra_fields() -> None:
    """POST /predict rejects unknown parameters under extra='forbid' (SECURITY.md §3)."""
    payload = {
        "features": DUMMY_78_FEATURES,
        "model": "xgb_ova",
        "malicious_injection": "DROP TABLE users;",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_rejects_unsupported_model() -> None:
    """POST /predict rejects unsupported model names."""
    payload = {
        "features": DUMMY_78_FEATURES,
        "model": "unsupported_deep_learning_v99",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_explain_endpoint_shap() -> None:
    """POST /explain computes local SHAP attributions with top-k features."""
    payload = {
        "features": DUMMY_78_FEATURES,
        "model": "xgb_ova",
        "explainer": "shap",
        "top_k": 5,
    }
    resp = client.post("/explain", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["model"] == "xgb_ova"
    assert data["explainer"] == "shap"
    assert data["predicted_class"] in ALL_CLASSES
    assert len(data["top_features"]) == 5

    for f in data["top_features"]:
        assert "feature_name" in f
        assert "attribution" in f
        assert "feature_value" in f
        assert f["direction"] in ["supports", "opposes"]


def test_explain_endpoint_lime() -> None:
    """POST /explain computes local additive LIME attributions."""
    payload = {
        "features": DUMMY_78_FEATURES,
        "model": "rf_multi",
        "explainer": "lime",
        "top_k": 5,
    }
    resp = client.post("/explain", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["explainer"] == "lime"
    assert len(data["top_features"]) == 5


def test_report_endpoint_template_fallback() -> None:
    """POST /report returns grounded security summary from top features."""
    payload = {
        "alert_id": "ALT-TEST-001",
        "predicted_class": "DoS Hulk",
        "confidence": 0.945,
        "top_features": [
            {
                "feature_name": "Bwd Packet Length Mean",
                "feature_index": 13,
                "attribution": 0.45,
                "feature_value": 340.5,
                "direction": "supports",
            },
            {
                "feature_name": "Flow Duration",
                "feature_index": 2,
                "attribution": 0.35,
                "feature_value": 120500.0,
                "direction": "supports",
            },
            {
                "feature_name": "Fwd Packet Length Max",
                "feature_index": 7,
                "attribution": 0.25,
                "feature_value": 1460.0,
                "direction": "supports",
            },
            {
                "feature_name": "Total Fwd Packets",
                "feature_index": 3,
                "attribution": 0.15,
                "feature_value": 24.0,
                "direction": "supports",
            },
            {
                "feature_name": "Flow IAT Mean",
                "feature_index": 17,
                "attribution": 0.10,
                "feature_value": 5000.0,
                "direction": "supports",
            },
        ],
        "use_llm": False,
    }
    resp = client.post("/report", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["alert_id"] == "ALT-TEST-001"
    assert data["predicted_class"] == "DoS Hulk"
    assert data["confidence"] == 0.945
    assert "DoS Hulk" in data["summary"]
    assert len(data["evidence"]) >= 1
    assert "suggested_action" in data
    assert data["provider"] in ["template", "template_fallback"]
    assert data["validated"] is True


def test_alerts_endpoints_crud_and_filtering() -> None:
    """GET /alerts and POST /alerts query, insert, and filter alert items."""
    # 1. Query initial alerts
    resp = client.get("/alerts?limit=10")
    assert resp.status_code == 200
    initial_data = resp.json()
    assert initial_data["total"] >= 0

    # 2. Ingest new alert
    new_alert = {
        "id": "ALT-CUSTOM-999",
        "attack_class": "Heartbleed",
        "confidence": 0.999,
        "severity": "critical",
        "model": "xgb_ova",
        "top_features": ["Destination Port", "Flow Duration"],
        "summary": "Heartbleed OpenSSL probe detected.",
    }
    create_resp = client.post("/alerts", json=new_alert)
    assert create_resp.status_code == 201
    created_data = create_resp.json()
    assert created_data["id"] == "ALT-CUSTOM-999"

    # 3. Filter by severity
    filtered_resp = client.get("/alerts?severity=critical")
    assert filtered_resp.status_code == 200
    filtered_data = filtered_resp.json()
    assert any(a["id"] == "ALT-CUSTOM-999" for a in filtered_data["alerts"])
    assert all(a["severity"] == "critical" for a in filtered_data["alerts"])


def test_reverify_models_endpoint() -> None:
    """POST /health/verify-models allows admin to re-verify all 44 model hashes."""
    # Viewer should be forbidden
    resp_viewer = client.post("/health/verify-models", headers={"X-API-Key": NETRA_VIEWER_API_KEY})
    assert resp_viewer.status_code == 403

    # Admin should succeed
    resp_admin = client.post("/health/verify-models", headers={"X-API-Key": NETRA_ADMIN_API_KEY})
    assert resp_admin.status_code == 200
    data = resp_admin.json()
    assert data["verified"] is True
    assert data["files_checked"] == 44
    assert len(data["hashes"]) == 44
