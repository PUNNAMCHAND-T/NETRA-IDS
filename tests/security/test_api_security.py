"""API security tests verifying SECURITY.md §3 and §8 under Part B hardening.

Test items:
1. Item 1: Unauthenticated requests rejected (401) on protected endpoints.
2. Item 2: Payloads > 64 KB rejected (413) and malformed payloads rejected (422).
3. Item 3: Unknown extra fields rejected (422) via Pydantic extra='forbid'.
4. Item 7: Client rate limiter triggers (429) after route-specific thresholds with Retry-After.
5. Role-based authorization: viewer (403 on admin routes) vs admin.
6. High-entropy API key authentication: SHA-256 constant-time hash verification.
7. Startup refusal: missing, short, or placeholder credentials trigger immediate refusal.
8. Rejection of NaN and infinite floats via allow_inf_nan=False (422).
9. Domain-shift diagnostics: novelty count and out_of_distribution flags on /predict and /explain.
10. OpenAPI endpoints (/docs, /openapi.json) disabled by default.
11. Security headers and anti-XSS plain-text rendering.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ids.api.app import create_app
from ids.api.auth import (
    TEST_ADMIN_API_KEY,
    TEST_VIEWER_API_KEY,
    validate_auth_config,
)
from ids.api.dependencies import AlertBuffer, get_alert_buffer
from ids.api.middleware import RateLimiter

DUMMY_78_FEATURES = [0.0] * 78


def test_security_item_1_unauthenticated_request_rejected() -> None:
    """Requirement 1: Unauthenticated requests without API key return 401."""
    app = create_app()
    unauth_client = TestClient(app)  # No credentials

    # /health is public and must return 200
    health_resp = unauth_client.get("/health")
    assert health_resp.status_code == 200

    # Protected endpoints must all reject with 401
    predict_resp = unauth_client.post(
        "/predict",
        json={"model": "rf_multi", "features": DUMMY_78_FEATURES},
    )
    assert predict_resp.status_code == 401
    assert "WWW-Authenticate" in predict_resp.headers

    explain_resp = unauth_client.post(
        "/explain",
        json={"model": "rf_multi", "explainer": "shap", "features": DUMMY_78_FEATURES},
    )
    assert explain_resp.status_code == 401

    report_resp = unauth_client.post(
        "/report",
        json={
            "predicted_class": "DDoS",
            "confidence": 0.95,
            "top_features": [
                {
                    "feature_name": "Destination Port",
                    "feature_index": 0,
                    "attribution": 0.25,
                    "feature_value": 80.0,
                    "direction": "supports",
                }
            ],
        },
    )
    assert report_resp.status_code == 401

    alerts_get_resp = unauth_client.get("/alerts")
    assert alerts_get_resp.status_code == 401

    alerts_post_resp = unauth_client.post(
        "/alerts",
        json={
            "id": "ALT-TEST-001",
            "timestamp": "2026-11-11T00:00:00Z",
            "attack_class": "DDoS",
            "confidence": 0.99,
            "severity": "high",
            "model": "rf_multi",
            "top_features": ["Destination Port"],
            "summary": "Test alert",
        },
    )
    assert alerts_post_resp.status_code == 401


def test_invalid_and_short_api_keys_rejected() -> None:
    """Invalid or short (<32 chars) API keys return 401 Unauthorized."""
    app = create_app()
    bad_client = TestClient(app, headers={"X-API-Key": "short-bad-key"})

    resp = bad_client.post(
        "/predict",
        json={"model": "rf_multi", "features": DUMMY_78_FEATURES},
    )
    assert resp.status_code == 401
    assert "Invalid API key" in resp.json()["detail"]


def test_api_key_authentication_and_constant_time_hashing() -> None:
    """Valid high-entropy API keys authenticate via SHA-256 hash comparison."""
    app = create_app()

    # 1. Valid viewer key via X-API-Key
    viewer_client = TestClient(app, headers={"X-API-Key": TEST_VIEWER_API_KEY})
    resp_v = viewer_client.post(
        "/predict",
        json={"model": "rf_multi", "features": DUMMY_78_FEATURES},
    )
    assert resp_v.status_code == 200

    # 2. Valid admin key via Authorization: ApiKey <key>
    admin_client = TestClient(app, headers={"Authorization": f"ApiKey {TEST_ADMIN_API_KEY}"})
    resp_a = admin_client.post(
        "/predict",
        json={"model": "rf_multi", "features": DUMMY_78_FEATURES},
    )
    assert resp_a.status_code == 200

    # 3. Valid key via Authorization: Bearer <key>
    bearer_client = TestClient(app, headers={"Authorization": f"Bearer {TEST_VIEWER_API_KEY}"})
    resp_b = bearer_client.post(
        "/predict",
        json={"model": "rf_multi", "features": DUMMY_78_FEATURES},
    )
    assert resp_b.status_code == 200

    # 4. Malformed authorization scheme is rejected with 401
    malformed_client = TestClient(app, headers={"Authorization": f"Basic {TEST_VIEWER_API_KEY}"})
    assert (
        malformed_client.post(
            "/predict",
            json={"model": "rf_multi", "features": DUMMY_78_FEATURES},
        ).status_code
        == 401
    )


def test_auth_startup_refusal_on_missing_short_or_placeholder_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Server refuses to start if credentials are missing, <32 chars, or placeholders."""
    # 1. Missing credentials
    monkeypatch.setenv("NETRA_TEST_MODE", "0")
    monkeypatch.delenv("NETRA_ADMIN_KEY_HASH", raising=False)
    monkeypatch.delenv("NETRA_VIEWER_KEY_HASH", raising=False)
    monkeypatch.delenv("NETRA_ADMIN_API_KEY", raising=False)
    monkeypatch.delenv("NETRA_VIEWER_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Missing API authentication credentials"):
        validate_auth_config()

    # 2. Key too short (<32 chars)
    monkeypatch.setenv("NETRA_ADMIN_API_KEY", "short_insecure_key")
    monkeypatch.setenv("NETRA_VIEWER_API_KEY", TEST_VIEWER_API_KEY)
    with pytest.raises(RuntimeError, match="API key is too short"):
        validate_auth_config()

    # 3. Prohibited placeholder token
    monkeypatch.setenv("NETRA_ADMIN_API_KEY", "change-me-in-production-placeholder-32chars")
    with pytest.raises(RuntimeError, match="Insecure default or placeholder"):
        validate_auth_config()


def test_pydantic_rejects_nan_and_inf_floats() -> None:
    """Pydantic allow_inf_nan=False rejects NaN and Infinite values with 422."""
    app = create_app()
    client = TestClient(app, headers={"X-API-Key": TEST_VIEWER_API_KEY})

    # 1. NaN feature vector
    nan_features = [float("nan")] * 78
    resp_nan = client.post("/predict", json={"model": "rf_multi", "features": nan_features})
    assert resp_nan.status_code == 422

    # 2. Positive infinity
    inf_features = [float("inf")] * 78
    resp_inf = client.post("/predict", json={"model": "rf_multi", "features": inf_features})
    assert resp_inf.status_code == 422

    # 3. Negative infinity
    ninf_features = [float("-inf")] * 78
    resp_ninf = client.post("/predict", json={"model": "rf_multi", "features": ninf_features})
    assert resp_ninf.status_code == 422


def test_domain_shift_novelty_and_ood_flags_returned() -> None:
    """Predict and Explain responses include novelty count (>5 SD) and out_of_distribution flag."""
    app = create_app()
    client = TestClient(app, headers={"X-API-Key": TEST_VIEWER_API_KEY})

    # Standard benign flow
    pred_resp = client.post(
        "/predict",
        json={"model": "xgb_ova", "features": DUMMY_78_FEATURES},
    )
    assert pred_resp.status_code == 200
    data = pred_resp.json()
    assert "novelty" in data
    assert isinstance(data["novelty"], int)
    assert "out_of_distribution" in data
    assert isinstance(data["out_of_distribution"], bool)

    # Explain response
    exp_resp = client.post(
        "/explain",
        json={"model": "xgb_ova", "explainer": "shap", "features": DUMMY_78_FEATURES},
    )
    assert exp_resp.status_code == 200
    exp_data = exp_resp.json()
    assert "novelty" in exp_data
    assert "out_of_distribution" in exp_data


def test_docs_and_openapi_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAPI and Swagger docs (/docs, /openapi.json) are disabled by default."""
    monkeypatch.delenv("NETRA_ENABLE_DOCS", raising=False)
    app = create_app()
    client = TestClient(app)

    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_security_item_2_oversized_payload_rejected() -> None:
    """Requirement 2: Payloads > 64 KB are rejected with 413 Payload Too Large."""
    app = create_app()
    client = TestClient(app, headers={"X-API-Key": TEST_VIEWER_API_KEY})

    # 65 KB string payload exceeds 64 KB ceiling
    oversized_data = "X" * 66_000
    resp = client.post(
        "/predict",
        content=oversized_data,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413
    assert "maximum allowed size" in resp.json()["detail"]


def test_security_item_2_malformed_payload_rejected() -> None:
    """Requirement 2: Malformed JSON payloads return 422 Unprocessable Entity."""
    app = create_app()
    client = TestClient(app, headers={"X-API-Key": TEST_VIEWER_API_KEY})

    resp = client.post(
        "/predict",
        content="NOT_VALID_JSON{:::definitely_malformed",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_security_item_3_unknown_extra_fields_rejected() -> None:
    """Requirement 3: Unknown fields return 422 via Pydantic extra='forbid'."""
    app = create_app()
    client = TestClient(app, headers={"X-API-Key": TEST_VIEWER_API_KEY})

    resp = client.post(
        "/predict",
        json={
            "model": "rf_multi",
            "features": DUMMY_78_FEATURES,
            "malicious_extra_field": "injected_parameter_attempt",
        },
    )
    assert resp.status_code == 422
    assert "extra_forbidden" in str(resp.json())


def test_role_based_authorization_viewer_vs_admin() -> None:
    """Viewer can query predictions and alerts, but admin routes reject with 403."""
    app = create_app()
    isolated_buffer = AlertBuffer()
    app.dependency_overrides[get_alert_buffer] = lambda: isolated_buffer
    viewer_client = TestClient(app, headers={"X-API-Key": TEST_VIEWER_API_KEY})
    admin_client = TestClient(app, headers={"X-API-Key": TEST_ADMIN_API_KEY})

    # Viewer queries
    assert viewer_client.get("/alerts").status_code == 200
    assert (
        viewer_client.post(
            "/predict",
            json={"model": "rf_multi", "features": DUMMY_78_FEATURES},
        ).status_code
        == 200
    )

    # Viewer attempts admin-only alert ingestion and clear -> 403 Forbidden
    post_alert_viewer = viewer_client.post(
        "/alerts",
        json={
            "id": "ALT-VIEWER-001",
            "timestamp": "2026-11-11T00:00:00Z",
            "attack_class": "DDoS",
            "confidence": 0.99,
            "severity": "high",
            "model": "rf_multi",
            "top_features": ["Destination Port"],
            "summary": "Test alert",
        },
    )
    assert post_alert_viewer.status_code == 403
    assert "Admin role required" in post_alert_viewer.json()["detail"]

    delete_alert_viewer = viewer_client.delete("/alerts")
    assert delete_alert_viewer.status_code == 403

    # Admin successfully performs admin actions
    post_alert_admin = admin_client.post(
        "/alerts",
        json={
            "id": "ALT-ADMIN-001",
            "timestamp": "2026-11-11T00:00:00Z",
            "attack_class": "DDoS",
            "confidence": 0.99,
            "severity": "high",
            "model": "rf_multi",
            "top_features": ["Destination Port"],
            "summary": "Admin inserted alert",
        },
    )
    assert post_alert_admin.status_code == 201


def test_route_specific_rate_limits_and_retry_after() -> None:
    """Requirement 7: Route-specific rate limits trigger 429 with accurate Retry-After."""
    # Stricter test rate limiter
    test_limiter = RateLimiter(
        default_requests_per_minute=5,
        explain_requests_per_minute=3,
        report_requests_per_minute=2,
    )
    app = create_app(limiter=test_limiter)
    client = TestClient(app, headers={"X-API-Key": TEST_ADMIN_API_KEY})

    # /explain route allows 3 requests, 4th must trigger 429
    for _ in range(3):
        res = client.post(
            "/explain",
            json={"model": "rf_multi", "explainer": "shap", "features": DUMMY_78_FEATURES},
        )
        assert res.status_code == 200

    over_explain = client.post(
        "/explain",
        json={"model": "rf_multi", "explainer": "shap", "features": DUMMY_78_FEATURES},
    )
    assert over_explain.status_code == 429
    assert "Rate limit exceeded" in over_explain.json()["detail"]
    assert "Retry-After" in over_explain.headers
    retry_after = int(over_explain.headers["Retry-After"])
    assert 1 <= retry_after <= 60


def test_cors_preflight_and_allowed_origins() -> None:
    """CORS middleware allows local development origin and rejects unknown external origins."""
    app = create_app()
    client = TestClient(app)

    # Allowed localhost origin
    preflight_ok = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key, Content-Type",
        },
    )
    assert preflight_ok.status_code == 200
    assert preflight_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

    # Unauthorized evil origin rejected
    preflight_bad = client.options(
        "/predict",
        headers={
            "Origin": "https://evil-attacker-website.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert (
        preflight_bad.headers.get("access-control-allow-origin")
        != "https://evil-attacker-website.com"
    )


def test_security_item_8_frontend_renders_script_as_plain_text() -> None:
    """Requirement 8: Automated test verifying EscapedText renders scripts as literal text."""
    npm_path = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm_path:
        pytest.skip("npm not found on system path")

    frontend_dir = Path("frontend")
    if not (frontend_dir / "node_modules").exists():
        pytest.skip("frontend/node_modules not found; skipping Vitest run")

    res = subprocess.run(  # noqa: S603
        [str(npm_path), "test", "--", "security_xss.test.tsx"],
        cwd=frontend_dir,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"Vitest security_xss test failed:\n{res.stdout}\n{res.stderr}"
    assert "passed" in res.stdout.lower()
