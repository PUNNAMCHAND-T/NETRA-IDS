"""Unit tests for the simulated traffic replay worker and REST endpoints (Task T6.5).

Verifies:
- DatasetReplayWorker single-stepping, streaming rate controls, and alert generation.
- Replay REST endpoints: /replay/status, /replay/start, /replay/stop, /replay/step.
- RBAC enforcement (viewer allowed status only; admin required for start/stop/step).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from ids.api.app import app
from ids.api.auth import NETRA_ADMIN_API_KEY, NETRA_VIEWER_API_KEY
from ids.api.dependencies import AlertBuffer, get_alert_buffer, get_model_registry
from ids.api.replay import DatasetReplayWorker


def _make_mock_df() -> pd.DataFrame:
    """Create a small 10-row synthetic flow DataFrame with 78 columns."""
    prep = get_model_registry().get_preprocessor()
    data = np.zeros((10, len(prep.feature_cols)), dtype=np.float32)
    # Give some non-zero values
    data[:, 0] = 80.0  # Destination Port
    data[:, 2] = 1000.0  # Flow Duration
    return pd.DataFrame(data, columns=prep.feature_cols)


def test_replay_worker_direct_step_once() -> None:
    """Replay worker step_once advances index and returns valid prediction."""
    mock_df = _make_mock_df()
    isolated_buffer = AlertBuffer()
    worker = DatasetReplayWorker(
        dataset_df=mock_df,
        model_name="xgb_ova",
        alert_buffer=isolated_buffer,
    )

    assert not worker.is_running
    status_init = worker.status()
    assert status_init.flows_streamed == 0
    assert status_init.current_index == 0

    pred, alert = worker.step_once()
    assert "predicted_class" in pred
    assert "confidence" in pred
    assert worker.status().flows_streamed == 1
    assert worker.status().current_index == 1


def test_replay_worker_start_and_stop_loop() -> None:
    """Replay worker runs asynchronously in background thread and stops cleanly."""
    mock_df = _make_mock_df()
    isolated_buffer = AlertBuffer()
    worker = DatasetReplayWorker(
        dataset_df=mock_df,
        model_name="rf_multi",
        rate_flows_per_sec=50.0,
        alert_buffer=isolated_buffer,
    )

    worker.start(rate=50.0)
    assert worker.is_running
    time.sleep(0.25)

    worker.stop()
    assert not worker.is_running
    status = worker.status()
    assert status.flows_streamed >= 1
    assert not status.is_running


def test_replay_api_endpoints_and_rbac() -> None:
    """REST API enforces RBAC and manages replay lifecycle."""
    mock_df = _make_mock_df()
    test_buffer = AlertBuffer()
    test_worker = DatasetReplayWorker(
        dataset_df=mock_df,
        model_name="xgb_multi",
        alert_buffer=test_buffer,
    )

    # Dependency override to use isolated test worker
    from ids.api.dependencies import get_replay_worker

    app.dependency_overrides[get_replay_worker] = lambda: test_worker
    app.dependency_overrides[get_alert_buffer] = lambda: test_buffer

    viewer_client = TestClient(app, headers={"X-API-Key": NETRA_VIEWER_API_KEY})
    admin_client = TestClient(app, headers={"X-API-Key": NETRA_ADMIN_API_KEY})

    # 1. Viewer can check status
    status_resp = viewer_client.get("/replay/status")
    assert status_resp.status_code == 200
    assert not status_resp.json()["is_running"]

    # 2. Viewer cannot start or stop replay (403 Forbidden)
    assert viewer_client.post("/replay/start", json={"rate": 10.0}).status_code == 403
    assert viewer_client.post("/replay/stop").status_code == 403
    assert viewer_client.post("/replay/step").status_code == 403

    # 3. Admin can single-step
    step_resp = admin_client.post("/replay/step")
    assert step_resp.status_code == 200
    assert "prediction" in step_resp.json()

    # 4. Admin starts replay
    start_resp = admin_client.post("/replay/start", json={"rate": 50.0, "max_flows": 20})
    assert start_resp.status_code == 200
    assert start_resp.json()["is_running"]

    # Starting while running returns 400 Bad Request
    dup_start = admin_client.post("/replay/start", json={"rate": 50.0})
    assert dup_start.status_code == 400

    # 5. Admin stops replay
    stop_resp = admin_client.post("/replay/stop")
    assert stop_resp.status_code == 200
    assert not stop_resp.json()["is_running"]
