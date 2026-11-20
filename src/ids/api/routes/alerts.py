"""Alert query and ingestion endpoints for live dashboard monitoring."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from ids.api.auth import User, require_admin, require_viewer
from ids.api.dependencies import AlertBuffer, get_alert_buffer
from ids.api.schemas import AlertItem, AlertsResponse, SeverityLevel

router = APIRouter(tags=["Alerts"])


@router.get("/alerts", response_model=AlertsResponse)
def get_alerts(
    buffer: Annotated[AlertBuffer, Depends(get_alert_buffer)],
    user: Annotated[User, Depends(require_viewer)],
    limit: Annotated[int, Query(ge=1, le=500, description="Max alerts to retrieve")] = 50,
    offset: Annotated[int, Query(ge=0, description="Pagination offset")] = 0,
    severity: Annotated[SeverityLevel | None, Query(description="Filter by severity level")] = None,
    attack_class: Annotated[str | None, Query(description="Filter by attack class")] = None,
    marker: Annotated[
        str | None, Query(description="Filter by marker (e.g. missed, correct, false_positive)")
    ] = None,
) -> AlertsResponse:
    """Retrieve paginated live alerts with optional severity, attack class, and marker filters."""
    total, items = buffer.get_alerts(
        limit=limit,
        offset=offset,
        severity=severity,
        attack_class=attack_class,
        marker=marker,
    )
    return AlertsResponse(
        total=total,
        limit=limit,
        offset=offset,
        alerts=items,
    )


@router.post("/alerts", response_model=AlertItem, status_code=status.HTTP_201_CREATED)
def create_alert(
    alert: AlertItem,
    buffer: Annotated[AlertBuffer, Depends(get_alert_buffer)],
    user: Annotated[User, Depends(require_admin)],
) -> AlertItem:
    """Register a new intrusion alert in the live monitoring buffer (Admin only)."""
    if not alert.id:
        alert.id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    if not alert.timestamp:
        alert.timestamp = datetime.now(UTC).isoformat()
    buffer.add_alert(alert)
    return alert


@router.delete("/alerts")
def clear_alerts(
    buffer: Annotated[AlertBuffer, Depends(get_alert_buffer)],
    user: Annotated[User, Depends(require_admin)],
) -> dict[str, str | int]:
    """Clear all alerts from the buffer (Admin only)."""
    cleared = buffer.clear()
    return {"cleared": cleared, "detail": f"Successfully cleared {cleared} alerts."}
