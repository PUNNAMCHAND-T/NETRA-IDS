"""Traffic replay worker management endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from ids.api.auth import User, require_admin, require_viewer
from ids.api.dependencies import get_replay_worker
from ids.api.schemas import ReplayStartRequest, ReplayStatusResponse

router = APIRouter(prefix="/replay", tags=["Traffic Replay"])


@router.get("/status", response_model=ReplayStatusResponse)
def get_replay_status(
    worker: Annotated[Any, Depends(get_replay_worker)],
    user: Annotated[User, Depends(require_viewer)],
) -> ReplayStatusResponse:
    """Query current status of the traffic replay engine."""
    return worker.status()


@router.post("/start", response_model=ReplayStatusResponse)
def start_replay(
    req: ReplayStartRequest,
    worker: Annotated[Any, Depends(get_replay_worker)],
    user: Annotated[User, Depends(require_admin)],
) -> ReplayStatusResponse:
    """Start simulated network traffic replay (Admin only)."""
    try:
        worker.start(
            model=req.model,
            rate=req.rate,
            max_flows=req.max_flows,
            auto_explain=req.auto_explain,
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e

    return worker.status()


@router.post("/stop", response_model=ReplayStatusResponse)
def stop_replay(
    worker: Annotated[Any, Depends(get_replay_worker)],
    user: Annotated[User, Depends(require_admin)],
) -> ReplayStatusResponse:
    """Halt active traffic replay worker (Admin only)."""
    worker.stop()
    return worker.status()


@router.post("/step")
def step_replay(
    worker: Annotated[Any, Depends(get_replay_worker)],
    user: Annotated[User, Depends(require_admin)],
) -> dict[str, Any]:
    """Single-step flow replay for deterministic debugging (Admin only)."""
    try:
        pred, alert = worker.step_once()
        return {
            "prediction": pred,
            "alert": alert.model_dump() if alert else None,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Replay step failed: {e}",
        ) from e
