"""Inference and flow prediction endpoint."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from ids.api.auth import User, require_viewer
from ids.api.dependencies import ModelRegistry, determine_severity, get_model_registry
from ids.api.schemas import PredictRequest, PredictResponse

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictResponse)
def predict_flow(
    req: PredictRequest,
    registry: Annotated[ModelRegistry, Depends(get_model_registry)],
    user: Annotated[User, Depends(require_viewer)],
) -> PredictResponse:
    """Predict intrusion class and probability distribution for a 78-feature network flow."""
    try:
        pred_class, pred_idx, confidence, probs, novelty, out_of_distribution = registry.predict(
            model_name=req.model,
            raw_features=req.features,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error executing model inference",
        ) from e

    is_attack = pred_class != "BENIGN"
    severity = determine_severity(pred_class, confidence)
    now_iso = datetime.now(UTC).isoformat()

    return PredictResponse(
        predicted_class=pred_class,
        predicted_index=pred_idx,
        confidence=confidence,
        is_attack=is_attack,
        severity=severity,
        probabilities=probs,
        model=req.model,
        timestamp=now_iso,
        novelty=novelty,
        out_of_distribution=out_of_distribution,
    )
