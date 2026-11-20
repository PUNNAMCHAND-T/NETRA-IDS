"""Local model explanation endpoint (SHAP & LIME)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from ids.api.auth import User, require_viewer
from ids.api.dependencies import ModelRegistry, get_model_registry
from ids.api.schemas import ExplainRequest, ExplainResponse

router = APIRouter(tags=["Explanation"])


@router.post("/explain", response_model=ExplainResponse)
def explain_flow(
    req: ExplainRequest,
    registry: Annotated[ModelRegistry, Depends(get_model_registry)],
    user: Annotated[User, Depends(require_viewer)],
) -> ExplainResponse:
    """Generate local feature attributions using SHAP or additive LIME."""
    try:
        (
            pred_class,
            explained_class,
            target_conf,
            base_val,
            model_out,
            top_feats,
            all_attrs,
            novelty,
            out_of_distribution,
        ) = registry.explain(
            model_name=req.model,
            explainer_type=req.explainer,
            raw_features=req.features,
            top_k=req.top_k,
            target_class=req.target_class,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error generating flow explanation",
        ) from e

    return ExplainResponse(
        model=req.model,
        explainer=req.explainer,
        predicted_class=pred_class,
        explained_class=explained_class,
        confidence=target_conf,
        base_value=base_val,
        model_output=model_out,
        top_features=top_feats,
        all_attributions=all_attrs,
        novelty=novelty,
        out_of_distribution=out_of_distribution,
    )
