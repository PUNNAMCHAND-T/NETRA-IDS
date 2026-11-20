"""Analyst explanation report generation endpoint."""

from __future__ import annotations

import logging
import os
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from ids.api.auth import Role, User, require_viewer
from ids.api.schemas import ReportRequest, ReportResponse
from ids.llm.generator import GeminiProvider, LLMReportGenerator, _resolve_api_key
from ids.llm.provider import TemplateProvider
from ids.llm.schema import AlertFeature, AlertInput

logger = logging.getLogger("ids.api.report")
router = APIRouter(tags=["Reporting"])


@router.post("/report", response_model=ReportResponse)
def generate_report(
    req: ReportRequest,
    user: Annotated[User, Depends(require_viewer)],
) -> ReportResponse:
    """Generate a grounded security analyst report using LLM or deterministic template fallback."""
    if req.use_llm and user.role != Role.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required to generate LLM explanation reports.",
        )

    alert_id = req.alert_id or f"ALT-{uuid.uuid4().hex[:8].upper()}"

    # Prepare top 5 AlertFeatures for the report engine
    raw_feats = req.top_features[:5]
    if len(raw_feats) < 5:
        # If fewer than 5 provided, pad dummy allowlisted features
        allowlisted_pad = [
            "Destination Port",
            "Flow Duration",
            "Total Fwd Packets",
            "Bwd Packet Length Mean",
            "Fwd Packet Length Max",
        ]
        existing = {f.feature_name for f in raw_feats}
        for pad_name in allowlisted_pad:
            if len(raw_feats) >= 5:
                break
            if pad_name not in existing:
                from ids.api.schemas import FeatureAttribution

                raw_feats.append(
                    FeatureAttribution(
                        feature_name=pad_name,
                        feature_index=0,
                        attribution=0.0001,
                        feature_value=0.0,
                        direction="supports",
                    )
                )

    total_abs_attr = sum(abs(f.attribution) for f in raw_feats) or 1.0
    alert_features: list[AlertFeature] = []

    for f in raw_feats[:5]:
        share = float(f.attribution / total_abs_attr)
        # Ensure direction strictly matches share sign (SECURITY §5 rule)
        direction = "supports" if share >= 0 else "opposes"
        # Proxy z-score bounded to [-10, 10]
        z_score = float(max(-10.0, min(10.0, f.attribution * 2.0)))
        alert_features.append(
            AlertFeature(
                feature_name=f.feature_name,
                attribution_share=share,
                z_score=z_score,
                direction=direction,
            )
        )

    try:
        alert_input = AlertInput(
            alert_id=alert_id,
            predicted_class=req.predicted_class,
            confidence=req.confidence,
            top_features=alert_features,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid alert input grounding: {e}",
        ) from e

    # Determine provider: Template by default;
    # Gemini only if explicitly requested, enabled, and key exists
    llm_enabled = os.getenv("LLM_ENABLED", "false").lower() in ("true", "1")
    api_key = _resolve_api_key()
    has_gemini = req.use_llm and llm_enabled and bool(api_key)
    if has_gemini:
        try:
            model = os.getenv("LLM_MODEL", "gemini-1.5-flash")
            gemini_provider = GeminiProvider(model=model, api_key=api_key)
            generator = LLMReportGenerator(provider=gemini_provider)
            report = generator.generate(alert_input)
            provider_used = report.source
        except Exception as err:
            logger.warning("LLM report generation failed; falling back to template: %s", err)
            template_provider = TemplateProvider()
            generator = LLMReportGenerator(provider=template_provider)
            report = generator.generate(alert_input)
            provider_used = "template_fallback"
    else:
        template_provider = TemplateProvider()
        generator = LLMReportGenerator(provider=template_provider)
        report = generator.generate(alert_input)
        provider_used = "template"

    return ReportResponse(
        alert_id=report.alert_id,
        predicted_class=report.predicted_class,
        confidence=report.confidence,
        summary=report.summary,
        evidence=report.evidence,
        suggested_action=report.suggested_action,
        confidence_note=report.confidence_note,
        provider=provider_used,
        validated=report.validation_passed,
    )
