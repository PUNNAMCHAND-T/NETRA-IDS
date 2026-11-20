"""LLM report generation and explanation evaluation module."""

from ids.llm.generator import (
    SYSTEM_PROMPT,
    CallCounter,
    GeminiProvider,
    LLMCache,
    LLMReportGenerator,
    build_alert_prompt,
)
from ids.llm.guidance import STATIC_GUIDANCE, get_static_guidance
from ids.llm.provider import FakeLLMProvider, LLMProvider, TemplateProvider
from ids.llm.schema import (
    CIC_CLASSES,
    CIC_FEATURE_ALLOWLIST,
    AlertFeature,
    AlertInput,
    LLMReportPayload,
    ReportSchema,
)
from ids.llm.validator import ReportValidator, ValidationResult

__all__ = [
    "CIC_CLASSES",
    "CIC_FEATURE_ALLOWLIST",
    "AlertFeature",
    "AlertInput",
    "LLMReportPayload",
    "ReportSchema",
    "STATIC_GUIDANCE",
    "get_static_guidance",
    "LLMProvider",
    "TemplateProvider",
    "FakeLLMProvider",
    "ReportValidator",
    "ValidationResult",
    "CallCounter",
    "LLMCache",
    "GeminiProvider",
    "LLMReportGenerator",
    "SYSTEM_PROMPT",
    "build_alert_prompt",
]
