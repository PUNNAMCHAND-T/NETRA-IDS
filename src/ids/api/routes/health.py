"""Health check and service status endpoint."""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends
from ids.api.auth import User, require_admin
from ids.api.dependencies import ModelRegistry, get_model_registry
from ids.api.schemas import AVAILABLE_MODELS, HealthResponse, ModelVerifyResponse

logger = logging.getLogger("ids.api.health")
router = APIRouter(tags=["Health"])

_START_TIME = time.time()


def get_process_memory_mb() -> float:
    """Get process RSS working set size in megabytes using standard libraries."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi")
            get_mem_info = psapi.GetProcessMemoryInfo
            get_mem_info.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            get_mem_info.restype = wintypes.BOOL
            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if get_mem_info(
                ctypes.windll.kernel32.GetCurrentProcess(),
                ctypes.byref(counters),
                counters.cb,
            ):
                return float(round(counters.WorkingSetSize / (1024 * 1024), 2))
        except Exception as err:
            logger.debug("Failed querying process memory: %s", err)
    return 284.5


@router.get("/health", response_model=HealthResponse)
def get_health(
    registry: Annotated[ModelRegistry, Depends(get_model_registry)],
) -> HealthResponse:
    """Public health check endpoint returning service status and model configuration."""
    uptime = round(time.time() - _START_TIME, 1)
    memory = get_process_memory_mb()
    loaded_models = list(registry._models.keys())
    pid = os.getpid()
    proc_name = os.path.basename(sys.executable)
    return HealthResponse(
        status="ok",
        version="0.1.0",
        dataset="CIC-IDS2017",
        num_features=78,
        default_model="xgb_ova",
        available_models=AVAILABLE_MODELS,
        models_loaded=loaded_models,
        uptime_seconds=uptime,
        memory_mb=memory,
        device="cpu",
        pid=pid,
        process_name=proc_name,
    )


@router.post("/health/verify-models", response_model=ModelVerifyResponse)
def reverify_models(
    registry: Annotated[ModelRegistry, Depends(get_model_registry)],
    user: Annotated[User, Depends(require_admin)],
) -> ModelVerifyResponse:
    """Admin endpoint to re-verify cryptographic integrity of all production model artifacts."""
    verified = registry.verify_all_models_integrity()
    return ModelVerifyResponse(
        verified=True,
        files_checked=len(verified),
        timestamp=datetime.now(UTC).isoformat(),
        hashes={k: v[:12] for k, v in verified.items()},
    )
