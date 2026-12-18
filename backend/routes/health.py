"""
System Health and Model Diagnostic Status Endpoints.
"""

from __future__ import annotations

import sys
import torch
from fastapi import APIRouter, status
from backend.services.model_loader import get_model_container
from backend.schemas.response import HealthResponse, ModelsStatusResponse

router = APIRouter(prefix="/api", tags=["Health & Diagnostics"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="System Health Check",
    description="Returns high-level API status, environment info, CUDA status, and model readiness.",
)
def get_health() -> HealthResponse:
    container = get_model_container()
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"

    return HealthResponse(
        api_status="healthy" if container.is_ready() else "degraded",
        environment="production",
        model_suite=container.suite,
        python_version=sys.version.split()[0],
        cuda_available=cuda_avail,
        device_name=device_name,
        models_loaded=container.is_ready(),
    )


@router.get(
    "/models/status",
    response_model=ModelsStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Model Readiness Status",
    description="Returns detailed diagnostic loading status and input dimensions for all 4 ML models.",
)
def get_models_status() -> ModelsStatusResponse:
    container = get_model_container()
    status_data = container.get_status_dict()
    return ModelsStatusResponse(**status_data)

