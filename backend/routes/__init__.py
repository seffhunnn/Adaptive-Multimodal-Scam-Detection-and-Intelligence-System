"""
API Routes Package.
"""
from backend.routes.health import router as health_router
from backend.routes.analysis import router as analysis_router

__all__ = [
    "health_router",
    "analysis_router",
]

