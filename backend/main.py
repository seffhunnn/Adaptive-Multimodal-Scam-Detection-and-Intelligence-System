"""
FastAPI Application Entrypoint for Adaptive Multimodal Scam Detection System.

Lifespan initializes and caches all four trained deep learning models on server startup.
Routes expose health checks, model status diagnostics, and multimodal analysis.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, status, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.config import API_TITLE, API_VERSION, API_DESCRIPTION, PROJECT_ROOT
from backend.services.model_loader import get_model_container
from backend.services.asr_service import get_asr_service
from backend.routes.health import router as health_router
from backend.routes.analysis import router as analysis_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("backend_main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application Lifespan Context Manager.
    Preloads all 4 ML models once into memory on server startup.
    Cleans up GPU cache on server shutdown.
    """
    logger.info("=======================================================")
    logger.info("Initializing Backend: Loading ML Models into Memory...")
    logger.info("=======================================================")

    container = get_model_container()
    try:
        container.load_all_models()
        logger.info(f"Models successfully loaded and ready on {container.device}.")

        asr_svc = get_asr_service()
        asr_svc.load_model()
        logger.info(f"Local Whisper ASR successfully loaded and ready on {asr_svc.device}.")
    except Exception as e:
        logger.error(f"Fatal error loading model checkpoints: {e}", exc_info=True)
        raise

    yield

    logger.info("Shutting down backend service...")


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for Frontend Development (Phase 8B)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/static/") or path in ("/app", "/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Register API Routers
app.include_router(health_router)
app.include_router(analysis_router)


@app.get("/", status_code=status.HTTP_200_OK, tags=["Root"])
def root_endpoint(request: Request) -> Response:
    """API Landing Endpoint or browser redirect to frontend application."""
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        return RedirectResponse(url="/app", status_code=status.HTTP_307_TEMPORARY_REDIRECT)
    container = get_model_container()
    return JSONResponse(
        content={
            "service": API_TITLE,
            "version": API_VERSION,
            "status": "operational",
            "device": str(container.device),
            "documentation": "/docs",
            "endpoints": {
                "health": "GET /api/health",
                "models_status": "GET /api/models/status",
                "analyze": "POST /api/analyze",
                "app": "GET /app",
            },
        }
    )


# Serve Static Frontend Assets (Phase 8B)
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

    @app.get("/app", include_in_schema=False)
    def serve_frontend_app() -> FileResponse:
        """Serve Human-Centred Frontend Single Page Application."""
        response = FileResponse(FRONTEND_DIR / "index.html")
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        """Lightweight empty response for browser favicon requests."""
        return Response(status_code=status.HTTP_204_NO_CONTENT)

