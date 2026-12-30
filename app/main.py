"""FastAPI application entry point for the Tone Steering Service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import evaluation, generation, presets, routes, steering
from app.config import settings
from app.database.database import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite database on application startup."""
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Activation steering service with paired vector extraction, layer sweep, and control panel.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(routes.router)
app.include_router(steering.router)
app.include_router(generation.router)
app.include_router(presets.router)
app.include_router(evaluation.router)

# Serve frontend static files
if settings.frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.frontend_dir)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the control panel HTML page."""
    index_path = settings.frontend_dir / "index.html"
    return FileResponse(str(index_path))
