"""Health and model status API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.core.model_loader import model_manager

router = APIRouter()


@router.get("/health")
def health_check() -> dict:
    """Return application health, model status, and device info."""
    status = model_manager.get_status()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "model_loaded": status["loaded"],
        "model_name": status["model_name"],
        "device": status["device"],
    }


@router.get("/api/model/status")
def model_status() -> dict:
    """Return detailed model loading status and architecture metadata."""
    return model_manager.get_status()


@router.post("/api/model/load")
def load_model_endpoint() -> dict:
    """Explicitly load the language model into memory."""
    try:
        model_manager.load()
        return {"status": "loaded", **model_manager.get_status()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {exc}") from exc
