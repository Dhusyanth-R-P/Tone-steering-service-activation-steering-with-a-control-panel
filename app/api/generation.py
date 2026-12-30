"""Text generation, streaming, and generation history API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.database.models import clear_history, list_history
from app.schemas.request_models import GenerateRequest
from app.services.generation_service import (
    run_comparison_generation,
    stream_generation_events,
)

router = APIRouter(prefix="/api", tags=["Generation"])


@router.post("/generate")
def generate_endpoint(req: GenerateRequest) -> dict:
    """Generate normal and/or steered text and save to generation history."""
    try:
        return run_comparison_generation(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc


@router.post("/generate/stream")
def generate_stream_endpoint(req: GenerateRequest) -> StreamingResponse:
    """Stream generated tokens using Server-Sent Events (SSE)."""
    try:
        return StreamingResponse(
            stream_generation_events(req),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/history")
def get_history(limit: int = 50) -> dict:
    """Return recent generation history records."""
    items = list_history(limit=max(1, min(limit, 200)))
    return {"count": len(items), "history": items}


@router.delete("/history")
def delete_history() -> dict:
    """Clear all generation history records."""
    deleted_count = clear_history()
    return {"status": "cleared", "deleted_count": deleted_count}
