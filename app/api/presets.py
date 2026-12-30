"""Tone preset management API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.request_models import PresetCreateRequest, PresetUpdateRequest
from app.services.preset_service import (
    create_new_preset,
    get_all_presets,
    remove_preset,
    update_existing_preset,
)

router = APIRouter(prefix="/api/presets", tags=["Presets"])


@router.get("")
def list_presets_endpoint() -> dict:
    """List all saved tone presets."""
    presets = get_all_presets()
    return {"count": len(presets), "presets": presets}


@router.post("", status_code=201)
def create_preset_endpoint(req: PresetCreateRequest) -> dict:
    """Create a new tone preset."""
    try:
        preset = create_new_preset(req)
        return {"status": "created", "preset": preset}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/{preset_id}")
def update_preset_endpoint(preset_id: int, req: PresetUpdateRequest) -> dict:
    """Update an existing tone preset."""
    try:
        preset = update_existing_preset(preset_id, req)
        return {"status": "updated", "preset": preset}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{preset_id}")
def delete_preset_endpoint(preset_id: int) -> dict:
    """Delete a tone preset."""
    try:
        remove_preset(preset_id)
        return {"status": "deleted", "preset_id": preset_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
