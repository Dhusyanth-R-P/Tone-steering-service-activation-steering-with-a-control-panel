"""Service layer for managing tone presets."""

from __future__ import annotations

import sqlite3
from typing import Any

from app.database import models as db_models
from app.schemas.request_models import PresetCreateRequest, PresetUpdateRequest


def get_all_presets() -> list[dict[str, Any]]:
    """Return all saved tone presets."""
    return db_models.list_presets()


def create_new_preset(req: PresetCreateRequest) -> dict[str, Any]:
    """Create a new tone preset, raising ValueError on duplicate names."""
    try:
        return db_models.create_preset(req.model_dump())
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"A preset named '{req.name}' already exists.") from exc


def update_existing_preset(preset_id: int, req: PresetUpdateRequest) -> dict[str, Any]:
    """Update an existing preset or raise KeyError if not found."""
    try:
        updated = db_models.update_preset(preset_id, req.model_dump(exclude_unset=True))
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"A preset with that name already exists.") from exc
    if updated is None:
        raise KeyError(f"Preset {preset_id} not found.")
    return updated


def remove_preset(preset_id: int) -> None:
    """Delete a preset or raise KeyError if not found."""
    deleted = db_models.delete_preset(preset_id)
    if not deleted:
        raise KeyError(f"Preset {preset_id} not found.")
