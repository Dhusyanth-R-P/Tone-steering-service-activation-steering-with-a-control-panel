"""CRUD repository helpers for SQLite persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.database.database import db_session


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Steering Vectors Metadata
# ---------------------------------------------------------------------------

def save_vector_record(meta: dict[str, Any], db_path: Path = settings.database_path) -> None:
    """Insert or replace steering vector metadata in SQLite."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO steering_vectors (
                vector_id, name, target_tone, contrast_tone, model_name,
                layer_idx, hidden_size, norm, normalized,
                num_target_examples, num_contrast_examples, tensor_file, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["vector_id"],
                meta["name"],
                meta["target_tone"],
                meta["contrast_tone"],
                meta["model_name"],
                int(meta["layer_idx"]),
                int(meta["hidden_size"]),
                float(meta["norm"]),
                1 if meta.get("normalized") else 0,
                int(meta["num_target_examples"]),
                int(meta["num_contrast_examples"]),
                meta["tensor_file"],
                meta["created_at"],
            ),
        )


def list_vector_records(db_path: Path = settings.database_path) -> list[dict[str, Any]]:
    """List all steering vector records ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM steering_vectors ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Tone Presets
# ---------------------------------------------------------------------------

def create_preset(data: dict[str, Any], db_path: Path = settings.database_path) -> dict[str, Any]:
    """Create a new tone preset and return the stored record."""
    now = _now_iso()
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO tone_presets (
                name, description, target_tone, contrast_tone, vector_id,
                layer_idx, strength, max_new_tokens, measured,
                measurement_notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["name"],
                data.get("description", ""),
                data["target_tone"],
                data.get("contrast_tone", ""),
                data.get("vector_id", ""),
                int(data.get("layer_idx", 8)),
                float(data.get("strength", 1.5)),
                int(data.get("max_new_tokens", 128)),
                1 if data.get("measured", False) else 0,
                data.get("measurement_notes", ""),
                now,
                now,
            ),
        )
        preset_id = cursor.lastrowid
        row = conn.execute(
            "SELECT * FROM tone_presets WHERE id = ?", (preset_id,)
        ).fetchone()
    return dict(row)


def list_presets(db_path: Path = settings.database_path) -> list[dict[str, Any]]:
    """Return all saved tone presets."""
    with db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM tone_presets ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def get_preset(preset_id: int, db_path: Path = settings.database_path) -> Optional[dict[str, Any]]:
    """Get a single preset by ID."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM tone_presets WHERE id = ?", (preset_id,)).fetchone()
    return dict(row) if row else None


def update_preset(
    preset_id: int, updates: dict[str, Any], db_path: Path = settings.database_path
) -> Optional[dict[str, Any]]:
    """Update fields of an existing preset."""
    existing = get_preset(preset_id, db_path)
    if existing is None:
        return None

    allowed_fields = {
        "name",
        "description",
        "target_tone",
        "contrast_tone",
        "vector_id",
        "layer_idx",
        "strength",
        "max_new_tokens",
        "measured",
        "measurement_notes",
    }
    fields_to_set: dict[str, Any] = {}
    for k, v in updates.items():
        if k in allowed_fields and v is not None:
            fields_to_set[k] = (1 if v else 0) if k == "measured" else v

    if not fields_to_set:
        return existing

    fields_to_set["updated_at"] = _now_iso()
    assignments = ", ".join(f"{col} = ?" for col in fields_to_set)
    values = list(fields_to_set.values()) + [preset_id]

    with db_session(db_path) as conn:
        conn.execute(f"UPDATE tone_presets SET {assignments} WHERE id = ?", values)
        row = conn.execute("SELECT * FROM tone_presets WHERE id = ?", (preset_id,)).fetchone()
    return dict(row) if row else None


def delete_preset(preset_id: int, db_path: Path = settings.database_path) -> bool:
    """Delete a preset by ID. Returns True if a row was deleted."""
    with db_session(db_path) as conn:
        cursor = conn.execute("DELETE FROM tone_presets WHERE id = ?", (preset_id,))
    return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Generation History
# ---------------------------------------------------------------------------

def add_history_entry(entry: dict[str, Any], db_path: Path = settings.database_path) -> dict[str, Any]:
    """Insert a generation history entry."""
    now = _now_iso()
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO generation_history (
                prompt, tone, vector_id, layer_idx, strength, steering_enabled,
                normal_output, steered_output, normal_latency_ms, steered_latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry["prompt"],
                entry.get("tone", ""),
                entry.get("vector_id", ""),
                entry.get("layer_idx"),
                float(entry.get("strength", 0.0)),
                1 if entry.get("steering_enabled", True) else 0,
                entry.get("normal_output", ""),
                entry.get("steered_output", ""),
                float(entry.get("normal_latency_ms", 0.0)),
                float(entry.get("steered_latency_ms", 0.0)),
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM generation_history WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
    return dict(row)


def list_history(limit: int = 50, db_path: Path = settings.database_path) -> list[dict[str, Any]]:
    """Return recent generation history ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM generation_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def clear_history(db_path: Path = settings.database_path) -> int:
    """Delete all generation history records and return count deleted."""
    with db_session(db_path) as conn:
        cursor = conn.execute("DELETE FROM generation_history")
    return cursor.rowcount


# ---------------------------------------------------------------------------
# Evaluation Results
# ---------------------------------------------------------------------------

def save_evaluation_result(
    result: dict[str, Any], db_path: Path = settings.database_path
) -> dict[str, Any]:
    """Persist an evaluation comparison result."""
    now = _now_iso()
    details = json.dumps(
        {
            "normal_details": result.get("normal_details", {}),
            "steered_details": result.get("steered_details", {}),
            "limitations": result.get("limitations", ""),
        }
    )
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO evaluation_results (
                prompt, target_tone, vector_id, layer_idx, strength,
                normal_output, steered_output, normal_score, steered_score,
                score_delta, method, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["prompt"],
                result["target_tone"],
                result.get("vector_id", ""),
                result.get("layer_idx"),
                float(result.get("strength", 0.0)),
                result["normal_output"],
                result["steered_output"],
                float(result["normal_score"]),
                float(result["steered_score"]),
                float(result["score_delta"]),
                result.get("method", "lexical_heuristic_v1"),
                details,
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM evaluation_results WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
    return dict(row)


def list_evaluation_results(
    limit: int = 50, db_path: Path = settings.database_path
) -> list[dict[str, Any]]:
    """List saved evaluation results ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM evaluation_results ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    parsed: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["details"] = json.loads(item.pop("details_json", "{}"))
        except Exception:
            item["details"] = {}
        parsed.append(item)
    return parsed


# ---------------------------------------------------------------------------
# Task Accuracy Results
# ---------------------------------------------------------------------------

def save_task_accuracy_result(
    result: dict[str, Any], db_path: Path = settings.database_path
) -> dict[str, Any]:
    """Persist a task-accuracy heuristic result."""
    now = _now_iso()
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO task_accuracy_results (
                prompt, reference_answer, generated_output, score,
                sequence_ratio, token_jaccard, method, limitations, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["prompt"],
                result["reference_answer"],
                result["generated_output"],
                float(result["score"]),
                float(result["sequence_ratio"]),
                float(result["token_jaccard"]),
                result["method"],
                result["limitations"],
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM task_accuracy_results WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
    return dict(row)


def list_task_accuracy_results(
    limit: int = 50, db_path: Path = settings.database_path
) -> list[dict[str, Any]]:
    """List saved task-accuracy results ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM task_accuracy_results ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Model Config
# ---------------------------------------------------------------------------

def set_model_config(key: str, value: str, db_path: Path = settings.database_path) -> None:
    """Save or update a key-value model configuration entry."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO model_config (key, value, updated_at)
            VALUES (?, ?, ?)
            """,
            (key, value, _now_iso()),
        )
