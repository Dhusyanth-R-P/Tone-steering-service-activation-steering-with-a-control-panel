"""SQLite database connection and schema initialization."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import settings


def get_connection(db_path: Path = settings.database_path) -> sqlite3.Connection:
    """Create a SQLite connection with row_factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session(db_path: Path = settings.database_path) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and closes the connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = settings.database_path) -> None:
    """Create all required SQLite tables if they do not exist."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS steering_vectors (
                vector_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                target_tone TEXT NOT NULL,
                contrast_tone TEXT NOT NULL,
                model_name TEXT NOT NULL,
                layer_idx INTEGER NOT NULL,
                hidden_size INTEGER NOT NULL,
                norm REAL NOT NULL,
                normalized INTEGER NOT NULL DEFAULT 0,
                num_target_examples INTEGER NOT NULL,
                num_contrast_examples INTEGER NOT NULL,
                tensor_file TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tone_presets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT DEFAULT '',
                target_tone TEXT NOT NULL,
                contrast_tone TEXT DEFAULT '',
                vector_id TEXT DEFAULT '',
                layer_idx INTEGER NOT NULL DEFAULT 8,
                strength REAL NOT NULL DEFAULT 1.5,
                max_new_tokens INTEGER NOT NULL DEFAULT 128,
                measured INTEGER NOT NULL DEFAULT 0,
                measurement_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS generation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                tone TEXT DEFAULT '',
                vector_id TEXT DEFAULT '',
                layer_idx INTEGER,
                strength REAL NOT NULL DEFAULT 0.0,
                steering_enabled INTEGER NOT NULL DEFAULT 1,
                normal_output TEXT DEFAULT '',
                steered_output TEXT DEFAULT '',
                normal_latency_ms REAL DEFAULT 0.0,
                steered_latency_ms REAL DEFAULT 0.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evaluation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                target_tone TEXT NOT NULL,
                vector_id TEXT DEFAULT '',
                layer_idx INTEGER,
                strength REAL DEFAULT 0.0,
                normal_output TEXT NOT NULL,
                steered_output TEXT NOT NULL,
                normal_score REAL NOT NULL,
                steered_score REAL NOT NULL,
                score_delta REAL NOT NULL,
                method TEXT NOT NULL,
                details_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS task_accuracy_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                reference_answer TEXT NOT NULL,
                generated_output TEXT NOT NULL,
                score REAL NOT NULL,
                sequence_ratio REAL NOT NULL,
                token_jaccard REAL NOT NULL,
                method TEXT NOT NULL,
                limitations TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
