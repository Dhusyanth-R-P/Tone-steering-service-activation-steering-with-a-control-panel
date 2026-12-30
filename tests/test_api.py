"""API integration tests using FastAPI TestClient with isolated DB and mocked model."""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database.database import init_db
from app.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a TestClient backed by a temporary SQLite database."""
    test_db = tmp_path / "test_tone_steering.db"
    monkeypatch.setattr(settings, "database_path", test_db)

    # Patch default db_path in database module functions
    import app.database.database as db_mod
    import app.database.models as models_mod

    monkeypatch.setattr(db_mod, "get_connection", lambda db_path=test_db: __import__("sqlite3").connect(str(test_db), check_same_thread=False))

    # Re-bind row_factory in patched get_connection
    import sqlite3

    def _test_conn(db_path=test_db):
        conn = sqlite3.connect(str(test_db), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(db_mod, "get_connection", _test_conn)
    monkeypatch.setattr(models_mod, "db_session", db_mod.db_session)
    init_db(test_db)

    with TestClient(app) as tc:
        yield tc


def test_health_and_model_status(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body

    r2 = client.get("/api/model/status")
    assert r2.status_code == 200
    assert "model_name" in r2.json()


def test_presets_crud(client: TestClient):
    create_resp = client.post(
        "/api/presets",
        json={
            "name": "Friendly Test",
            "description": "Warm tone",
            "target_tone": "Friendly",
            "contrast_tone": "Formal",
            "layer_idx": 8,
            "strength": 1.5,
        },
    )
    assert create_resp.status_code == 201
    preset = create_resp.json()["preset"]
    preset_id = preset["id"]

    list_resp = client.get("/api/presets")
    assert list_resp.status_code == 200
    assert list_resp.json()["count"] == 1

    upd_resp = client.put(f"/api/presets/{preset_id}", json={"strength": 2.0})
    assert upd_resp.status_code == 200
    assert upd_resp.json()["preset"]["strength"] == 2.0

    del_resp = client.delete(f"/api/presets/{preset_id}")
    assert del_resp.status_code == 200
    assert client.get("/api/presets").json()["count"] == 0


def test_generate_and_history_with_mocked_model(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    from app.core.steering_engine import GenerationResult
    import app.services.generation_service as gen_svc

    def fake_generate_text(**kwargs):
        return GenerationResult(
            text="Mocked response.",
            prompt_tokens=5,
            generated_tokens=3,
            latency_ms=12.5,
            steered=False,
        )

    monkeypatch.setattr(gen_svc, "generate_text", fake_generate_text)

    resp = client.post(
        "/api/generate",
        json={
            "prompt": "Hello!",
            "tone": "Friendly",
            "steering_enabled": False,
            "compare_normal": True,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["normal_output"] == "Mocked response."

    hist = client.get("/api/history").json()
    assert hist["count"] == 1

    cleared = client.delete("/api/history").json()
    assert cleared["deleted_count"] == 1


def test_evaluate_endpoint_and_validation(client: TestClient):
    # Validation error on empty prompt
    bad = client.post("/api/generate", json={"prompt": ""})
    assert bad.status_code == 422

    ev = client.post(
        "/api/evaluate",
        json={
            "prompt": "Help with order",
            "target_tone": "Friendly",
            "normal_output": "Please wait.",
            "steered_output": "Hey! No worries, I'm happy to help!",
            "save": True,
        },
    )
    assert ev.status_code == 200
    assert ev.json()["evaluation"]["score_delta"] > 0

    results = client.get("/api/evaluate/results").json()
    assert results["count"] == 1


def test_unknown_preset_returns_clear_error(client: TestClient):
    client.post(
        "/api/presets",
        json={"name": "Formal", "target_tone": "Formal", "layer_idx": 12, "strength": 1.5},
    )
    resp = client.post(
        "/api/generate",
        json={"prompt": "Hello", "preset_name": "DoesNotExist"},
    )
    assert resp.status_code == 400
    assert "Unknown preset" in resp.json()["detail"]
    assert "Formal" in resp.json()["detail"]



def test_task_accuracy_endpoint_and_persistence(client: TestClient):
    resp = client.post(
        "/api/evaluate/task",
        json={
            "prompt": "When will the package arrive?",
            "reference_answer": "The package will arrive on Friday.",
            "generated_output": "The package will arrive on Friday.",
            "save": True,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["evaluation"]["score"] == 1.0

    results = client.get("/api/evaluate/task/results").json()
    assert results["count"] == 1
