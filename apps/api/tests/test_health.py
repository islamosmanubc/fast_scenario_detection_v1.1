from pathlib import Path

from fastapi.testclient import TestClient

from app import config as app_config
from app.db import session as db_session
from app.main import app


def test_health(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "health.sqlite"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("AUTO_CREATE_DB_SCHEMA", "true")
    app_config.get_settings.cache_clear()
    db_session._session_factory.cache_clear()  # type: ignore[attr-defined]

    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app"] == "fast-scenario-api"
    assert payload["gemini_enabled"] is False
