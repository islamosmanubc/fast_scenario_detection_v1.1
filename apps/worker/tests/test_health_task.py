from worker_app.tasks import health


def test_health_task() -> None:
    payload = health()
    assert payload["status"] == "ok"
    assert payload["worker"] == "fast-scenario-worker"
    assert payload["gemini_enabled"] is False
