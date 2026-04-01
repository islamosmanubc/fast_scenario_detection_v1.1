from app.workers import client as worker_client


def test_dispatch_video_processing_routes_to_configured_queue(monkeypatch) -> None:
    class _FakeTask:
        id = "queued-task-123"

    captured: dict[str, object] = {}

    def fake_send_task(name: str, args: list[str], queue: str, routing_key: str) -> _FakeTask:
        captured["name"] = name
        captured["args"] = args
        captured["queue"] = queue
        captured["routing_key"] = routing_key
        return _FakeTask()

    monkeypatch.setattr(worker_client.celery_client, "send_task", fake_send_task)
    monkeypatch.setattr(worker_client, "_get_task_queue", lambda: "dedicated-fast-scenario-queue")

    task_id = worker_client.dispatch_video_processing(
        job_id="job-1",
        video_id="video-1",
        storage_path="/tmp/test.mp4",
        source_filename="test.mp4",
    )

    assert task_id == "queued-task-123"
    assert captured == {
        "name": "worker.process_video",
        "args": ["job-1", "video-1", "/tmp/test.mp4", "test.mp4"],
        "queue": "dedicated-fast-scenario-queue",
        "routing_key": "dedicated-fast-scenario-queue",
    }
