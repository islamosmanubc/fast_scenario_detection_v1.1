from celery import Celery

from worker_app.config import get_settings

settings = get_settings()
task_queue = getattr(settings, "CELERY_TASK_QUEUE", "fast_scenario_v1")

celery_app = Celery(
    "fast_scenario_worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["worker_app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    task_always_eager=settings.CELERY_TASK_ALWAYS_EAGER,
    task_default_queue=task_queue,
    task_default_routing_key=task_queue,
    timezone="UTC",
    enable_utc=True,
)
