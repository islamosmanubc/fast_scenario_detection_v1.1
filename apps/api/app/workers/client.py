from celery import Celery

from app.config import get_settings

settings = get_settings()

celery_client = Celery(
    "fast_scenario_api_client",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)


def _get_task_queue() -> str:
    return getattr(settings, "CELERY_TASK_QUEUE", "fast_scenario_v1")


def dispatch_video_processing(job_id: str, video_id: str, storage_path: str, source_filename: str) -> str:
    task_queue = _get_task_queue()
    task = celery_client.send_task(
        "worker.process_video",
        args=[job_id, video_id, storage_path, source_filename],
        queue=task_queue,
        routing_key=task_queue,
    )
    return task.id


def dispatch_event_model_embedding_build(*, retry_unavailable: bool = False) -> str:
    task_queue = _get_task_queue()
    task = celery_client.send_task(
        "worker.build_event_model_embeddings",
        kwargs={
            "chronos_batch_size": settings.EVENT_EMBEDDING_CHRONOS_BATCH_SIZE,
            "cosmos_batch_size": settings.EVENT_EMBEDDING_COSMOS_BATCH_SIZE,
            "skip_existing": True,
            "retry_unavailable": retry_unavailable,
        },
        queue=task_queue,
        routing_key=task_queue,
    )
    return task.id
