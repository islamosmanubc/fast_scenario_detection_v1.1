from worker_app.celery_app import celery_app
from worker_app.config import get_settings


def test_worker_celery_configuration_uses_isolated_queue() -> None:
    settings = get_settings()
    expected_queue = getattr(settings, "CELERY_TASK_QUEUE", "fast_scenario_v1")

    assert celery_app.conf.task_default_queue == expected_queue
    assert celery_app.conf.task_default_routing_key == expected_queue
    assert celery_app.conf.broker_url == settings.CELERY_BROKER_URL
    assert celery_app.conf.result_backend == settings.CELERY_RESULT_BACKEND
