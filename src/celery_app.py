"""Optional Celery transport for the shared ingestion job store."""

from __future__ import annotations

from celery import Celery

from src.config import settings
from src.ingestion.queue import IngestQueueUnavailable

celery_app = Celery("production_rag", broker=settings.celery_broker_url)
celery_app.conf.update(
    accept_content=["json"],
    task_serializer="json",
    result_serializer="json",
    task_default_queue=settings.celery_task_queue,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_concurrency=1,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "visibility_timeout": settings.celery_visibility_timeout_seconds,
    },
)


@celery_app.task(name="rag.ingest", ignore_result=True)
def run_ingest_job(job_id: str) -> str:
    """Run one serialized indexing job in the worker process."""
    # Import lazily so API-only processes do not initialize the FastAPI application merely
    # by loading Celery configuration.
    from src.api import _run_ingest_job

    return _run_ingest_job(job_id)


def submit_ingest_job(job_id: str) -> None:
    """Publish a job and return only after the broker accepts it."""
    try:
        run_ingest_job.apply_async(args=[job_id], task_id=job_id, retry=False)
    except Exception as exc:
        raise IngestQueueUnavailable("Celery could not confirm job publication.") from exc
