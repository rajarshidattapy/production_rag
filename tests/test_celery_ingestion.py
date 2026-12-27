"""Opt-in Celery delivery through the durable ingestion job store."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from src import api, celery_app
from src.config import Settings, settings
from src.ingestion.queue import IngestQueueUnavailable

_publish = api._publish_ingest_job


@pytest.fixture
def celery_mode(monkeypatch):
    api.reset_pipeline()
    monkeypatch.setattr(settings, "ingest_queue", "celery")
    monkeypatch.setattr(api, "_publish_ingest_job", _publish)
    yield
    api.reset_pipeline()


def test_rabbitmq_remains_default(monkeypatch):
    monkeypatch.delenv("RAG_INGEST_QUEUE", raising=False)
    assert Settings(_env_file=None).ingest_queue == "rabbitmq"


def test_celery_sends_only_the_persisted_job_id(celery_mode, tmp_path: Path, monkeypatch):
    submit = MagicMock()
    monkeypatch.setattr(celery_app.run_ingest_job, "apply_async", submit)
    job_id = api._enqueue_ingest_job(tmp_path, user_id="owner")
    submit.assert_called_once_with(args=[job_id], task_id=job_id, retry=False)
    assert api._find_ingest_job(job_id)["user_id"] == "owner"


@pytest.mark.parametrize("worker_finished_before_error", [True, False])
def test_unconfirmed_publication_preserves_accepted_delivery(
    celery_mode, tmp_path: Path, monkeypatch, worker_finished_before_error
):
    source = tmp_path / "sample.txt"
    source.write_text("Vector retrieval finds relevant documents from a shared index.")
    deliveries = []

    def accepted(job_id):
        deliveries.append(job_id)
        if worker_finished_before_error:
            assert celery_app.run_ingest_job.run(job_id) == "completed"
        raise IngestQueueUnavailable("Publication was not confirmed.")

    monkeypatch.setattr(celery_app, "submit_ingest_job", accepted)
    with pytest.raises(HTTPException) as exc:
        api._enqueue_ingest_job(source)
    assert exc.value.status_code == 503

    (job_id,) = deliveries
    if not worker_finished_before_error:
        job = api._find_ingest_job(job_id)
        assert api._ingest_job_view(job_id, job).status == "failed"
        retry = MagicMock()
        monkeypatch.setattr(celery_app, "submit_ingest_job", retry)
        assert api.retry_ingest_job(job_id, rag_session=None).job_id == job_id
        retry.assert_called_once_with(job_id)

    assert celery_app.run_ingest_job.run(job_id) == "completed"
    pipeline = api.get_pipeline()
    chunks = pipeline.stats()["chunks_in_store"]
    assert chunks > 0
    assert celery_app.run_ingest_job.run(job_id) == "completed"
    assert pipeline.stats()["chunks_in_store"] == chunks


def test_worker_skips_real_terminal_failures(celery_mode, monkeypatch):
    api._record_ingest_job("terminal", status="failed")
    pipeline = MagicMock()
    monkeypatch.setattr(api, "get_pipeline", pipeline)
    assert celery_app.run_ingest_job.run("terminal") == "failed"
    pipeline.assert_not_called()
