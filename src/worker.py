"""Broker-backed indexing worker.

Run with ``python -m src.worker``. One process accepts one message at a time;
scale the service deliberately only after measuring write contention in the vector store.
"""

from __future__ import annotations

import logging
import signal
from threading import Event

import pika

from src.api import _run_ingest_job
from src.config import settings
from src.database import PostgresUnavailableError, check_postgres
from src.ingestion.kafka import build_kafka_queue
from src.ingestion.queue import IngestQueueUnavailable, consume_jobs

logger = logging.getLogger(__name__)


def _consume_kafka(shutdown: Event) -> None:
    from confluent_kafka import KafkaException

    def run(job_id: str) -> str:
        try:
            return _run_ingest_job(job_id, shutdown)
        except PostgresUnavailableError:
            logger.exception("Kafka ingest state is unavailable for job %s", job_id)
            shutdown.wait(5)
            return "interrupted"

    while not shutdown.is_set():
        queue = build_kafka_queue(settings, run)
        try:
            check_postgres(settings.postgres_dsn)
            queue.start()
            shutdown.wait()
        except (KafkaException, IngestQueueUnavailable, OSError, PostgresUnavailableError) as exc:
            logger.warning("Could not start Kafka ingest consumer: %s", exc)
            shutdown.wait(5)
        finally:
            queue.close()


def main() -> None:
    if settings.ingest_queue == "celery":
        raise SystemExit("Start Celery with python -m celery -A src.celery_app:celery_app worker.")
    if settings.ingest_queue == "rabbitmq" and not settings.rabbitmq_url:
        raise SystemExit("RAG_RABBITMQ_URL must be set for the indexing worker.")
    if not settings.postgres_dsn:
        raise SystemExit("RAG_POSTGRES_DSN must be set for the indexing worker.")

    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    shutdown = Event()

    def stop(_signum: int, _frame: object) -> None:
        logger.info("Indexing worker shutdown requested")
        shutdown.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    if settings.ingest_queue == "kafka":
        _consume_kafka(shutdown)
        return

    assert settings.rabbitmq_url is not None
    while not shutdown.is_set():
        try:
            check_postgres(settings.postgres_dsn)
            logger.info("Waiting for jobs on RabbitMQ queue %s", settings.ingest_queue_name)
            consume_jobs(
                settings.rabbitmq_url,
                settings.ingest_queue_name,
                _run_ingest_job,
                shutdown,
            )
        except (pika.exceptions.AMQPError, OSError) as exc:
            if shutdown.is_set():
                break
            logger.warning("RabbitMQ connection lost: %s; retrying in 5 seconds", exc)
            shutdown.wait(5)
        except PostgresUnavailableError as exc:
            logger.warning("Indexing database unavailable: %s; retrying in 5 seconds", exc)
            shutdown.wait(5)


if __name__ == "__main__":
    main()
