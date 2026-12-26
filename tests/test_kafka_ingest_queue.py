"""Tests for the Kafka-backed ingest job queue.

The unit tests use fake Kafka clients. ``test_real_broker_round_trip`` runs against a real
broker when RAG_TEST_KAFKA_BOOTSTRAP points to a listener reachable by the test process.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from src import api as api_app
from src.api import _publish_ingest_job
from src.config import Settings
from src.ingestion.jobs import IngestJobStore
from src.ingestion.kafka import KafkaIngestQueue
from src.ingestion.queue import IngestQueueUnavailable


class FakeMessage:
    def __init__(self, value: bytes, offset: int) -> None:
        self._value, self._offset = value, offset

    def topic(self) -> str:
        return "jobs"

    def partition(self) -> int:
        return 0

    def offset(self) -> int:
        return self._offset

    def value(self) -> bytes:
        return self._value

    def error(self) -> None:
        return None


class FakeConsumer:
    """One partition: delivers from the current position unless paused."""

    def __init__(self, values: list[bytes]) -> None:
        self.log = [FakeMessage(v, i) for i, v in enumerate(values)]
        self.position = 0
        self.paused = False
        self.committed: list[int] = []
        self.polls_while_paused = 0
        self.closed = False

    def subscribe(self, _topics: list[str]) -> None:
        pass

    def assignment(self) -> list[str]:
        return ["jobs-0"]

    def pause(self, _partitions: Any) -> None:
        self.paused = True

    def resume(self, _partitions: Any) -> None:
        self.paused = False

    def poll(self, timeout: float) -> FakeMessage | None:
        if self.paused:
            self.polls_while_paused += 1
        if self.paused or self.position >= len(self.log):
            time.sleep(min(timeout, 0.01))
            return None
        msg = self.log[self.position]
        self.position += 1
        return msg

    def seek(self, tp: Any) -> None:
        self.position = tp.offset

    def commit(self, message: FakeMessage, asynchronous: bool) -> None:
        self.committed.append(message.offset() + 1)

    def close(self) -> None:
        self.closed = True


class FakeProducer:
    def __init__(self, error: Any = None, remaining: int = 0, *, defer: bool = False) -> None:
        self.sent: list[tuple[bytes, bytes]] = []
        self._error, self._remaining, self.defer = error, remaining, defer
        self._callbacks: deque[Any] = deque()

    def produce(self, topic: str, key: bytes, value: bytes, on_delivery: Any) -> None:
        self.sent.append((key, value))
        self._callbacks.append(on_delivery)

    def flush(self, _timeout: float) -> int:
        while self._callbacks and not self.defer:
            self._callbacks.popleft()(self._error, None)
        return self._remaining


def _job(i: int) -> bytes:
    return json.dumps({"job_id": f"job-{i}"}).encode()


def _queue(run: Any, consumer: Any = None, producer: Any = None) -> KafkaIngestQueue:
    return KafkaIngestQueue(
        run,
        bootstrap_servers="unused:9092",
        topic="jobs",
        group_id="test",
        timeout_seconds=1.0,
        producer=producer,
        consumer=consumer,
    )


def _wait_for(condition: Any, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_jobs_run_one_at_a_time_in_order_and_are_committed_after() -> None:
    consumer = FakeConsumer([_job(0), _job(1), _job(2)])
    ran: list[str] = []
    active = 0
    overlap = False

    def run(job_id: str) -> str:
        nonlocal active, overlap
        active += 1
        overlap = overlap or active > 1
        time.sleep(0.05)
        ran.append(job_id)
        assert consumer.committed == [i + 1 for i in range(len(ran) - 1)], "committed too early"
        active -= 1
        return "completed"

    queue = _queue(run, consumer=consumer)
    queue.start()
    _wait_for(lambda: len(consumer.committed) == 3)
    queue.close()

    assert ran == ["job-0", "job-1", "job-2"]
    assert not overlap
    assert consumer.committed == [1, 2, 3]
    assert consumer.closed


def test_consumer_keeps_polling_while_a_job_runs() -> None:
    """Polling while paused is what keeps a long job's consumer in the group."""
    consumer = FakeConsumer([_job(0)])
    release = threading.Event()
    queue = _queue(lambda _job: (release.wait(5), "completed")[1], consumer=consumer)
    queue.start()
    _wait_for(lambda: consumer.polls_while_paused >= 3)
    release.set()
    _wait_for(lambda: consumer.committed == [1])
    queue.close()
    assert not consumer.paused


def test_interrupted_job_is_left_on_the_topic() -> None:
    consumer = FakeConsumer([_job(0)])
    queue = _queue(lambda _job: "interrupted", consumer=consumer)
    queue.start()
    _wait_for(lambda: consumer.paused)
    queue.close()
    assert consumer.committed == []


def test_failed_and_cancelled_jobs_are_committed() -> None:
    consumer = FakeConsumer([_job(0), _job(1), _job(2)])
    results = iter(["failed", "cancelled"])

    def run(_job: str) -> str:
        status = next(results, None)
        if status is None:
            raise RuntimeError("boom")
        return status

    queue = _queue(run, consumer=consumer)
    queue.start()
    _wait_for(lambda: len(consumer.committed) == 3)
    queue.close()


def test_unreadable_message_is_skipped() -> None:
    consumer = FakeConsumer([b"not json", _job(1), b'{"job_id": false}', b"null"])
    ran: list[str] = []
    queue = _queue(lambda job_id: (ran.append(job_id), "completed")[1], consumer=consumer)
    queue.start()
    _wait_for(lambda: len(consumer.committed) == 4)
    queue.close()
    assert ran == ["job-1"]


def test_reassigned_partition_does_not_run_the_job_twice() -> None:
    """If the pause is lost to a rebalance, the running job is redelivered: put it back."""
    consumer = FakeConsumer([_job(0), _job(1)])
    started = threading.Event()
    release = threading.Event()
    ran: list[str] = []

    def run(job_id: str) -> str:
        ran.append(job_id)
        started.set()
        release.wait(5)
        return "completed"

    queue = _queue(run, consumer=consumer)
    queue.start()
    assert started.wait(5)
    consumer.position, consumer.paused = 0, False  # what a revoke-and-reassign does
    _wait_for(lambda: consumer.paused)
    assert consumer.position == 0
    release.set()
    _wait_for(lambda: len(consumer.committed) == 2)
    queue.close()
    assert ran == ["job-0", "job-1"]


def test_submit_returns_once_the_broker_has_the_job() -> None:
    producer = FakeProducer()
    _queue(lambda _job: "completed", producer=producer).submit("abc")
    assert producer.sent == [(b"abc", json.dumps({"job_id": "abc"}).encode())]


@pytest.mark.parametrize("producer", [FakeProducer(error="broker down"), FakeProducer(defer=True)])
def test_submit_raises_when_not_delivered(producer: FakeProducer) -> None:
    with pytest.raises(IngestQueueUnavailable):
        _queue(lambda _job: "completed", producer=producer).submit("abc")


def test_submit_ignores_unrelated_messages_still_buffered() -> None:
    queue = _queue(lambda _job: "completed", producer=FakeProducer(remaining=1))
    queue.submit("abc")


def test_producer_initialization_failure_is_unavailable(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(lambda _job: "completed")

    def unavailable() -> None:
        raise RuntimeError("topic lookup failed")

    monkeypatch.setattr(queue, "_get_producer", unavailable)
    monkeypatch.setattr(api_app, "_kafka_producer", queue)
    with pytest.raises(HTTPException) as exc:
        api_app._enqueue_ingest_job(data_dir / "doc.txt")
    assert exc.value.status_code == 503


def test_kafka_client_config_accepts_json_scalars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "RAG_KAFKA_CLIENT_CONFIG",
        '{"socket.timeout.ms":30000,"socket.keepalive.enable":true,"retry.backoff.ms":"150"}',
    )
    settings = Settings()
    queue = KafkaIngestQueue(
        lambda _job: "completed",
        bootstrap_servers="unused:9092",
        topic="jobs",
        group_id="test",
        timeout_seconds=1,
        client_config=settings.kafka_client_config,
    )
    assert queue._producer_config["socket.timeout.ms"] == "30000"
    assert queue._consumer_config["socket.keepalive.enable"] == "true"
    assert queue._admin_config["retry.backoff.ms"] == "150"


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(api_app._settings, "ingest_queue", "kafka")
    monkeypatch.setattr(api_app, "_publish_ingest_job", _publish_ingest_job)
    (tmp_path / "doc.txt").write_text("Kafka keeps waiting jobs on a topic.")
    return tmp_path


def test_cancel_through_another_replica_stops_a_waiting_job(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_app, "_publish_ingest_job", lambda _: None)
    job_id = api_app._enqueue_ingest_job(data_dir / "doc.txt")
    worker_store = IngestJobStore(api_app.get_ingest_job_store().path)
    assert api_app.cancel_ingest_job(job_id).cancel_requested
    monkeypatch.setattr(api_app, "get_ingest_job_store", lambda: worker_store)
    monkeypatch.setattr(
        api_app, "get_pipeline", lambda: pytest.fail("cancelled job should not run")
    )
    assert api_app._run_ingest_job(job_id) == "cancelled"


def test_shutdown_leaves_waiting_job_pending(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_app, "_publish_ingest_job", lambda _: None)
    job_id = api_app._enqueue_ingest_job(data_dir / "doc.txt")
    shutdown = threading.Event()
    shutdown.set()
    assert api_app._run_ingest_job(job_id, shutdown) == "interrupted"
    assert api_app._find_ingest_job(job_id)["status"] == "pending"


@pytest.mark.parametrize("reset", [True, "false"])
def test_kafka_worker_rejects_disallowed_or_malformed_reset(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, reset: Any
) -> None:
    monkeypatch.setattr(api_app._settings, "allow_store_reset", False)
    monkeypatch.setattr(api_app, "get_pipeline", lambda: pytest.fail("job should not run"))
    monkeypatch.setattr(api_app, "_publish_ingest_job", lambda _: None)
    job_id = api_app._enqueue_ingest_job(data_dir / "doc.txt", reset=reset)
    consumer = FakeConsumer([json.dumps({"job_id": job_id, "reset": False}).encode()])
    queue = _queue(api_app._run_ingest_job, consumer=consumer)
    queue.start()
    try:
        _wait_for(lambda: consumer.committed == [1])
        status = api_app._find_ingest_job(job_id)
        assert status["status"] == "failed"
        assert ("RAG_ALLOW_STORE_RESET" if reset is True else "Invalid reset") in status["error"]
    finally:
        queue.close()


def test_missing_source_reports_failure_in_chat(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_app, "_publish_ingest_job", lambda _: None)
    source = data_dir / "doc.txt"
    job_id = api_app._enqueue_ingest_job(source, user_id="u1", chat_id="c1")
    source.unlink()
    notes: list[str] = []

    class ChatStore:
        def add_files(self, user_id: str, chat_id: str, files: list, *, note: str, **_kwargs):
            assert (user_id, chat_id, files) == ("u1", "c1", [])
            notes.append(note)

    monkeypatch.setattr(api_app, "get_chat_store", ChatStore)
    assert api_app._run_ingest_job(job_id) == "failed"
    assert api_app._find_ingest_job(job_id)["status"] == "failed"
    assert notes == ["Indexing stopped with an error after 0 files."]


def test_late_delivery_cannot_run_after_submission_is_rejected(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    producer = FakeProducer(defer=True)
    monkeypatch.setattr(
        api_app, "_kafka_producer", _queue(api_app._run_ingest_job, producer=producer)
    )
    monkeypatch.setattr(api_app, "get_pipeline", lambda: pytest.fail("rejected job should not run"))
    with pytest.raises(HTTPException) as exc:
        api_app._enqueue_ingest_job(data_dir / "doc.txt")
    assert exc.value.status_code == 503
    job_id = json.loads(producer.sent[0][1])["job_id"]
    assert api_app._run_ingest_job(job_id) == "failed"
    assert api_app._find_ingest_job(job_id)["status"] == "failed"


def test_unconfirmed_submission_already_handled_by_worker_returns_job_id(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def already_delivered(job_id: str) -> None:
        (data_dir / "doc.txt").unlink()
        assert api_app._run_ingest_job(job_id) == "failed"
        raise IngestQueueUnavailable("acknowledgement timed out")

    monkeypatch.setattr(api_app, "_publish_ingest_job", already_delivered)
    job_id = api_app._enqueue_ingest_job(data_dir / "doc.txt")
    assert "timed out" not in api_app._find_ingest_job(job_id)["error"]


@pytest.mark.skipif(
    not os.environ.get("RAG_TEST_KAFKA_BOOTSTRAP"), reason="RAG_TEST_KAFKA_BOOTSTRAP not set"
)
def test_real_broker_round_trip() -> None:
    topic = f"rag-test-{uuid.uuid4().hex[:8]}"
    ran: list[str] = []
    done = threading.Event()

    def run(job_id: str) -> str:
        ran.append(job_id)
        if len(ran) == 2:
            done.set()
        return "completed"

    queue = KafkaIngestQueue(
        run,
        bootstrap_servers=os.environ["RAG_TEST_KAFKA_BOOTSTRAP"],
        topic=topic,
        group_id=f"{topic}-group",
        timeout_seconds=10.0,
    )
    queue.submit("first")
    queue.submit("second")
    queue.ping()
    queue.start()
    try:
        assert done.wait(60), f"only ran {ran}"
    finally:
        queue.close()
    assert ran == ["first", "second"]
