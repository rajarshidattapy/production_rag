# HTTP ingestion

See the [API reference](README.md#api-reference) for the full route list.

- `POST /ingest/async` returns `202` with a `job_id`. Poll `GET /ingest/jobs/{job_id}` for the outcome. If a source disappears while a job waits, the job fails and any linked chat receives a failure note.
- In Kafka mode, a queue outage or unconfirmed delivery returns `503` when the job is safely rejected. If a worker has already picked up the message or the server cannot safely reject it, the API returns `202` with the job ID so callers can track the outcome.
- `POST /ingest/jobs/{job_id}/cancel` accepts a waiting job on any Kafka replica that shares job status. For a running job, send cancellation to the replica executing it. In local mode, send cancellation to the replica that queued the job.
- `POST /ingest/jobs/{job_id}/retry` creates a new job for a cancelled, failed, or interrupted job.
