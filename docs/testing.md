# Testing the observability stack

Install the development requirements and run the configuration tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_observability_stack.py
docker compose config --quiet
docker compose --profile observability config --quiet
```

The tests validate profile placement, pinned monitoring images, replica discovery, the Prometheus credential reference, and the dashboard's stream-failure query.

For a runtime check, start the profile as described in [deployment](deploy.md#optional-grafana-and-prometheus), with `RAG_API_KEY` set. Open `http://localhost:9090/targets` and confirm each replica is up. In Grafana, open the provisioned dashboard and verify the stream-failure panel is present.
