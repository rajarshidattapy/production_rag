"""Static checks for the optional multi-replica Prometheus/Grafana stack."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
OBSERVABILITY = ROOT / "deploy" / "observability"


def test_observability_services_are_optional_and_version_pinned() -> None:
    compose = ROOT / "src" / "deploy" / "docker-compose.yml"
    services = yaml.safe_load(compose.read_text(encoding="utf-8"))["services"]
    prometheus = services["prometheus"]
    grafana = services["grafana"]
    api = services["api"]

    assert prometheus["image"] == "prom/prometheus:v3.16.0"
    assert grafana["image"] == "grafana/grafana:13.3.0"
    assert prometheus["profiles"] == ["observability"]
    assert grafana["profiles"] == ["observability"]
    assert "profiles" not in api
    assert "container_name" not in api
    assert dotenv_values(ROOT / ".env.example")["GRAFANA_ADMIN_PASSWORD"] == ""
    assert api["ports"] == ["${RAG_API_PORT_RANGE:-8000-8009}:8000"]
    assert services["kafka"]["profiles"] == ["kafka"]
    for service in (prometheus, grafana):
        for volume in service["volumes"]:
            source = volume.split(":", 1)[0]
            if source.startswith("."):
                assert (compose.parent / source).resolve().exists()


def test_prometheus_discovers_each_api_replica_with_scrape_credentials() -> None:
    config = yaml.safe_load((OBSERVABILITY / "prometheus.yml").read_text(encoding="utf-8"))
    (scrape,) = config["scrape_configs"]

    assert scrape["job_name"] == "rag-api"
    assert scrape["metrics_path"] == "/metrics"
    assert scrape["dns_sd_configs"] == [
        {"names": ["api"], "type": "A", "port": 8000, "refresh_interval": "15s"}
    ]
    assert scrape["authorization"] == {
        "type": "Bearer",
        "credentials_file": "/tmp/rag-api-token",
    }


def test_grafana_dashboard_aggregates_and_splits_replicas() -> None:
    dashboard_path = OBSERVABILITY / "grafana" / "dashboards" / "rag-overview.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    expressions = {
        target["expr"]
        for panel in dashboard["panels"]
        for target in panel.get("targets", [])
        if "expr" in target
    }

    assert dashboard["uid"] == "rag-api-overview"
    assert any('sum(up{job="rag-api"})' in expression for expression in expressions)
    assert any("sum by (instance)" in expression for expression in expressions)
    assert any("histogram_quantile(0.95" in expression for expression in expressions)


def test_grafana_provisions_prometheus_and_the_dashboard() -> None:
    datasource = (
        OBSERVABILITY / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
    ).read_text(encoding="utf-8")
    provider = (OBSERVABILITY / "grafana" / "provisioning" / "dashboards" / "rag.yml").read_text(
        encoding="utf-8"
    )

    assert "uid: prometheus" in datasource
    assert "url: http://prometheus:9090" in datasource
    assert "path: /var/lib/grafana/dashboards" in provider


def test_grafana_dashboard_shows_failures_after_response_headers() -> None:
    dashboard_path = OBSERVABILITY / "grafana" / "dashboards" / "rag-overview.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))

    (panel,) = (
        panel for panel in dashboard["panels"] if panel["title"] == "Stream failures after HTTP 200"
    )
    (target,) = panel["targets"]
    assert "sum by (path, reason)" in target["expr"]
    assert "rate(rag_http_stream_errors_total" in target["expr"]
    assert target["legendFormat"] == "{{path}} - {{reason}}"
