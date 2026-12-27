from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class MonitoringSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MONITOR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Master switch: when False, nothing in src/monitoring/ is wired in.
    enabled: bool = False
    otel_service_name: str = "rag-pipeline"
    otel_exporter_otlp_endpoint: str = "http://localhost:4318"
    pricing_file: str = "pricing.json"
    otel_export_interval_ms: int = 10000
    otel_export_timeout_ms: int = 5000


class PricingConfig:
    """Model prices from a JSON file, reloaded when the file changes."""

    def __init__(self, pricing_path: str | Path = "pricing.json") -> None:
        self.path = Path(pricing_path)
        if not self.path.exists():
            self.path = Path(__file__).parent.parent / pricing_path
        self._last_loaded = 0.0
        self._data: dict[str, Any] = {}
        self._load_data()

    def _load_data(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
            if mtime > self._last_loaded:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
                self._last_loaded = mtime
        except Exception as e:
            logger.warning("Failed to load pricing config: %s", e)

    def get_cost(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        self._load_data()
        provider_data = self._data.get(provider.lower(), {})
        model_data = provider_data.get(model)

        if not model_data:
            for key, val in provider_data.items():
                # Escape all regex metacharacters in literal segments, then restore * wildcards.
                # This prevents ReDoS if pricing.json contains crafted model-name patterns.
                safe_pattern = ".*".join(re.escape(seg) for seg in key.split("*"))
                if re.match(f"^{safe_pattern}$", model) or key in model:
                    model_data = val
                    break

        model_data = model_data or {}
        input_price = model_data.get("input", 0.0) / 1000
        output_price = model_data.get("output", 0.0) / 1000
        return (prompt_tokens * input_price) + (completion_tokens * output_price)


settings = MonitoringSettings()
