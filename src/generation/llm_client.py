"""Shared LLM provider client (OpenAI / Anthropic) with retry handling.

Centralizes the provider dispatch + retry logic that was previously
duplicated across ``Generator``, ``FaithfulnessScorer``, and
``AnswerRelevanceScorer``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

from src.deploy.secret_files import secret_value
from src.utils.retry import async_retry_with_backoff, retry_with_backoff
from src.utils.usage import request_usage

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _openai_api_key() -> str:
    """Get the key from a secret file, the process environment, or the application's .env."""
    # Settings reads .env itself.  Import lazily to keep this client usable in
    # small scripts that do not otherwise need the application configuration.
    from src.config import settings

    return secret_value("OPENAI_API_KEY", settings.openai_api_key) or ""


def anthropic_client_kwargs() -> dict[str, Any]:
    """The Anthropic key, when one is configured. Otherwise the SDK reads its own variable."""
    from src.config import settings

    key = secret_value("ANTHROPIC_API_KEY", settings.anthropic_api_key)
    return {"api_key": key} if key else {}


def _openrouter_mode() -> str:
    """Read the routing override from the environment or application's .env."""
    if mode := os.getenv("RAG_OPENROUTER_MODE"):
        return mode

    from src.config import settings

    return settings.openrouter_mode


def uses_openrouter(model: str) -> bool:
    """Return whether an OpenAI-compatible model name targets OpenRouter.

    OpenRouter model IDs are provider-qualified (for example,
    ``nvidia/nemotron-3-ultra-550b-a55b:free`` or ``openai/gpt-4o``), while
    native OpenAI model IDs are not.  An OpenRouter key is also unambiguous and
    lets callers use an OpenRouter alias that does not contain a slash.

    ``RAG_OPENROUTER_MODE`` may be set to ``true`` or ``false`` to override
    automatic detection; its default is ``auto``.
    """
    mode = _openrouter_mode().strip().lower()
    if mode in {"true", "1", "yes", "on"}:
        return True
    if mode in {"false", "0", "no", "off"}:
        return False

    api_key = _openai_api_key()
    return api_key.startswith("sk-or-") or "/" in model.strip()


class LLMClient:
    """Thin wrapper around the OpenAI and Anthropic chat/messages APIs.

    Args:
        provider: "openai" or "anthropic".
        model: Model name passed to the provider API.
        timeout: Per-request timeout in seconds.
    """

    def __init__(
        self,
        provider: Literal["openai", "anthropic"] = "openai",
        model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.provider = provider
        self.model = model
        self.timeout = timeout

    def openai_client_kwargs(self) -> dict[str, Any]:
        """Connection options for the OpenAI SDK.

        The application reads ``OPENAI_API_KEY`` in both cases. Only the base
        URL changes for OpenRouter, so users can switch providers by changing
        ``RAG_LLM_MODEL`` without renaming their key variable.
        """
        options: dict[str, Any] = {}
        if api_key := _openai_api_key():
            options["api_key"] = api_key
        # An explicit OPENAI_BASE_URL always wins, so a proxy or local endpoint can
        # never be silently bypassed by the OpenRouter auto-detection.
        if (
            self.provider == "openai"
            and not os.getenv("OPENAI_BASE_URL")
            and uses_openrouter(self.model)
        ):
            options["base_url"] = OPENROUTER_BASE_URL
        return options

    def sdk_client(self, *, use_async: bool, **options: Any) -> Any:
        """Create the provider's SDK client. The SDK is imported only when it's needed."""
        options["timeout"] = self.timeout
        if self.provider == "openai":
            import openai

            openai_class = openai.AsyncOpenAI if use_async else openai.OpenAI
            return openai_class(**options, **self.openai_client_kwargs())
        if self.provider == "anthropic":
            import anthropic

            anthropic_class = anthropic.AsyncAnthropic if use_async else anthropic.Anthropic
            return anthropic_class(**options, **anthropic_client_kwargs())
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def request_kwargs(
        self, prompt: str, system: str | None, temperature: float, max_tokens: int
    ) -> dict[str, Any]:
        """Arguments for the provider's create or stream call."""
        messages = [{"role": "user", "content": prompt}]
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens}
        if self.provider == "openai":
            if system:
                messages.insert(0, {"role": "system", "content": system})
            kwargs["temperature"] = temperature
        elif system:
            kwargs["system"] = system
        return {**kwargs, "messages": messages}

    def _call(self, use_async: bool, *request: Any) -> Callable[[], Any]:
        """The provider call to make, with the SDK's own retries off in favour of ours."""
        client = self.sdk_client(use_async=use_async, max_retries=0)
        api = client.chat.completions if self.provider == "openai" else client.messages
        return partial(api.create, **self.request_kwargs(*request))

    def _read(self, response: Any, started: float) -> str:
        """Record the call's usage for this request and return the response text."""
        openai_style = self.provider == "openai"
        names = (
            ("prompt_tokens", "completion_tokens")
            if openai_style
            else ("input_tokens", "output_tokens")
        )
        usage = getattr(response, "usage", None)
        tracker = request_usage.get()
        if tracker is not None:
            prompt_tokens, completion_tokens = (getattr(usage, name, 0) for name in names)
            tracker.add_call(prompt_tokens, completion_tokens, time.perf_counter() - started)
        if openai_style:
            return response.choices[0].message.content or ""
        return response.content[0].text if response.content else ""

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Return the model's reply to ``prompt`` (an empty string if there is none).

        ``temperature`` applies to OpenAI-compatible models only.
        """
        call = self._call(False, prompt, system, temperature, max_tokens)
        started = time.perf_counter()
        return self._read(retry_with_backoff(call), started)

    async def complete_async(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """``complete`` without blocking the event loop."""
        call = self._call(True, prompt, system, temperature, max_tokens)
        started = time.perf_counter()
        return self._read(await async_retry_with_backoff(call), started)
