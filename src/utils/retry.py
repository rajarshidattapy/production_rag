"""Retry helpers shared across LLM-calling components."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Coroutine
from itertools import count
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Exception types that should never be retried — they indicate programming
# errors or unrecoverable state, not transient infrastructure issues.
_NEVER_RETRY: tuple[type[Exception], ...] = (
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    ImportError,
    FileNotFoundError,
    NotImplementedError,
)

# Rejections that can succeed later: timeout, conflict, and rate limiting.
_RETRYABLE_CLIENT_STATUSES = {408, 409, 429}


def _is_permanent(exc: Exception) -> bool:
    """A programming error, or a 4xx answer from an API (bad request, bad key, unknown model).

    The OpenAI and Anthropic SDK errors carry ``status_code``.
    """
    status = getattr(exc, "status_code", None)
    return isinstance(exc, _NEVER_RETRY) or (
        isinstance(status, int) and 400 <= status < 500 and status not in _RETRYABLE_CLIENT_STATUSES
    )


def _delay_or_raise(exc: Exception, attempt: int, retries: int, base: float) -> float:
    """Seconds to wait before trying again. Raises ``exc`` when that can't help."""
    if _is_permanent(exc):
        raise exc
    if attempt == retries:
        logger.error("Failed after %d retries: %s", retries, exc)
        raise exc
    delay = base * (2**attempt)
    logger.warning(
        "Transient error (attempt %d/%d): %s. Retrying in %.1fs...",
        attempt + 1,
        retries,
        exc,
        delay,
    )
    return delay


def retry_with_backoff(fn: Callable[[], T], retries: int = 3, backoff_in_seconds: float = 1.0) -> T:
    """Execute ``fn``, retrying transient failures up to ``retries`` times.

    Sleeps ``backoff_in_seconds * 2**attempt`` between attempts. Errors that retrying can't
    fix (see ``_is_permanent``) are raised immediately.
    """
    for attempt in count():
        try:
            return fn()
        except Exception as exc:
            time.sleep(_delay_or_raise(exc, attempt, retries, backoff_in_seconds))
    raise AssertionError("unreachable")


async def async_retry_with_backoff(
    fn: Callable[[], Coroutine[Any, Any, T]], retries: int = 3, backoff_in_seconds: float = 1.0
) -> T:
    """``retry_with_backoff`` for coroutines."""
    for attempt in count():
        try:
            return await fn()
        except Exception as exc:
            await asyncio.sleep(_delay_or_raise(exc, attempt, retries, backoff_in_seconds))
    raise AssertionError("unreachable")
