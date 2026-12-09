"""Small helpers shared by the pipeline and the judge: settings, client, retries."""

from __future__ import annotations

import asyncio
import os
import random
import re
import weakref
from typing import Awaitable, Callable, TypeVar

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

load_dotenv()

T = TypeVar("T")

RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)


def env_str(name: str, default: str) -> str:
    """Read an env var. Strips whitespace/newlines (a pasted key with a trailing
    newline breaks the HTTP header) and inline '# comments' from .env files."""
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.split(" #")[0].split("\t#")[0].strip()
    return value or default


def env_float(name: str, default: float) -> float:
    try:
        return float(env_str(name, str(default)))
    except ValueError:
        return default


PIPELINE_MODEL = env_str("PIPELINE_MODEL", "gpt-4o-mini")
JUDGE_MODEL = env_str("JUDGE_MODEL", "gpt-4o")
SEED = 42


class MissingAPIKeyError(RuntimeError):
    pass


def require_api_key() -> str:
    key = env_str("OPENAI_API_KEY", "")
    if not key or key.startswith("your_"):
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not set. Add it to .env (local) or as a GitHub repository secret (CI)."
        )
    if not key.startswith("sk-") or " " in key:
        raise MissingAPIKeyError("OPENAI_API_KEY in .env does not look like an OpenAI key (it should start with 'sk-').")
    return key


# One client PER EVENT LOOP. An AsyncOpenAI client keeps an HTTP connection pool
# bound to the loop that created it; sharing one across asyncio.run() calls
# crashes with "RuntimeError: Event loop is closed" (found in testing, Bug 7).
_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncOpenAI]" = weakref.WeakKeyDictionary()


def get_client() -> AsyncOpenAI:
    key = require_api_key()
    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None:
        # max_retries=0: retries are handled by with_retries() so backoff is visible and testable.
        client = AsyncOpenAI(api_key=key, max_retries=0, timeout=60)
        _clients[loop] = client
    return client


_KEY_PATTERN = re.compile(r"(sk-[A-Za-z0-9_\-*]{4,})")


def redact(text: str) -> str:
    """Remove anything that looks like an API key (even OpenAI's masked 'sk-proj-****abcd'
    form, which still leaks the last 4 characters) before it reaches logs or PR comments."""
    return _KEY_PATTERN.sub("sk-[REDACTED]", text)


async def with_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
) -> T:
    """Retry 429 / timeouts / 5xx with exponential backoff + jitter."""
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except RETRYABLE:
            if attempt == attempts:
                raise
            delay = min(max_delay, base_delay * 2 ** (attempt - 1)) * (0.5 + random.random())
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover
