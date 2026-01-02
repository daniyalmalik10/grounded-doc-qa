"""Shared HTTP handling for Gemini: honour the server's retryDelay on 429 instead of failing at once.

The free tier limits requests per minute; Google says how long to wait. Waiting a few seconds is
better than failing over, but a long wait (a used-up daily quota) is returned to the caller.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

log = logging.getLogger(__name__)

MAX_WAIT_S = 60.0


def retry_delay(response: httpx.Response) -> float | None:
    """Seconds Google asks us to wait, from the RetryInfo detail of a 429 body (e.g. ``"12s"``)."""
    try:
        details = response.json()["error"].get("details", [])
    except (ValueError, KeyError, AttributeError):
        return None
    for detail in details:
        delay = detail.get("retryDelay") if isinstance(detail, dict) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


def post_with_retry(
    client: httpx.Client, url: str, body: dict[str, Any], *, retries: int = 2, sleep: Any = time.sleep
) -> httpx.Response:
    response = client.post(url, json=body)
    for _ in range(retries):
        if response.status_code != 429:
            break
        delay = retry_delay(response)
        if delay is None or delay > MAX_WAIT_S:
            break
        log.info("gemini rate limit: waiting %.0f s as asked", delay)
        sleep(delay + 1)
        response = client.post(url, json=body)
    return response
