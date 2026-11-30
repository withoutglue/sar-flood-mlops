"""Plain-urllib HTTP fetching with retries on server errors; `Transport` lets tests swap it out."""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

HTTP_TIMEOUT_S = 60
RETRY_ATTEMPTS = 4
FIRST_BACKOFF_S = 1.0


def retrying[T](
    fetch: Callable[[str], T],
    attempts: int = RETRY_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[str], T]:
    """Wrap `fetch` so 5xx responses are retried with exponential backoff (1 s, 2 s, 4 s...)."""

    def fetch_with_retries(url: str) -> T:
        for attempt in range(attempts):
            try:
                return fetch(url)
            except urllib.error.HTTPError as error:
                if not _is_server_error(error) or attempt == attempts - 1:
                    raise
                sleep(FIRST_BACKOFF_S * 2**attempt)
        raise AssertionError("unreachable: the last attempt returns or raises")

    return fetch_with_retries


def _get_bytes_once(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as response:
        return response.read()


def _is_server_error(error: urllib.error.HTTPError) -> bool:
    return error.code >= 500


get_bytes = retrying(_get_bytes_once)


def get_json(url: str) -> dict:
    return json.loads(get_bytes(url))


@dataclass(frozen=True)
class Transport:
    """How bytes and JSON are fetched; tests swap in fakes."""

    fetch_json: Callable[[str], dict] = get_json
    fetch_bytes: Callable[[str], bytes] = get_bytes


HTTP = Transport()
