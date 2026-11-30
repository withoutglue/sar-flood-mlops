import urllib.error

import pytest

from sarflood.ingest.http import retrying


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x", code, "error", hdrs=None, fp=None)


class FlakyFetch:
    def __init__(self, *outcomes):
        self._outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def no_sleep(seconds: float) -> None:
    pass


def test_retries_server_errors_until_success():
    fetch = FlakyFetch(http_error(502), http_error(503), b"ok")
    assert retrying(fetch, sleep=no_sleep)("https://x") == b"ok"
    assert fetch.calls == 3


def test_does_not_retry_client_errors():
    fetch = FlakyFetch(http_error(404), b"never")
    with pytest.raises(urllib.error.HTTPError):
        retrying(fetch, sleep=no_sleep)("https://x")
    assert fetch.calls == 1


def test_gives_up_after_the_last_attempt():
    fetch = FlakyFetch(*[http_error(502)] * 3)
    with pytest.raises(urllib.error.HTTPError):
        retrying(fetch, attempts=3, sleep=no_sleep)("https://x")
    assert fetch.calls == 3


def test_backs_off_exponentially():
    waits: list[float] = []
    fetch = FlakyFetch(http_error(502), http_error(502), b"ok")
    retrying(fetch, sleep=waits.append)("https://x")
    assert waits == [1.0, 2.0]
