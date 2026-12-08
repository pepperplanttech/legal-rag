import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fetch_data
from fetch_data import retry_after_seconds


class FakeResponse:
    def __init__(self, status, headers=None, body=None):
        self.status_code, self.headers, self._body = status, headers or {}, body or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._body


@pytest.fixture
def fake_http(monkeypatch):
    """Replaces the network and the clock: returns queued responses and records every sleep."""
    state = {"responses": [], "sleeps": [], "now": 1000.0}

    def sleep(s):
        state["sleeps"].append(s)
        state["now"] += s

    monkeypatch.setattr(fetch_data.requests, "get", lambda *a, **k: state["responses"].pop(0))
    monkeypatch.setattr(fetch_data.time, "sleep", sleep)
    monkeypatch.setattr(fetch_data.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(fetch_data.config, "COURTLISTENER_MIN_INTERVAL", 12.0)
    monkeypatch.setattr(fetch_data, "_last_request", 0.0)
    return state


def test_retry_after_seconds():
    assert retry_after_seconds("39", default=15) == 39
    assert retry_after_seconds(None, default=15) == 15
    assert retry_after_seconds("Wed, 21 Oct 2026 07:28:00 GMT", default=15) == 15
    assert retry_after_seconds("-5", default=15) == 0


def test_requests_are_spaced_by_min_interval(fake_http):
    fake_http["responses"] = [FakeResponse(200, body={"n": 1}), FakeResponse(200, body={"n": 2})]
    assert fetch_data.get("u1") == {"n": 1}
    fake_http["now"] += 2  # caller does 2s of work between requests
    assert fetch_data.get("u2") == {"n": 2}
    assert fake_http["sleeps"][-1] == pytest.approx(10)  # 12s interval minus the 2s already elapsed


def test_429_waits_for_retry_after_then_succeeds(fake_http):
    fake_http["responses"] = [FakeResponse(429, {"Retry-After": "39"}), FakeResponse(200, body={"ok": True})]
    assert fetch_data.get("u") == {"ok": True}
    assert 40 in fake_http["sleeps"]  # Retry-After plus 1s of margin


def test_gives_up_after_retries(fake_http):
    fake_http["responses"] = [FakeResponse(429, {"Retry-After": "1"}) for _ in range(4)]
    with pytest.raises(RuntimeError, match="gave up"):
        fetch_data.get("u")
