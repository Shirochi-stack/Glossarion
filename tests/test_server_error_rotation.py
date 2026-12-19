"""Multi-key rotation on server errors (500/502/503/504, e.g. Gemini "model overloaded").

A server error moves the request to another key on the FIRST failure, without a backoff on the
overloaded key and without putting it on the 429 cooldown. Glossarion backs off only once every
usable key failed the request (one backoff per round). 429 handling is unchanged.

Run (repository root)::

    python -m pytest -p no:cacheprovider -W ignore tests/test_server_error_rotation.py
"""
from __future__ import annotations

import json
import threading

import pytest

import multi_api_key_manager as mk
import unified_api_client as api
from unified_api_client import UnifiedClient, UnifiedClientError


def _pool(count):
    pool = mk.APIKeyPool("test")
    pool.load_from_list([{"api_key": f"key-{i}", "model": "gemini-test", "cooldown": 60} for i in range(count)])
    return pool


def _rate_limited(pool, index):
    key = pool.keys[index]
    return pool._rate_limit_cache.is_rate_limited(f"Key#{index + 1} ({key.model})")


def _client(monkeypatch, pool):
    """A real UnifiedClient in multi-key mode whose key switch only records the pool's choice."""
    client = UnifiedClient("test-key", "gemini-test", _skip_cancel_reset=True)
    client._multi_key_mode = True
    client._api_key_pool = pool
    client._force_rotation = False
    client._rotation_frequency = 1
    monkeypatch.setattr(api, "defer_batch_log", lambda *args, **kwargs: None)

    def ensure_thread_client():
        tls = client._get_thread_local_client()
        if getattr(tls, "initialized", False):
            return
        key, index, key_id = pool.get_key_for_thread(force_rotation=True)
        tls.api_key, tls.model, tls.key_index, tls.key_identifier = key.api_key, key.model, index, key_id
        tls.initialized = True
        client.current_key_index = index

    monkeypatch.setattr(client, "_ensure_thread_client", ensure_thread_client)
    return client


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in ("GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED", "TRANSLATION_CANCELLED", "DISABLE_REFUSAL_CHECKS"):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- key pool helper
def test_a_503_rotates_to_another_key_without_a_cooldown(monkeypatch):
    pool = _pool(3)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()
    first = client._thread_key_index()
    tried = set()

    assert client._rotate_key_after_server_error(tried, 503) is True
    second = client._thread_key_index()
    assert second != first and tried == {first}
    failed = pool.keys[first]
    assert failed.is_available() and not failed.is_cooling_down and not _rate_limited(pool, first)
    assert failed.error_count == 1   # counted, not rested


def test_every_key_failed_means_backoff_and_a_new_round(monkeypatch):
    pool = _pool(3)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()
    tried = set()
    seen = [client._thread_key_index()]
    assert client._rotate_key_after_server_error(tried, 503)
    seen.append(client._thread_key_index())
    assert client._rotate_key_after_server_error(tried, 503)
    seen.append(client._thread_key_index())
    assert sorted(seen) == [0, 1, 2]   # each key once
    assert client._rotate_key_after_server_error(tried, 503) is False   # round over: back off
    assert tried == set() and client._thread_key_index() == seen[-1]
    assert client._rotate_key_after_server_error(tried, 503) is True   # next round rotates again


def test_a_key_another_thread_moved_the_index_to_is_skipped(monkeypatch):
    pool = _pool(3)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()           # key 0, round-robin now points at 1
    tried = {1}                               # key 1 already failed this request
    assert client._rotate_key_after_server_error(tried, 503)
    assert client._thread_key_index() == 2


def test_a_429_still_rests_the_key():
    pool = _pool(2)
    pool.mark_key_error(0, 429)
    assert not pool.keys[0].is_available() and _rate_limited(pool, 0)


def test_a_429_rotation_still_puts_the_key_on_cooldown(monkeypatch):
    pool = _pool(2)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()
    first = client._thread_key_index()
    client._handle_rate_limit_for_thread()
    assert client._thread_key_index() != first
    assert pool.keys[first].is_cooling_down and _rate_limited(pool, first)


def test_single_key_or_rested_peers_cannot_rotate(monkeypatch):
    pool = _pool(1)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()
    assert client._server_error_can_rotate() is False
    assert client._rotate_key_after_server_error(set(), 503) is False

    pool = _pool(2)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()
    assert client._server_error_can_rotate() is True
    pool.mark_key_error(1, 429)
    assert client._server_error_can_rotate() is False


# --------------------------------------------------------------------------- the send loop
def _send_client(monkeypatch, pool, outcomes):
    """``outcomes(key_index)`` raises or returns content for each request the loop sends."""
    monkeypatch.setenv("MAX_RETRIES", "7")
    client = _client(monkeypatch, pool)
    for name in ("_save_payload", "_save_failed_request", "_track_stats", "_save_response"):
        monkeypatch.setattr(client, name, lambda *args, **kwargs: None)
    sends, sleeps, backoffs = [], [], []
    monkeypatch.setattr(api.time, "sleep", lambda seconds: sleeps.append(seconds))
    real_backoff = client._compute_backoff

    def backoff(attempt, base, cap):
        backoffs.append(attempt)
        return real_backoff(attempt, base, cap)

    monkeypatch.setattr(client, "_compute_backoff", backoff)

    def get_response(*args, **kwargs):
        index = client._thread_key_index()
        sends.append(index)
        return outcomes(index, len(sends))

    monkeypatch.setattr(client, "_get_response", get_response)
    return client, sends, sleeps, backoffs


def _ok(content="translated"):
    return api.UnifiedResponse(content=content, finish_reason="stop")


def test_send_moves_to_the_next_key_on_the_first_503_without_sleeping(monkeypatch):
    pool = _pool(3)

    def outcomes(index, n):
        if n == 1:
            raise UnifiedClientError("Gemini API error: 503 - The model is overloaded", http_status=503)
        return _ok()

    client, sends, sleeps, backoffs = _send_client(monkeypatch, pool, outcomes)
    content, finish = client._send_internal([{"role": "user", "content": "hi"}], 0.2, 1024, context="translation",
                                            request_id="rot-1")
    assert content == "translated" and finish == "stop"
    assert len(sends) == 2 and sends[0] != sends[1]
    assert backoffs == [] and sum(sleeps) < 1
    assert pool.keys[sends[0]].is_available() and not _rate_limited(pool, sends[0])


def test_send_with_every_key_overloaded_backs_off_once_per_round(monkeypatch):
    pool = _pool(3)

    def outcomes(index, n):
        if n <= 4:
            raise UnifiedClientError("Gemini API error: 503 - The model is overloaded", http_status=503)
        return _ok()

    client, sends, sleeps, backoffs = _send_client(monkeypatch, pool, outcomes)
    content, _finish = client._send_internal([{"role": "user", "content": "hi"}], 0.2, 1024, context="translation",
                                             request_id="rot-2")
    assert content == "translated"
    assert sorted(sends[:3]) == [0, 1, 2]   # round 1: every key once
    assert len(backoffs) == 1               # one backoff after the round
    assert sends[3] == sends[2]             # the retry after the backoff, then rotation again
    assert sends[4] != sends[3]
    assert not any(_rate_limited(pool, i) or pool.keys[i].is_cooling_down for i in range(3))


def test_send_raw_sdk_server_error_also_rotates_first(monkeypatch):
    pool = _pool(2)

    class ServerError(Exception):
        code = 503

    def outcomes(index, n):
        if n == 1:
            raise ServerError("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'The model is overloaded.'}}")
        return _ok()

    client, sends, _sleeps, backoffs = _send_client(monkeypatch, pool, outcomes)
    content, _finish = client._send_internal([{"role": "user", "content": "hi"}], 0.2, 1024, context="translation",
                                             request_id="rot-3")
    assert content == "translated" and sends[0] != sends[1] and backoffs == []


def test_send_still_hands_a_429_up_for_rotation(monkeypatch):
    pool = _pool(2)

    def outcomes(index, n):
        raise UnifiedClientError("429 RESOURCE_EXHAUSTED", error_type="rate_limit", http_status=429)

    client, sends, _sleeps, _backoffs = _send_client(monkeypatch, pool, outcomes)
    with pytest.raises(UnifiedClientError) as caught:
        client._send_internal([{"role": "user", "content": "hi"}], 0.2, 1024, context="translation",
                              request_id="rot-4")
    assert caught.value.error_type == "rate_limit" and len(sends) == 1


# --------------------------------------------------------------------------- raw HTTP retry loop
class FakeResponse:
    def __init__(self, status, text="{}"):
        self.status_code = status
        self.headers = {}
        self.text = text
        self.url = "https://api.example/v1/chat/completions"
        self.closed = False

    def json(self):
        return json.loads(self.text)

    def close(self):
        self.closed = True


def _http(monkeypatch, client, responses):
    client._bind_thread_run_id_for_request = lambda: None
    client._get_send_interval = lambda: 2.0
    client._get_thread_directory = lambda: None
    client._get_active_request_model = lambda: "gemini-test"
    client.request_timeout = 30
    monkeypatch.setattr(api, "_save_outgoing_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(api, "_save_incoming_response", lambda *args, **kwargs: None)
    queue = list(responses)
    sent = []

    def request(*args, **kwargs):
        sent.append(1)
        return queue.pop(0)

    monkeypatch.setattr(api.requests, "request", request)
    slept = []
    monkeypatch.setattr(api.time, "sleep", lambda seconds: slept.append(seconds))
    return sent, slept


def test_http_503_with_another_key_is_handed_up_at_once(monkeypatch):
    pool = _pool(2)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()
    first = FakeResponse(503, '{"error": "overloaded"}')
    sent, slept = _http(monkeypatch, client, [first, FakeResponse(200)])
    with pytest.raises(UnifiedClientError) as caught:
        client._http_request_with_retries("POST", "https://api.example/v1/models", json={}, max_retries=3)
    assert caught.value.http_status == 503 and len(sent) == 1 and slept == [] and first.closed


def test_http_503_on_a_single_key_keeps_its_backoff(monkeypatch):
    pool = _pool(1)
    client = _client(monkeypatch, pool)
    client._ensure_thread_client()
    sent, slept = _http(monkeypatch, client, [FakeResponse(503), FakeResponse(200)])
    resp = client._http_request_with_retries("POST", "https://api.example/v1/models", json={}, max_retries=3)
    assert resp.status_code == 200 and len(sent) == 2 and sum(slept) >= 5
