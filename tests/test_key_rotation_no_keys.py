"""A request whose key rotation finds no key left ends with the real error, or moves on from an exhausted
Refinement pool to the next eligible keys (it was: "name '_glossary_refinement_overridden' is not defined").

Run (repository root)::

    python -m pytest -p no:cacheprovider -W ignore tests/test_key_rotation_no_keys.py
"""
from __future__ import annotations

import json
import threading

import pytest

import unified_api_client as api
from unified_api_client import UnifiedClient, UnifiedClientError

MESSAGES = [{"role": "user", "content": "hi"}]
REFINEMENT_KEYS = [{"api_key": f"sk-refine-{i}", "model": "gpt-4o-mini", "enabled": True} for i in range(2)]
SWITCHES = ("USE_MULTI_API_KEYS", "USE_GLOSSARY_KEYS", "USE_GLOSSARY_REFINEMENT_KEYS", "USE_VISION_KEYS",
            "USE_QA_SCAN_KEYS", "USE_INPAINTER_KEYS", "USE_ROLLING_SUMMARY_KEYS", "USE_TRUNCATION_RETRY_KEYS",
            "USE_TTS_KEYS", "USE_FALLBACK_KEYS", "GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED", "TRANSLATION_CANCELLED",
            "BATCH_TRANSLATION", "RETRY_TIMEOUT")

#: one error per branch of _send_internal that rotates to another key
FAILURES = {
    "server error": lambda: UnifiedClientError("503 - The model is overloaded", http_status=503),
    "raw server error": lambda: RuntimeError("503 service unavailable"),
    "transient error": lambda: RuntimeError("connection reset by peer"),
    "other error": lambda: RuntimeError("something odd"),
}
NO_KEYS = "Failed to rotate key after rate limit: every key is used up"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in SWITCHES:
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("GLOSSARY_REFINEMENT_API_KEYS", "[]")
    monkeypatch.setenv("MAX_RETRIES", "3")
    monkeypatch.setattr(UnifiedClient, "_glossary_refinement_key_pool", None)
    monkeypatch.setattr(UnifiedClient, "_in_memory_glossary_refinement_keys", None)
    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)
    UnifiedClient._global_cancelled = False


def _client(monkeypatch, tmp_path, respond, rotate_error=NO_KEYS):
    """A real client whose provider call is ``respond(api_key)`` and whose rotation finds no key."""
    client = UnifiedClient("sk-main", "gpt-4o-mini", output_dir=str(tmp_path), _skip_cancel_reset=True)
    for name in ("_save_payload", "_save_failed_request", "_track_stats", "_save_response"):
        monkeypatch.setattr(client, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(client, "_compute_backoff", lambda *args: 0)
    sent = []

    def get_response(*args, **kwargs):
        sent.append(client.api_key)
        return respond(client.api_key)

    def rotate(*args, **kwargs):
        client.rotations = getattr(client, "rotations", 0) + 1
        raise UnifiedClientError(rotate_error, error_type="no_keys")

    monkeypatch.setattr(client, "_get_response", get_response)
    monkeypatch.setattr(client, "_rotate_key_after_server_error", rotate)
    return client, sent


def _in_time(call, seconds=20):
    """``call()`` on its own thread: a deadlock is a failure, not a test run that never ends."""
    box = {}

    def run():
        try:
            box["result"] = call()
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "the request never came back (deadlock)"
    if "error" in box:
        raise box["error"]
    return box["result"]


def _refinement_pool_on(monkeypatch):
    monkeypatch.setenv("USE_GLOSSARY_REFINEMENT_KEYS", "1")
    monkeypatch.setenv("GLOSSARY_REFINEMENT_API_KEYS", json.dumps(REFINEMENT_KEYS))
    UnifiedClient.set_in_memory_glossary_refinement_keys(REFINEMENT_KEYS)


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failed_rotation_backs_off_and_tries_again(monkeypatch, tmp_path, failure):
    calls = []

    def respond(_key):
        calls.append(1)
        if len(calls) == 1:
            raise FAILURES[failure]()
        return api.UnifiedResponse(content="translated", finish_reason="stop")

    client, _sent = _client(monkeypatch, tmp_path, respond)
    client._multi_key_mode = True
    client._skip_next_ensure_thread = True
    content, finish = _in_time(lambda: client._send_internal(MESSAGES, 0.2, 64, context="translation",
                                                             request_id="nk-1"))
    assert (content, finish, len(calls)) == ("translated", "stop", 2)
    assert client.rotations == 1


def test_when_every_try_fails_the_real_error_is_kept(monkeypatch, tmp_path):
    """The failed request that is saved names the server's error, not the key switch."""
    def respond(_key):
        raise FAILURES["server error"]()

    client, sent = _client(monkeypatch, tmp_path, respond)
    client._multi_key_mode = True
    client._skip_next_ensure_thread = True
    saved = []
    monkeypatch.setattr(client, "_save_failed_request", lambda _messages, error, *args, **kwargs: saved.append(str(error)))
    _content, finish = _in_time(lambda: client._send_internal(MESSAGES, 0.2, 64, context="translation",
                                                              request_id="nk-3"))
    assert finish == "error" and len(sent) == 3
    assert saved and "overloaded" in saved[-1]


@pytest.mark.parametrize("failure", FAILURES)
def test_an_exhausted_refinement_pool_falls_back_to_the_main_key(monkeypatch, tmp_path, failure):
    _refinement_pool_on(monkeypatch)

    def respond(key):
        if key.startswith("sk-refine"):
            raise FAILURES[failure]()
        return api.UnifiedResponse(content="refined", finish_reason="stop")

    client, sent = _client(monkeypatch, tmp_path, respond)
    result = _in_time(lambda: client._send_core(MESSAGES, 0.2, 64, context="glossary_refinement"))
    assert result == ("refined", "stop")
    assert sent[0].startswith("sk-refine") and sent[-1] == "sk-main" and len(sent) == 2
    # nothing of the pool is left on the client, and the next request can be sent
    assert client.api_key == "sk-main" and "_api_key_pool" not in client.__dict__
    assert getattr(client, "_active_key_pool_scope", None) is None
    assert _in_time(lambda: client._send_core(MESSAGES, 0.2, 64, context="translation")) == ("refined", "stop")


def test_no_keys_from_the_request_itself_also_leaves_the_refinement_pool(monkeypatch, tmp_path):
    _refinement_pool_on(monkeypatch)

    def respond(key):
        if key.startswith("sk-refine"):
            raise UnifiedClientError("pool exhausted", error_type="no_keys")
        return api.UnifiedResponse(content="refined", finish_reason="stop")

    client, sent = _client(monkeypatch, tmp_path, respond)
    assert _in_time(lambda: client._send_core(MESSAGES, 0.2, 64, context="glossary_refinement")) == ("refined", "stop")
    assert sent[-1] == "sk-main"


def test_a_rate_limited_refinement_pool_falls_back_without_a_deadlock(monkeypatch, tmp_path):
    """The fallback sends the request again: it must not wait for the send lock this request holds."""
    _refinement_pool_on(monkeypatch)

    def respond(key):
        if key.startswith("sk-refine"):
            raise UnifiedClientError("429 RESOURCE_EXHAUSTED", error_type="rate_limit", http_status=429)
        return api.UnifiedResponse(content="refined", finish_reason="stop")

    client, sent = _client(monkeypatch, tmp_path, respond)
    monkeypatch.setattr(client, "_handle_rate_limit_for_thread", lambda *args, **kwargs: None)
    monkeypatch.setattr(client, "_count_available_keys", lambda: 0)
    assert _in_time(lambda: client._send_core(MESSAGES, 0.2, 64, context="glossary_refinement")) == ("refined", "stop")
    assert sent[-1] == "sk-main" and not client._sequential_send_lock.locked()


def test_a_client_bound_to_the_pool_for_a_batch_backs_off(monkeypatch, tmp_path):
    """No request-level fallback there: the request keeps its own error and its retries."""
    calls = []

    def respond(_key):
        calls.append(1)
        if len(calls) == 1:
            raise FAILURES["server error"]()
        return api.UnifiedResponse(content="refined", finish_reason="stop")

    client, _sent = _client(monkeypatch, tmp_path, respond)
    client._multi_key_mode = True
    client._skip_next_ensure_thread = True
    client._active_key_pool_scope = "GlossaryRefinementKey"
    result = _in_time(lambda: client._send_internal(MESSAGES, 0.2, 64, context="glossary_refinement",
                                                    request_id="nk-2"))
    assert result == ("refined", "stop") and len(calls) == 2
    assert client.rotations == 1
