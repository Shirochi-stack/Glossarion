"""Stop while a local proxy is still starting (nothing sent yet) ends the request at once.

Owner report: an Interactive Images job on ``antigravity/`` stayed "stopping" forever
after "Connecting to Antigravity proxy...": ``ensure_proxy_running`` waited on the
launch lock / health checks with no stop check, and graceful stop treated the
request as in flight. These tests block the proxy start (lock held by another
thread, slow health check, slow setup) and check that graceful and force stop both
end the request within ~2 s as a ``cancelled`` error, without launching anything.

    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests/test_proxy_start_stop.py
"""

import os
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import antigravity_proxy  # noqa: E402
import autharena_proxy  # noqa: E402
import glm_proxy  # noqa: E402
import mobile_runtime  # noqa: E402
import unified_api_client  # noqa: E402
from unified_api_client import UnifiedClient, UnifiedClientError  # noqa: E402

STOP_BUDGET = 2.0


@pytest.fixture(autouse=True)
def _clean_stop_state(monkeypatch):
    monkeypatch.setenv("GLOSSARION_HTTP_LOG", "0")
    monkeypatch.setenv("GRACEFUL_STOP", "0")
    monkeypatch.setenv("GRACEFUL_STOP_COMPLETED", "0")
    # setenv, not delenv: delenv of an unset name records nothing, so a value a stop
    # sets during the test would outlive it and cancel later tests' work.
    monkeypatch.setenv("TRANSLATION_CANCELLED", "0")
    antigravity_proxy.reset_cancel()
    yield
    antigravity_proxy.reset_cancel()


def _later(seconds, action):
    timer = threading.Timer(seconds, action)
    timer.daemon = True
    timer.start()
    return timer


class _HeldLock:
    """Hold a module's launch lock from another thread, as a slow launch would."""

    def __init__(self, lock):
        self.lock = lock
        self.release = threading.Event()
        acquired = threading.Event()

        def hold():
            with lock:
                acquired.set()
                self.release.wait(30)

        self.thread = threading.Thread(target=hold, daemon=True)
        self.thread.start()
        assert acquired.wait(5)

    def done(self):
        self.release.set()
        self.thread.join(5)


def _forbid_launch(monkeypatch, module):
    launched = []
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: launched.append(a) or pytest.fail("launched"))
    return launched


# ---------------------------------------------------------------------------
# mobile_runtime.call_unless_stopped
# ---------------------------------------------------------------------------

def test_call_unless_stopped_returns_value_and_reraises_errors():
    assert mobile_runtime.call_unless_stopped(lambda: 7, lambda: False) == 7
    assert mobile_runtime.call_unless_stopped(lambda: 8, None) == 8

    def boom():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        mobile_runtime.call_unless_stopped(boom, lambda: False)


def test_call_unless_stopped_gives_up_waiting_on_stop():
    stop = threading.Event()
    release = threading.Event()
    _later(0.3, stop.set)
    started = time.monotonic()
    with pytest.raises(mobile_runtime.StopRequested):
        mobile_runtime.call_unless_stopped(lambda: release.wait(30), stop.is_set)
    assert time.monotonic() - started < STOP_BUDGET
    release.set()


def test_stop_requested_treats_a_failing_check_as_not_stopped():
    def broken():
        raise RuntimeError("x")

    assert mobile_runtime.stop_requested(broken) is False
    assert mobile_runtime.stop_requested(lambda: 1) is True


# ---------------------------------------------------------------------------
# antigravity_proxy.ensure_proxy_running
# ---------------------------------------------------------------------------

def test_antigravity_start_stops_while_another_thread_holds_the_launch_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_config", lambda: str(tmp_path))
    health_calls = []
    monkeypatch.setattr(antigravity_proxy, "check_proxy_health",
                        lambda: health_calls.append(True) or {"healthy": False, "error": "down"})
    launched = _forbid_launch(monkeypatch, antigravity_proxy)
    held = _HeldLock(antigravity_proxy._proxy_launch_lock)
    stop = threading.Event()
    try:
        _later(0.3, stop.set)
        started = time.monotonic()
        status = antigravity_proxy.ensure_proxy_running(log_fn=lambda _m: None, should_stop=stop.is_set)
        elapsed = time.monotonic() - started
    finally:
        held.done()
    assert elapsed < STOP_BUDGET
    assert status["running"] is False and status["cancelled"] is True
    time.sleep(0.5)  # the abandoned start gives up at the lock: no health check, no launch
    assert health_calls == [] and launched == []


def test_antigravity_start_stops_during_a_slow_health_check(tmp_path, monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_config", lambda: str(tmp_path))
    unblock = threading.Event()
    runtime_calls = []

    def slow_health():
        unblock.wait(10)
        return {"healthy": False, "error": "Connection refused"}

    monkeypatch.setattr(antigravity_proxy, "check_proxy_health", slow_health)
    monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_runtime",
                        lambda *a, **k: runtime_calls.append(True) or str(tmp_path))
    launched = _forbid_launch(monkeypatch, antigravity_proxy)
    stop = threading.Event()
    _later(0.3, stop.set)
    started = time.monotonic()
    status = antigravity_proxy.ensure_proxy_running(log_fn=lambda _m: None, should_stop=stop.is_set)
    assert time.monotonic() - started < STOP_BUDGET
    assert status["cancelled"] is True
    unblock.set()
    time.sleep(0.5)  # nothing was killed, so the abandoned start skips the download and launch
    assert runtime_calls == [] and launched == []
    assert antigravity_proxy._proxy_launch_lock.acquire(timeout=2)
    antigravity_proxy._proxy_launch_lock.release()


def test_antigravity_start_without_should_stop_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_config", lambda: str(tmp_path))
    monkeypatch.setattr(antigravity_proxy, "check_proxy_health", lambda: {"healthy": True, "details": {}})
    monkeypatch.setattr(antigravity_proxy, "_cached_runtime_needs_update", lambda *a, **k: False)
    assert antigravity_proxy.ensure_proxy_running(log_fn=lambda _m: None) == {
        "running": True, "auto_launched": False}


def test_antigravity_request_readiness_reports_a_stopped_start_as_cancelled(monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "ensure_proxy_running",
                        lambda **_k: {"running": False, "cancelled": True, "error": "stopped"})
    with pytest.raises(RuntimeError, match="cancelled by user"):
        antigravity_proxy._ensure_proxy_for_request(should_stop=lambda: True)


def test_antigravity_account_slot_wait_ends_on_graceful_stop(monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "get_stored_account_summary", lambda: {"accounts": []})
    monkeypatch.setattr(antigravity_proxy, "_proxy_account_count", lambda: 0)
    monkeypatch.setattr(antigravity_proxy, "_open_auth_browser_once", lambda *a, **k: None)
    stop = threading.Event()
    _later(0.3, stop.set)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="cancelled by user"):
        antigravity_proxy._ensure_account_slot_available(
            3, "http://localhost:3000", lambda _m: None, poll_interval=2,
            cancel_generation=antigravity_proxy.capture_cancel_generation(), should_stop=stop.is_set)
    assert time.monotonic() - started < STOP_BUDGET


# ---------------------------------------------------------------------------
# UnifiedClient._send_antigravity: graceful and force stop while the proxy starts
# ---------------------------------------------------------------------------

def _antigravity_client(stop_flag):
    client = UnifiedClient.__new__(UnifiedClient)
    client.model = "antigravity/gemini-3.7-flash-medium"
    client.client_type = "antigravity"
    client.current_key_output_token_limit = None
    client._cancelled = False
    client._ignore_graceful_stop = False
    client.request_timeout = 300
    client._get_thread_local_client = lambda: types.SimpleNamespace(
        output_token_limit=None, per_key_max_output_tokens=None)
    client._is_o_series_model = lambda: False
    client._is_stop_requested = lambda: stop_flag.is_set()
    client._get_max_retries = lambda: 1
    client._streaming_enabled = lambda: True
    client._should_show_api_lifecycle_logs = lambda: False
    return client


@pytest.mark.parametrize("mode", ["graceful", "force"])
def test_antigravity_request_stops_while_proxy_start_waits_for_lock(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(unified_api_client, "ANTIGRAVITY_AVAILABLE", True)
    monkeypatch.setattr(unified_api_client, "_antigravity_ensure_running", antigravity_proxy.ensure_proxy_running)
    monkeypatch.setattr(unified_api_client, "_antigravity_cancel_stream", lambda: None)
    sends = []
    monkeypatch.setattr(unified_api_client, "_antigravity_send_stream", lambda **k: sends.append(k))
    monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_config", lambda: str(tmp_path))
    monkeypatch.setattr(antigravity_proxy, "check_proxy_health", lambda: {"healthy": False, "error": "down"})
    launched = _forbid_launch(monkeypatch, antigravity_proxy)

    hard_stop = threading.Event()
    client = _antigravity_client(hard_stop)

    def stop():
        if mode == "graceful":
            os.environ["GRACEFUL_STOP"] = "1"
        else:
            os.environ["TRANSLATION_CANCELLED"] = "1"
            hard_stop.set()

    held = _HeldLock(antigravity_proxy._proxy_launch_lock)
    try:
        _later(0.3, stop)
        started = time.monotonic()
        with pytest.raises(UnifiedClientError) as exc_info:
            client._send_antigravity([{"role": "user", "content": "hi"}], 0.2, 1024, "response.txt")
        elapsed = time.monotonic() - started
    finally:
        held.done()
    assert exc_info.value.error_type == "cancelled"
    assert elapsed < STOP_BUDGET
    assert sends == [] and launched == []


def test_antigravity_request_passes_its_stop_check_to_the_stream(monkeypatch):
    monkeypatch.setattr(unified_api_client, "ANTIGRAVITY_AVAILABLE", True)
    monkeypatch.setattr(unified_api_client, "_antigravity_ensure_running", lambda **_k: {"running": True})
    captured = {}

    def send(**kwargs):
        captured.update(kwargs)
        return {"content": "ok", "finish_reason": "stop", "usage": None}

    monkeypatch.setattr(unified_api_client, "_antigravity_send_stream", send)
    client = _antigravity_client(threading.Event())
    assert client._send_antigravity([], 0.2, 1024, "response.txt").content == "ok"
    assert captured["should_stop"]() is False
    os.environ["GRACEFUL_STOP"] = "1"
    assert captured["should_stop"]() is True


# ---------------------------------------------------------------------------
# AuthZA (glm_proxy) and Arena (autharena_proxy)
# ---------------------------------------------------------------------------

def test_glm_start_stops_while_another_thread_holds_the_launch_lock(monkeypatch):
    monkeypatch.setattr(glm_proxy, "check_proxy_health", lambda _account=None: {"healthy": False, "error": "down"})
    monkeypatch.setattr(glm_proxy, "_external_proxy_url", lambda _account: None)
    launched = _forbid_launch(monkeypatch, glm_proxy)
    held = _HeldLock(glm_proxy._proxy_launch_lock)
    stop = threading.Event()
    try:
        _later(0.3, stop.set)
        started = time.monotonic()
        status = glm_proxy.ensure_proxy_running(log_fn=lambda _m: None, account_id=0, should_stop=stop.is_set)
        elapsed = time.monotonic() - started
    finally:
        held.done()
    assert elapsed < STOP_BUDGET
    assert status["running"] is False and status["cancelled"] is True
    assert launched == []


def test_glm_login_wait_is_ended_by_stop(monkeypatch, tmp_path):
    captured = {}

    def fake_run(command, **kwargs):
        captured.update(kwargs)
        return {"returncode": -1, "output": "", "timed_out": False, "cancelled": True}

    monkeypatch.setattr(glm_proxy, "run_logged_subprocess", fake_run)
    monkeypatch.setattr(glm_proxy, "_external_proxy_url", lambda _account: None)
    monkeypatch.setattr(glm_proxy, "_ensure_runtime_and_dependencies", lambda log_fn=None: (str(tmp_path), ["bun"]))
    monkeypatch.setattr(glm_proxy, "_ensure_account_config", lambda _account: str(tmp_path / "c.json"))
    monkeypatch.setattr(glm_proxy, "_account_dir", lambda _account: str(tmp_path))
    monkeypatch.setattr(glm_proxy, "_runtime_env", lambda _account: {})
    monkeypatch.setattr(glm_proxy, "_runtime_entrypoint", lambda _dir: "main.ts")
    with pytest.raises(mobile_runtime.StopRequested):
        glm_proxy._login(0, log_fn=lambda _m: None, should_stop=lambda: True)
    assert captured["stop_check"]() is True


@pytest.mark.parametrize("mode", ["graceful", "force"])
def test_authza_request_stops_while_proxy_start_waits_for_lock(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("GLM_PROXY_DATA_DIR", str(tmp_path / "glm-proxy"))
    monkeypatch.setattr(glm_proxy, "check_proxy_health", lambda _account=None: {"healthy": False, "error": "down"})
    monkeypatch.setattr(glm_proxy, "_external_proxy_url", lambda _account: None)
    launched = _forbid_launch(monkeypatch, glm_proxy)
    monkeypatch.setattr(unified_api_client, "AUTHZA_AVAILABLE", True)
    monkeypatch.setattr(unified_api_client, "_authza_ensure_running", glm_proxy.ensure_proxy_running)
    monkeypatch.setattr(unified_api_client, "_authza_uses_general_api", lambda: False)
    sends = []
    monkeypatch.setattr(unified_api_client, "_authza_send", lambda **k: sends.append(k))
    client = UnifiedClient(api_key="", model="authza/glm-5.3", output_dir=str(tmp_path))
    hard_stop = threading.Event()
    real_stop_requested = client._is_stop_requested
    monkeypatch.setattr(client, "_is_stop_requested", lambda: hard_stop.is_set() or real_stop_requested())

    def stop():
        if mode == "graceful":
            os.environ["GRACEFUL_STOP"] = "1"
        else:
            os.environ["TRANSLATION_CANCELLED"] = "1"
            hard_stop.set()

    held = _HeldLock(glm_proxy._proxy_launch_lock)
    try:
        _later(0.3, stop)
        started = time.monotonic()
        with pytest.raises(UnifiedClientError) as exc_info:
            client._send_authza([], 0.2, 256, "translation")
        elapsed = time.monotonic() - started
    finally:
        held.done()
        glm_proxy.reset_cancel()
    assert exc_info.value.error_type == "cancelled"
    assert elapsed < STOP_BUDGET
    assert sends == [] and launched == []


@pytest.mark.parametrize("module", [antigravity_proxy, glm_proxy], ids=["antigravity", "authza"])
def test_a_stopped_start_does_not_go_on_when_the_next_run_clears_the_stop(module, tmp_path, monkeypatch):
    """The start waits for the launch lock when Stop comes; the flags are clear again before it gets the lock."""
    monkeypatch.setattr(module, "check_proxy_health", lambda *_a: {"healthy": False, "error": "down"})
    if module is glm_proxy:
        monkeypatch.setattr(glm_proxy, "_external_proxy_url", lambda _account: None)
        monkeypatch.setattr(glm_proxy, "has_credentials", lambda *_a: True)
    else:
        monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_config", lambda: str(tmp_path))
    launched = _forbid_launch(monkeypatch, module)
    before = set(threading.enumerate())
    held = _HeldLock(module._proxy_launch_lock)
    stop = threading.Event()
    try:
        _later(0.3, stop.set)
        status = module.ensure_proxy_running(log_fn=lambda _m: None, should_stop=stop.is_set)
        stop.clear()
    finally:
        held.done()
    assert status["cancelled"] is True
    for thread in set(threading.enumerate()) - before:
        thread.join(5)
        assert not thread.is_alive()
    assert launched == []


def test_arena_stream_stops_while_proxy_start_blocks(monkeypatch):
    unblock = threading.Event()
    monkeypatch.setattr(autharena_proxy, "ensure_proxy_running",
                        lambda **_k: unblock.wait(10) and {"url": "http://localhost:1", "key": "k"})
    posts = []
    monkeypatch.setattr(autharena_proxy.requests, "post", lambda *a, **k: posts.append(a))
    stop = threading.Event()
    _later(0.3, stop.set)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="Arena stream cancelled") as exc_info:
        autharena_proxy.send_message_stream([], "test", log_fn=None, should_stop=stop.is_set)
    assert time.monotonic() - started < STOP_BUDGET
    assert getattr(exc_info.value, "cancelled", False) is True
    assert posts == []
    unblock.set()
