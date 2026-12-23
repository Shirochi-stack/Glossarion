"""A run whose browser sign-in expired: Stop ends the wait, one sign-in serves the whole run.

The owner's report: five batch workers on an expired ChatGPT session logged "API call in progress" and
nothing else, and a force stop only ended the run when the 300 s sign-in wait ran out. Everything here
uses temporary token stores, a refused mock refresh and a stubbed browser: no real login server is
contacted and no browser opens.
"""
import base64
import contextlib
import json
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

for _path in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import authcd_auth  # noqa: E402
import authchatgpt_auth  # noqa: E402
import authds_auth  # noqa: E402
import authgem_auth  # noqa: E402
import authgpt_auth  # noqa: E402
import authgrok_auth  # noqa: E402
import authnan_auth  # noqa: E402
import glm_proxy  # noqa: E402
import oauth_session  # noqa: E402
import stop_control  # noqa: E402
import unified_api_client as uac  # noqa: E402

WORKERS = 5
#: Seconds the sign-in waits in these tests when nothing stops it (300 s in the app).
SIGN_IN_WAIT = 20.0
MESSAGES = [{"role": "user", "content": "Translate."}]


class Refused(Exception):
    pass


class BrokenResponse:
    """The token endpoint's answer to a refresh token that expired."""

    status_code = 400
    is_redirect = is_permanent_redirect = False
    text = "invalid_grant"
    headers = {}

    def raise_for_status(self):
        raise Refused("400 invalid_grant")

    def json(self):
        return {"error": "invalid_grant"}

    def close(self):
        pass


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def port_is_free(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_for(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


class Log(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())

    def having(self, text):
        return [line for line in self.lines if text in line]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("GLOSSARION_TOKEN_KEY_B64", base64.b64encode(b"k" * 32).decode())
    monkeypatch.setenv("GLOSSARION_HTTP_LOG", "0")
    monkeypatch.setenv("GLOSSARION_RUN_ID", os.urandom(5).hex())
    for name in ("SPACE_ID", "HF_SPACES", "DOCKER_CONTAINER", "KUBERNETES_SERVICE_HOST", "MULTI_API_KEYS",
                 "USE_MULTI_API_KEYS", "TRANSLATION_CANCELLED", "GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED",
                 "GLOSSARY_STOP_FILE", "GLOSSARION_OAUTH_RETURN_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    monkeypatch.setenv("SEND_INTERVAL_SECONDS", "0.2")
    monkeypatch.setenv("MAX_RETRIES", "3")
    monkeypatch.chdir(tmp_path)
    # No test may reach the desktop's browser, whichever opener a route uses
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: pytest.fail("a real browser would open"))
    monkeypatch.setattr(oauth_session, "open_private_window", lambda url, *a, **k: pytest.fail("a real browser would open"))
    monkeypatch.setattr(authnan_auth, "_fresh_browser_binary", lambda *a, **k: pytest.fail("a real browser would open"))
    monkeypatch.setattr(uac, "_payloads_dir", lambda *a, **k: str(tmp_path / "Payloads"))
    outside = []
    connect = socket.socket.connect

    def loopback_only(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            outside.append(address)
            raise OSError(f"no network in this test: {address}")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    uac.set_stop_flag(False)
    yield
    # stop_control writes these straight to os.environ
    uac.set_stop_flag(True)
    os.environ["TRANSLATION_CANCELLED"] = "1"
    time.sleep(0.3)
    for name in ("TRANSLATION_CANCELLED", "GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED", "WAIT_FOR_CHUNKS",
                 "GRACEFUL_STOP_API_ACTIVE"):
        os.environ.pop(name, None)
    for module in (authgpt_auth, authgem_auth, authcd_auth, authgrok_auth, authnan_auth):
        module._cancel_event.clear()
    uac.set_stop_flag(False)
    assert not outside, f"contacted {outside}"


@pytest.fixture
def log():
    handler = Log()
    logger = logging.getLogger(uac.__name__)
    level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(level)


class Expired:
    """An authgpt/ account whose session expired: a refused refresh, and a browser that only counts."""

    def __init__(self, monkeypatch, tmp_path):
        self.port = free_port()
        self.opened = []
        self.refreshes = []
        self.sent = []
        monkeypatch.setattr(authgpt_auth, "CALLBACK_PORT", self.port)
        monkeypatch.setattr(authgpt_auth, "CALLBACK_HOST", "127.0.0.1")
        monkeypatch.setattr(authgpt_auth.webbrowser, "open", lambda url, *a, **k: self.opened.append(url) or True)
        monkeypatch.setattr(authgpt_auth.requests, "post", self.post)
        flow = authgpt_auth.run_oauth_flow
        monkeypatch.setattr(authgpt_auth, "run_oauth_flow", lambda *a, **k: flow(timeout=SIGN_IN_WAIT))
        self.store = self.make_store(tmp_path / "authgpt.json")
        monkeypatch.setattr(uac, "_authgpt_get_store", lambda: self.store)
        monkeypatch.setattr(uac, "_authgpt_get_store_by_id", lambda _id: self.store)
        monkeypatch.setattr(uac, "_authgpt_send", self.send)

    @staticmethod
    def make_store(path, **tokens):
        store = authgpt_auth.AuthGPTTokenStore(token_file=str(path))
        store._tokens = {"access_token": "expired", "refresh_token": "refused", "expires_at": 1.0, **tokens}
        return store

    def post(self, url, **kwargs):
        self.refreshes.append(kwargs.get("data"))
        return BrokenResponse()

    def send(self, **kwargs):
        self.sent.append(kwargs["access_token"])
        return {"content": "Translated.", "finish_reason": "stop", "usage": None}


@pytest.fixture
def expired(monkeypatch, tmp_path):
    return Expired(monkeypatch, tmp_path)


def start_workers(client, count=WORKERS):
    """*count* batch workers of one shared client, like the GTool pool; ``errors`` fills as they end."""
    errors = []

    def work():
        try:
            errors.append(client.send(messages=MESSAGES, temperature=0.3, max_tokens=100))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, name=f"worker-{n}", daemon=True) for n in range(count)]
    for thread in threads:
        thread.start()
    return threads, errors


def seconds_until_ended(threads, limit=SIGN_IN_WAIT + 10):
    started = time.monotonic()
    for thread in threads:
        thread.join(max(0.0, limit - (time.monotonic() - started)))
    assert not any(thread.is_alive() for thread in threads), "a worker is still waiting"
    return time.monotonic() - started


def new_client(tmp_path, model="authgpt/gpt-5.2"):
    return uac.UnifiedClient(api_key="", model=model, output_dir=str(tmp_path))


def test_force_stop_ends_the_sign_in_wait_of_every_worker(expired, log, tmp_path):
    threads, errors = start_workers(new_client(tmp_path))
    assert wait_for(lambda: expired.opened)
    time.sleep(0.5)
    stop_control.apply_force_stop_flags()
    uac.hard_cancel_all()
    elapsed = seconds_until_ended(threads)
    print(f"force stop: workers ended after {elapsed:.2f} s, browser opened {len(expired.opened)} time(s)")
    assert elapsed < 2.0
    assert len(expired.opened) == 1
    assert port_is_free(expired.port)
    assert [getattr(e, "error_type", e) for e in errors] == ["cancelled"] * WORKERS
    assert not expired.sent


# ------------------------------------------------------------------ one sign-in, every worker


def force_stop():
    stop_control.apply_force_stop_flags()
    uac.hard_cancel_all()


def graceful_stop():
    os.environ["GRACEFUL_STOP"] = "1"


def error_types(errors):
    return [getattr(e, "error_type", e) for e in errors]


def test_graceful_stop_ends_a_sign_in_wait_too(expired, log, tmp_path):
    """No API call is in flight then, so there is nothing to let finish."""
    threads, errors = start_workers(new_client(tmp_path))
    assert wait_for(lambda: expired.opened)
    graceful_stop()
    assert seconds_until_ended(threads) < 2.0
    assert port_is_free(expired.port)
    assert error_types(errors) == ["cancelled"] * WORKERS and len(expired.opened) == 1


def test_the_log_announces_the_wait_and_no_api_call(expired, log, tmp_path):
    threads, _errors = start_workers(new_client(tmp_path))
    assert wait_for(lambda: expired.opened)
    time.sleep(1.5)
    lines = log.having("sign-in needed")
    assert len(lines) == 1, lines
    for part in ("AuthGPT", "expired", "browser window", "5 minutes", "Stop"):
        assert part in lines[0]
    assert not log.having("API call in progress") and not log.having("Sending API call now")
    force_stop()
    seconds_until_ended(threads)
    assert len(log.having("sign-in cancelled")) == 1


def test_a_hanging_token_refresh_does_not_outlast_a_stop(expired, tmp_path, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(authgpt_auth.requests, "post", lambda *a, **k: release.wait(20) and BrokenResponse())
    threads, errors = start_workers(new_client(tmp_path))
    time.sleep(1.0)
    force_stop()
    try:
        assert seconds_until_ended(threads) < 2.0
    finally:
        release.set()
    assert error_types(errors) == ["cancelled"] * WORKERS and not expired.opened


def test_a_failed_sign_in_answers_every_worker_at_once(expired, log, tmp_path, monkeypatch):
    monkeypatch.setattr(authgpt_auth, "run_oauth_flow", lambda flow=authgpt_auth.run_oauth_flow: flow())
    monkeypatch.setitem(globals(), "SIGN_IN_WAIT", 2.0)
    client = new_client(tmp_path)
    threads, errors = start_workers(client)
    assert seconds_until_ended(threads) < 6.0  # one wait, not one per worker or retry
    assert len(expired.opened) == 1 and port_is_free(expired.port)
    assert error_types(errors) == ["auth_error"] * WORKERS
    assert len({str(e) for e in errors}) == 1 and "timed out" in str(errors[0])
    assert len(log.having("sign-in failed")) == 1 and not log.having("UnifiedClient error")

    # a later request of the same run fails at once; the next run may ask again
    threads, errors = start_workers(client, count=1)
    assert seconds_until_ended(threads) < 1.0 and error_types(errors) == ["auth_error"]
    monkeypatch.setenv("GLOSSARION_RUN_ID", "the-next-run")
    threads, _errors = start_workers(client, count=1)
    assert wait_for(lambda: len(expired.opened) == 2)
    force_stop()
    seconds_until_ended(threads)


def test_one_successful_sign_in_serves_every_worker(expired, log, tmp_path, monkeypatch):
    signed_in = threading.Event()
    logins = []

    def login():
        logins.append(1)
        assert signed_in.wait(10)
        return {"access_token": "fresh", "refresh_token": "r", "expires_at": time.time() + 3600}

    monkeypatch.setattr(authgpt_auth, "run_oauth_flow", login)
    threads, errors = start_workers(new_client(tmp_path))
    assert wait_for(lambda: logins)
    signed_in.set()
    seconds_until_ended(threads)
    assert len(logins) == 1 and expired.sent == ["fresh"] * WORKERS
    assert [e[0] for e in errors] == ["Translated."] * WORKERS
    assert log.having("signed in, the run continues") and log.having("API call in progress")


def test_a_stopped_run_does_not_open_the_browser_and_the_next_one_can(expired, tmp_path):
    client = new_client(tmp_path)
    force_stop()
    threads, errors = start_workers(client)
    assert seconds_until_ended(threads) < 2.0
    assert not expired.opened and set(error_types(errors)) == {"cancelled"}
    os.environ.pop("TRANSLATION_CANCELLED", None)
    uac.set_stop_flag(False)
    threads, _errors = start_workers(new_client(tmp_path), count=1)
    assert wait_for(lambda: expired.opened)
    force_stop()
    assert seconds_until_ended(threads) < 2.0


def test_a_refused_session_signs_in_once_for_all(expired, tmp_path, monkeypatch):
    """The server answers 401 although the saved token still looks valid."""
    expired.store._tokens = {"access_token": "revoked", "refresh_token": "refused", "expires_at": time.time() + 3600}
    logins = []

    def login():
        logins.append(1)
        time.sleep(0.5)
        return {"access_token": "fresh", "refresh_token": "r", "expires_at": time.time() + 3600}

    def send(**kwargs):
        if kwargs["access_token"] == "revoked":
            raise RuntimeError("AuthGPT API error 401: unauthorized")
        return expired.send(**kwargs)

    monkeypatch.setattr(authgpt_auth, "run_oauth_flow", login)
    monkeypatch.setattr(uac, "_authgpt_send", send)
    threads, errors = start_workers(new_client(tmp_path))
    seconds_until_ended(threads)
    assert len(logins) == 1 and [e[0] for e in errors] == ["Translated."] * WORKERS


def test_a_login_button_is_not_cancelled_by_an_earlier_stop(expired, monkeypatch):
    os.environ["TRANSLATION_CANCELLED"] = "1"
    results = []
    thread = threading.Thread(target=lambda: results.append(authgpt_auth.run_oauth_flow()), daemon=True)
    monkeypatch.setattr(authgpt_auth, "exchange_code_for_tokens", lambda *a, **k: {"access_token": "fresh"})
    thread.start()
    assert wait_for(lambda: expired.opened)
    time.sleep(0.5)
    assert thread.is_alive() and not port_is_free(expired.port)
    query = parse_qs(urlparse(expired.opened[0]).query)
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    opener.open(query["redirect_uri"][0] + "?code=c&state=" + query["state"][0], timeout=5).read()
    thread.join(5)
    assert results and results[0]["access_token"] == "fresh"


def test_a_login_saved_by_the_app_ends_the_wait(expired, log, tmp_path):
    """The browser tab was closed and the account signed in with the app's own login button."""
    threads, errors = start_workers(new_client(tmp_path))
    assert wait_for(lambda: expired.opened)
    expired.store.save_tokens({"access_token": "button", "refresh_token": "r", "expires_at": time.time() + 3600})
    assert wait_for(lambda: log.having("signed in, the run continues"), 3)
    assert port_is_free(expired.port)
    seconds_until_ended(threads)
    assert expired.sent == ["button"] * WORKERS and [e[0] for e in errors] == ["Translated."] * WORKERS


@pytest.mark.parametrize("stop", ["TRANSLATION_CANCELLED", "GRACEFUL_STOP"])
def test_polling_the_models_after_a_stopped_run_still_renews_the_token(expired, monkeypatch, stop):
    """The flags of a stopped run stay set until the next one starts."""
    fresh = {"access_token": "fresh", "refresh_token": "r", "expires_at": time.time() + 3600}
    monkeypatch.setattr(authgpt_auth, "refresh_access_token", lambda *a, **k: fresh)
    os.environ[stop] = "1"
    assert expired.store.get_valid_access_token(auto_login=False) == "fresh"


def test_a_pasted_nanogpt_redirect_is_not_cancelled_by_an_earlier_stop(tmp_path, monkeypatch):
    store = authnan_auth.AuthNanTokenStore(token_file=str(tmp_path / "nan.json"))
    force_stop()
    session = authnan_auth.begin_oauth(store=store)
    pending = session.pending_state()
    session.close()
    monkeypatch.setattr(authnan_auth, "exchange_code_for_tokens", lambda *a, **k: {"access_token": "key"})
    tokens = authnan_auth.complete_from_redirect(pending, f"code=c&state={pending['state']}", store)
    assert tokens["access_token"] == "key"


def test_a_sign_in_sees_the_stop_before_its_waiting_requests_left():
    """It may get the proxy's launch lock at the moment of the Stop: it must not go on to open a browser."""
    shared, stop, seen = oauth_session.SharedSignIn("Test"), threading.Event(), []

    def work():
        seen.append(oauth_session.sign_in_stopped())
        stop.set()
        seen.append(oauth_session.sign_in_stopped())
        return True

    with oauth_session.sign_in_scope(stop.is_set, lambda line: None):
        try:
            shared.sign_in(work)
        except oauth_session.SignInCancelled:
            pass
    assert seen == [False, True]


# ------------------------------------------------------------------ key pools


@pytest.fixture
def pool_client(expired, monkeypatch, tmp_path):
    """A client whose pool holds two authgpt/ entries, #1 expired and #2 ``second``."""
    second = expired.make_store(tmp_path / "second.json", access_token="second", expires_at=time.time() + 3600)
    monkeypatch.setattr(uac, "_authgpt_get_store_by_id", lambda number: second if number == 2 else expired.store)
    monkeypatch.setenv("SEND_INTERVAL_SECONDS", "0")

    def build(*models):
        keys = [{"api_key": "", "model": model, "enabled": True, "cooldown": 60} for model in models]
        monkeypatch.setenv("USE_MULTI_API_KEYS", "1")
        monkeypatch.setenv("USE_MULTI_KEYS", "1")
        monkeypatch.setenv("MULTI_API_KEYS", json.dumps(keys))
        uac.UnifiedClient.set_in_memory_multi_keys(keys, force_rotation=True, rotation_frequency=1)
        client = new_client(tmp_path)
        assert client._multi_key_mode and len(client._api_key_pool.keys) == len(models)
        return client

    yield build, second
    # also drops the class-level pool, which an empty key list would leave for the next test file
    uac.UnifiedClient.clear_in_memory_multi_keys()
    assert uac.UnifiedClient._api_key_pool is None


def test_an_expired_pool_entry_does_not_block_the_others(expired, pool_client, log, tmp_path):
    build, _second = pool_client
    client = build("authgpt1/gpt-5.2", "authgpt2/gpt-5.2")
    assert client.check_sign_in()
    threads, errors = start_workers(client)
    seconds_until_ended(threads)
    assert [e[0] for e in errors if isinstance(e, tuple)] == ["Translated."] * WORKERS, errors
    assert set(expired.sent) == {"second"} and not expired.opened


def test_a_pool_without_a_working_entry_asks_once_for_its_first_account(expired, pool_client, log, tmp_path):
    build, second = pool_client
    second._tokens = {"access_token": "old", "refresh_token": "refused", "expires_at": 1.0}
    threads, errors = start_workers(build("authgpt1/gpt-5.2", "authgpt2/gpt-5.2"))
    assert wait_for(lambda: expired.opened)
    time.sleep(1.0)
    force_stop()
    assert seconds_until_ended(threads) < 2.0
    assert len(expired.opened) == 1 and set(error_types(errors)) == {"cancelled"}


# ------------------------------------------------------------------ the other routes


def _expired_store(module, name, tmp_path):
    store = getattr(module, name)(token_file=str(tmp_path / "store.json"))
    store._tokens = {"access_token": "expired", "refresh_token": "refused", "expires_at": 1.0}
    return store


@pytest.mark.parametrize("model, module, store_class", [
    ("authgem-vertex/gemini-2.5-pro", authgem_auth, "AuthGemTokenStore"),
    ("authcd/claude-sonnet-4-6", authcd_auth, "AuthCDTokenStore"),
    ("authgrok/grok-4.5", authgrok_auth, "AuthGrokTokenStore"),
    ("authnan/openai/gpt-test", authnan_auth, "AuthNanTokenStore"),
])
def test_a_stop_ends_the_sign_in_wait_of_every_route(model, module, store_class, log, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append(url) or True)
    monkeypatch.setattr(oauth_session, "open_private_window", lambda url, *a, **k: opened.append(url) or True)
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: BrokenResponse())
    store = _expired_store(module, store_class, tmp_path)
    route = model.split("/")[0]
    if route == "authgem-vertex":
        monkeypatch.setattr(uac, "_authgem_get_store", lambda: store)
    elif route == "authcd":
        monkeypatch.setattr(uac, "_authcd_get_store", lambda: store)
    elif route == "authgrok":
        monkeypatch.setattr(uac, "_authgrok_get_store", lambda: store)
        monkeypatch.setattr(authgrok_auth, "load_grok_cli_credentials", lambda *a, **k: None)
        monkeypatch.setattr(authgrok_auth, "_load_oidc_discovery", lambda *a, **k: {"jwks_uri": "J"})
        monkeypatch.setattr(authgrok_auth, "_warm_jwks_cache", lambda *a, **k: None)
        monkeypatch.setattr(authgrok_auth, "request_device_code", lambda *a, **k: {
            "device_code": "d", "user_code": "ABCD-EFGH", "interval": 5, "expires_in": 600,
            "verification_uri": "https://accounts.x.ai/oauth2/device",
            "verification_uri_complete": "https://accounts.x.ai/oauth2/device?user_code=ABCD-EFGH"})
        for name in ("AUTHGROK_ACCESS_TOKEN", "AUTHGROK_REFRESH_TOKEN"):
            monkeypatch.delenv(name, raising=False)
    else:
        store._tokens = None
        monkeypatch.setattr(authnan_auth, "get_store", lambda number=0: store)
    before = {thread.ident for thread in threading.enumerate()}
    threads, errors = start_workers(new_client(tmp_path, model))
    assert wait_for(lambda: opened), (log.lines, errors)
    time.sleep(0.5)
    force_stop()
    elapsed = seconds_until_ended(threads)
    print(f"{route}: ended after {elapsed:.2f} s")
    assert elapsed < 2.0
    assert len(opened) == 1 and error_types(errors) == ["cancelled"] * WORKERS
    assert len(log.having("sign-in needed")) == 1 and not log.having("API call in progress")
    assert wait_for(lambda: not [t for t in threading.enumerate() if t.ident not in before and "sign-in" in t.name], 2)


def test_authza_shares_one_login_and_stops_with_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOSSARION_RUN_ID", "za-run")
    monkeypatch.setattr(glm_proxy, "_shared_logins", {})
    monkeypatch.setattr(glm_proxy, "check_proxy_health", lambda *a, **k: {"healthy": False})
    monkeypatch.setattr(glm_proxy, "has_credentials", lambda *a, **k: False)
    monkeypatch.setattr(glm_proxy, "uses_general_api", lambda: False)
    monkeypatch.setattr(glm_proxy, "_external_proxy_url", lambda *a: "")
    logins, stop, fail = [], threading.Event(), threading.Event()

    def login(account_id=None, log_fn=None, should_stop=None):
        logins.append(account_id)
        while not should_stop():
            if fail.is_set():
                raise RuntimeError("Z.AI login did not complete (login timed out).")
            time.sleep(0.02)
        raise glm_proxy.mobile_runtime.StopRequested()

    monkeypatch.setattr(glm_proxy, "_login", login)
    lines, results = [], []

    def work():
        try:
            results.append(glm_proxy.ensure_proxy_running(log_fn=lines.append, should_stop=stop.is_set))
        except Exception as exc:
            results.append(exc)

    def run():
        threads = [threading.Thread(target=work, daemon=True) for _ in range(WORKERS)]
        for thread in threads:
            thread.start()
        return threads

    threads = run()
    assert wait_for(lambda: logins)
    time.sleep(0.3)
    stop.set()
    assert seconds_until_ended(threads) < 1.0
    assert len(logins) == 1 and all(result["cancelled"] for result in results)
    assert "sign-in needed" in lines[0] and "6 minutes" in lines[0]

    stop.clear()
    results.clear()
    threads = run()
    assert wait_for(lambda: len(logins) == 2)
    fail.set()
    assert seconds_until_ended(threads) < 1.0
    assert len(logins) == 2 and all("login timed out" in str(result) for result in results)

    # a request refused after somebody signed in again does not open another login
    glm_proxy.oauth_session.forget_sign_in_failures()
    renewed = []
    monkeypatch.setattr(glm_proxy, "open_login", lambda **kwargs: renewed.append(1))
    since = time.monotonic()
    for _ in range(3):
        glm_proxy.renew_login(log_fn=lines.append, should_stop=stop.is_set, since=since)
    assert len(renewed) == 1


def test_authds_does_not_open_a_window_per_request_after_a_failed_login(monkeypatch):
    opened = []

    @contextlib.contextmanager
    def browser(**kwargs):
        opened.append(kwargs)
        yield type("Page", (), {"driver": False})()

    monkeypatch.setattr(authds_auth, "_shared_login", oauth_session.SharedSignIn("AuthDS"))
    monkeypatch.setattr(authds_auth, "has_session", lambda: False)
    monkeypatch.setattr(authds_auth, "_open_browser", browser)
    monkeypatch.setattr(authds_auth, "_desktop_login_token_present", lambda *a: False)
    monkeypatch.setattr(authds_auth.browser_driver, "use_driver", lambda *a: False)
    monkeypatch.setattr(authds_auth._wait_login, "__defaults__", (None, 0.2))
    lines = []
    for _ in range(3):
        with pytest.raises(authds_auth.AuthDSError, match="timed out") as error:
            authds_auth.send_chat_completion(messages=MESSAGES, log_fn=lines.append)
        assert error.value.error_type == "auth_error"
    assert len(opened) == 1 and "Stop cancels it" in lines[0]


def test_authchatgpt_refresh_ends_with_the_run(expired, monkeypatch):
    """For the request that refreshes, and for the others, which only want to read the token."""
    asked, release, errors = threading.Event(), threading.Event(), []
    monkeypatch.setattr(authgpt_auth.requests, "post",
                        lambda *a, **k: (asked.set(), release.wait(20), BrokenResponse())[2])
    monkeypatch.setattr(authchatgpt_auth, "_token_store", lambda: expired.store)

    def request(call, *args):
        try:
            call(*args)
        except authchatgpt_auth.AuthChatGPTError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=request, args=(authchatgpt_auth._refreshed_token, "expired"), daemon=True)]
    threads[0].start()
    try:
        assert asked.wait(5)
        threads.append(threading.Thread(target=request, args=(authchatgpt_auth._access_token, print), daemon=True))
        threads[1].start()
        time.sleep(0.3)
        os.environ["TRANSLATION_CANCELLED"] = "1"
        assert seconds_until_ended(threads, 5) < 2.0
    finally:
        release.set()
    assert error_types(errors) == ["cancelled"] * 2


# ------------------------------------------------------------------ GTool


@pytest.fixture
def game_run(tmp_path, monkeypatch):
    """``run()`` translates a small MZ game with authgpt/ and five workers on a thread; (owner, run)."""
    from _headless_env import headless_owner
    from test_rpgmaker_progress import _game

    game = _game(tmp_path)
    cfg = {"model": "authgpt/gpt-5.2", "api_key": "", "output_language": "English",
           "output_directory": str(tmp_path / "out"), "auto_update_check": False}
    with headless_owner(tmp_path / "app", monkeypatch, cfg) as owner:
        owner.logs = []
        owner.append_log = lambda message, *a, **k: owner.logs.append(str(message))
        owner.batch_translation_var, owner.batch_size_var = True, WORKERS
        owner.compression_factor_var, owner.enable_image_translation_var = "0", False
        owner.max_output_tokens = 900
        owner.stop_requested = False

        def run():
            results = []
            thread = threading.Thread(
                target=lambda: results.append(owner._process_rpgmaker_game(str(game / "Game.exe"))), daemon=True)
            thread.start()
            return thread, results

        yield owner, run, game


def test_gtool_asks_for_the_sign_in_before_it_queues_chunks(expired, game_run, log):
    owner, run, _game_dir = game_run
    thread, results = run()
    assert wait_for(lambda: expired.opened, 20), owner.logs[-10:]
    time.sleep(0.5)
    assert not log.having("Reserved slot") and not log.having("API call in progress")
    owner.stop_requested = True
    force_stop()
    elapsed = seconds_until_ended([thread])
    print(f"GTool force stop: run ended after {elapsed:.2f} s")
    assert elapsed < 3.0 and results == [False] and len(expired.opened) == 1
    assert not any("Translation complete" in line for line in owner.logs)


def test_gtool_force_stop_leaves_a_worker_that_does_not_answer(expired, game_run, monkeypatch):
    """A provider call that ignores the stop cannot hold "Stopping..." any more."""
    owner, run, _game_dir = game_run
    expired.store._tokens = {"access_token": "good", "expires_at": time.time() + 3600}
    release = threading.Event()
    monkeypatch.setattr(uac.UnifiedClient, "send", lambda self, **k: expired.sent.append(1) or release.wait(15))
    thread, results = run()
    assert wait_for(lambda: expired.sent, 20), owner.logs[-10:]
    owner.stop_requested = True
    force_stop()
    try:
        assert seconds_until_ended([thread]) < 4.0 and results == [False]
    finally:
        release.set()


def test_run_stoppable_saves_running_work_on_a_graceful_stop():
    stop, started, release = threading.Event(), threading.Event(), threading.Event()

    def work(number):
        started.set()
        release.wait(10)
        return number * 10

    os.environ["GRACEFUL_STOP"] = "1"
    threading.Timer(0.3, stop.set).start()
    threading.Timer(0.8, release.set).start()
    done = [(task, future.result()) for task, future in stop_control.run_stoppable(range(10), work, 2, stop.is_set)]
    assert sorted(done) == [(0, 0), (1, 10)]  # the two running ones; the queued ones never started


def test_a_sign_in_wait_is_no_api_time():
    import request_schedule
    before = request_schedule.thread_wait_seconds()
    with request_schedule.WAITER.other_wait():
        assert request_schedule.is_thread_waiting()
        time.sleep(0.2)
    assert not request_schedule.is_thread_waiting()
    assert request_schedule.thread_wait_seconds() - before >= 0.15
