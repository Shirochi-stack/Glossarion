"""antigravity/: a Google sign-in that expired or was revoked stops with one sign-in-again message.

The local proxy refreshes each account's access token itself. Unpatched, it swallowed a
refresh that Google rejected (invalid_grant) and answered 429 "Quota Exhausted", which
Glossarion retried as a rate limit.
"""
import json
import os
import types

import pytest

import antigravity_proxy
import unified_api_client
from unified_api_client import UnifiedClient, UnifiedClientError


EXPIRED = {"reason": "invalid_grant", "message": "Token refresh failed: invalid_grant", "detectedAt": 1}


def _accounts(*expired_flags):
    return [
        {"email": f"user{i + 1}@example.com", "refreshToken": "secret-refresh-token", **({"authError": EXPIRED} if flag else {})}
        for i, flag in enumerate(expired_flags)
    ]


def _body(message, status_attempts=(), **extra):
    return json.dumps({"error": {"message": message, "attempts": list(status_attempts), **extra}})


def test_proxy_auth_expired_response_is_a_login_expired_error(monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: [])
    body = _body("Google sign-in expired or was revoked for a@example.com. Sign in again.",
                 type="auth_expired", code="auth_expired", accounts=["a@example.com"])

    error = antigravity_proxy._login_expired_error(401, body, account_id=1)

    assert isinstance(error, antigravity_proxy.AntigravityLoginExpiredError)
    assert error.emails == ["a@example.com"]
    message = str(error)
    assert "a@example.com" in message and "Sign in again" in message
    # Nothing the retry or cancel handling keys on.
    for word in ("429", "quota", "rate limit", "cancelled"):
        assert word not in message.lower()


def test_every_attempt_rejected_with_401_is_an_expired_sign_in(monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: [])
    attempts = [{"email": "a@example.com", "status": 401, "reason": "UNAUTHENTICATED",
                 "message": "Request had invalid authentication credentials."}]
    body = _body("Quota Exhausted: All accounts failed or are exhausted for this model.", attempts,
                 type="insufficient_quota")

    error = antigravity_proxy._login_expired_error(429, body, account_id=1)

    assert error is not None and error.emails == ["a@example.com"]


def test_quota_exhaustion_is_not_an_expired_sign_in(monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: _accounts(False))
    attempts = [{"email": "user1@example.com", "status": 429, "reason": "quota_exhausted"},
                {"email": "user1@example.com", "status": 401, "reason": "UNAUTHENTICATED"}]
    body = _body("Quota Exhausted: All accounts failed or are exhausted for this model.", attempts)

    assert antigravity_proxy._login_expired_error(429, body, account_id=1) is None
    assert antigravity_proxy._login_expired_error(500, _body("Proxy exception: boom"), account_id=1) is None


def test_forced_slot_flagged_by_the_proxy_is_expired_even_behind_a_429(monkeypatch):
    # An older runtime still answers 429 with no attempts once the refresh failed.
    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: _accounts(False, True))
    body = _body("Quota Exhausted: All accounts failed or are exhausted for this model.")

    error = antigravity_proxy._login_expired_error(429, body, account_id=2)
    assert error is not None and error.emails == ["user2@example.com"]
    assert antigravity_proxy._login_expired_error(429, body, account_id=1) is None


def test_rotation_is_expired_only_when_every_account_is(monkeypatch):
    body = _body("Quota Exhausted: All accounts failed or are exhausted for this model.")
    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: _accounts(True, False))
    assert antigravity_proxy._login_expired_error(429, body, account_id=0) is None

    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: _accounts(True, True))
    error = antigravity_proxy._login_expired_error(429, body, account_id=0)
    assert error is not None and error.emails == ["user1@example.com", "user2@example.com"]


def _no_proxy_setup(monkeypatch, waited):
    monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_for_request", lambda _log: None)
    monkeypatch.setattr(antigravity_proxy, "_ensure_proxy_log_forwarder", lambda _log: None)
    monkeypatch.setattr(antigravity_proxy, "_ensure_account_slot_available", lambda *a, **k: None)
    monkeypatch.setattr(antigravity_proxy, "_build_headers", lambda account_id=None: {"X-Antigravity-Account": "a@example.com"})
    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: [])
    monkeypatch.setattr(antigravity_proxy, "_wait_for_auth", lambda *a, **k: waited.append(True))
    monkeypatch.setattr(antigravity_proxy, "_proxy_has_accounts", lambda: True)


EXPIRED_BODY = _body("Google sign-in expired or was revoked for a@example.com. Sign in again.",
                     type="auth_expired", code="auth_expired", accounts=["a@example.com"])


def test_send_message_stops_on_expired_sign_in_without_waiting_for_login(monkeypatch):
    waited = []
    _no_proxy_setup(monkeypatch, waited)

    class Response:
        status_code = 401
        text = EXPIRED_BODY

        @staticmethod
        def json():
            return json.loads(EXPIRED_BODY)

    monkeypatch.setattr(antigravity_proxy, "_post_chat", lambda *_a, **_k: Response())

    with pytest.raises(antigravity_proxy.AntigravityLoginExpiredError, match="a@example.com"):
        antigravity_proxy.send_message([{"role": "user", "content": "hi"}],
                                       model="antigravity/gemini-3.7-flash-medium", log_fn=lambda _m: None)
    assert waited == []


def test_stream_stops_on_expired_sign_in_without_waiting_for_login(monkeypatch):
    waited = []
    _no_proxy_setup(monkeypatch, waited)

    class Response:
        status_code = 401

        @staticmethod
        def read():
            return EXPIRED_BODY.encode("utf-8")

    class Stream:
        def __enter__(self):
            return Response()

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(antigravity_proxy, "_stream_chat_with_httpx", lambda *_a, **_k: Stream())

    with pytest.raises(antigravity_proxy.AntigravityLoginExpiredError):
        antigravity_proxy.send_message_stream([{"role": "user", "content": "hi"}],
                                              model="antigravity/gemini-3.7-flash-medium", log_fn=lambda _m: None)
    assert waited == []


def _unified_antigravity_client(monkeypatch):
    client = UnifiedClient.__new__(UnifiedClient)
    client.model = "antigravity/gemini-3.1-pro-low"
    client.client_type = "antigravity"
    client.current_key_output_token_limit = None
    client._cancelled = False
    client._ignore_graceful_stop = False
    client._get_thread_local_client = lambda: types.SimpleNamespace(output_token_limit=None,
                                                                    per_key_max_output_tokens=None)
    client._is_o_series_model = lambda: False
    client.request_timeout = 300
    client._get_max_retries = lambda: 7
    client._is_stop_requested = lambda: False
    monkeypatch.setenv("GRACEFUL_STOP", "0")
    monkeypatch.setenv("GRACEFUL_STOP_COMPLETED", "0")
    monkeypatch.delenv("TRANSLATION_CANCELLED", raising=False)
    monkeypatch.setattr(unified_api_client, "ANTIGRAVITY_AVAILABLE", True)
    monkeypatch.setattr(unified_api_client, "_antigravity_ensure_running", lambda log_fn=None: {"running": True})
    return client


def test_unified_client_reports_expired_sign_in_once_as_auth_error(monkeypatch):
    client = _unified_antigravity_client(monkeypatch)
    calls = []

    def expired_send(**_kwargs):
        calls.append(True)
        raise antigravity_proxy.AntigravityLoginExpiredError(
            antigravity_proxy.login_expired_message(["a@example.com"]), ["a@example.com"])

    monkeypatch.setattr(unified_api_client, "_antigravity_send_stream", expired_send)

    with pytest.raises(UnifiedClientError) as exc_info:
        client._send_antigravity([], 0.2, 64000, "response.txt")

    assert exc_info.value.error_type == "auth_error"
    assert "Sign in again" in str(exc_info.value)
    assert calls == [True]


def test_outer_retry_loop_does_not_retry_an_antigravity_auth_error():
    source = open(unified_api_client.__file__, encoding="utf-8").read()
    assert 'if self.client_type == "antigravity" and e.error_type == "auth_error":' in source


MANAGER_TS = (
    "async function ensureAccountReady(account: AntigravityAccount): Promise<AntigravityAccount | null> {\r\n"
    "  if (needsRefresh) {\r\n"
    "    try {\r\n"
    "      const tokens = await refreshAccessToken(account.refreshToken);\r\n"
    "      if (!account.projectId) account.projectId = await getProjectId(account.accessToken) || \"rising-fact-p41fc\";\r\n"
    "      await saveAccounts(accounts);\r\n"
    "    } catch (e) {\r\n"
    "      account.healthScore = Math.max(0, account.healthScore - 20);\r\n"
    "      await saveAccounts(accounts);\r\n"
    "      return null;\r\n"
    "    }\r\n"
    "  }\r\n"
    "  return account;\r\n"
    "}\r\n"
    "export async function addAccount(account: AntigravityAccount) {\r\n"
    "  const existing = accounts.find(a => a.email === account.email);\r\n"
    "  if (existing) Object.assign(existing, account);\r\n"
    "  else accounts.push(account);\r\n"
    "}\r\n"
)

SERVER_TS = (
    "       let aggressive = false;\r\n"
    "       const triedEmails: string[] = [];\r\n"
    "        while (attempts < (forcedAccountEmail ? 1 : MAX_ATTEMPTS)) {\r\n"
    "               aggressive = false;\r\n"
    "\r\n"
    "               await updateAccountUsage(account.email, false, openaiBody.model, pool, clientId, status);\r\n"
    "               continue;\r\n"
    "      }\r\n"
    "\r\n"
    "      const resetTime = getEarliestReset(useCliPool ? \"cli\" : \"sandbox\");\r\n"
    "      return new Response(JSON.stringify({ error: { type: \"insufficient_quota\" } }), { status: 429 });\r\n"
)


def _runtime(tmp_path):
    (tmp_path / "src" / "auth").mkdir(parents=True)
    with open(tmp_path / "src" / "auth" / "manager.ts", "w", encoding="utf-8", newline="") as f:
        f.write(MANAGER_TS)
    with open(tmp_path / "src" / "server.ts", "w", encoding="utf-8", newline="") as f:
        f.write(SERVER_TS)
    return tmp_path


def test_runtime_patch_records_expired_sign_ins_and_answers_auth_expired(tmp_path):
    runtime = _runtime(tmp_path)

    assert antigravity_proxy._patch_runtime_login_expired(str(runtime))
    manager = (runtime / "src" / "auth" / "manager.ts").read_text(encoding="utf-8")
    server = (runtime / "src" / "server.ts").read_text(encoding="utf-8")

    assert "/invalid_grant|expired or revoked/i.test(authMessage)" in manager
    assert "(account as any).authError = {" in manager
    assert "delete (account as any).authError;\n      await saveAccounts(accounts);\n    } catch (e) {" in manager
    assert "if (existing) { delete (existing as any).authError; Object.assign(existing, account); }" in manager
    assert "if (status === 401 && !authRetriedEmails.includes(account.email)) {" in server
    assert 'type: "auth_expired"' in server and "status: 401," in server
    assert server.index('type: "auth_expired"') < server.index("const resetTime = getEarliestReset")

    # Idempotent: a second pass (every proxy start) changes nothing.
    assert antigravity_proxy._patch_runtime_login_expired(str(runtime))
    assert (runtime / "src" / "auth" / "manager.ts").read_text(encoding="utf-8") == manager
    assert (runtime / "src" / "server.ts").read_text(encoding="utf-8") == server


def test_runtime_patch_failure_does_not_block_the_route(tmp_path):
    (tmp_path / "src" / "auth").mkdir(parents=True)
    (tmp_path / "src" / "auth" / "manager.ts").write_text("// moved on\n", encoding="utf-8")
    (tmp_path / "src" / "server.ts").write_text("// moved on\n", encoding="utf-8")
    assert antigravity_proxy._patch_runtime_login_expired(str(tmp_path)) is False

    source = open(antigravity_proxy.__file__, encoding="utf-8").read()
    patch_cached = source[source.index("def _patch_cached_runtime("):source.index("def _report_runtime_version(")]
    assert "if not _patch_runtime_login_expired(runtime_dir):\n            logger.debug(" in patch_cached.replace("\r\n", "\n")


def test_account_summaries_mark_expired_accounts_without_tokens(monkeypatch):
    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: _accounts(True, False))

    summary = antigravity_proxy.get_stored_account_summary()

    assert [a["auth_expired"] for a in summary["accounts"]] == [True, False]
    assert "secret-refresh-token" not in json.dumps(summary)
    notice = antigravity_proxy.expired_accounts_notice(summary)
    assert "user1@example.com" in notice and "user2@example.com" not in notice
    assert antigravity_proxy.expired_accounts_notice({"accounts": [{"email": "x", "auth_expired": False}]}) == ""


def test_sessions_tab_shows_expired_account_with_sign_in_again(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel
    app = QApplication.instance() or QApplication([])
    from auth_sessions_tab import SESSION_PROVIDERS, SignedInSessionsTab, read_provider

    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: _accounts(True, False))
    rows = read_provider("antigravity")
    assert [r["expired"] for r in rows] == [True, False]

    calls = []
    main = types.SimpleNamespace(model_var="antigravity/gemini-3.1-pro-low", config={},
                                 _antigravity_login_clicked=lambda: calls.append("login"))
    provider = next(p for p in SESSION_PROVIDERS if p.key == "antigravity")
    tab = SignedInSessionsTab(main, providers=[provider])
    try:
        tab.refresh = lambda: None
        tab._loading = True
        tab._apply_statuses({"antigravity": rows})
        card = tab.cards["antigravity"]
        text = " ".join(w.text() for w in card.findChildren(QLabel))
        assert "⚠ Sign-in expired" in text and "✓ Signed in" in text
        expired_row = card.rows_box.itemAt(0).widget()
        assert expired_row.action_button.text() == "Sign in again"
        expired_row.action_button.click()
        assert calls == ["login"]
        assert getattr(card.rows_box.itemAt(1).widget(), "action_button", None) is None
    finally:
        tab.deleteLater()
        app.processEvents()


def test_connect_page_counts_only_live_antigravity_sign_ins(monkeypatch):
    import welcome_model_page

    monkeypatch.setattr(antigravity_proxy, "_load_stored_accounts", lambda: _accounts(True))
    assert welcome_model_page.read_stored_sign_ins(["antigravity"]) == {"antigravity": []}
    assert not welcome_model_page.owner_text_signed_in("⚠ Antigravity: sign in again")


# ---------------------------------------------------------------------------
# Graceful stop: calls already in flight finish and are kept; only Stop Now
# aborts them. The Antigravity cancel event is process-wide, so a worker that
# set it on graceful stop ended every other worker's in-flight stream.
# ---------------------------------------------------------------------------

def _finished(content="translated"):
    return {"content": content, "finish_reason": "stop", "usage": None}


def test_graceful_stop_lets_an_in_flight_antigravity_call_finish(monkeypatch):
    import threading

    in_flight = _unified_antigravity_client(monkeypatch)
    started, release = threading.Event(), threading.Event()
    cancel_calls = []
    monkeypatch.setattr(unified_api_client, "_antigravity_cancel_stream", lambda: cancel_calls.append(True))

    def send_stream(**kwargs):
        if kwargs["messages"] == "in-flight":
            started.set()
            assert release.wait(10)
            return _finished("kept result")
        raise RuntimeError("Antigravity: HTTP 500 - upstream hiccup")

    monkeypatch.setattr(unified_api_client, "_antigravity_send_stream", send_stream)
    results = {}
    worker = threading.Thread(target=lambda: results.setdefault(
        "a", in_flight._send_antigravity("in-flight", 0.2, 256, "response.txt")))
    worker.start()
    assert started.wait(10)

    # First click: graceful stop. Another worker's call fails meanwhile: it must not
    # retry, and must not cancel the shared stream of the call still running.
    monkeypatch.setenv("GRACEFUL_STOP", "1")
    other = _unified_antigravity_client(monkeypatch)
    monkeypatch.setenv("GRACEFUL_STOP", "1")
    with pytest.raises(UnifiedClientError) as exc_info:
        other._send_antigravity("other", 0.2, 256, "response.txt")
    assert exc_info.value.error_type == "cancelled"
    assert cancel_calls == []

    release.set()
    worker.join(10)
    assert results["a"].content == "kept result"
    assert cancel_calls == []


def test_graceful_stop_still_runs_the_first_attempt_of_a_started_send(monkeypatch):
    client = _unified_antigravity_client(monkeypatch)
    monkeypatch.setenv("GRACEFUL_STOP", "1")
    cancel_calls, sends = [], []
    monkeypatch.setattr(unified_api_client, "_antigravity_cancel_stream", lambda: cancel_calls.append(True))
    monkeypatch.setattr(unified_api_client, "_antigravity_send_stream",
                        lambda **_k: sends.append(True) or _finished())

    assert client._send_antigravity([], 0.2, 256, "response.txt").content == "translated"
    assert sends == [True] and cancel_calls == []


def test_force_stop_cancels_antigravity_streams(monkeypatch):
    client = _unified_antigravity_client(monkeypatch)
    client._is_stop_requested = lambda: True
    cancel_calls, sends = [], []
    monkeypatch.setattr(unified_api_client, "_antigravity_cancel_stream", lambda: cancel_calls.append(True))
    monkeypatch.setattr(unified_api_client, "_antigravity_send_stream",
                        lambda **_k: sends.append(True) or _finished())

    with pytest.raises(UnifiedClientError) as exc_info:
        client._send_antigravity([], 0.2, 256, "response.txt")

    assert exc_info.value.error_type == "cancelled"
    assert cancel_calls and sends == []
