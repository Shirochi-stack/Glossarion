"""Shared pieces of the begin/complete OAuth split used by the auth*_auth modules.

U1 split ``authgpt_auth.run_oauth_flow()`` into ``begin_oauth()`` /
``complete_from_redirect()`` for Glossarion Mobile: the app opens the browser
itself (Custom Tabs / SFSafariViewController) and offers a "paste the redirect
URL" fallback. U4 gives ``authgem_auth``, ``authcd_auth`` and ``authgrok_auth``
the same split. The provider-independent parts live here, written to the
behaviour of authgpt's U1 code:

* :class:`LoopbackOAuthSession` - the loopback callback listener(s) started by a
  ``begin_oauth()`` and the redirect they captured (authgpt's ``OAuthSession``
  with a ``provider`` name, provider-specific ``extra`` pending fields and a
  caller-driven :meth:`~LoopbackOAuthSession.handle_request` mode);
* :class:`PendingOAuthMixin` - the encrypted "pending sign-in" file kept next to
  a token file, so a pasted redirect still completes after the listener or the
  app was killed (authgpt's ``AuthGPTTokenStore.*_pending_oauth``);
* :func:`parse_oauth_redirect` - ``(code, state, error)`` from a pasted redirect
  URL, its query string, ``code#state`` or a bare code;
* :func:`resolve_completion` / :func:`finish_completion` - the common start and
  end of every ``complete_from_redirect()``;
* :func:`oauth_success_html` - the ``GLOSSARION_OAUTH_RETURN_URL`` seam of the
  loopback success pages;
* :func:`make_mobile_loopback_server` / :func:`send_page_quietly` - Glossarion
  Mobile's callback listeners (a thread per connection, a read timeout) and
  callback answers that tolerate a browser tab closed in the meantime;
* :class:`SharedSignIn` / :func:`sign_in_scope` - the sign-in a running job waits for:
  one for all its workers, ended at once by Stop, announced in the run log;
* :func:`default_token_dir` - ``~/.glossarion``, or ``GLOSSARION_TOKEN_DIR``;
* :func:`is_mobile`.

Desktop sets neither ``GLOSSARION_OAUTH_RETURN_URL`` nor ``GLOSSARION_TOKEN_DIR``
and never asks for the mobile listeners, so its success pages, listeners and token
paths are unchanged.

Stdlib only (``token_encryption`` is imported lazily); Python 3.10; no Qt.
"""
import contextlib
import logging
import os
import socket
import sys
import threading
import time
import weakref
from html import escape as _html_escape
from http.server import HTTPServer, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

logger = logging.getLogger(__name__)

__all__ = [
    "PENDING_OAUTH_MAX_AGE_SECONDS",
    "Completion",
    "LoopbackOAuthSession",
    "PendingOAuthMixin",
    "SharedSignIn",
    "SignInCancelled",
    "SignInFailed",
    "default_token_dir",
    "finish_completion",
    "forget_sign_in_failures",
    "in_shared_sign_in",
    "is_mobile",
    "make_ipv6_loopback_server",
    "make_mobile_loopback_server",
    "oauth_return_page",
    "oauth_return_target",
    "oauth_return_url",
    "oauth_success_html",
    "parse_oauth_redirect",
    "resolve_completion",
    "send_page_quietly",
    "session_of",
    "sign_in_scope",
    "sign_in_stop_check",
    "sign_in_stopped",
    "wait_for_browser",
]

PENDING_OAUTH_MAX_AGE_SECONDS = 3600  # saved PKCE/state for the paste fallback
#: Glossarion Mobile listeners: seconds a connection may take to send its request line.
MOBILE_REQUEST_TIMEOUT = 15.0
#: Seconds a loopback listener may take to notice close(): a stopped sign-in frees its port this soon.
LISTENER_POLL_SECONDS = 0.1
#: Seconds between two checks of Stop while a run waits for a sign-in.
SIGN_IN_POLL_SECONDS = 0.1
#: How long a stopped run waits for its cancelled sign-in to free the callback port.
SIGN_IN_CLOSE_SECONDS = 1.0
#: Seconds between the "still waiting" lines of a sign-in.
SIGN_IN_NOTE_SECONDS = 60.0
#: Seconds between two looks for a login saved by another sign-in (the app's own login button).
SIGNED_IN_LOOK_SECONDS = 1.0
#: A failed sign-in answers the later requests of its run at once. This long after the last of them the
#: browser may open again: a run id outlives its run (a chat, an API key test).
SIGN_IN_FAILURE_SECONDS = 120.0


# ===========================================================================
# Runtime / paths
# ===========================================================================

def is_mobile() -> bool:
    """mobile_runtime.is_mobile(); False when the shared module is unavailable."""
    if sys.platform in ("ios", "android"):
        return True
    try:
        import mobile_runtime
        return mobile_runtime.is_mobile()
    except Exception:
        return False


def default_token_dir() -> str:
    """Folder of the auth token files: ``GLOSSARION_TOKEN_DIR``, else ``~/.glossarion``.

    Glossarion Mobile sets ``GLOSSARION_TOKEN_DIR`` to ``<data>/home/.glossarion``
    before any backend import: on a Windows dev run ``os.path.expanduser('~')``
    ignores the ``HOME`` override and would point at the real user profile (the
    desktop app's tokens). Desktop never sets it.
    """
    override = os.environ.get("GLOSSARION_TOKEN_DIR", "").strip()
    if override:
        return override
    return os.path.join(os.path.expanduser("~"), ".glossarion")


def saved_account_ids(provider: str, token_dir: Optional[str] = None) -> List[int]:
    """Numbered account slots of *provider* with a token file (``<provider>_tokens_N.json``)."""
    import re

    pattern = re.compile(rf"{re.escape(provider)}_tokens_(\d{{1,4}})\.json")
    try:
        names = os.listdir(token_dir or default_token_dir())
    except OSError:
        return []
    return sorted({int(m.group(1)) for m in map(pattern.fullmatch, names) if m and int(m.group(1))})


# ===========================================================================
# Success-page seam (GLOSSARION_OAUTH_RETURN_URL)
# ===========================================================================

def oauth_return_url() -> str:
    """``GLOSSARION_OAUTH_RETURN_URL`` (Glossarion Mobile's return deep link), or ''."""
    return os.environ.get("GLOSSARION_OAUTH_RETURN_URL", "").strip()


def oauth_return_target(return_url: str, provider: str) -> str:
    """'<return_url>?p=<provider>' ('&p=<provider>' when it already has a query)."""
    separator = "&" if "?" in return_url else "?"
    return f"{return_url}{separator}p={provider}"


def oauth_return_page(return_url: str, provider: str, heading_html: str = "&#10004; Authenticated!") -> str:
    """The success page that sends the browser back to the app.

    A button plus an automatic redirect to '<return_url>?p=<provider>' (the
    page authgpt_auth serves when GLOSSARION_OAUTH_RETURN_URL is set). Nothing
    depends on that custom-scheme redirect: the app already has the code from
    the request this page answers and finishes the sign-in on its own, and the
    page says the tab can simply be closed (Android Custom Tabs may refuse a
    script-started jump to another app).
    """
    target = _html_escape(oauth_return_target(return_url, provider), quote=True)
    return (
        "<html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'></head>"
        "<body style='font-family:sans-serif;text-align:center;padding-top:60px'>"
        f"<h1>{heading_html}</h1>"
        "<p>Glossarion finishes the sign-in on its own. Returning to Glossarion&hellip;</p>"
        f"<p><a id='glossarion-return' href='{target}' "
        "style='display:inline-block;margin-top:16px;padding:12px 20px;border-radius:20px;"
        "background:#E18F98;color:#121826;text-decoration:none;font-weight:bold'>"
        "Return to Glossarion</a></p>"
        "<p style='color:#666'>If the app does not open, close this page "
        "(&#10005; or Done at the top) to go back to Glossarion.</p>"
        "<script>setTimeout(function(){location.href="
        "document.getElementById('glossarion-return').href;},300);</script>"
        "</body></html>"
    )


def send_page_quietly(handler: Any, status: int, body: str,
                      content_type: str = "text/html; charset=utf-8") -> bool:
    """Answer a loopback callback request; False when the browser was already gone.

    Glossarion Mobile: the answer can come late (the app was paused while the
    browser waited) and the tab may have been closed in the meantime. That is
    not an error - the caller records the callback *before* answering, so the
    sign-in still finishes.
    """
    data = body.encode("utf-8")
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(data)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(data)
        return True
    except OSError as exc:  # BrokenPipe / ConnectionReset / ConnectionAborted / timeout
        logger.info("OAuth callback: the browser closed the connection before the page was sent (%s)",
                    type(exc).__name__)
        handler.close_connection = True
        return False


def oauth_success_html(provider: str, default_html: str, heading_html: str = "&#10004; Authenticated!") -> str:
    """*default_html* (desktop), or the return-to-app page when GLOSSARION_OAUTH_RETURN_URL is set."""
    return_url = oauth_return_url()
    if not return_url:
        return default_html
    return oauth_return_page(return_url, provider, heading_html)


# ===========================================================================
# Pasted redirects
# ===========================================================================

def parse_oauth_redirect(value: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """(code, state, error) from a pasted redirect URL, its query string,
    'code#state', or a bare authorization code."""
    text = str(value or "").strip()
    if not text:
        return None, None, None

    def from_query(query: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        qs = parse_qs(query.lstrip("?#"))
        return qs.get("code", [None])[0], qs.get("state", [None])[0], qs.get("error", [None])[0]

    if "?" in text:
        query, _, fragment = text.split("?", 1)[1].partition("#")
        code, state, error = from_query(query)
        if not code and not error and "=" in fragment:
            code, state, error = from_query(fragment)
        return code, state, error
    if "=" in text:
        if "://" in text and "#" in text:
            return from_query(text.split("#", 1)[1])
        return from_query(text)
    if "#" in text:
        code, _, state = text.partition("#")
        return code.strip() or None, state.strip() or None, None
    return text, None, None


# ===========================================================================
# Loopback session
# ===========================================================================

def _shutdown_quietly(server: HTTPServer) -> None:
    try:
        server.shutdown()
    except Exception:
        pass


class _IPv6LoopbackServer(HTTPServer):
    address_family = socket.AF_INET6


class _MobileLoopbackServer(ThreadingHTTPServer):
    """Glossarion Mobile's callback listener: one thread per connection, and a
    connection that has not sent its request line within
    :data:`MOBILE_REQUEST_TIMEOUT` is dropped.

    The desktop's single-threaded ``HTTPServer`` serves one connection at a time
    with no read timeout, so one idle socket (a browser preconnect, a load the
    user aborted) holds back the real redirect and the page just spins.
    """

    daemon_threads = True
    request_timeout = MOBILE_REQUEST_TIMEOUT

    def get_request(self):
        sock, address = super().get_request()
        try:
            sock.settimeout(self.request_timeout)
        except OSError:
            pass
        return sock, address


class _MobileIPv6LoopbackServer(_MobileLoopbackServer):
    address_family = socket.AF_INET6


def make_mobile_loopback_server(address: Tuple[str, int], handler_cls: Any, ipv6: bool = False) -> HTTPServer:
    """Glossarion Mobile's callback listener on *address* (see :class:`_MobileLoopbackServer`).

    Raises OSError when the address cannot be bound, like ``HTTPServer``.
    """
    server_cls = _MobileIPv6LoopbackServer if ipv6 else _MobileLoopbackServer
    return server_cls(address, handler_cls)


def make_ipv6_loopback_server(port: int, handler_cls: Any, timeout: Optional[float] = None,
                              mobile: bool = False) -> Optional[HTTPServer]:
    """A second callback listener on [::1]:*port*, or None when IPv6 (or the port) is unavailable.

    Mobile browsers may resolve 'localhost' to ::1 before 127.0.0.1. *mobile*
    gives it Glossarion Mobile's threaded listener (:func:`make_mobile_loopback_server`).
    """
    if not getattr(socket, "has_ipv6", False):
        return None
    try:
        if mobile:
            server = make_mobile_loopback_server(("::1", port), handler_cls, ipv6=True)
        else:
            server = _IPv6LoopbackServer(("::1", port), handler_cls)
    except Exception:
        return None
    server._auth_code = None
    server._returned_state = None
    server._error = None
    if timeout is not None:
        server.timeout = timeout
    return server


class LoopbackOAuthSession:
    """A browser sign-in started by a ``begin_oauth()``, waiting for its redirect.

    The caller opens ``auth_url`` in a browser. When the browser is sent to
    ``redirect_uri``, the provider's loopback handler calls
    :meth:`_record_callback`, which fills ``auth_code``, ``returned_state`` and
    ``error``; the provider's ``complete_from_redirect()`` then checks the state
    and exchanges the code. :meth:`pending_state` is what ``begin_oauth()``
    persists for the paste-the-redirect fallback.

    The listeners either serve on their own threads (:meth:`_start`, Glossarion
    Mobile) or are driven by the caller one request at a time
    (:meth:`handle_request`, the desktop loops that poll for cancellation).
    """

    def __init__(
        self,
        auth_url: str,
        code_verifier: Optional[str],
        state: str,
        redirect_uri: str,
        store: Any = None,
        account_id: Optional[int] = None,
        timeout: float = 300,
        provider: str = "oauth",
        extra: Optional[Dict] = None,
    ):
        self.auth_url = auth_url
        self.code_verifier = code_verifier
        self.state = state
        self.redirect_uri = redirect_uri
        self.store = store
        self.account_id = account_id
        self.timeout = timeout
        self.provider = provider
        self.extra: Dict = dict(extra or {})
        self.created_at = time.time()
        self.auth_code: Optional[str] = None
        self.returned_state: Optional[str] = None
        self.error: Optional[str] = None
        self._servers: List[HTTPServer] = []
        self._serving = 0
        self._closed = False
        self._watchdog: Optional[threading.Timer] = None
        self._lock = threading.Lock()
        self._callback_event = threading.Event()
        self._done_event = threading.Event()
        self._close_finished = threading.Event()

    @property
    def server_running(self) -> bool:
        """True while a loopback listener is serving."""
        with self._lock:
            return self._serving > 0 and not self._closed

    @property
    def callback_received(self) -> bool:
        """True once the loopback server received the redirect (code or error)."""
        return self._callback_event.is_set()

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def port(self) -> Optional[int]:
        """Port of the first listener (None without one)."""
        if not self._servers:
            return None
        return self._servers[0].server_address[1]

    def pending_state(self) -> Dict:
        """What ``complete_from_redirect()`` needs to finish this sign-in later."""
        pending = {
            "provider": self.provider,
            "auth_url": self.auth_url,
            "code_verifier": self.code_verifier,
            "state": self.state,
            "redirect_uri": self.redirect_uri,
            "account_id": self.account_id,
            "created_at": self.created_at,
        }
        pending.update(self.extra)
        return pending

    def wait_for_callback(self, timeout: Optional[float] = None) -> bool:
        """Block until the loopback server received the redirect; False on timeout."""
        return self._callback_event.wait(timeout)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the success page was served or the listeners stopped."""
        return self._done_event.wait(timeout)

    def handle_request(self) -> None:
        """Serve one request on the first listener (caller-driven mode, see the class doc)."""
        if self._servers and not self.closed:
            self._servers[0].handle_request()

    def close(self) -> None:
        """Stop the loopback listener(s) and free the port. Safe to call repeatedly.

        A second caller returns once the first one has released the port.
        """
        with self._lock:
            already_closing = self._closed
            self._closed = True
            servers = list(self._servers)
            watchdog, self._watchdog = self._watchdog, None
        if already_closing:
            self._close_finished.wait()
            return
        if watchdog is not None:
            watchdog.cancel()
        # shutdown() waits up to one poll interval per listener; stop them in parallel.
        stoppers = [
            threading.Thread(target=_shutdown_quietly, args=(server,), daemon=True)
            for server in servers
            if getattr(server, "_glossarion_serving", False)
        ]
        for stopper in stoppers:
            stopper.start()
        for stopper in stoppers:
            stopper.join()
        for server in servers:
            try:
                server.server_close()
            except Exception:
                pass
        self._done_event.set()
        self._close_finished.set()

    def _add_server(self, server: HTTPServer) -> None:
        server._oauth_session = self
        self._servers.append(server)

    def _start(self, auto_close: bool) -> None:
        for server in self._servers:
            thread = threading.Thread(
                target=self._serve, args=(server,), daemon=True, name=f"{self.provider}-oauth-callback"
            )
            with self._lock:
                self._serving += 1
            server._glossarion_serving = True
            try:
                thread.start()
            except BaseException:
                server._glossarion_serving = False
                with self._lock:
                    self._serving -= 1
                raise
        if auto_close and self.timeout:
            watchdog = threading.Timer(self.timeout, self.close)
            watchdog.daemon = True
            with self._lock:
                self._watchdog = watchdog
            watchdog.start()

    def _serve(self, server: HTTPServer) -> None:
        try:
            server.serve_forever(poll_interval=LISTENER_POLL_SECONDS)
        finally:
            with self._lock:
                self._serving -= 1
                finished = self._serving <= 0
            if finished:
                self._done_event.set()

    def _record_callback(self, code: Optional[str], state: Optional[str], error: Optional[str]) -> None:
        with self._lock:
            self.auth_code = code
            self.returned_state = state
            self.error = error
        self._callback_event.set()


def session_of(server: Any) -> Optional[LoopbackOAuthSession]:
    """The session a loopback server belongs to (None for a bare desktop server)."""
    return getattr(server, "_oauth_session", None)


# ===========================================================================
# complete_from_redirect() helpers
# ===========================================================================

class Completion:
    """What a ``complete_from_redirect()`` resolved: the sign-in and the redirect to check."""

    def __init__(self, session, store, pending, code, returned_state, error, use_loopback, pasted):
        self.session: Optional[LoopbackOAuthSession] = session
        self.store = store
        self.pending: Dict = pending
        self.code: Optional[str] = code
        self.returned_state: Optional[str] = returned_state
        self.error: Optional[str] = error
        self.use_loopback: bool = use_loopback
        self.pasted: Optional[str] = pasted

    @property
    def expected_state(self) -> Optional[str]:
        return self.pending.get("state")

    @property
    def state_mismatch(self) -> bool:
        """The redirect carried a state (always, for the loopback) and it is not ours."""
        return (self.use_loopback or self.returned_state is not None) and self.returned_state != self.expected_state


def resolve_completion(
    session_or_saved_state: Any,
    redirect_url_or_code: Optional[str],
    store: Any,
    *,
    provider: str,
    label: str,
    require_verifier: bool = True,
) -> Completion:
    """The common start of ``complete_from_redirect()`` (authgpt's U1 semantics).

    *session_or_saved_state* is the :class:`LoopbackOAuthSession`, a saved
    pending dict (``pending_state()`` / ``store.load_pending_oauth()``), or a
    token store whose persisted pending sign-in is used. *redirect_url_or_code*
    is None to use what the loopback server captured (session only), else the
    pasted value, parsed with :func:`parse_oauth_redirect`.

    Raises RuntimeError when nothing is pending, the saved sign-in belongs to
    another provider or is incomplete, or a session-less call has nothing pasted.
    """
    session: Optional[LoopbackOAuthSession] = None
    if isinstance(session_or_saved_state, LoopbackOAuthSession):
        session = session_or_saved_state
        if store is None:
            store = session.store
        pending = session.pending_state()
    elif isinstance(session_or_saved_state, dict):
        pending = session_or_saved_state
    else:
        if session_or_saved_state is not None:
            store = session_or_saved_state
        if store is None or not hasattr(store, "load_pending_oauth"):
            raise RuntimeError(f"No pending {label} sign-in to complete. Start the sign-in again.")
        pending = store.load_pending_oauth()
        if not pending:
            raise RuntimeError(
                f"No pending {label} sign-in to complete (it may have expired). Start the sign-in again."
            )

    saved_provider = pending.get("provider")
    if saved_provider and saved_provider != provider:
        raise RuntimeError(f"The saved sign-in is not a {label} sign-in. Start the sign-in again.")
    if not (pending.get("state") and pending.get("redirect_uri")) or (
        require_verifier and not pending.get("code_verifier")
    ):
        raise RuntimeError(f"The saved {label} sign-in is incomplete. Start the sign-in again.")

    use_loopback = session is not None and redirect_url_or_code is None
    if use_loopback:
        code, returned_state, error = session.auth_code, session.returned_state, session.error
    elif redirect_url_or_code is None:
        raise RuntimeError(f"Paste the redirect URL (or the code) to finish the {label} sign-in.")
    else:
        code, returned_state, error = parse_oauth_redirect(redirect_url_or_code)
    return Completion(session, store, pending, code, returned_state, error, use_loopback, redirect_url_or_code)


def finish_completion(completion: Completion, tokens: Dict) -> Dict:
    """The common end of ``complete_from_redirect()``.

    Tokens are saved to the store (when there is one) and the pending sign-in is
    cleared; a pasted redirect also stops a still-running loopback listener.
    """
    store = completion.store
    if store is not None:
        store.save_tokens(tokens)
        if hasattr(store, "clear_pending_oauth"):
            store.clear_pending_oauth()
    if completion.session is not None and not completion.use_loopback:
        completion.session.close()
    return tokens


# ===========================================================================
# The sign-in a running job waits for
# ===========================================================================

class SignInCancelled(RuntimeError):
    """Stop ended the wait for a sign-in (or for a token refresh)."""


class SignInFailed(RuntimeError):
    """The browser sign-in failed or timed out. Final for the run: a retry would only ask again."""


#: ``should_stop`` / ``log``: the waiting request's (:func:`sign_in_scope`); ``attempt``: set on the
#: thread that runs a shared sign-in, whose cancel :func:`sign_in_stopped` reports.
_sign_in_local = threading.local()
_shared_sign_ins: "weakref.WeakSet[SharedSignIn]" = weakref.WeakSet()


def _run_stop_flags() -> bool:
    """The process-wide Stop flags, for callers without a :func:`sign_in_scope`."""
    return os.environ.get("TRANSLATION_CANCELLED") == "1" or os.environ.get("GRACEFUL_STOP") == "1"


def _later_run_stop() -> Callable[[], bool]:
    """:func:`_run_stop_flags`, without a Stop that came before now: its flags stay set until the next run
    starts, and polling the models or the Google projects in between must still renew an expired token."""
    earlier = [_run_stop_flags()]

    def check() -> bool:
        stopped = _run_stop_flags()
        earlier[0] = earlier[0] and stopped
        return stopped and not earlier[0]

    return check


@contextlib.contextmanager
def sign_in_scope(should_stop: Optional[Callable[[], bool]] = None, log: Optional[Callable[[str], None]] = None):
    """Sign-ins this thread waits for inside the block check *should_stop* and report to *log*."""
    previous = (getattr(_sign_in_local, "should_stop", None), getattr(_sign_in_local, "log", None))
    _sign_in_local.should_stop, _sign_in_local.log = should_stop, log
    try:
        yield
    finally:
        _sign_in_local.should_stop, _sign_in_local.log = previous


def in_shared_sign_in() -> bool:
    """Whether this thread runs a sign-in that a run's requests wait for (:class:`SharedSignIn`)."""
    return getattr(_sign_in_local, "attempt", None) is not None


def sign_in_stopped(cancel_event: Optional[threading.Event] = None, cancelled_before: bool = False) -> bool:
    """For a sign-in flow: whether the run that asked for it was stopped.

    A sign-in the user started from a login button belongs to no run: only a provider
    *cancel_event* set after it began (it was not set yet: *cancelled_before*) ends that one,
    never the Stop flags of an earlier run.
    """
    attempt = getattr(_sign_in_local, "attempt", None)
    if attempt is not None:
        return attempt.stopped()
    return cancel_event is not None and cancel_event.is_set() and not cancelled_before


def sign_in_stop_check() -> Callable[[], bool]:
    """:func:`sign_in_stopped` of this thread's sign-in, callable from the threads that sign-in starts."""
    attempt = getattr(_sign_in_local, "attempt", None)
    return attempt.stopped if attempt is not None else sign_in_stopped


def wait_for_browser(session: Any, timeout: float) -> bool:
    """``session.wait(timeout)`` of a browser sign-in, ended with :class:`SignInCancelled` by a stopped run."""
    if not in_shared_sign_in():
        return session.wait(timeout)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if session.wait(max(0.0, min(SIGN_IN_POLL_SECONDS, remaining))):
            return True
        if sign_in_stopped():
            raise SignInCancelled("Sign-in cancelled.")
        if remaining <= 0:
            return False


def forget_sign_in_failures() -> None:
    """A new run (or an API key test) starts: its first request may open the browser again."""
    for shared in list(_shared_sign_ins):
        shared.forget_failure()


class _Attempt:
    """One refresh or browser sign-in and the requests waiting for it."""

    def __init__(self):
        self.waiters = 0
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self.should_stop: Optional[Callable[[], bool]] = None  # only when it runs on the caller's thread
        self.checks: list = []  # a sign-in's waiting requests' Stop checks
        self.signed_in: Optional[Callable[[], Any]] = None  # the login another sign-in saved, if any
        self.saved: Any = None  # what it returned: the answer of this sign-in then
        self._next_look = 0.0

    def stopped(self) -> bool:
        """Every request waiting for it was stopped; true before they noticed it themselves, so a sign-in
        that gets a lock or a download just then goes no further. True too when the account was signed in
        another way meanwhile (the app's login button): the browser is not needed any more."""
        if self.cancel.is_set() or (self.should_stop is not None and self.should_stop()):
            return True
        checks = list(self.checks)
        if checks and all(check() for check in checks):
            return True
        now = time.monotonic()
        if self.signed_in is not None and now >= self._next_look:
            self._next_look = now + SIGNED_IN_LOOK_SECONDS
            self.saved = self.signed_in()
            if self.saved:
                self.cancel.set()
                return True
        return False


class SharedSignIn:
    """The sign-in of one account (token store, browser profile, proxy login) for all its requests.

    A run's workers used to queue on the store's lock while the first one waited minutes for the
    browser: Stop reached none of them, and each then opened a browser of its own. Here the work runs
    on a thread of its own and every request only waits for it, checking Stop:

    * :meth:`refresh` - one token refresh at a time. A stopped request leaves it at once; the refresh
      itself finishes and saves, so a rotated refresh token is never lost;
    * :meth:`sign_in` - one browser sign-in for everybody. It ends when the last waiting request was
      stopped, and a failure answers every other request of the run (:class:`SignInFailed`).
    """

    def __init__(self, label: str, wait_seconds: float = 300, account_id: Optional[int] = None):
        self.label = label
        self.account_id = int(account_id or 0)
        self.wait_seconds = float(wait_seconds)
        self._lock = threading.Lock()
        self._attempts: Dict[str, _Attempt] = {}
        self._failure: Optional[Tuple[str, float, str]] = None  # run id, last use, message
        self._signed_in_at: Optional[float] = None
        _shared_sign_ins.add(self)

    # -- the run's failed sign-in ----------------------------------------

    def forget_failure(self) -> None:
        with self._lock:
            self._failure = None

    def record_failure(self, message: Any) -> None:
        """A sign-in of this run failed (for a route that runs its own sign-in window)."""
        with self._lock:
            self._record_failure(message)

    def _record_failure(self, message: Any) -> None:
        self._failure = (os.environ.get("GLOSSARION_RUN_ID", ""), time.monotonic(), str(message))

    def raise_if_failed(self) -> None:
        """:class:`SignInFailed` when this run's sign-in already failed."""
        with self._lock:
            self._raise_if_failed()

    def _raise_if_failed(self) -> None:
        if self._failure is None:
            return
        run_id, used_at, message = self._failure
        now = time.monotonic()
        if run_id != os.environ.get("GLOSSARION_RUN_ID", "") or now - used_at > SIGN_IN_FAILURE_SECONDS:
            self._failure = None
            return
        self._failure = (run_id, now, message)
        raise SignInFailed(message)

    # -- shared work -----------------------------------------------------

    def refresh(self, work: Callable[[], Any]) -> Any:
        """The result of *work* (a token refresh), shared with every request asking for it now."""
        return self._share("refresh", work)

    def sign_in(self, work: Callable[[], Any], reason: str = "there is no saved sign-in",
                since: Optional[float] = None, signed_in: Optional[Callable[[], Any]] = None) -> Any:
        """The result of *work*, the browser sign-in; *reason* tells the user why it is needed.

        *signed_in* returns the credential of a login saved in the meantime (the app's own login button,
        a pasted redirect), else None: it ends the wait for the browser and is the result then.

        *since* (``time.monotonic()``): a sign-in that succeeded after that moment is enough (None is
        returned without a new one), for a request whose credential was refused in the meantime.
        """
        minutes = max(1, round(self.wait_seconds / 60))
        account = f" for account #{self.account_id}" if self.account_id else ""
        # Glossarion Mobile recognises "<label>: sign-in needed" (services.jobs.SIGN_IN_PROVIDER_MARKERS)
        announce = (f"🔐 {self.label}: sign-in needed{account}: {reason}. A browser window is opening, sign in "
                    f"there. The run waits up to {minutes} minutes for it; press Stop to cancel.")
        return self._share("sign-in", work, announce=announce, since=since, signed_in=signed_in)

    def _share(self, kind: str, work: Callable[[], Any], announce: str = "", since: Optional[float] = None,
               signed_in: Optional[Callable[[], Any]] = None) -> Any:
        should_stop = (getattr(_sign_in_local, "should_stop", None)
                       or (_run_stop_flags if announce else _later_run_stop()))
        log = getattr(_sign_in_local, "log", None) or print
        attempt = None
        while attempt is None:
            if should_stop():
                raise SignInCancelled(f"{self.label}: sign-in cancelled")
            mine = False
            with self._lock:
                if announce:
                    if since is not None and self._signed_in_at is not None and self._signed_in_at >= since:
                        return None
                    self._raise_if_failed()
                current = self._attempts.get(kind)
                if current is None:
                    attempt = self._attempts[kind] = _Attempt()
                    attempt.signed_in = signed_in
                    mine = True
                elif not current.cancel.is_set():
                    attempt = current
                if attempt is not None:
                    attempt.waiters += 1
                    if announce:
                        attempt.checks.append(should_stop)
            if attempt is None:  # a stopped run's sign-in is still closing its listener
                current.done.wait(SIGN_IN_POLL_SECONDS)
        try:
            if mine:
                if announce:
                    log(announce)
                self._start(kind, attempt, work, should_stop)
            self._wait(attempt, should_stop, log if mine and announce else None)
        except SignInCancelled:
            if mine and announce:
                log(f"⏹️ {self.label}: sign-in cancelled.")
            raise
        finally:
            with self._lock:
                attempt.waiters -= 1
                abandoned = bool(announce) and attempt.waiters <= 0 and not attempt.done.is_set()
                if abandoned:
                    attempt.cancel.set()
                if announce:
                    attempt.checks.remove(should_stop)
            if abandoned:
                attempt.done.wait(SIGN_IN_CLOSE_SECONDS)
        if attempt.error is not None:
            if should_stop():  # Stop closed the listener under the flow
                raise SignInCancelled(f"{self.label}: sign-in cancelled") from attempt.error
            if mine and announce:
                log(f"❌ {self.label}: sign-in failed: {attempt.error}")
            raise (SignInFailed if announce else RuntimeError)(str(attempt.error)) from attempt.error
        if mine and announce:
            log(f"✅ {self.label}: signed in, the run continues.")
        return attempt.result

    def _wait(self, attempt: _Attempt, should_stop: Callable[[], bool], log: Optional[Callable[[str], None]]) -> None:
        started = time.monotonic()
        next_note = SIGN_IN_NOTE_SECONDS
        while not attempt.done.wait(SIGN_IN_POLL_SECONDS):
            if should_stop():
                raise SignInCancelled(f"{self.label}: sign-in cancelled")
            waited = time.monotonic() - started
            if log is not None and waited >= next_note:
                next_note += SIGN_IN_NOTE_SECONDS
                left = max(1, round((self.wait_seconds - waited) / 60))
                log(f"⏳ {self.label}: still waiting for the browser sign-in ({left} min left; Stop cancels it).")

    def _start(self, kind: str, attempt: _Attempt, work: Callable[[], Any], should_stop: Callable[[], bool]) -> None:
        thread = threading.Thread(
            target=self._run, args=(kind, attempt, work), daemon=True, name=f"{self.label} {kind}"
        )
        try:
            thread.start()
        except RuntimeError:  # no daemon threads here (a mobile instance's own interpreter)
            attempt.should_stop = should_stop
            self._run(kind, attempt, work)

    def _run(self, kind: str, attempt: _Attempt, work: Callable[[], Any]) -> None:
        _sign_in_local.attempt = attempt
        try:
            attempt.result = work()
        except BaseException as exc:
            attempt.error = exc
        finally:
            _sign_in_local.attempt = None
        if attempt.error is not None and attempt.saved:
            attempt.result, attempt.error = attempt.saved, None
        with self._lock:
            if attempt.error is None:
                if attempt.result:
                    self._failure = None
                if kind == "sign-in":
                    self._signed_in_at = time.monotonic()
            elif kind == "sign-in" and not attempt.stopped():
                self._record_failure(attempt.error)
            self._attempts.pop(kind, None)
        attempt.done.set()


# ===========================================================================
# Pending sign-in storage (mixed into the token stores)
# ===========================================================================

class PendingOAuthMixin:
    """Encrypted pending sign-in next to a token store's file (authgpt's U1 methods).

    Needs ``self._token_file``, ``self._lock`` (an RLock) and ``self._ensure_dir()``,
    which every auth token store has. A saved dict expires after
    :data:`PENDING_OAUTH_MAX_AGE_SECONDS`, or earlier at its own ``expires_at``
    (a device code).
    """

    _pending_label = "OAuth"

    @property
    def pending_oauth_file(self) -> str:
        """Encrypted PKCE verifier/state of an unfinished sign-in, next to the token file."""
        return os.path.splitext(self._token_file)[0] + ".oauth_pending"

    def save_pending_oauth(self, pending: Dict) -> bool:
        """Save a pending sign-in encrypted like the tokens (never as plain text)."""
        path = self.pending_oauth_file
        with self._lock:
            try:
                from token_encryption import encrypt_tokens
                data = encrypt_tokens(dict(pending))
                self._ensure_dir()
                with open(path, "wb") as f:
                    f.write(data)
                if os.name != "nt":
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
                return True
            except Exception as exc:
                logger.warning("⚠️ %s: could not save the pending sign-in (%s)", self._pending_label, type(exc).__name__)
                return False

    def load_pending_oauth(self) -> Optional[Dict]:
        """Return the saved pending sign-in, or None when missing, unreadable or expired."""
        path = self.pending_oauth_file
        with self._lock:
            if not os.path.isfile(path):
                return None
            try:
                with open(path, "rb") as f:
                    data = f.read()
                from token_encryption import decrypt_tokens
                pending = decrypt_tokens(data)
            except Exception as exc:
                logger.warning(
                    "⚠️ %s: discarding unreadable pending sign-in (%s)", self._pending_label, type(exc).__name__
                )
                self.clear_pending_oauth()
                return None
            if not isinstance(pending, dict):
                self.clear_pending_oauth()
                return None
            now = time.time()
            try:
                expired = now - float(pending.get("created_at")) > PENDING_OAUTH_MAX_AGE_SECONDS
            except (TypeError, ValueError):
                expired = True
            expires_at = pending.get("expires_at")
            if not expired and expires_at is not None:
                try:
                    expired = now >= float(expires_at)
                except (TypeError, ValueError):
                    expired = True
            if expired:
                self.clear_pending_oauth()
                return None
            return pending

    def clear_pending_oauth(self) -> None:
        """Forget a pending sign-in."""
        path = self.pending_oauth_file
        with self._lock:
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError as exc:
                logger.warning("Failed to remove pending sign-in file: %s", exc)


# ---------------------------------------------------------------------------
# Private window of the default browser
# ---------------------------------------------------------------------------

#: The default browser's private-window flag, by executable / bundle id / .desktop name (lower case).
#: Chromium browsers (Chrome, Brave, Vivaldi, Chromium) take --incognito, Edge --inprivate, Opera and
#: Opera GX --private, Firefox and its forks -private-window. Safari has none.
PRIVATE_WINDOW_FLAGS = (
    (("msedge", "microsoft-edge", "com.microsoft.edgemac"), "--inprivate"),
    (("opera", "launcher", "com.operasoftware.opera", "com.operasoftware.operagx"), "--private"),
    (("firefox", "librewolf", "waterfox", "org.mozilla.firefox", "io.gitlab.librewolf-community",
      "net.waterfox.waterfox"), "-private-window"),
    (("chrome", "google-chrome", "chromium", "chromium-browser", "brave", "brave-browser", "vivaldi",
      "vivaldi-stable", "com.google.chrome", "org.chromium.chromium", "com.brave.browser",
      "com.vivaldi.vivaldi"), "--incognito"),
)


def _private_flag(name: str, path: str = "") -> Optional[str]:
    """The private-window flag for a browser executable name / bundle id; None when unknown.
    ``launcher.exe`` only counts as Opera when it lives in an Opera folder."""
    key = name.lower()
    if key.endswith(".exe"):
        key = key[:-4]
    if key.endswith(".desktop"):
        key = key[:-8]
    if key == "launcher" and "opera" not in path.lower():
        return None
    for names, flag in PRIVATE_WINDOW_FLAGS:
        if key in names:
            return flag
    return None


def _split_command(command: str) -> List[str]:
    import shlex
    try:
        return shlex.split(command, posix=not sys.platform.startswith("win"))
    except ValueError:
        return []


def _default_browser_windows() -> Optional[List[str]]:
    import winreg
    key = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
        prog_id = winreg.QueryValueEx(handle, "ProgId")[0]
    with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, prog_id + r"\shell\open\command") as handle:
        command = winreg.QueryValueEx(handle, "")[0]
    parts = _split_command(command)
    if not parts:
        return None
    exe = parts[0].strip('"')
    flag = _private_flag(os.path.basename(exe), exe)
    return [exe, flag] if flag and os.path.isfile(exe) else None


def _default_browser_macos() -> Optional[List[str]]:
    import plistlib
    path = os.path.expanduser(
        "~/Library/Preferences/com.apple.LaunchServices/com.apple.launchservices.secure.plist")
    with open(path, "rb") as handle:
        handlers = plistlib.load(handle).get("LSHandlers", [])
    bundle = next((h.get("LSHandlerRoleAll") for h in handlers
                   if h.get("LSHandlerURLScheme") in ("https", "http") and h.get("LSHandlerRoleAll")), None)
    flag = _private_flag(str(bundle or ""))
    # open -n: a new instance, so the flag is not dropped when the browser is already running
    return ["open", "-n", "-b", bundle, "--args", flag] if bundle and flag else None


def _default_browser_linux() -> Optional[List[str]]:
    import shutil
    import subprocess
    desktop = subprocess.run(["xdg-settings", "get", "default-web-browser"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
    flag = _private_flag(desktop)
    if not flag:
        return None
    dirs = [os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")]
    dirs += (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
    for base in dirs:
        entry = os.path.join(base, "applications", desktop)
        if not os.path.isfile(entry):
            continue
        with open(entry, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("Exec="):
                    parts = [p for p in _split_command(line[5:].strip()) if not p.startswith("%")]
                    exe = shutil.which(parts[0]) if parts else None
                    return [exe, flag] if exe else None
    exe = shutil.which(desktop[:-8] if desktop.endswith(".desktop") else desktop)
    return [exe, flag] if exe else None


def _subprocesses_available() -> bool:
    """mobile_runtime.subprocesses_available() (the gate of every process launch); True on desktop
    when the shared module is unavailable."""
    try:
        import mobile_runtime
        return bool(mobile_runtime.subprocesses_available())
    except Exception:
        return not is_mobile()


def private_window_command() -> Optional[List[str]]:
    """The command that opens a URL (appended) in a private window of the default browser, or
    None: Glossarion Mobile, an unknown browser (Safari has no such flag), or no default found."""
    if is_mobile() or not _subprocesses_available():
        return None
    try:
        if sys.platform.startswith("win"):
            return _default_browser_windows()
        if sys.platform == "darwin":
            return _default_browser_macos()
        return _default_browser_linux()
    except Exception as exc:  # registry / plist / xdg missing or unreadable
        logger.debug("No private window command: %s", exc)
        return None


def open_private_window(url: str) -> bool:
    """Open *url* in a private window of the default browser; False when that is not possible
    (the caller then opens it normally)."""
    command = private_window_command()
    if not command:
        return False
    import subprocess
    try:
        subprocess.Popen(command + [url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True)
        return True
    except OSError as exc:
        logger.debug("Private window failed (%s): %s", command[0], exc)
        return False
