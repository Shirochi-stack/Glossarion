"""DeepSeek web chat through a dedicated, persistent Chrome/Edge profile.

Login takes place on DeepSeek's own site (including its Google login option).
Credentials never leave the browser profile. This is a desktop web-session route,
not the paid DeepSeek API. Every completion uses a new chat and a fresh proof.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager

import browser_driver
import cdp_browser
import mobile_runtime
import oauth_session

BASE_URL = "https://chat.deepseek.com"
POW_WORKER_URL = "https://fe-static.deepseek.com/chat/static/76608.8f2a9fa413.js"
_cancel = threading.Event()
_login_gate = threading.Lock()
LOGIN_TIMEOUT_SECONDS = 300
#: Remembers a run's failed login: its other requests fail with it instead of each opening the window again.
_shared_login = oauth_session.SharedSignIn("AuthDS", wait_seconds=LOGIN_TIMEOUT_SECONDS)
# A muted account fails every chat until DeepSeek lifts the mute: remembered for the session,
# so later requests fail at once instead of opening DeepSeek again.
_muted = {"until": 0.0, "message": ""}
_login_generation = 0


class AuthDSError(RuntimeError):
    def __init__(self, message, error_type="api_error", retry_after=None):
        super().__init__(message)
        self.error_type = error_type
        # seconds the limit lasts; math.inf for an account mute (a key pool rests it for the session)
        self.retry_after = retry_after


def cancel_stream():
    _cancel.set()
    browser_driver.cancel_pages(BROWSER_OWNER)


def reset_cancel():
    _cancel.clear()


def _check(cancel_check=None):
    if _cancel.is_set() or (cancel_check and cancel_check()):
        raise AuthDSError("AuthDS: translation stopped by user", "cancelled")


def profile_dir():
    return Path(os.environ.get("AUTHDS_PROFILE_DIR") or
                (Path.home() / ".glossarion" / "authds_browser"))


def has_session():
    # A hint only: the server is always checked before sending a chapter.
    return (profile_dir() / ".signed_in").exists()


#: Seconds a hidden in-app page (Glossarion Mobile) is given to show the saved DeepSeek session before a
#: request says it is not signed in, and the default for the Accounts / Welcome sign-in check.
DRIVER_SESSION_SECONDS = 20.0
DRIVER_CHECK_SECONDS = 10.0
#: Seconds a mobile "not signed in" answer is remembered: the next chapters of a job fail at once instead
#: of opening a hidden DeepSeek page each. A sign-in check that finds a session forgets it.
NO_SESSION_SECONDS = 60.0
_no_session = {"at": None}


def _mark_session(present):
    """The ``.signed_in`` hint: written (its folder too: on Glossarion Mobile no browser profile creates
    it) when a DeepSeek session was seen, removed when none was."""
    marker = profile_dir() / ".signed_in"
    if present:
        _no_session["at"] = None
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch(mode=0o600)
    else:
        marker.unlink(missing_ok=True)


def _not_signed_in_error():
    return AuthDSError(f"AuthDS: not signed in. {MOBILE_SIGN_IN_HINT}", "auth_error")


def _driver_token_present(page, cancel_check=None, timeout=None):
    """Whether a hidden in-app page shows a DeepSeek session within ``timeout`` seconds (default
    ``DRIVER_SESSION_SECONDS``). Asked again until then: the page's first answer can be late (None) or
    come before the site has read its storage."""
    deadline = time.monotonic() + float(DRIVER_SESSION_SECONDS if timeout is None else timeout)
    while True:
        _check(cancel_check)
        try:
            if page.evaluate(_TOKEN_PRESENT):
                return True
        except AuthDSError as exc:
            if exc.error_type == "cancelled":
                raise
        if time.monotonic() >= deadline:
            return False
        time.sleep(.3)


def _browser_binary():
    found = cdp_browser.ensure_browser_binary(
        "AUTHDS_BROWSER_BINARY", lambda message: AuthDSError(message, "config_error"), "DeepSeek (authds/)")
    if found:
        return found
    raise AuthDSError(f"AuthDS needs a browser ({cdp_browser.BROWSER_NAMES}) installed. You can also set "
                      "AUTHDS_BROWSER_BINARY.", "config_error")

class _Page(cdp_browser.CdpPage):
    command_failed = "AuthDS browser command failed."
    command_timed_out = "AuthDS browser command timed out."
    script_failed = "AuthDS browser script failed. Reload DeepSeek and sign in again."

    def check(self, cancel_check):
        _check(cancel_check)

    def error(self, message, error_type):
        return AuthDSError(message, error_type)

#: browser_driver page owner (Glossarion Mobile's in-app WebView): cancel_stream() closes only these pages.
BROWSER_OWNER = "authds"
#: Where the mobile app's own sign-in page is (its DeepSeek sign-in opens chat.deepseek.com in a
#: visible in-app WebView; the hidden pages that translate share that WebView storage).
MOBILE_SIGN_IN_HINT = "Sign in to DeepSeek in Settings › Accounts › DeepSeek first."


class _DriverPage:
    """A ``browser_driver`` page (Glossarion Mobile's hidden WebView) with the CDP page's ``evaluate``.
    It has no ``call``: worker discovery falls back to the known proof-worker asset."""

    driver = True

    def __init__(self, page):
        self.page = page

    def evaluate(self, expression):
        try:
            return self.page.run_js(expression, 30000)
        except browser_driver.BrowserCancelled as exc:
            raise AuthDSError("AuthDS: translation stopped by user", "cancelled") from exc
        except Exception as exc:
            raise AuthDSError("AuthDS browser script failed. Reload DeepSeek and sign in again.",
                              "browser_error") from exc

    def hook_lost(self):
        """True when the page's reply state (``window.__glossarionDS``) is gone: a new document, or a
        renderer that stopped (``renderer_gone``). A None from ``evaluate`` does not say so: the in-app
        browser also gives None when an answer was late. None: no answer again (no proof either)."""
        if getattr(self.page, "renderer_gone", False) is True:
            return True
        try:
            return self.page.run_js("!window.__glossarionDS", 10000)
        except browser_driver.BrowserCancelled as exc:
            raise AuthDSError("AuthDS: translation stopped by user", "cancelled") from exc
        except Exception:
            return None

    def content_suspended(self):
        """True while the system suspends the page by design (iOS, Glossarion off screen): the reply
        poll's ``browser_driver.ReplyWatch`` does not count that time."""
        return browser_driver.content_suspended(self.page)


@contextmanager
def _driver_page(cancel_check=None):
    """A DeepSeek page of the registered browser driver, loaded and ready (mobile; no subprocess)."""
    try:
        driver = browser_driver.require_driver("AuthDS")
    except browser_driver.BrowserUnavailable as exc:
        raise AuthDSError("AuthDS needs an in-app browser here (Glossarion Mobile) or the desktop app with "
                          "Chrome/Edge.", "config_error") from exc

    def cancelled():
        return _cancel.is_set() or bool(cancel_check and cancel_check())

    page = driver.open_page(owner=BROWSER_OWNER, cancel_check=cancelled)
    try:
        page.load(BASE_URL)
        wrapped = _DriverPage(page)
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            _check(cancel_check)
            try:
                if wrapped.evaluate("document.readyState !== 'loading' && location.origin === 'https://chat.deepseek.com'"):
                    break
            except AuthDSError as exc:
                if exc.error_type == "cancelled":
                    raise
            time.sleep(.3)
        else:
            raise AuthDSError("DeepSeek page did not finish loading. Check your connection and try again.",
                              "browser_error")
        yield wrapped
    finally:
        page.close()


def driver_session_present(cancel_check=None, timeout=None):
    """Mobile sign-in check: whether the in-app WebView storage holds a DeepSeek session within ``timeout``
    seconds (default ``DRIVER_CHECK_SECONDS``); marks it, so Accounts and the translate route agree."""
    with _driver_page(cancel_check) as page:
        present = _driver_token_present(page, cancel_check,
                                        DRIVER_CHECK_SECONDS if timeout is None else timeout)
    _mark_session(present)
    return present


_READY = "document.readyState !== 'loading' && location.origin === 'https://chat.deepseek.com'"
_NOT_LOADED = "DeepSeek page did not finish loading. Check your connection and try again."


def _launch_ready(page, cancel_check):
    # navigation may destroy the old JS context
    cdp_browser.wait_until(page, _READY, timeout=30, check=_check, error=AuthDSError, message=_NOT_LOADED,
                           cancel_check=cancel_check, tolerate=("browser_error", "timeout", "api_error"))


@contextmanager
def _launch_browser(*, visible=False, cancel_check=None):
    if browser_driver.use_driver("AUTHDS_MODE"):
        # Glossarion Mobile: the in-app WebView driver (no Chrome/Edge process); its sign-in is the app's.
        with _driver_page(cancel_check) as page:
            yield page
        return
    # Keep the process-spawn gate in the same function for the mobile collector.
    if not mobile_runtime.subprocesses_available():
        raise AuthDSError("AuthDS web login currently needs the desktop app and Chrome/Edge. On mobile, use deepseek/ with an API key.", "config_error")
    with cdp_browser.launch(
            binary=_browser_binary(), profile=profile_dir(), start_url=BASE_URL, ready=_launch_ready,
            page_factory=lambda url, check: _Page(url, check), check=_check, error=AuthDSError,
            closed_message="AuthDS browser closed. Close any other AuthDS login window and try again.",
            connect_message="AuthDS could not connect to its browser.", visible=visible,
            # Remote debugging sets navigator.webdriver, which makes DeepSeek's captcha always fail.
            extra_args=("--disable-blink-features=AutomationControlled",),
            cancel_check=cancel_check) as page:
        yield page


def _tab_ready(page, cancel_check):
    cdp_browser.wait_until(page, _READY, timeout=30, check=_check, error=AuthDSError, message=_NOT_LOADED,
                           cancel_check=cancel_check)


_LEASES = cdp_browser.BrowserLeases(
    launch=lambda **kwargs: _launch_browser(**kwargs), page_factory=lambda url, check: _Page(url, check),
    check=_check, url=BASE_URL, ready=_tab_ready)
_gate = _LEASES.gate


@contextmanager
def _open_browser(*, visible=False, cancel_check=None, interactive=False):
    """Lease an independent tab; only browser/profile management is serialized."""
    if browser_driver.use_driver("AUTHDS_MODE") or not mobile_runtime.subprocesses_available():
        with _launch_browser(visible=visible, cancel_check=cancel_check) as page:
            yield page
        return
    if interactive:
        with _LEASES.open_interactive(cancel_check) as page:
            yield page
        return
    with _LEASES.open(visible=visible, cancel_check=cancel_check) as page:
        yield page


def _serialized(cancel_check=None, gate=None):
    # Serialize profile startup and control commands, never completion streams.
    return _LEASES.serialized(cancel_check, gate)

_TOKEN_PRESENT = """(() => {
 if (location.origin !== 'https://chat.deepseek.com') return false;
 const raw = localStorage.getItem('userToken'); if (!raw) return false;
 try { const t = JSON.parse(raw); return !!(typeof t === 'string' ? t : t && t.value); }
 catch (_) { return !!raw; }
})()"""


def _desktop_login_token_present(page, cancel_check):
    def token_present(target):
        try:
            return bool(target.evaluate(_TOKEN_PRESENT))
        except AuthDSError as exc:
            if exc.error_type not in ("browser_error", "timeout"):
                raise
            return False  # Redirects can replace the JS context.

    if token_present(page):
        return True

    # The login may return to DeepSeek in another tab or a Google sign-in popup.
    debugger_url = getattr(page, "debugger_url", None)
    if not debugger_url:
        return False
    try:
        targets = page.call("Target.getTargets", timeout=2).get("targetInfos", [])
    except AuthDSError as exc:
        if exc.error_type not in ("browser_error", "timeout"):
            raise
        return False
    from urllib.parse import urlsplit

    endpoint, current_id = debugger_url.rsplit("/", 1)
    for target in targets:
        target_id = target.get("targetId")
        url = urlsplit(target.get("url", ""))
        if (
            target.get("type") != "page" or not target_id or target_id == current_id
            or url.scheme != "https" or url.netloc != "chat.deepseek.com"
        ):
            continue
        import websocket
        try:
            other_page = _Page(f"{endpoint}/{target_id}", cancel_check)
        except (OSError, websocket.WebSocketException):
            continue  # The popup closed between listing it and connecting.
        try:
            if token_present(other_page):
                return True
        except (OSError, websocket.WebSocketException):
            continue
        finally:
            other_page.ws.close()
    return False


def _raise_if_login_failed():
    try:
        _shared_login.raise_if_failed()
    except oauth_session.SignInFailed as exc:
        raise AuthDSError(str(exc), "auth_error") from exc


def _wait_login(page, log_fn, cancel_check=None, timeout=LOGIN_TIMEOUT_SECONDS):
    if getattr(page, "driver", False):
        # a hidden in-app page cannot show DeepSeek's login: only an existing session counts
        if _driver_token_present(page, cancel_check):
            _mark_session(True)
            return
        _mark_session(False)
        _no_session["at"] = time.monotonic()
        raise _not_signed_in_error()
    log_fn("AuthDS: Sign in on the DeepSeek browser window. You can choose Continue with Google; Glossarion does not receive your Google password. "
           f"It waits up to {max(1, round(timeout / 60))} minutes for it; Stop cancels it.")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _check(cancel_check)
        if _desktop_login_token_present(page, cancel_check):
            _mark_session(True)
            _shared_login.forget_failure()
            return
        time.sleep(.5)
    error = AuthDSError("AuthDS login timed out. Select DeepSeek Login and try again.", "auth_error")
    _shared_login.record_failure(error)
    raise error


def login(log_fn=print, cancel_check=None):
    global _login_generation
    with _open_browser(visible=True, cancel_check=cancel_check, interactive=True) as page:
        with _serialized(cancel_check, _login_gate):
            _wait_login(page, log_fn, cancel_check)
            _login_generation += 1
    log_fn("AuthDS: Browser session saved.")


def logout(cancel_check=None):
    """Forget the saved DeepSeek session: drop the page token in the profile and the marker."""
    (profile_dir() / ".signed_in").unlink(missing_ok=True)
    with _open_browser(visible=False, cancel_check=cancel_check) as page:
        with _serialized(cancel_check, _login_gate):
            page.evaluate("(() => {if (location.origin === 'https://chat.deepseek.com') localStorage.removeItem('userToken'); return true;})()")


def _clear_page_token(page):
    # An expired token remains in localStorage. Remove it before interactive
    # re-login, otherwise the presence check would close the window immediately.
    (profile_dir() / ".signed_in").unlink(missing_ok=True)
    page.evaluate("(() => {if (location.origin === 'https://chat.deepseek.com') {localStorage.removeItem('userToken'); location.reload();} return true;})()")


def resolve_model(model):
    name = re.sub(r"^authds/", "", str(model).lower()).strip()
    choices = {"flash": ("default", False), "auto": ("default", False), "pro": ("expert", False),
               "flash-thinking": ("default", True), "pro-thinking": ("expert", True),
               "deepseek-chat": ("default", False), "deepseek-reasoner": ("default", True)}
    if name not in choices:
        raise AuthDSError(f"Unknown AuthDS model '{name}'. Choose flash, pro, flash-thinking, or pro-thinking.", "config_error")
    return choices[name]


_IMAGE_TYPES = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp", "image/gif": "gif"}


def _image(part, error, label, index):
    """``{mime, b64, name}`` of an OpenAI-style ``image_url`` part holding a base64 data URI."""
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    match = re.match(r"data:([\w/+.-]+);base64,(.+)", str(url or ""), re.S)
    if not match or match.group(1).lower() not in _IMAGE_TYPES:
        raise error(f"{label} can only send PNG, JPEG, WebP or GIF images given as data URLs.", "config_error")
    mime = match.group(1).lower()
    return {"mime": mime, "b64": re.sub(r"\s+", "", match.group(2)), "name": f"image{index}.{_IMAGE_TYPES[mime]}"}


def build_prompt(messages, error=AuthDSError, label="AuthDS", images=None):
    """One web-chat prompt from chat messages, keeping each role as a ``[role]`` header.

    Messages may carry OpenAI-style parts (``text`` / ``image_url``); with an ``images`` list the
    images are collected into it (the route uploads them), otherwise they are refused."""
    parts = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, list):
            texts = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if isinstance(part, str):
                    texts.append(part)
                elif kind == "text":
                    texts.append(str(part.get("text") or ""))
                elif kind == "image_url" and images is not None:
                    images.append(_image(part, error, label, len(images) + 1))
                else:
                    raise error(f"{label} currently supports text and images only.", "config_error")
            content = "\n".join(text for text in texts if text)
        elif not isinstance(content, str):
            raise error(f"{label} currently supports text messages only.", "config_error")
        # the same text twice (image requests send their prompt as system and user text) is sent once
        if content and content.strip() not in {text.strip() for _role, text in parts}:
            parts.append((message.get('role', 'user'), content))
    if not parts and not images:
        raise error(f"{label} cannot send an empty prompt.", "config_error")
    if len(parts) == 1:  # one message needs no role header
        return parts[0][1]
    return "\n\n".join(f"[{role}]\n{text}" for role, text in parts)


class StreamParser:
    """Incremental SSE parser; thinking is never mistaken for translated output."""
    def __init__(self):
        self.buffer = ""
        self.fragments = {}
        self.path = ""
        self.operation = "SET"
        self.content = ""
        self.reasoning = ""
        self.tokens = None
        self.finished = False
        self.on_thinking = None  # optional callback for live thinking text

    def feed(self, text):
        self.buffer = (self.buffer + text).replace("\r\n", "\n")
        while "\n\n" in self.buffer:
            frame, self.buffer = self.buffer.split("\n\n", 1)
            event = ""
            values = []
            for line in frame.splitlines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    values.append(line[5:].lstrip())
            data = "\n".join(values)
            if event in ("close", "finish") or data == "[DONE]":
                self.finished = True
                continue
            if not data:
                continue
            try:
                payload = json.loads(data)
            except ValueError as exc:
                raise AuthDSError("AuthDS returned an invalid stream frame.") from exc
            if not isinstance(payload, dict):
                raise AuthDSError("AuthDS returned an invalid stream payload.")
            if event == "error" or payload.get("error") or payload.get("code", 0) != 0:
                raise AuthDSError("AuthDS rejected the chat request. Check your session or account limits.")
            if event in ("ready", "title"):
                continue
            if "p" in payload:
                self.path = str(payload["p"]).strip("/")
                self.operation = "SET"
            if "o" in payload:
                self.operation = payload["o"]
            value = payload.get("v")
            if isinstance(value, str) and "p" not in payload and self.path in ("", "response/fragments"):
                # Older streams send an implicit append to the latest fragment.
                self._patch("response/fragments/-1/content", "APPEND", value)
            else:
                self._patch(self.path, self.operation, value)

        previous_content, previous_reasoning = self.content, self.reasoning
        self.content = self._channel_text("RESPONSE")
        self.reasoning = self._channel_text("THINK")
        if self.on_thinking and self.reasoning.startswith(previous_reasoning):
            delta = self.reasoning[len(previous_reasoning):]
            if delta:
                self.on_thinking(delta)
        if self.content.startswith(previous_content):
            delta = self.content[len(previous_content):]
            return [delta] if delta else []
        return []

    def _channel_text(self, channel):
        return "".join(
            fragment["content"] for _, fragment in sorted(self.fragments.items())
            if fragment.get("type") == channel and isinstance(fragment.get("content"), str)
        )

    def _patch(self, path, operation, value):
        if operation == "BATCH" and isinstance(value, list):
            for patch in value:
                if isinstance(patch, dict) and isinstance(patch.get("p"), str):
                    child_path = "/".join(part for part in (path, patch["p"].strip("/")) if part)
                    self._patch(child_path, patch.get("o", "SET"), patch.get("v"))
            return

        response = None
        if isinstance(value, dict):
            response = value if path == "response" and "response" not in value else value.get("response")
        if isinstance(response, dict):
            self._patch("response/fragments", "SET", response.get("fragments"))
            self.tokens = response.get("accumulated_token_usage", self.tokens)
            if response.get("status") in ("FINISHED", "finished"):
                self.finished = True
        elif path == "response/fragments" and isinstance(value, list):
            if operation == "SET":
                self.fragments.clear()
            start = max(self.fragments, default=-1) + 1
            for index, fragment in enumerate(value, start):
                if isinstance(fragment, dict):
                    self.fragments[index] = dict(fragment)
        elif match := re.fullmatch(r"response/fragments/(-?\d+)(?:/(type|content))?", path):
            index = int(match[1])
            if index < 0:
                index += max(self.fragments, default=-1) + 1
            if index < 0:
                return
            field = match[2]
            if field is None and isinstance(value, dict):
                self.fragments[index] = dict(value)
            elif field and isinstance(value, str):
                fragment = self.fragments.setdefault(index, {})
                if field == "content" and operation == "APPEND":
                    value = str(fragment.get(field) or "") + value
                fragment[field] = value
        elif path == "response/accumulated_token_usage":
            self.tokens = value
        elif path == "response/status" and value in ("FINISHED", "finished"):
            self.finished = True


# Async work stays in the authenticated origin; polling drains a bounded chunk queue.
# The site-provided proof worker supplies its current hash implementation.
_START_SCRIPT = r"""(() => {
 const cfg = __CONFIG__;
 const state = window.__glossarionDS = {chunks:[], done:false, error:null, status:0};
 const controller = new AbortController(); state.abort = () => controller.abort();
 (async () => {
  const raw = localStorage.getItem('userToken'); let token = raw;
  try {const t=JSON.parse(raw); token=typeof t==='string'?t:t.value;} catch (_) {}
  if (!token) { state.status=401; throw Error('Sign in again'); }
  const headers = {'authorization':'Bearer '+token,'content-type':'application/json',
   'x-client-platform':'web','x-client-version':'2.2.0','x-client-locale':'en_US',
   'x-client-bundle-id':'com.deepseek.chat'};
  async function post(path, body) {
   const r=await fetch(path,{method:'POST',headers,body:JSON.stringify(body),signal:controller.signal});
   state.status=r.status;
   if (!r.ok) throw Error('HTTP '+r.status);
   const j=await r.json();
   if(j.code!==0 || j.data?.biz_code!==0) {
    const detail=String(j.msg || '')+' '+String(j.data?.biz_msg || '');
    if(/login|token|unauthorized|expired|登录|令牌/i.test(detail)) state.status=401;
    throw Error('Request rejected by DeepSeek');
   }
   return j.data.biz_data;
  }
  // A muted account (DeepSeek's limit after too many requests) fails every chat: say so up front.
  try {
   const me=await fetch('/api/v0/users/current',{headers,signal:controller.signal});
   const chat=me.ok ? (await me.json()).data?.biz_data?.chat : null;
   if(chat && chat.is_muted){
    state.status=429;
    if(chat.mute_until) state.retryAfter=Math.max(60, Math.ceil(chat.mute_until - Date.now()/1000));
    const until=chat.mute_until ? new Date(chat.mute_until*1000).toLocaleString() : 'later';
    throw Error('DeepSeek has muted this account until '+until+' (too many requests). Try again then.');
   }
  } catch(e) { if(state.status===429 || e.name==='AbortError') throw e; }
  const target='/api/v0/chat/completion', uploadTarget='/api/v0/file/upload_file';
  let workerSource=null;
  // Each completion and each upload needs its own proof of work for its path.
  async function proofFor(path) {
   const {challenge}=await post('/api/v0/chat/create_pow_challenge',{target_path:path});
   if(workerSource===null){
    const workerResponse=await fetch(cfg.worker || cfg.fallbackWorker, {signal:controller.signal});
    if(!workerResponse.ok) throw Error('Proof worker unavailable; update AUTHDS_POW_WORKER_URL');
    workerSource=await workerResponse.text();
   }
   const workerURL=URL.createObjectURL(new Blob([workerSource],{type:'application/javascript'}));
   const worker=new Worker(workerURL);
   let answer;
   try { answer=await new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(Error('Proof timed out')),120000);
    controller.signal.addEventListener('abort',()=>{clearTimeout(timer);reject(Error('Cancelled'));},{once:true});
    worker.onerror=()=>{clearTimeout(timer);reject(Error('Proof worker failed'));};
    worker.onmessage=e=>{clearTimeout(timer);
     if(e.data?.type==='pow-answer' && e.data.answer) resolve(e.data.answer);
     else reject(Error('Invalid proof response'));};
    worker.postMessage({type:'pow-challenge',challenge:{...challenge,expireAt:challenge.expire_at}});
   }); } finally {worker.terminate();URL.revokeObjectURL(workerURL);}
   const proof={algorithm:answer.algorithm,challenge:answer.challenge,salt:answer.salt,
    answer:answer.answer,signature:answer.signature,target_path:path};
   let binary=''; for(const byte of new TextEncoder().encode(JSON.stringify(proof))) binary+=String.fromCharCode(byte);
   return btoa(binary);
  }
  // Images: uploaded like the site's own attach button, then referenced by the completion
  // once DeepSeek has processed them.
  const fileIds=[];
  for(const image of cfg.images || []){
   const raw=atob(image.b64), bytes=new Uint8Array(raw.length);
   for(let i=0;i<raw.length;i++) bytes[i]=raw.charCodeAt(i);
   const form=new FormData(); form.append('file',new Blob([bytes],{type:image.mime}),image.name);
   const uploadHeaders={...headers,'x-ds-pow-response':await proofFor(uploadTarget),
    'x-thinking-enabled':cfg.thinking?'1':'0','x-model-type':cfg.model,'x-file-size':String(bytes.length)};
   delete uploadHeaders['content-type'];
   const uploaded=await fetch(uploadTarget,{method:'POST',headers:uploadHeaders,body:form,signal:controller.signal});
   state.status=uploaded.status;
   if(!uploaded.ok) throw Error('Image upload failed: HTTP '+uploaded.status);
   const u=await uploaded.json();
   if(u.code!==0 || u.data?.biz_code!==0) throw Error('DeepSeek refused the image: '+String(u.data?.biz_msg || u.msg || ''));
   const id=u.data.biz_data.id;
   const {'content-type':_ignored,...readHeaders}=headers;
   for(let attempt=0;;attempt++){
    const f=await fetch('/api/v0/file/fetch_files?file_ids='+encodeURIComponent(id),{headers:readHeaders,signal:controller.signal});
    const file=(await f.json()).data?.biz_data?.files?.[0];
    if(file && file.status==='SUCCESS') break;
    if(file && /FAIL|ERROR|EMPTY|UNSUPPORTED/i.test(String(file.status))) throw Error('DeepSeek could not read the image ('+file.status+')');
    if(attempt>=120) throw Error('DeepSeek took too long to process the image');
    await new Promise(r=>setTimeout(r,1000));
   }
   fileIds.push(id);
  }
  const session=await post('/api/v0/chat_session/create',{});
  headers['x-ds-pow-response']=await proofFor(target);
  const response=await fetch(target,{method:'POST',headers,signal:controller.signal,body:JSON.stringify({
   chat_session_id:session.chat_session.id,parent_message_id:null,model_type:cfg.model,
   prompt:cfg.prompt,ref_file_ids:fileIds,thinking_enabled:cfg.thinking,search_enabled:false,action:null,preempt:false})});
  state.status=response.status;
  if(!response.ok) throw Error('HTTP '+response.status);
  const reader=response.body.getReader(), decoder=new TextDecoder();
  while(true){const {done,value}=await reader.read();if(done)break;
   state.chunks.push(decoder.decode(value,{stream:true}));
   while(state.chunks.length>32){await new Promise(r=>setTimeout(r,50));if(controller.signal.aborted)throw Error('Cancelled');}}
  state.chunks.push(decoder.decode());
 })().catch(e=>{state.error=e.message;}).finally(()=>{state.done=true;});
 return true;
})()"""


def _discover_worker(page):
    """Read worker targets after login without modifying the page's Worker API."""
    from urllib.parse import urlparse
    call = getattr(page, "call", None)
    if not callable(call):
        return None
    try:
        targets = call("Target.getTargets").get("targetInfos", [])
    except AuthDSError as exc:
        if exc.error_type == "cancelled":
            raise
        return None
    for target in targets:
        if target.get("type") not in ("worker", "shared_worker"):
            continue
        url = target.get("url", "")
        parsed = urlparse(url)
        if (parsed.scheme == "https" and
                parsed.hostname in ("chat.deepseek.com", "fe-static.deepseek.com") and
                parsed.path.startswith("/chat/static/") and parsed.path.endswith(".js")):
            return url
    return None


#: The reply poll. ``paused``: milliseconds a 0 ms probe timer has been waiting to run (0 once it ran); a
#: page whose timers stopped (Android froze it as a hidden page) answers scripts but never runs it.
_POLL = ("(() => {const s=window.__glossarionDS; if(!s) return null; const now=Date.now();"
         " if(!s.probeAt){s.probeAt=now; setTimeout(()=>{s.probeAt=0;},0);}"
         " return {chunks:s.chunks.splice(0),done:s.done,error:s.error,status:s.status,retryAfter:s.retryAfter||null,"
         "paused:s.probeAt?now-s.probeAt:0};})()")


def _complete(page, model, messages, timeout, cancel_check, on_delta, before_send_callback, on_thinking=None, *,
              log_fn=None):
    model_type, thinking = resolve_model(model)
    images = []
    cfg = {"model": model_type, "thinking": thinking, "prompt": build_prompt(messages, images=images),
           "images": images,
           "worker": os.environ.get("AUTHDS_POW_WORKER_URL") or _discover_worker(page),
           "fallbackWorker": POW_WORKER_URL}
    if before_send_callback:
        before_send_callback()
    page.evaluate(_START_SCRIPT.replace("__CONFIG__", json.dumps(cfg)))
    parser = StreamParser()
    parser.on_thinking = on_thinking
    deadline = time.monotonic() + timeout
    # Glossarion Mobile's in-app page: one that stopped answering or running fails the request
    # (browser_driver.ReplyWatch), except while the system suspends it by design (iOS in the background).
    watch = browser_driver.ReplyWatch(getattr(page, "driver", False) is True, route="AuthDS", site="DeepSeek",
                                      host="chat.deepseek.com", error=AuthDSError, log_fn=log_fn,
                                      hidden=getattr(page, "content_suspended", None))
    try:
        while time.monotonic() < deadline:
            _check(cancel_check)
            asked = watch.poll_started()
            state = page.evaluate(_POLL)
            if not state:
                # Desktop: no reply state means a new document. The in-app browser also answers None
                # when an answer was late, so there the page is asked whether the state is gone.
                probe = getattr(page, "hook_lost", None)
                if probe is None or probe() is True:
                    raise AuthDSError("AuthDS page was reloaded during translation.", "browser_error")
                watch.unanswered(asked)  # an in-app page that never answers fails the request
                time.sleep(.3)
                continue
            if state.get("error"):
                status = state.get("status", 0)
                kind = "auth_error" if status == 401 else "access_denied" if status == 403 else "rate_limit" if status == 429 else "api_error"
                # No server bodies, tokens, or browser state are included in logs.
                if state.get("retryAfter"):
                    _muted.update(until=time.time() + float(state["retryAfter"]), message=f"AuthDS: {state['error']}")
                raise AuthDSError(f"AuthDS: {state['error']}", kind,
                                  retry_after=math.inf if state.get("retryAfter") else None)
            for chunk in state.get("chunks", []):
                for delta in parser.feed(chunk):
                    if on_delta:
                        on_delta(delta)
            if state.get("done"):
                for delta in parser.feed("\n\n"):
                    if on_delta:
                        on_delta(delta)
                if not parser.finished:
                    raise AuthDSError("AuthDS stream ended before its completion marker. Partial translation discarded.")
                if not parser.content.strip():
                    raise AuthDSError("AuthDS returned no answer text. Thinking text was excluded.")
                return {"content": parser.content, "reasoning_content": parser.reasoning,
                        "finish_reason": "stop", "usage": {"total_tokens": parser.tokens} if parser.tokens is not None else None}
            watch.answered(asked, paused=state.get("paused"), data=bool(state.get("chunks")), streaming=True)
            time.sleep(.1)
        raise AuthDSError("AuthDS translation timed out; partial translation discarded.", "timeout")
    finally:
        try:
            page.evaluate("window.__glossarionDS?.abort()")
        except Exception:
            pass


def send_chat_completion(*, messages, model="flash", timeout=300, log_fn=print,
                         cancel_check=None, on_delta=None, before_send_callback=None, on_thinking=None):
    global _login_generation
    resolve_model(model)
    build_prompt(messages, images=[])
    if time.time() < _muted["until"]:
        raise AuthDSError(_muted["message"], "rate_limit", retry_after=math.inf)
    # Glossarion Mobile, found signed out a moment ago: fail at once (it cannot show DeepSeek's login).
    missing_since = _no_session["at"]
    if (missing_since is not None and time.monotonic() - missing_since < NO_SESSION_SECONDS
            and not has_session() and browser_driver.use_driver("AUTHDS_MODE")):
        raise _not_signed_in_error()
    login_generation = _login_generation
    # Try the saved session once, then permit an interactive re-login once.
    for attempt in range(2):
        visible = not has_session() or attempt == 1
        if visible:
            _raise_if_login_failed()  # before another window opens
        with _open_browser(visible=visible, cancel_check=cancel_check) as page:
            if visible:
                with _serialized(cancel_check, _login_gate):
                    _raise_if_login_failed()  # the request before this one waited in vain
                    if attempt and _login_generation == login_generation and not getattr(page, "driver", False):
                        _clear_page_token(page)
                    _wait_login(page, log_fn, cancel_check)
                    _login_generation += 1
                    login_generation = _login_generation
            else:
                # Wait for the initial document load without opening a login window.
                deadline = time.monotonic() + 20
                while not page.evaluate(_TOKEN_PRESENT) and time.monotonic() < deadline:
                    _check(cancel_check)
                    time.sleep(.2)
            # The in-app page's reply watch logs its "⏳" stall notice (desktop: the call as before).
            watch_log = {"log_fn": log_fn} if getattr(page, "driver", False) is True else {}
            try:
                return _complete(page, model, messages, float(timeout), cancel_check, on_delta, before_send_callback,
                                 on_thinking, **watch_log)
            except AuthDSError as exc:
                if exc.error_type != "auth_error" or attempt:
                    raise
                with _serialized(cancel_check, _login_gate):
                    if _login_generation == login_generation:
                        (profile_dir() / ".signed_in").unlink(missing_ok=True)
                log_fn("AuthDS: Session expired. Opening DeepSeek login again.")
    raise AuthDSError("AuthDS login failed.", "auth_error")


if __name__ == "__main__":
    login()
