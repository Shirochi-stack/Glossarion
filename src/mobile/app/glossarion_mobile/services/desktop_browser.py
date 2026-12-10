"""A Chrome / Edge based ``browser_driver`` for Flet Mini desktops that have no embeddable WebView.

``authnd/`` (NVIDIA Build's hCaptcha token) and ``search/gemini`` (google.com AI Mode) run in QtWebEngine on the
PySide desktop app. Flet Mini has no Qt. Where the client embeds a WebView (the Windows build's WebView2, macOS)
``services.webview_bridge`` registers hidden WebView pages as the driver. Where it does not (Linux, a ``flet run``
window) this module registers the same driver contract on the desktop's own Chrome / Edge: every page is a tab of one
headless browser process driven over the DevTools protocol by ``cdp_browser`` (the plumbing the PySide app's
DeepSeek, ChatGPT and Google logins already use), so those routes work there too. The routes keep their own flows and
scripts (``authnd_auth._mint_captcha_token_flow``, ``gemini_free._submit_ai_mode_request``); only the page
operations come from here (``browser_driver`` module docstring: the page contract).

Without Chrome or Edge nothing is registered and :func:`unavailable_reason` says what to install.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import browser_driver
import cdp_browser

from glossarion_mobile.services.platform_caps import DESKTOP_DRIVER_NAME

log = logging.getLogger("glossarion.desktop_browser")

__all__ = ["DesktopBrowserDriver", "DesktopBrowserError", "DesktopPage", "install", "unavailable_reason"]

BROWSER_ENV = "GLOSSARION_DESKTOP_BROWSER_BINARY"
PROFILE_ENV = "GLOSSARION_DESKTOP_BROWSER_DIR"
NO_BROWSER = (f"This route opens a web page in a browser, and no {cdp_browser.BROWSER_NAMES} was found on this "
              "computer (Glossarion's own browser download has no build for it). Install one of them (or set "
              f"{BROWSER_ENV} to its executable) and restart Glossarion. API keys and local models work without it.")
SCRIPT_SECONDS = 15.0
WAIT_SLICE = 0.05
SETTLE_EVERY = 0.1


class DesktopBrowserError(RuntimeError):
    def __init__(self, message: str, error_type: str = "browser_error") -> None:
        super().__init__(message)
        self.error_type = error_type


def _error(message: str, error_type: str = "browser_error") -> DesktopBrowserError:
    return DesktopBrowserError(message, error_type)


def _check(cancel_check: Optional[Callable[[], bool]] = None) -> None:
    if cancel_check is not None and cancel_check():
        raise browser_driver.BrowserCancelled()


class _RawPage(cdp_browser.CdpPage):
    command_failed = "The desktop browser rejected a command."
    command_timed_out = "The desktop browser did not answer in time."
    script_failed = "The desktop browser's page script failed."

    def check(self, cancel_check):
        _check(cancel_check)

    def error(self, message, error_type):
        return _error(message, error_type)


def unavailable_reason() -> str:
    """"" when a browser is found or Glossarion's own (``chrome_for_testing``) can be downloaded here, else
    :data:`NO_BROWSER`."""
    return "" if cdp_browser.browser_obtainable(BROWSER_ENV) else NO_BROWSER


def profile_dir() -> Path:
    """The browser profile of the hidden pages (their own: no login of the user's is kept there)."""
    return Path(os.environ.get(PROFILE_ENV) or (Path.home() / ".glossarion" / "desktop_browser"))


@contextmanager
def _launch(*, visible: bool = False, cancel_check=None):
    # a found browser, else Glossarion's own download (asked first: chrome_for_testing.set_confirm)
    binary = cdp_browser.ensure_browser_binary(BROWSER_ENV, lambda message: _error(message, "config_error"),
                                               "This route", should_stop=cancel_check)
    if not binary:
        raise _error(NO_BROWSER, "config_error")
    width, height = browser_driver.DEFAULT_VIEWPORT
    with cdp_browser.launch(
            binary=binary, profile=profile_dir(), start_url="about:blank", ready=lambda page, check: None,
            page_factory=lambda url, check: _RawPage(url, check), check=_check, error=_error,
            closed_message="The desktop browser closed. Close any other Glossarion window that uses it and try again.",
            connect_message="Glossarion could not connect to the desktop browser.", visible=visible,
            # remote debugging sets navigator.webdriver, which sites such as Google and hCaptcha read as automation
            extra_args=("--disable-blink-features=AutomationControlled", f"--window-size={width},{height}"),
            cancel_check=cancel_check) as page:
        yield page


class DesktopPage:
    """One tab, with the ``browser_driver.BrowserPage`` contract (see its module docstring)."""

    def __init__(self, driver: "DesktopBrowserDriver", owner: str, cancel_check: Optional[Callable[[], bool]],
                 user_agent: Optional[str], viewport: Optional[Tuple[int, int]]) -> None:
        self.driver = driver
        self.owner = owner
        self.load_state = browser_driver.new_load_state()
        self._external_cancel = cancel_check
        self._cancelled = threading.Event()
        self._reason = browser_driver.CANCELLED
        self._closed = False
        self._pending = False
        self._origin: Any = None
        self._last_settle = 0.0
        self._lock = threading.RLock()
        self._manager = driver.leases.open(cancel_check=self._cancel_check, prepare=self._prepare(user_agent, viewport))
        self._cdp = self._manager.__enter__()

    # ---- cancel ----------------------------------------------------------------------------

    def _cancel_check(self) -> bool:
        return self._cancelled.is_set() or bool(self._external_cancel and self._external_cancel())

    def cancel(self, reason: str = browser_driver.CANCELLED) -> None:
        self._reason = reason
        self._cancelled.set()

    def _raise_if_cancelled(self) -> None:
        if self._cancel_check():
            raise browser_driver.BrowserCancelled(self._reason)

    @staticmethod
    def _prepare(user_agent: Optional[str], viewport: Optional[Tuple[int, int]]) -> Callable[[Any], None]:
        def prepare(page: Any) -> None:
            agent = user_agent
            if not agent:
                shown = str(page.call("Browser.getVersion").get("userAgent") or "")
                agent = shown.replace("HeadlessChrome", "Chrome") if "HeadlessChrome" in shown else None
            if agent:
                page.call("Emulation.setUserAgentOverride", {"userAgent": agent})
            if viewport:
                page.call("Emulation.setDeviceMetricsOverride", {"width": int(viewport[0]), "height": int(viewport[1]),
                                                                 "deviceScaleFactor": 1, "mobile": False})
        return prepare

    # ---- the contract ----------------------------------------------------------------------

    def _eval(self, expression: str, timeout: float = SCRIPT_SECONDS) -> Any:
        self._raise_if_cancelled()
        result = self._cdp.call("Runtime.evaluate", {"expression": expression, "returnByValue": True},
                                timeout=max(1.0, timeout))
        if result.get("exceptionDetails"):
            return None
        return result.get("result", {}).get("value")

    def load(self, url: str) -> None:
        with self._lock:
            self._raise_if_cancelled()
            state = self.load_state
            try:
                self._origin = self._eval("performance.timeOrigin", 5)
            except DesktopBrowserError:
                self._origin = None
            state["generation"] = int(state["generation"]) + 1
            state.update(finished_generation=-1, ok=False, error="", last_event="load started")
            self._pending = True
            try:
                started = self._cdp.call("Page.navigate", {"url": str(url)}, timeout=30)
            except DesktopBrowserError as exc:
                self._finish(False, str(exc))
                return
            if started.get("errorText"):
                self._finish(False, str(started["errorText"]))

    def _finish(self, ok: bool, error: str = "") -> None:
        state = self.load_state
        state.update(finished_generation=state["generation"], finished_at=time.monotonic(), ok=bool(ok),
                     error=error, last_event="load finished" if ok else "load failed")
        self._pending = False

    def _settle(self) -> None:
        """Complete the pending navigation once the new document says ``complete`` (a new ``timeOrigin``)."""
        if not self._pending or self._closed:
            return
        now = time.monotonic()
        if now - self._last_settle < SETTLE_EVERY:
            return
        self._last_settle = now
        try:
            seen = self._eval("document.readyState === 'complete' ? [performance.timeOrigin, location.protocol] : null", 5)
        except DesktopBrowserError:
            return
        if isinstance(seen, list) and len(seen) == 2 and seen[0] != self._origin:
            self._finish(seen[1] != "chrome-error:", "" if seen[1] != "chrome-error:" else "the page failed to load")

    def url(self) -> str:
        with self._lock:
            try:
                return str(self._eval("location.href", 5) or "")
            except DesktopBrowserError:
                return ""

    def title(self) -> str:
        with self._lock:
            try:
                return str(self._eval("document.title", 5) or "")
            except DesktopBrowserError:
                return ""

    def run_js(self, script: str, js_timeout_ms: int = 15000) -> Any:
        with self._lock:
            self._settle()
            expression = str(script or "").strip()
            while expression.endswith(";"):
                expression = expression[:-1].rstrip()
            try:
                return self._eval(expression or "undefined", float(js_timeout_ms) / 1000.0)
            except DesktopBrowserError:
                return None  # no value in time (a navigation replaced the context): the contract's None

    def wait(self, ms: int = 100) -> None:
        end = time.monotonic() + max(0, int(ms)) / 1000.0
        while True:
            self._raise_if_cancelled()
            with self._lock:
                self._settle()
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(WAIT_SLICE, left))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.driver._forget(self)
        try:
            self._manager.__exit__(None, None, None)
        except Exception:
            log.debug("closing a desktop browser tab failed", exc_info=True)


class DesktopBrowserDriver:
    """``browser_driver.BrowserDriver`` over one headless Chrome / Edge (a tab per page)."""

    name = DESKTOP_DRIVER_NAME
    suspends_hidden_pages = False

    def __init__(self) -> None:
        self.registered = False
        self.leases = cdp_browser.BrowserLeases(launch=_launch, page_factory=lambda url, check: _RawPage(url, check),
                                                check=_check, url="about:blank", ready=lambda page, check: None)
        self._pages: list = []
        self._lock = threading.Lock()

    def open_page(self, *, owner: str, user_agent: Optional[str] = None, viewport: Optional[Tuple[int, int]] = None,
                  cancel_check: Optional[Callable[[], bool]] = None) -> DesktopPage:
        page = DesktopPage(self, owner, cancel_check, user_agent, viewport)
        with self._lock:
            self._pages.append(page)
        return page

    def _forget(self, page: DesktopPage) -> None:
        with self._lock:
            if page in self._pages:
                self._pages.remove(page)

    def cancel_pages(self, owner: Optional[str] = None, reason: str = browser_driver.CANCELLED) -> None:
        with self._lock:
            pages = [page for page in self._pages if owner is None or page.owner == owner]
        for page in pages:
            page.cancel(reason)

    # ---- what the app's job hooks ask every driver --------------------------------------------

    def app_shown(self) -> bool:
        return True

    def pages_suspended(self) -> bool:
        return False

    def job_started(self, models: Any = None) -> None:
        """No-op: a tab opens at any time."""

    def keep_warm(self, on: bool = True) -> None:
        """No-op."""

    def register(self) -> None:
        browser_driver.register_driver(self)
        self.registered = True

    def shutdown(self) -> None:
        self.cancel_pages()
        browser_driver.unregister_driver(self)
        self.registered = False


def install(app: Any = None) -> Optional[DesktopBrowserDriver]:
    """Register the Chrome / Edge driver (a desktop with no WebView driver); None without a browser."""
    reason = unavailable_reason()
    if reason:
        log.info("desktop browser driver not installed: %s", reason)
        return None
    driver = DesktopBrowserDriver()
    driver.register()
    log.info("desktop browser driver registered (authnd/, search/gemini on Chrome / Edge)")
    return driver
