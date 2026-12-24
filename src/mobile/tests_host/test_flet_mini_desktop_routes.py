"""Flet Mini desktop (Windows / macOS / Linux): no phone-only gate, every sign-in uses the PySide app's desktop route.

Owner: "What is this bs about need in app browser or in app sign in ... You are doing this for desktop?" On a desktop
client nothing may say "Needs the in-app sign-in", "Needs the in-app browser", "Run on this phone" or "(Android / iOS)".
The Gemini subscription signs in with ``gemini_free.login`` and DeepSeek with ``authds_auth.login`` (Chrome / Edge
profiles over ``cdp_browser``); the browser routes that need an embedded page run on the Chrome / Edge based driver
(``services.desktop_browser``) where no WebView renders. No real network or browser here: the auth modules are mocked.
The phones keep their in-app routes.
"""
from __future__ import annotations

import asyncio
import dataclasses
import sys
import time
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
for _entry in (str(MOBILE_DIR / "app"), str(MOBILE_DIR.parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

ft = pytest.importorskip("flet")

import browser_driver  # noqa: E402
from glossarion_mobile.services import desktop_browser, desktop_login, google_signin, platform_caps  # noqa: E402
from glossarion_mobile.services import webview_bridge  # noqa: E402
from glossarion_mobile.ui.router import parse_route  # noqa: E402
from glossarion_mobile.ui.screens import accounts  # noqa: E402
from glossarion_mobile.ui.screens.welcome import WelcomeScreen  # noqa: E402

GATES = ("Needs the in-app", "in-app sign-in", "in-app browser", "Android / iOS", "this phone", "Run on this phone")


@pytest.fixture(autouse=True)
def _platform(monkeypatch):
    """Each test starts on a phone-like client (nothing configured) and leaves no state behind."""
    for name in ("AUTHDS_MODE", "AUTHGEM_WEB_MODE", "AUTHCHATGPT_MODE"):
        monkeypatch.delenv(name, raising=False)
    platform_caps.configure("")
    platform_caps._state.update(driver=None, applied={})
    google_signin._current = None
    yield
    platform_caps.configure("")
    platform_caps._state.update(driver=None, applied={})
    google_signin._current = None


def _texts(control, seen=None):
    seen = set() if seen is None else seen
    if id(control) in seen:
        return
    seen.add(id(control))
    if isinstance(control, str):
        yield control
        return
    if isinstance(control, (list, tuple)):
        for item in control:
            yield from _texts(item, seen)
        return
    if not dataclasses.is_dataclass(control):
        return
    for field in dataclasses.fields(control):
        if field.name in ("parent", "page", "data", "ref", "key"):
            continue
        try:
            value = getattr(control, field.name)
        except Exception:
            continue
        if isinstance(value, (str, list, tuple)) or dataclasses.is_dataclass(value):
            yield from _texts(value, seen)


def _keys(control, seen=None):
    seen = set() if seen is None else seen
    if id(control) in seen:
        return
    seen.add(id(control))
    if isinstance(control, (list, tuple)):
        for item in control:
            yield from _keys(item, seen)
        return
    if not dataclasses.is_dataclass(control) or isinstance(control, type):
        return
    key = getattr(control, "key", None)
    if isinstance(key, str):
        yield key, control
    for field in dataclasses.fields(control):
        if field.name in ("parent", "page", "data", "ref"):
            continue
        try:
            value = getattr(control, field.name)
        except Exception:
            continue
        if isinstance(value, (list, tuple)) or dataclasses.is_dataclass(value):
            yield from _keys(value, seen)


# ---- the capability helper ---------------------------------------------------------------------------------------


def test_capabilities_say_desktop_only_after_configure():
    assert not platform_caps.is_desktop() and platform_caps.signin_route() == "in_app"
    assert platform_caps.this_device() == "this phone"
    for name in ("windows", "macos", "linux"):
        assert platform_caps.configure(name) == name
        assert platform_caps.is_desktop() and platform_caps.signin_route() == "desktop"
        assert platform_caps.this_device() == "this PC"
    assert platform_caps.configure("android") == "" and not platform_caps.is_desktop()

    class Page:  # a desktop client (never web)
        platform = type("P", (), {"value": "linux"})()
        web = False

    assert platform_caps.configure(Page()) == "linux"
    assert platform_caps.desktop_words("Delete it from this phone? hidden in-app browser") == (
        "Delete it from this PC? hidden browser")
    platform_caps.configure("")
    assert platform_caps.desktop_words("this phone") == "this phone"


def test_desktop_routes_point_the_backend_at_the_desktop_browsers(monkeypatch):
    assert platform_caps.configure_desktop_routes() == {}  # a phone sets nothing
    platform_caps.configure("windows")
    monkeypatch.setenv("AUTHDS_MODE", "driver")  # the user's own choice stays
    applied = platform_caps.configure_desktop_routes()
    assert applied == {"AUTHGEM_WEB_MODE": "desktop"} and __import__("os").environ["AUTHDS_MODE"] == "driver"
    monkeypatch.delenv("AUTHDS_MODE")
    applied = platform_caps.configure_desktop_routes(platform_caps.DESKTOP_DRIVER_NAME)
    assert applied["AUTHDS_MODE"] == "desktop" and applied["AUTHCHATGPT_MODE"] == "desktop"
    # the routes read those variables through browser_driver.use_driver: "desktop" is not the driver
    assert browser_driver.use_driver("AUTHDS_MODE") is False and browser_driver.use_driver("AUTHGEM_WEB_MODE") is False


def test_deepseek_signs_in_in_the_webview_on_a_desktop_without_a_browser(monkeypatch):
    """Windows / macOS with a WebView and no Chromium-based browser: DeepSeek uses the phones' WebView sheet, and the
    AUTHDS_MODE set before the WebView was registered is taken back. With a browser installed, or on Linux (no
    WebView), DeepSeek keeps the browser profile (and Glossarion's own download as the fallback)."""
    import os

    import cdp_browser

    monkeypatch.setattr(cdp_browser, "installed_browser_binary", lambda: None)
    monkeypatch.delenv("AUTHDS_BROWSER_BINARY", raising=False)
    platform_caps.configure("windows")
    assert platform_caps.configure_desktop_routes()["AUTHDS_MODE"] == "desktop"  # at start: no WebView yet
    assert platform_caps.deepseek_signin_route() == "desktop"
    platform_caps.configure_desktop_routes("webview")  # the WebView bridge registered
    assert platform_caps.deepseek_signin_route() == "in_app" and "AUTHDS_MODE" not in os.environ
    assert os.environ["AUTHGEM_WEB_MODE"] == "desktop"
    monkeypatch.setattr(webview_bridge, "availability", lambda: (True, ""))
    assert webview_bridge.deepseek_availability() == (True, "")  # the WebView, not a browser check

    monkeypatch.setattr(cdp_browser, "installed_browser_binary", lambda: "C:/Chrome/chrome.exe")
    platform_caps.configure_desktop_routes("webview")
    assert platform_caps.deepseek_signin_route() == "desktop" and os.environ["AUTHDS_MODE"] == "desktop"

    monkeypatch.setattr(cdp_browser, "installed_browser_binary", lambda: None)
    monkeypatch.setenv("AUTHDS_MODE", "desktop-mine")  # a value the user set is never taken back
    platform_caps._state["applied"].pop("AUTHDS_MODE", None)
    platform_caps.configure_desktop_routes("webview")
    assert os.environ["AUTHDS_MODE"] == "desktop-mine"

    platform_caps.configure("linux")
    platform_caps._state.update(driver=platform_caps.DESKTOP_DRIVER_NAME)
    assert platform_caps.deepseek_signin_route() == "desktop"


# ---- Gemini subscription (authgem/): gemini_free.login ------------------------------------------------------------


def test_gemini_sign_in_service_is_the_desktop_login_not_a_gate(monkeypatch):
    import gemini_free

    assert google_signin.current() is None  # a phone without the extension: not available
    platform_caps.configure("linux")
    service = google_signin.current()
    assert isinstance(service, desktop_login.DesktopGoogleSignIn)

    calls = []
    monkeypatch.setattr(gemini_free, "login", lambda log_fn=print, cancel_check=None, timeout=300, on_wait=None: calls.append("login"))
    monkeypatch.setattr(gemini_free, "has_session", lambda: bool(calls))
    assert service.has_session() is False
    assert asyncio.run(service.sign_in()) is True and calls == ["login"] and service.has_session()

    def cancelled(log_fn=print, cancel_check=None, timeout=300, on_wait=None):
        raise gemini_free.AIModeError("Google sign-in cancelled.", gemini_free.KIND_CANCELLED)

    monkeypatch.setattr(gemini_free, "login", cancelled)
    assert asyncio.run(service.sign_in()) is False

    def no_browser(log_fn=print, cancel_check=None, timeout=300, on_wait=None):
        raise gemini_free.AIModeError("needs Google Chrome or Microsoft Edge", "config_error")

    monkeypatch.setattr(gemini_free, "login", no_browser)
    with pytest.raises(RuntimeError, match="Chrome or Microsoft Edge"):
        asyncio.run(service.sign_in())

    marked = []
    monkeypatch.setattr(gemini_free, "logout", lambda cancel_check=None: marked.append("logout"))
    asyncio.run(service.sign_out())
    assert marked == ["logout"]


def test_sign_out_warns_while_another_program_uses_the_browser(monkeypatch):
    import gemini_free

    class Page:
        width = 390

        def show_dialog(self, dialog):
            pass

    service = desktop_login.DesktopGoogleSignIn()
    warning = ["python.exe (draw.py) is using it"]
    monkeypatch.setattr(gemini_free, "logout_warning", lambda: warning[0])

    async def answer(button):
        asked = asyncio.ensure_future(service.confirm_sign_out(Page()))
        while getattr(service, "last_dialog", None) is None:
            await asyncio.sleep(0.01)
        dialog, service.last_dialog = service.last_dialog, None
        assert "draw.py" in dialog.body and [b.width for b in dialog.dialog.actions] == [108, 108]
        await asyncio.sleep(0)
        result = button(dialog)()
        if asyncio.iscoroutine(result):
            await result
        return await asked

    assert asyncio.run(answer(lambda d: d._on_cancel)) is False
    assert asyncio.run(answer(lambda d: d._on_confirm)) is True
    warning[0] = ""
    assert asyncio.run(service.confirm_sign_out(Page())) is True


def test_a_second_press_cancels_the_open_sign_in(monkeypatch):
    import gemini_free

    service, told = desktop_login.DesktopGoogleSignIn(), []

    def login(log_fn=print, cancel_check=None, timeout=300, on_wait=None):
        on_wait("draw.py is using it")
        while not cancel_check():
            time.sleep(0.01)
        raise gemini_free.AIModeError("cancelled", gemini_free.KIND_CANCELLED)

    monkeypatch.setattr(gemini_free, "login", login)
    service.notify = told.append

    async def run():
        waiting = asyncio.ensure_future(service.sign_in())
        while not told:
            await asyncio.sleep(0.01)
        assert service.signing_in
        service.cancel()
        return await waiting

    assert asyncio.run(run()) is False and not service.signing_in and told == ["draw.py is using it"]


def test_google_signin_install_keeps_the_desktop_service():
    platform_caps.configure("macos")

    class App:
        native = None
        dispatcher = None
        google_signin = None

    app = App()
    service = asyncio.run(google_signin.install(app))
    assert isinstance(service, desktop_login.DesktopGoogleSignIn) and app.google_signin is service


# ---- DeepSeek (authds/): authds_auth.login ------------------------------------------------------------------------


def test_deepseek_desktop_login_runs_authds_login_and_reports_the_result(monkeypatch):
    import authds_auth

    platform_caps.configure("windows")
    seen = []
    monkeypatch.setattr(authds_auth, "login", lambda log_fn=print, cancel_check=None: seen.append("login"))
    assert asyncio.run(desktop_login.deepseek_sign_in()) is True and seen == ["login"]

    def closed(log_fn=print, cancel_check=None):
        raise authds_auth.AuthDSError("closed", "auth_error")

    monkeypatch.setattr(authds_auth, "login", closed)
    assert asyncio.run(desktop_login.deepseek_sign_in()) is False

    monkeypatch.setattr(authds_auth, "has_session", lambda: True)
    assert asyncio.run(accounts.deepseek_session_present()) is True  # the marker, no in-app page to ask
    assert webview_bridge.deepseek_availability()[0] is True or "Chrome" in webview_bridge.deepseek_availability()[1]


def test_deepseek_sign_in_sheet_on_desktop_uses_the_desktop_route_and_no_webview(monkeypatch):
    import authds_auth

    platform_caps.configure("linux")
    monkeypatch.setattr(authds_auth, "login", lambda log_fn=print, cancel_check=None: None)
    done = []

    async def scenario():
        task = accounts.show_deepseek_sign_in(object(), on_signed_in=lambda: done.append("in"),
                                              on_closed=lambda: done.append("closed"))
        assert task is not None
        await task

    asyncio.run(scenario())
    assert done == ["in"]
    monkeypatch.setattr(authds_auth, "login", lambda log_fn=print, cancel_check=None: (_ for _ in ()).throw(
        authds_auth.AuthDSError("closed", "auth_error")))
    done.clear()
    asyncio.run(scenario())
    assert done == ["closed"]


# ---- the Welcome page ---------------------------------------------------------------------------------------------


def _welcome_body():
    screen = WelcomeScreen(parse_route("/welcome"))
    return screen, screen.get_body()


@pytest.mark.parametrize("system", ["windows", "macos", "linux"])
def test_welcome_on_a_desktop_has_no_phone_gate_and_real_buttons(system, monkeypatch):
    platform_caps.configure(system)
    monkeypatch.setattr(webview_bridge, "availability", lambda: (False, "unsupported"))  # no WebView renders
    screen, body = _welcome_body()
    text = " | ".join(_texts(body))
    for gate in GATES:
        assert gate not in text, f"{gate!r} on the {system} Welcome"
    assert "Run on this PC (no account needed)" in text
    keys = dict(_keys(body))
    for key in ("welcome-signin-google", "welcome-signin-authds"):  # buttons, not "Needs ..." rows with a chip
        assert key in keys and type(keys[key]).__name__ not in ("Row",), key
    # every sign-in cell of the grid has the same width (no one button spans two cells)
    cols = {tuple(sorted(c.col.items())) for c in _cells(body, "welcome-sign-ins")}
    assert len(cols) == 1


def _cells(body, grid_key):
    grid = dict(_keys(body))[grid_key]
    return [cell for cell in grid.controls]


def test_welcome_on_a_phone_keeps_the_in_app_gates(monkeypatch):
    monkeypatch.setattr(webview_bridge, "availability", lambda: (False, "unsupported"))
    screen, body = _welcome_body()
    text = " | ".join(_texts(body))
    assert "Needs the in-app sign-in" in text and "Needs the in-app browser" in text
    assert "Run on this phone (no account needed)" in text
    cols = {tuple(sorted(c.col.items())) for c in _cells(body, "welcome-sign-ins")}
    assert len(cols) == 2  # Vertex's long label still spans two thirds there


def test_welcome_buttons_start_the_desktop_routes(monkeypatch):
    import authds_auth
    import gemini_free

    platform_caps.configure("windows")
    ran = []
    monkeypatch.setattr(gemini_free, "login", lambda log_fn=print, cancel_check=None, timeout=300, on_wait=None: ran.append("gemini"))
    monkeypatch.setattr(gemini_free, "has_session", lambda: False)
    monkeypatch.setattr(authds_auth, "login", lambda log_fn=print, cancel_check=None: ran.append("deepseek"))
    monkeypatch.setattr(authds_auth, "has_session", lambda: False)
    screen, _body = _welcome_body()
    screen.render = lambda: None  # no page: the state changes are what counts
    screen.check_model = lambda provider: asyncio.sleep(0)

    async def scenario():
        await screen._gemini_sign_in()
        await screen._deepseek_sign_in(object())
        await asyncio.sleep(0.1)

    asyncio.run(scenario())
    assert ran == ["gemini", "deepseek"]
    assert {"google", "authds"} <= set(screen.provider_status)


# ---- Accounts, the model picker, limitations ----------------------------------------------------------------------


def test_accounts_cards_on_a_desktop_are_sign_in_cards_not_gates(monkeypatch):
    platform_caps.configure("linux")
    monkeypatch.setattr(webview_bridge, "availability", lambda: (False, "unsupported"))
    screen = accounts.AccountsScreen(parse_route("/settings/accounts"), oauth=_NoOAuth())
    google = screen._google_card()
    deepseek = screen._deepseek_card()
    for card in (google, deepseek):
        text = " | ".join(_texts(card))
        for gate in GATES:
            assert gate not in text
    assert "account-google-signin" in dict(_keys(google)) and "account-authds-signin" in dict(_keys(deepseek))
    antigravity = " | ".join(_texts(screen._antigravity_card()))
    assert "phone" not in antigravity.lower() and "127.0.0.1" in antigravity


class _NoOAuth:
    def __init__(self):
        self.state = None
        self.signed_in = False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def test_limitations_and_chip_say_desktop_things_on_a_desktop():
    platform_caps.configure("macos")
    text = webview_bridge.limitations()
    assert text == webview_bridge.DESKTOP_LIMITATIONS
    for word in ("Android", "iOS", "phone", "mobile WebView", "in-app"):
        assert word not in text
    assert webview_bridge.needs_chip() == "Needs a browser"
    platform_caps.configure("")
    assert webview_bridge.needs_chip() == "Needs the in-app browser"
    assert webview_bridge.limitations() != webview_bridge.DESKTOP_LIMITATIONS


def test_a_desktop_without_a_webview_runs_the_browser_routes_on_chrome_or_edge(monkeypatch):
    platform_caps.configure("linux")
    monkeypatch.setattr(desktop_browser, "unavailable_reason", lambda: "")
    saved = browser_driver.get_driver()
    browser_driver.unregister_driver()
    try:
        class App:
            webview_bridge = None

        app = App()
        driver = webview_bridge.WebViewBridgeFeature._install_desktop_browser(app)
        assert driver is not None and driver.name == platform_caps.DESKTOP_DRIVER_NAME
        assert webview_bridge.availability() == (True, "") and browser_driver.get_driver() is driver
        driver.shutdown()
        monkeypatch.setattr(desktop_browser, "unavailable_reason", lambda: desktop_browser.NO_BROWSER)
        assert webview_bridge.WebViewBridgeFeature._install_desktop_browser(App()) is None
        available, reason = webview_bridge.availability()
        assert available is False and "Chrome" in reason and "in-app" not in reason
        # a phone with no WebView still reports the in-app browser
        platform_caps.configure("")
        webview_bridge.WebViewBridgeFeature._install_desktop_browser(App())
        assert webview_bridge.availability() == (False, webview_bridge.UNSUPPORTED_REASON)
    finally:
        browser_driver.unregister_driver()
        if saved is not None:
            browser_driver.register_driver(saved)


# ---- the Chrome / Edge driver (no real browser: a fake DevTools page) ----------------------------------------------


class FakeCdp:
    def __init__(self):
        self.calls = []
        self.origin = 1.0
        self.documents = []

    def call(self, method, params=None, timeout=20):
        self.calls.append((method, params))
        if method == "Page.navigate":
            self.origin += 1.0  # a new document
            return {"frameId": "f"}
        if method == "Runtime.evaluate":
            expression = params["expression"]
            if expression == "performance.timeOrigin":
                return {"result": {"value": self.origin}}
            if "readyState" in expression:
                return {"result": {"value": [self.origin, "https:"]}}
            if expression == "1 + 1":
                return {"result": {"value": 2}}
            if expression == "location.href":
                return {"result": {"value": "https://example.test/"}}
            return {"result": {"value": None}, "exceptionDetails": {"text": "boom"}} if "throw" in expression else \
                {"result": {"value": expression}}
        return {}


class FakeLease:
    def __init__(self, cdp):
        self.cdp = cdp
        self.closed = False

    def __enter__(self):
        return self.cdp

    def __exit__(self, *exc):
        self.closed = True


def _driver_with_fake(monkeypatch):
    driver = desktop_browser.DesktopBrowserDriver()
    cdp = FakeCdp()
    lease = FakeLease(cdp)
    monkeypatch.setattr(driver.leases, "open", lambda **kwargs: lease)
    return driver, cdp, lease


def test_desktop_page_follows_the_browser_page_contract(monkeypatch):
    driver, cdp, lease = _driver_with_fake(monkeypatch)
    page = driver.open_page(owner="authnd")
    assert page.load_state["generation"] == 0
    page.load("https://example.test/")
    assert page.load_state["generation"] == 1 and page.load_state["finished_generation"] == -1
    assert browser_driver.wait_until_loaded(page, 5) is True
    assert page.load_state["finished_generation"] == 1 and page.load_state["ok"] is True
    assert page.run_js("1 + 1;") == 2  # a trailing ";" is allowed
    assert page.run_js("throw 1") is None  # a failing script gives no value
    assert page.url() == "https://example.test/"
    page.close()
    page.close()  # idempotent
    assert lease.closed and driver._pages == []


def test_desktop_driver_stop_cancels_pages_of_one_owner(monkeypatch):
    driver, _cdp, _lease = _driver_with_fake(monkeypatch)
    first = driver.open_page(owner="authnd")
    second = driver.open_page(owner="gemini_free")
    driver.cancel_pages("authnd")
    with pytest.raises(browser_driver.BrowserCancelled):
        first.run_js("1 + 1")
    assert second.run_js("1 + 1") == 2
    with pytest.raises(browser_driver.BrowserCancelled):
        first.wait(10)


def test_desktop_driver_registers_with_browser_driver(monkeypatch):
    monkeypatch.setattr(desktop_browser, "unavailable_reason", lambda: "")
    saved = browser_driver.get_driver()
    try:
        driver = desktop_browser.install()
        assert driver is not None and browser_driver.get_driver() is driver and driver.registered
        assert browser_driver.use_driver("AUTHND_TOKEN_MODE") is True  # no mode set: the registered driver
        driver.shutdown()
        assert browser_driver.get_driver() is None
    finally:
        browser_driver.unregister_driver()
        if saved is not None:
            browser_driver.register_driver(saved)
