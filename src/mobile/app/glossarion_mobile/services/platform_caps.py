"""What this client can do, said in one place (Flet Mini desktop work, owner: "You are doing this for desktop?").

Screens and services never branch on the operating system themselves. They ask this module:

* :func:`is_desktop` / :func:`desktop_platform`: the client is Windows, macOS or Linux (the built Flet Mini app
  and a ``flet run`` window alike). Nothing is configured until the app calls :func:`configure` at start, so
  code that runs without an app (host tests) keeps the phone behaviour.
* :func:`signin_route`: how a web-session provider signs in. ``"in_app"`` on the phones (the in-app browser of
  ``services.webview_bridge``, ``services.google_signin``); ``"desktop"`` on a desktop: the PySide app's own
  Chrome / Edge profile logins (``gemini_free.login`` for the Gemini subscription, ``authds_auth.login`` for
  DeepSeek), driven through ``cdp_browser``.
* :func:`deepseek_signin_route`: DeepSeek's own route. On a Windows / macOS desktop with no Chromium-based browser
  installed it signs in in the built-in WebView, like the phones; with one installed (or with no WebView) it
  uses that browser's profile (``authds_auth.login``), downloading Glossarion's own (``chrome_for_testing``,
  asked first) where none is installed.
* :func:`configure_desktop_routes`: points the backend routes at those same desktop browsers (the routes' mode
  variables, ``browser_driver.use_driver``), so a sign-in and the requests that follow always use one session.
* :func:`this_device` / :func:`device_noun`: "this PC" / "this phone" for the texts that name the device.

Pure Python: no Flet import.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

log = logging.getLogger(__name__)

__all__ = [
    "DESKTOP_DRIVER_NAME",
    "configure",
    "configure_desktop_routes",
    "deepseek_signin_route",
    "desktop_platform",
    "desktop_words",
    "device_noun",
    "is_desktop",
    "signin_route",
    "this_device",
]

PLATFORMS = ("windows", "macos", "linux")
#: the name of the Chrome / Edge based ``browser_driver`` (``services.desktop_browser``)
DESKTOP_DRIVER_NAME = "desktop-chrome"
_state: dict = {"platform": "", "driver": None, "applied": {}}


def configure(page: Any) -> str:
    """Remember the client's platform (the app calls it once at start); returns it ("" on a phone, web or
    when ``page`` is None). ``page`` may also be the platform name."""
    if isinstance(page, str):
        value = page.strip().lower()
    else:
        from glossarion_mobile import desktop_window

        value = desktop_window.desktop_platform(page)
    _state["platform"] = value if value in PLATFORMS else ""
    return _state["platform"]


def desktop_platform() -> str:
    """``windows`` / ``macos`` / ``linux`` on a desktop client, else ""."""
    return _state["platform"]


def is_desktop() -> bool:
    return bool(_state["platform"])


def device_noun() -> str:
    return "PC" if is_desktop() else "phone"


def this_device() -> str:
    return f"this {device_noun()}"


#: phone wording -> desktop wording, longest first (:func:`desktop_words`)
_DESKTOP_WORDS = (
    ("a hidden in-app browser", "a hidden browser page"),
    ("hidden in-app browser pages", "hidden browser pages"),
    ("hidden in-app browser", "hidden browser"),
    ("in an in-app browser", "in a browser window"),
    ("in-app browser", "browser"),
    ("this phone", "this PC"),
    ("the phone's", "the PC's"),
    ("Tap to use", "Click to use"),
)


def desktop_words(text: str) -> str:
    """``text`` with its phone wording ("hidden in-app browser", "this phone") said for a desktop; unchanged on a phone."""
    if not is_desktop():
        return text
    for phone, desktop in _DESKTOP_WORDS:
        text = text.replace(phone, desktop)
    return text


def signin_route() -> str:
    """``"desktop"`` (the PySide app's Chrome / Edge profile logins) or ``"in_app"`` (the phones' in-app browser)."""
    return "desktop" if is_desktop() else "in_app"


def _webview_driver() -> bool:
    """A WebView driver (Windows WebView2, macOS WKWebView) is registered: not the Chrome / Edge based one."""
    name = _state.get("driver") or ""
    return bool(name) and name != DESKTOP_DRIVER_NAME


def _browser_installed() -> bool:
    """A Chromium-based browser is installed (or ``AUTHDS_BROWSER_BINARY`` names one)."""
    if os.environ.get("AUTHDS_BROWSER_BINARY", "").strip():
        return True
    try:
        import cdp_browser

        return bool(cdp_browser.installed_browser_binary())
    except Exception:
        return False


def deepseek_signin_route() -> str:
    """``"in_app"`` (the WebView sign-in sheet, the phones' way) or ``"desktop"`` (a browser profile).

    A desktop uses the WebView only when one is registered and no Chromium-based browser is installed: a user who
    signed in with Chrome / Edge keeps that session, and nobody is asked to download a browser the WebView
    replaces. Linux (no WebView) keeps the browser profile, with Glossarion's own download as the fallback."""
    if not is_desktop():
        return "in_app"
    return "in_app" if (_webview_driver() and not _browser_installed()) else "desktop"


def configure_desktop_routes(driver_name: Optional[str] = None) -> dict:
    """On a desktop, point the browser-backed backend routes at the desktop browser; returns the variables set.

    * ``authgem/``: always the browser profile of the PySide app (its sign-in is that profile's:
      ``gemini_free.login``), never a hidden page of the registered driver;
    * ``authds/``: the same, unless :func:`deepseek_signin_route` says the WebView (then the variable this function
      set before the WebView was registered is taken back, and the route runs on the driver like a phone's);
    * ``authchatgpt/``: the Chrome / Edge tab, unless a WebView driver (Windows WebView2, macOS WKWebView) is
      registered, which runs it as before;
    * ``authnd/`` and ``search/gemini``: they need an embedded page the desktop app's QtWebEngine gave them, and
      Flet Mini has no Qt. They run on the registered driver (the WebView, or the Chrome / Edge based
      :data:`DESKTOP_DRIVER_NAME` where there is none), which is what the routes do when a driver is registered.

    A variable the user already set is kept. A phone sets nothing."""
    if not is_desktop():
        return {}
    if driver_name is not None:
        _state["driver"] = driver_name
    wanted = {"AUTHGEM_WEB_MODE": "desktop"}
    if deepseek_signin_route() == "desktop":
        wanted["AUTHDS_MODE"] = "desktop"
    if _state.get("driver") == DESKTOP_DRIVER_NAME:
        wanted["AUTHCHATGPT_MODE"] = "desktop"
    ours = _state["applied"]
    for name in [name for name in ours if name not in wanted]:
        if os.environ.get(name) == ours.pop(name):  # only what this function set, never the user's own value
            os.environ.pop(name, None)
    applied = {}
    for name, value in wanted.items():
        if not os.environ.get(name, "").strip():
            os.environ[name] = value
            applied[name] = value
            ours[name] = value
    return applied
