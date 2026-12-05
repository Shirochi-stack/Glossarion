"""WindowsWebView: a WebView2 page for the Windows desktop build of Glossarion (Flet 1.0.3).

flet-webview 1.0.3 draws nothing on Windows ("Webview is not yet supported on this Platform"), so the
Windows build uses this control wherever the phone builds use ``flet_webview.WebView``: the Reader's
pages, the QA report, the SDLXLIFF Notepad, the style preview and the hidden pages of the in-app browser
routes. It keeps flet-webview's names for what the app uses, so callers pick the class and pass the same
arguments (``glossarion_mobile.ui.reader.reader_view.webview_class``):

* properties ``url`` (loaded when the control is built), ``prevent_links`` (URL prefixes the page never
  navigates to: a link click is cancelled, ``window.open`` is always denied, and a script navigation or form
  post to such a URL is undone at once by going back to the last allowed page: WebView2's NavigationStarting
  is not exposed by webview_windows, so such a page may load for a moment before it is left), ``bgcolor``
  (also applied when it changes later), ``user_data_folder`` (WebView2's profile: cookies and logins of the
  in-app browser pages; defaults to ``<FLET_APP_STORAGE_DATA>/webview2``, the per-user data folder, never
  beside the exe, so an update that replaces the app folder keeps it and a read-only install still works);
* events ``on_page_started`` / ``on_page_ended`` / ``on_url_change`` (``data`` = the URL),
  ``on_web_resource_error`` (``data`` = the error), ``on_console_message`` (``message``, ``severity_level``:
  every ``console.*`` call of the page, forwarded through WebView2's ``postMessage``);
* methods ``load_request``, ``run_javascript``, ``reload``, ``get_current_url``, ``get_title``,
  ``load_html``.

The Dart side (``src/flutter/flet_glossarion_webview_windows``) uses the webview_windows plugin, which
needs the Microsoft Edge WebView2 Runtime (part of Windows 11, and of Windows 10 with current updates);
without it the control shows why and ``on_web_resource_error`` fires, and the app's callers fall back to
their native views as they do when a phone's WebView fails.
"""

# No ``from __future__ import annotations``: Flet resolves an event's type from the live ``on_*``
# annotation, and a string there makes every event fail ("[resolve error] on_console_message").
import os
from dataclasses import dataclass
from typing import Any, Optional

import flet as ft

__all__ = ["WindowsWebView", "WindowsWebViewConsoleMessageEvent", "default_user_data_folder",
           "windows_webview_available"]

#: Set to 1 / true to keep the app's native views on Windows (a WebView2 problem on one PC).
DISABLE_ENV = "GLOSSARION_WINDOWS_WEBVIEW_DISABLE"
#: WebView2's profile folder under the app's per-user data folder (FLET_APP_STORAGE_DATA)
USER_DATA_SUBDIR = "webview2"


def default_user_data_folder(env: Any = None) -> Optional[str]:
    """``<FLET_APP_STORAGE_DATA>/webview2``; None without that variable (WebView2 then picks its default)."""
    env = os.environ if env is None else env
    data = str(env.get("FLET_APP_STORAGE_DATA") or "").strip()
    return os.path.join(data, USER_DATA_SUBDIR) if data else None


def windows_webview_available(page: Any) -> bool:
    """True when ``page``'s client is the built Windows app, which carries this control.

    ``flet run`` uses Flet's stock desktop client, which has no such control: only a built app sets
    ``FLET_PLATFORM`` (the build template's ``main.dart`` does, in production mode)."""
    if os.environ.get(DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    if page is None or getattr(page, "web", False):
        return False
    platform = getattr(page, "platform", None)
    if str(getattr(platform, "value", platform) or "").lower() != "windows":
        return False
    return os.environ.get("FLET_PLATFORM", "").strip().lower() == "windows"


@dataclass
class WindowsWebViewConsoleMessageEvent(ft.Event["WindowsWebView"]):
    """Event payload for :attr:`WindowsWebView.on_console_message` (flet-webview's field names)."""

    message: str
    """The text the page wrote (the arguments of the ``console.*`` call, joined by spaces)."""

    severity_level: str
    """``log``, ``debug``, ``info``, ``warning`` or ``error``."""


@ft.control("GlossarionWindowsWebView")
class WindowsWebView(ft.LayoutControl):
    """A web page (Microsoft Edge WebView2) in the Windows desktop app."""

    url: Optional[str] = None
    """The page loaded when the control is built (later pages: :meth:`load_request`)."""

    prevent_links: Optional[list[str]] = None
    """URL prefixes a link click or ``window.open`` on the page never follows."""

    bgcolor: Optional[ft.ColorValue] = None
    """The colour behind the page (and shown until WebView2 is ready)."""

    user_data_folder: Optional[str] = None
    """WebView2's profile folder (one per app: the first WebView's value wins); default
    :func:`default_user_data_folder`."""

    on_page_started: Optional[ft.ControlEventHandler["WindowsWebView"]] = None
    """A page started loading; ``data`` is its URL."""

    on_page_ended: Optional[ft.ControlEventHandler["WindowsWebView"]] = None
    """A page finished loading; ``data`` is its URL."""

    on_url_change: Optional[ft.ControlEventHandler["WindowsWebView"]] = None
    """The page's URL changed; ``data`` is the new URL."""

    on_web_resource_error: Optional[ft.ControlEventHandler["WindowsWebView"]] = None
    """Loading failed (or WebView2 is missing); ``data`` describes the error."""

    on_console_message: Optional[ft.EventHandler[WindowsWebViewConsoleMessageEvent]] = None
    """The page wrote to its console."""

    def init(self):
        super().init()
        if not self.user_data_folder:
            self.user_data_folder = default_user_data_folder()

    async def load_request(self, url: str, method: Any = None) -> None:
        """Load ``url`` (GET; ``method`` is accepted for flet-webview's signature and ignored)."""
        await self._invoke_method("load_request", arguments={"url": url})

    async def run_javascript(self, value: str) -> None:
        """Run ``value`` in the current page."""
        await self._invoke_method("run_javascript", arguments={"value": value})

    async def reload(self) -> None:
        await self._invoke_method("reload")

    async def get_current_url(self) -> Optional[str]:
        return await self._invoke_method("get_current_url")

    async def get_title(self) -> Optional[str]:
        return await self._invoke_method("get_title")

    async def load_html(self, value: str, base_url: Optional[str] = None) -> None:
        """Show ``value`` as a page (``base_url`` is ignored: WebView2's NavigateToString has none)."""
        await self._invoke_method("load_html", arguments={"value": value, "base_url": base_url})
