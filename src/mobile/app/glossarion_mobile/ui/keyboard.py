"""Hardware-keyboard shortcuts (UI_SPEC §2.4 / §7.6; desktop zoom shortcuts, FEATURE_MAP main-window #73).

Tablets, Chromebooks and the desktop dev window: ``page.on_keyboard_event`` (installed by
``GlossarionApp._install_keyboard``) maps

* Ctrl+= (or Ctrl++ / numpad +) → one text-size step up,
* Ctrl+- (numpad -) → one step down,
* Ctrl+0 (numpad 0) → back to the default size,

to whatever is on screen: the open Reader changes its Aa font size
(``ReaderScreen.keyboard_font_size``), the chat changes the current chat's Text size
(``ChatView.keyboard_text_scale``, the per-chat sidecar ``text_scale`` clamped to
``CHAT_TEXT_SCALE_RANGE``). Other screens ignore the keys. Cmd (meta) works like Ctrl on
macOS / iPadOS keyboards. Enter-to-send stays the composer's own ``shift_enter``.

Desktop windows (Flet Mini) and hardware keyboards also get the common shortcuts:

* Ctrl+F → search what is on screen: the top screen's ``keyboard_search()`` (Settings focuses its search
  field, the Library opens its search field, the Reader its search sheet), else the chat's Jump to;
* Ctrl+, → Settings;
* Esc → the top screen's ``keyboard_escape()`` (Interactive Images clears its character search while it has the
  focus), else closes the shell's SidePanel (a dialog or a sheet closes itself on Esc: Flutter dismisses a
  dismissible route on Escape, so the shortcut leaves those alone).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

__all__ = ["KeyboardShortcuts", "command_for", "push_key_handler", "zoom_step"]

log = logging.getLogger("glossarion.keyboard")

_ZOOM_IN = frozenset({"=", "+", "add", "numpad add", "equal", "plus"})
_ZOOM_OUT = frozenset({"-", "minus", "subtract", "numpad subtract", "_"})
_ZOOM_RESET = frozenset({"0", "numpad 0", "digit 0", ")"})


def zoom_step(key: Any, *, ctrl: bool = False, meta: bool = False, alt: bool = False) -> Optional[int]:
    """+1 / -1 / 0 for a zoom shortcut, None for any other key (Alt combinations are not zoom)."""
    if not (ctrl or meta) or alt:
        return None
    name = str(key or "").strip().lower()
    if name in _ZOOM_IN:
        return 1
    if name in _ZOOM_OUT:
        return -1
    if name in _ZOOM_RESET:
        return 0
    return None


_SEARCH = frozenset({"f", "key f"})
_SETTINGS = frozenset({",", "comma"})
_ESCAPE = frozenset({"escape", "esc"})


def command_for(key: Any, *, ctrl: bool = False, meta: bool = False, alt: bool = False,
                shift: bool = False) -> Optional[str]:
    """``"search"`` / ``"settings"`` / ``"escape"`` for a desktop shortcut, None for any other key."""
    name = str(key or "").strip().lower()
    if name in _ESCAPE and not (ctrl or meta or alt):
        return "escape"
    if not (ctrl or meta) or alt or shift:
        return None
    if name in _SEARCH:
        return "search"
    if name in _SETTINGS:
        return "settings"
    return None


class KeyboardShortcuts:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.handled: list = []  # (target, step) of applied shortcuts (diagnostics / tests)

    def target(self) -> tuple:
        """("reader", screen) / ("chat", chat_view) / (None, None) for what is on screen."""
        shell = getattr(self.app, "shell", None)
        top = getattr(shell, "top_screen", None) if shell is not None else None
        if top is not None:
            if callable(getattr(top, "keyboard_font_size", None)):
                return "reader", top
            return None, None
        chat_view = getattr(self.app, "chat_view", None)
        if chat_view is not None and callable(getattr(chat_view, "keyboard_text_scale", None)):
            return "chat", chat_view
        return None, None

    def on_keyboard_event(self, e: Any) -> Any:
        mods = dict(ctrl=bool(getattr(e, "ctrl", False)), meta=bool(getattr(e, "meta", False)),
                    alt=bool(getattr(e, "alt", False)))
        step = zoom_step(getattr(e, "key", None), **mods)
        if step is None:
            command = command_for(getattr(e, "key", None), shift=bool(getattr(e, "shift", False)), **mods)
            return self.run_command(command) if command else None
        kind, target = self.target()
        if target is None:
            return None
        try:
            if kind == "reader":
                target.keyboard_font_size(step)
            else:
                target.keyboard_text_scale(step)
        except Exception:
            log.exception("keyboard text-size shortcut failed")
            return None
        self.handled.append((kind, step))
        return step

    # ---- desktop shortcuts ----------------------------------------------------------------------

    def run_command(self, command: str) -> Optional[str]:
        """Run a :func:`command_for` command; returns it when something handled it."""
        try:
            handled = {"search": self._search, "settings": self._settings, "escape": self._escape}[command]()
        except Exception:
            log.exception("keyboard shortcut %s failed", command)
            return None
        if handled:
            self.handled.append((command, None))
            return command
        return None

    def _search(self) -> bool:
        shell = getattr(self.app, "shell", None)
        top = getattr(shell, "top_screen", None) if shell is not None else None
        # on the chat: the chat list's search field (sidebar / drawer, ``ChatDrawer.keyboard_search``)
        target = top if top is not None else getattr(shell, "drawer", None)
        handler = getattr(target, "keyboard_search", None)
        if not callable(handler):
            return False
        result = handler()
        _spawn(self.app, result)
        return result is not False

    def _settings(self) -> bool:
        shell = getattr(self.app, "shell", None)
        if getattr(shell, "current_route", None) == "/settings":
            return False
        navigate = getattr(self.app, "navigate_to", None)
        if not callable(navigate):
            return False
        _spawn(self.app, navigate("settings"))
        return True

    def _escape(self) -> bool:
        shell = getattr(self.app, "shell", None)
        handler = getattr(getattr(shell, "top_screen", None), "keyboard_escape", None)
        if callable(handler) and handler():
            return True
        panel = getattr(shell, "side_panel", None) if shell is not None else None
        if panel is not None and getattr(panel, "is_open", False) and not getattr(panel, "pinned", False):
            panel.close()
            return True
        return False


def push_key_handler(page: Any, handler: Any) -> Any:
    """Give an open sheet the keys first (the picture viewer's arrows, + / −, Delete): ``handler(e)`` returns True
    when it used the key, else the page's own handler (:class:`KeyboardShortcuts`) gets it. Returns ``remove()``,
    which puts the page's handler back (only while the sheet's handler is still the page's)."""
    if page is None:
        return lambda: None
    previous = getattr(page, "on_keyboard_event", None)

    def chained(e: Any) -> Any:
        try:
            if handler(e):
                return None
        except Exception:
            log.exception("a sheet's key handler failed")
        return previous(e) if callable(previous) else None

    page.on_keyboard_event = chained

    def remove() -> None:
        if getattr(page, "on_keyboard_event", None) is chained:
            page.on_keyboard_event = previous

    return remove


def _spawn(app: Any, result: Any) -> None:
    """Schedule a coroutine a handler returned (the app's own task helper when it has one)."""
    import asyncio
    import inspect

    if not inspect.isawaitable(result):
        return
    spawn = getattr(app, "spawn", None) or getattr(getattr(app, "dispatcher", None), "spawn", None)
    if callable(spawn):
        spawn(result)
        return
    try:
        asyncio.ensure_future(result)
    except RuntimeError:  # no running loop (host tests): close it instead of leaking a warning
        close = getattr(result, "close", None)
        if callable(close):
            close()
