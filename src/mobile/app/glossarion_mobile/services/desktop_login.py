"""The desktop's web sign-ins for Flet Mini (Windows / macOS / Linux), reusing the PySide app's own logins.

No second implementation: the Gemini subscription signs in with ``gemini_free.login`` (the "Google Login" button
of the PySide app: a Chrome / Edge window on a profile of Glossarion's own, over ``cdp_browser``) and DeepSeek with
``authds_auth.login`` ("DeepSeek Login"). Both block until the user has signed in or closed the window, so they
run on a worker thread here. The session stays in that browser profile; requests then run in headless tabs of the
same profile, which is what ``authgem_auth`` / ``authds_auth`` do on the desktop without a registered driver
(``platform_caps.configure_desktop_routes``).

* :class:`DesktopGoogleSignIn`: the phones' ``services.google_signin.GoogleSignIn`` interface (``has_session``,
  ``sign_in``, ``sign_out``, ``check_session``), so Accounts, the Welcome and the model picker use it unchanged.
* :func:`deepseek_signed_in` / :func:`deepseek_sign_in` / :func:`deepseek_sign_out`: ``authds_auth`` through a thread.

The OAuth providers (ChatGPT, Claude, Grok, Vertex, NanoGPT) need nothing here: ``services.oauth.OAuthBridge`` opens
the system browser and listens on the loopback (``begin_oauth`` / ``complete_from_redirect``).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)

__all__ = ["DesktopGoogleSignIn", "deepseek_sign_in", "deepseek_sign_out", "deepseek_signed_in"]


def _cancel_flag() -> tuple:
    """``(cancel_check, cancel)``: the login's own cancel switch (``cancel_check`` is polled by the login window)."""
    event = threading.Event()
    return event.is_set, event.set


class DesktopGoogleSignIn:
    """authgem/'s Google sign-in on a desktop (the PySide app's Chrome / Edge profile)."""

    desktop = True

    def __init__(self, run_io: Optional[Callable[..., Any]] = None) -> None:
        self.run_io = run_io
        self._cancel: Optional[Callable[[], None]] = None
        #: told (on the UI loop) that the sign-in window has to wait for another program
        self.notify: Optional[Callable[[str], Any]] = None

    async def _thread(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self.run_io is not None:
            return await self.run_io(fn, *args)
        return await asyncio.to_thread(fn, *args)

    # ---- state ----------------------------------------------------------------------------------

    def has_session(self) -> bool:
        """A Google sign-in was saved (``gemini_free.has_session``: a hint, every request checks the cookies)."""
        try:
            import gemini_free

            return bool(gemini_free.has_session())
        except Exception:
            return False

    async def check_session(self) -> bool:
        return self.has_session()

    # ---- sign in / out ----------------------------------------------------------------------------

    async def sign_in(self) -> bool:
        """The Google window of ``gemini_free.login``; True once signed in, False when it was cancelled or
        closed. Raises RuntimeError with the reason when the browser could not open (no Chrome / Edge)."""
        import gemini_free

        loop, notify = asyncio.get_running_loop(), self.notify

        def waits(message: str) -> None:
            log.info("%s", message)
            if notify is not None:
                loop.call_soon_threadsafe(notify, message)

        cancel_check, cancel = _cancel_flag()
        self._cancel = cancel
        try:
            await self._thread(lambda: gemini_free.login(log_fn=lambda line: log.info("%s", line),
                                                         cancel_check=cancel_check, on_wait=waits))
        except gemini_free.AIModeError as exc:
            if exc.kind == gemini_free.KIND_CANCELLED:
                return False
            raise RuntimeError(str(exc)) from exc
        finally:
            self._cancel = None
        self._reset_session()
        return True

    @property
    def signing_in(self) -> bool:
        return self._cancel is not None

    def cancel(self) -> None:
        """End a sign-in window that is still waiting."""
        stop = self._cancel
        if stop is not None:
            stop()

    async def confirm_sign_out(self, page: Any) -> bool:
        """Whether to go on with a sign-out: asks first when another program uses the sign-in browser."""
        import gemini_free

        warning = await self._thread(gemini_free.logout_warning)
        if not warning or page is None:
            return True
        from glossarion_mobile.ui.components.dialogs import ConfirmDialog

        dialog = self.last_dialog = ConfirmDialog(title="Google Account", body=f"⚠️ {warning}\n\nDo you want to log out?",
                                                  confirm_label="Log out", cancel_label="Cancel")
        dialog.dialog.key = "google-logout-warning"
        return await dialog.ask(page)

    async def sign_out(self) -> None:
        """Forget the saved Google session (``gemini_free.logout``: the marker and the profile's cookies)."""
        import gemini_free

        try:
            await self._thread(lambda: gemini_free.logout())
        except Exception as exc:  # no browser to clear the cookies in: the marker is gone, which is what counts
            log.info("Google sign-out: %s", exc)
            gemini_free._mark_session(False)
        self._reset_session()

    @staticmethod
    def _reset_session() -> None:
        try:
            import authgem_auth

            authgem_auth.reset_web_session()
        except Exception:
            pass


# ---- DeepSeek (authds/) --------------------------------------------------------------------------------


def deepseek_signed_in() -> bool:
    """``authds_auth.has_session``: the ``.signed_in`` hint the desktop's DeepSeek Login writes."""
    try:
        import authds_auth

        return bool(authds_auth.has_session())
    except Exception:
        return False


async def deepseek_sign_in(run_io: Optional[Callable[..., Any]] = None,
                           cancel_check: Optional[Callable[[], bool]] = None) -> bool:
    """``authds_auth.login``: DeepSeek's site in a Chrome / Edge window; True once signed in. A closed or timed
    out window, or no browser, is False (the reason is logged)."""
    import authds_auth

    def run() -> bool:
        try:
            authds_auth.login(log_fn=lambda line: log.info("%s", line), cancel_check=cancel_check)
            return True
        except Exception as exc:
            log.info("DeepSeek sign-in ended: %s", exc)
            return False

    return await (run_io(run) if run_io is not None else asyncio.to_thread(run))


async def deepseek_sign_out(run_io: Optional[Callable[..., Any]] = None) -> None:
    import authds_auth

    def run() -> None:
        try:
            authds_auth.logout()
        except Exception as exc:
            log.info("DeepSeek sign-out: %s", exc)

    await (run_io(run) if run_io is not None else asyncio.to_thread(run))
