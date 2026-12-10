"""The question ``koboldpull/`` asks before every download (KoboldCpp itself, a voice or an image model).

``koboldpull.set_confirm(callback)`` takes ``callback(title, text) -> bool``; the text names each file, its size and
where it comes from (koboldpull builds it). The download is needed in the middle of a request: read-aloud's clip
workers, a translation or image job thread. :class:`KoboldConfirm` shows a Yes / No ``ConfirmDialog`` on the UI loop
and the worker waits for the answer, like the desktop's ``hf_search_dialog.install_kobold_confirm``. Asked on the UI
loop itself (it would wait for itself) or with no page, the answer is No: nothing is downloaded unasked.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

__all__ = ["ANSWER_TIMEOUT", "KoboldConfirm", "install"]

log = logging.getLogger("glossarion.koboldpull")

#: how long a worker waits for the answer (seconds); no answer is a No
ANSWER_TIMEOUT = 3600.0


class KoboldConfirm:
    """``koboldpull``'s confirm callback over the app's page and UI loop (callables: both may come later)."""

    def __init__(self, *, page: Callable[[], Any], loop: Callable[[], Any], timeout: float = ANSWER_TIMEOUT) -> None:
        self.page = page
        self.loop = loop
        self.timeout = timeout
        self.last_dialog: Any = None

    def __call__(self, title: str, text: str) -> bool:
        loop = self.loop()
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is None or not loop.is_running() or running is loop or self.page() is None:
            log.warning("KoboldCpp asked %r with no UI loop to ask on: the download is declined", title)
            return False
        try:
            return bool(asyncio.run_coroutine_threadsafe(self.ask(title, text), loop).result(self.timeout))
        except Exception as exc:
            log.warning("KoboldCpp question %r got no answer (%s): the download is declined", title, exc)
            return False

    async def ask(self, title: str, text: str) -> bool:
        """The Yes / No dialog (on the UI loop); closing it any other way is a No."""
        from glossarion_mobile.ui.components.dialogs import ConfirmDialog

        page = self.page()
        if page is None:
            return False
        answer: asyncio.Future = asyncio.get_running_loop().create_future()
        dialog = ConfirmDialog(title=title, body=text, confirm_label="Yes", cancel_label="No",
                               on_confirm=lambda: answer.done() or answer.set_result(True),
                               on_cancel=lambda: answer.done() or answer.set_result(False))
        # set before show (Flet wraps the handler present when the dialog opens)
        dialog.dialog.on_dismiss = lambda e: answer.done() or answer.set_result(False)
        dialog.dialog.key = "koboldpull-confirm"
        self.last_dialog = dialog
        dialog.show(page)
        return bool(await answer)


def install(page: Callable[[], Any], loop: Callable[[], Any]) -> Optional[KoboldConfirm]:
    """Register the question with ``koboldpull`` (None when the module is not in this build)."""
    try:
        import koboldpull
    except Exception as exc:  # pragma: no cover - koboldpull ships with the backend
        log.info("koboldpull is not available: %s", exc)
        return None
    confirm = KoboldConfirm(page=page, loop=loop)
    koboldpull.set_confirm(confirm)
    try:  # the same question before Glossarion's own browser download (a desktop with no Chromium browser)
        import chrome_for_testing
        chrome_for_testing.set_confirm(confirm)
    except Exception as exc:
        log.info("chrome_for_testing is not available: %s", exc)
    return confirm
