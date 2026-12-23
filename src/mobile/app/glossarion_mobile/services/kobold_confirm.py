"""The question ``koboldpull/`` asks before every download (KoboldCpp itself, a voice or an image model).

``koboldpull.set_confirm(callback)`` takes ``callback(title, text) -> bool``; the text names each file, its size and
where it comes from (koboldpull builds it). The download is needed in the middle of a request: read-aloud's clip
workers, a translation or image job thread. :class:`KoboldConfirm` shows a Yes / No ``ConfirmDialog`` on the UI loop
and the worker waits for the answer, like the desktop's ``hf_search_dialog.install_kobold_confirm``. Asked on the UI
loop itself (it would wait for itself) or with no page, the answer is No: nothing is downloaded unasked.

:class:`GpuQuestion` asks "Speed up transcription?" the same way (``koboldpull.set_gpu_question``) before transcribing
with an NVIDIA card whose KoboldCpp build is not installed yet.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

__all__ = ["ANSWER_TIMEOUT", "GpuQuestion", "KoboldConfirm", "install"]

log = logging.getLogger("glossarion.koboldpull")

#: how long a worker waits for the answer (seconds); no answer is a No
ANSWER_TIMEOUT = 3600.0


class KoboldConfirm:
    """``koboldpull``'s confirm callback over the app's page and UI loop (callables: both may come later)."""

    #: the answer when nobody can be asked
    refused: Any = False
    #: what is asked, for the log
    about = "The KoboldCpp download question"

    def __init__(self, *, page: Callable[[], Any], loop: Callable[[], Any], timeout: float = ANSWER_TIMEOUT) -> None:
        self.page = page
        self.loop = loop
        self.timeout = timeout
        self.last_dialog: Any = None

    def __call__(self, title: Any, *text: Any) -> Any:
        loop = self.loop()
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is None or not loop.is_running() or running is loop or self.page() is None:
            log.warning("%s could not be shown (no UI loop to ask on): the answer is No", self.about)
            return self.refused
        try:
            return asyncio.run_coroutine_threadsafe(self.ask(title, *text), loop).result(self.timeout)
        except Exception as exc:
            log.warning("%s got no answer (%s): the answer is No", self.about, exc)
            return self.refused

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


class GpuQuestion(KoboldConfirm):
    """``question(gpu_name, download_size)``: ``gpu`` / ``cpu`` / ``api``, '' when closed. "Don't ask again" keeps the
    answer in the settings ``store`` (the Transcription Keys page changes it back)."""

    refused = ""

    def __init__(self, *, store: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.store = store

    async def ask(self, gpu: str, size: int) -> str:
        import flet as ft
        import transcription_core
        from glossarion_mobile.ui.components.dialogs import close_dialog, dialog_body, dialog_column

        page = self.page()
        if page is None:
            return self.refused
        answer: asyncio.Future = asyncio.get_running_loop().create_future()

        def choose(value: str) -> None:
            if not answer.done():
                answer.set_result(value)
            close_dialog(page, dialog)

        first = transcription_core.GPU_ANSWERS[0][0]
        buttons = [(ft.FilledButton if value == first else ft.OutlinedButton)(
            content=text, key=f"transcription-gpu-{value}", on_click=lambda e=None, v=value: choose(v))
            for value, text in transcription_core.gpu_answers(size)]
        remember = ft.Checkbox(label=transcription_core.GPU_REMEMBER, value=False, key="transcription-gpu-remember")
        dialog = ft.AlertDialog(
            modal=True, scrollable=True, key="transcription-gpu", title=ft.Text(transcription_core.GPU_TITLE),
            content=dialog_body(dialog_column([ft.Text(transcription_core.GPU_TEXT.format(gpu=gpu)),
                                               *buttons, remember])),
            actions=[ft.TextButton(content="Cancel", on_click=lambda e=None: choose(""))])
        # set before show (Flet wraps the handler present when the dialog opens)
        dialog.on_dismiss = lambda e: answer.done() or answer.set_result("")
        self.last_dialog = dialog
        self.choices, self.remember = dict(zip(dict(transcription_core.GPU_ANSWERS), buttons)), remember
        page.show_dialog(dialog)
        value = await answer
        if value and remember.value and self.store is not None:
            kept: dict = {}
            transcription_core.remember_gpu_answer(kept, value)
            self.store.set_many(kept)
        return value


def free_translation_model() -> None:
    """Whisper needs memory: the on-device translation model goes, unless it is answering; it loads again when used."""
    from glossarion_mobile.services.local_llm import service

    engine = service.default_service()
    if engine is not None:
        engine.unload()


def install(page: Callable[[], Any], loop: Callable[[], Any], store: Any = None) -> Optional[KoboldConfirm]:
    """Register the questions with ``koboldpull`` (None when the module is not in this build); ``store``: where the GPU
    question's "Don't ask again" is kept."""
    try:
        import koboldpull
    except Exception as exc:  # pragma: no cover - koboldpull ships with the backend
        log.info("koboldpull is not available: %s", exc)
        return None
    confirm = KoboldConfirm(page=page, loop=loop)
    koboldpull.set_confirm(confirm)
    koboldpull.set_gpu_question(GpuQuestion(page=page, loop=loop, store=store))
    try:
        import whisper_on_device
        whisper_on_device.set_make_room(free_translation_model)
    except Exception as exc:
        log.info("whisper_on_device is not available: %s", exc)
    try:  # the same question before Glossarion's own browser download (a desktop with no Chromium browser)
        import chrome_for_testing
        chrome_for_testing.set_confirm(confirm)
    except Exception as exc:
        log.info("chrome_for_testing is not available: %s", exc)
    return confirm
