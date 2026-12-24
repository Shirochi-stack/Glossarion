"""The questions of a run with videos ("Subtitles found" and "Video translation", ``subtitle_settings``) as dialogs.

The run asks from its job thread (``video_subtitle_job.set_question``) and waits, like ``kobold_confirm``; with no page
to ask on, or when a question is closed, the run stops before anything is sent. The answers are kept in the settings
store, so the next run starts from them.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

from glossarion_mobile.services.kobold_confirm import KoboldConfirm

__all__ = ["VideoQuestions", "install"]

log = logging.getLogger("glossarion.video")

_KEYS = object()  # "Transcription Keys" was tapped: the question comes back when that page is left
KEYS_POLL = 0.3


class VideoQuestions(KoboldConfirm):
    """``question(SourceQuestion | OptionsQuestion)`` -> its answer, None when closed. ``open_keys()`` shows the
    Transcription Keys page."""

    refused = None
    about = "The video question"

    def __init__(self, *, store: Any = None, open_keys: Optional[Callable[[], Any]] = None, ctx: Any = None,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.store = store
        self.ctx = ctx   # SettingsContext: the style editor
        self.open_keys = open_keys
        self.controls: dict = {}

    def save(self, values: dict) -> None:
        """Keep the answers (called on the job thread, saved on the UI loop)."""
        loop = self.loop()
        if self.store is not None and loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self.store.set_many, values)

    async def ask(self, question: Any) -> Any:
        import subtitle_settings as ss

        body, answer_of, problem_of = (self._source(question) if isinstance(question, ss.SourceQuestion)
                                       else self._options(question))
        title = ss.SOURCE_TITLE if isinstance(question, ss.SourceQuestion) else ss.OPTIONS_TITLE
        while True:
            if not await self._show(title, body, problem_of):
                return self.refused
            if self._chosen is not _KEYS:
                return answer_of()
            self.open_keys()
            await self._keys_page_left()
            self._refresh_api_entry(question)

    async def _show(self, title: str, body: list, problem_of: Callable[[], str]) -> bool:
        import flet as ft
        from glossarion_mobile.ui.components.dialogs import center_answers, close_dialog, dialog_body, dialog_column

        page = self.page()
        if page is None:
            return False
        closed: asyncio.Future = asyncio.get_running_loop().create_future()
        warning = ft.Text("", color=ft.Colors.ERROR, visible=False, key="video-question-warning")

        def finish(value: Any) -> None:
            if not closed.done():
                self._chosen = value
                closed.set_result(value is not None)
            close_dialog(page, dialog)

        def proceed(e: Any = None) -> None:
            problem = problem_of()
            warning.value, warning.visible = problem, bool(problem)
            if problem:
                page.update(dialog)
            else:
                finish(True)

        self._finish = finish
        self.controls.update(proceed=proceed, warning=warning)
        dialog = ft.AlertDialog(
            modal=True, scrollable=True, key="video-question", title=ft.Text(title),
            content=dialog_body(dialog_column([*body, warning], spacing=4)),
            actions=[ft.OutlinedButton(content="Cancel", on_click=lambda e=None: finish(None)),
                     ft.FilledButton(content="Continue", key="video-question-continue", on_click=proceed)])
        center_answers(dialog, page)
        # set before show (Flet wraps the handler present when the dialog opens)
        dialog.on_dismiss = lambda e: closed.done() or closed.set_result(False)
        self.last_dialog = dialog
        page.show_dialog(dialog)
        return await closed

    async def _keys_page_left(self) -> None:
        """Wait while the page the button opened is shown."""
        def shown() -> bool:
            page = self.page()
            return page is not None and str(getattr(page, "route", "") or "").startswith("/settings/keys")

        for _ in range(20):  # the page change itself takes a moment
            if shown():
                break
            await asyncio.sleep(KEYS_POLL / 6)
        while shown():
            await asyncio.sleep(KEYS_POLL)

    def _refresh_api_entry(self, question: Any) -> None:
        import subtitle_settings as ss
        import transcription_core

        if self.store is not None:
            keys = self.store.get(transcription_core.KEYS, None)
            question.api_entry = ss.first_api_entry({transcription_core.KEYS: keys}) or question.api_entry
        self.controls["api"].value = question.backends[1][1]

    @staticmethod
    def _heading(text: str) -> Any:
        import flet as ft

        return ft.Text(text, weight=ft.FontWeight.W_600)

    def _radios(self, key: str, rows: list, selected: int) -> Any:
        """One radio per ``(text, enabled)``; the group's value is the row number."""
        import flet as ft

        group = ft.RadioGroup(value=str(selected), key=key, content=ft.Column(spacing=0, tight=True))

        def pick(number: int) -> None:
            group.value = str(number)
            self.ctx.push(group)

        for n, (text, enabled) in enumerate(rows):
            row = self._with_text(ft.Radio(value=str(n), key=f"{key}-{n}"), text, lambda n=n: pick(n))
            row.disabled = not enabled
            group.content.controls.append(row)
        self.controls[key] = group
        return group

    @staticmethod
    def _with_text(control: Any, text: str, on_tap: Callable[[], None]) -> Any:
        """A radio or checkbox with its text, which goes on in the next line on a phone (their own labels are cut off)."""
        import flet as ft

        return ft.Row([control, ft.Container(ft.Text(text), expand=True, on_click=lambda e=None: on_tap())], spacing=0)

    def _picker(self, key: str, rows: list, selected: str, width: int = 200) -> Any:
        import flet as ft

        picker = ft.Dropdown(value=selected, dense=True, width=width, key=key, enable_filter=len(rows) > 12,
                             editable=len(rows) > 12,
                             options=[ft.DropdownOption(key=value, text=text) for value, text in rows])
        self.controls[key] = picker
        return picker

    def _dont_ask(self) -> Any:
        import flet as ft
        import subtitle_settings as ss

        box = ft.Checkbox(value=False, key="video-dont-ask")

        def toggle() -> None:
            box.value = not box.value
            self.ctx.push(box)

        self.controls["dont_ask"] = box
        return self._with_text(box, ss.DONT_ASK, toggle)

    def _source(self, question: Any) -> tuple:
        import flet as ft
        import subtitle_settings as ss

        rows = [(row.choice, row.label) for row in question.rows] + [(ss.TRANSCRIBE, ss.SOURCE_TRANSCRIBE)]
        selected = next((n for n, (choice, _text) in enumerate(rows) if choice == question.selected), len(rows) - 1)
        group = self._radios("video-source", [(text, choice is not None) for choice, text in rows], selected)
        others = None
        body = [ft.Text(question.text), group]
        if question.others:
            others = self._picker("video-others", question.other_languages, question.other_language, 170)
            body.append(ft.Row([ft.Text(ss.OTHERS_BEFORE), others, ft.Text(ss.OTHERS_AFTER)], wrap=True, spacing=8,
                               run_spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER))
        dont_ask = self._dont_ask()
        body.append(dont_ask)
        return body, lambda: ss.SourceAnswer(
            rows[int(group.value)][0], (others.value if others else question.other_language) or "auto",
            bool(self.controls["dont_ask"].value)), lambda: ""

    def _options(self, question: Any) -> tuple:
        import flet as ft
        import subtitle_settings as ss
        import transcription_core
        from glossarion_mobile.ui.settings.subtitle_style_editor import LanguageList, StyleRow

        body: list = []
        backends = audio = None
        if question.transcribe:
            names = [value for value, _text in question.backends]
            backends = self._radios("video-backend", [(text, True) for _value, text in question.backends],
                                    names.index(question.backend))
            self.controls["api"] = backends.content.controls[1].controls[1].content
            audio = self._picker("video-audio-language", ss.audio_languages(), question.audio_language)
            audio.label = ss.AUDIO_LANGUAGE.rstrip(":")
            keys = ft.TextButton(content=ss.KEYS_BUTTON, key="video-keys", visible=self.open_keys is not None,
                                 on_click=lambda e=None: self._finish(_KEYS))
            self.controls["keys"] = keys
            body += [self._heading(ss.BACKEND_TEXT), backends, ft.Row([audio, keys], wrap=True, spacing=8)]
        modes = [value for value, _text in ss.OUTPUT_MODES]
        output = self._radios("video-output", [(text, True) for _value, text in ss.OUTPUT_MODES],
                              modes.index(question.output_mode))
        languages = LanguageList(question.languages, height=210)
        self.controls["languages"] = languages.control
        look = StyleRow(self.ctx, question.style, question.output_format)
        self.controls["style"] = look
        dont_ask = self._dont_ask()
        body += [self._heading(ss.OUTPUT_TEXT), output, self._heading(ss.LANGUAGES_TEXT), languages.control,
                 ft.Text(ss.LANGUAGES_TIP, theme_style=ft.TextThemeStyle.BODY_SMALL,
                         color=ft.Colors.ON_SURFACE_VARIANT), look.control, dont_ask]

        def backend() -> str:
            return question.backends[int(backends.value)][0] if backends else question.backend

        def problem() -> str:
            if not languages.ticked():
                return ss.NO_LANGUAGE
            return transcription_core.NO_API_KEYS if backends and backend() == "api" and not question.api_entry else ""

        return body, lambda: ss.OptionsAnswer(
            backend=backend(), audio_language=(audio.value if audio else question.audio_language) or "auto",
            output_mode=modes[int(output.value)], languages=languages.ticked(), dont_ask=bool(self.controls["dont_ask"].value),
            style=look.values if look.values != question.style else {}), problem


def install(page: Callable[[], Any], loop: Callable[[], Any], store: Any = None,
            open_keys: Optional[Callable[[], Any]] = None, ctx: Any = None) -> Optional[VideoQuestions]:
    """Register the questions with ``video_subtitle_job`` (None when the module is not in this build)."""
    try:
        import video_subtitle_job
    except Exception as exc:  # pragma: no cover - video_subtitle_job ships with the backend
        log.info("video_subtitle_job is not available: %s", exc)
        return None
    questions = VideoQuestions(page=page, loop=loop, store=store, open_keys=open_keys, ctx=ctx)
    video_subtitle_job.set_question(questions, questions.save)
    return questions