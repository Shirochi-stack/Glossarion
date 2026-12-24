"""PySide6 side of video and audio inputs: the questions a run asks (``subtitle_settings``) and the video's page in the
Progress Manager. What they do is ``video_subtitle_job``."""
from __future__ import annotations

import os
from typing import Any, Callable, List, Optional, Sequence, Tuple

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMenu, QRadioButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import subtitle_settings as ss
import video_subtitle_job as job
from hf_search_dialog import DIALOG_STYLE
from ollama_settings_dialog import _styled_checkbox
from qt_widget_helpers import (CONTEXT_MENU_STYLE, CheckmarkDelegate, centered_buttons, dialog_button, saved_beep,
                               style_combo)
from subtitle_style_dialog import StyleRow

_RADIO_STYLE = """
    QRadioButton { color: white; spacing: 6px; padding: 2px 0px; }
    QRadioButton::indicator { width: 12px; height: 12px; border: 1px solid #5a9fd4; border-radius: 7px;
                              background-color: #2d2d2d; }
    QRadioButton::indicator:checked { background-color: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                                      stop:0 white, stop:0.4 white, stop:0.5 #5a9fd4, stop:1 #5a9fd4); }
    QRadioButton::indicator:disabled { border-color: #3a3a3a; background-color: #1a1a1a; }
    QRadioButton:disabled { color: #818892; }
"""
_HEADING = "color: #e0e0e0; font-weight: bold;"


def install(window: Any, on_ui_thread: Callable[..., Any]) -> None:
    """A run asks over ``window``; ``on_ui_thread(function, default)`` makes a callable any thread can use
    (``hf_search_dialog.install_kobold_confirm``)."""
    def save(changed: dict) -> None:
        window.config.update(changed)
        window.save_config(show_message=False)
        refresh = getattr(window, "_refresh_subtitles_section", None)   # Other Settings > Subtitles, when it was opened
        if refresh is not None:
            refresh()

    window._video_question = on_ui_thread(lambda question: ask(window, question), None)
    window._video_answers = on_ui_thread(save, None)
    job.set_question(window._video_question, window._video_answers)


def ask(window: Any, question: Any) -> Any:
    dialog = (SourceDialog if isinstance(question, ss.SourceQuestion) else OptionsDialog)(question, window)
    try:
        return dialog.answer() if dialog.exec() == QDialog.Accepted else None
    finally:
        dialog.deleteLater()


class _Question(QDialog):
    def __init__(self, title: str, window: Any):
        super().__init__(window if isinstance(window, QWidget) else None)
        self.window_owner = window
        self.setWindowTitle(title)
        self.setStyleSheet(DIALOG_STYLE + _RADIO_STYLE)
        self.setMinimumWidth(560)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(18, 16, 18, 14)
        self.box.setSpacing(6)

    def heading(self, text: str, space: int = 0) -> None:
        self.box.addSpacing(space)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet(_HEADING)
        self.box.addWidget(label)

    @staticmethod
    def hint(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #9aa0a6;")
        return label

    def radios(self, rows: Any, selected: Any) -> QButtonGroup:
        """One radio button per ``(value, text)``; a None value is shown but can't be picked."""
        group = QButtonGroup(self)
        for value, text in rows:
            button = QRadioButton(text.replace("&", "&&"))
            button.choice = value
            button.setEnabled(value is not None)
            button.setChecked(value is not None and value == selected)
            group.addButton(button)
            self.box.addWidget(button)
        return group

    def combo(self, rows: Any, selected: Any) -> QComboBox:
        combo = QComboBox()
        for value, text in rows:
            combo.addItem(text, value)
        combo.setCurrentIndex(max(0, combo.findData(selected)))
        style_combo(combo)
        return combo

    def add_warning(self) -> None:
        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #f07070;")
        self.warning.hide()
        self.box.addWidget(self.warning)

    def refused(self, problem: str) -> bool:
        """Show why the dialog can't be accepted yet; an empty ``problem`` hides the line."""
        self.warning.setText(problem)
        self.warning.setVisible(bool(problem))
        return bool(problem)

    def finish(self) -> None:
        """The "Don't ask again" box and the buttons."""
        self.box.addSpacing(8)
        self.dont_ask = _styled_checkbox(ss.DONT_ASK)
        self.box.addWidget(self.dont_ask)
        self.answer_buttons("Continue")

    def answer_buttons(self, accept: str) -> None:
        """``accept`` and Cancel, centered under the dialog's content."""
        self.box.addSpacing(8)
        self.ok, cancel = dialog_button(accept, "save"), dialog_button("Cancel", "close")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        self.box.addLayout(centered_buttons(self.ok, cancel))


class LanguageList(QTreeWidget):
    """The output languages to tick and drag into order."""

    def __init__(self, languages: Sequence[Tuple[str, bool]]):
        super().__init__()
        self.setColumnCount(2)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setToolTip(ss.LANGUAGES_TIP)
        self.setItemDelegateForColumn(0, CheckmarkDelegate(self))
        self.setColumnWidth(0, 30)
        self.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setMinimumHeight(190)
        for name, ticked in languages:
            item = QTreeWidgetItem(["", name])
            item.setFlags((item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsDropEnabled)   # moved, never nested
            item.setCheckState(0, Qt.Checked if ticked else Qt.Unchecked)
            self.addTopLevelItem(item)
        self.itemClicked.connect(
            lambda item, column: column and item.setCheckState(
                0, Qt.Unchecked if item.checkState(0) == Qt.Checked else Qt.Checked))

    def ticked(self) -> List[str]:
        items = (self.topLevelItem(row) for row in range(self.topLevelItemCount()))
        return [item.text(1) for item in items if item.checkState(0) == Qt.Checked]


class LanguagesDialog(_Question):
    """The output languages in the settings."""

    def __init__(self, config: dict, window: Any = None):
        super().__init__(ss.LANGUAGES_TEXT.rstrip(":"), window)
        self.setMinimumWidth(360)
        self.config = config
        self.languages = LanguageList(ss.language_choices(ss.load(config).languages))
        self.languages.setMinimumHeight(320)
        self.box.addWidget(self.languages, 1)
        self.box.addWidget(self.hint(ss.LANGUAGES_TIP))
        self.add_warning()
        self.answer_buttons("💾 Save")

    def accept(self) -> None:
        if not self.refused("" if self.languages.ticked() else ss.NO_LANGUAGE):
            saved_beep()
            super().accept()

    def answer(self) -> List[str]:
        return ss.kept_languages(self.config, self.languages.ticked())


def pick_languages(window: Any, config: dict) -> Optional[List[str]]:
    dialog = LanguagesDialog(config, window)
    try:
        return dialog.answer() if dialog.exec() == QDialog.Accepted else None
    finally:
        dialog.deleteLater()


class SourceDialog(_Question):
    """"Subtitles found": which subtitles are translated, or the audio."""

    def __init__(self, question: ss.SourceQuestion, window: Any = None):
        super().__init__(ss.SOURCE_TITLE, window)
        self.heading(question.text)
        self.choices = self.radios([(row.choice, row.label) for row in question.rows]
                                   + [(ss.TRANSCRIBE, ss.SOURCE_TRANSCRIBE)], question.selected)
        self.question = question
        self.others: Optional[QComboBox] = None
        if question.others:
            self.box.addSpacing(8)
            row = QHBoxLayout()
            row.addWidget(QLabel(ss.OTHERS_BEFORE))
            self.others = self.combo(question.other_languages, question.other_language)
            row.addWidget(self.others)
            row.addWidget(QLabel(ss.OTHERS_AFTER))
            row.addStretch()
            self.box.addLayout(row)
        self.finish()

    def answer(self) -> ss.SourceAnswer:
        return ss.SourceAnswer(self.choices.checkedButton().choice,
                               self.others.currentData() if self.others else self.question.other_language,
                               self.dont_ask.isChecked())


class OptionsDialog(_Question):
    """"Video translation": who transcribes, what is made and the languages."""

    def __init__(self, question: ss.OptionsQuestion, window: Any = None):
        super().__init__(ss.OPTIONS_TITLE, window)
        self.question = question
        self.backends = self.audio = None
        if question.transcribe:
            self.heading(ss.BACKEND_TEXT)
            self.backends = self.radios(question.backends, question.backend)
            row = QHBoxLayout()
            row.addWidget(QLabel(ss.AUDIO_LANGUAGE))
            self.audio = self.combo(ss.audio_languages(), question.audio_language)
            row.addWidget(self.audio)
            row.addStretch()
            if window is not None:
                from multi_api_key_manager import create_preview_pool_button
                row.addWidget(create_preview_pool_button(self, window, 'transcription', ss.KEYS_BUTTON))
            self.box.addLayout(row)
        self.heading(ss.OUTPUT_TEXT, 10 if question.transcribe else 0)
        self.outputs = self.radios(ss.OUTPUT_MODES, question.output_mode)
        self.heading(ss.LANGUAGES_TEXT, 10)
        self.languages = LanguageList(question.languages)
        self.box.addWidget(self.languages, 1)
        self.box.addWidget(self.hint(ss.LANGUAGES_TIP))
        self.box.addSpacing(6)
        self.style_row = StyleRow(question.style, question.output_format, owner=self)
        self.box.addWidget(self.style_row)
        self.add_warning()
        self.finish()

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() and getattr(self, "backends", None):
            # back from the Transcription Keys: they may have an API entry now
            self.question.api_entry = ss.first_api_entry(getattr(self.window_owner, "config", None) or {}) \
                or self.question.api_entry
            for button, (_value, text) in zip(self.backends.buttons(), self.question.backends):
                button.setText(text.replace("&", "&&"))

    def ticked(self) -> list:
        return self.languages.ticked()

    def accept(self) -> None:
        import transcription_core
        problem = "" if self.ticked() else ss.NO_LANGUAGE
        if not problem and self.backends and self.backends.checkedButton().choice == "api" and not self.question.api_entry:
            problem = transcription_core.NO_API_KEYS
        if not self.refused(problem):
            super().accept()

    def answer(self) -> ss.OptionsAnswer:
        return ss.OptionsAnswer(
            backend=self.backends.checkedButton().choice if self.backends else self.question.backend,
            audio_language=self.audio.currentData() if self.audio else self.question.audio_language,
            output_mode=self.outputs.checkedButton().choice, languages=self.ticked(), dont_ask=self.dont_ask.isChecked(),
            style=self.style_row.style_values if self.style_row.style_values != self.question.style else {})


# ---- the Progress Manager -----------------------------------------------------------------------------------------

_ICONS = {"pending": "⬜", "in progress": "🔄", "failed": "❌"}
_COLORS = {"pending": "#9aa0a6", "in progress": "#e6d27a", "failed": "#f07070"}


class VideoPage(QWidget):
    """A video's stages (its subtitles, the audio parts or pictures, the languages, the output) with what can be done again.
    ``owner`` is the main window (the Progress Manager's mixin)."""

    def __init__(self, owner: Any, folder: str, dialog: Any, add_languages: Optional[Callable[[str, list], Any]] = None):
        """``add_languages(video name, views)`` is told the languages that have a page of their own (``language_views``)."""
        super().__init__()
        self.owner, self.folder, self.dialog, self.add_languages = owner, folder, dialog, add_languages
        self.shown: Any = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.rows = QTreeWidget()
        self.rows.setHeaderLabels(["Step", "Status", "Details"])
        self.rows.setRootIsDecorated(False)
        self.rows.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.rows.setStyleSheet(DIALOG_STYLE)
        self.rows.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.rows.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.rows.itemSelectionChanged.connect(self._update_buttons)
        self.rows.itemDoubleClicked.connect(lambda item, _column: self.open_file(item.data(0, Qt.UserRole)))
        self.rows.setContextMenuPolicy(Qt.CustomContextMenu)
        self.rows.customContextMenuRequested.connect(self._menu)
        layout.addWidget(self.rows, 1)
        buttons = QHBoxLayout()
        self.parts = self._button(buttons, "🎙️ Transcribe Again", self.transcribe_again,
                                  "The next run sends the selected audio parts again and translates the batches they cover.")
        self.pictures = self._button(buttons, "🔤 Read the Pictures Again", self.read_pictures_again,
                                     "The next run reads the subtitle pictures again, with the OCR settings of now, and "
                                     "translates the lines that changed.")
        self.languages = self._button(buttons, "🔄 Retranslate Language", self.retranslate,
                                      "The next run translates the selected languages again from the first line.")
        self.output = self._button(buttons, "🎬 Make the Output Again", self.make_output,
                                   "Adds the finished languages to a new copy of the video now, without translating.")
        buttons.addStretch()
        layout.addLayout(buttons)
        self.refresh()
        timer = QTimer(self)
        timer.setInterval(1000)
        timer.timeout.connect(lambda: self.isVisible() and self.refresh())
        timer.start()

    def _button(self, layout: Any, text: str, run: Callable[[], Any], tip: str) -> Any:
        button = dialog_button(text, "save")
        button.setStyleSheet(button.styleSheet() + " QPushButton:disabled { background-color: #3a3a3a; color: #777777;"
                                                   " border-color: #444444; }")
        button.setToolTip(tip)
        button.clicked.connect(run)
        layout.addWidget(button)
        return button

    def refresh(self) -> None:
        record = job.load_record(self.folder)
        rows = job.stage_rows(self.folder, record)
        if self.add_languages is not None and record:
            QTimer.singleShot(0, self, lambda views=job.language_views(self.folder, record): self.add_languages(
                os.path.basename(str(record.get("video") or self.folder)), views))
        if rows == self.shown:
            self._update_buttons()
            return
        picked = {(row["kind"], row["key"]) for row in self.selected()}
        self.shown = rows
        self.rows.clear()
        for row in rows or [{"kind": "", "key": "", "label": job.ERR_NO_RECORD, "status": "pending", "text": "",
                             "detail": ""}]:
            icon = _ICONS.get(row["status"], "✅")
            item = QTreeWidgetItem([("      " if row["kind"] == "part" else "") + row["label"],
                                    f"{icon} {row['text']}" if row["text"] else "", row["detail"]])
            item.setForeground(1, QColor(_COLORS.get(row["status"], "#6ee7a8")))
            item.setToolTip(2, row["detail"])
            item.setData(0, Qt.UserRole, row)
            self.rows.addTopLevelItem(item)
            item.setSelected((row["kind"], row["key"]) in picked)
        self._update_buttons()

    def selected(self, kind: str = "") -> list:
        rows = [item.data(0, Qt.UserRole) for item in self.rows.selectedItems()]
        return [row for row in rows if not kind or row["kind"] == kind]

    def _update_buttons(self) -> None:
        from progress_core import any_job_running
        idle = not any_job_running(self.owner)
        kinds = {row["kind"] for row in self.shown or ()}
        self.parts.setVisible("pictures" not in kinds)
        self.pictures.setVisible("pictures" in kinds)
        self.parts.setEnabled(idle and bool(self.selected("part")))
        self.pictures.setEnabled(idle)
        self.languages.setEnabled(idle and bool(self.selected("language")))
        self.output.setEnabled(idle and any(row["kind"] == "language" and row["status"] == "done"
                                            for row in self.shown or ()))

    def _do(self, work: Callable[[], Any]) -> None:
        if self.owner._refuse_progress_write_while_job_runs(self.dialog):
            return
        try:
            work()
        except Exception as exc:
            self.owner._show_message('error', "Error", str(exc), parent=self.dialog)
        self.refresh()

    def transcribe_again(self) -> None:
        self._do(lambda: job.retranscribe_parts(self.folder, [row["key"] for row in self.selected("part")],
                                                self.owner.config, self.owner))

    def read_pictures_again(self) -> None:
        self._do(lambda: job.reread_pictures(self.folder))

    def retranslate(self) -> None:
        def work() -> None:
            for row in self.selected("language"):
                job.retranslate_language(self.folder, row["key"], self.owner.config, self.owner)
        self._do(work)

    def make_output(self) -> None:
        from qt_widget_helpers import run_with_progress

        self._do(lambda: run_with_progress(
            self.dialog, "Video", lambda _state, cancelled: job.write_output(
                self.folder, cancelled, self.owner.append_log, config=self.owner.config),
            text="Writing the video with its translated subtitles...", thread_name="VideoOutput"))

    def file_of(self, row: dict) -> str:
        return job.row_file(self.folder, job.load_record(self.folder), row)

    def open_file(self, row: dict) -> None:
        path = self.file_of(row)
        if path and os.path.exists(path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _menu(self, position: Any) -> None:
        item = self.rows.itemAt(position)
        if item is None:
            return
        menu = QMenu(self.rows)
        menu.setStyleSheet(CONTEXT_MENU_STYLE)
        path = self.file_of(item.data(0, Qt.UserRole))
        open_file = menu.addAction("📂 Open File")
        open_file.setEnabled(bool(path) and os.path.exists(path))
        open_folder = menu.addAction("📁 Open Folder")
        chosen = menu.exec(self.rows.viewport().mapToGlobal(position))
        if chosen is open_file:
            self.open_file(item.data(0, Qt.UserRole))
        elif chosen is open_folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder))