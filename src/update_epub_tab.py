"""The Progress Manager's "+ Update EPUB" tab (PySide6).

Two panels: the HTML files of the book's current source EPUB ("Current") and of a
newer EPUB the user picks ("After update"). New files are green, files whose text
the update replaces are orange (a warning), deleted files are red. The EPUBs are
read on a worker thread; the spinning Halgakos shows until the panels are ready.
Update applies the shown plan with the same confirm / apply / refresh steps as
``RetranslationMixin.update_source_epub``. The shared logic is ``source_update``
(also used by the Flet app).
"""

import os
import sys
import threading

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QSplitter, QStackedWidget, QVBoxLayout, QWidget)

import source_update
from qt_widget_helpers import HalgakosLoadingWidget

TAB_NAME = 'update_epub'

_LIST_STYLE = """
    QListWidget {
        background-color: #1f1f1f;
        color: white;
        border: 1px solid #4a5568;
        border-radius: 4px;
        padding: 4px;
        font-size: 9pt;
    }
    QListWidget::item { margin: 0px; padding: 1px 4px; }
    QListWidget::item:selected { background-color: #2d3748; }
"""
_BUTTON_STYLE = (
    "QPushButton { background-color:#3a3a3a; color:white; font-weight:bold; font-size:9pt; "
    "padding:4px 12px; border:1px solid #5a9fd4; border-radius:4px; }"
    "QPushButton:hover { background-color:#4a4a4a; }"
    "QPushButton:disabled { color:#777; border-color:#4a5568; }"
)
_PANEL_TITLE_STYLE = "color: #cbd5e1; font-size: 9pt; font-weight: bold;"
_NOTE_STYLE = "color: #94a3b8; font-size: 9pt;"


def halgakos_icon_path():
    base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, 'Halgakos.ico')


def halgakos_icon():
    path = halgakos_icon_path()
    return QIcon(path) if os.path.exists(path) else QIcon()


def _file_key(path):
    return os.path.normcase(os.path.abspath(str(path or '')))


def row_text(row):
    """``N. href`` plus the chapter's translation status when it has one."""
    text = f"{row.position + 1}. {row.name}"
    if row.translation:
        text += f"  [{row.translation}]"
    return text


def row_tooltip(row):
    parts = [row.name]
    if row.status:
        parts.append(row.status)
    if row.counterpart and row.counterpart != row.name:
        parts.append(f"↔ {row.counterpart}")
    return " · ".join(parts)


def fill_list(widget, rows):
    """Put ``rows`` (``source_update.FileRow``) in ``widget``, coloured by status."""
    widget.setUpdatesEnabled(False)
    try:
        widget.clear()
        for row in rows:
            item = QListWidgetItem(row_text(row))
            item.setData(Qt.UserRole, row.status)
            item.setToolTip(row_tooltip(row))
            colour = source_update.STATUS_COLOURS.get(row.status)
            if colour:
                item.setForeground(QColor(colour))
            if row.status == source_update.STATUS_OVERWRITTEN and row.translation:
                font = QFont(item.font())
                font.setBold(True)  # a translated chapter whose text changes: the important case
                item.setFont(font)
            widget.addItem(item)
    finally:
        widget.setUpdatesEnabled(True)


def counts_html(comparison):
    """The counts line with each count in its row colour (the panels' legend)."""
    text = comparison.counts_text
    if not text:
        return ''
    order = (source_update.STATUS_NEW, source_update.STATUS_OVERWRITTEN,
             source_update.STATUS_DELETED, source_update.STATUS_UNCHANGED)
    parts = []
    for status, part in zip(order, text.split(" · ")):
        colour = source_update.STATUS_COLOURS.get(status)
        parts.append(f'<span style="color:{colour};">{part}</span>' if colour else part)
    return " · ".join(parts)


class UpdateEpubPage(QWidget):
    """The tab's page: Pick new EPUB…, Update, the counts and warning lines, two panels."""

    def __init__(self, gui, window, parent=None):
        super().__init__(parent)
        self.gui = gui
        self.window_ = window
        self.comparison = None
        self.source_path = ''
        self._new_paths = {}  # file key -> the picked new EPUB
        self._token = 0
        self._loading_for = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.pick_button = QPushButton(source_update.PICK_BUTTON)
        self.pick_button.setStyleSheet(_BUTTON_STYLE)
        self.pick_button.clicked.connect(self.pick_new_epub)
        top.addWidget(self.pick_button)
        self.new_label = QLabel('')
        self.new_label.setStyleSheet(_NOTE_STYLE)
        top.addWidget(self.new_label, 1)
        self.update_button = QPushButton(source_update.CONFIRM_BUTTON)
        self.update_button.setStyleSheet(_BUTTON_STYLE)
        self.update_button.setEnabled(False)
        self.update_button.clicked.connect(self.apply_update)
        top.addWidget(self.update_button)
        layout.addLayout(top)

        self.counts_label = QLabel('')
        self.counts_label.setTextFormat(Qt.RichText)
        self.counts_label.setStyleSheet("color: #cbd5e1; font-size: 9pt; font-weight: bold;")
        layout.addWidget(self.counts_label)
        self.warning_label = QLabel('')
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(
            f"color: {source_update.STATUS_COLOURS[source_update.STATUS_OVERWRITTEN]}; "
            "font-size: 9pt; font-weight: bold;"
        )
        layout.addWidget(self.warning_label)
        self.note_label = QLabel('')
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet(_NOTE_STYLE)
        layout.addWidget(self.note_label)

        self.stack = QStackedWidget(self)
        self.loading = HalgakosLoadingWidget(source_update.LOADING, icon_path=halgakos_icon_path())
        self.stack.addWidget(self.loading)
        panels = QSplitter(Qt.Horizontal)
        panels.setChildrenCollapsible(False)
        self.current_list = self._panel(panels, source_update.CURRENT_PANEL)
        self.after_list = self._panel(panels, source_update.AFTER_PANEL)
        self.panels = panels
        self.stack.addWidget(panels)
        self.message = QLabel('')
        self.message.setAlignment(Qt.AlignCenter)
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #7a8a9e; font-size: 10pt; font-weight: bold; padding: 18px;")
        self.stack.addWidget(self.message)
        layout.addWidget(self.stack, 1)
        self._refresh_lines()

    def _panel(self, splitter, title):
        box = QWidget()
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.setSpacing(2)
        label = QLabel(title)
        label.setStyleSheet(_PANEL_TITLE_STYLE)
        box_layout.addWidget(label)
        widget = QListWidget()
        widget.setStyleSheet(_LIST_STYLE)
        widget.setUniformItemSizes(True)
        box_layout.addWidget(widget, 1)
        splitter.addWidget(box)
        return widget

    # -- the current file -------------------------------------------------

    def _current_file(self):
        try:
            return self.window_._pm_current_file()
        except (AttributeError, RuntimeError):
            return None

    def _output_dir(self, fp):
        dirs = getattr(self.window_, '_pm_images_output_dirs', None) or {}
        folder = dirs.get(_file_key(fp))
        return folder if folder and os.path.isdir(folder) else None

    def _set_tab_loading(self, loading):
        try:
            if loading:
                self.window_._pm_set_tab_loading(TAB_NAME)
            else:
                self.window_._pm_set_tab_count(TAB_NAME)
        except (AttributeError, RuntimeError):
            pass

    def is_loading(self):
        return self._loading_for is not None

    def load(self, fp=None, *, picked=False):
        """Read the file's panels on a worker thread; the spinner shows meanwhile."""
        fp = fp if fp is not None else self._current_file()
        self.source_path = str(fp or '')
        self._token += 1
        token = self._token
        self._loading_for = self.source_path
        new_path = self._new_paths.get(_file_key(fp)) if fp else None
        self.update_button.setEnabled(False)
        self.pick_button.setEnabled(False)
        self.stack.setCurrentWidget(self.loading)
        self._set_tab_loading(True)
        owner = self.gui._update_epub_owner()
        output_dir = self._output_dir(fp) if fp else None
        source = self.source_path

        def work():
            comparison, refusal, fatal = None, '', ''
            if new_path:
                try:
                    comparison = source_update.compare_update(
                        source, new_path, owner=owner, output_dir=output_dir,
                    )
                except source_update.UpdateRefused as exc:
                    refusal = str(exc)
                except Exception as exc:  # an unreadable EPUB must not leave the spinner up
                    refusal = str(exc)
            if comparison is None:
                try:
                    comparison = source_update.current_files(source, owner=owner, output_dir=output_dir)
                except source_update.UpdateRefused as exc:
                    fatal = str(exc)
                except Exception as exc:
                    fatal = str(exc)
            self._post(lambda: self._loaded(token, fp, comparison, refusal, fatal, picked))

        threading.Thread(target=work, name="update-epub-tab", daemon=True).start()

    def _post(self, callback):
        call_on_ui = getattr(self.window_, '_pm_call_on_ui', None)
        if callable(call_on_ui):
            call_on_ui(callback)
        else:  # no window bridge (tests): run in place
            callback()

    def _loaded(self, token, fp, comparison, refusal, fatal, picked):
        if token != self._token:
            return  # a newer load (another file, another pick) replaced this one
        self._loading_for = None
        self._set_tab_loading(False)
        self.pick_button.setEnabled(not fatal)
        if refusal:
            self._new_paths.pop(_file_key(fp), None)
        self.comparison = comparison
        if fatal:
            self.message.setText(fatal)
            self.stack.setCurrentWidget(self.message)
            self._refresh_lines()
            return
        fill_list(self.current_list, comparison.current)
        fill_list(self.after_list, comparison.after)
        self.stack.setCurrentWidget(self.panels)
        self._refresh_lines(refusal if not picked else '')
        if refusal and picked:
            self.gui._update_epub_refuse(self.window(), refusal)

    def _refresh_lines(self, note=''):
        comparison = self.comparison
        self.counts_label.setText(counts_html(comparison) if comparison else '')
        self.counts_label.setVisible(bool(comparison and comparison.counts_text))
        warning = comparison.warning_text if comparison else ''
        self.warning_label.setText(warning)
        self.warning_label.setVisible(bool(warning))
        self.note_label.setText(note)
        self.note_label.setVisible(bool(note))
        new_path = comparison.new_path if comparison else ''
        self.new_label.setText(os.path.basename(new_path) if new_path else '')
        self.new_label.setToolTip(new_path)
        self.update_button.setEnabled(bool(comparison and comparison.plan is not None))

    # -- actions ----------------------------------------------------------

    def pick_new_epub(self):
        source = self.source_path
        if not source:
            return None
        # The refusals before the picker, as update_source_epub (a running job, a missing source).
        refusal = source_update.check_refusal(source, owner=self.gui._update_epub_owner())
        if refusal:
            self.gui._update_epub_refuse(self.window(), refusal)
            return None
        new_path = self.gui._update_epub_pick_file(self.window(), source)
        if not new_path:
            return None
        self._new_paths[_file_key(source)] = new_path
        self.load(source, picked=True)
        return new_path

    def apply_update(self):
        """One confirmation (the counts, the warning, the plan), then apply and refresh."""
        comparison = self.comparison
        if comparison is None or comparison.plan is None:
            return None
        parent = self.window()
        if not self.gui._update_epub_confirm(parent, comparison.plan, comparison.confirm_text):
            return None
        result = self.gui._update_epub_apply(
            parent, comparison.plan, self.gui._update_epub_owner(), comparison.source_path,
        )
        if result is not None:
            self._new_paths.pop(_file_key(comparison.source_path), None)
            try:
                self.comparison = None
                self.load(comparison.source_path)  # an open window that was not rebuilt
            except RuntimeError:
                pass  # the refresh deleted the window
        return result


def build_update_epub_page(gui, window, host):
    """The Progress Manager tab factory: the page follows the window's current file and
    reads it each time the tab is entered."""
    page = UpdateEpubPage(gui, window, host)
    host.layout().addWidget(page)
    host._ue_page = page

    def on_shown():
        page.load()

    def on_file_changed(fp):
        try:
            if window._pm_current_tab_name() == TAB_NAME:
                page.load(fp)
        except RuntimeError:
            pass

    window._pm_tab_callbacks[TAB_NAME] = (on_shown, None)
    window._pm_file_changed_callbacks.append(on_file_changed)
    return page


__all__ = [
    'TAB_NAME', 'UpdateEpubPage', 'build_update_epub_page', 'counts_html', 'fill_list',
    'halgakos_icon', 'halgakos_icon_path', 'row_text',
]
