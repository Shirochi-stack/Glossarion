"""Interactive Images: the desktop (PySide6) layer over the shared cores.

- ``add_interactive_styles_rows``: the rows under Attach CSS in Other Settings (EPUB section).
- ``InteractiveImagesDialog``: profiles, images per chapter, prompts, models (+ the Image keys
  preview), max reference images, run options and the per-book reference images.
- ``InteractiveStylesDialog``: the 22 built-in CSS presets and the user's own, with a live preview
  (Qt WebEngine when the build has it, else a QTextBrowser).
- ``PlaceholderTextDialog``: the editable texts the placeholders expand to (right-click a prompt editor >
  "Edit placeholder text…").
- ``InteractiveImagesGalleryDialog``: the book's images as cards with multi-select delete; right-click a card >
  "Fix this image…" opens ``FixImageDialog`` (preset + editable text, run as an Interactive Images job).
- ``build_images_page``: the Progress Manager's Interactive Images tab.

All logic lives in ``interactive_images_core`` / ``interactive_images_progress_core`` /
``interactive_images_runner`` / ``interactive_css_presets``; this module only shows it. It never
imports ``epub_library`` (Lite builds exclude it and Qt WebEngine).
"""

import bisect
import os
import shutil
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import replace

from PySide6.QtCore import (QEvent, QFileSystemWatcher, QPoint, QPointF, QItemSelectionModel, QObject, QRect, QRectF,
                            QSize, QSizeF, QStandardPaths, Qt, QTimer, Signal)
from PySide6.QtGui import (QColor, QCursor, QFont, QIcon, QImageIOHandler, QImageReader, QKeySequence, QPainter,
                           QPainterPath, QPen, QPixmap, QShortcut)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListView, QListWidget,
                               QListWidgetItem, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QSpinBox, QSplitter, QStackedWidget, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser,
                               QVBoxLayout, QWidget)

import interactive_css_presets as presets
from qt_widget_helpers import FlowRow
import interactive_images_core as core
import interactive_images_media as iim
import interactive_images_progress_core as ipc
from qt_widget_helpers import (MENU_DISABLED_STYLE, HalgakosLoadingWidget, flash_saved, install_wrapped_tooltips, link_placeholders,
                               link_placeholders_in_label, paint_check_box)

# Qt WebEngine for the style preview (animations, hover, <details>); Lite builds have none.
try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWebEngineCore import QWebEngineSettings
    _HAS_WEBENGINE = True
except ImportError:
    _HAS_WEBENGINE = False

FALLBACK_NOTE = "Animations, hover and collapsibles need Qt WebEngine (not in Lite builds)"
#: The two pages of the settings dialog (named here, not at the addTab call: the settings schema generator would
#: otherwise file every key of the dialog under a tab).
TAB_TITLES = ("Settings", "Characters")
#: The images-per-chapter dropdown's first entry (stored as ``'auto'``)
PER_CHAPTER_AUTO_LABEL = core.AUTO_PER_CHAPTER_LABEL
SKIP_KEY = 'interactive_images_skip_without_glossary'   # "Skip chapters with no glossary" (both pages' checkbox)
SKIP_TOOLTIP = ("A chapter whose translated text mentions none of the selected characters (the glossary entries the "
                "Characters page's entry types and minimum letters pick, plus the characters you added by hand) "
                "gets no request and shows as Skipped; a later run checks it again. With no glossary and no "
                "added character nothing is skipped.")
IMAGE_WORKERS_KEY = 'interactive_images_image_workers'   # "Parallel image requests" (Settings page's dropdown)


def image_workers_label(value):
    """The dropdown text of a stored parallel-image-requests value: ``Auto`` or the count."""
    number = core.parse_image_workers(value)
    return core.IMAGE_WORKERS_AUTO_LABEL if number is None else str(number)


def media_label(value):
    """The dropdown text of a stored Media value: ``Images``, ``GIFs (experimental, expensive)`` or ``Mixed ...``."""
    return dict(core.media_options())[core.normalize_media(value)]


#: The Video output mode's two settings, which GIF mode shares: config key -> (owner attribute, Other Settings
#: combo attribute, fallback). The fallback is what a never-set key shows (a GIF is 5 s, not the Video mode's 60).
VIDEO_SETTINGS = {
    core.VIDEO_DURATION_KEY: ('nanogpt_video_duration_var', 'video_duration_combo', '5'),
    core.VIDEO_RESOLUTION_KEY: ('nanogpt_video_resolution_var', 'video_resolution_combo', '480p'),
}


def video_setting(owner, key):
    """What GIF mode uses for a shared video setting (what its dialog shows): the owner's variable (Other Settings'
    own state, which holds the Video mode's 60 s / 720p until someone picks a value) counts only when it was chosen
    or differs from the Video mode's default, else the GIF default 5 s / 480p; always a valid choice."""
    attr = VIDEO_SETTINGS[key][0]
    config = dict(_config(owner))
    value = getattr(owner, attr, None)
    if value not in (None, ''):
        config[key] = value
    return core.video_value(config, key)


def video_mode_setting(owner, key):
    """The value the Video output mode itself has for a shared setting (Other Settings' combo): the owner's
    variable, else the saved config, else the GIF default."""
    attr, _combo, fallback = VIDEO_SETTINGS[key]
    value = getattr(owner, attr, None)
    if value in (None, ''):
        value = _config(owner).get(key)
    return core.coerce_setting(key, value if value not in (None, '') else fallback)


def set_video_setting(owner, key, value):
    """Change a shared video setting: the config, the owner's variable (what the Video output mode reads) and both
    screens' combos follow (no signals), so changing it in Interactive Images or in Other Settings is one change."""
    attr, _combo, _fallback = VIDEO_SETTINGS[key]
    value = core.coerce_setting(key, value)
    _config(owner)[key] = value
    core.mark_video_chosen(_config(owner), key)   # picked on purpose: counts for GIFs even when it equals 60 s / 720p
    try:
        setattr(owner, attr, value)
    except Exception:
        pass
    sync_video_widgets(owner)


def sync_video_widgets(owner):
    """Show the shared video settings in Other Settings' combos and in an open Interactive Images dialog."""
    dialog = getattr(owner, '_interactive_images_dialog', None)
    targets = []
    for key, (_attr, combo_attr, _fallback) in VIDEO_SETTINGS.items():
        # Other Settings' combo shows the Video mode's own value, the dialog's what GIF mode uses; they are the same
        # value once either was changed (and differ only for a setting nobody has touched)
        targets.append((getattr(owner, combo_attr, None), video_mode_setting(owner, key)))
        if dialog is not None:
            targets.append((getattr(dialog, 'video_duration_combo' if key == core.VIDEO_DURATION_KEY
                                    else 'video_resolution_combo', None), video_setting(owner, key)))
    for combo, shown in targets:
        if combo is None:
            continue
        try:
            blocked = combo.blockSignals(True)
            if combo.findText(shown) < 0:
                combo.addItem(shown)
            combo.setCurrentText(shown)
            combo.blockSignals(blocked)
        except RuntimeError:
            pass


def per_chapter_label(value):
    """The dropdown text of a stored images-per-chapter value: ``Auto`` or the count."""
    text = core.normalize_per_chapter(value)
    return PER_CHAPTER_AUTO_LABEL if text == core.AUTO_PER_CHAPTER else text

#: The dialogs' own sheet (no QSpinBox / QLineEdit rule: the spin box stays native).
DIALOG_STYLE = """
QDialog { background-color: #1e1e1e; color: white; }
QLabel { color: #e2e8f0; }
QGroupBox { color: #5a9fd4; border: 1px solid #3a4555; border-radius: 4px; margin-top: 10px; padding-top: 12px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #5a9fd4; }
QPlainTextEdit, QTextBrowser { background-color: #2d2d2d; color: white; border: 1px solid #4a5568;
    border-radius: 3px; padding: 4px; }
QPushButton { background-color: #3d3d3d; color: white; border: 1px solid #4a5568; border-radius: 3px;
    padding: 5px 10px; }
QPushButton:hover { background-color: #4d4d4d; border-color: #5a9fd4; }
QPushButton:disabled { color: #777777; }
QComboBox { background-color: #2d2d2d; color: white; border: 1px solid #4a5568; border-radius: 3px; padding: 4px; }
QComboBox QAbstractItemView { background-color: #2d2d2d; color: white; selection-background-color: #5a9fd4; }
QTabWidget::pane { border: 1px solid #3a4555; }
QTabBar::tab { background: #2d2d2d; color: #cbd5e1; padding: 5px 12px; border: 1px solid #3a4555; }
QTabBar::tab:selected { background: #3a4555; color: white; }
QCheckBox { color: white; spacing: 6px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #5a9fd4; border-radius: 2px;
    background-color: #2d2d2d; }
QCheckBox::indicator:checked { background-color: #5a9fd4; border-color: #5a9fd4; }
QCheckBox::indicator:hover { border-color: #7bb3e0; }
QTableWidget, QListWidget { background-color: #252526; color: white; border: 1px solid #3a4555; }
QHeaderView::section { background-color: #2d2d2d; color: #cbd5e1; border: 1px solid #3a4555; padding: 3px; }
"""

_LINE_STYLE = ("QLineEdit { background-color: #2d2d2d; color: white; border: 1px solid #4a5568; "
               "border-radius: 3px; padding: 4px; }")


def _house_combo(combo, extra=""):
    """The app's dropdown (Halgakos arrow, mouse wheel off): ``qt_widget_helpers.style_combo``."""
    from qt_widget_helpers import style_combo
    style_combo(combo, extra)
    return combo


def _line(text='', placeholder=''):
    edit = QLineEdit(text)
    edit.setStyleSheet(_LINE_STYLE)
    if placeholder:
        edit.setPlaceholderText(placeholder)
    return edit


def _button_style(kind='default', compact=False):
    colors = {
        'primary': ('#2f5f8f', '#4a78a8', '#3f78ad'),
        'success': ('#2d6a4f', '#40916c', '#40916c'),
        'danger': ('#6f2f2f', '#944545', '#8a3a3a'),
        'accent': ('#5b3a8a', '#7a52b3', '#6d47a3'),
        'info': ('#17a2b8', '#138496', '#138496'),
        'default': ('#3d3d3d', '#4a5568', '#4d4d4d'),
    }
    background, border, hover = colors.get(kind, colors['default'])
    return (f"QPushButton {{ background-color: {background}; color: white; border: 1px solid {border}; "
            f"border-radius: 4px; padding: {'3px 7px' if compact else '4px 10px'}; font-weight: bold;"
            f"{' font-size: 8pt;' if compact else ''} }} "
            f"QPushButton:hover {{ background-color: {hover}; }} "
            f"QPushButton:disabled {{ color: #888888; background-color: {background}; }}")


def _button(text, kind='default', tooltip='', compact=False):
    """The app's button; ``compact``: the character cards' and the grids' smaller one."""
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.setCursor(Qt.PointingHandCursor)
    button.setStyleSheet(_button_style(kind, compact))
    if tooltip:
        button.setToolTip(tooltip)
    return button


STOP_TOOLTIP = ("Stop, the same as Stop Translation: with graceful stop on, the requests in flight finish first "
                "(click twice quickly to stop at once)")


class RunStopButton:
    """A run button that turns into its Stop while its job runs (as Run Translation becomes Stop Translation):
    ``set_running(True)`` shows ``stop_text`` in red and a click stops; ``stopping`` greys it out until the job
    ends. ``button`` is a QPushButton made with ``_button``; ``extra_style`` is appended to both styles."""

    def __init__(self, button, kind, stop_text, extra_style=''):
        self.button = button
        self.kind = kind
        self.text = button.text()
        self.tooltip = button.toolTip()
        self.stop_text = stop_text
        self.extra_style = extra_style
        self.running = False

    def set_running(self, running, stopping=False):
        button = self.button
        if running:
            if not self.running:   # keep the run label and tooltip as they are now (set_default changes them)
                self.text, self.tooltip = button.text(), button.toolTip()
            button.setText("Stopping…" if stopping else self.stop_text)
            button.setStyleSheet(_button_style('default' if stopping else 'danger') + self.extra_style)
            # stays clickable while stopping: a second click is the force stop, as on Stop Translation
            button.setToolTip(STOP_TOOLTIP)
            button.setEnabled(True)
        elif self.running:
            button.setText(self.text)
            button.setStyleSheet(_button_style(self.kind) + self.extra_style)
            button.setToolTip(self.tooltip)
        self.running = bool(running)


def _create_styled_checkbox(owner, text):
    """Other Settings' styled checkbox (the same name, so the settings schema generator reads its label)."""
    try:
        from other_settings import _create_styled_checkbox
        return _create_styled_checkbox(owner, text)
    except Exception:
        from PySide6.QtWidgets import QCheckBox
        return QCheckBox(text)


def _config(owner):
    config = getattr(owner, 'config', None)
    if not isinstance(config, dict):
        config = {}
        try:
            owner.config = config
        except Exception:
            pass
    return config


def _persist(owner):
    try:
        result = owner.save_config(show_message=False)
        return result is not False
    except Exception:
        return False


def _log(owner, message):
    try:
        owner.append_log(message)
    except Exception:
        print(message)


def _stay_above(window, owner_widget):
    """A parentless window kept above ``owner_widget`` (its spin box must not inherit an ancestor sheet)."""
    if owner_widget is None:
        return
    try:
        window.winId()
        owner_widget.window().winId()
        handle = window.windowHandle()
        parent_handle = owner_widget.window().windowHandle()
        if handle is not None and parent_handle is not None:
            handle.setTransientParent(parent_handle)
    except Exception:
        pass


OPENING_LABEL = "Opening…"   # no emoji: a colour emoji is wider than Qt measures it and was clipped


def _open_with_feedback(button, owner, attr, open_window):
    """Run ``open_window`` (it builds a window on the GUI thread) after ``button`` has painted "⏳ Opening…", then
    put its label back (owner 2026-12-06: the Settings button "still has a delay in feedback ... make it ... saying
    opening"). A click that closes the open window (``owner.<attr>`` visible) needs no label."""
    try:
        window = getattr(owner, attr, None) if attr else None
        closing = window is not None and window.isVisible()
    except RuntimeError:
        closing = False
    if closing or button.text() == OPENING_LABEL:
        if not closing:
            return   # a second click while it opens
        open_window()
        return
    label = button.text()
    min_width = button.minimumWidth()
    button.setMinimumWidth(max(min_width, button.width()))   # keep the button's size: the label never clips
    button.setText(OPENING_LABEL)
    button.setMinimumWidth(max(min_width, button.width(), button.sizeHint().width()))
    button.repaint()   # paint now: the window is built before the event loop paints again

    def run():
        try:
            open_window()
        finally:
            try:
                button.setText(label)
                button.setMinimumWidth(min_width)
            except RuntimeError:   # the panel closed meanwhile
                pass
    QTimer.singleShot(0, run)


def toggle_window(owner, attr, factory):
    """Show the window stored as ``owner.<attr>`` (made by ``factory()``), or close it when it is open:
    the button that opens it closes it on the second click."""
    window = getattr(owner, attr, None)
    try:
        if window is not None and window.isVisible():
            window.close()
            return None
    except RuntimeError:
        window = None
    if window is None:
        window = factory()
        window.setAttribute(Qt.WA_DeleteOnClose, True)
        window.destroyed.connect(lambda *_a, o=owner, a=attr: setattr(o, a, None) if getattr(o, a, None) is window
                                 else None)
        setattr(owner, attr, window)
    window.show()
    window.raise_()
    window.activateWindow()
    return window


PLACEHOLDER_TEXT_MENU_ACTION = "Edit placeholder text…"


def _placeholder_menu(editor, names, owner=None):
    """Right-click "Available placeholders" on a prompt editor (inserts the clicked one), plus -- with an
    ``owner`` -- "Edit placeholder text…" (the Glossary Manager's wording): the editable texts the step expands
    placeholders to (gender, image subjects, reference lines ...)."""
    def show_menu(pos):
        menu = editor.createStandardContextMenu()
        menu.setStyleSheet(CARD_MENU_STYLE)
        if names:
            sub = menu.addMenu("Available placeholders")
            for name in names:
                action = sub.addAction("{" + name + "}")
                action.triggered.connect(lambda _c=False, n=name: editor.insertPlainText("{" + n + "}"))
        if owner is not None:
            menu.addSeparator()
            edit = menu.addAction(PLACEHOLDER_TEXT_MENU_ACTION)
            edit.triggered.connect(lambda _c=False: open_placeholder_dialog(owner, editor.window()))
        menu.exec(editor.mapToGlobal(pos))
        menu.deleteLater()
    editor.setContextMenuPolicy(Qt.CustomContextMenu)
    editor.customContextMenuRequested.connect(show_menu)


def open_path(path, make=False):
    """Open a file or folder with the system's default application."""
    if make:
        os.makedirs(path, exist_ok=True)
    if not os.path.exists(path):
        return False
    try:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
    except Exception:
        return False


def _model_names():
    try:
        from model_options import get_model_options
        return list(get_model_options())
    except Exception:
        return []


def _model_combo(combo, placeholder, names=None):
    """An editable model dropdown (the model list, house style); the caller sets its text. ``names``: the list, () to
    add it later (:func:`_fill_model_combo`)."""
    combo.setEditable(True)
    combo.setInsertPolicy(QComboBox.NoInsert)
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    _house_combo(combo)
    combo.addItems(_model_names() if names is None else names)
    combo.lineEdit().setPlaceholderText(placeholder)
    combo.setMinimumWidth(320)
    return combo


def _fill_model_combo(combo, names):
    """Give a :func:`_model_combo` its list and keep its text."""
    text = combo.currentText()
    blocked = combo.blockSignals(True)
    combo.addItems(names)
    combo.setEditText(text)
    combo.blockSignals(blocked)


def _open_sources(owner, include_last=True):
    """The source files the user has open (selected files), then the last EPUB opened (``include_last``; with
    ``include_last='fallback'`` only when no file is selected)."""
    sources = []
    for attr in ('selected_files',):
        value = getattr(owner, attr, None)
        if isinstance(value, (list, tuple)):
            sources.extend(str(v) for v in value if v)
    last = _config(owner).get('last_epub_path')
    if last and (include_last is True or (include_last == 'fallback' and not sources)):
        sources.append(str(last))
    return sources


def confirm_existing_images(owner, parent, sources, question='', title=''):
    """Before Interactive Images is turned on / built for ``sources``: when a source EPUB already has pictures
    besides its cover, ask Continue / Cancel (``interactive_images_core.existing_images_warning``). True = go on.
    ``question`` / ``title``: the click's own question, asked in the same box (alone when there is no warning)."""
    sources = [s for s in sources or () if s]
    try:
        text = core.existing_images_warning(sources)
    except Exception:
        text = ''
    if not text and not question:
        return True
    asked = '\n\n'.join((question, text.removesuffix(" Continue?"))).strip() if question else text
    if not _ask(parent, question and title or core.EXISTING_IMAGES_TITLE, asked):
        return False
    if text:
        core.confirm_existing_images(sources)
    return True


def _book_output_dirs(owner, extra=None):
    """``[(label, output_dir)]`` for the books the user has open (selected files) plus ``extra``."""
    found = []

    def add(label, folder):
        if folder and os.path.isdir(folder) and all(os.path.normcase(folder) != os.path.normcase(f) for _l, f in found):
            found.append((label, folder))

    for label, folder in extra or ():
        add(label, folder)
    sources = _open_sources(owner)
    try:
        from progress_core import resolve_output_dir
    except Exception:
        resolve_output_dir = None
    for source in sources:
        if resolve_output_dir is None:
            break
        try:
            folder = resolve_output_dir(owner, source)
        except Exception:
            folder = None
        add(os.path.splitext(os.path.basename(source))[0], folder)
    return found


# =============================================================================================
# Style preview (Qt WebEngine, else QTextBrowser)
# =============================================================================================

class StylePreview(QWidget):
    """A live preview of the sample chapter under a stylesheet."""

    def __init__(self, parent=None, *, force_fallback=False):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.uses_webengine = bool(_HAS_WEBENGINE and not force_fallback)
        self._css = None
        if self.uses_webengine:
            self.view = QWebEngineView(self)
            try:
                self.view.settings().setAttribute(QWebEngineSettings.JavascriptEnabled, False)
            except Exception:
                pass
            self.note = None
        else:
            self.view = QTextBrowser(self)
            self.view.setOpenLinks(False)
            self.note = QLabel(FALLBACK_NOTE)
            self.note.setStyleSheet("color: #f6ad55; font-size: 9pt;")
            layout.addWidget(self.note)
        layout.addWidget(self.view, 1)

    def set_css(self, css):
        if css == self._css:
            return
        self._css = css
        document = presets.preview_document(css or '')
        if self.uses_webengine:
            self.view.setHtml(document)
        else:
            self.view.setHtml(document)


# =============================================================================================
# Styles dialog
# =============================================================================================

def store_style(owner, name, css):
    """Save ``css`` as the user preset ``name`` and make it the active preset (persisted). Returns
    ``(saved name, warnings)``."""
    config = _config(owner)
    name, warnings = presets.save_user_preset(config, name, css)
    config[presets.PRESET_KEY] = name
    _persist(owner)
    return name, warnings


def css_drop_paths(mime):
    """The local ``.css`` files a drag carries ([] for anything else)."""
    if mime is None or not mime.hasUrls():
        return []
    return [url.toLocalFile() for url in mime.urls()
            if url.isLocalFile() and url.toLocalFile().lower().endswith('.css')]


def import_css_styles(owner, paths, parent=None):
    """Store each ``.css`` file as a user style named after it (``interactive_css_presets.import_css_file``); the
    last one becomes the active style and every styles dropdown re-reads the list. Returns ``(name, warnings)``, or
    None when no file could be used (the user has been told)."""
    config = _config(owner)
    last, warnings = None, []
    for path in paths or []:
        try:
            name, adjusted = presets.import_css_file(config, path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(parent, "Upload CSS", f"{os.path.basename(path)}: {exc}")
            continue
        last = name
        warnings.extend(adjusted)
    if last is None:
        return None
    config[presets.PRESET_KEY] = last
    _persist(owner)
    notify_quick_controls(owner)
    return last, warnings


def upload_css_styles(owner, parent=None):
    """"📂 Upload CSS…": pick ``.css`` files and store them as user styles (``import_css_styles``)."""
    paths, _ = QFileDialog.getOpenFileNames(parent, "Upload CSS styles", "", "CSS Files (*.css)")
    return import_css_styles(owner, paths, parent) if paths else None


class CssDropFilter(QObject):
    """A ``.css`` file dropped on the watched widget becomes a user style (``import_css_styles``);
    ``on_imported(name, warnings)`` runs after."""

    def __init__(self, owner, on_imported=None, parent=None):
        super().__init__(parent)
        self.owner = owner
        self.on_imported = on_imported

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind in (QEvent.DragEnter, QEvent.DragMove):
            if css_drop_paths(event.mimeData()):
                event.acceptProposedAction()
                return True
        elif kind == QEvent.Drop:
            paths = css_drop_paths(event.mimeData())
            if paths:
                event.acceptProposedAction()
                result = import_css_styles(self.owner, paths, watched.window() if hasattr(watched, 'window') else None)
                if result is not None and self.on_imported is not None:
                    self.on_imported(*result)
                return True
        return False


def accept_css_drops(owner, widget, on_imported=None):
    """Let ``widget`` take ``.css`` files dropped on it as new user styles (``CssDropFilter``)."""
    widget.setAcceptDrops(True)
    drop_filter = CssDropFilter(owner, on_imported, widget)
    widget.installEventFilter(drop_filter)
    widget._css_drop_filter = drop_filter
    return drop_filter


def ask_style_request(parent=None):
    """The "New from prompt" description box: the text, or None when cancelled / empty."""
    request, ok = QInputDialog.getMultiLineText(
        parent, "New Style from Prompt", "Describe the style you want (it becomes {user_request} in the CSS prompt):")
    if not ok or not str(request).strip():
        return None
    return request


def store_generated_style(owner, request, css):
    """Store the text model's ``css`` for ``request`` as a new user preset (named from the request) and make it the
    active style. Returns the name."""
    name = presets.preset_name_for_request(_config(owner), request)
    name, _store_warnings = store_style(owner, name, css)
    return name


class StyleRequest(QObject):
    """"New from prompt" without a modal window: ``generate_stylesheet`` runs on a worker thread while the caller's
    window stays usable. On the GUI thread, ``finished(name, warnings)`` follows a stored style and ``failed(message)``
    an error or an empty reply. ``cancel()`` drops the reply (the request already sent is not recalled)."""

    finished = Signal(str, list)
    failed = Signal(str)

    def __init__(self, owner, request, parent=None):
        super().__init__(parent)
        self.owner = owner
        self.request = request
        self.cancelled = False
        self._outcome = {}
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)

    def start(self):
        from interactive_images_runner import generate_stylesheet

        config = _config(self.owner)

        def run():
            try:
                self._outcome['result'] = generate_stylesheet(config, self.request)
            except Exception as exc:  # noqa: BLE001 - reported on the GUI thread
                self._outcome['error'] = exc
            finally:
                self._outcome['done'] = True

        threading.Thread(target=run, name="InteractiveStyleRequest", daemon=True).start()
        self._timer.start()

    def running(self):
        return self._timer.isActive()

    def cancel(self):
        self.cancelled = True
        self._timer.stop()

    def _poll(self):
        if not self._outcome.get('done'):
            return
        self._timer.stop()
        if self.cancelled:
            return
        if 'error' in self._outcome:
            self.failed.emit(f"The text model did not return a stylesheet:\n{self._outcome['error']}")
            return
        css, warnings = self._outcome.get('result') or ('', [])
        if not str(css or '').strip():
            self.failed.emit("The text model returned no CSS.")
            return
        self.finished.emit(store_generated_style(self.owner, self.request, css), list(warnings or []))


def new_style_from_prompt(owner, parent=None):
    """Ask for a description, let the text model write the CSS and store it as a new user preset. Returns
    ``(name, warnings)``, or None when cancelled / nothing came back (the user has been told). The quick styles
    dropdown's entry (the Interactive Styles dialog uses ``StyleRequest``, which does not block it)."""
    request = ask_style_request(parent)
    if request is None:
        return None
    from interactive_images_runner import generate_stylesheet
    try:
        from qt_widget_helpers import run_with_progress
        # run_with_progress calls work(state, cancelled)
        outcome = run_with_progress(parent, "Writing the style", lambda _state, _cancelled: generate_stylesheet(
            _config(owner), request), text="Asking the text model for a stylesheet…")
    except Exception as exc:
        QMessageBox.warning(parent, "New Style", f"The text model did not return a stylesheet:\n{exc}")
        return None
    if outcome is None:  # cancelled
        return None
    css, warnings = outcome
    if not str(css or '').strip():
        QMessageBox.warning(parent, "New Style", "The text model returned no CSS.")
        return None
    return store_generated_style(owner, request, css), warnings


class InteractiveStylesDialog(QDialog):
    """The CSS presets: pick one, duplicate a built-in, write one from a prompt, edit, save, delete, apply to a book."""

    preset_changed = Signal(str)

    def __init__(self, owner, parent=None, *, output_dir=None, force_fallback=False):
        super().__init__(parent)
        self.owner = owner
        self.output_dir = output_dir
        self.setWindowTitle("Interactive Styles")
        self.setStyleSheet(DIALOG_STYLE)
        self._wrapped_tooltips = install_wrapped_tooltips(self)   # long plain tooltips wrap (also the ones set later)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.62), int(screen.height() * 0.72))
        layout = QVBoxLayout(self)

        intro = QLabel("CSS-only styles for the translated chapters (EPUB readers strip scripts). Every rule is scoped "
                       "under a .glx- class, so a style only touches what Interactive Images marked. The book's "
                       "stylesheet is glossarion_interactive.css; while Interactive styles is on it replaces Attach CSS. "
                       "Drop .css files here to add them as styles.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #a0aec0;")
        layout.addWidget(intro)

        row = QHBoxLayout()
        row.addWidget(QLabel("Style:"))
        self.combo = _house_combo(QComboBox())
        self.combo.setMinimumWidth(260)
        row.addWidget(self.combo)
        self.duplicate_btn = _button("⧉ Duplicate", 'default', "Make an editable copy of this style")
        self.prompt_btn = _button("✨ New from prompt…", 'accent', "Describe a style; the text model writes the CSS")
        self.upload_btn = _button("📂 Upload CSS…", 'default',
                                  "Add .css files as styles of your own (or drop them on this window)")
        self.edit_btn = _button("✏ Edit CSS", 'default', "Show or hide the CSS editor")
        self.save_btn = _button("💾 Save", 'primary', "Save this style's CSS")
        self.delete_btn = _button("🗑 Delete", 'danger', "Delete this user style")
        self.apply_btn = _button("📌 Apply to book…", 'success', "Write this style as a book's glossarion_interactive.css")
        for button in (self.duplicate_btn, self.prompt_btn, self.upload_btn, self.edit_btn, self.save_btn,
                       self.delete_btn, self.apply_btn):
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)

        # "New from prompt" runs here, not in a modal window: a status line, a busy bar and Cancel
        self.style_request = None
        self.request_row = QWidget()
        request_layout = QHBoxLayout(self.request_row)
        request_layout.setContentsMargins(0, 0, 0, 0)
        request_layout.setSpacing(8)
        self.request_label = QLabel("✨ Writing the style: asking the text model for a stylesheet…")
        self.request_label.setStyleSheet("color: #c4b5fd;")
        request_layout.addWidget(self.request_label)
        self.request_bar = QProgressBar()
        self.request_bar.setRange(0, 0)
        self.request_bar.setFixedHeight(10)
        self.request_bar.setTextVisible(False)
        request_layout.addWidget(self.request_bar, 1)
        self.request_cancel_btn = _button("Cancel", 'default', "Stop waiting for this style (the reply is dropped)")
        self.request_cancel_btn.clicked.connect(self._cancel_style_request)
        request_layout.addWidget(self.request_cancel_btn)
        self.request_row.hide()
        layout.addWidget(self.request_row)

        self.warnings = QLabel("")
        self.warnings.setWordWrap(True)
        self.warnings.setStyleSheet("color: #f6ad55; font-size: 9pt;")
        self.warnings.hide()
        layout.addWidget(self.warnings)

        splitter = QSplitter(Qt.Horizontal)
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFont('Consolas', 9))
        self.editor.hide()
        splitter.addWidget(self.editor)
        self.preview = StylePreview(force_fallback=force_fallback)
        splitter.addWidget(self.preview)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(300)
        self._debounce.timeout.connect(lambda: self.preview.set_css(self.editor.toPlainText()))
        self.editor.textChanged.connect(self._debounce.start)

        self.combo.currentTextChanged.connect(self._on_select)
        self.duplicate_btn.clicked.connect(self._duplicate)
        self.prompt_btn.clicked.connect(self._new_from_prompt)
        self.upload_btn.clicked.connect(self._upload_css)
        # a .css file dropped on the window (or the CSS editor) becomes a style of your own
        accept_css_drops(owner, self, on_imported=self._show_imported)
        accept_css_drops(owner, self.editor.viewport(), on_imported=self._show_imported)
        self.edit_btn.clicked.connect(lambda: self.editor.setVisible(not self.editor.isVisible()))
        self.save_btn.clicked.connect(self._save)
        self.delete_btn.clicked.connect(self._delete)
        self.apply_btn.clicked.connect(self._apply_to_book)
        self._fill(presets.active_preset_name(_config(owner)))

    # ---- helpers --------------------------------------------------------------------------------
    def _fill(self, selected):
        blocked = self.combo.blockSignals(True)
        try:
            self.combo.clear()
            self.combo.addItems(presets.preset_names(_config(self.owner)))
            index = self.combo.findText(selected)
            self.combo.setCurrentIndex(max(0, index))
        finally:
            self.combo.blockSignals(blocked)
        self._on_select(self.combo.currentText())

    def current_name(self):
        return self.combo.currentText()

    def _on_select(self, name):
        config = _config(self.owner)
        css = presets.preset_css(config, name) or ''
        builtin = presets.is_builtin_preset(name)
        blocked = self.editor.blockSignals(True)
        self.editor.setPlainText(css)
        self.editor.blockSignals(blocked)
        self.editor.setReadOnly(builtin)
        self.save_btn.setEnabled(not builtin)
        self.delete_btn.setEnabled(not builtin)
        self.preview.set_css(css)
        self._show_warnings([])
        if name and config.get(presets.PRESET_KEY) != name:
            config[presets.PRESET_KEY] = name
            _persist(self.owner)
        self.preset_changed.emit(name)
        # every styles dropdown (quick controls, Other Settings) re-reads the list and the active style: this also
        # runs after a new / duplicated / saved / deleted style (all of them end in _fill -> here)
        notify_quick_controls(self.owner)

    def _show_warnings(self, warnings):
        if warnings:
            self.warnings.setText("Adjusted: " + "; ".join(warnings[:6]) + (" …" if len(warnings) > 6 else ""))
            self.warnings.show()
        else:
            self.warnings.hide()

    def _store(self, name, css):
        name, warnings = store_style(self.owner, name, css)
        self._fill(name)
        self._show_warnings(warnings)
        return name

    # ---- actions --------------------------------------------------------------------------------
    def _duplicate(self):
        config = _config(self.owner)
        base = self.current_name()
        name = presets.duplicate_name(config, base)
        self._store(name, self.editor.toPlainText() or presets.preset_css(config, base) or '')
        self.editor.show()

    def _save(self):
        name = self.current_name()
        if presets.is_builtin_preset(name):
            return
        css = self.editor.toPlainText()
        # the click shows at once (green Saved! and the sound); storing, the config save and the preview rebuild run
        # right after it has painted (owner 2026-12-18: "the save button ... seems to have a slow response time")
        try:
            from qt_widget_helpers import flash_saved
            flash_saved(self.save_btn)
        except Exception:
            pass
        QTimer.singleShot(0, lambda: self._store_if_open(name, css))

    def _store_if_open(self, name, css):
        try:
            self._store(name, css)
        except RuntimeError:   # the window closed before the save ran: store without it
            store_style(self.owner, name, css)

    def _delete(self):
        name = self.current_name()
        if presets.is_builtin_preset(name):
            return
        try:
            from review_dialog import confirm_prompt_profile_action
            if not confirm_prompt_profile_action(self, "Delete Style", f"Delete the style '{name}'?"):
                return
        except Exception:
            pass
        presets.delete_user_preset(_config(self.owner), name)
        _persist(self.owner)
        self._fill(presets.active_preset_name(_config(self.owner)))

    def _new_from_prompt(self):
        """Ask for a description, then write the style in the background (``StyleRequest``): the dialog stays usable,
        only this button waits; the new style is selected when it arrives."""
        if self.style_request is not None and self.style_request.running():
            return
        request = ask_style_request(self)
        if request is None:
            return
        self.style_request = StyleRequest(self.owner, request, self)
        self.style_request.finished.connect(self._on_style_written)
        self.style_request.failed.connect(self._on_style_failed)
        self.prompt_btn.setEnabled(False)
        self.request_row.show()
        self.style_request.start()

    def _end_style_request(self):
        self.prompt_btn.setEnabled(True)
        self.request_row.hide()

    def _cancel_style_request(self):
        if self.style_request is not None:
            self.style_request.cancel()
        self._end_style_request()

    def _on_style_written(self, name, warnings):
        self._end_style_request()
        # the new style shows in the preview; the CSS editor stays as it was (owner 2026-12-18: a written style
        # switched the window to Edit CSS instead of the preview)
        self._fill(name)
        self._show_warnings(warnings)

    def _on_style_failed(self, message):
        self._end_style_request()
        QMessageBox.warning(self, "New Style", message)

    def _upload_css(self):
        result = upload_css_styles(self.owner, self)
        if result is not None:
            self._show_imported(*result)

    def _show_imported(self, name, warnings):
        self._fill(name)
        self._show_warnings(warnings)

    def _apply_to_book(self):
        folder = self.output_dir
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Select the book's output folder")
        if not folder:
            return
        css = self.editor.toPlainText() if not presets.is_builtin_preset(self.current_name()) else \
            presets.preset_css(_config(self.owner), self.current_name())
        path, warnings = presets.write_book_stylesheet(folder, css or '')
        self._show_warnings(warnings)
        _log(self.owner, f"🎨 Interactive styles '{self.current_name()}' written to {path}")
        QMessageBox.information(self, "Interactive Styles",
                                f"Wrote {os.path.basename(path)} for this book.\nIt is linked when the EPUB is compiled.")


# =============================================================================================
# Placeholder texts (right-click a prompt > "Edit placeholder text...") and the Auto ratio picker
# =============================================================================================

class PlaceholderTextDialog(QDialog):
    """Pick a placeholder, edit the text it expands to, Save / Reset. The texts the step puts into a request
    (gender wording, image subjects, reference lines) are all here, never in code; an empty text expands to
    nothing."""

    def __init__(self, owner, parent=None, *, select=None):
        super().__init__(parent)
        self.owner = owner
        self.setWindowTitle("Placeholder Text")
        self.setObjectName("interactive_placeholder_text_dialog")
        self.setStyleSheet(DIALOG_STYLE)
        self._wrapped_tooltips = install_wrapped_tooltips(self)   # long plain tooltips wrap (also the ones set later)
        self.resize(720, 480)
        self.items = core.placeholder_text_defs()
        self.defaults = {item['name']: item['default'] for item in self.items}
        self.notes = {item['name']: item['note'] for item in self.items}
        self.drafts = {}
        self.name = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Placeholder:"))
        self.combo = _house_combo(QComboBox())
        self.combo.setMinimumWidth(280)
        for item in self.items:
            self.combo.addItem("{" + item['name'] + "}", item['name'])
        row.addWidget(self.combo)
        row.addStretch(1)
        layout.addLayout(row)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        layout.addWidget(self.note)
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFont('Consolas', 9))
        layout.addWidget(self.editor, 1)
        # the {tokens} of this text (and the placeholders its note names) look like links with a tooltip
        self._token_links = link_placeholders(
            self.editor, lambda: core.PLACEHOLDER_TEXT_TOKENS.get(self.name, ()),
            lambda name: core.describe_placeholder(name, _config(self.owner), owner=self.owner))
        self._note_names = (set(core.PLANNER_PLACEHOLDERS) | set(core.IMAGE_PLACEHOLDERS)
                            | set(core.GIF_PLACEHOLDERS)
                            | set(core.PLACEHOLDER_TOKEN_DESCRIPTIONS) | {item['name'] for item in self.items})
        self.status = QLabel("")
        self.status.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.save_btn = _button("💾 Save", 'primary', "Save this placeholder's text")
        self.reset_btn = _button("Reset to Default", 'default')
        self.reset_all_btn = _button("Reset All to Defaults", 'danger')
        close_btn = _button("Close")
        for button in (self.save_btn, self.reset_btn, self.reset_all_btn):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        self.combo.currentIndexChanged.connect(self._on_select)
        self.editor.textChanged.connect(self._refresh_status)
        self.save_btn.clicked.connect(self.save)
        self.reset_btn.clicked.connect(self.reset)
        self.reset_all_btn.clicked.connect(self.reset_all)
        close_btn.clicked.connect(self.close)
        index = self.combo.findData(select) if select else 0
        self.combo.setCurrentIndex(max(0, index))
        self._on_select(self.combo.currentIndex())

    def effective(self, name):
        return core.placeholder_text(_config(self.owner), name)

    def _remember(self):
        if self.name is None:
            return
        text = self.editor.toPlainText()
        if text != self.effective(self.name):
            self.drafts[self.name] = text
        else:
            self.drafts.pop(self.name, None)

    def _on_select(self, index):
        if index < 0:
            return
        self._remember()
        self.name = self.combo.itemData(index)
        blocked = self.editor.blockSignals(True)
        try:
            self.editor.setPlainText(self.drafts.get(self.name, self.effective(self.name)))
        finally:
            self.editor.blockSignals(blocked)
        link_placeholders_in_label(
            self.note, self._note_names, lambda name: core.describe_placeholder(name, _config(self.owner)),
            text=self.notes[self.name])
        self._refresh_status()

    def _refresh_status(self):
        if self.name is None:
            return
        text = self.editor.toPlainText()
        label = "Edited" if self.effective(self.name) != self.defaults[self.name] else "Default text"
        if text != self.effective(self.name):
            label += " (unsaved changes)"
        self.status.setText(label)

    def save(self):
        if self.name is None:
            return
        core.set_placeholder_text(_config(self.owner), self.name, self.editor.toPlainText())
        _persist(self.owner)
        self.drafts.pop(self.name, None)
        self._refresh_status()
        try:
            from qt_widget_helpers import flash_saved
            flash_saved(self.save_btn)
        except Exception:
            pass

    def reset(self):
        if self.name is None:
            return
        self.editor.setPlainText(self.defaults[self.name])

    def reset_all(self):
        try:
            from review_dialog import confirm_prompt_profile_action
            if not confirm_prompt_profile_action(self, "Reset Placeholder Texts",
                                                 "Reset every placeholder text to its default?"):
                return
        except Exception:
            pass
        config = _config(self.owner)
        for name, default in self.defaults.items():
            core.set_placeholder_text(config, name, default)
        _persist(self.owner)
        self.drafts.clear()
        self._on_select(self.combo.currentIndex())


def open_placeholder_dialog(owner, anchor=None, select=None):
    """The placeholder text window (toggles: a second call closes it)."""
    def make():
        dialog = PlaceholderTextDialog(owner, None, select=select)
        _stay_above(dialog, anchor)
        return dialog
    return toggle_window(owner, '_interactive_placeholder_dialog', make)


class RatioPopup(QFrame):
    """The Auto aspect ratio's checklist: the ratios an image may get, one picked at random for each image."""

    changed = Signal(list)
    #: A click on the button within this many seconds of the list closing is the click that closed it.
    TOGGLE_SECONDS = 0.3

    def __init__(self, owner, selected, parent=None):
        super().__init__(parent, Qt.Popup)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("QFrame { background-color: #252525; border: 1px solid #5a9fd4; } "
                           "QLabel { color: #9ca3af; border: none; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)
        hint = QLabel("Auto picks one of the ticked ratios for each image")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.boxes = {}
        for ratio in core.ASPECT_CHOICES:
            box = _create_styled_checkbox(owner, ratio)
            box.setChecked(ratio in selected)
            box.toggled.connect(lambda _c=False: self.changed.emit(self.selected()))
            layout.addWidget(box)
            self.boxes[ratio] = box
        #: when the list last closed (time.monotonic)
        self.closed_at = 0.0

    def selected(self):
        return [ratio for ratio in core.ASPECT_CHOICES if self.boxes[ratio].isChecked()]

    def set_selected(self, selected):
        for ratio, box in self.boxes.items():
            blocked = box.blockSignals(True)
            box.setChecked(ratio in selected)
            box.blockSignals(blocked)

    def hideEvent(self, event):
        self.closed_at = time.monotonic()
        super().hideEvent(event)

    def popup_below(self, button):
        self.adjustSize()
        self.move(button.mapToGlobal(button.rect().bottomLeft()))
        self.show()


#: The steps of each reference choice (``build_character_references(steps=...)``).
REFERENCE_STEPS = {'profile': ('profile',), 'art': ('art',), 'both': ('profile', 'art')}
#: a card's Add additional art button (:func:`core.additional_sheets`)
ADDITIONAL_ART_LABEL = core.ADDITIONAL_ART_LABEL
ADDITIONAL_ART_STEP = core.ADDITIONAL_ART_STEP
#: ``(choice, label, tooltip)``: the menu of the Generate buttons (Progress Manager and Characters page).
REFERENCE_CHOICES = (
    ('profile', "Profiles only (review first)",
     "Write the missing profiles, then stop: read and edit them in the Characters tab before any picture is drawn"),
    ('art', "Art from profiles", "Draw the missing reference pictures from the profiles (a profile is written first "
                                 "only for a character that has none)"),
    ('both', "Profiles + art", "Write the missing profiles and draw the missing reference pictures"),
)


#: ``(choice, label, tooltip)``: the menu of a character card's Replace art button (shared with Flet)
REPLACE_ART_CHOICES = core.REPLACE_ART_CHOICES


class VersionCountPopup(QFrame):
    """Regenerate art ▾: how many new versions to draw at once (a native spinbox, any count from 1) and Generate.
    The ▾ toggles it (:meth:`toggle_below`); ``chosen(count)`` on Generate (or Enter)."""

    chosen = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Popup)
        self.setObjectName("version_count_popup")
        self.setFrameShape(QFrame.StyledPanel)
        # by object name only: a QFrame rule would reach the label (a QFrame) and nothing may style the spinbox
        self.setStyleSheet("#version_count_popup { background-color: #252525; border: 1px solid #5a9fd4; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        row = QHBoxLayout()
        self.label = QLabel(core.REGENERATE_VERSIONS_LABEL)
        self.label.setStyleSheet("QLabel { color: white; border: none; background: transparent; }")
        self.label.setToolTip(core.REGENERATE_VERSIONS_TIP)
        self.spin = QSpinBox()   # native (no stylesheet reaches it)
        self.spin.setRange(1, core.MAX_REGENERATE_VERSIONS)
        self.spin.setValue(1)
        self.spin.setFixedWidth(96)
        self.spin.wheelEvent = lambda event: event.ignore()
        self.spin.setToolTip(core.REGENERATE_VERSIONS_TIP)
        row.addWidget(self.label)
        row.addWidget(self.spin)
        layout.addLayout(row)
        self.go_btn = _button("🎨 Generate", 'accent', core.REGENERATE_VERSIONS_TIP)
        self.go_btn.setAutoDefault(False)
        layout.addWidget(self.go_btn)
        self.go_btn.clicked.connect(self._go)
        self.spin.lineEdit().returnPressed.connect(self._go)
        self.closed_at = 0.0

    def _go(self):
        count = int(self.spin.value())
        self.hide()
        self.chosen.emit(count)

    def hideEvent(self, event):
        self.closed_at = time.monotonic()
        super().hideEvent(event)

    def toggle_below(self, widget):
        """Open under ``widget``; a click while it is open closes it (the click outside has just done so)."""
        if self.isVisible():
            self.hide()
        elif time.monotonic() - self.closed_at >= RatioPopup.TOGGLE_SECONDS:
            self.adjustSize()
            self.move(widget.mapToGlobal(widget.rect().bottomLeft()))
            self.show()
            self.spin.setFocus()
            self.spin.selectAll()
        return self


class ReferenceChoicePopup(QFrame):
    """The menu of a Generate button: its three choices as a popup list (the button toggles it). ``choices``
    (``(choice, label, tooltip)``) gives another button its own list."""

    chosen = Signal(str)
    TOGGLE_SECONDS = RatioPopup.TOGGLE_SECONDS

    def __init__(self, parent=None, choices=REFERENCE_CHOICES):
        super().__init__(parent, Qt.Popup)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("QFrame { background-color: #252525; border: 1px solid #5a9fd4; } "
                           "QPushButton { background-color: transparent; color: white; border: none; "
                           "padding: 6px 12px; text-align: left; } "
                           "QPushButton:hover { background-color: #3a5a7a; } "
                           "QPushButton:disabled { color: #6b7280; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(0)
        self.note = QLabel("")   # how many selected characters already have your art (hidden when none)
        self.note.setStyleSheet("QLabel { color: #9aa0a6; border: none; padding: 4px 12px; font-size: 9pt; }")
        self.note.hide()
        layout.addWidget(self.note)
        self.buttons = {}
        for choice, label, tooltip in choices:
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(tooltip)
            button.clicked.connect(lambda _c=False, c=choice: self._pick(c))
            layout.addWidget(button)
            self.buttons[choice] = button
        self.closed_at = 0.0

    def _pick(self, choice):
        self.hide()
        self.chosen.emit(choice)

    def hideEvent(self, event):
        self.closed_at = time.monotonic()
        super().hideEvent(event)

    def popup_below(self, widget, up=False):
        """Open under ``widget``, or over it when ``up`` (a toolbar at the bottom of a window) or when the screen
        has no room below."""
        self.adjustSize()
        below = widget.mapToGlobal(widget.rect().bottomLeft())
        if not up:
            screen = widget.screen()
            up = screen is not None and below.y() + self.height() > screen.availableGeometry().bottom()
        self.move(widget.mapToGlobal(widget.rect().topLeft()) - QPoint(0, self.height()) if up else below)
        self.show()


class ReferenceSplitButton(QWidget):
    """A Generate button with a ▾ part that opens the three choices (profiles only / art from profiles / both).
    A click on the label runs the default choice; ``triggered`` carries the choice. The ▾ toggles the menu."""

    triggered = Signal(str)
    stop_clicked = Signal()   # a click on the label while it is the Stop (set_running)

    _MAIN_EXTRA = " QPushButton { border-top-right-radius: 0; border-bottom-right-radius: 0; }"

    def __init__(self, text, kind, tooltip='', default='both', parent=None, up=False, menu=True,
                 choices=REFERENCE_CHOICES, arrow_tip="Choose what to generate: profiles only, art from profiles, or both",
                 compact=False):
        super().__init__(parent)
        self.menu = menu   # False: a plain button that always runs ``default`` (no ▾)
        self.default_choice = default
        self.note_provider = None   # () -> the menu's note line, read each time the menu opens
        self.enabled_provider = None   # (choice) -> whether its row can be clicked, read each time the menu opens
        self.up = up   # the menu opens over the button (a toolbar at the bottom of a window)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.main = _button(text, kind, tooltip, compact)
        self.arrow = _button("▾", kind, arrow_tip, compact)
        if menu:
            self.main.setStyleSheet(self.main.styleSheet() + self._MAIN_EXTRA)
        else:
            self.arrow.hide()
        self.arrow.setStyleSheet(self.arrow.styleSheet() +
                                 " QPushButton { border-top-left-radius: 0; border-bottom-left-radius: 0; "
                                 "border-left: 1px solid #1e1e1e; padding: %s; }" % ("3px 5px" if compact else "4px 7px"))
        layout.addWidget(self.main)
        layout.addWidget(self.arrow)
        self.popup = ReferenceChoicePopup(self, choices)
        self.popup.chosen.connect(self.triggered)
        self.run_stop = RunStopButton(self.main, kind, "⏹ Stop generating")
        self.main.clicked.connect(self._main_clicked)
        self.arrow.clicked.connect(lambda _c=False: self.open_menu())

    def _main_clicked(self, _checked=False):
        if self.run_stop.running:
            self.stop_clicked.emit()
        elif self.default_choice is None:   # a plain dropdown: the label opens the menu too
            self.open_menu()
        else:
            self.triggered.emit(self.default_choice)

    def set_running(self, running, stopping=False):
        """The label becomes ⏹ Stop generating (a click emits ``stop_clicked``) and the ▾ hides while the
        references are generated; the whole button is enabled then."""
        if running:
            self.popup.hide()
            self.setEnabled(True)
        self.run_stop.set_running(running, stopping)
        self.arrow.setVisible(self.menu and not running)
        extra = '' if running or not self.menu else self._MAIN_EXTRA   # alone, the label gets its round corners back
        self.main.setStyleSheet(self.main.styleSheet().replace(self._MAIN_EXTRA, '') + extra)

    def setFixedHeight(self, height):
        super().setFixedHeight(height)
        self.main.setFixedHeight(height)
        self.arrow.setFixedHeight(height)

    def set_note(self, text):
        """The line at the top of the menu ('' hides it)."""
        self.popup.note.setText(text)
        self.popup.note.setVisible(bool(text))

    def set_default(self, choice, tooltip=None):
        self.default_choice = choice
        if tooltip is not None:
            self.main.setToolTip(tooltip)

    def open_menu(self):
        """Open the choices; a click while they are open closes them (the click outside has just done so)."""
        popup = self.popup
        if popup.isVisible():
            popup.hide()
        elif time.monotonic() - popup.closed_at >= popup.TOGGLE_SECONDS:
            if callable(self.note_provider):   # read when the menu opens, not on every button refresh
                self.set_note(self.note_provider())
            if callable(self.enabled_provider):
                for choice, button in popup.buttons.items():
                    button.setEnabled(bool(self.enabled_provider(choice)))
            popup.popup_below(self, self.up)
        return popup


# =============================================================================================
# Settings dialog
# =============================================================================================

class InteractiveImagesDialog(QDialog):
    """Interactive Images settings: profile, images per chapter, prompts, models, references."""

    def __init__(self, owner, parent=None, *, output_dir=None):
        super().__init__(parent)
        self.owner = owner
        self.setWindowTitle("Interactive Images")
        self._wrapped_tooltips = install_wrapped_tooltips(self)   # long plain tooltips wrap (also the ones set later)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.6), int(screen.height() * 0.78))
        config = _config(owner)
        settings = core.settings_from_config(config)
        # two pages: the settings (this layout) and the Characters menu (profiles and reference art)
        outer = QVBoxLayout(self)
        self.main_tabs = QTabWidget()
        settings_page = QWidget()
        layout = QVBoxLayout(settings_page)

        intro = QLabel("A step after translation: a text model picks where illustrations go in each translated chapter "
                       "(and which style classes paragraphs get), an image model draws them, and Glossarion inserts "
                       "them. A chapter whose text would change is rejected; translation output is never touched "
                       "otherwise.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #a0aec0;")
        layout.addWidget(intro)

        # ---- profile row --------------------------------------------------------------------
        from review_dialog import build_prompt_profile_row, refresh_prompt_profile_row, confirm_prompt_profile_action
        self._refresh_row = refresh_prompt_profile_row
        self._confirm = confirm_prompt_profile_action
        self._persist_deferred = False   # Save: the profile's save leaves the file write to the Save's own one
        self.profiles = core.InteractiveImagesProfiles(
            owner, persist=lambda: True if self._persist_deferred else _persist(owner),
            log=lambda message: _log(owner, message))
        row, self.profile_combo, self.profile_buttons = build_prompt_profile_row(
            "Profile:", "interactive_images",
            "Select an Interactive Images profile, or edit its name and save to rename it.\n"
            "Each profile stores the planner, image and CSS prompts, the images per chapter and the art style.",
            {'new': self._new_profile, 'save': self._save_profile, 'delete': self._delete_profile},
            self._select_profile)
        layout.addWidget(row)

        per_row = QHBoxLayout()
        per_row.addWidget(QLabel("Images per chapter:"))
        self.per_chapter = _house_combo(QComboBox())
        self.per_chapter.addItems([PER_CHAPTER_AUTO_LABEL] + [str(n) for n in range(0, core.MAX_IMAGES_PER_CHAPTER + 1)])
        self.per_chapter.setFixedWidth(80)
        self.per_chapter.setToolTip("Auto: one image per character (glossary or added by hand) that the chapter's "
                                    "translated text mentions, at most the Auto limit\n"
                                    "0 = styles only (classes, no images)")
        per_row.addWidget(self.per_chapter)
        per_row.addSpacing(8)
        per_row.addWidget(QLabel("Auto limit:"))
        self.auto_limit = _house_combo(QComboBox())
        self.auto_limit.addItems(list(core.AUTO_LIMIT_CHOICES))
        self.auto_limit.setFixedWidth(64)
        self.auto_limit.setToolTip("With Auto: at most this many images in one chapter (stored per profile)")
        per_row.addWidget(self.auto_limit)
        hint = QLabel("Auto = one per character the chapter mentions, up to the limit. "
                      "0 = styles only: classes from the book's interactive stylesheet, no image model needed")
        hint.setStyleSheet("color: gray; font-size: 9pt;")
        hint.setWordWrap(True)
        per_row.addWidget(hint, 1)
        layout.addLayout(per_row)
        self.per_chapter.currentTextChanged.connect(self._sync_auto_limit)

        # Media: Images (as before), GIFs or Mixed. GIFs and Mixed are experimental and expensive: a video model
        # makes a short clip for every picture (the reference images still come from the image model)
        media_row = QHBoxLayout()
        media_row.addWidget(QLabel("Media:"))
        self.media_combo = QComboBox()
        self.media = _house_combo(self.media_combo)
        self.media_combo.addItems([label for _value, label in core.media_options()])
        self.media_combo.setCurrentText(media_label(config.get('interactive_images_media', 'images')))
        self.media.setFixedWidth(260)
        self.media.setToolTip("Images: pictures from the image model, as always.\n"
                              "GIFs: a video model makes a short clip for every picture and it is converted to a "
                              "GIF the book embeds (the clips are kept in the Interactive_Images/videos folder). "
                              "Experimental and expensive.\n"
                              "Mixed: images, with a GIF instead on the chapters the GIF skip range picks.")
        media_row.addWidget(self.media)
        media_hint = QLabel("GIFs and Mixed are experimental and expensive: every GIF is a paid video request")
        media_hint.setToolTip("Every picture of a GIF chapter is a paid clip (images per chapter = clips).\n"
                              "Chapters already built keep what they have: mark them to rebuild after switching.")
        media_hint.setStyleSheet("color: #f6ad55; font-size: 9pt;")
        media_hint.setWordWrap(True)
        media_row.addWidget(media_hint, 1)
        layout.addLayout(media_row)

        # skip range: the API call delay field's input forms and storage (settings_rules, whole numbers)
        self.image_range_widget = QWidget()
        range_row = QHBoxLayout(self.image_range_widget)
        range_row.setContentsMargins(0, 0, 0, 0)
        range_row.addWidget(QLabel("Image skip range:"))
        self.skip_range_edit = QLineEdit()
        self.skip_range_edit.setStyleSheet(_LINE_STYLE)
        self.skip_range_edit.setText(core.skip_range_text({
            core.SKIP_RANGE_KEY: config.get('interactive_images_skip_range', ''),
            core.SKIP_RANGE_MAX_KEY: config.get('interactive_images_skip_range_max', '')}))
        self.skip_range_edit.setPlaceholderText("every chapter")
        self.skip_range_edit.setFixedWidth(104)
        self.skip_range_edit.setToolTip("Blank = an image in every chapter.\n"
                                        "3 = only every 3rd chapter gets images.\n"
                                        "A range like 3-7 makes the gap to the next chapter with images random "
                                        "between the two (the same chapters on every run of this book).\n"
                                        "Chapters left out show as Skipped in the progress.")
        range_row.addWidget(self.skip_range_edit)
        range_hint = QLabel("Blank = every chapter. 3 = images in every 3rd chapter only. "
                            "3-7 = a random gap of 3 to 7 chapters each time")
        range_hint.setStyleSheet("color: gray; font-size: 9pt;")
        range_hint.setWordWrap(True)
        range_row.addWidget(range_hint, 1)
        layout.addWidget(self.image_range_widget)
        self.skip_range_edit.editingFinished.connect(self._normalize_skip_range)

        # the GIF skip range (GIFs and Mixed): the same field and storage, its own chapters (its own seed)
        self.gif_range_widget = QWidget()
        gif_range_row = QHBoxLayout(self.gif_range_widget)
        gif_range_row.setContentsMargins(0, 0, 0, 0)
        gif_range_row.addWidget(QLabel("GIF skip range:"))
        self.gif_skip_range_edit = QLineEdit()
        self.gif_skip_range_edit.setStyleSheet(_LINE_STYLE)
        self.gif_skip_range_edit.setText(core.skip_range_text({
            core.GIF_SKIP_RANGE_KEY: config.get('interactive_images_gif_skip_range', ''),
            core.GIF_SKIP_RANGE_MAX_KEY: config.get('interactive_images_gif_skip_range_max', '')},
            core.GIF_SKIP_RANGE_KEY))
        self.gif_skip_range_edit.setPlaceholderText("blank")
        self.gif_skip_range_edit.setFixedWidth(104)
        self.gif_skip_range_edit.setToolTip("Which chapters get a GIF.\n"
                                            "GIFs: blank = a GIF in every chapter; 10 = every 10th chapter only.\n"
                                            "Mixed: blank = no GIFs; 10 = a GIF instead of the image in every "
                                            "10th chapter (the other chapters keep their image).\n"
                                            "A range like 8-12 makes the gap random between the two (the same "
                                            "chapters on every run of this book).")
        gif_range_row.addWidget(self.gif_skip_range_edit)
        gif_range_hint = QLabel("GIFs: blank = every chapter. Mixed: blank = no GIFs. 10 = a GIF every 10th chapter, "
                                "8-12 = a random gap")
        gif_range_hint.setStyleSheet("color: gray; font-size: 9pt;")
        gif_range_hint.setWordWrap(True)
        gif_range_row.addWidget(gif_range_hint, 1)
        layout.addWidget(self.gif_range_widget)
        self.gif_skip_range_edit.editingFinished.connect(self._normalize_gif_skip_range)
        self.media_combo.currentTextChanged.connect(self._sync_media)

        # The widgets are bound with ``config.get(key, default)`` (defaults = interactive_images_core.DEFAULTS)
        # so the settings schema generator reads these keys, labels and defaults for the mobile settings.
        subject_row = QHBoxLayout()
        self.gender_cb = _create_styled_checkbox(owner, "Include gender with character names")
        self.gender_cb.setChecked(bool(config.get('interactive_images_include_gender', True)))
        self.gender_cb.setToolTip("Sends a gender with a character's name only when it is confident: the glossary "
                                  "and the Relations & Gender Tracker agree, or one has it and the other has "
                                  "nothing against it. A conflicting or unknown gender is never sent.\n"
                                  "The wording is the {character_gender} placeholder text.")
        subject_row.addWidget(self.gender_cb)
        subject_row.addSpacing(12)
        subject_row.addWidget(QLabel("Image subjects:"))
        self.subjects_combo = QComboBox()
        self.subjects = _house_combo(self.subjects_combo)
        self.subjects_combo.addItems(list(core.SUBJECTS))
        self.subjects_combo.setCurrentText(core.coerce_setting(
            'interactive_images_subjects', config.get('interactive_images_subjects', 'characters')))
        self.subjects.setFixedWidth(130)
        self.subjects.setToolTip("characters: scenes with the book's characters (as before)\n"
                                 "backgrounds: scenery and establishing moments, no characters\n"
                                 "both: the planner may pick either\nThe planner is told through {image_subjects}.")
        subject_row.addWidget(self.subjects)
        subject_row.addSpacing(12)
        self.placeholders_btn = _button("✏ Placeholder texts…", 'default',
                                        "Edit the texts the placeholders expand to (gender, image subjects, "
                                        "reference lines)")
        self.placeholders_btn.clicked.connect(lambda: open_placeholder_dialog(self.owner, self))
        subject_row.addWidget(self.placeholders_btn)
        self.gallery_btn = _button("🖼 Gallery…", 'accent', "Browse and delete the book's generated images")
        self.gallery_btn.clicked.connect(self._open_gallery)
        subject_row.addWidget(self.gallery_btn)
        subject_row.addStretch(1)
        layout.addLayout(subject_row)

        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Art style:"))
        self.art_style = _line(placeholder="e.g. Anime illustration, clean line art, cel shading")
        self.art_style.setToolTip("The look of every picture, sent through {art_style} in the image prompt "
                                  "(the default image prompt has an Art style line). Stored per profile. "
                                  "An empty text removes that line, and the image model chooses the style.")
        style_row.addWidget(self.art_style, 1)
        layout.addLayout(style_row)

        tabs = QTabWidget()
        self.editors = {}
        for field_name, label, names in (
                ('planner', "Planner", core.PLANNER_PLACEHOLDERS),
                ('image', "Image", core.IMAGE_PLACEHOLDERS),
                ('image_system', "Image system", ()),
                ('gif', "GIF", core.GIF_PLACEHOLDERS),
                ('profile', "Character profile", core.PROFILE_PLACEHOLDERS),
                ('object_profile', "Object profile", core.OBJECT_PROFILE_PLACEHOLDERS),
                ('reference', "Character art", core.REFERENCE_PLACEHOLDERS),
                ('reference_variant', "Other sheets", core.REFERENCE_VARIANT_PLACEHOLDERS),
                ('object_reference', "Object art", core.OBJECT_REFERENCE_PLACEHOLDERS),
                ('css', "CSS", core.CSS_PLACEHOLDERS)):
            editor = QPlainTextEdit()
            editor.setFont(QFont('Consolas', 9))
            _placeholder_menu(editor, names, owner)
            # the placeholders look like links with a tooltip of what each says now (as across the app)
            link_placeholders(editor, names, lambda name, f=field_name: self._placeholder_value(f, name))
            tabs.addTab(editor, label)
            self.editors[field_name] = editor
        self.editors['image_system'].setPlaceholderText("Optional system prompt for the image request")
        self.editors['gif'].setToolTip("The request the video model gets for each GIF (GIFs and Mixed media). "
                                       "{duration} is the clip length in seconds.")
        self.editors['reference'].setToolTip("The request for a character's first reference sheet (its usual "
                                             "outfit), drawn from the Art style reference.")
        self.editors['reference_variant'].setToolTip(
            "The request for a character's other reference sheets (its other outfits and accessories), each drawn "
            "from an earlier sheet, the only image attached.")
        self.editors['object_profile'].setToolTip(
            "The request for the profile of a glossary entry that is not a character (its entry type has no gender "
            "field: an item, a place...). A reply whose \"type\" is Other (it cannot be drawn) marks the entry \"Not a "
            "visible thing\": no sheet is made for it; Object gets an object sheet.")
        self.editors['object_reference'].setToolTip(
            "The request for the reference sheet of a glossary entry that is not a character (an item, a place...): "
            "Auto Expand Profiles draws it before a picture that shows the object, when its type is selected; "
            "{character_profile} is its object profile.")
        self.prompt_tabs = tabs
        self._tab_labels = {'planner': "Planner", 'image': "Image", 'image_system': "Image system", 'gif': "GIF",
                            'profile': "Character profile", 'object_profile': "Object profile",
                            'reference': "Character art",
                            'reference_variant': "Other sheets", 'object_reference': "Object art", 'css': "CSS"}
        layout.addWidget(tabs, 2)
        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        self.reset_prompt_btn = _button("Reset to Default", 'default',
                                        "Put the open tab's prompt back to the built-in one and save the profile")
        self.reset_all_prompts_btn = _button("Reset All to Defaults", 'danger',
                                             "Put every prompt tab and the art style back to the built-in ones and "
                                             "save the profile")
        self.reset_prompt_btn.clicked.connect(self.reset_prompt)
        self.reset_all_prompts_btn.clicked.connect(self.reset_all_prompts)
        reset_row.addWidget(self.reset_prompt_btn)
        reset_row.addWidget(self.reset_all_prompts_btn)
        layout.addLayout(reset_row)

        # ---- models -------------------------------------------------------------------------
        models = QGroupBox("Models")
        grid = QVBoxLayout(models)
        text_row = QHBoxLayout()
        # The widgets are bound with ``config.get(key, default)`` (defaults = interactive_images_core.DEFAULTS)
        # so the settings schema generator reads these keys, labels and defaults for the mobile settings.
        text_row.addWidget(QLabel("Text model:"))
        self.text_model_combo = QComboBox()
        _model_combo(self.text_model_combo, "Main translation model", ())
        self.text_model_combo.setEditText(str(config.get('interactive_images_text_model', '') or ''))
        self.text_model = self.text_model_combo
        text_row.addWidget(self.text_model, 1)
        grid.addLayout(text_row)
        image_row = QHBoxLayout()
        image_row.addWidget(QLabel("Image model:"))
        self.image_model_combo = QComboBox()
        _model_combo(self.image_model_combo, "Image Gen / Edit pool model, else the text model", ())
        self.image_model_combo.setEditText(str(config.get('interactive_images_image_model', '') or ''))
        self.image_model = self.image_model_combo
        image_row.addWidget(self.image_model, 1)
        try:
            from multi_api_key_manager import create_preview_pool_button
            self.keys_btn = create_preview_pool_button(
                self, owner, 'inpainter', "🔑 Image Keys",
                "Open the Multi API Key Manager focused on the Image Gen/Edit key pool.")
            image_row.addWidget(self.keys_btn)
        except Exception:
            self.keys_btn = None
        grid.addLayout(image_row)
        # GIF mode: the video model, its key pool (the Video output mode has none of its own: its requests use the
        # main key pool, which the button opens) and the clip length / resolution the Video output mode shares
        self.video_widget = QWidget()
        video_box = QVBoxLayout(self.video_widget)
        video_box.setContentsMargins(0, 0, 0, 0)
        video_row = QHBoxLayout()
        video_row.addWidget(QLabel("Video model:"))
        self.video_model_combo = QComboBox()
        _model_combo(self.video_model_combo, "The main model when it is a video model", ())
        self.video_model_combo.setEditText(str(config.get('interactive_images_video_model', '') or ''))
        self.video_model = self.video_model_combo
        video_row.addWidget(self.video_model, 1)
        try:
            from multi_api_key_manager import create_preview_pool_button
            self.video_keys_btn = create_preview_pool_button(
                self, owner, 'video', "🔑 Video Keys",
                "Video requests use the main API key pool (the Video output mode has no pool of its own): "
                "opens the Multi API Key Manager.")
            video_row.addWidget(self.video_keys_btn)
        except Exception:
            self.video_keys_btn = None
        video_box.addLayout(video_row)
        clip_row = QHBoxLayout()
        clip_row.addWidget(QLabel("Video duration:"))
        self.video_duration_combo = QComboBox()
        self.video_duration = _house_combo(self.video_duration_combo)
        self.video_duration_combo.addItems(list(iim.VIDEO_DURATIONS))
        self.video_duration_combo.setCurrentText(video_setting(owner, core.VIDEO_DURATION_KEY))
        self.video_duration.setFixedWidth(84)
        self.video_duration.setToolTip("Seconds per clip (shared with Other Settings > Video Duration; "
                                       "depends on the video model)")
        clip_row.addWidget(self.video_duration)
        clip_row.addWidget(QLabel("seconds"))
        clip_row.addSpacing(8)
        clip_row.addWidget(QLabel("Video resolution:"))
        self.video_resolution_combo = QComboBox()
        self.video_resolution = _house_combo(self.video_resolution_combo)
        self.video_resolution_combo.addItems(list(iim.VIDEO_RESOLUTIONS))
        self.video_resolution_combo.setCurrentText(video_setting(owner, core.VIDEO_RESOLUTION_KEY))
        self.video_resolution.setFixedWidth(100)
        self.video_resolution.setToolTip("Clip resolution (shared with Other Settings > Video Resolution). A route "
                                         "that cannot make it uses the nearest one it can; the GIF is scaled "
                                         "down from it.")
        clip_row.addWidget(self.video_resolution)
        clip_row.addStretch(1)
        video_box.addLayout(clip_row)
        grid.addWidget(self.video_widget)
        self.video_duration_combo.currentTextChanged.connect(
            lambda text: set_video_setting(owner, core.VIDEO_DURATION_KEY, text))
        self.video_resolution_combo.currentTextChanged.connect(
            lambda text: set_video_setting(owner, core.VIDEO_RESOLUTION_KEY, text))
        # Enable TTS (optional, off): each chapter also gets a narration file made through the Audio / TTS key
        # pool (the Audio output mode's text-to-speech). The model, voice and provider come from the pool's keys
        # (owner, 2026-12-06: no voice / model / format fields here, like the Flet TTS card); an older config's
        # tts_voice / tts_model / tts_audio_format are still read as fallbacks. The readers read a chapter without
        # a file live.
        tts_row = QHBoxLayout()
        # owner 2026-12-06: users may not know what TTS stands for; the keys button sits beside the toggle
        self.tts_cb = _create_styled_checkbox(owner, "Narrate chapters aloud")
        self.tts_cb.setChecked(bool(config.get('interactive_images_tts', False)))
        self.tts_cb.setToolTip("Also make a narration audio file for each chapter through the Audio / TTS key pool "
                               "and embed it in the EPUB, read with the voice of your TTS key. A chapter without a "
                               "file is read aloud live by the reader.")
        tts_row.addWidget(self.tts_cb)
        try:
            from multi_api_key_manager import create_preview_pool_button
            self.tts_keys_btn = create_preview_pool_button(
                self, owner, 'tts', "🔑 TTS Keys",
                "Open the Multi API Key Manager focused on the Audio/TTS key pool: each key carries its own "
                "provider, model and voice (Inworld, OpenAI-compatible or local servers, Gemini, Google Cloud).")
            tts_row.addWidget(self.tts_keys_btn)
        except Exception:
            self.tts_keys_btn = None
        tts_row.addStretch(1)
        grid.addLayout(tts_row)
        self.ref_warning = QLabel("")
        self.ref_warning.setStyleSheet("color: #f6ad55; font-size: 9pt;")
        self.ref_warning.setWordWrap(True)
        grid.addWidget(self.ref_warning)
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Resolution:"))
        self.resolution_combo = QComboBox()
        self.resolution = _house_combo(self.resolution_combo)
        self.resolution_combo.addItems(list(core.RESOLUTIONS))
        self.resolution_combo.setCurrentText(core.coerce_setting(
            'interactive_images_resolution', config.get('interactive_images_resolution', '1K')))
        self.resolution.setFixedWidth(84)
        out_row.addWidget(self.resolution)
        out_row.addWidget(QLabel("Aspect ratio:"))
        self.aspect_combo = QComboBox()
        self.aspect = _house_combo(self.aspect_combo)
        self.aspect_combo.addItems(list(core.ASPECT_RATIOS))
        self.aspect_combo.setCurrentText(core.coerce_setting(
            'interactive_images_aspect_ratio', config.get('interactive_images_aspect_ratio', '3:4')))
        self.aspect.setFixedWidth(96)
        self.aspect.setToolTip("auto: each image gets one of the ticked ratios, picked at random "
                               "(the same for a chapter's image number on every rerun)")
        out_row.addWidget(self.aspect)
        self.aspect_choices = core.coerce_setting('interactive_images_aspect_choices',
                                                  config.get('interactive_images_aspect_choices',
                                                             ['1:1', '3:4', '4:3', '16:9']))
        self.ratios_btn = _button("Ratios…", 'default', "The ratios Auto picks from")
        self.ratios_popup = None
        self.ratios_btn.clicked.connect(self.toggle_ratios)
        out_row.addWidget(self.ratios_btn)
        self.aspect_combo.currentTextChanged.connect(self._sync_ratios_button)
        out_row.addWidget(QLabel("Max reference images sent:"))
        self.max_refs_spin = QSpinBox()   # native: no stylesheet rule reaches it
        self.max_refs = self.max_refs_spin
        self.max_refs_spin.setRange(0, core.MAX_REFERENCES)
        self.max_refs_spin.setValue(core.coerce_setting('interactive_images_max_references',
                                                        config.get('interactive_images_max_references', 5)))
        self.max_refs.setFixedWidth(96)
        self.max_refs.wheelEvent = lambda event: event.ignore()
        out_row.addWidget(self.max_refs)
        out_row.addStretch(1)
        grid.addLayout(out_row)
        run_row = QHBoxLayout()
        self.auto_cb = _create_styled_checkbox(owner, "Run after each translation")
        self.auto_cb.setChecked(bool(config.get('interactive_images_auto_after_translation', False)))
        # the quick switch's key: ticking it here writes + saves + refreshes every quick control right away
        # (the same call the quick switch makes), not only on Save
        self.auto_cb.toggled.connect(self._on_auto_toggled)
        self.recompile_cb = _create_styled_checkbox(owner, "Recompile the EPUB/PDF afterwards (if it was compiled)")
        self.recompile_cb.setChecked(bool(config.get('interactive_images_recompile_after', True)))
        run_row.addWidget(self.auto_cb)
        run_row.addWidget(self.recompile_cb)
        run_row.addStretch(1)
        grid.addLayout(run_row)
        skip_row = QHBoxLayout()
        self.skip_cb = _create_styled_checkbox(owner, "Skip chapters with no glossary")
        self.skip_cb.setChecked(bool(config.get('interactive_images_skip_without_glossary', True)))
        # (the text is SKIP_TOOLTIP, written out so the settings schema generator reads it)
        self.skip_cb.setToolTip("A chapter whose translated text mentions none of the selected characters (the glossary entries the "
                                "Characters page's entry types and minimum letters pick, plus the characters you added by hand) "
                                "gets no request and shows as Skipped; a later run checks it again. With no glossary and no "
                                "added character nothing is skipped.")
        # the same key as the Characters page's checkbox: ticking either writes + saves + refreshes both
        self.skip_cb.toggled.connect(lambda checked: set_skip_without_glossary(owner, checked))
        skip_row.addWidget(self.skip_cb)
        skip_row.addSpacing(16)
        skip_row.addWidget(QLabel("Parallel image requests:"))
        self.image_workers_combo = QComboBox()
        self.image_workers = _house_combo(self.image_workers_combo)
        self.image_workers_combo.addItems([label for _value, label in core.IMAGE_WORKERS_OPTIONS])
        self.image_workers_combo.setCurrentText(image_workers_label(
            config.get('interactive_images_image_workers', 'auto')))
        self.image_workers.setFixedWidth(84)
        # (written out so the settings schema generator reads it)
        self.image_workers.setToolTip("Auto follows the translation's batch size (0 and -1 also mean Auto). A number "
                                      "is how many image requests (reference art and chapter pictures) run at once, "
                                      "whatever the batch size is, even with Batch Translation off; the text "
                                      "requests keep following the batch settings.")
        skip_row.addWidget(self.image_workers)
        skip_row.addStretch(1)
        grid.addLayout(skip_row)
        layout.addWidget(models)
        self.image_model.currentTextChanged.connect(self._update_reference_warning)

        # ---- characters: profiles and reference art of the book ------------------------------
        self.references = ReferencesEditor(owner, output_dir=output_dir, parent=self, config_source=self.run_config,
                                           defer_load=True)
        # (the titles are constants: this dialog's keys carry no tab in the settings schema)
        self.main_tabs.addTab(settings_page, TAB_TITLES[0])
        self.main_tabs.addTab(self.references, TAB_TITLES[1])
        outer.addWidget(self.main_tabs, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.save_btn = _button("💾 Save", 'primary', "Save the settings, this profile and the book's references")
        self.save_btn.clicked.connect(self._save_clicked)
        close_btn = _button("Close")
        close_btn.clicked.connect(self.close)
        buttons.addWidget(self.save_btn)
        buttons.addWidget(close_btn)
        outer.addLayout(buttons)

        self._show_selected()
        self._update_reference_warning()
        self._sync_ratios_button()
        self._sync_media()
        self.setStyleSheet(DIALOG_STYLE)   # last: set first, every row added restyled what was there
        # the thousand model names also come last (a filled dropdown is slow to move into its row), read once
        model_names = _model_names()
        for combo in (self.text_model_combo, self.image_model_combo, self.video_model_combo):
            _fill_model_combo(combo, model_names)

    def _sync_media(self, *_args):
        """The ranges and the video settings that matter for the Media mode: the image range with Images and Mixed,
        the GIF range and the video settings with GIFs and Mixed."""
        media = core.normalize_media(self.media.currentText())
        self.image_range_widget.setVisible(core.makes_images(media))
        self.gif_range_widget.setVisible(core.makes_gifs(media))
        self.video_widget.setVisible(core.makes_gifs(media))

    def _placeholder_value(self, field, name):
        """What ``{name}`` of the ``field`` prompt says now: the settings as this dialog shows them, the book
        picked in Reference images. Tooltip text only; never sent to a model."""
        config = dict(_config(self.owner),
                      interactive_images_per_chapter=core.normalize_per_chapter(self.per_chapter.currentText()),
                      interactive_images_auto_limit=self.auto_limit.currentText(),
                      interactive_images_art_style=self.art_style.text(),
                      interactive_images_subjects=self.subjects.currentText(),
                      interactive_images_include_gender=bool(self.gender_cb.isChecked()))
        return core.describe_placeholder(name, config, self.references.output_dir, field, self.owner)

    # ---- Auto aspect ratio / gallery --------------------------------------------------------------
    def _sync_ratios_button(self, *_args):
        self.ratios_btn.setVisible(self.aspect.currentText() == 'auto')
        self.ratios_btn.setText(f"Ratios ({len(self.aspect_choices)})…")

    def toggle_ratios(self):
        """The Ratios button: opens the checklist, and closes it on the second click (the click outside the list
        has just closed it: it must not reopen)."""
        popup = self.ratios_popup
        if popup is not None:
            if popup.isVisible():
                popup.hide()
                return popup
            if time.monotonic() - popup.closed_at < RatioPopup.TOGGLE_SECONDS:
                return popup
        if popup is None:
            popup = self.ratios_popup = RatioPopup(self.owner, self.aspect_choices, self)
            popup.changed.connect(self._on_ratios)
        popup.set_selected(self.aspect_choices)
        popup.popup_below(self.ratios_btn)
        return popup

    def _on_auto_toggled(self, checked):
        """"Run after each translation" ticked / unticked: the quick switch's call (it may ask about a book that
        already has pictures); a Cancel unticks the box again."""
        if set_auto_after(self.owner, checked, self) != bool(checked):
            blocked = self.auto_cb.blockSignals(True)
            self.auto_cb.setChecked(False)
            self.auto_cb.blockSignals(blocked)

    def _on_ratios(self, selected):
        self.aspect_choices = list(selected)
        self._sync_ratios_button()

    def _open_gallery(self):
        folder = self.references.output_dir
        if not folder:
            QMessageBox.information(self, "Gallery", "Pick a book (its output folder) in Reference images first.")
            return None
        return open_gallery_dialog(self.owner, self, folder)

    # ---- profiles -----------------------------------------------------------------------------
    def editor_texts(self):
        texts = {name: editor.toPlainText() for name, editor in self.editors.items()}
        texts['per_chapter'] = core.normalize_per_chapter(self.per_chapter.currentText())
        texts['auto_limit'] = str(core.parse_auto_limit(self.auto_limit.currentText()))
        texts['art_style'] = self.art_style.text().strip()
        return texts

    def _normalize_skip_range(self):
        """Skip range edited: a range shows as 'min-max' with the max never below the min ('7-3' -> '7', '3-' ->
        '3'), like the API call delay field; text that is no skip range is left for the Save check."""
        text = self.skip_range_edit.text()
        values = core.skip_range_values(text)
        if values is not None:
            shown = core.skip_range_text(values)
            if text != shown:
                self.skip_range_edit.setText(shown)

    def _normalize_gif_skip_range(self):
        """The GIF skip range edited: normalised like the image range."""
        text = self.gif_skip_range_edit.text()
        values = core.skip_range_values(text, core.GIF_SKIP_RANGE_KEY)
        if values is not None:
            shown = core.skip_range_text(values, core.GIF_SKIP_RANGE_KEY)
            if text != shown:
                self.gif_skip_range_edit.setText(shown)

    def _sync_auto_limit(self, *_args):
        """The Auto limit only matters with Auto."""
        self.auto_limit.setEnabled(core.is_auto_per_chapter(self.per_chapter.currentText()))

    def _show_selected(self):
        texts = self.profiles.texts
        for name, editor in self.editors.items():
            editor.setPlainText(texts.get(name, ''))
        self.per_chapter.setCurrentText(per_chapter_label(texts.get('per_chapter', '1')))
        self.auto_limit.setCurrentText(str(core.parse_auto_limit(texts.get('auto_limit', '3'))))
        self._sync_auto_limit()
        self.art_style.setText(texts.get('art_style', ''))
        self._refresh_row(self.profile_combo, self.profile_buttons, self.profiles,
                          "Restore the built-in '{name}' Interactive Images prompts",
                          "Delete the selected Interactive Images profile")

    def _box(self, box):
        if box:
            QMessageBox.warning(self, box[0], box[1])
        return box

    def _select_profile(self, name):
        name = str(name or '').strip()
        if not name or name == self.profiles.selected_name() or self.profiles.profile_texts(name) is None:
            return
        self.profiles.stage(self.profiles.selected_name(), self.editor_texts())
        if self.profiles.select(name) is None:
            return
        self._show_selected()
        _persist(self.owner)

    def _new_profile(self):
        self.profiles.stage(self.profiles.selected_name(), self.editor_texts())
        box = self.profiles.new()
        self._show_selected()
        self._box(box)

    def _save_profile(self):
        box = self.profiles.save(self.profile_combo.currentText(), self.editor_texts())
        if self._box(box):
            return False
        self._show_selected()
        return True

    def reset_prompt(self):
        """Reset to Default: the open prompt tab gets the built-in text, after a warning; the profile is saved."""
        field_name = list(self.editors)[self.prompt_tabs.currentIndex()]
        label = self._tab_labels.get(field_name, field_name)
        if not self._confirm(self, "Reset to Default",
                             f"Replace the {label} prompt of the '{self.profiles.selected_name()}' profile with the "
                             f"built-in one and save the profile?\n\nYour current {label} text is lost."):
            return False
        self.editors[field_name].setPlainText(core.builtin_profile_texts(1)[field_name])
        return self._save_profile()

    def reset_all_prompts(self):
        """Reset All to Defaults: every prompt tab and the art style get the built-in texts, after a warning; the
        profile is saved (images per chapter and the Auto limit stay)."""
        if not self._confirm(self, "Reset All to Defaults",
                             f"Replace every prompt (Planner, Image, Image system, GIF, Character profile, Object "
                             f"profile, Character art, Other sheets, Object art, CSS) and the art style of the '{self.profiles.selected_name()}' profile with the "
                             f"built-in ones and save the profile?\n\nYour current texts are lost."):
            return False
        defaults = core.builtin_profile_texts(1)
        for field_name, editor in self.editors.items():
            editor.setPlainText(defaults[field_name])
        self.art_style.setText(defaults['art_style'])
        return self._save_profile()

    def _delete_profile(self):
        name = self.profiles.selected_name()
        if self.profiles.is_builtin(name):
            if not self._confirm(self, "Reset Profile",
                                 f"Reset the built-in '{name}' Interactive Images profile to its shipped prompts?"):
                return
            box = self.profiles.reset(name)
        else:
            box = self.profiles.delete(name, confirm=lambda n: self._confirm(
                self, "Delete Profile", f"Delete Interactive Images profile '{n}'?"))
        self._show_selected()
        self._box(box)

    # ---- the rest -----------------------------------------------------------------------------
    def _update_reference_warning(self, *_args):
        level, text = core.reference_note(self.image_model.currentText())
        self.ref_warning.setText((("⚠ " if level == 'warning' else "ℹ ") + text) if text else "")
        self.ref_warning.setVisible(bool(self.ref_warning.text()))

    def run_config(self):
        """The config a Characters run uses: the owner's, with this dialog's settings and prompts as they show
        now (saved or not), so a button here never runs on stale text."""
        config = dict(_config(self.owner))
        scratch = {}
        for key, value in (('interactive_images_text_model', self.text_model.currentText().strip()),
                           ('interactive_images_image_model', self.image_model.currentText().strip()),
                           ('interactive_images_resolution', self.resolution.currentText()),
                           (IMAGE_WORKERS_KEY, core.normalize_image_workers(self.image_workers.currentText())),
                           ('interactive_images_art_style', self.art_style.text().strip()),
                           ('interactive_images_include_gender', bool(self.gender_cb.isChecked())),
                           ('interactive_images_max_references', int(self.max_refs.value())),
                           ('interactive_images_media', core.normalize_media(self.media.currentText())),
                           ('interactive_images_video_model', self.video_model.currentText().strip()),
                           (core.VIDEO_DURATION_KEY, self.video_duration.currentText()),
                           (core.VIDEO_RESOLUTION_KEY, self.video_resolution.currentText())):
            scratch[key] = value
        for field_name, key in zip(core.InteractiveImagesProfiles.FIELDS, core.InteractiveImagesProfiles.RUNTIME_KEYS):
            editor = self.editors.get(field_name)
            if editor is not None:
                scratch[key] = editor.toPlainText()
        config.update(scratch)
        return config

    def focus_characters(self, output_dir=None):
        """Show the Characters page, on ``output_dir``'s book when given, with what is on disk now (a run or the
        Progress Manager's Generate may have written profiles since it was last drawn)."""
        self.main_tabs.setCurrentWidget(self.references)
        references = self.references
        if references._running:
            return
        if output_dir:
            wanted = os.path.normcase(os.path.abspath(str(output_dir)))
            for index in range(references.book_combo.count()):
                folder = references.book_combo.itemData(index)
                if folder and os.path.normcase(os.path.abspath(str(folder))) == wanted:
                    if references.book_combo.currentIndex() != index:
                        references.book_combo.setCurrentIndex(index)   # loads that book
                        return
                    break
            else:
                references.book_combo.addItem(os.path.basename(str(output_dir)), str(output_dir))
                references.book_combo.setCurrentIndex(references.book_combo.count() - 1)
                return
        if references.output_dir and not references.loading():   # same book: re-read it, keep the drafts being typed
            references.reload_refs()

    def apply_settings(self):
        config = _config(self.owner)
        config.update(self.references.scope_config())
        config['interactive_images_text_model'] = self.text_model.currentText().strip()
        config['interactive_images_image_model'] = self.image_model.currentText().strip()
        config['interactive_images_max_references'] = int(self.max_refs.value())
        config['interactive_images_resolution'] = self.resolution.currentText()
        config['interactive_images_aspect_ratio'] = self.aspect.currentText()
        config['interactive_images_aspect_choices'] = list(core.coerce_aspect_choices(self.aspect_choices))
        config['interactive_images_include_gender'] = bool(self.gender_cb.isChecked())
        config['interactive_images_subjects'] = self.subjects.currentText()
        config['interactive_images_auto_after_translation'] = bool(self.auto_cb.isChecked())
        config['interactive_images_recompile_after'] = bool(self.recompile_cb.isChecked())
        config[SKIP_KEY] = bool(self.skip_cb.isChecked())
        config[IMAGE_WORKERS_KEY] = core.normalize_image_workers(self.image_workers.currentText())
        skip_range = core.skip_range_values(self.skip_range_edit.text())
        if skip_range is not None:   # (invalid text never gets here: _save_all stops first)
            config['interactive_images_skip_range'] = skip_range[core.SKIP_RANGE_KEY]
            config['interactive_images_skip_range_max'] = skip_range[core.SKIP_RANGE_MAX_KEY]
        gif_range = core.skip_range_values(self.gif_skip_range_edit.text(), core.GIF_SKIP_RANGE_KEY)
        if gif_range is not None:
            config[core.GIF_SKIP_RANGE_KEY] = gif_range[core.GIF_SKIP_RANGE_KEY]
            config[core.GIF_SKIP_RANGE_MAX_KEY] = gif_range[core.GIF_SKIP_RANGE_MAX_KEY]
        config['interactive_images_media'] = core.normalize_media(self.media.currentText())
        config['interactive_images_tts'] = bool(self.tts_cb.isChecked())
        config['interactive_images_video_model'] = self.video_model.currentText().strip()
        # the clip length / resolution are written by their combos' own change handlers (set_video_setting): saving
        # in Images mode must not touch the Video output mode's values

    def _save_checked(self):
        """The Save checks (the API call delay field's message); True when the settings can be saved."""
        if core.skip_range_values(self.skip_range_edit.text()) is None:
            QMessageBox.critical(self, "Invalid Input", "Please enter a valid number for Image skip range")
            return False
        if core.skip_range_values(self.gif_skip_range_edit.text(), core.GIF_SKIP_RANGE_KEY) is None:
            QMessageBox.critical(self, "Invalid Input", "Please enter a valid number for GIF skip range")
            return False
        return True

    def _flash_saved(self):
        try:
            from qt_widget_helpers import flash_saved
            flash_saved(self.save_btn)
        except Exception:
            pass

    def _save_clicked(self):
        """The Save button: the click shows at once (green Saved! and the sound, painted now) and the store runs right
        after it. What made the click slow was the work in front of the feedback: the whole config was written twice
        (the profile's save, then this one: a backup copy, every setting mapped, the environment exported, the file
        encrypted and written each time). It is now written once, after the feedback."""
        if not self._save_checked():
            return
        self._flash_saved()
        self.save_btn.repaint()
        QTimer.singleShot(0, self._store_all_if_open)

    def _save_all(self):
        """Save, all at once (no deferral): the checks, the store, then the green Saved! when it worked."""
        if self._save_checked() and self.store_all():
            self._flash_saved()

    def _store_all_if_open(self):
        try:
            self.store_all()
        except RuntimeError:   # the window closed before the store ran
            pass

    def store_all(self):
        """The work of Save: this dialog's settings into the config, the profile, the book's references, then ONE
        write of the config file. A failure shows the message and takes the green flash back."""
        self.apply_settings()
        self._persist_deferred = True   # the profile's own save is part of the one write below
        try:
            saved = self._save_profile()
        finally:
            self._persist_deferred = False
        if not saved:
            self._end_flash()
            return False
        self.references.save()
        if not _persist(self.owner):
            self._end_flash()
            QMessageBox.warning(self, "Save Failed", "Could not save the settings. Please try again.")
            return False
        _log(self.owner, "✅ Saved the Interactive Images settings")
        notify_quick_controls(self.owner)
        return True

    def _end_flash(self):
        """Take the green Saved! back (the store failed after the click showed it)."""
        button = self.save_btn
        original = getattr(button, '_saved_flash_original', None)
        timer = getattr(button, '_saved_flash_timer', None)
        if timer is not None:
            timer.stop()
        if original is not None:
            button.setText(original[0])
            button.setStyleSheet(original[1])
            button._saved_flash_original = None


#: The size a character's reference image shows at in its card (portrait, like the 3:4 art Glossarion draws).
PORTRAIT = (96, 128)
#: The jobs of the Art style section: ✨ Expand Art style reference and 📋 Create Reference sheet
STYLE_JOBS = ('expand', 'sheet')
#: The Art style reference thumbnail (the built-in pictures are wide turnarounds)
STYLE_REFERENCE_THUMB = (176, 92)
#: The art slot of a card that has no image at all.
NO_IMAGE_HINT = "Add your art first, or Generate"
AUTO_EXPAND_TOOLTIP = ("Before a chapter picture is drawn, every character in it (Characters = every glossary entry "
                       "type with \"Include gender field\" on) that has no reference picture yet first gets its "
                       "profile and its first reference sheet, made like Generate profile / Generate art, so the "
                       "picture is drawn with it. All or Custom also do this for the other types (objects: an "
                       "object profile, then an object sheet). An object of a type that is not selected gets no "
                       "sheet: when the scene mentions it next to a character, the most recent picture of the "
                       "book that shows it is attached. Pictures drawn at the same time that need the same entry "
                       "wait for it and make it once.")
REDRAW_TOOLTIP_IDLE = "Redraw the selected characters that have none of your art, to match yours."
#: A card's status line while a job works on it.
CARD_WORKING = "working…"
#: The character search waits this long after the last key before it filters the cards (ms).
SEARCH_DELAY_MS = 150
#: A card's profile box is saved this long after the typing stops (ms).
PROFILE_AUTOSAVE_MS = 800
PROFILE_BOX_TOOLTIP = ("Saved as your own a moment after you stop typing (the model will not overwrite it unless you "
                       "regenerate it). Ctrl+Z / Ctrl+Y undo and redo.")
PRIORITY_TOOLTIP = ("Priority 0-5 (this book): the planner lists higher-priority characters first and is asked to "
                    "show those above 0 in more pictures; Auto keeps them first when its limit cuts the mentioned "
                    "characters.")
CARD_MENU_STYLE = ("QMenu { background-color: #2b2b2b; color: white; } "
                   "QMenu::item:selected { background-color: #17a2b8; } " + MENU_DISABLED_STYLE)
#: A folded card's picture (width, height): the first of its pictures. As wide as a 16:9 reference sheet; its frame
#: (1 px) goes around it.
COMPACT_THUMB = (114, 64)
#: The Characters page's two columns: the settings column's narrowest width, its first width (about 40% of the
#: window) and the config key that remembers the widths [settings, cards] the splitter was dragged to.
SETTINGS_COLUMN_MIN = 380
CHARACTERS_SPLITTER_DEFAULT = [460, 690]
CHARACTERS_SPLITTER_KEY = 'interactive_images_characters_splitter'


def _remembered_splitter_sizes(config):
    """The Characters page's column widths: the remembered ones when they are two positive numbers, else the
    default."""
    sizes = config.get(CHARACTERS_SPLITTER_KEY)
    try:
        sizes = [int(size) for size in sizes]
    except (TypeError, ValueError):
        return list(CHARACTERS_SPLITTER_DEFAULT)
    if len(sizes) != 2 or min(sizes) <= 0:
        return list(CHARACTERS_SPLITTER_DEFAULT)
    return [max(sizes[0], SETTINGS_COLUMN_MIN), sizes[1]]


#: The Pick characters gender dropdown: every entry, and the entries whose glossary gives no gender.
PICK_GENDER_TEXTS = ("All genders", "Unknown")


def count_pick_mentions(dialog, output_dir, spellings_by_name):
    """Pick characters' Most frequent order: the mentions of each entry are counted on a thread
    (:func:`ipc.pick_frequencies`, cached per book); until they are, the list keeps glossary order with a grey
    "counting…" beside the sort dropdown, then each name shows its count ("Mira (Female) · 412") and Most frequent
    re-sorts it. The ticks are the boxes' own, so a re-sort keeps them. The thread touches no widget: the dialog
    polls for the result (closing it stops the count)."""
    names = list(spellings_by_name)

    def show(counts):
        dialog.pick_counts = dict(counts)
        dialog.sort_note.hide()
        dialog.set_badges({name: core.pick_count_text(counts.get(name, 0)) for name in names})
        dialog.set_order(0, core.frequency_order(names, counts))

    dialog.pick_counts = None
    dialog.pick_count_thread = None
    if not output_dir or not names or dialog.sort_combo is None:
        dialog.pick_counts = {}
        return
    remembered = ipc.remembered_pick_frequencies(output_dir, spellings_by_name)
    if remembered is not None:
        show(remembered)
    else:
        dialog.sort_note.setText(core.PICK_COUNTING_TEXT)
        dialog.sort_note.show()
    def counted(found):
        if isinstance(found, tuple) and found[0] != dialog.pick_counts:
            show(found[0])
        elif not isinstance(found, tuple):   # a book that cannot be read: glossary order, no counts
            dialog.sort_note.hide()

    def count(stop):
        stop.wait(0.06)   # the list is painted first: both at once held the window up
        return ipc.pick_frequencies(output_dir, spellings_by_name, stop)

    dialog.pick_count_thread = _work_for_dialog(dialog, count, counted, 'pick-counts')


def _work_for_dialog(dialog, work, done, name):
    """``work(stop)`` on a thread, then ``done(its result, or the exception)`` on the GUI thread while ``dialog`` is
    open: the thread touches no widget, the dialog looks for the result (closing it sets ``stop``)."""
    stop, result = threading.Event(), []

    def run():
        try:
            result.append(work(stop))
        except Exception as exc:
            result.append(exc)

    def poll():
        if result:
            timer.stop()
            if not stop.is_set():
                done(result[0])

    timer = QTimer(dialog)
    timer.setInterval(15)
    timer.timeout.connect(poll)
    dialog.finished.connect(lambda *_a: stop.set())
    dialog.destroyed.connect(lambda *_a: stop.set())
    thread = threading.Thread(target=run, name=f'interactive-images-{name}', daemon=True)
    thread.start()
    timer.start()
    return thread


EXPAND_TOOLTIP = "Show the profile, the pictures and the other buttons"
COLLAPSE_TOOLTIP = "Fold this character"

_PORTRAIT_CACHE = {}   # {_portrait_key: QPixmap or None}
_PORTRAIT_BYTES = 200 * 1024 * 1024


def _screen_ratio():
    screen = QApplication.primaryScreen()
    return screen.devicePixelRatio() if screen else 1.0


def _portrait_key(path, size, ratio=None):
    """What a fitted picture depends on: the file (path, size, change time), the box and the screen scale; None
    when the file is missing."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (path, tuple(size), stat.st_mtime_ns, stat.st_size, ratio or _screen_ratio())


def _remember_portrait(key, pixmap):
    def weight(one):
        return one.width() * one.height() * 4 if one is not None else 0

    held = sum(map(weight, _PORTRAIT_CACHE.values())) + weight(pixmap)
    while _PORTRAIT_CACHE and held > _PORTRAIT_BYTES:   # the ones not shown for the longest time go
        held -= weight(_PORTRAIT_CACHE.pop(next(iter(_PORTRAIT_CACHE))))
    _PORTRAIT_CACHE[key] = pixmap


def _upright_size(reader):
    """The size of a QImageReader's picture as it is shown (a phone photo's rotation applied)."""
    size = reader.size()
    if reader.transformation() & QImageIOHandler.TransformationRotate90:
        size.transpose()
    return size


def _scaled_image(path, size, ratio):
    """A QImage of an image file fitted into ``size`` at ``ratio`` (read scaled); None when the file cannot be
    read. Any thread may call it (a QPixmap is made on the GUI thread only)."""
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    original = reader.size()
    if original.isValid() and original.width() and original.height():
        scale = min(size[0] * ratio / original.width(), size[1] * ratio / original.height(), 1.0)
        reader.setScaledSize(QSize(max(1, int(original.width() * scale)), max(1, int(original.height() * scale))))
    image = reader.read()
    if image.isNull():
        return None
    if image.width() > size[0] * ratio or image.height() > size[1] * ratio:
        image = image.scaled(int(size[0] * ratio), int(size[1] * ratio), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return image


def _pixmap_of(image, ratio):
    pixmap = QPixmap.fromImage(image)
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


class _PictureLoader(QObject):
    """Reads small pictures on a few threads for the cards and the picture grids. Each one goes into
    ``_PORTRAIT_CACHE`` (by path, size and change time, so a window opened again reads nothing), then ``ready``."""

    THREADS = 4
    ready = Signal(object)          # the _portrait_key that is now in the cache
    _read = Signal(object, object)  # key, QImage (None: unreadable), from a thread

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._wanted = {}      # {who: deque of keys}, the last one to ask is served first
        self._reading = set()  # keys a thread reads, or that wait for the GUI thread
        self._threads = 0
        self._read.connect(self._store)

    def want(self, who, keys, add=False):
        """``who`` waits for ``keys``, the first ones first; what it asked for before and is not read yet is dropped
        (``add``: kept, the new ones after it)."""
        with self._lock:
            queue = self._wanted.pop(who, None) if add else None
            queue = queue if queue is not None else deque()
            self._wanted.pop(who, None)
            queue.extend(key for key in keys
                         if key is not None and key not in _PORTRAIT_CACHE and key not in self._reading)
            if queue:
                self._wanted[who] = queue
            start = max(0, min(self.THREADS, len(queue)) - self._threads)
            self._threads += start
        for _ in range(start):
            threading.Thread(target=self._work, name='interactive-images-thumbs', daemon=True).start()

    def _next(self):
        with self._lock:
            while self._wanted:
                who = next(reversed(self._wanted))
                queue = self._wanted[who]
                key = queue.popleft()
                if not queue:
                    del self._wanted[who]
                if key not in self._reading and key not in _PORTRAIT_CACHE:
                    self._reading.add(key)
                    return key
            self._threads -= 1
            return None

    def _work(self):
        while True:
            key = self._next()
            if key is None:
                return
            try:
                image = _scaled_image(key[0], key[1], key[4])
            except Exception:
                image = None
            try:
                self._read.emit(key, image)
            except RuntimeError:   # the app is closing
                return

    def _store(self, key, image):
        _remember_portrait(key, None if image is None else _pixmap_of(image, key[4]))
        with self._lock:
            self._reading.discard(key)
        self.ready.emit(key)


_LOADER = []


def _picture_loader():
    if not _LOADER:
        _LOADER.append(_PictureLoader())
    return _LOADER[0]


def _portrait(path, size=PORTRAIT):
    """A pixmap of an image file fitted into ``size`` (read scaled, sharp on a scaled screen); None when the file
    cannot be read."""
    ratio = _screen_ratio()
    image = _scaled_image(path, size, ratio)
    return None if image is None else _pixmap_of(image, ratio)


def _cached_portrait(path, size):
    """:func:`_portrait`, kept per file (its path, size and change time) and size: refreshing the cards re-reads
    no picture."""
    key = _portrait_key(path, size)
    if key is None:
        return None
    if key not in _PORTRAIT_CACHE:
        _remember_portrait(key, _portrait(path, size))
    return _PORTRAIT_CACHE[key]


def _ask(parent, title, text):
    """A yes / no question (the app's prompt-profile confirmation box)."""
    try:
        from review_dialog import confirm_prompt_profile_action
        return bool(confirm_prompt_profile_action(parent, title, text))
    except Exception:
        return QMessageBox.question(parent, title, text) == QMessageBox.Yes


def _ask_count(parent, title, text, label, most):
    """:func:`_ask` with a number field (1 to ``most``) under the text: the number, 0 for No."""
    from review_dialog import confirm_prompt_profile_action
    row = QWidget()
    line = QHBoxLayout(row)
    line.setContentsMargins(0, 8, 0, 8)
    spin = QSpinBox()   # native
    spin.setRange(1, most)
    line.addStretch()
    line.addWidget(QLabel(label))
    line.addWidget(spin)
    line.addStretch()
    return spin.value() if confirm_prompt_profile_action(parent, title, text, extra=row) else 0


# ---------------------------------------------------------------------------------------------
# A book's character pictures: rename, reorder, delete, regenerate one sheet, art undo / redo
# (the cards, the picture viewer and the gallery share these; every change is one art undo step)
# ---------------------------------------------------------------------------------------------

import weakref as _weakref

#: the open Characters pages (a change made from the gallery or a viewer refreshes the page of that book)
_EDITORS = _weakref.WeakSet()

PICTURE_BUSY_NOTE = core.PICTURE_BUSY_NOTE
FIRST_SHEET_NOTE = core.FIRST_SHEET_NOTE
NO_OTHER_SHEET_NOTE = core.NO_OTHER_SHEET_NOTE


def _same_dir(a, b):
    return bool(a) and bool(b) and os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def _book_editor(output_dir):
    """The open Characters page showing ``output_dir``'s book, or None (also while it still reads the book: its
    ``refs`` are empty then and must not be saved)."""
    for editor in list(_EDITORS):
        try:
            if _same_dir(editor.output_dir, output_dir) and not editor.loading():
                return editor
        except RuntimeError:   # being deleted
            continue
    return None


def pictures_changed(owner, output_dir, source=None):
    """A book's character pictures changed (``references.json`` written): its open Characters page, its picture
    viewers and its gallery show them again (``source``: the one that made the change and refreshes itself)."""
    for editor in list(_EDITORS):
        try:
            if editor is not source and _same_dir(editor.output_dir, output_dir) and not editor._running:
                editor.reload_refs()
            if _same_dir(editor.output_dir, output_dir):
                editor.refresh_viewers()
        except RuntimeError:
            continue
    if getattr(owner, '_interactive_gallery_dialog', None) is not source:
        _reload_gallery(owner, output_dir)


def _reload_gallery(owner, output_dir):
    """The open gallery of the book reads it again (its viewers too)."""
    gallery = getattr(owner, '_interactive_gallery_dialog', None)
    try:
        if gallery is not None and _same_dir(gallery.output_dir, output_dir):
            gallery.reload()
    except RuntimeError:
        pass


class BookPictures:
    """The character pictures of one book (``output_dir()``) for a card, a viewer or the gallery: what a picture
    offers (:meth:`state`) and the changes, each one art undo step saved at once. The open Characters page of the book
    keeps its ``refs``; without one the file is read and written."""

    def __init__(self, owner, output_dir, parent):
        self.owner = owner
        self._output_dir = output_dir if callable(output_dir) else (lambda: output_dir)
        self.parent = parent

    @property
    def output_dir(self):
        return self._output_dir()

    def refs(self):
        editor = _book_editor(self.output_dir)
        return editor.refs if editor is not None else core.load_references(self.output_dir)

    def busy(self):
        """Why the pictures cannot change now ('' = they can): a job draws or a run works on the book."""
        if characters_job(self.owner) or current_run(self.owner):
            return PICTURE_BUSY_NOTE
        return ''

    def items(self, name=None):
        """The pictures as gallery items (:func:`ipc.gallery_reference_sheets`), of ``name`` only when given."""
        if not self.output_dir:
            return []
        items = ipc.gallery_reference_sheets(self.output_dir, self.refs())
        if name is None:
            return items
        wanted = core._norm_space(name).casefold()
        return [item for item in items if item.character.casefold() == wanted]

    def state(self, name, rel, refs=None):
        """What the picture ``rel`` of ``name`` offers: ``{'drawn', 'first', 'choices' ([(picture, label)]),
        'can_left', 'can_right', 'label', 'busy' (why nothing can change, or '')}``."""
        return core.picture_state(refs if refs is not None else self.refs(), name, rel, self.busy())

    def change(self, name, label, change):
        """Make ``change(refs)`` as one art undo step of ``name``, save, and refresh the book's pages. Returns what
        ``change`` returned (None when the pictures cannot change now)."""
        if not self.output_dir or self.busy():
            return None
        editor = _book_editor(self.output_dir)
        refs = editor.refs if editor is not None else core.load_references(self.output_dir)
        result = core.art_change(self.output_dir, refs, name, label, lambda: change(refs))
        core.save_references(self.output_dir, refs)
        if editor is not None:
            editor._render()
        pictures_changed(self.owner, self.output_dir, source=editor)
        return result

    def rename(self, name, rel, text=None):
        """**Rename sheet…**: ``text`` (None = ask; an empty name brings the generated label back). Returns the
        label now shown, or None."""
        if self.busy():
            return None
        if text is None:
            refs = self.refs()
            title, label = core.rename_prompt(refs, name, rel)
            text, ok = QInputDialog.getText(self.parent, title, label, text=core.picture_label(refs, rel))
            if not ok:
                return None
        return self.change(name, core.ART_STEP_RENAME, lambda refs: core.rename_picture(refs, rel, text))

    def move(self, name, rel, delta):
        """Move left (-1) / Move right (+1). Returns True when it moved."""
        return bool(self.change(name, core.ART_STEP_REORDER, lambda refs: core.move_picture(refs, name, rel, delta)))

    def set_order(self, name, rels):
        """The order dragged to in a card's picture strip."""
        return bool(self.change(name, core.ART_STEP_REORDER, lambda refs: core.set_picture_order(refs, name, rels)))

    def delete(self, pictures, ask=True):
        """**Delete sheet…** of ``pictures`` (``[(character, picture)]``) after one question; one art undo step per
        character. Returns how many were deleted."""
        pictures = [(name, rel) for name, rel in pictures or () if name and rel]
        if not pictures or self.busy():
            return 0
        if ask:
            refs = self.refs()
            question = core.picture_delete_confirmation(
                [(name, core.picture_display_label(refs, rel)) for name, rel in pictures])
            if not _ask(self.parent, "Delete Images" if len(pictures) > 1 else "Delete sheet", question):
                return 0
        deleted = 0
        by_name = {}
        for name, rel in pictures:
            by_name.setdefault(name, []).append(rel)
        for name, rels in by_name.items():
            deleted += self.change(name, core.ART_STEP_DELETE, lambda refs, n=name, r=rels: sum(
                1 for rel in r if core.retire_picture(self.output_dir, refs, rel, n))) or 0
        return deleted

    def undo(self, name):
        """**◀ Previous**."""
        return self._step(name, core.undo_art)

    def redo(self, name):
        """**Next ▶**."""
        return self._step(name, core.redo_art)

    def use_version(self, name, index):
        """**✔ Use this version** (View versions): version ``index`` becomes ``name``'s art. Returns True, or None."""
        return self._step(name, lambda output_dir, refs, who: core.switch_art_version(output_dir, refs, who, index)
                          or None)

    def _step(self, name, step):
        if not self.output_dir or self.busy():
            return None
        editor = _book_editor(self.output_dir)
        refs = editor.refs if editor is not None else core.load_references(self.output_dir)
        label = step(self.output_dir, refs, name)
        if label is None:
            return None
        core.save_references(self.output_dir, refs)
        if editor is not None:
            editor._render()
        pictures_changed(self.owner, self.output_dir, source=editor)
        return label

    def regenerate(self, name, rel, parent_rel=None, anchor=None):
        """**Regenerate sheet** / **Regenerate sheet from…**: the card's job path on the book's Characters page.
        Returns True when the job started."""
        editor = self._page(anchor)
        return editor.regenerate_sheet(name, rel, parent_rel) if editor is not None else False

    def create_sheets(self, name, rels, anchor=None):
        """**Create reference sheet…** from ``name``'s own pictures ``rels``, asked over ``anchor``: the card's job path
        on the book's Characters page. Returns True when the job started."""
        if self.busy():
            return False
        editor = self._page(anchor)
        return editor.create_picture_sheets(name, rels, anchor) if editor is not None else False

    def _page(self, anchor=None):
        """The book's Characters page (opened on the book when it is not open), or None."""
        editor = _book_editor(self.output_dir)
        if editor is None:
            window = open_settings_dialog(self.owner, anchor or self.parent, self.output_dir, focus='characters')
            editor = getattr(window, 'references', None) if window is not None else None
            if editor is not None:
                editor.ensure_loaded(cards=False)
            if editor is None or not _same_dir(editor.output_dir, self.output_dir):
                return None
        return editor


def build_picture_menu(parent, state, *, open_text="🔍 Open"):
    """The right-click menu of one character picture (its card strip; the viewer has the same actions as buttons):
    ``(menu, {action: (what, argument)})``; ``what`` is 'open', 'create_sheet' (your own pictures), 'regenerate',
    'regenerate_from' (argument: the parent picture), 'rename', 'left', 'right' or 'delete'."""
    menu = QMenu(parent)
    menu.setStyleSheet(CARD_MENU_STYLE)
    menu.setToolTipsVisible(True)
    actions = {}
    busy = state['busy']
    noun = "sheet" if state['drawn'] else "image"
    if open_text:
        actions[menu.addAction(open_text)] = ('open', None)
        menu.addSeparator()
    if state['drawn']:
        regenerate = menu.addAction(f"🔄 {core.REGENERATE_SHEET_LABEL}")
        regenerate.setToolTip(busy or (core.REGENERATE_FIRST_SHEET_TIP if state['first'] else
                                       core.REGENERATE_SHEET_TIP))
        regenerate.setEnabled(not busy)
        actions[regenerate] = ('regenerate', None)
        sub = menu.addMenu(core.REGENERATE_SHEET_FROM_LABEL)
        sub.setStyleSheet(CARD_MENU_STYLE)
        sub.setToolTipsVisible(True)
        for rel, label in state['choices']:
            action = sub.addAction(label)
            action.setToolTip(f"Draw this sheet from \"{label}\" (kept as the sheet it is drawn from)")
            actions[action] = ('regenerate_from', rel)
        sub.menuAction().setEnabled(bool(state['choices']) and not busy)
        sub.menuAction().setToolTip(busy or (FIRST_SHEET_NOTE if state['first'] else "" if state['choices']
                                             else NO_OTHER_SHEET_NOTE))
    else:
        create = menu.addAction(core.PICTURE_SHEET_LABEL)
        create.setToolTip(core.picture_sheet_tooltip(state))
        create.setEnabled(not busy)
        actions[create] = ('create_sheet', None)
    rename = menu.addAction(f"✏ Rename {noun}…")
    rename.setToolTip(core.RENAME_PICTURE_TIP)
    rename.setEnabled(not busy)
    actions[rename] = ('rename', None)
    left = menu.addAction(f"◀ {core.MOVE_LEFT_LABEL}")
    left.setEnabled(state['can_left'] and not busy)
    actions[left] = ('left', None)
    right = menu.addAction(f"{core.MOVE_RIGHT_LABEL} ▶")
    right.setEnabled(state['can_right'] and not busy)
    actions[right] = ('right', None)
    menu.addSeparator()
    delete = menu.addAction(f"🗑 Delete {noun}…")
    delete.setToolTip(busy or core.DELETE_PICTURE_TIP)
    delete.setEnabled(not busy)
    actions[delete] = ('delete', None)
    return menu, actions


def run_picture_action(pictures, name, rel, what, argument=None, *, opener=None, anchor=None):
    """Do the picture menu's (or viewer's) ``what`` on ``rel`` of ``name`` with ``pictures`` (:class:`BookPictures`)."""
    if what == 'open':
        return opener(name, rel) if opener is not None else None
    if what == 'create_sheet':
        return pictures.create_sheets(name, [rel], anchor)
    if what == 'regenerate':
        return pictures.regenerate(name, rel, None, anchor)
    if what == 'regenerate_from':
        return pictures.regenerate(name, rel, argument, anchor)
    if what == 'rename':
        return pictures.rename(name, rel)
    if what in ('left', 'right'):
        return pictures.move(name, rel, -1 if what == 'left' else 1)
    if what == 'delete':
        return pictures.delete([(name, rel)])
    return None


class _PictureStrip(QListWidget):
    """A card's pictures in a row (its order is the one Sheets sent per character uses): click opens the viewer,
    drag reorders (Qt's own list drag), right-click shows the picture menu."""

    reordered = Signal(list)   # the pictures in their new order

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.ListMode)
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(False)
        self.setIconSize(QSize(*PORTRAIT))
        self.setSpacing(3)
        self.setUniformItemSizes(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setFocusPolicy(Qt.NoFocus)   # a click never moves the keyboard focus (the list keeps its scroll place)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setFrameShape(QFrame.NoFrame)
        # room for a sideways scroll bar under the pictures when they do not fit the card
        self.setFixedHeight(PORTRAIT[1] + 16 + self.horizontalScrollBar().sizeHint().height())
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setStyleSheet("QListWidget { background: transparent; } "
                           "QListWidget::item { background-color: #2a2d33; border: 1px solid #3a4555; "
                           "border-radius: 3px; padding: 1px; color: #9aa0a6; } "
                           "QListWidget::item:selected { border: 1px solid #5a9fd4; background-color: #2a2d33; }")
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.model().rowsMoved.connect(lambda *_a: self.reordered.emit(self.pictures()))

    def pictures(self):
        return [self.item(i).data(Qt.UserRole) for i in range(self.count())]

    def fit_width(self):
        """At most as wide as its pictures; narrower cards scroll it sideways (the profile box sits below)."""
        self.setMinimumWidth(PORTRAIT[0] + 18)
        self.setMaximumWidth(max(1, self.count()) * (PORTRAIT[0] + 14) + 4)


_CARD_STYLE = ("QFrame#character_card { background-color: #252526; border: 1px solid #3a4555; "
               "border-radius: 6px; }")
#: The cards' look, set once on the list (a sheet per card cost more than the card)
#: a card ticked for a batch action (Ctrl / Shift click)
_CARD_SELECTED_STYLE = ("QFrame#character_card[selected=\"true\"] { background-color: #2b3a4d; "
                        "border: 1px solid #5a9fd4; }")
_CARDS_HOST_STYLE = ("QWidget#characters_host { background-color: #1e1e1e; } " + _CARD_STYLE + _CARD_SELECTED_STYLE +
                     " QLabel#card_chevron { color: #9aa0a6; font-size: 11pt; background: transparent; }"
                     " QLabel#card_title { font-size: 11pt; font-weight: bold; color: #ffffff; background: transparent; }"
                     " QLabel#card_quiet { color: #9aa0a6; font-size: 9pt; background: transparent; }"
                     " QLabel#card_note { color: #f6ad55; font-size: 9pt; background: transparent; }"
                     " QLabel#card_status { color: #5a9fd4; font-size: 9pt; background: transparent; }"
                     " QLabel#card_link { font-size: 9pt; background: transparent; }"
                     " QLabel#card_thumb { background-color: #2a2d33; border: 1px solid #3a4555; border-radius: 3px; }"
                     " QLabel#card_thumb_empty { color: #6b7280; background-color: #1e1e1e; font-size: 8pt;"
                     " border: 1px dashed #3a4555; border-radius: 3px; }")


def _card_detail(attr):
    """A part of the unfolded card (built the first time anything asks for it)."""
    def get(self):
        self.ensure_details()
        return getattr(self, '_' + attr)
    return property(get)


class CharacterCard(QFrame):
    """One character of the Characters menu. Folded (the default) it is one row: the first picture, the name, the
    gender the glossary gives, the glossary line (cut behind **Read more**), the profile state, the Priority slider,
    the Narrator box and the Generate buttons. Unfolded (a click on the row or its ▸) it also shows every picture
    (each reference sheet), the profile (editable; what you type is saved as your own a moment after the typing
    stops and when the card folds or the window closes; Ctrl+Z / Ctrl+Y undo and redo), Replace art, Add own image
    and Delete (its images and profile). The unfolded part is
    built the first time it is opened, so a book with hundreds of characters opens at once. The editor
    (:class:`ReferencesEditor`) does the work; the card only shows."""

    profile = _card_detail('profile')
    replace_btn = _card_detail('replace_btn')
    add_btn = _card_detail('add_btn')
    delete_btn = _card_detail('delete_btn')
    autosave_timer = _card_detail('autosave_timer')
    thumbs = _card_detail('thumbs')

    def __init__(self, editor, name, parent=None):
        super().__init__(parent)
        self.editor = editor
        self.name = name
        self.setObjectName('character_card')
        self._details = None
        self._expanded = False
        self._busy = False
        self._selected = False   # ticked for a batch action (Ctrl / Shift click on the row)
        self._batch_count = 0    # how many cards the Generate buttons act on (the selection's size; 0 / 1 = this one)
        self._button_labels = ("Generate profile", "Generate art")
        self._art_tip = ""
        self._shown = None   # the last refresh: (refs, entry text, note, draft, gender)
        self._thumb_key, self._thumb_count = None, 0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)
        self.head = QWidget()
        row = QHBoxLayout(self.head)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        # ticks the card for the bar above the list (Shift click: the range from the last ticked one)
        self.select_cb = _create_styled_checkbox(editor.owner, "")
        self.select_cb.setToolTip("Select this character for Regenerate profiles / Regenerate art above the list "
                                  "(Shift click selects a range)")
        self.select_cb.clicked.connect(lambda _on=False: editor.card_clicked(
            self.name, bool(QApplication.keyboardModifiers() & Qt.ShiftModifier)))
        row.addWidget(self.select_cb, 0, Qt.AlignVCenter)
        self.chevron = QLabel("▸")
        self.chevron.setObjectName('card_chevron')
        self.chevron.setFixedWidth(14)
        self.chevron.setToolTip(EXPAND_TOOLTIP)
        self.chevron.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.chevron, 0, Qt.AlignVCenter)
        self.thumb = QLabel()
        self.thumb.setFixedSize(COMPACT_THUMB[0] + 2, COMPACT_THUMB[1] + 2)
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setWordWrap(True)
        row.addWidget(self.thumb, 0, Qt.AlignTop)
        column = QVBoxLayout()
        column.setSpacing(2)
        row.addLayout(column, 1)

        # the name and the details, then the buttons on their own line: they sit in the same place on every card,
        # whatever the first line holds (both wrap when the cards column is narrow)
        self.head_row = FlowRow(horizontal_spacing=8, vertical_spacing=4)
        head = self.head_row.flow
        self.title = self._label(name, 'card_title')
        head.addWidget(self.title)
        self.gender = self._label("", 'card_quiet')
        self.gender.hide()
        head.addWidget(self.gender)
        self.note = self._label("", 'card_note')
        self.note.hide()
        head.addWidget(self.note)
        self.status = self._label("", 'card_status')
        self.status.hide()
        head.addWidget(self.status)
        self.state = self._label("", 'card_quiet')
        head.addWidget(self.state)
        # the profile's type (Character / Object; Other shows as the "Not a visible thing" mark below)
        self.kind = self._label("", 'card_quiet')
        self.kind.setObjectName('profile_type')
        self.kind.setToolTip("The profile's type: Character (an entry type with the gender field), Object (a thing "
                             "that can be drawn) or Other (it cannot be drawn: \"" + core.NOT_VISIBLE_LABEL + "\")")
        self.kind.hide()
        head.addWidget(self.kind)
        # an object entry whose profile said it cannot be seen: no sheet is made for it until the mark is cleared
        self.not_visible = self._label(core.NOT_VISIBLE_LABEL, 'card_status')
        self.not_visible.setToolTip(core.NOT_VISIBLE_TOOLTIP)
        self.not_visible.hide()
        head.addWidget(self.not_visible)
        # the profile reply's comment about it (why it is not a visible thing), small and muted next to the mark
        self.not_visible_comment = self._label("", 'card_quiet')
        self.not_visible_comment.setObjectName('not_visible_comment')
        self.not_visible_comment.setWordWrap(True)
        self.not_visible_comment.hide()
        head.addWidget(self.not_visible_comment)
        self.ask_again_btn = _button(core.NOT_VISIBLE_CLEAR_LABEL, 'default',
                                     "Clear the \"" + core.NOT_VISIBLE_LABEL + "\" mark: the next Auto Expand "
                                     "Profiles or Generate profile asks the text model about this entry again",
                                     compact=True)
        self.ask_again_btn.hide()
        head.addWidget(self.ask_again_btn)
        # Priority, its slider and its value stay together on a line
        priority = QWidget()
        priority_row = QHBoxLayout(priority)
        priority_row.setContentsMargins(0, 0, 0, 0)
        priority_row.setSpacing(8)
        self.priority_label = self._label("Priority", 'card_quiet')
        priority_row.addWidget(self.priority_label)
        self.priority_slider = QSlider(Qt.Horizontal)
        self.priority_slider.setRange(0, core.MAX_PRIORITY)
        self.priority_slider.setSingleStep(1)
        self.priority_slider.setPageStep(1)
        self.priority_slider.setTickPosition(QSlider.TicksBelow)
        self.priority_slider.setTickInterval(1)
        self.priority_slider.setFixedWidth(72)
        self.priority_slider.wheelEvent = lambda event: event.ignore()   # the list scrolls, the slider stays
        self.priority_slider.setToolTip(PRIORITY_TOOLTIP)
        self.priority_label.setToolTip(PRIORITY_TOOLTIP)
        priority_row.addWidget(self.priority_slider)
        self.priority_value = self._label("0", 'card_quiet')
        self.priority_value.setFixedWidth(10)
        priority_row.addWidget(self.priority_value)
        head.addWidget(priority)
        self.narrator_cb = _create_styled_checkbox(editor.owner, 'Narrator ("I")')
        self.narrator_cb.setToolTip(
            "Tick when this character tells the story in the first person: its profile also reads the paragraphs "
            "where \"I\" describes their own looks or clothes (\"I threw on my lab coat\"). One narrator per book.")
        head.addWidget(self.narrator_cb)
        self.profile_btn = _button("Generate profile", 'accent', compact=True)
        self.art_btn = _button("Generate art", 'accent', compact=True)
        # the planned sheets a character with drawn art has not got yet (the automatic paths never add them)
        self.more_art_btn = _button(ADDITIONAL_ART_LABEL, 'accent', compact=True)
        self.more_art_btn.hide()
        self._more_art = (False, False, 0)   # (shown, has a profile, sheets to draw)
        # Regenerate art ▾: how many versions to draw at once (the arrow toggles the popup)
        self.art_versions_btn = _button("▾", 'accent', core.REGENERATE_VERSIONS_TIP, compact=True)
        self.art_btn.setStyleSheet(self.art_btn.styleSheet() + ReferenceSplitButton._MAIN_EXTRA)
        self.art_versions_btn.setStyleSheet(
            self.art_versions_btn.styleSheet() + " QPushButton { border-top-left-radius: 0; "
            "border-bottom-left-radius: 0; border-left: 1px solid #1e1e1e; padding: 3px 5px; }")
        self.art_versions_popup = VersionCountPopup(self)
        art_pair = QWidget()
        art_row = QHBoxLayout(art_pair)
        art_row.setContentsMargins(0, 0, 0, 0)
        art_row.setSpacing(0)
        art_row.addWidget(self.art_btn)
        art_row.addWidget(self.art_versions_btn)
        self.buttons_row = FlowRow(horizontal_spacing=8, vertical_spacing=4)
        buttons = self.buttons_row.flow
        buttons.addWidget(self.profile_btn)
        buttons.addWidget(art_pair)
        buttons.addWidget(self.more_art_btn)
        # the character's art versions: every drawing, Replace art, a sheet redrawn or deleted is a new version at the
        # end; none is ever dropped (◀ / ▶ switch, View versions shows them all in the Gallery)
        self.undo_art_btn = _button(core.PREVIOUS_VERSION_LABEL, 'default', compact=True)
        self.version_label = self._label("", 'card_quiet')
        self.redo_art_btn = _button(core.NEXT_VERSION_LABEL, 'default', compact=True)
        self.versions_btn = _button(core.VIEW_VERSIONS_LABEL, 'default', core.VIEW_VERSIONS_TIP, compact=True)
        self._art_history = (False, False, False)   # (shown, has a previous version, has a next one)
        self.version_row = QWidget()   # one unit: the four never end up on two lines
        version_row = QHBoxLayout(self.version_row)
        version_row.setContentsMargins(0, 0, 0, 0)
        version_row.setSpacing(6)
        for widget in (self.undo_art_btn, self.version_label, self.redo_art_btn, self.versions_btn):
            version_row.addWidget(widget)
        buttons.addWidget(self.version_row)
        column.addWidget(self.head_row)
        column.addWidget(self.buttons_row)
        if editor.card_button_widths is None:   # one width whatever the label says: the buttons line up card to card
            self.profile_btn.setText("Regenerate profile (99)")
            self.art_btn.setText("Regenerate art (99)")
            editor.card_button_widths = self.profile_btn.sizeHint().width(), self.art_btn.sizeHint().width()
        for button, width in zip((self.profile_btn, self.art_btn), editor.card_button_widths):
            button.setMinimumWidth(width)
        self._show_button_labels()
        entry_row = QHBoxLayout()
        entry_row.setSpacing(6)
        self.entry = self._label("", 'card_quiet')
        self.entry.setWordWrap(True)
        entry_row.addWidget(self.entry, 1)
        self.entry_more = self._label("", 'card_link')
        self.entry_more.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        self.entry_more.linkActivated.connect(self._toggle_entry)
        entry_row.addWidget(self.entry_more, 0, Qt.AlignBottom)
        column.addLayout(entry_row)
        column.addStretch(1)   # a thumbnail taller than the text: the lines stay at the top
        self._entry_text = ""
        self._entry_open = False
        outer.addWidget(self.head)

        self.narrator_cb.toggled.connect(lambda checked: editor.set_narrator(self.name, checked))
        self.priority_slider.valueChanged.connect(self._on_priority)
        self.ask_again_btn.clicked.connect(lambda: editor.clear_not_visible(self.name))
        self.profile_btn.clicked.connect(lambda: editor.generate(self.name, 'profile'))
        self.art_btn.clicked.connect(lambda: editor.generate(self.name, 'art'))
        self.more_art_btn.clicked.connect(lambda: editor.generate(self.name, ADDITIONAL_ART_STEP))
        self.undo_art_btn.clicked.connect(lambda: editor.undo_art(self.name))
        self.redo_art_btn.clicked.connect(lambda: editor.redo_art(self.name))
        self.versions_btn.clicked.connect(lambda: editor.view_versions(self.name))
        self.art_versions_btn.clicked.connect(lambda: self.art_versions_popup.toggle_below(self.art_versions_btn))
        self.art_versions_popup.chosen.connect(lambda count: editor.generate(self.name, 'art', versions=count))

    @staticmethod
    def _label(text, name):
        label = QLabel(text)
        label.setObjectName(name)   # its look: the list's sheet (_CARDS_HOST_STYLE)
        return label

    def _on_priority(self, value):
        self.priority_value.setText(str(value))
        self.editor.set_priority(self.name, value)

    def _show_priority(self, value):
        blocked = self.priority_slider.blockSignals(True)
        self.priority_slider.setValue(value)
        self.priority_slider.blockSignals(blocked)
        self.priority_value.setText(str(value))

    # ---- the profile box: saved by itself a moment after the typing stops ------------------------------
    def _on_profile_edited(self):
        self.editor.draft_changed(self.name, self._profile.toPlainText())
        if self.name in self.editor._drafts:
            self._autosave_timer.start()   # (re)started by every change: saved once the typing pauses
        else:
            self._autosave_timer.stop()   # back to the stored text: nothing to save

    def flush_profile(self):
        """Save the profile being typed now (the pause is not waited for): the card folds, the window closes,
        the book changes or a job starts."""
        if self._details is None:
            return
        pending = self._autosave_timer.isActive()
        self._autosave_timer.stop()
        if pending or self.name in self.editor._drafts:
            self.editor.autosave_profile(self.name, self._profile.toPlainText())

    # ---- folding ----------------------------------------------------------------------------------
    def mouseReleaseEvent(self, event):
        """A click on the row (not on a button or link) folds or unfolds the card."""
        if event.button() == Qt.LeftButton and event.position().y() <= self.head.geometry().bottom():
            modifiers = event.modifiers()
            if modifiers & (Qt.ControlModifier | Qt.ShiftModifier):
                # Ctrl: tick / untick this card; Shift: tick the cards from the last ticked one to this one. The
                # Generate buttons of a ticked card then work on every ticked card
                self.editor.card_clicked(self.name, bool(modifiers & Qt.ShiftModifier))
            else:
                self.set_expanded(not self._expanded)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def set_selected(self, selected, count=0):
        """Show this card ticked (or not) for a batch action; ``count``: the size of the selection (the Generate
        buttons then read "Generate profile (3)")."""
        selected = bool(selected)
        count = count if selected else 0
        if self.select_cb.isChecked() != selected:   # (a click has changed the box already)
            self.select_cb.setChecked(selected)
        if selected != self._selected:
            self._selected = selected
            self.setProperty('selected', selected)
            self.style().unpolish(self)
            self.style().polish(self)
        if count != self._batch_count:
            self._batch_count = count
            self._show_button_labels()

    def _show_button_labels(self):
        profile, art = self._button_labels
        self.profile_btn.setText(core.batch_button_text(profile, self._batch_count))
        self.art_btn.setText(core.batch_button_text(art, self._batch_count))
        if self._batch_count > 1:
            self.profile_btn.setToolTip(f"Write the profile of the {self._batch_count} selected entries, in parallel "
                                        f"with batch mode (one request each)")
            self.art_btn.setToolTip(f"Draw the reference sheets of the {self._batch_count} selected entries, in "
                                    f"parallel with batch mode (one request each)")
        else:
            self.profile_btn.setToolTip("")
            self.art_btn.setToolTip(self._art_tip)

    def is_expanded(self):
        return self._expanded

    def set_expanded(self, expanded):
        expanded = bool(expanded)
        if expanded:
            self.ensure_details()
        elif self._expanded:
            self.flush_profile()
        if self._details is not None:
            self._details.setVisible(expanded)
        self._expanded = expanded
        self.chevron.setText("▾" if expanded else "▸")
        self.chevron.setToolTip(COLLAPSE_TOOLTIP if expanded else EXPAND_TOOLTIP)
        self.editor.card_expanded(self.name, expanded)

    def ensure_details(self):
        """Build the unfolded part (all pictures, the profile editor and the other buttons) once."""
        if self._details is not None:
            return self._details
        editor = self.editor
        details = QWidget()
        layout = QVBoxLayout(details)
        layout.setContentsMargins(22, 2, 0, 0)
        layout.setSpacing(4)
        # the pictures get their own row (it scrolls sideways when they do not fit), the profile the full width below
        body = QVBoxLayout()
        body.setSpacing(6)
        pictures = QHBoxLayout()
        pictures.setSpacing(10)
        # every picture in the card's order: click opens the viewer, drag reorders, right-click for the sheet actions
        self._thumbs = _PictureStrip()
        self._thumbs.itemClicked.connect(lambda item: editor.open_picture(self.name, item.data(Qt.UserRole)))
        self._thumbs.customContextMenuRequested.connect(self._picture_menu)
        self._thumbs.reordered.connect(lambda rels: editor.pictures.set_order(self.name, rels))
        pictures.addWidget(self._thumbs, 1, Qt.AlignTop)
        self._no_art = QLabel(NO_IMAGE_HINT)
        self._no_art.setWordWrap(True)
        self._no_art.setFixedSize(PORTRAIT[0], PORTRAIT[1])
        self._no_art.setAlignment(Qt.AlignCenter)
        self._no_art.setStyleSheet("color: #6b7280; background-color: #1e1e1e; border: 1px dashed #3a4555; "
                                   "border-radius: 3px;")
        pictures.addWidget(self._no_art, 0, Qt.AlignTop)
        pictures.addStretch(0)
        body.addLayout(pictures)
        self._profile = QPlainTextEdit()
        self._profile.setPlaceholderText("No profile yet: Generate profile writes one from the translated chapters, "
                                         "or type your own")
        self._profile.setToolTip(PROFILE_BOX_TOOLTIP)
        self._profile.setMinimumHeight(110)
        self._profile.setMaximumHeight(240)
        body.addWidget(self._profile)
        # no Save button: the text is saved as your own once the typing pauses (and when the card folds)
        self._autosave_timer = QTimer(details)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(PROFILE_AUTOSAVE_MS)
        self._autosave_timer.timeout.connect(self.flush_profile)
        layout.addLayout(body)
        buttons = QHBoxLayout()
        self._add_btn = _button("Add own image…", 'default', "Add a picture of your own as a reference of this character",
                                compact=True)
        self._replace_btn = ReferenceSplitButton(
            "🖼 Replace art", 'default', "Use your own picture, one of the book's own pictures or one Interactive "
            "Images already made instead of the one Glossarion drew: the drawn pictures of this character are "
            "removed, the picked ones are added",
            default=None, choices=REPLACE_ART_CHOICES, arrow_tip="Choose where the picture comes from", compact=True)
        self._replace_btn.enabled_provider = lambda choice: choice not in editor.replace_art_empty()
        self._replace_btn.note_provider = lambda: core.replace_art_note(editor.replace_art_empty(fresh=True))
        self._delete_btn = _button("🗑 Delete", 'danger', "Remove this character's reference images and profile",
                                   compact=True)
        buttons.addWidget(self._replace_btn)
        buttons.addWidget(self._add_btn)
        buttons.addStretch(1)
        buttons.addWidget(self._delete_btn)
        layout.addLayout(buttons)
        details.setVisible(self._expanded)
        self.layout().addWidget(details)
        self._details = details

        self._profile.textChanged.connect(self._on_profile_edited)
        self._add_btn.clicked.connect(lambda: editor.add_images(self.name))
        self._replace_btn.triggered.connect(lambda choice: editor.replace_art(self.name, choice))
        self._delete_btn.clicked.connect(lambda: editor.remove_character(self.name))
        self._set_details_busy(self._busy)
        if self._shown is not None:
            self._refresh_details(*self._shown[:4])
        return details

    # ---- state ------------------------------------------------------------------------------------
    def _set_details_busy(self, busy):
        if self._details is not None:
            for button in (self._replace_btn, self._add_btn, self._delete_btn):
                button.setEnabled(not busy)
            self._thumbs.setDragEnabled(not busy)   # no reordering while a job draws this book's pictures

    def set_busy(self, busy):
        self._busy = bool(busy)
        if self._busy:
            self.editor.park_focus(self)   # a disabled button's focus must not scroll the list to another widget
        for button in (self.profile_btn, self.art_btn, self.art_versions_btn, self.narrator_cb, self.priority_slider,
                       self.ask_again_btn):
            button.setEnabled(not busy)
        if busy:
            self.art_versions_popup.hide()
        self._show_more_art()
        self._show_art_history()
        self._set_details_busy(busy)

    def update_art_history(self, refs):
        """**◀ Previous** / "v2 / 5" / **Next ▶** / **View versions**: shown when the character has
        pictures or other versions, ◀ / ▶ enabled when there is a version that way; the tooltips name it."""
        index, count = core.art_version_position(refs, self.name)
        text = core.art_version_text(refs, self.name)
        self._art_history = (bool(text), index > 0, index < count - 1)
        self.version_label.setText(text)
        self.undo_art_btn.setToolTip(core.art_version_tooltip(refs, self.name, -1))
        self.redo_art_btn.setToolTip(core.art_version_tooltip(refs, self.name, 1))
        self._show_art_history()

    def _show_art_history(self):
        shown, can_undo, can_redo = self._art_history
        for button, can in ((self.undo_art_btn, can_undo), (self.redo_art_btn, can_redo), (self.versions_btn, True)):
            enabled = shown and can and not self._busy
            if not enabled:
                self.editor.park_focus(button)
            button.setVisible(shown)
            button.setEnabled(enabled)
        self.version_label.setVisible(shown)
        self.version_row.setVisible(shown)

    def _picture_menu(self, pos):
        """Right-click a picture: the sheet actions (:func:`build_picture_menu`)."""
        item = self._thumbs.itemAt(pos)
        if item is None:
            return None
        rel = item.data(Qt.UserRole)
        pictures = self.editor.pictures
        menu, actions = build_picture_menu(self._thumbs, pictures.state(self.name, rel, self.editor.refs))
        chosen = menu.exec(self._thumbs.viewport().mapToGlobal(pos))
        menu.deleteLater()
        if chosen is None or chosen not in actions:
            return None
        what, argument = actions[chosen]
        return run_picture_action(pictures, self.name, rel, what, argument, opener=self.editor.open_picture,
                                  anchor=self.editor)

    def update_more_art(self, refs=None):
        """**Add additional art**: shown when the character has a picture; it draws the planned sheets (up to
        Reference sheets per character) not drawn yet, else one more. ``refs``: the book's references (None = the last
        shown ones)."""
        if refs is None:
            refs = self._shown[0] if self._shown is not None else core.empty_references()
        shown = bool(core.character_pictures(refs, self.name))
        count = len(core.planned_additions(refs, self.name, self.editor.reference_sheets_cap())) if shown else 0
        self._more_art = (shown, count)
        self._show_more_art()

    def _show_more_art(self):
        shown, count = self._more_art
        enabled = shown and not self._busy
        if not enabled:
            self.editor.park_focus(self.more_art_btn)
        self.more_art_btn.setVisible(shown)
        self.more_art_btn.setEnabled(enabled)
        self.more_art_btn.setToolTip(core.additional_art_tooltip(count))

    def set_status(self, text):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _show_entry(self):
        """The glossary text, cut to a couple of lines behind **Read more** (a merged character has a line per
        other name)."""
        text = self._entry_text
        shown = bool(text) and text != self.name   # a bare name adds nothing
        short, cut = core.entry_preview(text)
        self.entry.setText(text if self._entry_open else short)
        self.entry.setVisible(shown)
        link = "Show less" if self._entry_open else "Read more"
        self.entry_more.setText(f'<a href="toggle" style="color: #5a9fd4;">{link}</a>')
        self.entry_more.setVisible(shown and cut)

    def _toggle_entry(self, _href=None):
        self._entry_open = not self._entry_open
        self._show_entry()

    def refresh(self, refs, entry_text, note, draft, gender=None):
        """Show ``refs`` (the book's references) for this character; ``draft`` is the unsaved profile text the
        user typed (None = none); ``gender``: what the glossary gives (None = keep the shown one)."""
        if gender is None:
            gender = self._shown[4] if self._shown is not None else ''
        self._shown = (refs, entry_text, note, draft, gender)
        user_images, drawn = core.character_images(refs, self.name)
        profile = core.get_profile(refs, self.name)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.gender.setText(gender)
        self.gender.setVisible(bool(gender))
        self.narrator_cb.blockSignals(True)
        self.narrator_cb.setChecked(core.is_narrator(refs, self.name))
        self.narrator_cb.blockSignals(False)
        self._show_priority(core.character_priority(refs, self.name))
        if entry_text != self._entry_text:
            self._entry_text, self._entry_open = entry_text, False
        self._show_entry()
        if draft is not None:
            self.state.setText("profile: unsaved changes")
        else:
            self.state.setText(core.profile_state_text(profile))
        kind = core.profile_type(refs, getattr(self.editor, '_entries', None) or [], self.name,
                                 getattr(self.editor, '_entry_types', None))
        shown_kind = kind if kind in (core.TYPE_CHARACTER, core.TYPE_OBJECT) else ''
        self.kind.setText(shown_kind)
        self.kind.setVisible(bool(shown_kind))
        unseen = core.is_not_visible(refs, self.name)
        self.not_visible.setVisible(unseen)
        comment = core.not_visible_comment(refs, self.name) if unseen else ''
        self.not_visible_comment.setText(comment)
        self.not_visible_comment.setVisible(bool(comment))
        self.not_visible.setToolTip(core.NOT_VISIBLE_TOOLTIP + ("\n\n" + comment if comment else ""))
        self.ask_again_btn.setVisible(unseen)
        redraws = core.has_sheets(refs, self.name)
        self._button_labels = ("Regenerate profile" if profile else "Generate profile",
                               "Regenerate art" if redraws else "Generate art")
        self._art_tip = ("Draw the reference sheets again (one per outfit and accessory variant, up to "
                         "Reference sheets per character); the pictures Glossarion drew before are replaced, "
                         "yours stay" if redraws else "Draw the reference sheets from the profile (one per "
                         "outfit and accessory variant, up to Reference sheets per character)")
        self._show_button_labels()
        self.update_more_art(refs)
        self.update_art_history(refs)
        # folded: the first picture (in the card's order), the others counted in its tooltip
        paths = core.character_pictures(refs, self.name)
        look = 'card_thumb' if paths else 'card_thumb_empty'
        if self.thumb.objectName() != look:
            self.thumb.setObjectName(look)
            self.thumb.style().unpolish(self.thumb)
            self.thumb.style().polish(self.thumb)
        self._thumb_count = len(paths)
        self._thumb_key = _portrait_key(self._full_path(paths[0][0]), COMPACT_THUMB) if paths else None
        if self._thumb_key is not None and self._thumb_key not in _PORTRAIT_CACHE:
            # read on the editor's picture thread (a few hundred pictures took seconds on the GUI thread)
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("…")
            self.thumb.setToolTip(paths[0][0])
            self.editor.load_thumb(self._thumb_key, self.name)
        else:
            self.show_thumb()
        if self._details is not None:
            self._refresh_details(refs, entry_text, note, draft)

    def show_thumb(self, key=None):
        """The folded card's picture, once it is read (``key``: the picture just read; another one is ignored)."""
        if key is not None and key != self._thumb_key:
            return
        pixmap = _PORTRAIT_CACHE.get(self._thumb_key) if self._thumb_key is not None else None
        if pixmap is not None:
            self.thumb.setPixmap(pixmap)
            self.thumb.setToolTip(f"{self._thumb_count} picture(s): unfold the card to see them all")
        else:
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("No art" if not self._thumb_count else "missing")
            self.thumb.setToolTip(NO_IMAGE_HINT if not self._thumb_count else "The picture cannot be read")

    def _full_path(self, rel):
        return os.path.join(core.interactive_dir(self.editor.output_dir), rel) if self.editor.output_dir else rel

    def _refresh_details(self, refs, entry_text, note, draft):
        user_images, drawn = core.character_images(refs, self.name)
        profile = core.get_profile(refs, self.name)
        shown = draft if draft is not None else (profile['text'] if profile else '')
        # only a different text replaces the box's: setPlainText clears its undo history (Ctrl+Z) and the cursor,
        # and the text being typed (a pending save) is never replaced
        if not self._autosave_timer.isActive() and self._profile.toPlainText().strip() != shown.strip():
            self._profile.blockSignals(True)
            self._profile.setPlainText(shown)
            self._profile.blockSignals(False)
        # the pictures: every one, in the card's order (the order you dragged, else yours then the sheets)
        strip = self._thumbs
        paths = core.character_pictures(refs, self.name)
        multiple = len(drawn) > 1
        blocked = strip.blockSignals(True)
        try:
            strip.clear()
            for rel, generated in paths:
                pixmap = _cached_portrait(self._full_path(rel), PORTRAIT)
                item = QListWidgetItem(QIcon(pixmap) if pixmap is not None else QIcon(),
                                       "" if pixmap is not None else "missing")
                item.setData(Qt.UserRole, rel)
                item.setSizeHint(QSize(PORTRAIT[0] + 8, PORTRAIT[1] + 8))
                sheet = core.picture_name(refs, rel) or (
                    (core.sheet_info(refs, rel) or {}).get('label') if generated and multiple else '')
                item.setToolTip((f"Reference sheet: {sheet}\n" if sheet and generated else
                                 f"Name: {sheet}\n" if sheet else "") + f"{rel}\n"
                                + ("drawn by Glossarion" if generated else "your image")
                                + "\nClick to open; drag to reorder; right-click to "
                                + ("regenerate" if generated else "create a reference sheet")
                                + ", rename, move or delete")
                strip.addItem(item)
        finally:
            strip.blockSignals(blocked)
        strip.fit_width()
        strip.setVisible(bool(paths))
        self._no_art.setVisible(not paths)


def _characters_window_closed(owner, job):
    """The Characters page was deleted (its window closed) while its job ran: the job keeps running in the
    background (owner 2026-12-19: closing the window threw a Regenerate art away); the main window's Stop still
    stops it. Its end reaches the main window and the book's open views (``run_bridge(owner).characters_ended``)."""
    job['editor'] = None
    if job.get('done') or job.get('stopping'):
        return
    _log(owner, "⏳ Interactive Images: the window closed; its character job keeps running in the background "
                "(Stop in the main window stops it)")


class CropSelection(QWidget):
    """A picture with the part that is kept: drag inside it to move it, a corner or an edge to resize it, or anywhere
    else to draw a new one. ``box()``: ``(left, top, right, bottom)`` as fractions of the picture."""

    changed = Signal()
    HANDLE = 9
    SMALLEST = 0.02

    def __init__(self, picture, box=None, parent=None):
        super().__init__(parent)
        self.picture = picture
        self._box = list(box or (0.0, 0.0, 1.0, 1.0))
        self._grip = None   # (what is dragged: 'move', or 'l' / 't' / 'r' / 'b' letters; the start point; the box then)
        self.setMouseTracking(True)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def sizeHint(self):
        return self.picture.size().scaled(QSize(760, 560), Qt.KeepAspectRatio)

    def box(self):
        return tuple(self._box)

    def set_box(self, box):
        self._box = list(box)
        self.update()
        self.changed.emit()

    def picture_rect(self):
        """Where the picture is drawn: as large as fits, centred, with room for the handles."""
        room = self.rect().adjusted(self.HANDLE, self.HANDLE, -self.HANDLE, -self.HANDLE)
        size = QSizeF(self.picture.size()).scaled(QSizeF(room.size()), Qt.KeepAspectRatio)
        return QRectF(room.x() + (room.width() - size.width()) / 2, room.y() + (room.height() - size.height()) / 2,
                      size.width(), size.height())

    def box_rect(self):
        area, (left, top, right, bottom) = self.picture_rect(), self._box
        return QRectF(area.x() + left * area.width(), area.y() + top * area.height(),
                      (right - left) * area.width(), (bottom - top) * area.height())

    def handles(self):
        """``{'l' / 'lt' / ...: the handle's rectangle}``: the corners and the middles of the edges."""
        rect, half = self.box_rect(), self.HANDLE / 2
        spots = {'lt': rect.topLeft(), 'rt': rect.topRight(), 'lb': rect.bottomLeft(), 'rb': rect.bottomRight(),
                 't': QPointF(rect.center().x(), rect.top()), 'b': QPointF(rect.center().x(), rect.bottom()),
                 'l': QPointF(rect.left(), rect.center().y()), 'r': QPointF(rect.right(), rect.center().y())}
        return {name: QRectF(spot.x() - half, spot.y() - half, self.HANDLE, self.HANDLE) for name, spot in spots.items()}

    def _grip_at(self, point):
        """What a press at ``point`` drags: a handle, an edge, the box itself, or '' (a new box)."""
        for name, rect in self.handles().items():
            if rect.adjusted(-4, -4, 4, 4).contains(point):
                return name
        rect, near = self.box_rect(), 5
        if rect.adjusted(-near, -near, near, near).contains(point):
            grip = ('l' if abs(point.x() - rect.left()) <= near else 'r' if abs(point.x() - rect.right()) <= near else '')
            grip += 't' if abs(point.y() - rect.top()) <= near else 'b' if abs(point.y() - rect.bottom()) <= near else ''
            return grip or 'move'
        return ''

    def _cursor(self, grip):
        return {'lt': Qt.SizeFDiagCursor, 'rb': Qt.SizeFDiagCursor, 'rt': Qt.SizeBDiagCursor, 'lb': Qt.SizeBDiagCursor,
                'l': Qt.SizeHorCursor, 'r': Qt.SizeHorCursor, 't': Qt.SizeVerCursor, 'b': Qt.SizeVerCursor,
                'move': Qt.SizeAllCursor}.get(grip, Qt.CrossCursor)

    def _fraction(self, point):
        area = self.picture_rect()
        return (min(1.0, max(0.0, (point.x() - area.x()) / max(1.0, area.width()))),
                min(1.0, max(0.0, (point.y() - area.y()) / max(1.0, area.height()))))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            grip = self._grip_at(event.position())
            self._grip = (grip or 'new', self._fraction(event.position()), list(self._box))

    def mouseMoveEvent(self, event):
        if self._grip is None:
            self.setCursor(self._cursor(self._grip_at(event.position())))
            return
        grip, start, box = self._grip
        x, y = self._fraction(event.position())
        left, top, right, bottom = box
        if grip == 'move':
            dx = min(1 - right, max(-left, x - start[0]))
            dy = min(1 - bottom, max(-top, y - start[1]))
            new = [left + dx, top + dy, right + dx, bottom + dy]
        elif grip == 'new':
            new = [min(start[0], x), min(start[1], y), max(start[0], x), max(start[1], y)]
            if new[2] - new[0] < self.SMALLEST or new[3] - new[1] < self.SMALLEST:
                new = box   # a click is no box
        else:
            new = list(box)
            if 'l' in grip:
                new[0] = min(x, right - self.SMALLEST)
            if 'r' in grip:
                new[2] = max(x, left + self.SMALLEST)
            if 't' in grip:
                new[1] = min(y, bottom - self.SMALLEST)
            if 'b' in grip:
                new[3] = max(y, top + self.SMALLEST)
        self.set_box(new)

    def mouseReleaseEvent(self, event):
        self._grip = None
        self.setCursor(self._cursor(self._grip_at(event.position())))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        area, rect = self.picture_rect(), self.box_rect()
        painter.drawPixmap(area, self.picture, QRectF(self.picture.rect()))
        shade = QPainterPath()
        shade.addRect(area)
        kept = QPainterPath()
        kept.addRect(rect)
        painter.fillPath(shade.subtracted(kept), QColor(0, 0, 0, 150))
        painter.setPen(QPen(QColor(255, 255, 255, 70), 1))
        for part in (1 / 3, 2 / 3):
            painter.drawLine(QPointF(rect.left() + rect.width() * part, rect.top()),
                             QPointF(rect.left() + rect.width() * part, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), rect.top() + rect.height() * part),
                             QPointF(rect.right(), rect.top() + rect.height() * part))
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(QColor('#5a9fd4'), 2))
        painter.drawRect(rect)
        painter.setPen(QPen(QColor('#1e1e1e'), 1))
        painter.setBrush(QColor('white'))
        for handle in self.handles().values():
            painter.drawRect(handle)
        painter.end()


class CropPictureDialog(QDialog):
    """✂ Crop… of the Art style reference: the picture with a :class:`CropSelection` on it (starting from the stored
    crop), Reset (the whole picture), 💾 Save and Cancel. ``box()`` is the chosen part, None = the whole picture.
    ``sheet_of`` (Create reference sheet): the title's text about the picture; its crop is for one request, so the
    button is OK, not Save."""

    def __init__(self, path, box=None, parent=None, sheet_of=''):
        super().__init__(parent)
        self._once = bool(sheet_of)
        self.setWindowTitle(f"Crop the picture: {sheet_of}" if sheet_of else "Crop the art style picture")
        self.setStyleSheet(DIALOG_STYLE)
        layout = QVBoxLayout(self)
        hint = QLabel(core.PICTURE_SHEET_CROP_HINT if sheet_of else
                      "Only the part inside the frame is sent as the art style. Drag the frame or its handles, or draw "
                      "a new one; the picture file is not changed.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        layout.addWidget(hint)
        self._size = _upright_size(QImageReader(path))
        image = _scaled_image(path, (1200, 900), _screen_ratio())
        self.selection = CropSelection(QPixmap.fromImage(image) if image is not None else QPixmap(1, 1), box)
        layout.addWidget(self.selection, 1)
        row = QHBoxLayout()
        self.reset_btn = _button("Reset", 'default', "The whole picture")
        self.size_label = QLabel("")
        self.size_label.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        self.save_btn = (_button("OK", 'primary', "Send the part inside the frame") if sheet_of else
                         _button("💾 Save", 'primary', "Use this part of the picture as the art style"))
        self.cancel_btn = _button("Cancel", tooltip="Send nothing" if sheet_of else '')
        row.addWidget(self.reset_btn)
        row.addWidget(self.size_label, 1)
        row.addWidget(self.save_btn)
        row.addWidget(self.cancel_btn)
        layout.addLayout(row)
        self.reset_btn.clicked.connect(lambda: self.selection.set_box((0.0, 0.0, 1.0, 1.0)))
        self.selection.changed.connect(self._sync)
        self.save_btn.clicked.connect(self._save)
        self.cancel_btn.clicked.connect(self.reject)
        self._sync()

    def box(self):
        return core.coerce_crop_box(self.selection.box())

    def _sync(self):
        left, top, right, bottom = self.selection.box()
        width, height = max(1, self._size.width()), max(1, self._size.height())
        self.size_label.setText(f"{round((right - left) * width)} × {round((bottom - top) * height)} of "
                                f"{width} × {height} px")
        self.reset_btn.setEnabled(self.box() is not None)

    def _save(self):
        if not self._once:
            try:
                from qt_widget_helpers import flash_saved
                flash_saved(self.save_btn)
            except Exception:
                pass
        self.accept()


class _ExpandedTile(QFrame):
    """One picture of the Expanded references: the picture (a click opens the viewer), its name and kind, Use in
    rotation, Crop and Remove."""

    PICTURE = (240, 135)

    def __init__(self, gallery, path):
        super().__init__()
        self.path, self.key = path, None
        self.setObjectName('expanded_tile')
        column = QVBoxLayout(self)
        column.setContentsMargins(8, 8, 8, 8)
        column.setSpacing(6)
        self.picture = QLabel("…")
        self.picture.setObjectName('expanded_picture')
        self.picture.setFixedSize(self.PICTURE[0] + 2, self.PICTURE[1] + 2)   # its frame goes around the picture
        self.picture.setAlignment(Qt.AlignCenter)
        self.picture.setCursor(Qt.PointingHandCursor)
        self.picture.setToolTip(path + "\nClick to open")
        self.picture.mouseReleaseEvent = lambda event: (gallery.open_picture(path)
                                                        if event.button() == Qt.LeftButton else None)
        column.addWidget(self.picture)
        line = QHBoxLayout()
        name = _ShortLabel("color: #e2e8f0; background: transparent;")
        name.setText(os.path.basename(path))
        name.setToolTip(path)
        self.kind = QLabel("")
        self.kind.setStyleSheet("color: #9aa0a6; font-size: 9pt; background: transparent;")
        line.addWidget(name, 1)
        line.addWidget(self.kind)
        column.addLayout(line)
        self.on_cb = _create_styled_checkbox(gallery.owner, core.EXPANDED_ROTATION_LABEL)
        self.on_cb.toggled.connect(lambda checked: gallery.set_on(path, checked))
        column.addWidget(self.on_cb)
        buttons = QHBoxLayout()
        self.crop_btn = _button("✂ Crop…", 'default', "Send only a part of this picture as the art style (the picture "
                                                       "file itself is never changed)", compact=True)
        self.crop_btn.clicked.connect(lambda: gallery.editor.crop_style_reference(path, gallery))
        self.remove_btn = _button("Remove", 'default', "Take it off this list (the file stays)", compact=True)
        self.remove_btn.clicked.connect(lambda: gallery.remove(path))
        buttons.addWidget(self.crop_btn)
        buttons.addWidget(self.remove_btn)
        buttons.addStretch(1)
        column.addLayout(buttons)

    def show_row(self, row):
        self.kind.setText(core.EXPANDED_KIND_LABELS[row['kind']])
        blocked = self.on_cb.blockSignals(True)
        self.on_cb.setChecked(row['on'])
        self.on_cb.blockSignals(blocked)
        if hasattr(self.on_cb, '_update_checkmark'):   # its ✓ follows a signal, blocked here (Select all / none)
            self.on_cb._update_checkmark()

    def show_picture(self):
        """The picture ``key`` (:func:`_portrait_key`; None: no file), once it is read."""
        pixmap = _PORTRAIT_CACHE.get(self.key) if self.key is not None else None
        self.crop_btn.setEnabled(pixmap is not None)
        if pixmap is not None:
            self.picture.setPixmap(pixmap)
        else:
            self.picture.setPixmap(QPixmap())
            self.picture.setText("Image not found" if self.key is None else
                                 "Cannot be read" if self.key in _PORTRAIT_CACHE else "…")


class ExpandedReferencesDialog(QDialog):
    """🖼 Expanded references: the pictures that take turns as the art style (:func:`core.expanded_references`), one
    tile each. Every change is saved at once (:func:`change_expanded_references`). It hosts its own picture viewer
    (:class:`ImageViewerDialog`) over the whole pictures; a tile shows what is sent (the crop)."""

    def __init__(self, editor, parent=None):
        super().__init__(parent)
        self.editor, self.owner = editor, editor.owner
        self.setWindowTitle(core.EXPANDED_GALLERY_TITLE)
        self.setStyleSheet(DIALOG_STYLE + "QFrame#expanded_tile { background-color: #2a2d33; border: 1px solid #3a4555; "
                           "border-radius: 4px; } QLabel#expanded_picture { background-color: #1e1e1e; color: #6b7280; "
                           "border: 1px solid #3a4555; border-radius: 3px; }")
        self._wrapped_tooltips = install_wrapped_tooltips(self)
        self.resize(860, 620)
        self.tiles, self._viewers, self._number = {}, [], 0
        layout = QVBoxLayout(self)
        head = FlowRow(horizontal_spacing=8, vertical_spacing=4)
        self.add_btn = _button(core.EXPANDED_ADD_LABEL, 'primary', "Add picture files of your own, in rotation")
        self.all_btn = _button("Select all", 'default', "Use every picture in rotation")
        self.none_btn = _button("Select none", 'default', "Take every picture out of the rotation")
        self.count_label = QLabel("")
        self.count_label.setStyleSheet("color: #5a9fd4;")
        for widget in (self.add_btn, self.all_btn, self.none_btn, self.count_label):
            head.flow.addWidget(widget)
        layout.addWidget(head)
        hint = QLabel(core.EXPANDED_GALLERY_HINT)
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        layout.addWidget(hint)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea { border: 1px solid #3a4555; background-color: #1e1e1e; }")
        host = QWidget()
        host.setObjectName('expanded_host')
        host.setStyleSheet("QWidget#expanded_host { background-color: #1e1e1e; }")
        host_layout = QVBoxLayout(host)
        self.tiles_row = FlowRow(horizontal_spacing=8, vertical_spacing=8)
        host_layout.addWidget(self.tiles_row)
        host_layout.addStretch(1)
        self.scroll.setWidget(host)
        layout.addWidget(self.scroll, 1)
        row = QHBoxLayout()
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #5a9fd4; font-size: 9pt;")
        close_btn = _button("Close")
        row.addWidget(self.note, 1)
        row.addWidget(close_btn)
        layout.addLayout(row)
        self.add_btn.clicked.connect(self.add_pictures)
        self.all_btn.clicked.connect(lambda: self.set_on(None, True))
        self.none_btn.clicked.connect(lambda: self.set_on(None, False))
        close_btn.clicked.connect(self.close)
        _picture_loader().ready.connect(self._on_ready)
        self.refresh()

    def refresh(self):
        """Show the list as it is saved now; the tiles that stay are kept."""
        rows = core.expanded_references(_config(self.owner))
        self.count_label.setText(core.expanded_references_count(_config(self.owner)))
        for button in (self.all_btn, self.none_btn):
            button.setEnabled(bool(rows))
        if [row['path'] for row in rows] != list(self.tiles):
            old, self.tiles = self.tiles, {}
            for row in rows:
                self.tiles[row['path']] = old.pop(row['path'], None) or _ExpandedTile(self, row['path'])
            while self.tiles_row.flow.count():
                self.tiles_row.flow.takeAt(0)
            for tile in old.values():
                tile.hide()
                tile.deleteLater()
            for tile in self.tiles.values():
                self.tiles_row.flow.addWidget(tile)
            self.tiles_row.updateGeometry()
        for row in rows:
            self.tiles[row['path']].show_row(row)
        self._read_pictures()
        for viewer in list(self._viewers):
            viewer.refresh_items()

    def _read_pictures(self):
        """The tiles' pictures: the cropped copies are made, then the pictures read, off the GUI thread."""
        self._number += 1
        number, crops, paths, ratio = self._number, dict(self.editor.style_ref_crops), list(self.tiles), _screen_ratio()

        def look(_stop):
            return {path: _portrait_key(core.cropped_style_reference(path, core.style_reference_crop(crops, path)),
                                        _ExpandedTile.PICTURE, ratio) for path in paths}

        def found(keys):
            if number != self._number or isinstance(keys, Exception):   # the list changed meanwhile: read again
                return
            for path, key in keys.items():
                self.tiles[path].key = key
                self.tiles[path].show_picture()
            _picture_loader().want(id(self), list(keys.values()))
        _work_for_dialog(self, look, found, 'expanded')

    def _on_ready(self, key):
        for tile in self.tiles.values():
            if tile.key == key:
                tile.show_picture()

    # ---- changes: each is saved at once and comes back through refresh() -------------------------------
    def set_on(self, path, on):
        """Use in rotation of one picture; ``path`` None: Select all / none."""
        change_expanded_references(self.owner, lambda config: core.set_expanded_reference_on(config, path, on))

    def add_pictures(self):
        paths = self.editor._pick_images()
        if paths:
            self.note.setText("")
            change_expanded_references(self.owner, lambda config: core.add_expanded_references(config, paths))

    def remove(self, path):
        kind = next((row['kind'] for row in core.expanded_references(_config(self.owner)) if row['path'] == path), '')
        change_expanded_references(self.owner, lambda config: core.remove_expanded_reference(config, path))
        self.note.setText(core.expanded_removed_note(kind))

    # ---- the picture viewer's host ---------------------------------------------------------------------
    def viewer_items(self, _image=None):
        return [ipc.viewer_picture(row['path'], core.EXPANDED_KIND_LABELS[row['kind']])
                for row in core.expanded_references(_config(self.owner)) if os.path.isfile(row['path'])]

    def viewer_characters(self):
        return None

    def open_picture(self, path):
        image = next((item for item in self.viewer_items() if item.path == path), None)
        if image is None:
            return None
        viewer = ImageViewerDialog(self, image, self)
        viewer.setAttribute(Qt.WA_DeleteOnClose, True)
        viewer.destroyed.connect(lambda *_a, v=viewer: self._viewers.remove(v) if v in self._viewers else None)
        self._viewers.append(viewer)
        viewer.show()
        return viewer


class _CharacterBridge(QObject):
    progress = Signal(str, str)   # character name, status (start / done / failed / skip)
    finished = Signal(object)     # ReferenceBuildResult or the exception
    loaded = Signal(int, object)          # a book read in the background: the load's number, what _book_reader gave
    glossary_read = Signal(int, object)   # the glossary changed: the load's number, what _glossary_reader gave
    style_picture = Signal(int, object)   # the Art style picture: the request's number, what _style_picture gave


class ReferencesEditor(QWidget):
    """The Characters menu: for each character of the book's glossary that the filter selects (entry types, minimum
    letters, then the characters you picked or else the cap) a card with its reference art, glossary line and profile, plus the book's art-style images.
    Everything lives in the book's ``references.json`` and is saved the moment it changes.

    Generate / Regenerate run ``interactive_images_runner.build_character_references`` on a worker thread (Stop
    ends it after the current request); "Generate all missing" is the same step a run starts with.

    ``defer_load`` (the settings window): the page never waits for a book. The glossary and the references are read on
    a thread behind the spinning Halgakos, then the cards are made a few at a time while the page is in view."""

    CARD_SLICE_S = 0.012   # how long one round of making or refreshing cards may take

    def __init__(self, owner, *, output_dir=None, parent=None, config_source=None, defer_load=False):
        super().__init__(parent)
        from types import SimpleNamespace

        from other_settings import glossary_entry_types_row, glossary_min_chars_slider_row

        self.owner = owner
        self.config_source = config_source or (lambda: _config(owner))
        self.client_factory = None   # tests
        self.refs = core.empty_references()
        self.output_dir = None
        self._entries = []
        self._entry_types = None   # the glossary's entry-type configuration (None = the defaults)
        self._drafts = {}
        self._cards = {}
        self.card_button_widths = None   # the cards' Generate profile / Generate art buttons (the first card's)
        self._card_names = None
        self._search = ''           # what the search field filters the cards by now
        self._shown_names = []      # the cards the search shows (all of _card_names without one)
        self._selected_names = []   # the cards ticked for a batch action (Ctrl / Shift click), in the order ticked
        self._select_anchor = None  # the card a Shift click extends from
        self._expanded = set()   # the unfolded cards, by name (forgotten when the book changes)
        self._bridge = _CharacterBridge(self)
        self._bridge.progress.connect(self._on_progress)
        self._bridge.finished.connect(self._on_finished)
        self._bridge.loaded.connect(self._on_loaded)
        self._bridge.glossary_read.connect(self._on_glossary_read)
        self._bridge.style_picture.connect(self._on_style_picture)
        self._background = bool(defer_load)
        self._load_pending = False
        self._loading = False     # the book is being read on a thread
        self._load_number = 0     # what an older load still brings is ignored
        self._glossary_polling = False
        self._glossary_path, self._glossary_signature = None, None
        self._cards_todo = deque()   # the cards still to make or refresh, by name
        self._card_order, self._card_notes = {}, {}
        self._cards_timer = QTimer(self)
        self._cards_timer.setSingleShot(True)
        self._cards_timer.timeout.connect(self._continue_cards)
        # the folded cards' pictures are read on threads in card order; the cards waiting for each
        self._thumb_waiters = {}
        _picture_loader().ready.connect(self._on_thumb)
        self._running = None
        # the cards' pictures: the viewer, the sheet actions and the art undo / redo (shared with the gallery)
        self.pictures = BookPictures(owner, lambda: self.output_dir, self)
        self._viewers = []
        _EDITORS.add(self)
        # a translation / glossary / QA job or a Progress Manager run starting or ending: the Generate buttons
        self._others_ran = self._others_running()   # another job worked when this page last looked (_sync_idle)
        run_bridge(owner).state_changed.connect(self._sync_idle)
        config = _config(owner)
        # the entry-types row and the minimum-length slider are the Emergency Glossary Compliance widgets, with
        # this feature's own keys; the row keeps its state in these two variables
        self._row_host = SimpleNamespace(
            config=config, _create_styled_checkbox=lambda text: _create_styled_checkbox(owner, text))
        self.interactive_images_reference_mode_var = config.get('interactive_images_reference_mode', 'characters')
        self.interactive_images_reference_custom_types_var = config.get('interactive_images_reference_custom_types', [])
        layout = QVBoxLayout(self)

        book_row = QHBoxLayout()
        book_row.addWidget(QLabel("Book:"))
        self.book_combo = _house_combo(QComboBox())
        self.book_combo.setMinimumWidth(280)
        book_row.addWidget(self.book_combo, 1)
        browse = _button("📁 Output folder…", 'default', "Pick a book's output folder")
        browse.clicked.connect(self._browse)
        book_row.addWidget(browse)
        layout.addLayout(book_row)
        note = QLabel("Each character gets a profile (an appearance paragraph the text model writes from the translated "
                      "chapters) and a reference picture the image model draws from it. Chapter pictures send these "
                      "references, the glossary line and the profile. Pictures are kept in Interactive_Images/references/ "
                      "of the book.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 9pt;")
        layout.addWidget(note)
        self.glossary_label = QLabel("")
        self.glossary_label.setWordWrap(True)
        self.glossary_label.setStyleSheet("color: gray; font-size: 9pt;")
        self.glossary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.glossary_label)

        # ---- two columns: the settings and the art style on the left (scrolled), the cards on the right --------
        # (owner 2026-12-18: "move the settings and reference image to the left, and the profiles to the right")
        settings_host = QWidget()
        settings_layout = QVBoxLayout(settings_host)
        settings_layout.setContentsMargins(0, 0, 6, 0)
        cards_column = QWidget()
        cards_column_layout = QVBoxLayout(cards_column)
        cards_column_layout.setContentsMargins(6, 0, 0, 0)

        # ---- which characters ------------------------------------------------------------------
        filter_box = QGroupBox("Which characters")
        filter_layout = QVBoxLayout(filter_box)
        types_row = QHBoxLayout()
        types_row.addWidget(QLabel("Entry types:"))
        row = glossary_entry_types_row(
            self._row_host, lambda: self.window(), 'interactive_images_reference_mode',
            'interactive_images_reference_custom_types', state=self, types=lambda: core.entry_types_of(self._entries),
            style_combo=_house_combo, margin=0, title="Custom Character Types",
            prompt="Select which glossary entry types get a profile and reference art:")
        self.types_row = row
        types_row.addWidget(row, 1)
        filter_layout.addLayout(types_row)
        min_value = core.coerce_setting('interactive_images_reference_min_chars',
                                        config.get('interactive_images_reference_min_chars', 3))
        self.min_chars = min_value
        self.min_row, self.min_slider = glossary_min_chars_slider_row(
            "Minimum letters in the name:", min_value, 'interactive_images_reference_min_chars',
            self._on_min_chars, unit="letters", margin=0)
        filter_layout.addWidget(self.min_row)
        # the glossary characters picked by hand (this book's references.json); none picked: Max characters chooses
        pick_row = QHBoxLayout()
        self.pick_btn = _button("☑ Pick characters…", 'primary',
                                "Tick exactly which of the glossary characters above get a profile and a reference "
                                "picture (this book only). While some are picked, Max characters is not used.")
        self.pick_btn.clicked.connect(self.pick_characters)
        pick_row.addWidget(self.pick_btn)
        self.pick_label = QLabel("")
        self.pick_label.setWordWrap(True)
        self.pick_label.setStyleSheet("color: gray; font-size: 9pt;")
        self.unpick_btn = _button("↺ Use Max characters again", 'default',
                                  "Forget the pick: the first Max characters of the glossary characters get a profile "
                                  "and a picture again. Profiles and pictures already made stay.")
        self.unpick_btn.clicked.connect(self.clear_pick)
        pick_row.addWidget(self.unpick_btn)
        pick_row.addStretch(1)
        filter_layout.addLayout(pick_row)
        filter_layout.addWidget(self.pick_label)   # its own line: the narrow column wraps it
        # the four numbers: a two-column grid (label, box), one per line
        limits = QGridLayout()
        limits.setHorizontalSpacing(8)
        limits.setColumnStretch(2, 1)
        limits.addWidget(QLabel("Max characters:"), 0, 0)
        self.max_chars_spin = QSpinBox()   # native: no stylesheet rule reaches it
        self.max_chars_spin.setRange(0, core.MAX_REFERENCE_CHARACTERS)
        self.max_chars_spin.setValue(core.coerce_setting('interactive_images_reference_max_characters',
                                                         config.get('interactive_images_reference_max_characters', 12)))
        self.max_chars_spin.setFixedWidth(96)
        self.max_chars_spin.wheelEvent = lambda event: event.ignore()
        self.max_chars_spin.setToolTip("At most this many characters (in glossary order) get a profile and a picture; "
                                       "each costs one text and one image request. 0 = no cap.")
        limits.addWidget(self.max_chars_spin, 0, 1)
        limits.addWidget(QLabel("Profile passages:"), 1, 0)
        self.passages_spin = QSpinBox()
        self.passages_spin.setRange(1, core.MAX_PROFILE_PASSAGES)
        self.passages_spin.setValue(core.coerce_setting('interactive_images_profile_max_passages',
                                                        config.get('interactive_images_profile_max_passages', 12)))
        self.passages_spin.setFixedWidth(96)
        self.passages_spin.wheelEvent = lambda event: event.ignore()
        self.passages_spin.setToolTip("How many paragraphs that mention a character (reading the translated chapters "
                                      "in order) go into its profile request as {passages}.")
        limits.addWidget(self.passages_spin, 1, 1)
        limits.addWidget(QLabel("Reference sheets per character:"), 2, 0)
        self.sheets_spin = QSpinBox()
        self.sheets_spin.setRange(1, core.MAX_REFERENCE_SHEETS)
        self.sheets_spin.setValue(core.coerce_setting('interactive_images_reference_sheets',
                                                      config.get('interactive_images_reference_sheets', 4)))
        self.sheets_spin.setFixedWidth(96)
        self.sheets_spin.wheelEvent = lambda event: event.ignore()
        self.sheets_spin.setToolTip("At most this many reference sheets per character: one per outfit and accessory "
                                    "variant of its profile, the first from the art style, the others from it. "
                                    "1 = one sheet.")
        limits.addWidget(self.sheets_spin, 2, 1)
        self.sheets_spin.valueChanged.connect(self._sheets_cap_changed)
        limits.addWidget(QLabel("Sheets sent per character:"), 3, 0)
        self.sheets_sent_spin = QSpinBox()
        self.sheets_sent_spin.setRange(1, core.MAX_REFERENCE_SHEETS)
        self.sheets_sent_spin.setValue(core.coerce_setting('interactive_images_reference_sheets_sent',
                                                           config.get('interactive_images_reference_sheets_sent', 2)))
        self.sheets_sent_spin.setFixedWidth(96)
        self.sheets_sent_spin.wheelEvent = lambda event: event.ignore()
        self.sheets_sent_spin.setToolTip("A chapter picture attaches at most this many of a character's sheets, in "
                                         "their order, within the image model's reference limit.")
        limits.addWidget(self.sheets_sent_spin, 3, 1)
        filter_layout.addLayout(limits)
        # the checkboxes: one per line
        self.auto_cb = _create_styled_checkbox(owner, "Make missing profiles and pictures when a run starts")
        self.auto_cb.setChecked(bool(config.get('interactive_images_reference_auto', True)))
        self.auto_cb.setToolTip("A run first writes the profile and draws the reference picture of every selected "
                                "character that has none, so that run's pictures already use them. A profile is "
                                "never rewritten; only the missing reference sheets are drawn, and a character with "
                                "pictures of your own gets none.")
        filter_layout.addWidget(self.auto_cb)
        self.skip_cb = _create_styled_checkbox(owner, "Skip chapters with no glossary")
        self.skip_cb.setChecked(bool(config.get('interactive_images_skip_without_glossary', True)))
        self.skip_cb.setToolTip(SKIP_TOOLTIP)
        # the same key as the Settings page's checkbox: ticking either writes + saves + refreshes both
        self.skip_cb.toggled.connect(lambda checked: set_skip_without_glossary(owner, checked))
        filter_layout.addWidget(self.skip_cb)
        self.skip_unspecified_cb = _create_styled_checkbox(owner, "No pictures of characters with no appearance")
        self.skip_unspecified_cb.setChecked(bool(config.get('interactive_images_skip_unspecified_art', True)))
        self.skip_unspecified_cb.setToolTip(
            "Generate all missing and a run draw no reference picture of a character whose profile gives no "
            "appearance (every detail but the age is \"unspecified\"). The card's own art button still draws one.")
        filter_layout.addWidget(self.skip_unspecified_cb)
        # Auto Expand Profiles [All]: a chapter picture first makes the profile and first reference sheet of what it
        # shows that has none; the dropdown is the Glossary Compliance entry types one (Characters / All / Custom)
        expand_row = QHBoxLayout()
        self.auto_expand_cb = _create_styled_checkbox(owner, "Auto Expand Profiles")
        self.auto_expand_cb.setChecked(bool(config.get('interactive_images_auto_expand', True)))
        self.auto_expand_cb.setToolTip(AUTO_EXPAND_TOOLTIP)
        expand_row.addWidget(self.auto_expand_cb)
        self.interactive_images_auto_expand_mode_var = core.coerce_setting(
            'interactive_images_auto_expand_mode', config.get('interactive_images_auto_expand_mode', 'characters'))
        self.interactive_images_auto_expand_custom_types_var = core.coerce_setting(
            'interactive_images_auto_expand_custom_types', config.get('interactive_images_auto_expand_custom_types', []))
        self.auto_expand_types_row = glossary_entry_types_row(
            self._row_host, lambda: self.window(), 'interactive_images_auto_expand_mode',
            'interactive_images_auto_expand_custom_types', state=self,
            types=lambda: core.entry_types_of(self._entries), style_combo=_house_combo, margin=0,
            title="Custom Auto Expand Profiles Types",
            prompt="Select which glossary entry types get a profile and reference art when a picture needs them:")
        self.auto_expand_types_row.setToolTip(AUTO_EXPAND_TOOLTIP)
        expand_row.addWidget(self.auto_expand_types_row, 1)
        self.auto_expand_cb.toggled.connect(self.auto_expand_types_row.setEnabled)
        self.auto_expand_types_row.setEnabled(self.auto_expand_cb.isChecked())
        filter_layout.addLayout(expand_row)
        settings_layout.addWidget(filter_box)

        # ---- actions ---------------------------------------------------------------------------
        actions = QHBoxLayout()
        # the label runs profiles + art (the step a run starts with); the ▾ offers the review flow: profiles only,
        # read and edit them on the cards, then art from the profiles
        self.generate_split = ReferenceSplitButton(
            "✨ Generate all missing", 'success',
            "Write the missing profiles and draw the missing reference pictures of the characters below (the same "
            "step a run starts with). The ▾ offers profiles only, to review them before any picture is drawn.",
            default='both')
        self.generate_all_btn = self.generate_split.main
        self.redraw_btn = _button("🎨 Redraw the others to match my art", 'accent', REDRAW_TOOLTIP_IDLE)
        self.generate_split.triggered.connect(self.generate_missing)
        # while any generation of this page runs, its label is ⏹ Stop generating
        self.generate_split.stop_clicked.connect(self.request_stop)
        self.redraw_btn.clicked.connect(self.redraw_others)
        actions.addWidget(self.generate_split)
        actions.addWidget(self.redraw_btn)
        self.status = QLabel("")
        self.status.setStyleSheet("color: #5a9fd4; font-size: 9pt;")
        # wraps: a long "Done: …" line must not widen the cards column (and the window) past its size
        self.status.setWordWrap(True)
        actions.addWidget(self.status, 1)
        cards_column_layout.addLayout(actions)
        # the character search (a line of its own: beside the buttons it did not fit a narrow window)
        search_row = QHBoxLayout()
        self.search_edit = _line(placeholder=core.CHARACTER_SEARCH_HINT)
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip("Show only the characters with these words in their name or original name (Ctrl+F; "
                                    "Esc clears it)")
        self.search_edit.setMinimumWidth(150)
        self.search_edit.setMaximumWidth(420)
        self.search_count = QLabel("")
        self.search_count.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        self.search_count.hide()
        self.add_char_btn = _button(core.ADD_CHARACTER_LABEL, 'success', core.ADD_CHARACTER_TIP)
        self.add_char_btn.clicked.connect(self._add_character)
        search_row.addWidget(self.search_edit, 1)
        search_row.addWidget(self.search_count)
        search_row.addWidget(self.add_char_btn)
        search_row.addStretch(0)
        cards_column_layout.addLayout(search_row)
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(SEARCH_DELAY_MS)
        self._search_timer.timeout.connect(self._apply_search)
        find = QShortcut(QKeySequence(Qt.CTRL | Qt.Key_F), self)   # the window's, while this page shows
        find.activated.connect(self._focus_search)
        self._search_esc = QShortcut(QKeySequence(Qt.Key_Escape), self.search_edit)
        self._search_esc.setContext(Qt.WidgetShortcut)
        self._search_esc.setEnabled(False)   # nothing typed: Esc closes the window as everywhere
        self._search_esc.activated.connect(self.clear_search)
        self.search_edit.textChanged.connect(self._search_typed)
        # the batch selection: a card's box (or Ctrl click) ticks it, Shift click ticks a range; these buttons, and
        # Generate profile / Generate art on a ticked card, work on every ticked card in one job
        self.selection_bar = FlowRow(horizontal_spacing=8, vertical_spacing=4)
        self.select_all_btn = _button("Select all", 'default', "Select every character the list shows", compact=True)
        self.select_all_btn.clicked.connect(self.select_all)
        self.select_none_btn = _button("Select none", 'default', "Untick every selected card", compact=True)
        self.select_none_btn.clicked.connect(self.clear_selection)
        self.selection_label = QLabel("0 selected")
        self.selection_label.setStyleSheet("color: #5a9fd4; font-size: 9pt;")
        self.regenerate_profiles_btn = _button("", 'accent', "Write the profile of every selected character again",
                                               compact=True)
        self.regenerate_art_btn = _button("", 'accent', "Draw the reference art of every selected character again (the "
                                          "art they have stays available as a version)", compact=True)
        self.regenerate_both_btn = _button("", 'accent', "Write the profiles, then draw the art from them",
                                           compact=True)
        self._selection_buttons = (
            (self.regenerate_profiles_btn, "Regenerate profiles", ('profile',)),
            (self.regenerate_art_btn, "Regenerate art", ('art',)),
            (self.regenerate_both_btn, "Regenerate both", ('profile', 'art')))
        for button, _text, steps in self._selection_buttons:
            button.clicked.connect(lambda _c=False, s=steps: self.regenerate_selected(s))
        for widget in (self.select_all_btn, self.select_none_btn, self.selection_label,
                       *(button for button, _text, _steps in self._selection_buttons)):
            self.selection_bar.flow.addWidget(widget)
        cards_column_layout.addWidget(self.selection_bar)

        # ---- the cards -------------------------------------------------------------------------
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea { border: 1px solid #3a4555; background-color: #1e1e1e; }")
        self.cards_host = QWidget()
        self.cards_host.setObjectName('characters_host')
        self.cards_host.setStyleSheet(_CARDS_HOST_STYLE)
        self.cards_layout = QVBoxLayout(self.cards_host)
        self.cards_layout.setContentsMargins(8, 8, 8, 8)
        self.cards_layout.setSpacing(8)
        self.empty_label = QLabel("")
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet("color: #9aa0a6; background: transparent;")
        self.clear_search_btn = _button(core.CLEAR_SEARCH_LABEL, 'default', "Show every character", compact=True)
        self.clear_search_btn.clicked.connect(self.clear_search)
        self.clear_search_btn.hide()
        self.scroll.setWidget(self.cards_host)
        cards_column_layout.addWidget(self.scroll, 1)
        self.loading_view = HalgakosLoadingWidget("Loading characters…")
        self.loading_view.hide()
        cards_column_layout.addWidget(self.loading_view, 1)

        # ---- art style: the Art style reference picture (every book) and the book's own art-style images ---------
        style_box = QGroupBox("Art style")
        style_layout = QVBoxLayout(style_box)
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Art style reference:"))
        self.style_ref_combo = _house_combo(QComboBox())
        self._expanded_gallery = None   # the open Expanded references window
        self._fill_style_choices()
        self.style_ref_combo.setMinimumWidth(160)   # the narrow column: it shares the line with its label
        self.style_ref_combo.setToolTip(core.STYLE_REFERENCE_HINT)
        self.style_ref_path = str(config.get('interactive_images_style_reference_path', '') or '')
        self.style_ref_crops = dict(config.get('interactive_images_style_reference_crops', {}) or {})
        self.style_ref_combo.setCurrentIndex(max(0, self.style_ref_combo.findData(core.coerce_style_reference(
            config.get('interactive_images_style_reference', 'halgakos_human')))))
        preset_row.addWidget(self.style_ref_combo, 1)
        self.style_ref_pick = _button("📁 Choose image…", 'default', "Pick your own art style picture (PNG, JPEG or WebP)")
        self.style_ref_pick.clicked.connect(self._pick_style_reference)
        preset_row.addWidget(self.style_ref_pick)
        preset_row.addStretch(1)
        style_layout.addLayout(preset_row)
        # the picture and its explanation on the line below (the column is narrow)
        preset_row = QHBoxLayout()
        self.style_ref_thumb = QLabel()
        self.style_ref_thumb.setFixedSize(*STYLE_REFERENCE_THUMB)
        self.style_ref_thumb.setAlignment(Qt.AlignCenter)
        self.style_ref_thumb.setStyleSheet("background-color: #2a2d33; border: 1px solid #3a4555; border-radius: 3px; "
                                           "color: #6b7280; font-size: 9pt;")
        # a click opens the picture at full size, like a character card's pictures
        self._style_ref_shown = None    # what the thumbnail shows and a run sends (the cropped copy when it is cropped)
        self._style_ref_source = None   # the picture itself
        self._style_ref_number = 0
        self.style_ref_thumb.mouseReleaseEvent = self._open_style_reference
        thumb_column = QVBoxLayout()
        thumb_column.setSpacing(4)
        thumb_column.addWidget(self.style_ref_thumb)
        self.style_ref_crop = _button("✂ Crop…", 'default', "Send only a part of this picture as the art style (the "
                                                             "picture file itself is never changed)")
        self.style_ref_crop.clicked.connect(lambda: self.crop_style_reference())
        thumb_column.addWidget(self.style_ref_crop, 0, Qt.AlignLeft)
        thumb_column.addStretch(1)
        preset_row.addLayout(thumb_column)
        preset_hint = QLabel(core.STYLE_REFERENCE_HINT)
        preset_hint.setWordWrap(True)
        preset_hint.setStyleSheet("color: gray; font-size: 9pt;")
        preset_row.addWidget(preset_hint, 1)
        style_layout.addLayout(preset_row)
        draw_row = FlowRow(horizontal_spacing=8, vertical_spacing=4)
        self.sheet_btn = _button(core.CREATE_SHEET_LABEL, 'accent', core.CREATE_SHEET_TIP)
        self.sheet_stop = RunStopButton(self.sheet_btn, 'accent', "⏹ Stop creating")
        self.sheet_btn.clicked.connect(lambda: self._style_job_clicked(self.sheet_stop, self.create_reference_sheet))
        draw_row.flow.addWidget(self.sheet_btn)
        self.expand_btn = _button(core.EXPAND_STYLE_LABEL, 'accent', core.EXPAND_STYLE_TIP)
        self.expand_stop = RunStopButton(self.expand_btn, 'accent', "⏹ Stop expanding")
        self.expand_btn.clicked.connect(lambda: self._style_job_clicked(self.expand_stop, self.expand_style_reference))
        draw_row.flow.addWidget(self.expand_btn)
        style_layout.addWidget(draw_row)
        self.expand_note = QLabel("")
        self.expand_note.setWordWrap(True)
        self.expand_note.setStyleSheet("color: #5a9fd4; font-size: 9pt;")
        self.expand_note.hide()
        self.expand_note.linkActivated.connect(lambda _href: self.open_expanded_gallery(toggle=False))
        # the gallery: while Expanded reference is chosen, the button beside the dropdown opens it
        expanded_row = QHBoxLayout()
        self.expanded_count = QLabel("")
        self.expanded_count.setStyleSheet("color: gray; font-size: 9pt;")
        self.expanded_btn = _button(core.EXPANDED_GALLERY_LABEL, 'default', core.EXPANDED_GALLERY_HINT)
        self.expanded_btn.clicked.connect(self.open_expanded_gallery)
        expanded_row.addWidget(self.expanded_btn)
        expanded_row.addWidget(self.expanded_count, 1)
        style_layout.addLayout(expanded_row)
        style_layout.addWidget(self.expand_note)
        # the last expansion's outcome says nothing about another picture or another book
        self.style_ref_combo.currentIndexChanged.connect(self._clear_expand_note)
        self.book_combo.currentIndexChanged.connect(self._clear_expand_note)
        style_layout.addWidget(QLabel("This book's art-style images:"))
        style_row = QHBoxLayout()
        self.style_list = QListWidget()
        self.style_list.setMaximumHeight(64)
        self.style_list.setFlow(QListWidget.LeftToRight)
        style_row.addWidget(self.style_list, 1)
        add_style = _button("Add…", 'default', "Add art-style reference images (they fill the slots the characters leave)")
        add_style.clicked.connect(self._add_style)
        remove_style = _button("Remove")
        remove_style.clicked.connect(self._remove_style)
        style_row.addWidget(add_style)
        style_row.addWidget(remove_style)
        style_layout.addLayout(style_row)
        settings_layout.addWidget(style_box)
        settings_layout.addStretch(1)
        # the left column scrolls by itself (no frame, the window's background); the cards fill the right one
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QFrame.NoFrame)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.settings_scroll.setWidget(settings_host)
        # never narrower than its rows (no sideways scrolling: a wider row would be cut off)
        self.settings_scroll.setMinimumWidth(max(
            SETTINGS_COLUMN_MIN,
            settings_host.minimumSizeHint().width() + self.settings_scroll.verticalScrollBar().sizeHint().width()))
        self.settings_scroll.viewport().setAutoFillBackground(False)
        settings_host.setAutoFillBackground(False)
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.settings_scroll)
        self.splitter.addWidget(cards_column)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes(_remembered_splitter_sizes(config))
        self.splitter.splitterMoved.connect(lambda *_a: self._remember_splitter())
        layout.addWidget(self.splitter, 1)
        self.style_ref_combo.currentIndexChanged.connect(lambda _i: self._sync_style_reference())
        # "Your own image" picked by hand with no file yet: ask for the file right away
        self.style_ref_combo.activated.connect(lambda _i: self._style_reference_activated())
        self._sync_style_reference()

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(150)
        self._render_timer.timeout.connect(self._render)
        mode_combo = row.findChild(QComboBox)
        configure = row.findChild(QPushButton)
        if mode_combo is not None:
            mode_combo.currentIndexChanged.connect(lambda _i: self._filter_changed())
        if configure is not None:
            configure.clicked.connect(lambda _c=False: self._filter_changed())
        self.max_chars_spin.valueChanged.connect(lambda _v: self._filter_changed())

        extra = [(os.path.basename(output_dir), output_dir)] if output_dir else []
        for label, folder in _book_output_dirs(owner, extra):
            self.book_combo.addItem(label, folder)
            self.book_combo.setItemData(self.book_combo.count() - 1, folder, Qt.ToolTipRole)
        self.book_combo.currentIndexChanged.connect(lambda _i: self._load(self.book_combo.currentData()))
        if defer_load:
            # the Settings window opens at once; the cards (glossary lookup, profiles, art) load right after it shows
            # (owner 2026-12-06: "when clicking settings ... there is a slight input delay")
            self.output_dir = self.book_combo.currentData() or None
            self._load_pending = True
            self._sync_loading()
            QTimer.singleShot(0, self._start_pending_load)
        else:
            self._load(self.book_combo.currentData())
        # the characters follow the glossary translation uses (it changes with Load Glossary / the mode / a new run)
        self._glossary_timer = QTimer(self)
        self._glossary_timer.setInterval(2000)
        self._glossary_timer.timeout.connect(self._poll_glossary)
        self._glossary_timer.start()

    # ---- the filter ---------------------------------------------------------------------------------
    def scope_config(self):
        """The Characters settings as this menu shows them now, as config keys."""
        config = _config(self.owner)   # the expanded references are saved at each change: this page has no copy
        old_expanded = str(config.get('interactive_images_style_reference_expanded_path', '') or '')
        return {
            'interactive_images_reference_mode': str(self.interactive_images_reference_mode_var).lower(),
            'interactive_images_reference_custom_types': list(self.interactive_images_reference_custom_types_var),
            'interactive_images_reference_min_chars': int(self.min_chars),
            'interactive_images_reference_max_characters': int(self.max_chars_spin.value()),
            'interactive_images_profile_max_passages': int(self.passages_spin.value()),
            'interactive_images_reference_sheets': int(self.sheets_spin.value()),
            'interactive_images_reference_sheets_sent': int(self.sheets_sent_spin.value()),
            'interactive_images_reference_auto': bool(self.auto_cb.isChecked()),
            'interactive_images_skip_unspecified_art': bool(self.skip_unspecified_cb.isChecked()),
            'interactive_images_auto_expand': bool(self.auto_expand_cb.isChecked()),
            'interactive_images_auto_expand_mode': str(self.interactive_images_auto_expand_mode_var).lower(),
            'interactive_images_auto_expand_custom_types': list(self.interactive_images_auto_expand_custom_types_var),
            'interactive_images_style_reference': self.style_reference_value(),
            'interactive_images_style_reference_path': self.style_ref_path,
            'interactive_images_style_reference_expanded': core.coerce_expanded_references(
                config.get('interactive_images_style_reference_expanded', []), old_expanded),
            'interactive_images_style_reference_expanded_path': old_expanded,
            'interactive_images_style_reference_crops': dict(self.style_ref_crops),
        }

    # ---- the Art style reference ---------------------------------------------------------------------
    def style_reference_value(self):
        return core.coerce_style_reference(self.style_ref_combo.currentData())

    def _fill_style_choices(self):
        """The dropdown's rows; Expanded reference is there while the gallery has a picture (the shown choice stays)."""
        rows, combo = core.style_reference_options(_config(self.owner)), self.style_ref_combo
        for value, label in rows:
            if combo.findData(value) < 0:
                combo.addItem(label, value)
        index = combo.findData(core.STYLE_REFERENCE_EXPANDED)
        if index >= 0 and core.STYLE_REFERENCE_EXPANDED not in dict(rows):   # its last picture was removed
            if combo.currentIndex() == index:
                combo.setCurrentIndex(combo.findData(core.STYLE_REFERENCE_DEFAULT))
            combo.removeItem(index)

    def _style_job(self):
        """The kind of the art style job that runs ('expand' / 'sheet'), else ''."""
        kind = (self._running or {}).get('kind')
        return kind if kind in STYLE_JOBS else ''

    def _sync_expand(self):
        """📋 Create Reference sheet and ✨ Expand Art style reference: ready with a book and no job (Expand also needs
        a usable picture); the one that draws is its Stop."""
        run, drawing = self._running, self._style_job()
        ready = bool(self.output_dir and not self.loading() and not run and not self._others_running())
        for kind, stop, can in (('sheet', self.sheet_stop, ready),
                                ('expand', self.expand_stop, ready and bool(self._style_ref_source))):
            stop.set_running(kind == drawing, stopping=bool(kind == drawing and run.get('stopping')))
            if kind != drawing:
                stop.button.setEnabled(can)

    def _expand_note(self, text):
        self.expand_note.setText(text)
        self.expand_note.setVisible(bool(text))

    def _clear_expand_note(self, *_args):
        if not self._style_job():
            self._expand_note("")

    def _style_job_clicked(self, stop, start):
        if stop.running:
            self.request_stop()
        else:
            start()

    def expand_style_reference(self):
        """Ask, then draw a picture with over 8 new characters in the style of the picture shown here
        (``interactive_images_runner.expand_style_reference``); it joins the expanded references, which become the
        art style (:func:`_style_expanded`)."""
        refused = self._refusal()
        if refused or not self._style_ref_source:
            self._expand_note(refused)
            return False
        count = _ask_count(self, core.EXPAND_STYLE_TITLE, core.EXPAND_STYLE_QUESTION, core.EXPAND_STYLE_COUNT_LABEL,
                           core.EXPAND_STYLE_MAX)
        if not count:
            return False
        from interactive_images_runner import expand_style_reference

        # Your own image not saved yet: stored too, so it can be picked again
        own = self.style_ref_path if self.style_reference_value() == core.STYLE_REFERENCE_CUSTOM else ''
        drawn = run_bridge(self.owner).style_expanded

        def draw(config, output_dir, **kwargs):   # each picture joins the gallery as soon as it is there
            return expand_style_reference(config, output_dir, count=count, on_path=lambda path: drawn.emit(path, own),
                                          **kwargs)
        return self._draw_style_picture('expand', core.expand_style_working(count), draw)

    def create_reference_sheet(self):
        """Pick a picture and ask, then draw a reference sheet of the character in it
        (``interactive_images_runner.create_reference_sheet``); it joins the expanded references
        (:func:`_sheet_created`)."""
        refused = self._refusal()
        if refused:
            self._expand_note(refused)
            return False
        picture = self._pick_image("Select a picture of the character", core.CREATE_SHEET_TITLE)
        if not picture or not _ask(self, core.CREATE_SHEET_TITLE, core.create_reference_sheet_question(picture)):
            return False
        from interactive_images_runner import create_reference_sheet

        def draw(config, output_dir, **kwargs):
            return create_reference_sheet(config, output_dir, picture, **kwargs)
        return self._draw_style_picture('sheet', core.CREATE_SHEET_DRAWING, draw,
                                        run_bridge(self.owner).sheet_created.emit)

    def _draw_style_picture(self, kind, drawing, draw, drawn=None):
        """Run ``draw`` (a runner function that makes pictures) as this page's job; ``drawn(path)`` tells the app,
        not this page, about the one picture: its window may be closed by then."""
        factory = self.client_factory

        def prepare(config, output_dir, stop, log, batch):
            def work():
                result = draw(config, output_dir, stop_event=stop, log=log, client_factory=factory, batch=batch)
                if result.ok and drawn is not None:
                    drawn(result.path)
                return result
            return work
        if not self._launch(prepare, kind):
            self._expand_note(self._refusal())
            return False
        self._expand_note(drawing)
        return True

    def expanded_references_changed(self, select=False):
        """The gallery's list changed (and is saved): the dropdown (``select``: on Expanded reference), its picture and
        the open gallery show it."""
        combo = self.style_ref_combo
        self._fill_style_choices()
        index = combo.findData(core.STYLE_REFERENCE_EXPANDED) if select else combo.currentIndex()
        if combo.currentIndex() != index:
            combo.setCurrentIndex(index)   # shows its picture
        else:
            self._sync_style_reference()
        if self._expanded_gallery is not None:
            self._expanded_gallery.refresh()

    def open_expanded_gallery(self, _checked=False, toggle=True):
        """🖼 Expanded references…: the gallery (:class:`ExpandedReferencesDialog`); a second click closes it (``toggle``
        False: the open one comes to the front)."""
        if not toggle and self._expanded_gallery is not None and self._expanded_gallery.isVisible():
            self._expanded_gallery.raise_()
            self._expanded_gallery.activateWindow()
            return self._expanded_gallery
        return toggle_window(self, '_expanded_gallery', lambda: ExpandedReferencesDialog(self, self.window()))

    def _sync_style_reference(self):
        """The thumbnail of the chosen picture and the Choose button (Your own image: a file; Book's own image:
        one of the book's pictures)."""
        if not hasattr(self, 'style_ref_combo'):
            return
        value = self.style_reference_value()
        custom = value == core.STYLE_REFERENCE_CUSTOM
        book = value == core.STYLE_REFERENCE_BOOK
        generated = value == core.STYLE_REFERENCE_GENERATED
        expanded = value == core.STYLE_REFERENCE_EXPANDED
        listed = core.expanded_references(_config(self.owner))
        self.expanded_count.setText(core.expanded_references_count(_config(self.owner)))
        self.expanded_count.setVisible(bool(listed))
        self.expanded_btn.setVisible(bool(listed) and not expanded)
        self.style_ref_pick.setText(core.EXPANDED_GALLERY_LABEL if expanded else
                                    "🖼 Choose picture…" if book or generated else "📁 Choose image…")
        self.style_ref_pick.setToolTip(
            core.EXPANDED_GALLERY_HINT if expanded else
            "Pick which of the book's own pictures is the art style (the first one, usually the cover, until you "
            "pick)" if book else
            "Pick which of the pictures Interactive Images made for this book is the art style (the first one "
            "until you pick)" if generated else "Pick your own art style picture (PNG, JPEG or WebP)")
        if custom or expanded:
            self.style_ref_pick.show()
        elif not (book or generated):
            self.style_ref_pick.hide()
        self.style_ref_thumb.setVisible(value != core.STYLE_REFERENCE_NONE)
        self.style_ref_crop.setVisible(value != core.STYLE_REFERENCE_NONE)
        if self.loading() and (book or generated):
            return   # the book's own pictures: shown once it is read
        self._style_ref_number += 1
        number, bridge = self._style_ref_number, self._bridge
        look = self._style_picture(value)
        self.style_ref_crop.setEnabled(False)   # until this choice's picture is there (_on_style_picture)
        self._style_ref_source = None
        self._sync_expand()
        if not self._background or not (custom or book or generated or expanded or self.style_ref_crops):
            self._on_style_picture(number, look())
            return

        def work():   # the book's pictures (its EPUB), a cropped copy, a big photo: off the GUI thread
            try:
                found = look()
            except Exception:
                found = (value, None, None, None, None)
            try:
                bridge.style_picture.emit(number, found)
            except RuntimeError:   # the window is gone
                pass
        threading.Thread(target=work, name='interactive-images-style', daemon=True).start()

    def _style_picture(self, value):
        """A callable (any thread may call it) that gives the picture of choice ``value``: ``(value, the picture, the
        file to show and send (its cropped copy), its small QImage, whether there are others to choose)``."""
        output_dir, refs, own, crops = self.output_dir, self.refs, self.style_ref_path, self.style_ref_crops
        listed = dict(_config(self.owner)) if value == core.STYLE_REFERENCE_EXPANDED else {}
        ratio = _screen_ratio()

        def look():
            others = (len(self.book_images()) > 1 if value == core.STYLE_REFERENCE_BOOK else
                      bool(self.generated_images()) if value == core.STYLE_REFERENCE_GENERATED else None)
            # the expanded references: the newest one in rotation (they take turns)
            path = core.style_reference_choice_path(value, own, output_dir, refs,
                                                    core.newest_expanded_reference(listed))
            if not (path and os.path.isfile(path)):
                return value, path, None, None, others
            shown = core.cropped_style_reference(path, core.style_reference_crop(crops, path))
            return value, path, shown, _scaled_image(shown, STYLE_REFERENCE_THUMB, ratio), others
        return look

    def _on_style_picture(self, number, found):
        if number != self._style_ref_number:   # another choice was made meanwhile
            return
        value, path, shown, image, others = found
        custom, book, generated = (value == choice for choice in (
            core.STYLE_REFERENCE_CUSTOM, core.STYLE_REFERENCE_BOOK, core.STYLE_REFERENCE_GENERATED))
        if others is not None:
            self.style_ref_pick.setVisible(others)
        pixmap = None if image is None else _pixmap_of(image, _screen_ratio())
        self._style_ref_shown = shown if pixmap is not None else None
        self._style_ref_source = path if pixmap is not None else None
        self.style_ref_crop.setEnabled(pixmap is not None)
        self._sync_expand()
        self.style_ref_thumb.setCursor(Qt.PointingHandCursor if pixmap is not None else Qt.ArrowCursor)
        if pixmap is not None:
            self.style_ref_thumb.setPixmap(pixmap)
            self.style_ref_thumb.setToolTip(path + "\nClick to open")
        else:
            self.style_ref_thumb.setPixmap(QPixmap())
            self.style_ref_thumb.setText("No image chosen" if custom and not path else
                                         core.STYLE_REFERENCE_NO_BOOK_IMAGES if book else
                                         core.STYLE_REFERENCE_NO_GENERATED if generated else "Image not found")
            self.style_ref_thumb.setToolTip(path or "")

    def _open_style_reference(self, event=None):
        """Left click on the thumbnail: the picture opens at full size in the picture viewer (the Gallery's)."""
        if event is not None and event.button() != Qt.LeftButton:
            return None
        path = self._style_ref_shown
        if not path or not os.path.isfile(path):
            return None
        label = f"Art style reference: {core.style_reference_label(self.style_reference_value())}"
        image = ipc.viewer_picture(path, label)
        if path != self._style_ref_source:   # the cropped copy has no name of its own
            image = replace(image, file=os.path.splitext(os.path.basename(self._style_ref_source))[0] + "_crop.png")
        return self._show_viewer(image)

    def crop_style_reference(self, path=None, parent=None):
        """✂ Crop…: the part of the chosen picture (``path``: of that one) that is sent as the art style, remembered for
        this picture (the file is never changed). Returns the box, or None when cancelled."""
        path = path or self._style_ref_source
        if not path or not os.path.isfile(path):
            return None
        dialog = CropPictureDialog(path, core.style_reference_crop(self.style_ref_crops, path),
                                   parent or self.window())
        try:
            if dialog.exec() != QDialog.Accepted:
                return None
            box = dialog.box()
        finally:
            dialog.deleteLater()
        self.set_style_reference_crop(path, box)
        return box

    def set_style_reference_crop(self, path, box):
        try:
            self.style_ref_crops = core.with_style_reference_crop(self.style_ref_crops, path, box)
        except OSError as exc:   # the picture was moved while the dialog was open
            self.status.setText(f"The crop could not be saved: {exc}")
            self._sync_style_reference()
            return
        _config(self.owner)[core.STYLE_REFERENCE_CROPS_KEY] = dict(self.style_ref_crops)
        _persist(self.owner)
        self._sync_style_reference()
        if self._expanded_gallery is not None:
            self._expanded_gallery.refresh()

    def _style_reference_activated(self):
        if self.style_reference_value() == core.STYLE_REFERENCE_CUSTOM and not self.style_ref_path:
            self._pick_style_reference()

    def _pick_image(self, title, warning_title):
        """One picture file of yours, or None."""
        path, _f = QFileDialog.getOpenFileName(self, title, "", "Images (*.png *.jpg *.jpeg *.webp)")
        if path and not core.is_reference_image(path):
            QMessageBox.warning(self, warning_title, "Not a PNG, JPEG or WebP image:\n" + path)
            return None
        return path or None

    def _pick_style_reference(self):
        """📁 Choose image…: the file is remembered by its path (saved with the settings). Book's own image: one of
        the book's pictures, remembered in the book's references.json. Expanded reference: its gallery."""
        if self.style_reference_value() == core.STYLE_REFERENCE_EXPANDED:
            return self.open_expanded_gallery()
        if self.style_reference_value() == core.STYLE_REFERENCE_BOOK:
            if not self._need_book():
                return None
            current = core.book_style_image(self.output_dir, self.refs)
            picked = pick_book_images(self, self.book_images(), title="Art style: the book's images", multiple=False,
                                      current=current)
            if not picked:
                return None
            core.set_book_style_image(self.output_dir, self.refs, picked[0])
            self.save()
            self._sync_style_reference()
            return picked[0]
        if self.style_reference_value() == core.STYLE_REFERENCE_GENERATED:
            # the Replace art › From generated images… picker (one picture)
            if not self._need_book():
                return None
            items = self.generated_images()
            picked = pick_book_images(self, [item.path for item in items], labels=[item.caption for item in items],
                                      title=core.STYLE_REFERENCE_GENERATED_TITLE, multiple=False,
                                      current=core.generated_style_image(self.output_dir, self.refs))
            if not picked:
                return None
            core.set_generated_style_image(self.output_dir, self.refs, picked[0])
            self.save()
            self._sync_style_reference()
            return picked[0]
        path = self._pick_image("Select an art style picture", "Art style reference")
        if not path:
            return None
        self.style_ref_path = path
        self._sync_style_reference()
        return path

    def _on_min_chars(self, value):
        changed = getattr(self, 'min_chars', None) != value
        self.min_chars = value
        if changed and hasattr(self, '_render_timer'):
            self._filter_changed()

    def _filter_changed(self):
        self._render_timer.start()

    def _settings(self):
        return core.settings_from_config(dict(self.config_source(), **self.scope_config()))

    def reference_sheets_cap(self):
        """Reference sheets per character as this menu shows it now (the cards' Add additional art counts)."""
        return int(self.sheets_spin.value())

    def _sheets_cap_changed(self, _value=None):
        for card in list(self._cards.values()):
            card.update_more_art()

    # ---- the book -----------------------------------------------------------------------------------
    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select the book's output folder")
        if not folder:
            return
        self.book_combo.addItem(os.path.basename(folder), folder)
        self.book_combo.setCurrentIndex(self.book_combo.count() - 1)

    def loading(self):
        """The book is not read yet (``refs`` is empty then: nothing may be saved, picked or generated)."""
        return self._load_pending or self._loading

    def _start_pending_load(self):
        try:
            if self._load_pending:
                self._load(self.book_combo.currentData())
        except RuntimeError:   # the window closed before the load ran
            pass

    def ensure_loaded(self, cards=True):
        """Finish a background load (and, with ``cards``, every card) now instead of waiting for it."""
        if self.loading():
            background, self._background = self._background, False
            try:
                self._load(self.book_combo.currentData())
            finally:
                self._background = background
        if cards:
            self._work_cards(None)

    def _load(self, folder):
        self._load_pending = self._loading = False
        self._load_number += 1
        self.flush_profiles()   # the profile being typed belongs to the book shown until now
        self.output_dir = folder or None
        background = self._background and bool(folder)
        self.refs = core.load_references(folder) if folder and not background else core.empty_references()
        self._entries, self._glossary_path, self._glossary_signature = [], None, None
        self._cards_todo.clear()
        self._drafts.clear()
        self._expanded.clear()
        for card in self._cards.values():   # another book: new cards, all folded
            card.setParent(None)
            card.deleteLater()
        self._cards = {}
        self._card_names = None
        self._selected_names, self._select_anchor = [], None   # another book: nothing is ticked, no search
        self.search_edit.clear()
        self._search_timer.stop()
        self._search = ''
        self._sync_search()
        if background:
            self._read_book()
            return
        self._sync_loading()
        self._show_book()

    def _show_book(self):
        self._render()
        if self.style_reference_value() in (core.STYLE_REFERENCE_BOOK, core.STYLE_REFERENCE_GENERATED):
            self._sync_style_reference()   # Book's own / Generated image: this book's picture

    def _read_book(self):
        """Read the book's references and glossary on a thread; :meth:`_on_loaded` shows them."""
        self._loading = True
        self._load_number += 1
        number, bridge, output_dir = self._load_number, self._bridge, self.output_dir
        read_glossary = self._glossary_reader()
        self._sync_loading()

        def work():
            try:
                found = core.load_references(output_dir), read_glossary()
            except Exception as exc:
                found = exc
            try:
                bridge.loaded.emit(number, found)
            except RuntimeError:   # the window is gone
                pass
        threading.Thread(target=work, name='interactive-images-load', daemon=True).start()

    def _on_loaded(self, number, found):
        if number != self._load_number or not self._loading:   # another book was picked meanwhile
            return
        self._loading = False
        if isinstance(found, Exception):
            _log(self.owner, f"⚠️ Interactive Images: the characters could not be read: {found}")
            found = core.load_references(self.output_dir), (None, (None, None), [])
        self.refs, (self._glossary_path, self._glossary_signature, self._entries) = found
        self._sync_loading()
        self._show_book()

    def _sync_loading(self):
        """The spinning Halgakos in place of the cards while the book is read, and the buttons that need it."""
        loading = self.loading() and bool(self.output_dir)
        self.loading_view.setVisible(loading)
        self.scroll.setVisible(not loading)
        self._sync_expand()
        self._sync_selection_buttons()
        if loading:
            for button in (self.pick_btn, self.unpick_btn, self.generate_split, self.redraw_btn, self.add_char_btn):
                button.setEnabled(False)
            self.pick_label.setText("")
            self.glossary_label.setText("")

    def reload_refs(self):
        """The book's references.json was changed elsewhere: read it again and show it."""
        if self._load_pending:
            return
        if self._loading:   # what the thread has read may be the old file
            self._read_book()
            return
        self.refs = core.load_references(self.output_dir)
        self._render()

    def _glossary_reader(self):
        """A callable for a thread: ``(path, signature, entries)`` of the glossary of this book, or None when its
        signature is the one given. The settings are read now, on the GUI thread."""
        lookup = core.book_glossary_lookup(self.output_dir, self.owner)
        output_dir, config = self.output_dir, dict(self.config_source())

        def read(known=None):
            path = lookup()
            signature = (path, ipc.glossary_signature(path, config))
            if known is not None and signature == known:
                return None
            entries = core.load_glossary_entries(output_dir, path, config=config) if path else []
            core.character_entries(entries, '-')   # builds the spelling index every card asks
            return path, signature, entries
        return read

    def _on_glossary_read(self, number, found):
        self._glossary_polling = False
        if number != self._load_number or self.loading() or found is None or self._running:
            return
        self._glossary_path, self._glossary_signature, self._entries = found
        self._render()

    def glossary_path(self):
        """The glossary translation uses for this book now (the main window's Load Glossary / auto-load / Glossary
        Mode, resolved like translation does), or None."""
        return core.find_book_glossary(self.output_dir, self.owner) if self.output_dir else None

    def _glossary_state(self):
        path = self.glossary_path()
        return path, (path, ipc.glossary_signature(path, self.config_source()))

    def _poll_glossary(self):
        if not self.isVisible() or not self.output_dir or self._running or self.loading():
            return
        if self._background:
            self._poll_glossary_thread()
            return
        _path, signature = self._glossary_state()
        if signature != self._glossary_signature:
            self._render()

    def _poll_glossary_thread(self):
        if self._glossary_polling:
            return
        self._glossary_polling = True
        number, bridge, known = self._load_number, self._bridge, self._glossary_signature
        read = self._glossary_reader()

        def work():
            try:
                found = read(known)
            except Exception:
                found = None
            try:
                bridge.glossary_read.emit(number, found)
            except RuntimeError:   # the window is gone
                pass
        threading.Thread(target=work, name='interactive-images-glossary', daemon=True).start()

    # ---- the cards ----------------------------------------------------------------------------------
    def _card_rows(self):
        """``[(name, note)]`` in card order: the characters the filter selects (glossary order), then the names
        the book keeps images or a profile for that it does not select."""
        settings = self._settings()
        selected = core.selected_reference_characters(self._entries, settings, self.refs, hand_added=False)
        return core.reference_card_rows(self._entries, settings, self.refs, selected)

    def load_thumb(self, key, name):
        """Read the folded picture ``key`` (:func:`_portrait_key`) of card ``name`` on a picture thread; the card
        shows it when it is read (``_on_thumb``)."""
        self._thumb_waiters.setdefault(key, set()).add(name)
        _picture_loader().want(id(self), [key], add=True)

    def _on_thumb(self, key):
        for name in self._thumb_waiters.pop(key, ()):
            card = self._cards.get(name)
            if card is not None:
                card.show_thumb(key)

    # ---- the batch selection (Ctrl / Shift click on a card's row) ---------------------------------------
    def selected_names(self):
        """The ticked characters the list shows, in its order (built or not; one a filter hides keeps its tick)."""
        if not self._selected_names:
            return []
        return core.selection_in_order(self._card_names or (), self._selected_names)

    def card_clicked(self, name, extend):
        """Ctrl click (``extend`` False): tick or untick ``name``; Shift click: tick the cards from the last ticked
        one to ``name`` (the ones ticked before stay)."""
        order = self._shown_names
        if name not in order:
            return
        selected = list(self._selected_names)
        if extend and self._select_anchor in order:
            have = set(selected)
            selected.extend(other for other in core.range_selection(order, self._select_anchor, name)
                            if other not in have)
        else:
            if name in selected:
                selected.remove(name)
            else:
                selected.append(name)
            self._select_anchor = name
        self._selected_names = selected
        self._sync_selection()

    def select_all(self):
        """Every character the list shows (the search's), also the ones whose card is not made yet."""
        have = set(self._selected_names)
        self._selected_names += [name for name in self._shown_names if name not in have]
        self._sync_selection()

    def clear_selection(self):
        self._selected_names, self._select_anchor = [], None
        self._sync_selection()

    def _sync_selection(self):
        names = set(self.selected_names())
        for name, card in self._cards.items():
            card.set_selected(name in names, len(names))
        self._sync_selection_buttons(names)

    def _sync_selection_buttons(self, ticked=None):
        """The bar above the cards: how many are ticked (the ones the search hides count too), and its buttons (off with
        none ticked or while a job runs)."""
        ticked = set(self.selected_names()) if ticked is None else ticked
        count, shown = len(ticked), set(self._shown_names)
        ready = bool(self.output_dir) and not self.loading()
        idle = ready and not self._running and not self._others_running()
        self.selection_label.setText(core.selection_count_text(count, len(ticked - shown)))
        self.select_all_btn.setEnabled(ready and bool(shown - ticked))
        self.select_none_btn.setEnabled(bool(count))
        for button, text, _steps in self._selection_buttons:
            button.setText(f"{text} ({count})")
            button.setEnabled(idle and bool(count))

    # ---- the character search -------------------------------------------------------------------------
    def _focus_search(self):
        self.search_edit.setFocus(Qt.ShortcutFocusReason)
        self.search_edit.selectAll()

    def _search_typed(self, text):
        self._search_esc.setEnabled(bool(text))
        if text:
            self._search_timer.start()   # (re)started by every key: the cards are filtered once the typing pauses
        else:
            self._apply_search()

    def clear_search(self):
        self.search_edit.clear()
        self._apply_search()

    def _apply_search(self):
        """Show the cards the search field names, from the top of the list. The other cards are only hidden: nothing is
        made again and a profile being typed stays."""
        self._search_timer.stop()
        search = ' '.join(self.search_edit.text().split())
        if search == self._search:
            return
        self._search = search
        self.cards_layout.setEnabled(False)   # one layout at the end
        self._sync_search()
        shown = set(self._shown_names)   # the cards still to make: the ones the search shows first
        self._cards_todo = deque(sorted(self._cards_todo, key=lambda name: name not in shown))
        self._sync_empty_label()
        self._fit_cards(shrink=True)
        self._sync_selection_buttons()
        self.scroll.verticalScrollBar().setValue(0)
        if self._cards_todo and self.isVisible():
            self._cards_timer.start(0)

    def _sync_search(self):
        """Which cards the search shows, and "12 of 235" beside it."""
        names = self._card_names or []
        self._shown_names = core.characters_matching(self._entries, names, self._search)
        shown = set(self._shown_names)
        for name, card in self._cards.items():
            if card.isHidden() == (name in shown):
                card.setVisible(name in shown)
        self.search_count.setText(f"{len(shown)} of {len(names)}")
        self.search_count.setVisible(bool(self._search))

    def go_to_card(self, name):
        """Scroll to the card of ``name`` (made now when it is still to come); a search that hides it is cleared."""
        if name not in (self._card_names or ()):
            return False
        if name not in self._shown_names:
            self.clear_search()
        if name not in self._cards and name in self._cards_todo:
            self._cards_todo.remove(name)
            self._cards_todo.appendleft(name)
            self._work_cards(0)
        self._restore_view((name, self.cards_layout.contentsMargins().top()))
        return True

    def card_expanded(self, name, expanded):
        """A card was folded or unfolded: remembered while the book stays (a card made again opens the same way)."""
        if expanded:
            self._expanded.add(name)
        else:
            self._expanded.discard(name)

    def _render(self):
        anchor = self._view_anchor()   # cards changing height above the view do not move the one you look at
        self._render_cards()
        self._restore_view(anchor)

    def _render_cards(self):
        if self.loading():
            return
        enabled = bool(self.output_dir)
        if not enabled or not self._background or self._glossary_signature is None:
            path, self._glossary_signature = self._glossary_state() if enabled else (None, None)
            self._glossary_path = path
            self._entries = core.load_glossary_entries(self.output_dir, path, config=self.config_source()) if path else []
        path = self._glossary_path   # (in the background mode the load and the 2 s check read it)
        self.glossary_label.setText(core.book_glossary_line(path, self.owner) if enabled else "")
        settings = self._settings()
        self._entry_types = settings.entry_types or None   # what the cards' type (Character / Object) reads
        # profiles saved before the "type" field get theirs
        if self.output_dir and core.migrate_profile_types(self.refs, self._entries, self._entry_types):
            self.save()
        rows = self._card_rows()
        names = [name for name, _note in rows]
        if names != self._card_names:
            bar = self.scroll.verticalScrollBar()
            keep = bar.value() if self._card_names is not None else None   # a new book starts at the top
            if keep is not None:
                # the new cards' layout settles after this event; put the view back where it was then
                QTimer.singleShot(0, lambda b=bar, v=keep: b.setValue(min(v, b.maximum())))
            # the cards of the names that stay are kept (a pick that drops one name rebuilt all 235 of them)
            wanted = set(names)
            for name in [name for name in self._cards if name not in wanted]:
                self._cards[name].flush_profile()
                card = self._cards.pop(name)
                card.setParent(None)
                card.deleteLater()
            self._card_order = {name: place for place, name in enumerate(names)}
            while self.cards_layout.count():   # the cards and the empty label stay; the stretch goes
                widget = self.cards_layout.itemAt(0).widget()
                if widget is not None:
                    # removeWidget deletes the layout's item: a taken item left alive kept the widget's size cache,
                    # so a kept card that unfolded later kept its old height and overlapped the next ones
                    self.cards_layout.removeWidget(widget)
                else:
                    self.cards_layout.takeAt(0)
            for name in names:
                if name in self._cards:
                    self.cards_layout.addWidget(self._cards[name])
            self.cards_layout.addWidget(self.empty_label)
            self.cards_layout.addWidget(self.clear_search_btn, 0, Qt.AlignLeft)
            self.cards_layout.addStretch(1)
            self._card_names = names
        self._sync_search()
        self._card_notes = dict(rows)
        in_view = self._cards_in_view() if self._background else ()
        self._cards_todo = deque(in_view)
        shown = set(self._shown_names)   # a search's cards before the ones it hides
        self._cards_todo.extend(sorted((name for name in names if name not in in_view),
                                       key=lambda name: name not in shown))
        if not self._background:
            self._work_cards(None, settings)
        elif self.isVisible():
            self._work_cards(self.CARD_SLICE_S, settings)
        self._sync_empty_label()
        # while this page generates, the label is its Stop and stays clickable
        generating = bool(self._running) and not self._style_job()
        self.generate_split.setEnabled(generating or (enabled and bool(names) and not self._running
                                                      and not self._others_running()))
        self.add_char_btn.setEnabled(enabled and not self._running)
        self._sync_pick(settings)
        self._sync_selection()   # a card that is gone leaves the selection; a new card starts unticked
        selected = core.selected_reference_characters(self._entries, settings, self.refs)
        self.generate_split.set_note(core.own_art_note(self.refs, selected))
        self._update_redraw()
        self.style_list.clear()
        for rel in self.refs.get('style', []):
            self.style_list.addItem(os.path.basename(rel))

    def _cards_in_view(self):
        """The names of the cards the list shows now."""
        height = self.scroll.viewport().height()
        shown = []
        for name in self._shown_names:
            card = self._cards.get(name)
            if card is not None:
                top = card.mapTo(self.scroll.viewport(), QPoint(0, 0)).y()
                if top >= height:
                    break
                if top + card.height() > 0:
                    shown.append(name)
        return shown

    def _work_cards(self, seconds, settings=None):
        """Make or refresh the waiting cards, for about ``seconds`` (None: all of them); the rest follow on a timer, so
        a book with hundreds of characters never holds the window up."""
        if not self._cards_todo or self.loading():
            return
        until = None if seconds is None else time.perf_counter() + seconds
        settings = settings or self._settings()
        # blocked as _set_busy blocks them: this page's job, or another one (a closed window's job still running)
        busy = bool(self._running) or self._others_running()
        selected, shown = set(self.selected_names()), set(self._shown_names)
        places = sorted(self._card_order[name] for name in self._cards if name in self._card_order)
        # one layout at the end, in the list's new height: laid out in the old one, every card was squeezed and
        # stretched again for each round
        self.cards_layout.setEnabled(False)
        while self._cards_todo:
            name = self._cards_todo.popleft()
            place = self._card_order.get(name)
            if place is None:
                continue
            card = self._cards.get(name)
            if card is None:
                card = self._cards[name] = CharacterCard(self, name, self.cards_host)
                if name in self._expanded:
                    card.set_expanded(True)
                card.set_selected(name in selected, len(selected))
                at = bisect.bisect(places, place)
                places.insert(at, place)
                self.cards_layout.insertWidget(at, card)
            card.refresh(self.refs, core.character_entry_text(self._entries, name, settings),
                         self._card_notes.get(name, ''), self._drafts.get(name), core.entry_gender(self._entries, name))
            card.set_busy(busy)
            card.setVisible(name in shown)   # its height counts below
            if until is not None and time.perf_counter() >= until:
                break
        self._fit_cards()
        if self._cards_todo:
            self._cards_timer.start(0)

    def _fit_cards(self, shrink=False):
        """Lay the cards out in the list's new height (``shrink``: it may get lower, a new search)."""
        width = self.cards_host.width()
        height = self.cards_layout.totalHeightForWidth(width)
        made = sum(1 for name in self._shown_names if name in self._cards)
        missing = len(self._shown_names) - made
        # room for the cards still to come, as tall as the ones that are there: the list keeps its height (and the
        # scroll bar its place) while they are made, and nothing in view is painted again
        room = (height + missing * height // max(1, made) if missing > 0 else 0)
        if not room or shrink or self.cards_host.minimumHeight() < height:
            self.cards_host.setMinimumHeight(room)
        now = self.scroll.viewport().height() if shrink else self.cards_host.height()
        self.cards_host.resize(width, max(now, height, room))
        self.cards_layout.setEnabled(True)
        self.cards_layout.activate()

    def _continue_cards(self):
        if not self._cards_todo or not self.isVisible():   # out of view: showEvent goes on
            return
        anchor = self._view_anchor() if self.scroll.verticalScrollBar().value() else None
        self._work_cards(self.CARD_SLICE_S)
        self._sync_empty_label()
        self._restore_view(anchor)

    def _sync_empty_label(self):
        """The line under the cards: why there are none, or how many are still to come."""
        names, shown = self._card_names or (), self._shown_names
        made = sum(1 for name in shown if name in self._cards)
        missing = len(shown) - made
        unmatched = bool(names) and not shown
        self.clear_search_btn.setVisible(unmatched)
        if unmatched:
            self.empty_label.setText(core.no_character_match_text(self._search))
        elif missing > 0:
            self.empty_label.setText(f"Loading characters… ({made} of {len(shown)})")
        elif not names:
            self.empty_label.setText(
                "No characters to show: pick a book and, with a glossary in use, widen the entry types or lower the "
                "minimum letters." if self.output_dir else "Pick a book (its output folder) to see its characters.")
        self.empty_label.setVisible(missing > 0 or not shown)

    def showEvent(self, event):
        super().showEvent(event)
        if self._cards_todo:
            self._cards_timer.start(0)

    # ---- edits (each one is saved at once) ----------------------------------------------------------
    def _need_book(self):
        if self.output_dir:
            if self.loading():
                self.status.setText("Loading characters…")
                return False
            return True
        QMessageBox.information(self, "Characters", "Pick a book (its output folder) first.")
        return False

    def draft_changed(self, name, text):
        card = self._cards.get(name)
        stored = core.profile_text(self.refs, name)
        if text.strip() == stored:
            self._drafts.pop(name, None)
        else:
            self._drafts[name] = text
        if card is not None:
            if name in self._drafts:
                card.state.setText("profile: unsaved changes")
            else:
                card.state.setText(core.profile_state_text(core.get_profile(self.refs, name)))

    def save_profile(self, name, text, card=None):
        """Keep ``text`` as the profile of ``name``, marked as yours (an empty text removes the profile)."""
        if not self._need_book():
            return
        core.set_profile(self.refs, name, text, 'edited')
        self._drafts.pop(name, None)
        self.save()
        self._render()

    def autosave_profile(self, name, text):
        """A card's profile box after a pause in the typing (or folded / closed): ``text`` is kept as the profile of
        ``name``, marked as yours (an empty text removes the profile); only that card is refreshed, so the box keeps
        its cursor and its undo history. Text equal to the stored profile saves nothing."""
        if not self.output_dir:
            return False
        self._drafts.pop(name, None)
        if str(text or '').strip() == core.profile_text(self.refs, name):
            changed = False
        else:
            core.set_profile(self.refs, name, text, 'edited')
            self.save()
            changed = True
        card = self._cards.get(name)
        if card is not None:
            card.refresh(self.refs, core.character_entry_text(self._entries, name, self._settings()), card.note.text(),
                         None)
        return changed

    def flush_profiles(self):
        """Save every profile box whose pause has not come yet (the window closes, the book changes, a job starts)."""
        for card in list(self._cards.values()):
            try:
                card.flush_profile()
            except RuntimeError:   # a card being deleted
                pass

    def hideEvent(self, event):
        # the window closes (or the page is left): what is being typed is saved now
        self.flush_profiles()
        if getattr(self, '_splitter_moved', False):   # the column widths dragged to are kept for the next time
            self._splitter_moved = False
            _persist(self.owner)
        super().hideEvent(event)

    def _remember_splitter(self):
        """The splitter between the settings and the cards was dragged: its widths go in the config (saved when
        the page closes, or with Save)."""
        _config(self.owner)[CHARACTERS_SPLITTER_KEY] = [int(size) for size in self.splitter.sizes()]
        self._splitter_moved = True

    # ---- the cards list stays where it is -------------------------------------------------------------
    def park_focus(self, widget):
        """``widget`` (a card) is about to disable or hide its buttons: when the keyboard focus is in it, the focus
        goes to the cards list itself. Qt would hand it to the next focusable widget of the list (a profile box
        further down) and QScrollArea scrolls to show that one (owner 2026-12-18: "why does clicking regenerate
        art affect my scroll position")."""
        focused = self.window().focusWidget()
        if focused is not None and (focused is widget or widget.isAncestorOf(focused)):
            self.scroll.setFocus(Qt.OtherFocusReason)

    def _view_anchor(self):
        """The card the view is held by while cards change height: the one under the pointer, else the first one
        whose top is in view (a card cut at the top may change height itself), else the one cut at the top;
        ``(name, its top in the viewport)`` or None."""
        if not self._card_names or not self.scroll.isVisible():
            return None
        viewport = self.scroll.viewport()
        pointer = viewport.mapFromGlobal(QCursor.pos())
        inside = viewport.rect().contains(pointer)
        first = None
        for name in self._card_names:
            card = self._cards.get(name)
            if card is None or card.isHidden():
                continue
            top = card.mapTo(viewport, QPoint(0, 0)).y()
            bottom = top + card.height()
            if bottom <= 0:
                continue
            if top >= viewport.height():
                break
            if inside and top <= pointer.y() < bottom:
                return name, top
            if first is None or (first[1] < 0 <= top):
                first = (name, top)
                if top >= 0 and not inside:
                    break
        return first

    def _restore_view(self, anchor):
        """Scroll so the ``anchor`` card (:meth:`_view_anchor`) is back where it was, now and once the layout has
        settled (a card above it that grew or shrank moved it)."""
        if anchor is None:
            return

        def put_back():
            try:
                card = self._cards.get(anchor[0])
                if card is None or card.isHidden():
                    return
                QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
                bar = self.scroll.verticalScrollBar()
                moved = card.mapTo(self.scroll.viewport(), QPoint(0, 0)).y() - anchor[1]
                if moved:
                    bar.setValue(bar.value() + moved)
            except RuntimeError:   # the page is gone
                pass
        put_back()
        QTimer.singleShot(0, put_back)

    def set_priority(self, name, value):
        """A card's Priority slider: stored in the book's references.json at once."""
        if self._running or not self.output_dir:
            card = self._cards.get(name)
            if card is not None:
                card._show_priority(core.character_priority(self.refs, name))
            return
        if core.character_priority(self.refs, name) == core.coerce_priority(value):
            return
        core.set_character_priority(self.refs, name, value)
        self.save()

    def clear_not_visible(self, name):
        """A card's **Ask again**: the "Not a visible thing" mark of ``name`` is cleared (stored at once), so Auto
        Expand Profiles and Generate profile ask the text model about it again."""
        if self._running or not self.output_dir:
            return False
        if not core.set_not_visible(self.refs, name, False):
            return False
        self.save()
        self._render()
        return True

    # ---- the glossary characters picked by hand -------------------------------------------------------
    def _sync_pick(self, settings=None):
        """The Pick characters row: how many are picked (or that Max characters chooses); Max characters is greyed
        out while a pick exists."""
        picked = core.picked_characters(self.refs) is not None
        self.pick_btn.setEnabled(bool(self.output_dir) and not self._running)
        self.pick_label.setText(core.pick_state_text(self._entries, settings or self._settings(), self.refs)
                                if self.output_dir else "")
        self.unpick_btn.setVisible(picked)
        self.unpick_btn.setEnabled(not self._running)
        self.max_chars_spin.setEnabled(not picked)

    def pick_dialog(self):
        """The Pick characters checklist (Other Settings' entry-types dialog with Select all / Select none, a search
        box and an entry-type dropdown), built but not shown: every glossary entry of any type, in glossary order,
        each ticked when it gets a profile and art now (the pick, or the first Max characters). In the settings window
        it opens at once and fills itself; Save waits for that."""
        from other_settings import build_checklist_dialog

        settings, entries, refs, output_dir = self._settings(), self._entries, self.refs, self.output_dir
        what = "Tick the glossary entries that get a profile and a reference picture in this book"
        dialog = build_checklist_dialog(
            self._row_host, self.window(), "Pick characters", f"{what}.", None, select_buttons=True,
            search="Search names…", kinds={}, groups={}, group_texts=PICK_GENDER_TEXTS,
            sorts=core.PICK_SORT_TEXTS, sort_tooltip=core.PICK_SORT_TOOLTIP, loading="Loading characters…",
            note=f"Characters added with {core.ADD_CHARACTER_LABEL} are always included. Unticking a character keeps "
                 "the profile and pictures it already has.")
        dialog.resize(640, 640)
        dialog.pick_counts = None

        def read(_stop=None):
            pool = core.pick_pool(entries)
            names = [name for name, _kind in pool]
            items = []
            for name in names:
                line = core.character_entry_text(entries, name, settings)
                items.append((name, name, line if line != name else ''))
            # the other names of a character: blue, under the main one, one tick for all (one reference sheet)
            kinds, genders, links = dict(pool), core.entry_genders(entries, names), {}
            for main, others in core.pick_links(entries).items():
                for name, kind in others:
                    items.append((name, name, core.pick_link_tooltip(main)))
                    links[name], kinds[name], genders[name] = main, kind, genders.get(main, '')
            return (items, core.selected_reference_characters(entries, settings, refs, hand_added=False), kinds,
                    genders, core.pick_spellings(entries, names), links)

        def fill(found):
            if isinstance(found, Exception):
                dialog.loading.set_text(f"The glossary could not be read: {found}")
                return
            items, current, kinds, genders, spellings, links = found
            dialog.set_items(items, current, kinds, genders, f"{what} ({len(items)} entries of every type).", links)
            count_pick_mentions(dialog, output_dir, spellings)

        if self._background:
            _work_for_dialog(dialog, read, fill, 'pick-list')
        else:
            fill(read())
        return dialog

    def pick_characters(self):
        """☑ Pick characters…: the ticked characters are saved as this book's pick (references.json)."""
        if self._running or not self._need_book():
            return None
        output_dir, dialog = self.output_dir, self.pick_dialog()
        try:
            dialog.exec()
            picked = dialog.selected
        finally:
            dialog.deleteLater()
        if picked is None or self._running or self.loading() or self.output_dir != output_dir:
            return None
        core.set_picked_characters(self.refs, core.updated_pick(self._entries, self._settings(), self.refs, picked))
        self.save()
        self._render()
        return picked

    def clear_pick(self):
        """↺ Use Max characters again: forget the pick."""
        if self._running or not self._need_book():
            return
        core.set_picked_characters(self.refs, None)
        self.save()
        self._render()

    def _pick_images(self):
        files, _f = QFileDialog.getOpenFileNames(self, "Select reference images", "",
                                                 "Images (*.png *.jpg *.jpeg *.webp)")
        bad = [path for path in files if not core.is_reference_image(path)]
        if bad:
            QMessageBox.warning(self, "Reference images", "Not a PNG, JPEG or WebP image:\n" + "\n".join(bad[:5]))
        return [path for path in files if path not in bad]

    def _add_character(self):
        """**+ Add character…**: ask for the name and show its new card; a name that has a card goes to that card."""
        if not self._need_book() or self._running:
            return
        typed, ok = QInputDialog.getText(self, core.ADD_CHARACTER_TITLE, "Character name:")
        name = ' '.join(typed.split())
        if not ok or not name:
            return
        name, there = core.character_to_add(self._entries, self._card_names, name)
        if there is None:
            core.add_reference_names(self.refs, [name])
            self.save()
            self._render()
            self.clear_search()
        self.go_to_card(there or name)

    def add_images(self, name):
        if not self._need_book() or self._running:
            return
        paths = self._pick_images()
        if not paths:
            return

        def add(refs):
            for path in paths:
                try:
                    core.add_reference_image(self.output_dir, refs, path, core.lookup_name(
                        refs.get('characters', {}), name) or name)
                except OSError as exc:
                    QMessageBox.warning(self, "Reference images", f"Could not copy {path}:\n{exc}")
        self.pictures.change(name, core.ART_STEP_ADD_OWN, add)   # one art undo step

    # ---- one picture: the viewer and the sheet actions (BookPictures; each change one art undo step) --------
    def picture_items(self, name):
        """``name``'s pictures in card order, as the viewer shows them."""
        return self.pictures.items(name)

    def viewer_items(self, image):
        """The viewer's set: the pictures of ``image``'s character."""
        return self.picture_items(image.character) or [image]

    def viewer_characters(self):
        """Up / Down in the viewer: the cards' characters that have pictures, in card order."""
        return [name for name in (self._card_names or ()) if core.character_pictures(self.refs, name)]

    def open_picture(self, name, rel):
        """Open the picture viewer on ``rel`` of ``name`` (its set: the character's pictures)."""
        image = next((item for item in self.picture_items(name) if item.file == rel), None)
        if image is None:
            return None
        return self._show_viewer(image)

    def _show_viewer(self, image):
        """The picture viewer (:class:`ImageViewerDialog`, this page its host) on ``image``, kept above this page."""
        viewer = ImageViewerDialog(self, image, None)
        viewer.setAttribute(Qt.WA_DeleteOnClose, True)
        viewer.destroyed.connect(lambda *_a, v=viewer: self._viewers.remove(v) if v in self._viewers else None)
        self._viewers.append(viewer)
        _stay_above(viewer, self)
        viewer.show()
        return viewer

    def refresh_viewers(self):
        for viewer in list(self._viewers):
            try:
                viewer.refresh_items()
            except RuntimeError:
                pass

    def regenerate_sheet(self, name, rel, parent_rel=None):
        """**Regenerate sheet** (from…): the card's job path (working…, Stop) for one drawn sheet."""
        if not self._need_book() or self._running:
            return False
        return self._start([name], False, (core.REGENERATE_SHEET_STEP,), sheets={name: {rel: parent_rel}})

    def create_picture_sheets(self, name, rels, anchor=None):
        """**Create reference sheet…** from ``name``'s own pictures ``rels`` (a picture's menu, the viewer, after Replace
        art): one question, the crop of each picture (for this request only), then one image request per picture as this
        page's job; each sheet takes its picture's place. ``anchor``: the window asked from."""
        refused = self._refusal()
        if refused:
            self.status.setText(refused)
            return False
        parent = anchor or self
        paths = [os.path.join(core.interactive_dir(self.output_dir), rel) for rel in rels]
        if not all(core.is_reference_image(path) for path in paths):   # nothing to crop or to send
            self.status.setText(core.picture_sheet_note(0, error="the picture is missing or not an image"))
            return False
        if not paths or not _ask(parent, core.PICTURE_SHEET_TITLE, core.picture_sheet_question(name, len(paths))):
            return False
        pictures = []
        for number, (rel, path) in enumerate(zip(rels, paths), 1):
            dialog = CropPictureDialog(path, None, parent.window(), sheet_of=name + (
                f" ({number} of {len(paths)})" if len(paths) > 1 else ''))
            try:
                if dialog.exec() != QDialog.Accepted:   # Cancel: nothing is sent at all
                    return False
                pictures.append((rel, dialog.box()))
            finally:
                dialog.deleteLater()
        from interactive_images_runner import create_picture_sheets

        bridge, factory = self._bridge, self.client_factory

        def prepare(config, output_dir, stop, log, batch):
            return lambda: create_picture_sheets(
                config, output_dir, name, pictures, stop_event=stop, log=log, client_factory=factory, batch=batch,
                on_progress=lambda who, status: bridge.progress.emit(who, status))
        return self._launch(prepare, 'picture_sheets')

    def undo_art(self, name):
        """**◀ Previous**: the character's art before its current version (nothing is dropped)."""
        if self._running:
            return None
        return self.pictures.undo(name)

    def redo_art(self, name):
        """**Next ▶**."""
        if self._running:
            return None
        return self.pictures.redo(name)

    previous_version, next_version = undo_art, redo_art

    def use_version(self, name, index):
        """**✔ Use this version** (the Gallery's versions of ``name``): version ``index`` becomes the art."""
        if self._running:
            return None
        return self.pictures.use_version(name, index)

    def view_versions(self, name):
        """**🖼 View versions**: the Gallery on ``name``'s art versions (pick one there with ✔ Use this version)."""
        if not self._need_book():
            return None
        return open_gallery_dialog(self.owner, self, self.output_dir, versions_of=name, toggle=False)

    def book_images(self):
        """The pictures of this book's own source file (:func:`core.book_images`, read once per book)."""
        if not getattr(self, 'output_dir', None):
            return []
        cached = getattr(self, '_book_images', None)
        if cached is None or cached[0] != self.output_dir:
            cached = (self.output_dir, core.book_images(self.output_dir))
            self._book_images = cached
        return cached[1]

    def generated_images(self):
        """The pictures Interactive Images made for this book that Replace art can use
        (:func:`ipc.generated_pictures`: the Gallery's chapter pictures and drawn sheets), read each time."""
        if not getattr(self, 'output_dir', None):
            return []
        return ipc.generated_pictures(self.output_dir, self.refs)

    def replace_art_empty(self, fresh=False):
        """The Replace art choices with no pictures to pick (shown off, with the menu's note saying why); ``fresh``
        reads them again (the menu opening), else the last answer."""
        if fresh or getattr(self, '_replace_art_empty', None) is None:
            self._replace_art_empty = {choice for choice, has in (
                (core.REPLACE_ART_BOOK, self.book_images()), (core.REPLACE_ART_GENERATED, self.generated_images()))
                if not has}
        return self._replace_art_empty

    def replace_art(self, name, choice='own'):
        """Replace the pictures Glossarion drew for ``name`` with images of your own (``choice`` 'own'), pictures
        from the book's source file ('book') or pictures Interactive Images already made ('generated': the
        Gallery's); they are never redrawn automatically. Then ask whether to make reference sheets of them
        (:meth:`create_picture_sheets`; No keeps the pictures as the art)."""
        if not self._need_book() or self._running:
            return False
        if choice == core.REPLACE_ART_BOOK:
            paths = pick_book_images(self, self.book_images(),
                                     title=core.REPLACE_ART_PICKER_TITLES[choice].format(name=name))
        elif choice == core.REPLACE_ART_GENERATED:
            items = self.generated_images()
            paths = pick_book_images(self, [item.path for item in items], labels=[item.caption for item in items],
                                     title=core.REPLACE_ART_PICKER_TITLES[choice].format(name=name))
        else:
            paths = self._pick_images()
        if not paths:
            return False
        key = core.lookup_name(self.refs.get('characters', {}), name) or name
        added = []

        def replace(refs):   # the drawn pictures go to the art history (◀ Previous brings them back)
            added.extend(core.replace_art(self.output_dir, refs, key, paths, on_error=lambda path, exc: (
                QMessageBox.warning(self, "Reference images", f"Could not copy {path}:\n{exc}"))))
        self.pictures.change(name, core.ART_STEP_REPLACE, replace)
        if not added:
            return False
        self.create_picture_sheets(name, added)
        return True

    def remove_image(self, name, rel, ask=True):
        """**Delete sheet…** of one picture (one question; ◀ Previous brings it back)."""
        if self._running:
            return 0
        return self.pictures.delete([(name, rel)], ask=ask)

    def remove_character(self, name):
        if self._running or not self._need_book():
            return
        if not _ask(self, "Remove character", f"Remove {name}'s reference images and profile from this book?"):
            return
        card = self._cards.get(name)
        if card is not None and card._details is not None:
            card._autosave_timer.stop()   # the profile being typed goes too
        core.clear_reference_character(self.output_dir, self.refs, name)
        self._drafts.pop(name, None)
        self.save()
        self._render()

    def _add_style(self):
        if not self._need_book():
            return
        for path in self._pick_images():
            try:
                core.add_reference_image(self.output_dir, self.refs, path, None)
            except OSError as exc:
                QMessageBox.warning(self, "Reference images", f"Could not copy {path}:\n{exc}")
        self.save()
        self._render()

    def _remove_style(self):
        row = self.style_list.currentRow()
        styles = self.refs.get('style', [])
        if 0 <= row < len(styles):
            core.remove_reference_image(self.output_dir, self.refs, styles[row])
            self.save()
            self._render()

    def save(self):
        if self.output_dir and not self.loading():   # half-loaded references would wipe the book's
            core.save_references(self.output_dir, self.refs)

    def set_narrator(self, name, checked):
        """A card's Narrator box: ``name`` becomes the book's narrator (the others' boxes clear), or none."""
        if self._running or not self._need_book():
            self._render()
            return
        if not checked and not core.is_narrator(self.refs, name):
            return
        core.set_narrator(self.refs, name if checked else None)
        self.save()
        self._render()

    # ---- the model work (a worker thread; Stop ends it after the current request) --------------------
    def generate(self, name, step, versions=1):
        """The card buttons: write (or rewrite) the profile, or draw (or redraw) the reference picture. You asked,
        so an existing profile is replaced (after a question when it is your own) and the pictures Glossarion drew
        are replaced (as a new version); your own pictures stay. ``versions`` above 1 (Regenerate art ▾): that many
        new versions drawn at once, the current art kept until you pick one."""
        if not self._need_book() or self._running:
            return
        self.flush_profiles()
        batch = self.selected_names()
        if len(batch) > 1 and name in batch:
            return self.generate_selected(batch, (step,), versions)
        if step == 'art' and versions > 1:
            return self._start([name], True, ('art',), versions=versions)
        if step == 'profile':
            profile = core.get_profile(self.refs, name)
            if profile and profile['source'] == 'edited' and not _ask(
                    self, "Regenerate profile", f"{name}'s profile is your own text. Replace it with a new one?"):
                return
            self._drafts.pop(name, None)
        # Add additional art keeps every sheet on hand and draws only the planned ones it has not got yet
        self._start([name], step != ADDITIONAL_ART_STEP, (step,))

    def regenerate_selected(self, steps):
        """The bar's Regenerate profiles / art / both."""
        if not self._need_book() or self._running:
            return False
        self.flush_profiles()
        names = self.selected_names()
        return bool(names) and self.generate_selected(names, steps)

    def generate_selected(self, names, steps, versions=1):
        """The profiles and / or the art (or Add additional art) of every selected card in one job, run in parallel by
        the same steps the single buttons use (batch mode decides how many at a time), the result of each saved as it
        arrives. One question first (it names the profiles that are your own text)."""
        regenerate = ADDITIONAL_ART_STEP not in steps
        if regenerate:
            if self._refusal():   # nothing to ask: _start says why
                return self._start(names, True, steps)
            edited = core.edited_profile_names(self.refs, names) if 'profile' in steps else ()
            if not _ask(self, *core.regenerate_selected_question(steps, names, edited, versions)):
                return False
        if 'profile' in steps:
            for name in names:
                self._drafts.pop(name, None)
        many = versions if 'art' in steps else 1
        started = self._start(names, regenerate, tuple(steps), **({'versions': many} if many > 1 else {}))
        if started:
            self.status.setText(f"Working on {len(names)} selected character{'' if len(names) == 1 else 's'}…")
        return started

    def generate_missing(self, choice='both'):
        """Generate all missing: ``choice`` is 'profile' (profiles only, to review and edit first), 'art' (pictures
        from the profiles) or 'both'. Asks first."""
        if not self._refusal() and not _ask(self, core.GENERATE_REFERENCES_TITLE,
                                            core.generate_references_question(choice)):
            return False
        return self._start(None, False, REFERENCE_STEPS.get(choice, REFERENCE_STEPS['both']))

    def _refusal(self):
        """Why a job of this page cannot start now ('' = it can)."""
        if self.loading():
            return "Loading characters…"
        if not self.output_dir:
            return "Pick a book (its output folder) first."
        # a run (or the Progress Manager's references) works on this book's pictures, or the job of a closed
        # Characters window still runs in the background
        if self._running or current_run(self.owner) or characters_job(self.owner):
            return "Interactive Images is running; wait for it or stop it first."
        if other_process_running(self.owner):
            return ("Another job is running (translation, glossary, QA scan or EPUB); wait for it or "
                    "stop it first.")
        return ''

    def _start(self, names, regenerate, steps, sheets=None, versions=1):
        """The profiles / reference art as this page's job (``build_character_references``)."""
        from interactive_images_runner import build_character_references

        # the settings are read here, the glossary lookup runs in work(): on the GUI thread its first call imported the
        # translator module and walked the folder, and the Regenerate profile / art click waited for it
        owner, bridge, factory = self.owner, self._bridge, self.client_factory

        def prepare(config, output_dir, stop, log, batch):
            find_glossary = core.book_glossary_lookup(output_dir, owner)
            skip_rules = ipc.glossary_skip_rules(config, owner)
            return lambda: build_character_references(
                config, output_dir, names, regenerate=regenerate, steps=steps, stop_event=stop, log=log,
                on_progress=lambda who, status: bridge.progress.emit(who, status), client_factory=factory,
                glossary_path=find_glossary() or '', batch=batch, skip_rules=skip_rules, sheets=sheets,
                **({'versions': versions} if versions > 1 else {}))
        return self._launch(prepare, 'characters')

    def _launch(self, prepare, kind):
        """Run a job of this page on a worker thread: ``prepare(config, output_dir, stop, log, batch)`` (now, on the
        GUI thread; ``config``: the settings as the page shows them) gives the callable the thread runs."""
        if self._running or not self._need_book():
            return False
        refused = self._refusal()
        if refused:
            self.status.setText(refused)
            return False
        from interactive_images_runner import batch_settings_from_owner, sync_owner_model

        self.flush_profiles()   # the job reads the profiles as you typed them
        self.save()
        sync_owner_model(self.owner)   # the model and key the main window shows now, not the last saved ones
        config = dict(self.config_source())
        config.update(self.scope_config())
        output_dir, owner, bridge = self.output_dir, self.owner, self._bridge
        stop = job_stop(owner)
        owner_bridge = run_bridge(owner)
        run_job = prepare(config, output_dir, stop, lambda message: _log(owner, message),
                          batch_settings_from_owner(owner))

        def work():
            try:
                result = run_job()
            except Exception as exc:
                _log(owner, f"❌ Interactive Images characters failed: {exc}\n{traceback.format_exc()}")
                result = exc
            job['done'] = True   # before the signals: their slots see the job as ended
            try:
                bridge.finished.emit(result)
            except RuntimeError:   # the window is gone
                pass
            # the main window's buttons, whether the window is there or not, and the book's views when it is gone
            owner_bridge.characters_ended.emit(output_dir or '')

        thread = threading.Thread(target=work, name='interactive-images-characters', daemon=True)
        begin_job(owner)
        job = {'thread': thread, 'stop': stop, 'done': False, 'editor': self, 'kind': kind}
        self._running = job
        owner._interactive_images_characters_job = job
        self.destroyed.connect(lambda *_a: _characters_window_closed(owner, job))
        self.status.setText("Working…")
        self._set_busy(True)
        thread.start()
        notify_run_state(owner)
        return True

    def request_stop(self):
        """The ⏹ Stop generating / Stop expanding / Stop creating click: the window's Stop (``request_stop``), which stops this page's job."""
        if self._running:
            request_stop(self.owner)
            self.stop()

    def stop(self, log_it=True):
        if self._running:
            if not self._running.get('stopping'):
                self._running['stopping'] = True
                self._running['stop'].set()
                if log_it:
                    _log(self.owner, "⏹ Interactive Images: stopping…")
            if self._style_job():
                self._expand_note("Stopping…")
                self._sync_expand()
                return
            self.status.setText("Stopping…")
            self.generate_split.set_running(True, stopping=True)

    def _redraw_targets(self):
        """The selected characters (the filter's) that have no image of your own: their art is redrawn."""
        names = core.selected_reference_characters(self._entries, self._settings(), self.refs)
        return [name for name in names if name not in core.characters_with_own_art(self.refs, names)]

    def _update_redraw(self):
        """Enable the redraw button only when you added art of your own and some selected character has none."""
        targets = self._redraw_targets()
        own = core.has_own_art(self.refs)
        self.redraw_btn.setEnabled(bool(self.output_dir) and not self._running and own and bool(targets))
        if not own:
            tip = ("Add your own art first (an art-style image, or a picture of one character): the others are "
                   "redrawn to match it.")
        elif not targets:
            tip = "Every selected character already has your art."
        else:
            tip = (f"Redraw the art of the {len(targets)} selected character(s) that have none of your own, with your "
                   f"art attached as the style. The pictures Glossarion drew for them are replaced.")
        self.redraw_btn.setToolTip(tip)

    def redraw_others(self):
        """Redraw the art of every selected character without an image of your own (their drawn pictures are
        replaced), with your own art attached as the style."""
        targets = self._redraw_targets()
        if not targets or not core.has_own_art(self.refs):
            return False
        return self._start(targets, True, ('art',))

    def _set_busy(self, busy):
        """``busy``: this page's job runs (the Generate label is its Stop). Idle, the buttons also wait for any other
        job of the window (``_sync_idle``)."""
        blocked = busy or self._others_running()
        for card in self._cards.values():
            card.set_busy(blocked)
        if blocked:
            self.redraw_btn.setEnabled(False)
        else:
            self._update_redraw()
        run = self._running or {}
        generating = bool(busy and not self._style_job())   # an art style job's Stop is its own button
        self.generate_split.set_running(generating, stopping=bool(generating and run.get('stopping')))
        self._sync_expand()
        self._sync_selection_buttons()
        if not generating:
            self.generate_split.setEnabled(not blocked and bool(self._card_names))
        self.add_char_btn.setEnabled(not busy and bool(self.output_dir) and not self.loading())
        self.pick_btn.setEnabled(not busy and bool(self.output_dir) and not self.loading())
        self.unpick_btn.setEnabled(not busy and not self.loading())

    def _others_running(self):
        """Another job works: a run, another job of the window, or the job a closed Characters window left running."""
        job = characters_job(self.owner)
        return bool(current_run(self.owner) or (job is not None and job is not self._running)
                    or other_process_running(self.owner))

    def _sync_idle(self):
        """Another job started or ended: refresh the buttons while this page is not generating."""
        try:
            if not self._running:
                others, self._others_ran = self._others_ran, self._others_running()
                if others and not self._others_ran and self.output_dir:
                    self.reload_refs()   # it may have drawn characters: the next edit here must not save the old ones
                self._set_busy(False)
        except RuntimeError:   # the page is gone
            pass

    def _on_progress(self, name, status):
        if self.loading():
            return
        card = self._cards.get(name)
        if status == 'start':
            if card is not None:
                card.set_status(CARD_WORKING)
        elif status in ('done', 'failed'):
            self.refs = core.load_references(self.output_dir)
            if card is not None:
                anchor = self._view_anchor()   # the new pictures may change the card's height
                card.set_status("done" if status == 'done' else "failed (see the log)")
                card.refresh(self.refs, core.character_entry_text(self._entries, name, self._settings()),
                             '', self._drafts.get(name))
                card.set_busy(True)
                self._restore_view(anchor)
            self.refresh_viewers()
            _reload_gallery(self.owner, self.output_dir)   # its Reference sheets show the new one too

    def _on_finished(self, result):
        kind, self._running = (self._running or {}).get('kind'), None
        if kind == 'expand':   # the new picture is shown already (expanded_references_changed)
            self._set_busy(False)
            self.status.setText("")
            self._expand_note(
                core.expand_style_note(0, error=result) if isinstance(result, Exception) else
                ("✅ " if result.ok else "")
                + core.expand_style_note(len(result.paths), result.wanted, result.stopped, result.error))
            return
        if kind == 'sheet':   # the new sheet is in the gallery already (_sheet_created)
            self._set_busy(False)
            self.status.setText("")
            self._expand_note(
                f"The reference sheet was not created: {result}" if isinstance(result, Exception) else
                "Stopped; no reference sheet was created." if result.stopped else
                f"The reference sheet was not created: {result.error}" if result.error else
                "✅ " + core.reference_sheet_added_note(_config(self.owner), result.path)
                + ' <a href="gallery" style="color: #5a9fd4;">Open the gallery</a>')
            return
        # the cards are refreshed in place (rebuilt only when the list of names changed): a rebuild threw the scroll
        # position away (owner 2026-12-06: "regenerate art scroll my down to the bottom when it received a result")
        if self.output_dir:
            self.reload_refs()
        else:
            self.refs = core.empty_references()
            self._render()
        for card in self._cards.values():   # stopped before its end
            if card.status.text() == CARD_WORKING:
                card.set_status("")
        self._set_busy(False)
        if self.output_dir:   # the viewers and the gallery show the new pictures
            pictures_changed(self.owner, self.output_dir, source=self)
        # the main window's buttons and the stop reset: run_bridge(owner).characters_ended, sent right after this
        if kind == 'picture_sheets':
            self.status.setText(core.picture_sheet_note(0, error=str(result)) if isinstance(result, Exception) else
                                core.picture_sheet_note(result.images, result.failed, result.stopped,
                                                        result.no_image_model or (result.errors or [''])[0],
                                                        result.as_version))
        elif isinstance(result, Exception):
            self.status.setText(f"Failed: {result}")
        else:
            self.status.setText(
                f"Done: {result.profiles} profile(s), {result.images} picture(s)"
                + (f", {result.failed} failed (see the log)" if result.failed else '')
                + (", stopped" if result.stopped else '')
                + (f". {result.no_image_model}" if result.no_image_model else ''))


def open_settings_dialog(owner, anchor=None, output_dir=None, focus=None):
    """The settings window (toggles: a second click on its button closes it). Parentless, tied above
    ``anchor``'s window: Other Settings' sheet styles QSpinBox, which would break the native spin box.
    ``focus='characters'`` opens it on the Characters page (an open window just switches to it)."""
    def make():
        dialog = InteractiveImagesDialog(owner, None, output_dir=output_dir)
        _stay_above(dialog, anchor)
        return dialog
    existing = getattr(owner, '_interactive_images_dialog', None)
    if focus == 'characters':
        try:
            if existing is not None and existing.isVisible():
                existing.focus_characters(output_dir)
                existing.raise_()
                existing.activateWindow()
                return existing
        except RuntimeError:
            pass
    window = toggle_window(owner, '_interactive_images_dialog', make)
    if focus == 'characters' and window is not None:
        window.focus_characters(output_dir)
    return window


def open_styles_dialog(owner, anchor=None, output_dir=None, on_preset=None):
    def make():
        dialog = InteractiveStylesDialog(owner, None, output_dir=output_dir)
        _stay_above(dialog, anchor)
        if on_preset is not None:
            dialog.preset_changed.connect(on_preset)
        return dialog
    return toggle_window(owner, '_interactive_styles_dialog', make)


# =============================================================================================
# Other Settings rows (EPUB section, under Attach CSS)
# =============================================================================================

def add_interactive_styles_rows(owner, section_layout, parent=None):
    """The "Interactive styles" row (checkbox, style dropdown, Styles & Preview, Clear) and the
    "Interactive Images…" row, under the Attach CSS row. The two stylesheets stay separate files:
    Clear here only turns interactive styles off; it never touches the Attach CSS override."""
    config = _config(owner)
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 0, 0, 5)
    h.setSpacing(8)
    enabled_cb = _create_styled_checkbox(owner, "Interactive styles")
    enabled_cb.setChecked(bool(config.get('interactive_css_enabled', False)))
    enabled_cb.setToolTip("Give the book the chosen style (glossarion_interactive.css, written when the EPUB is "
                          "compiled) and mark the chapter bodies with glx-book when Interactive Images runs.\nIt "
                          "replaces Attach CSS to Chapters, which is off while this is on.\nCSS only: every rule is "
                          "scoped under a .glx- class.")
    h.addWidget(enabled_cb)
    combo = _house_combo(QComboBox())
    combo.addItems(presets.preset_names(config))
    combo.setCurrentText(presets.active_preset_name(config))
    combo.setMinimumWidth(200)
    combo.setToolTip("The style the book is given when the EPUB is compiled (drop a .css file here to add it)")
    accept_css_drops(owner, combo)
    h.addWidget(combo)
    styles_btn = _button("🎨 Styles && Preview…", 'info', "Preview, duplicate, edit or write styles")
    h.addWidget(styles_btn)
    clear_btn = QPushButton("Clear")
    clear_btn.setToolTip("Turn interactive styles off (the Attach CSS file is not touched)")
    clear_btn.setMinimumWidth(60)
    clear_btn.setStyleSheet("QPushButton { background-color: #6c757d; color: white; padding: 4px 8px; "
                            "border-radius: 4px; font-weight: bold; } QPushButton:hover { background-color: #5a6268; }")
    h.addWidget(clear_btn)
    h.addStretch(1)
    section_layout.addWidget(row)

    row2 = QWidget()
    h2 = QHBoxLayout(row2)
    h2.setContentsMargins(0, 0, 0, 5)
    h2.setSpacing(8)
    images_btn = _button("🖼 Interactive Images…", 'accent',
                         "Illustrations and style classes for translated chapters (a separate step after translation)")
    h2.addWidget(images_btn)
    images_note = QLabel("Illustrations after translation, from the Progress Manager's Interactive Images tab")
    images_note.setStyleSheet("color: gray; font-size: 9pt;")
    h2.addWidget(images_note)
    h2.addStretch(1)
    section_layout.addWidget(row2)

    def on_toggle(checked):
        _config(owner)[presets.ENABLED_KEY] = bool(checked)
        notify_quick_controls(owner)

    def on_preset(name):
        if name:
            _config(owner)[presets.PRESET_KEY] = name
            notify_quick_controls(owner)

    def sync_combo(name):
        try:
            blocked = combo.blockSignals(True)
            combo.clear()
            combo.addItems(presets.preset_names(_config(owner)))
            combo.setCurrentText(name)
            combo.blockSignals(blocked)
        except RuntimeError:
            pass

    enabled_cb.toggled.connect(on_toggle)
    combo.currentTextChanged.connect(on_preset)
    clear_btn.clicked.connect(lambda: enabled_cb.setChecked(False))
    styles_btn.clicked.connect(lambda: open_styles_dialog(owner, parent or row, on_preset=sync_combo))
    images_btn.clicked.connect(lambda: open_settings_dialog(owner, parent or row))
    owner.interactive_css_enabled_checkbox = enabled_cb
    owner.interactive_css_preset_combo = combo
    presets.exclude_attach_css(owner)
    sync_attach_css_lock(owner)
    return row, row2


ATTACH_CSS_LOCKED_TIP = "Off while Interactive styles is on: the interactive style replaces the attached CSS"


def sync_attach_css_lock(owner):
    """Other Settings' Attach CSS row (``owner._attach_css_widgets``: the checkbox, Load CSS…, Clear) is unticked
    and disabled while interactive styles are on, and usable again when they are off."""
    widgets = getattr(owner, '_attach_css_widgets', None)
    if not widgets:
        return
    on = presets.styles_on(_config(owner))
    try:
        checkbox = widgets[0]
        if on and checkbox.isChecked():
            checkbox.setChecked(False)  # its own handler writes the variable, the config and the environment
        for widget in widgets:
            if not hasattr(widget, '_glx_tooltip'):
                widget._glx_tooltip = widget.toolTip()
            widget.setEnabled(not on)
            widget.setToolTip(ATTACH_CSS_LOCKED_TIP if on else widget._glx_tooltip)
    except RuntimeError:  # the Other Settings dialog was closed
        owner._attach_css_widgets = None


# =============================================================================================
# Quick controls: the Interactive Images switch, Image Keys and the styles dropdown (main window, Progress
# Manager tab). Built once; every copy refreshes when any of them (or Other Settings) changes a value.
# =============================================================================================

AUTO_KEY = 'interactive_images_auto_after_translation'   # the dialog's "Run after each translation"
NEW_STYLE_ENTRY = "＋ New style from prompt…"
_QUICK_HEIGHT = 32
_NONE_COLOR = '#8a94a6'

_QUICK_ON = ("QPushButton { background-color: #4080d0; color: #ffffff; border: 2px solid #70b8ff; border-radius: 4px; "
             "padding: 2px 10px; font-size: 10pt; font-weight: bold; } "
             "QPushButton:hover { background-color: #4a8fd4; }")
_QUICK_OFF = ("QPushButton { background-color: transparent; color: #94a3b8; border: 2px solid #4a5568; "
              "border-radius: 4px; padding: 2px 10px; font-size: 10pt; font-weight: bold; } "
              "QPushButton:hover { border-color: #4a8fd4; color: #e8f0ff; }")
# the main window's Glossary Mode shortcut combo: accent border, hidden arrow, the whole box opens the list
_QUICK_COMBO = """
    QComboBox { background-color: #1a2a44; color: %s; padding: 2px 6px 2px 2px; border: 2px solid #4a8fd4;
        border-radius: 4px; font-size: 10pt; font-weight: bold; %s }
    QComboBox:hover { border-color: #70b8ff; background-color: #223a58; }
    QComboBox::drop-down { border: none; width: 0px; }
    QComboBox::down-arrow { image: none; width: 0px; }
    QComboBox QAbstractItemView { background-color: #162848; color: #e8f0ff; selection-background-color: #4080d0;
        selection-color: #ffffff; border: 1px solid #4a8fd4; outline: none; }
    QComboBox QAbstractItemView::item { padding: 4px 8px; }
    QComboBox QAbstractItemView::item:hover { background-color: #2a4a70; }
"""


class QuickStyleCombo(QComboBox):
    """Compact styles dropdown (the Glossary Mode shortcut combo's size and look): fixed height, the selected
    item in the box, the full list in a popup wide enough for its longest entry, no mouse wheel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(_QUICK_HEIGHT)
        self.setMinimumWidth(82)
        self.setMaximumWidth(165)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setIconSize(QSize(18, 18))
        self.view().setTextElideMode(Qt.ElideNone)

    def wheelEvent(self, event):
        event.ignore()

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(95)
        return hint

    def showPopup(self):
        try:
            from PySide6.QtGui import QFontMetrics
            metrics = QFontMetrics(self.view().font())
            longest = max([metrics.horizontalAdvance(self.itemText(i)) for i in range(self.count())] or [0])
            self.view().setMinimumWidth(max(self.width(), longest + self.iconSize().width() + 48))
        except Exception:
            pass
        super().showPopup()


def set_auto_after(owner, on, parent=None):
    """Turn "Run after each translation" on/off (the key the settings dialog's checkbox writes) and save. Turning
    it on for an open EPUB that already has pictures besides the cover asks first; Cancel leaves it off (and the
    switches show it). Returns the value now stored."""
    if on and not bool(_config(owner).get(AUTO_KEY, False)) and \
            not confirm_existing_images(owner, parent, _open_sources(owner, include_last='fallback')):
        notify_quick_controls(owner)
        return False
    _config(owner)[AUTO_KEY] = bool(on)
    _persist(owner)
    notify_quick_controls(owner)
    return bool(on)


def set_skip_without_glossary(owner, on):
    """Turn "Skip chapters with no glossary" on/off (the key both pages' checkboxes write) and save."""
    _config(owner)[SKIP_KEY] = bool(on)
    _persist(owner)
    notify_quick_controls(owner)


def apply_style_choice(owner, name):
    """Pick a style in the compact dropdown: None turns interactive styles off, a preset turns them on with it."""
    _config(owner).update(presets.style_choice_updates(name))
    _persist(owner)
    notify_quick_controls(owner)


def _sync_related_widgets(owner):
    """Other Settings' "Interactive styles" row and an open settings dialog follow the config (no signals)."""
    config = _config(owner)
    try:
        checkbox = getattr(owner, 'interactive_css_enabled_checkbox', None)
        if checkbox is not None:
            blocked = checkbox.blockSignals(True)
            checkbox.setChecked(bool(config.get(presets.ENABLED_KEY, False)))
            checkbox.blockSignals(blocked)
        combo = getattr(owner, 'interactive_css_preset_combo', None)
        if combo is not None:
            blocked = combo.blockSignals(True)
            combo.clear()
            combo.addItems(presets.preset_names(config))
            combo.setCurrentText(presets.active_preset_name(config))
            combo.blockSignals(blocked)
    except RuntimeError:
        pass
    try:
        dialog = getattr(owner, '_interactive_images_dialog', None)
        if dialog is not None:
            blocked = dialog.auto_cb.blockSignals(True)
            dialog.auto_cb.setChecked(bool(config.get(AUTO_KEY, False)))
            dialog.auto_cb.blockSignals(blocked)
    except (RuntimeError, AttributeError):
        pass
    try:   # both copies of "Skip chapters with no glossary" (Settings page, Characters page) and the editor's own
        dialog = getattr(owner, '_interactive_images_dialog', None)
        boxes = [dialog.skip_cb, dialog.references.skip_cb] if dialog is not None else []
        for box in boxes:
            blocked = box.blockSignals(True)
            box.setChecked(bool(config.get(SKIP_KEY, True)))
            box.blockSignals(blocked)
    except (RuntimeError, AttributeError):
        pass


def notify_quick_controls(owner):
    """Refresh every quick-controls widget built for ``owner`` (and the related widgets); dead ones are dropped.
    Interactive styles on turns Attach CSS off (``interactive_css_presets.exclude_attach_css``)."""
    presets.exclude_attach_css(owner)
    alive = []
    for widget in list(getattr(owner, '_interactive_quick_controls', None) or []):
        try:
            widget.refresh()
            alive.append(widget)
        except RuntimeError:
            pass
    try:
        owner._interactive_quick_controls = alive
    except Exception:
        pass
    _sync_related_widgets(owner)
    sync_attach_css_lock(owner)


class InteractiveQuickControls(QWidget):
    """``Interactive Images ● OFF/ON`` switch + ``🔑 Image Keys`` + the compact styles dropdown."""

    def __init__(self, owner, parent=None):
        super().__init__(parent)
        self.owner = owner
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.toggle_btn = QPushButton()
        self.toggle_btn.setAutoDefault(False)
        self.toggle_btn.setFixedHeight(_QUICK_HEIGHT)
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setToolTip("Run Interactive Images (illustrations and style classes) automatically after "
                                   "each translation. The same switch as \"Run after each translation\" in the "
                                   "Interactive Images settings.")
        self.toggle_btn.clicked.connect(self.toggle)
        layout.addWidget(self.toggle_btn)
        try:
            from multi_api_key_manager import create_preview_pool_button
            self.keys_btn = create_preview_pool_button(
                self, owner, 'inpainter', "🔑 Image Keys",
                "Open the Multi API Key Manager focused on the Image Gen/Edit key pool.")
            self.keys_btn.setFixedHeight(_QUICK_HEIGHT)
            layout.addWidget(self.keys_btn)
        except Exception:
            self.keys_btn = None
        self.combo = QuickStyleCombo()
        self.combo.setToolTip("The interactive CSS style the book is given. None: no interactive CSS. "
                              "\"New style from prompt\" writes one with the text model.")
        self.combo.activated.connect(lambda index: self.choose(self.combo.itemText(index)))
        accept_css_drops(owner, self.combo)
        layout.addWidget(self.combo)
        layout.addStretch(1)
        try:
            registry = getattr(owner, '_interactive_quick_controls', None)
            if not isinstance(registry, list):
                registry = []
                owner._interactive_quick_controls = registry
            registry.append(self)
        except Exception:
            pass
        self.refresh()

    # ---- state ----------------------------------------------------------------------------------
    def is_on(self):
        return bool(_config(self.owner).get(AUTO_KEY, False))

    def toggle(self):
        set_auto_after(self.owner, not self.is_on(), self)

    def choose(self, name):
        if name == NEW_STYLE_ENTRY:
            result = new_style_from_prompt(self.owner, self)
            if result is None:
                self.refresh()
                return
            name = result[0]
        apply_style_choice(self.owner, name)

    def refresh(self):
        on = self.is_on()
        self.toggle_btn.setText(f"Interactive Images ● {'ON' if on else 'OFF'}")
        self.toggle_btn.setStyleSheet(_QUICK_ON if on else _QUICK_OFF)
        config = _config(self.owner)
        current = presets.style_choice(config) or presets.NO_STYLE
        blocked = self.combo.blockSignals(True)
        try:
            self.combo.clear()
            self.combo.addItems([presets.NO_STYLE] + presets.preset_names(config) + [NEW_STYLE_ENTRY])
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Halgakos.ico')
            if os.path.exists(icon_path):
                icon = QIcon(icon_path)
                for i in range(self.combo.count()):
                    self.combo.setItemIcon(i, icon)
            self.combo.setItemData(0, QColor(_NONE_COLOR), Qt.ForegroundRole)
            self.combo.setCurrentIndex(max(0, self.combo.findText(current)))
        finally:
            self.combo.blockSignals(blocked)
        none_selected = current == presets.NO_STYLE
        self.combo.setStyleSheet(_QUICK_COMBO % (_NONE_COLOR if none_selected else '#e8f0ff',
                                                 'font-style: italic;' if none_selected else ''))

    def showEvent(self, event):
        self.refresh()   # another copy (or Other Settings) may have changed a value while this was hidden
        super().showEvent(event)


def build_quick_controls(owner, parent=None):
    """The three quick controls as one widget (``.refresh()``; ``.toggle_btn`` / ``.keys_btn`` / ``.combo``)."""
    return InteractiveQuickControls(owner, parent)


# =============================================================================================
# Gallery: the book's AI images, with multi-select delete (the model is interactive_images_progress_core's)
# =============================================================================================

THUMB_BOX = (420, 280)   # the grids' pictures are read into this box
ALL_CHARACTERS = "All characters"
ALL_CHAPTERS = "All chapters"
_PICTURE_SHAPES = {}   # {(path, mtime, size): width / height}


def _picture_facts(path, ratio):
    """``(key, shape)`` of a grid picture: its :func:`_portrait_key` and width / height, read from the file's header
    once. Any thread may call it."""
    key = _portrait_key(path, THUMB_BOX, ratio)
    if key is None:
        return None, 0.75
    known = (key[0], key[2], key[3])
    if known not in _PICTURE_SHAPES:
        size = _upright_size(QImageReader(path))
        _PICTURE_SHAPES[known] = size.width() / size.height() if size.width() > 0 and size.height() > 0 else 0.75
    return key, _PICTURE_SHAPES[known]


class _PictureGrid(QListWidget):
    """Pictures in even rows that fill the width (the Gallery and the book's images): every picture keeps its own
    shape, its text is right under it. The pictures are read on threads (:class:`_PictureLoader`), the ones in view
    first; a picture that changed shows the old one until the new one is read. An item's ``Qt.UserRole`` is its id."""

    ROW = 230       # a row's height at most; the pictures of a full row are made to fill the width
    GAP = 8
    SHAPES = (0.55, 2.4)
    AROUND = 150    # how many pictures around the ones in view are read ahead

    def __init__(self, selection=QAbstractItemView.ExtendedSelection):
        super().__init__()
        self._facts, self._notes, self._stale = {}, {}, {}   # by id: (key, shape), the small note, the old picture
        self._sizes, self._tops = [], []
        self._queue_timer = QTimer(self)
        self._queue_timer.setSingleShot(True)
        self._queue_timer.setInterval(20)
        self._queue_timer.timeout.connect(self._queue_pictures)
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QListView.Adjust)
        self.setMovement(QListView.Static)
        self.setSpacing(0)
        self.setSelectionMode(selection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(40)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setStyleSheet("QListWidget { background-color: #1e1e1e; border: none; outline: none; }")
        self.setItemDelegate(_CardDelegate(self))
        self.verticalScrollBar().valueChanged.connect(lambda _v: self._queue_timer.start())
        _picture_loader().ready.connect(self._on_ready)

    def set_picture(self, item, facts, note=''):
        """The picture of ``item``: its :func:`_picture_facts`; ``note`` is shown at the right under it."""
        name, old = item.data(Qt.UserRole), self._facts.get(item.data(Qt.UserRole))
        self._notes[name] = note
        if old == facts:
            return
        shown = _PORTRAIT_CACHE.get(old[0]) if old else None
        if shown is not None:
            self._stale[name] = shown
        self._facts[name] = facts
        if old is None or old[1] != facts[1]:
            self.scheduleDelayedItemsLayout()
        self._queue_timer.start()
        self.viewport().update()

    def pixmap(self, item):
        """What ``item`` shows now: its picture, the old one while a new one is read, or None."""
        name = item.data(Qt.UserRole)
        key = self._facts.get(name, (None, 0))[0]
        if key in _PORTRAIT_CACHE:
            self._stale.pop(name, None)
            pixmap = _PORTRAIT_CACHE[key] = _PORTRAIT_CACHE.pop(key)   # shown last: it leaves the cache last
            return pixmap
        if key is not None and not self._queue_timer.isActive():   # it left the cache meanwhile
            self._queue_timer.start()
        return self._stale.get(name)

    def waiting(self, item):
        key = self._facts.get(item.data(Qt.UserRole), (None, 0))[0]
        return key is not None and key not in _PORTRAIT_CACHE

    def caption_height(self):
        return self.fontMetrics().height() + 6

    def doItemsLayout(self):
        self._measure()
        super().doItemsLayout()
        self._queue_timer.start()

    def _measure(self):
        """The items' sizes: rows as wide as the list."""
        width = self.maximumViewportSize().width() - self.verticalScrollBar().sizeHint().width() - 1
        low, high = self.SHAPES
        shapes = [min(high, max(low, self._facts.get(self.item(row).data(Qt.UserRole), (None, 0.75))[1]))
                  for row in range(self.count())]
        self._sizes, self._tops, top, start, extra = [], [], 0, 0, self.GAP + self.caption_height()
        while start < len(shapes):
            end, total = start, 0.0
            while end < len(shapes) and total * self.ROW + (end - start) * self.GAP < width:
                total += shapes[end]
                end += 1
            room = max(60, width - (end - start) * self.GAP)
            height = min(self.ROW, int(room / total))   # the last row is not stretched
            widths = [int(shape * height) for shape in shapes[start:end]]
            left = room - sum(widths)
            if height < self.ROW and 0 < left <= 2 * len(widths) + total:   # the rounded-off pixels
                for i in range(left):
                    widths[i % len(widths)] += 1
            self._sizes += [QSize(one + self.GAP, height + extra) for one in widths]
            self._tops += [top] * len(widths)
            top += height + extra
            start = end

    def item_size(self, row):
        return self._sizes[row] if row < len(self._sizes) else QSize(180, self.ROW)

    def _queue_pictures(self):
        """Ask for the pictures not read yet: in view, then the ones after them, then the ones before."""
        if not self._tops or len(self._tops) != self.count():
            return
        value = self.verticalScrollBar().value()
        first = max(0, bisect.bisect_right(self._tops, value) - 1)
        first = bisect.bisect_left(self._tops, self._tops[first])
        last = bisect.bisect_left(self._tops, value + self.viewport().height())
        rows = list(range(first, min(self.count(), last + self.AROUND))) + list(
            range(first - 1, max(-1, first - self.AROUND), -1))
        _picture_loader().want(id(self), [self._facts.get(self.item(row).data(Qt.UserRole), (None, 0))[0]
                                          for row in rows])

    def _on_ready(self, _key):
        if self.isVisible():
            self.viewport().update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.count():
            painter = QPainter(self.viewport())
            painter.setPen(QColor('#9aa0a6'))
            painter.drawText(self.viewport().rect(), Qt.AlignCenter, "No pictures to show")
            painter.end()


class _CardDelegate(QStyledItemDelegate):
    """A card of a :class:`_PictureGrid`: the picture, one line of text under it, and Other Settings' checkbox at its
    top-left corner. A click on the box ticks it without selecting the card, a click anywhere else selects as
    usual."""

    BOX = 18

    def box_rect(self, option):
        inner = _PictureGrid.GAP // 2
        return QRect(option.rect.left() + inner + 6, option.rect.top() + inner + 6, self.BOX, self.BOX)

    def sizeHint(self, _option, index):
        return self.parent().item_size(index.row())

    def paint(self, painter, option, index):
        grid, inner = self.parent(), _PictureGrid.GAP // 2
        item = grid.item(index.row())
        card = option.rect.adjusted(inner, inner, -inner, -inner)
        area = card.adjusted(0, 0, 0, -grid.caption_height())
        selected = bool(option.state & QStyle.State_Selected)
        hovered = bool(option.state & QStyle.State_MouseOver)
        pixmap = grid.pixmap(item)
        painter.save()
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            if selected or hovered:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor('#2f5f8f' if selected else '#333c4a'))
                painter.drawRoundedRect(card.adjusted(-3, -3, 3, 3), 5, 5)
            if pixmap is None:
                painter.fillRect(area, QColor('#2a2d33'))
                painter.setPen(QColor('#9aa0a6'))
                painter.drawText(area, Qt.AlignCenter, "…" if grid.waiting(item) else "Cannot be read")
            else:
                size = QSizeF(pixmap.size()).scaled(QSizeF(area.size()), Qt.KeepAspectRatio)
                spot = QRectF(area.x() + (area.width() - size.width()) / 2, area.y() + (area.height() - size.height()) / 2,
                              size.width(), size.height())
                # the row's height is rounded: a picture that is a pixel or two off fills its place
                if abs(size.width() - area.width()) <= 3 and abs(size.height() - area.height()) <= 3:
                    spot = QRectF(area)
                painter.drawPixmap(spot, pixmap, QRectF(pixmap.rect()))
            metrics = painter.fontMetrics()
            line = QRect(card.left() + 2, area.bottom() + 1, card.width() - 4, grid.caption_height())
            note = grid._notes.get(index.data(Qt.UserRole), '')
            if note:
                painter.setPen(QColor('#9aa0a6' if not selected else '#dbe7f3'))
                painter.drawText(line, Qt.AlignRight | Qt.AlignVCenter, note)
                line.setRight(line.right() - metrics.horizontalAdvance(note) - 6)
            painter.setPen(QColor('white' if selected else '#e2e8f0'))
            painter.drawText(line, Qt.AlignLeft | Qt.AlignVCenter,
                             metrics.elidedText(index.data(Qt.DisplayRole) or '', Qt.ElideRight, line.width()))
        finally:
            painter.restore()
        if index.flags() & Qt.ItemIsUserCheckable and item.data(Qt.CheckStateRole) is not None:
            paint_check_box(painter, self.box_rect(option), item.checkState() == Qt.Checked, hovered)

    def editorEvent(self, event, model, option, index):
        inside = False
        if event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick):
            inside = self.box_rect(option).contains(event.position().toPoint())
        if inside and index.flags() & Qt.ItemIsUserCheckable and index.data(Qt.CheckStateRole) is not None:
            if event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                checked = index.data(Qt.CheckStateRole) in (Qt.Checked, 2, Qt.Checked.value)
                model.setData(index, Qt.Unchecked if checked else Qt.Checked, Qt.CheckStateRole)
            return True
        return False


class BookImagePicker(QDialog):
    """Pick pictures: the book's own source file's (:func:`core.book_images`) for Replace art (several) and the
    Book's own image art style (one), or the ones Interactive Images made (:func:`ipc.generated_pictures`) for
    Replace art. ``labels`` (one per path) name the tiles; else the file names. Double-click picks one at once."""

    def __init__(self, paths, parent=None, *, title="The book's images", multiple=True, current=None, labels=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setStyleSheet(DIALOG_STYLE)
        self._wrapped_tooltips = install_wrapped_tooltips(self)   # long plain tooltips wrap (also the ones set later)
        self.resize(760, 540)
        layout = QVBoxLayout(self)
        hint = QLabel("Ctrl / Shift click picks several" if multiple else "Pick one picture")
        hint.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        layout.addWidget(hint)
        self.list = _PictureGrid(QAbstractItemView.ExtendedSelection if multiple
                                 else QAbstractItemView.SingleSelection)
        labels, ratio = list(labels or ()), _screen_ratio()
        for i, path in enumerate(paths):
            item = QListWidgetItem(labels[i] if i < len(labels) and labels[i] else os.path.basename(path))
            item.setData(Qt.UserRole, path)
            item.setToolTip(path)
            self.list.addItem(item)
            self.list.set_picture(item, _picture_facts(path, ratio))
            if current and os.path.normcase(path) == os.path.normcase(current):
                item.setSelected(True)
                self.list.setCurrentItem(item)
        self.list.itemDoubleClicked.connect(lambda item: (self.list.setCurrentItem(item), self.accept()))
        layout.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.use_btn = _button("Use selected", 'primary')
        cancel = _button("Cancel")
        buttons.addWidget(self.use_btn)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)
        self.use_btn.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        self.list.itemSelectionChanged.connect(lambda: self.use_btn.setEnabled(bool(self.selected())))
        self.use_btn.setEnabled(bool(self.selected()))

    def selected(self):
        return [item.data(Qt.UserRole) for item in self.list.selectedItems()]


def pick_book_images(parent, paths, **kwargs):
    """Show :class:`BookImagePicker`; the picked paths ([] when cancelled)."""
    dialog = BookImagePicker(paths, parent, **kwargs)
    try:
        return dialog.selected() if dialog.exec() == QDialog.Accepted else []
    finally:
        dialog.deleteLater()


#: the viewer's keys (its hint line and the buttons' tooltips)
VIEWER_HINT = ("Ctrl+wheel or + / − zoom (the wheel alone zooms while the picture fits) · drag to pan · 0 or "
               "double-click fits · 1 = 100% · ← / → pictures · ↑ / ↓ characters · Ctrl+S saves the picture · Esc closes")
SAVE_IMAGE_LABEL = "💾 Save image…"
VIEWER_ZOOM_STEP = core.VIEWER_ZOOM_STEP
VIEWER_MIN_ZOOM = core.VIEWER_MIN_ZOOM
VIEWER_MAX_ZOOM = core.VIEWER_MAX_ZOOM


class _ShortLabel(QLabel):
    """A label of one line, cut with "…" where the room ends; a click shows it all (``expands``), so does its
    tooltip."""

    def __init__(self, style='', expands=False):
        super().__init__("")
        self._expands = expands
        self.setStyleSheet(style)
        self.setSizePolicy(QSizePolicy.Ignored if not expands else QSizePolicy.Preferred, QSizePolicy.Preferred)
        if expands:
            self.setCursor(Qt.PointingHandCursor)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def sizeHint(self):
        return super().sizeHint() if self.wordWrap() else QSize(super().sizeHint().width(), self.fontMetrics().height() + 2)

    def minimumSizeHint(self):
        return QSize(40, self.fontMetrics().height() + 2)

    def mouseReleaseEvent(self, event):
        if self._expands and event.button() == Qt.LeftButton:
            self.setWordWrap(not self.wordWrap())
            self.updateGeometry()

    def paintEvent(self, event):
        if self.wordWrap():
            super().paintEvent(event)
            return
        painter = QPainter(self)
        self.style().drawItemText(
            painter, self.contentsRect(), Qt.AlignLeft | Qt.AlignVCenter, self.palette(), self.isEnabled(),
            self.fontMetrics().elidedText(' '.join(self.text().split()), Qt.ElideRight, self.contentsRect().width()),
            self.foregroundRole())
        painter.end()


_SAVE_FOLDER = []   # where the last Save image… went (this session)


def save_image_as(parent, path, name=''):
    """**💾 Save image…**: a copy of the picture file ``path``, byte for byte, under a chosen name (``name``: the
    suggested one, else its own). Returns the new file; None when cancelled or when it failed (a message says so)."""
    name = name or os.path.basename(path)
    ext = os.path.splitext(path)[1]
    folder = _SAVE_FOLDER[0] if _SAVE_FOLDER else QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
    target, _f = QFileDialog.getSaveFileName(parent, "Save image", os.path.join(folder, name),
                                             f"Image (*{ext});;All files (*)")
    if not target:
        return None
    if not os.path.splitext(target)[1]:
        target += ext
        if os.path.exists(target) and not _ask(parent, "Save image", f"Replace this file?\n\n{target}"):
            return None
    try:
        shutil.copyfile(path, target)
    except shutil.SameFileError:   # saved onto itself: it is there already
        pass
    except OSError as exc:
        QMessageBox.warning(parent, "Save image", f"The image could not be saved:\n{exc}")
        return None
    _SAVE_FOLDER[:] = [os.path.dirname(target)]
    return target


class ImageViewerDialog(QDialog):
    """The picture viewer (the cards' pictures and the gallery's **Open full size**): the picture fitted to the
    window, zoom (Ctrl+wheel, + / −; the wheel alone while it fits), drag to pan, 0 / double-click fit, 1 = 100%;
    ← / → (and ◀ ▶) the previous / next picture of the set (a card: the character's pictures in card order; the
    gallery: its filtered list), ↑ / ↓ the previous / next character (from a card), Esc closes. A character picture
    offers the sheet actions (Regenerate sheet, Regenerate sheet from…, Rename, Move left / right with Alt+← / →,
    Delete with the Delete key); a chapter picture Go to chapter, Fix this image… and Delete. Every picture can be
    saved (💾 Save image…, Ctrl+S).

    ``gallery`` is the host: :class:`InteractiveImagesGalleryDialog`, the Characters page
    (:class:`ReferencesEditor`) or its :class:`ExpandedReferencesDialog`; it gives ``viewer_items(image)``, ``viewer_characters()`` (None: no ↑ / ↓) and
    ``pictures`` (:class:`BookPictures`)."""

    deleted = Signal(str)   # the image id

    def __init__(self, gallery, image, parent=None):
        super().__init__(parent)
        self.gallery = gallery
        self.image = image
        self.items = [image]
        self._source = QPixmap()
        self._zoom = None   # None = fitted to the window, else the scale
        self._drag = None
        self.setObjectName("interactive_image_viewer")
        self.setStyleSheet(DIALOG_STYLE)
        self._wrapped_tooltips = install_wrapped_tooltips(self)   # long plain tooltips wrap (also the ones set later)
        self.setFocusPolicy(Qt.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.prev_btn = _button("◀", 'default', "Previous picture (←)", compact=True)
        self.next_btn = _button("▶", 'default', "Next picture (→)", compact=True)
        self.position_label = _ShortLabel("color: #e2e8f0; font-weight: bold;")
        self.zoom_out_btn = _button("−", 'default', "Zoom out (− or Ctrl+wheel)", compact=True)
        self.fit_btn = _button("Fit", 'default', "Fit the picture to the window (0 or double-click)", compact=True)
        self.actual_btn = _button("100%", 'default', "The picture at its own size (1)", compact=True)
        self.zoom_in_btn = _button("+", 'default', "Zoom in (+ or Ctrl+wheel)", compact=True)
        self.zoom_label = QLabel("")
        self.zoom_label.setStyleSheet("color: #a0aec0;")
        top.addWidget(self.prev_btn)
        top.addWidget(self.next_btn)
        top.addWidget(self.position_label, 1)
        for widget in (self.zoom_label, self.zoom_out_btn, self.fit_btn, self.actual_btn, self.zoom_in_btn):
            top.addWidget(widget)
        layout.addLayout(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.setFocusPolicy(Qt.NoFocus)   # the arrows are the viewer's, not the scroll bars'
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setObjectName("viewer_scroll")
        self.scroll.viewport().setObjectName("viewer_area")   # the dialog's own colour around the picture, not black
        self.scroll.setStyleSheet("#viewer_scroll, #viewer_area { background-color: #1e1e1e; border: none; }")
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignCenter)
        self.scroll.setWidget(self.picture)
        self.scroll.viewport().installEventFilter(self)
        layout.addWidget(self.scroll, 1)
        self.info = _ShortLabel("color: #a0aec0; font-size: 9pt;", expands=True)
        layout.addWidget(self.info)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        # a chapter picture
        self.chapter_btn = _button("📄 Go to chapter", 'info', "Open the chapter file", compact=True)
        self.fix_btn = _button(f"🛠 {FIX_MENU_ACTION}", 'accent', FIX_TOOLTIP, compact=True)
        self.regenerate_image_btn = _button(core.REGENERATE_IMAGE_LABEL, 'accent', core.REGENERATE_IMAGE_TIP, compact=True)
        # a regenerated chapter picture's versions (the old pictures are kept)
        self.previous_version_btn = _button(core.PREVIOUS_VERSION_LABEL, 'default', compact=True)
        self.picture_version_label = QLabel("")
        self.picture_version_label.setStyleSheet("color: #e2e8f0;")
        self.next_version_btn = _button(core.NEXT_VERSION_LABEL, 'default', compact=True)
        self.delete_btn = _button("🗑 Delete", 'danger', "Delete this image and its figure in the chapter", compact=True)
        # a character picture (reference sheet or your own image)
        self.create_sheet_btn = _button(core.PICTURE_SHEET_LABEL, 'accent', core.PICTURE_SHEET_TIP, compact=True)
        self.regenerate_btn = _button(f"🔄 {core.REGENERATE_SHEET_LABEL}", 'accent', compact=True)
        self.regenerate_from_btn = _button(core.REGENERATE_SHEET_FROM_LABEL, 'accent', compact=True)
        self.regenerate_from_menu = QMenu(self.regenerate_from_btn)
        self.regenerate_from_menu.setStyleSheet(CARD_MENU_STYLE)
        self.regenerate_from_btn.setMenu(self.regenerate_from_menu)
        self.rename_btn = _button(f"✏ {core.RENAME_SHEET_LABEL}", 'default', compact=True)
        self.move_left_btn = _button(f"◀ {core.MOVE_LEFT_LABEL}", 'default', "Move it left on the card (Alt+←)",
                                     compact=True)
        self.move_right_btn = _button(f"{core.MOVE_RIGHT_LABEL} ▶", 'default', "Move it right on the card (Alt+→)",
                                      compact=True)
        self.delete_sheet_btn = _button(f"🗑 {core.DELETE_SHEET_LABEL}", 'danger',
                                        "Delete it (Delete key; ◀ Previous on the card brings it back)", compact=True)
        # a picture of one of a character's art versions (View versions)
        self.version_btn = _button(core.USE_VERSION_LABEL, 'accent', "Make this version the character's art",
                                   compact=True)
        self.save_btn = _button(SAVE_IMAGE_LABEL, 'default', "Save a copy of this picture (Ctrl+S)", compact=True)
        close_btn = _button("Close", compact=True)
        keys = QLabel("⌨")
        keys.setToolTip(VIEWER_HINT)
        keys.setStyleSheet("color: #8a94a3; font-size: 12pt;")
        self.chapter_buttons = (self.chapter_btn, self.fix_btn, self.regenerate_image_btn, self.delete_btn)
        self.picture_version_widgets = (self.previous_version_btn, self.picture_version_label, self.next_version_btn)
        buttons.addWidget(self.version_btn)
        self.version_btn.setFocusPolicy(Qt.NoFocus)
        self.version_btn.clicked.connect(self.use_version)
        self.sheet_buttons = (self.create_sheet_btn, self.regenerate_btn, self.regenerate_from_btn, self.rename_btn,
                              self.move_left_btn, self.move_right_btn, self.delete_sheet_btn)
        for button in self.chapter_buttons + self.sheet_buttons:
            buttons.addWidget(button)
        buttons.addStretch(1)
        for widget in self.picture_version_widgets:
            buttons.addWidget(widget)
        buttons.addWidget(self.save_btn)
        buttons.addWidget(keys)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        # the keys are the viewer's: no button takes the focus (an arrow would move it between buttons)
        for button in (self.prev_btn, self.next_btn, self.zoom_out_btn, self.fit_btn, self.actual_btn,
                       self.zoom_in_btn, self.save_btn, close_btn, self.previous_version_btn,
                       self.next_version_btn) + self.chapter_buttons + self.sheet_buttons:
            button.setFocusPolicy(Qt.NoFocus)
        self.regenerate_image_btn.clicked.connect(self.regenerate_image)
        self.previous_version_btn.clicked.connect(lambda: self.step_picture_version(-1))
        self.next_version_btn.clicked.connect(lambda: self.step_picture_version(1))

        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn.clicked.connect(lambda: self.step(1))
        self.zoom_out_btn.clicked.connect(lambda: self.zoom_by(1 / VIEWER_ZOOM_STEP))
        self.zoom_in_btn.clicked.connect(lambda: self.zoom_by(VIEWER_ZOOM_STEP))
        self.fit_btn.clicked.connect(self.fit)
        self.actual_btn.clicked.connect(lambda: self.set_zoom(1.0))
        self.chapter_btn.clicked.connect(lambda: gallery.go_to_chapter(self.image))
        self.fix_btn.clicked.connect(lambda: gallery.fix_image(self.image))
        self.delete_btn.clicked.connect(self._delete)
        self.create_sheet_btn.clicked.connect(lambda: self.sheet_action('create_sheet'))
        self.regenerate_btn.clicked.connect(lambda: self.sheet_action('regenerate'))
        self.regenerate_from_menu.triggered.connect(
            lambda action: self.sheet_action('regenerate_from', action.data()))
        self.rename_btn.clicked.connect(lambda: self.sheet_action('rename'))
        self.move_left_btn.clicked.connect(lambda: self.sheet_action('left'))
        self.move_right_btn.clicked.connect(lambda: self.sheet_action('right'))
        self.delete_sheet_btn.clicked.connect(lambda: self.sheet_action('delete'))
        self.save_btn.clicked.connect(self.save_image)
        close_btn.clicked.connect(self.close)
        self.show_image(image)
        self._fit_window(buttons)

    def _fit_window(self, buttons):
        """The window as large as the picture needs, within the screen: no empty borders around it."""
        room = QApplication.primaryScreen().availableGeometry().size() * 0.92
        around = self.layout().sizeHint() - self.scroll.sizeHint()   # what stands above and below the picture
        width = max(620, buttons.sizeHint().width() + 16)
        if self._source.isNull():
            self.resize(width, 520)
            return
        size = QSizeF(self._source.size())
        scale = min(1.0, (room.width() - 20) / size.width(), (room.height() - around.height() - 4) / size.height())
        self.resize(min(room.width(), max(width, int(size.width() * scale) + 20)),
                    min(room.height(), max(480, int(size.height() * scale) + around.height() + 4)))

    # ---- the set ------------------------------------------------------------------------------------
    @property
    def index(self):
        return next((i for i, item in enumerate(self.items) if item.id == self.image.id), 0)

    def _host_items(self, image):
        try:
            items = list(self.gallery.viewer_items(image) or ())
        except (AttributeError, RuntimeError):
            items = []
        return items or [image]

    def show_image(self, image):
        """Show ``image`` (fitted) with its set, title and actions."""
        self.image = image
        self.items = self._host_items(image)
        if not any(item.id == image.id for item in self.items):
            self.items = [image] + self.items
        self._load_source()
        self._zoom = None
        self._apply_zoom()
        self._show_details()

    def refresh_items(self):
        """The set changed (a sheet renamed, moved, redrawn or deleted): show the same picture again, or the one
        now at its place (a redrawn sheet has a new file), or close when the set is empty."""
        index, character = self.index, self.image.character
        items = self._host_items(self.image) if not self.image.is_sheet else [
            item for item in self._host_items(self.image) if os.path.isfile(item.path)]
        if self.image.is_sheet and character:
            items = [item for item in items if item.character == character] or items
        found = next((item for item in items if item.id == self.image.id), None)
        if found is None:
            items = [item for item in items if item.id != self.image.id and os.path.isfile(item.path)]
            if not items:
                self.close()
                return
            found = items[min(index, len(items) - 1)]
            self.show_image(found)
            return
        zoom = self._zoom
        self.image, self.items = found, items
        if ipc.progress_signature(found.path) != self._shown_file:
            self._load_source()
        self._zoom = zoom
        self._apply_zoom()
        self._show_details()

    def step(self, delta):
        """← / → (◀ ▶): the previous / next picture of the set (each starts fitted)."""
        target = self.index + int(delta)
        if 0 <= target < len(self.items):
            self.show_image(self.items[target])
            return True
        return False

    def character_step(self, delta):
        """↑ / ↓ (from a card): the previous / next character's first picture."""
        try:
            names = self.gallery.viewer_characters()
        except (AttributeError, RuntimeError):
            names = None
        character = self.image.character
        if not names or character not in names:
            return False
        target = names.index(character) + int(delta)
        if not 0 <= target < len(names):
            return False
        items = self.gallery.pictures.items(names[target])
        if not items:
            return False
        self.show_image(items[0])
        return True

    # ---- the picture --------------------------------------------------------------------------------
    def _load_source(self):
        self._shown_file = ipc.progress_signature(self.image.path)   # a changed file is read again (refresh_items)
        reader = QImageReader(self.image.path)
        reader.setAutoTransform(True)
        picture = reader.read()
        self._source = QPixmap.fromImage(picture) if not picture.isNull() else QPixmap()

    def fit_scale(self):
        """The scale that fits the whole picture in the window."""
        if self._source.isNull():
            return 1.0
        area = self.scroll.viewport().size()
        width, height = max(1, area.width() - 4), max(1, area.height() - 4)
        return max(VIEWER_MIN_ZOOM, min(width / self._source.width(), height / self._source.height()))

    def scale(self):
        return self.fit_scale() if self._zoom is None else self._zoom

    def fits(self):
        """Whether the whole picture is in view (the wheel then zooms; dragging has nothing to pan)."""
        if self._source.isNull():
            return True
        area = self.scroll.viewport().size()
        scale = self.scale()
        return self._source.width() * scale <= area.width() + 1 and self._source.height() * scale <= area.height() + 1

    def _apply_zoom(self):
        if self._source.isNull():
            self.picture.setPixmap(QPixmap())
            self.picture.setText("The picture cannot be read")
            self.picture.adjustSize()
            self.zoom_label.setText("")
            return
        scale = self.scale()
        size = QSize(max(1, round(self._source.width() * scale)), max(1, round(self._source.height() * scale)))
        self.picture.setPixmap(self._source.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.picture.resize(size)
        self.zoom_label.setText(("Fit · " if self._zoom is None else "") + f"{round(scale * 100)}%")
        self.picture.setCursor(Qt.ArrowCursor if self.fits() else Qt.OpenHandCursor)

    def set_zoom(self, scale, anchor=None):
        """Zoom to ``scale`` (1.0 = 100%), keeping the point under ``anchor`` (viewport position) in place."""
        if self._source.isNull():
            return
        # a small picture fitted above 800% can still be zoomed in a few steps
        scale = core.clamp_viewer_zoom(scale, self.fit_scale())
        viewport = self.scroll.viewport()
        anchor = anchor if anchor is not None else QPoint(viewport.width() // 2, viewport.height() // 2)
        hbar, vbar = self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar()
        old = self.scale()
        point = self.picture.mapFrom(viewport, anchor)   # the spot under the pointer, on the picture as shown
        spot = (point.x() / old, point.y() / old)
        self._zoom = scale
        self._apply_zoom()
        hbar.setValue(round(spot[0] * scale - anchor.x()))
        vbar.setValue(round(spot[1] * scale - anchor.y()))

    def zoom_by(self, factor, anchor=None):
        self.set_zoom(self.scale() * factor, anchor)

    def fit(self):
        """0 / double-click / Fit: the whole picture in the window."""
        self._zoom = None
        self._apply_zoom()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._zoom is None:
            QTimer.singleShot(0, self._refit)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._refit)   # the window has its size now

    def _refit(self):
        try:
            if self._zoom is None:
                self._apply_zoom()
        except RuntimeError:
            pass

    def eventFilter(self, watched, event):
        if watched is not self.scroll.viewport():
            return False
        kind = event.type()
        if kind == QEvent.Wheel:
            if event.modifiers() & Qt.ControlModifier or self.fits():
                delta = event.angleDelta().y() or event.angleDelta().x()
                if delta:
                    self.zoom_by(VIEWER_ZOOM_STEP if delta > 0 else 1 / VIEWER_ZOOM_STEP, event.position().toPoint())
                return True
            return False   # zoomed in: the wheel scrolls
        if kind == QEvent.MouseButtonDblClick:
            self.fit()
            return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton and not self.fits():
            self._drag = (event.position().toPoint(), self.scroll.horizontalScrollBar().value(),
                          self.scroll.verticalScrollBar().value())
            self.picture.setCursor(Qt.ClosedHandCursor)
            return True
        if kind == QEvent.MouseMove and self._drag is not None:
            start, h, v = self._drag
            moved = event.position().toPoint() - start
            self.scroll.horizontalScrollBar().setValue(h - moved.x())
            self.scroll.verticalScrollBar().setValue(v - moved.y())
            return True
        if kind == QEvent.MouseButtonRelease and self._drag is not None:
            self._drag = None
            self.picture.setCursor(Qt.OpenHandCursor if not self.fits() else Qt.ArrowCursor)
            return True
        return False

    def keyPressEvent(self, event):
        key, mods = event.key(), event.modifiers()
        sheet = self.image.is_sheet
        if mods & Qt.AltModifier and key in (Qt.Key_Left, Qt.Key_Right):
            if sheet:
                self.sheet_action('left' if key == Qt.Key_Left else 'right')
            event.accept()
            return
        if mods & Qt.ControlModifier and key == Qt.Key_S:
            self.save_image()
            event.accept()
            return
        handlers = {
            Qt.Key_Left: lambda: self.step(-1), Qt.Key_Right: lambda: self.step(1),
            Qt.Key_Up: lambda: self.character_step(-1), Qt.Key_Down: lambda: self.character_step(1),
            Qt.Key_Plus: lambda: self.zoom_by(VIEWER_ZOOM_STEP), Qt.Key_Equal: lambda: self.zoom_by(VIEWER_ZOOM_STEP),
            Qt.Key_Minus: lambda: self.zoom_by(1 / VIEWER_ZOOM_STEP), Qt.Key_0: self.fit,
            Qt.Key_1: lambda: self.set_zoom(1.0), Qt.Key_Escape: self.close,
            Qt.Key_Delete: (lambda: self.sheet_action('delete')) if sheet else self._delete,
        }
        handler = handlers.get(key)
        if handler is None:
            super().keyPressEvent(event)
            return
        handler()
        event.accept()

    def save_image(self):
        """**💾 Save image…** (Ctrl+S): the shown picture (:func:`save_image_as`)."""
        saved = save_image_as(self, self.image.path, self.image.file and os.path.basename(self.image.file))
        if saved:
            flash_saved(self.save_btn)
        return saved

    # ---- details and actions ------------------------------------------------------------------------
    def _show_details(self):
        image = self.image
        count = len(self.items)
        position = f" ({self.index + 1} / {count})" if count else ''
        if image.is_sheet:
            title = f"{image.character} — {image.label}{position}"
            self.info.setText(image.file)
        else:
            title = f"{image.file} - {image.caption}{position}"
            detail = [image.caption]
            if image.picture_version_text:
                detail.append(image.picture_version_text)
            if image.aspect_ratio:
                detail.append(f"Ratio {image.aspect_ratio}")
            if image.prompt:
                detail.append(image.prompt)
            self.info.setText(" | ".join(detail))
        self.setWindowTitle(title)
        self.position_label.setText(title)
        self.prev_btn.setEnabled(self.index > 0)
        self.next_btn.setEnabled(self.index < count - 1)
        self.save_btn.setEnabled(os.path.isfile(image.path))
        for button in self.chapter_buttons:   # another picture (the Art style reference) has no actions
            button.setVisible(image.is_chapter_picture)
        busy = self._busy()
        can_redraw = callable(getattr(self.gallery, 'regenerate_image', None))
        self.regenerate_image_btn.setVisible(image.is_chapter_picture and can_redraw)
        self.regenerate_image_btn.setEnabled(image.media != 'gif' and not busy)
        self.regenerate_image_btn.setToolTip(
            busy or ("A GIF is made by the video model: rebuild its chapter instead" if image.media == 'gif'
                     else core.REGENERATE_IMAGE_TIP))
        many = image.is_chapter_picture and image.picture_versions > 1
        for widget in self.picture_version_widgets:
            widget.setVisible(many)
        if many:
            self.picture_version_label.setText(image.picture_version_text)
            self.previous_version_btn.setEnabled(image.picture_version > 0 and not busy)
            self.next_version_btn.setEnabled(image.picture_version < image.picture_versions - 1 and not busy)
            self.previous_version_btn.setToolTip(f"Show v{image.picture_version} in the chapter"
                                                 if image.picture_version > 0 else "This is the first version")
            self.next_version_btn.setToolTip(f"Show v{image.picture_version + 2} in the chapter"
                                             if image.picture_version < image.picture_versions - 1
                                             else "This is the last version")
        self.version_btn.setVisible(image.is_version)
        self.version_btn.setEnabled(image.is_version and not image.current)
        if image.is_version:
            self.info.setText(f"v{image.version + 1}: {image.chapter_title}" + (" (current)" if image.current else ''))
        for button in self.sheet_buttons:
            button.setVisible(image.is_sheet)
        if image.is_sheet:
            self._show_sheet_actions()

    def _show_sheet_actions(self):
        pictures = getattr(self.gallery, 'pictures', None)
        if pictures is None:
            for button in self.sheet_buttons:
                button.setEnabled(False)
            return
        state = pictures.state(self.image.character, self.image.file)
        busy = state['busy']
        noun = "sheet" if state['drawn'] else "image"
        self.create_sheet_btn.setVisible(not state['drawn'])
        self.create_sheet_btn.setEnabled(not busy)
        self.create_sheet_btn.setToolTip(core.picture_sheet_tooltip(state))
        self.regenerate_btn.setVisible(state['drawn'])
        self.regenerate_from_btn.setVisible(state['drawn'])
        self.regenerate_btn.setEnabled(not busy)
        self.regenerate_btn.setToolTip(busy or "Draw this sheet again from the sheet it is drawn from (the first "
                                               "sheet from the art style); it keeps its name and place")
        self.regenerate_from_menu.clear()
        for rel, label in state['choices']:
            action = self.regenerate_from_menu.addAction(label)
            action.setData(rel)
        self.regenerate_from_btn.setEnabled(bool(state['choices']) and not busy)
        self.regenerate_from_btn.setToolTip(core.regenerate_from_tooltip(state))
        self.rename_btn.setText(f"✏ Rename {noun}…")
        self.rename_btn.setEnabled(not busy)
        self.move_left_btn.setEnabled(state['can_left'] and not busy)
        self.move_right_btn.setEnabled(state['can_right'] and not busy)
        self.delete_sheet_btn.setText(f"🗑 Delete {noun}…")
        self.delete_sheet_btn.setEnabled(not busy)

    def sheet_action(self, what, argument=None):
        """A character picture's action (:func:`run_picture_action`); the viewer then shows the set again."""
        if not self.image.is_sheet:
            return None
        pictures = getattr(self.gallery, 'pictures', None)
        if pictures is None:
            return None
        result = run_picture_action(pictures, self.image.character, self.image.file, what, argument, anchor=self)
        try:
            self.refresh_items()
        except RuntimeError:
            pass
        return result

    def _busy(self):
        """Why a job cannot start now ('' = it can): another Interactive Images job (or a translation) runs."""
        owner = getattr(self.gallery, 'owner', None)
        if owner is None:
            return ''
        try:
            return _refuse_start(owner) or ''
        except Exception:
            return ''

    def regenerate_image(self):
        """**🔄 Regenerate image** (the gallery's job): the picture is drawn again; the old one is kept as a
        version and the viewer shows the new one when it is done."""
        redraw = getattr(self.gallery, 'regenerate_image', None)
        if not self.image.is_chapter_picture or not callable(redraw):
            return False
        started = redraw(self.image)
        try:
            self._show_details()
        except RuntimeError:
            pass
        return started

    def step_picture_version(self, delta):
        """◀ Previous / Next ▶ of a regenerated chapter picture (the gallery's)."""
        step = getattr(self.gallery, 'step_picture_version', None)
        if not self.image.is_chapter_picture or not callable(step):
            return None
        return step(self.image, delta)

    def use_version(self):
        """**✔ Use this version**: the shown picture's version becomes its character's art (the gallery's)."""
        use = getattr(self.gallery, 'use_version', None)
        if not self.image.is_version or self.image.current or not callable(use):
            return None
        result = use(self.image)
        try:
            self.refresh_items()
        except RuntimeError:
            pass
        return result

    def _delete(self):
        """Delete a chapter picture (the gallery's question); the next picture of the set is shown."""
        if self.image.is_sheet:
            return self.sheet_action('delete')
        if not self.image.is_chapter_picture:
            return False   # another picture (the Art style reference): nothing to delete here
        index = self.index
        if self.gallery.delete_images([self.image]):
            self.deleted.emit(self.image.id)
            items = [item for item in self._host_items(self.image) if item.id != self.image.id
                     and os.path.isfile(item.path)]
            if not items:
                self.close()
                return True
            self.show_image(items[min(index, len(items) - 1)])
            return True
        return False


FIX_MENU_ACTION = "Fix this image…"
FIX_TOOLTIP = ("Send this picture back to the image model with a fix text (hands, faces, anatomy…) and replace it "
               "with the result")
FIX_SAVE_TOOLTIP = "Save the text below as one of your presets"
FIX_KEEP_TOOLTIP = "Keep the text below as this preset's text (a built-in one keeps your text until Reset to default)"


class FixImageDialog(QDialog):
    """Fix this image (or several: Fix selected): a preset dropdown (the built-in fixes, then your own), the editable text it fills in, and
    Fix / Cancel / 💾 Save / 💾 Save as preset / Reset to default. The text in the box is the whole request text; the
    picture goes with it. Every preset is editable in place: 💾 Save (and Fix) keep the text as the preset's text, a
    built-in one as your edit until Reset to default puts its own text back."""

    def __init__(self, owner, output_dir, image, parent=None, *, client_factory=None, left_out=0):
        super().__init__(parent)
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        image = images[0]
        self.images, self.left_out = images, left_out   # left out: ticked pictures that cannot be redrawn
        self.owner = owner
        self.output_dir = output_dir
        self.image = image
        self.client_factory = client_factory
        self.file = os.path.basename(str(getattr(image, 'file', image)))
        caption = getattr(image, 'caption', '')
        many = len(images) > 1
        self.setWindowTitle(f"Fix {len(images)} images" if many else f"Fix this image - {self.file}")
        self.setObjectName("interactive_fix_image_dialog")
        self.setStyleSheet(DIALOG_STYLE)
        self._wrapped_tooltips = install_wrapped_tooltips(self)   # long plain tooltips wrap (also the ones set later)
        self.resize(640, 380)
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.thumb = QLabel()
        self.thumb.setFixedSize(132, 132)
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setStyleSheet("background-color: #2a2d33; border-radius: 4px;")
        pixmap = _portrait(os.path.join(core.interactive_dir(output_dir), self.file), (128, 128))
        if pixmap is not None:
            self.thumb.setPixmap(pixmap)
        top.addWidget(self.thumb, 0, Qt.AlignTop)
        side = QVBoxLayout()
        title = QLabel(f"<b>{len(images)} pictures</b> &nbsp;·&nbsp; fixed at the same time, each with the text below"
                       + (f" &nbsp;·&nbsp; {left_out_text(left_out)}" if left_out else '') if many else
                       f"<b>{self.file}</b>" + (f" &nbsp;·&nbsp; {caption}" if caption else ''))
        title.setWordWrap(many)
        title.setToolTip('\n'.join(os.path.basename(str(getattr(one, 'file', one))) for one in images) if many else '')
        title.setTextFormat(Qt.RichText)
        side.addWidget(title)
        row = QHBoxLayout()
        row.addWidget(QLabel("Preset:"))
        self.combo = _house_combo(QComboBox())
        self.combo.setMinimumWidth(240)
        row.addWidget(self.combo, 1)
        self.keep_btn = _button("💾 Save", 'primary', FIX_KEEP_TOOLTIP)
        self.save_btn = _button("💾 Save as preset…", 'primary', FIX_SAVE_TOOLTIP)
        self.reset_btn = _button(core.FIX_RESET_LABEL, 'default', core.FIX_RESET_TOOLTIP)
        self.delete_btn = _button("🗑", 'danger', "Delete this preset of yours")
        row.addWidget(self.keep_btn)
        row.addWidget(self.save_btn)
        row.addWidget(self.reset_btn)
        row.addWidget(self.delete_btn)
        side.addLayout(row)
        info = QLabel("The text below is the whole request; the picture is sent with it and replaced by the "
                      "result. {reference_list} also sends the character references the picture was drawn with.")
        info.setWordWrap(True)
        info.setStyleSheet("color: #a0aec0; font-size: 9pt;")
        side.addWidget(info)
        side.addStretch(1)
        top.addLayout(side, 1)
        layout.addLayout(top)

        self.editor = QPlainTextEdit()
        layout.addWidget(self.editor, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #f6ad55; font-size: 9pt;")
        self.note.hide()
        layout.addWidget(self.note)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.fix_btn = _button("🛠 Fix", 'success', "Send the picture with this text and replace it with the result")
        self.cancel_btn = _button("Cancel")
        buttons.addWidget(self.fix_btn)
        buttons.addWidget(self.cancel_btn)
        layout.addLayout(buttons)

        self.combo.currentTextChanged.connect(self._on_select)
        self.editor.textChanged.connect(self._update_reset)
        self.keep_btn.clicked.connect(lambda: self.keep_text())
        self.reset_btn.clicked.connect(self.reset_preset)
        self.save_btn.clicked.connect(lambda: self.save_preset())
        self.delete_btn.clicked.connect(self.delete_preset)
        self.fix_btn.clicked.connect(self.fix)
        self.cancel_btn.clicked.connect(self.close)
        self._fill(core.last_fix_preset(_config(owner)))

    def _fill(self, selected):
        blocked = self.combo.blockSignals(True)
        try:
            self.combo.clear()
            self.combo.addItems(core.fix_preset_names(_config(self.owner)))
            self.combo.setCurrentIndex(max(0, self.combo.findText(selected)))
        finally:
            self.combo.blockSignals(blocked)
        self._on_select(self.combo.currentText())

    def preset_name(self):
        return self.combo.currentText()

    def text(self):
        return self.editor.toPlainText()

    def _on_select(self, name):
        self.editor.setPlainText(core.fix_preset_text(_config(self.owner), name) or '')
        self.delete_btn.setEnabled(bool(name) and not core.is_builtin_fix_preset(name))
        self._update_reset()
        self._show_note('')

    def _update_reset(self):
        """Reset to default: a built-in preset whose text (stored or in the box) is not its own."""
        name = self.preset_name()
        default = core.fix_preset_default(name)
        self.reset_btn.setVisible(default is not None)
        self.reset_btn.setEnabled(default is not None and (self.text() != default
                                                            or core.is_fix_preset_edited(_config(self.owner), name)))

    def keep_text(self):
        """**💾 Save**: the text in the box becomes the preset's text (a built-in keeps it as your edit)."""
        try:
            changed = core.set_fix_preset_text(_config(self.owner), self.preset_name(), self.text())
        except ValueError as exc:
            self._show_note(str(exc))
            return False
        if changed:
            _persist(self.owner)
        self._update_reset()
        try:
            from qt_widget_helpers import flash_saved
            flash_saved(self.keep_btn)
        except Exception:
            pass
        return True

    def reset_preset(self):
        """**Reset to default**: the built-in preset gets its own text back (stored and in the box)."""
        name = self.preset_name()
        config = _config(self.owner)
        edited = core.is_fix_preset_edited(config, name)
        text = core.reset_fix_preset(config, name)
        if text is None:
            return False
        if edited:
            _persist(self.owner)
        self.editor.setPlainText(text)
        self._update_reset()
        return True

    def _show_note(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def save_preset(self, name=None):
        """Store the text as a preset of yours (asks for a name; a built-in name is refused). Returns the name."""
        if name is None:
            current = self.preset_name()
            suggestion = '' if core.is_builtin_fix_preset(current) else current
            name, ok = QInputDialog.getText(self, "Save Fix Preset", "Preset name:", text=suggestion)
            if not ok:
                return None
        config = _config(self.owner)
        try:
            name = core.save_fix_preset(config, name, self.text())
        except ValueError as exc:
            self._show_note(str(exc))
            return None
        _persist(self.owner)
        self._fill(name)
        try:
            from qt_widget_helpers import flash_saved
            flash_saved(self.save_btn)
        except Exception:
            pass
        return name

    def delete_preset(self):
        name = self.preset_name()
        if core.is_builtin_fix_preset(name):
            return False
        try:
            from review_dialog import confirm_prompt_profile_action
            if not confirm_prompt_profile_action(self, "Delete Fix Preset", f"Delete the preset '{name}'?"):
                return False
        except Exception:
            pass
        core.delete_fix_preset(_config(self.owner), name)
        _persist(self.owner)
        self._fill(core.last_fix_preset(_config(self.owner)))
        return True

    def fix(self):
        """Start the fix job with the text as it is now; the window closes when it starts."""
        text = self.text()
        if not text.strip():
            self._show_note("Write what to fix first.")
            return False
        refused = _refuse_start(self.owner)
        if refused:
            self._show_note(refused)
            return False
        config = _config(self.owner)
        changed = False
        if config.get(core.FIX_LAST_PRESET_KEY) != self.preset_name():
            config[core.FIX_LAST_PRESET_KEY] = self.preset_name()
            changed = True
        try:   # the preset keeps the text it was fixed with (a built-in as your edit)
            changed = core.set_fix_preset_text(config, self.preset_name(), text) or changed
        except ValueError:
            pass
        if changed:
            _persist(self.owner)
        started = (start_redraw(self.owner, self.output_dir, self.images, text, client_factory=self.client_factory,
                                left_out=self.left_out) if len(self.images) > 1 or self.left_out else
                   start_fix(self.owner, self.output_dir, self.file, text, client_factory=self.client_factory))
        if not started:
            self._show_note("Interactive Images could not start the fix (see the log).")
            return False
        self.close()
        return True


def left_out_text(count):
    """Fix / Regenerate selected: the ticked pictures that are not redrawn."""
    return f"{count} left out (character pictures and GIFs are not redrawn here)" if count else ''


def open_fix_dialog(owner, output_dir, image, anchor=None, *, client_factory=None, left_out=0):
    """The Fix this image window of one picture, or of a list of them (another open one is replaced)."""
    existing = getattr(owner, '_interactive_fix_dialog', None)
    try:
        if existing is not None and existing.isVisible():
            existing.close()
    except RuntimeError:
        pass
    owner._interactive_fix_dialog = None

    def make():
        dialog = FixImageDialog(owner, output_dir, image, None, client_factory=client_factory, left_out=left_out)
        _stay_above(dialog, anchor)
        return dialog
    return toggle_window(owner, '_interactive_fix_dialog', make)


class InteractiveImagesGalleryDialog(QDialog):
    """A scrollable grid of the book's AI images; each card shows the image, its chapter and the characters
    present. Filter by character and chapter; select with ctrl / shift click or the checkboxes; Fix selected and
    Regenerate selected redraw several at the same time; Delete selected removes the images and their figures through
    the shared, text-checked delete logic.

    ``background`` (:func:`open_gallery_dialog`): the window is there at once and the book is read on a thread. It
    follows the book by itself: this window's jobs, and every 2 s what another program wrote."""

    def __init__(self, owner, output_dir, parent=None, *, confirm=True, background=False):
        super().__init__(parent)
        self.owner = owner
        self.output_dir = output_dir
        self.confirm = confirm
        self.model = None
        self.images = []
        self._background = background
        self._loaded = self._reading = self._read_again = False
        self._read_number = 0
        self._then = []           # what waits for the next read
        self._book_state = None   # the book's files as they were read last (:meth:`_poll`)
        self._glossary = (None, [])   # (path and signature, the characters' names)
        self._facts = {}          # {image id: _picture_facts}
        self._bridge = _CharacterBridge()   # its loaded signal brings a read to the GUI thread
        self._bridge.loaded.connect(self._on_read)
        self._by_id = {}
        self._viewers = []
        #: a character whose art versions the Chapter filter offers (a card's View versions; '' = none)
        self.versions_of = ''
        # the characters' pictures (Reference sheets): renamed, deleted and redrawn like on their cards
        self.pictures = BookPictures(owner, lambda: self.output_dir, self)
        self.setWindowTitle("Interactive Images Gallery")
        self.setStyleSheet(DIALOG_STYLE)
        self._wrapped_tooltips = install_wrapped_tooltips(self)   # long plain tooltips wrap (also the ones set later)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.62), int(screen.height() * 0.78))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        filters = QHBoxLayout()
        filters.addWidget(QLabel("Character:"))
        self.character_combo = _house_combo(QComboBox())
        self.character_combo.setMinimumWidth(180)
        filters.addWidget(self.character_combo)
        filters.addWidget(QLabel("Chapter:"))
        self.chapter_combo = _house_combo(QComboBox())
        self.chapter_combo.setMinimumWidth(200)
        filters.addWidget(self.chapter_combo)
        filters.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setStyleSheet("color: #a0aec0;")
        filters.addWidget(self.count_label)
        layout.addLayout(filters)

        self.list = _PictureGrid()
        layout.addWidget(self.list, 1)
        self.loading_view = HalgakosLoadingWidget("Loading pictures…")
        layout.addWidget(self.loading_view, 1)
        self.list.setVisible(not background)
        self.loading_view.setVisible(background)

        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #f6ad55; font-size: 9pt;")
        self.note.hide()
        layout.addWidget(self.note)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.all_btn = _button("Select all", 'default', compact=True)
        self.none_btn = _button("Select none", 'default', compact=True)
        self.view_btn = _button("🔍 Open full size", 'info', "Open the highlighted image at full size", compact=True)
        self.chapter_btn = _button("📄 Go to chapter", 'info', "Open the highlighted image's chapter", compact=True)
        self.fix_btn = _button("🛠 Fix selected…", 'accent', compact=True)
        self.regenerate_btn = _button("🔄 Regenerate selected", 'accent', compact=True)
        self.delete_btn = _button("🗑 Delete selected", 'danger',
                                  "Delete the ticked / highlighted images and their figures in the chapters", compact=True)
        # a character's art versions (View versions): the highlighted picture's version becomes the card's art
        self.use_version_btn = _button(core.USE_VERSION_LABEL, 'accent',
                                       "Make the highlighted picture's version this character's art", compact=True)
        self.use_version_btn.hide()
        close_btn = _button("Close", compact=True)
        for button in (self.all_btn, self.none_btn, self.view_btn, self.chapter_btn, self.use_version_btn,
                       self.fix_btn, self.regenerate_btn, self.delete_btn):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        self.character_combo.currentIndexChanged.connect(lambda _i: self.render())
        self.chapter_combo.currentIndexChanged.connect(lambda _i: self.render())
        self.list.itemChanged.connect(lambda _item: self._update_buttons())
        self.list.itemSelectionChanged.connect(self._update_buttons)
        self.list.itemDoubleClicked.connect(lambda item: self.open_viewer(self._image_for(item)))
        # right-click a card: Fix this image (and the card's other actions)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        bridge = run_bridge(owner)
        bridge.fix_finished.connect(self._on_fix_finished)
        bridge.picture_ready.connect(self._on_picture_ready)
        # the other jobs (Build, Generate references) write pictures too
        bridge.progress.connect(self._on_job_wrote)
        bridge.finished.connect(self._on_job_wrote)
        bridge.state_changed.connect(self._on_run_state)
        self.client_factory = None   # tests: the fix job's client factory
        self.all_btn.clicked.connect(self.select_all)
        self.none_btn.clicked.connect(self.select_none)
        self.view_btn.clicked.connect(lambda: self.open_viewer(self._current_image()))
        self.chapter_btn.clicked.connect(lambda: self.go_to_chapter(self._current_image()))
        self.use_version_btn.clicked.connect(lambda: self.use_version(self._current_image()))
        self.delete_btn.clicked.connect(self.delete_selected)
        self.fix_btn.clicked.connect(self.fix_selected)
        self.regenerate_btn.clicked.connect(self.regenerate_selected)
        close_btn.clicked.connect(self.close)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(2000)
        self._poll_timer.timeout.connect(self._poll)
        if background:
            self._update_buttons()
            self._poll_timer.start()
        self.reload()
        self._on_run_state()   # a job that was already running when the gallery opened

    # ---- data -----------------------------------------------------------------------------------
    def reload(self, then=None):
        """Read the book again and show it (filters, grid, open viewers). ``then()`` runs after it. A read that is
        asked for while one runs follows it."""
        if then is not None:
            self._then.append(then)
        if not self._background:
            self._show_read(self._reader()())
        elif self._reading:
            self._read_again = True
        else:
            self._read()

    def _read(self):
        self._reading, self._read_again = True, False
        self._read_number += 1
        number, bridge, read = self._read_number, self._bridge, self._reader()

        def work():
            try:
                found = read()
            except Exception as exc:
                found = exc
            try:
                bridge.loaded.emit(number, found)
            except RuntimeError:   # the window is gone
                pass
        threading.Thread(target=work, name='interactive-images-gallery', daemon=True).start()

    def _on_read(self, number, found):
        if number != self._read_number:
            return
        self._reading = False
        if isinstance(found, Exception):
            _log(self.owner, f"⚠️ Interactive Images: the gallery could not be read: {found}")
            self._show_note(f"The pictures could not be read: {found}")
            self.loading_view.hide()
            self.list.show()
            return
        self._show_read(found)

    def ensure_loaded(self):
        """Finish a background read now instead of waiting for it."""
        if self._reading or not self._loaded:
            self._read_number += 1   # what the thread still brings is ignored
            self._reading, self._read_again, self.model = False, False, None
            self._show_read(self._reader()())

    def fully_loaded(self):
        """Every picture of the list is read (or cannot be read)."""
        return self._loaded and not self._reading and not any(
            self.list.waiting(self.list.item(row)) for row in range(self.list.count()))

    def _book_files(self):
        return tuple(ipc.progress_signature(path) for path in (
            core.progress_path(self.output_dir), core.references_path(self.output_dir)))

    def _reader(self):
        """A callable (any thread may call it) that reads all the gallery shows. The settings are read now."""
        output_dir, versions_of, model, glossary = self.output_dir, self.versions_of, self.model, self._glossary
        find_glossary, config = core.book_glossary_lookup(output_dir, self.owner), dict(_config(self.owner))
        rules, ratio = ipc.glossary_skip_rules(config, self.owner), _screen_ratio()

        def read():
            state = self._book_files()
            book = model
            if book is None:
                book = ipc.open_progress(output_dir, rules)
            else:
                ipc.reload_progress(book)
            refs = core.load_references(output_dir)
            sheets = ipc.gallery_reference_sheets(output_dir, refs)
            versions = ipc.gallery_art_versions(output_dir, versions_of, refs) if versions_of else []
            images = ipc.gallery_images(book) + sheets + versions
            path = find_glossary()
            known = (path, ipc.glossary_signature(path, config))
            names = glossary if known == glossary[0] else (known, core.character_names(
                core.load_glossary_entries(output_dir, path, config=config) if path else []))
            facts = {image.id: _picture_facts(image.path, ratio) for image in images}
            return {'state': state, 'model': book, 'images': images, 'sheets': bool(sheets), 'glossary': names,
                    'facts': facts, 'versions_of': versions_of}
        return read

    def _show_read(self, found):
        first, self._loaded = not self._loaded, True
        self._book_state, self.model, self._glossary = found['state'], found['model'], found['glossary']
        self.images, self._facts = found['images'], found['facts']
        self._by_id = {image.id: image for image in self.images}
        self._fill_combo(self.character_combo, [(ALL_CHARACTERS, '')] +
                         [(name, name) for name in ipc.gallery_characters(self.images, self._glossary[1])])
        # "All chapters" is the chapter pictures; the characters' pictures are their own item, and so are the
        # versions of the character View versions opened the gallery on
        self._fill_combo(self.chapter_combo, [(ALL_CHAPTERS, '')] +
                         [(label, key) for key, label in ipc.gallery_chapters(self.images)] +
                         ([(ipc.GALLERY_SHEETS_LABEL, ipc.GALLERY_SHEETS_KEY)] if found['sheets'] else []) +
                         ([(ipc.gallery_versions_label(found['versions_of']),
                            ipc.gallery_versions_key(found['versions_of']))] if found['versions_of'] else []))
        if first:
            self.loading_view.hide()
            self.list.show()
        self.render()
        for viewer in list(self._viewers):
            try:
                viewer.refresh_items()
            except RuntimeError:
                pass
        if self._read_again:
            self._read()
        else:
            waiting, self._then = self._then, []
            for then in waiting:
                then()

    def _poll(self):
        """Every 2 s: another program (or another window's job) wrote pictures into this book."""
        if self.isVisible() and self._loaded and not self._reading and self._book_files() != self._book_state:
            self.reload()

    def _on_job_wrote(self, output_dir, _what=None, _status=None):
        if _same_dir(output_dir, self.output_dir):
            self.reload()

    def viewer_items(self, image):
        """The viewer's set: the gallery's current (filtered) list."""
        items = self.visible_images()
        return items if any(item.id == image.id for item in items) else [image]

    def viewer_characters(self):
        return None   # ↑ / ↓ go from character to character only from a card

    def show_versions(self, name):
        """**View versions** of a card: the Chapter filter on ``name``'s art versions (every character)."""
        self.versions_of = core._norm_space(name)

        def choose():
            self.character_combo.setCurrentIndex(0)
            index = self.chapter_combo.findData(ipc.gallery_versions_key(self.versions_of))
            if index >= 0:
                self.chapter_combo.setCurrentIndex(index)
        self.reload(choose)
        return self

    def use_version(self, image):
        """**✔ Use this version**: ``image``'s version becomes its character's art (the card follows)."""
        if image is None or not image.is_version or image.current:
            return None
        busy = self.pictures.busy()
        if busy:
            self._show_note(busy)
            return None
        done = self.pictures.use_version(image.character, image.version)
        self.reload()
        return done

    @staticmethod
    def _fill_combo(combo, rows):
        current = combo.currentData()
        blocked = combo.blockSignals(True)
        try:
            combo.clear()
            for label, data in rows:
                combo.addItem(label, data)
            index = combo.findData(current) if current else 0
            combo.setCurrentIndex(max(0, index))
        finally:
            combo.blockSignals(blocked)

    def visible_images(self):
        return ipc.gallery_filter(self.images, self.character_combo.currentData() or '',
                                  self.chapter_combo.currentData() or '')

    def render(self):
        """Show the filtered pictures: the cards that stay keep their place, tick and highlight."""
        images, grid = self.visible_images(), self.list
        blocked = grid.blockSignals(True)
        try:
            if [image.id for image in images] != [grid.item(row).data(Qt.UserRole) for row in range(grid.count())]:
                ticked, chosen = set(), set()
                for row in range(grid.count()):
                    item = grid.item(row)
                    if item.checkState() == Qt.Checked:
                        ticked.add(item.data(Qt.UserRole))
                    if item.isSelected():
                        chosen.add(item.data(Qt.UserRole))
                current = grid.currentItem().data(Qt.UserRole) if grid.currentItem() is not None else None
                place = grid.verticalScrollBar().value()
                grid.clear()
                for image in images:
                    item = QListWidgetItem()
                    item.setData(Qt.UserRole, image.id)
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if image.id in ticked else Qt.Unchecked)
                    grid.addItem(item)
                    if image.id == current:
                        grid.setCurrentItem(item, QItemSelectionModel.NoUpdate)
                    if image.id in chosen:
                        item.setSelected(True)
                if place:
                    grid.doItemsLayout()
                    grid.verticalScrollBar().setValue(place)
            for row, image in enumerate(images):
                item = grid.item(row)
                item.setText(image.caption)
                item.setToolTip(f"{image.file}\n{image.prompt}" if image.prompt else image.file)
                grid.set_picture(item, self._facts.get(image.id, (None, 0.75)),
                                 ' '.join(filter(None, ("GIF" if image.media == 'gif' else '', image.picture_version_text))))
        finally:
            grid.blockSignals(blocked)
        self._update_buttons()

    # ---- selection --------------------------------------------------------------------------------
    def _image_for(self, item):
        return self._by_id.get(item.data(Qt.UserRole)) if item is not None else None

    def _current_image(self):
        selected = self.selected_images()
        if selected:
            return selected[0]
        return self._image_for(self.list.currentItem())

    def selected_ids(self):
        """Ticked or highlighted images (ctrl / shift click highlights, the checkbox ticks)."""
        ids = []
        for index in range(self.list.count()):
            item = self.list.item(index)
            if item.checkState() == Qt.Checked or item.isSelected():
                ids.append(item.data(Qt.UserRole))
        return ids

    def selected_images(self):
        return [self._by_id[i] for i in self.selected_ids() if i in self._by_id]

    def select_all(self):
        blocked = self.list.blockSignals(True)
        try:
            for index in range(self.list.count()):
                self.list.item(index).setCheckState(Qt.Checked)
        finally:
            self.list.blockSignals(blocked)
        self._update_buttons()

    def select_none(self):
        blocked = self.list.blockSignals(True)
        try:
            for index in range(self.list.count()):
                item = self.list.item(index)
                item.setCheckState(Qt.Unchecked)
                item.setSelected(False)
        finally:
            self.list.blockSignals(blocked)
        self._update_buttons()

    def _update_buttons(self):
        count = len(self.selected_ids())
        self.count_label.setText(f"{self.list.count()} of {len(self.images)} images | {count} selected")
        # a version's pictures are never deleted here
        self.delete_btn.setEnabled(any(not image.is_version for image in self.selected_images()))
        self.view_btn.setEnabled(count > 0 or self.list.currentItem() is not None)
        current = self._current_image()
        sheet = current is not None and not current.is_chapter_picture
        version = current is not None and current.is_version
        self.use_version_btn.setVisible(bool(self.versions_of))
        self.use_version_btn.setEnabled(version and not current.current)
        self.use_version_btn.setToolTip("This is the current version" if version and current.current else
                                        "Make the highlighted picture's version this character's art")
        self.chapter_btn.setEnabled(self.view_btn.isEnabled() and not sheet)
        self.chapter_btn.setToolTip(ipc.GALLERY_SHEET_NO_CHAPTER if sheet else "Open the highlighted image's chapter")
        self.delete_btn.setText(f"🗑 Delete selected ({count})" if count else "🗑 Delete selected")
        images, left_out = self.redraw_targets()
        refused = _refuse_start(self.owner)
        number, left = f" ({len(images)})" if images else '', left_out_text(left_out)
        self.fix_btn.setText(f"🛠 Fix selected{number}…")
        self.regenerate_btn.setText(f"🔄 Regenerate selected{number}")
        for button, what in ((self.fix_btn, "Send the selected pictures back to the image model with one fix text, "
                                            "several at the same time"),
                             (self.regenerate_btn, "Draw the selected pictures again, several at the same time (the old "
                                                   "ones are kept as versions)")):
            button.setEnabled(bool(images) and not refused)
            button.setToolTip(refused or what + (f"; {left}" if left else ''))

    # ---- actions ------------------------------------------------------------------------------------
    def go_to_chapter(self, image):
        if image is None or not image.is_chapter_picture:   # a reference sheet (or a version's picture) has none
            return False
        return open_path(os.path.join(self.output_dir, image.key))

    def open_viewer(self, image):
        if image is None:
            return None
        viewer = ImageViewerDialog(self, image, self)
        viewer.setAttribute(Qt.WA_DeleteOnClose, True)
        viewer.destroyed.connect(lambda *_a, v=viewer: self._viewers.remove(v) if v in self._viewers else None)
        self._viewers.append(viewer)
        viewer.show()
        return viewer

    def delete_selected(self):
        return self.delete_images(self.selected_images())

    # ---- Fix this image -------------------------------------------------------------------------------
    def context_menu_for(self, image):
        """The right-click menu of one card: ``(menu, {action: name})``."""
        try:
            from qt_widget_helpers import CONTEXT_MENU_STYLE
        except Exception:
            CONTEXT_MENU_STYLE = ''
        menu = QMenu(self)
        menu.setStyleSheet(CONTEXT_MENU_STYLE)
        menu.setToolTipsVisible(True)
        actions = {}
        if image.is_version:   # a picture of one of a character's art versions
            use = menu.addAction(core.USE_VERSION_LABEL)
            use.setEnabled(not image.current and not self.pictures.busy())
            actions[use] = 'use_version'
            actions[menu.addAction("🔍 Open full size")] = 'view'
            actions[menu.addAction(SAVE_IMAGE_LABEL)] = 'save'
            return menu, actions
        sheet = image.is_sheet
        fix = menu.addAction(f"🛠 {FIX_MENU_ACTION}")
        fix.setEnabled(not sheet and not _refuse_start(self.owner))
        if sheet:
            fix.setToolTip(ipc.GALLERY_SHEET_NO_FIX)
        actions[fix] = 'fix'
        redraw = menu.addAction(core.REGENERATE_IMAGE_LABEL)
        redraw.setEnabled(image.is_chapter_picture and image.media != 'gif' and not _refuse_start(self.owner))
        redraw.setToolTip(ipc.GALLERY_SHEET_NO_FIX if sheet else core.REGENERATE_IMAGE_TIP)
        actions[redraw] = 'regenerate'
        menu.addSeparator()
        actions[menu.addAction("🔍 Open full size")] = 'view'
        actions[menu.addAction(SAVE_IMAGE_LABEL)] = 'save'
        chapter = menu.addAction("📄 Go to chapter")
        chapter.setEnabled(not sheet)
        if sheet:
            chapter.setToolTip(ipc.GALLERY_SHEET_NO_CHAPTER)
        actions[chapter] = 'chapter'
        if sheet:
            rename = menu.addAction(f"✏ {core.RENAME_SHEET_LABEL}")
            rename.setEnabled(not self.pictures.busy())
            actions[rename] = 'rename'
        menu.addSeparator()
        actions[menu.addAction("🗑 Delete this image")] = 'delete'
        return menu, actions

    def _context_menu(self, pos):
        image = self._image_for(self.list.itemAt(pos))
        if image is None:
            return
        menu, actions = self.context_menu_for(image)
        chosen = menu.exec(self.list.viewport().mapToGlobal(pos))
        menu.deleteLater()
        action = actions.get(chosen) if chosen is not None else None
        if action == 'fix':
            self.fix_image(image)
        elif action == 'regenerate':
            self.regenerate_image(image)
        elif action == 'view':
            self.open_viewer(image)
        elif action == 'save':
            saved = save_image_as(self, image.path)
            if saved:
                self._show_note(f"Saved as {saved}")
        elif action == 'chapter':
            self.go_to_chapter(image)
        elif action == 'rename':
            self.pictures.rename(image.character, image.file)
        elif action == 'use_version':
            self.use_version(image)
        elif action == 'delete':
            self.delete_images([image])

    def redraw_targets(self):
        """``(the selected pictures Fix / Regenerate selected can redraw, how many are left out)``."""
        chosen = self.selected_images()
        images = [image for image in chosen if image.is_chapter_picture and image.media != 'gif']
        return images, len(chosen) - len(images)

    def fix_selected(self):
        """**🛠 Fix selected**: the Fix this image window once, its text for every selected picture."""
        images, left_out = self.redraw_targets()
        if not images:
            return None
        return open_fix_dialog(self.owner, self.output_dir, images, self, client_factory=self.client_factory,
                               left_out=left_out)

    def regenerate_selected(self):
        """**🔄 Regenerate selected**: the selected pictures are drawn again at the same time (one job)."""
        images, left_out = self.redraw_targets()
        if not images:
            return False
        left = left_out_text(left_out)
        if len(images) > 1 and self.confirm and not _ask(
                self, "Regenerate Images", f"Regenerate {len(images)} images?\nOne paid image request is sent for each; "
                "the old pictures are kept as versions." + (f"\n{left}." if left else '')):
            return False
        return start_redraw(self.owner, self.output_dir, images, client_factory=self.client_factory, left_out=left_out)

    def fix_image(self, image):
        """Open the Fix this image window of ``image`` (a reference sheet is redrawn on its card instead)."""
        if image is None or not image.is_chapter_picture:
            return None
        return open_fix_dialog(self.owner, self.output_dir, image, self, client_factory=self.client_factory)

    def regenerate_image(self, image):
        """**🔄 Regenerate image**: draw the chapter picture again from its own prompt, ratio and references (a job;
        the old picture is kept as a version). False when it cannot start (another job runs, a GIF, not a picture)."""
        if image is None or not image.is_chapter_picture or image.media == 'gif':
            return False
        return start_regenerate_image(self.owner, self.output_dir, image, client_factory=self.client_factory)

    def step_picture_version(self, image, delta):
        """◀ Previous / Next ▶ of a chapter picture: that version goes into the chapter; the cards
        and open viewers show it. Returns ``(index, count)`` or None."""
        if image is None or not image.is_chapter_picture:
            return None
        moved = ipc.step_picture_version(self.output_dir, image.file, delta)
        if moved is not None:
            self.reload()
            for viewer in list(self._viewers):
                try:
                    if viewer.image.file == image.file:
                        viewer.refresh_items()
                except RuntimeError:
                    pass
        return moved

    def _on_fix_finished(self, output_dir, result):
        """A fix, a Regenerate image or a Fix / Regenerate selected of this book ended: show the new pictures (cards
        and open viewers) or why they did not change."""
        if not _same_dir(output_dir, self.output_dir):
            return
        redraw = getattr(result, 'versions', None) is not None
        if isinstance(result, Exception):   # which job it was: the one that has just ended
            run = getattr(self.owner, '_interactive_images_run', None) or {}
            redraw = run.get('kind') == 'regenerate_image' or (run.get('kind') == 'redraw' and not run.get('fix'))
        verb = "regeneration" if redraw else "fix"
        if isinstance(result, Exception):
            self._show_note(f"The {verb} failed: {result}")
        elif hasattr(result, 'summary'):   # several pictures
            failed = [one.file for one in result.failed]
            self._show_note(result.summary() + (f". Failed: {', '.join(failed)}" if len(failed) > 1 else ''))
        elif result.stopped:
            self._show_note(f"The {verb} of {result.file} was stopped; the picture is unchanged.")
        elif result.error:
            self._show_note(f"{result.file} was not {'regenerated' if redraw else 'fixed'}: {result.error}")
        else:
            self._show_note('')
        self.reload()

    def _on_picture_ready(self, output_dir, _result):
        """One picture of a Fix / Regenerate selected is written: its card shows it now."""
        if _same_dir(output_dir, self.output_dir):
            self._on_run_state()
            self.reload()

    def _on_run_state(self):
        """While a fix (or Regenerate image) of this book runs, the note says so (Stop Translation stops it); open
        viewers grey out their chapter actions."""
        try:
            run = current_run(self.owner)
        except RuntimeError:
            return
        kind = run.get('kind') if run and _same_dir(run['output_dir'], self.output_dir) else ''
        if kind == 'fix':
            self._show_note(f"🛠 Fixing {run.get('file')}… (Stop Translation stops it)")
        elif kind == 'regenerate_image':
            self._show_note(f"🔄 Regenerating {run.get('file')}… (Stop Translation stops it)")
        elif kind == 'redraw':
            self._show_note(' · '.join(filter(None, (
                f"{'🛠 Fixing' if run['fix'] else '🔄 Regenerating'} pictures: {run['count']} of {run['total']} done… "
                "(Stop Translation stops it)", left_out_text(run['left_out'])))))
        elif self.note.text().startswith(("🛠 Fixing", "🔄 Regenerating")):
            self._show_note('')
        self._update_buttons()
        for viewer in list(self._viewers):
            try:
                viewer._show_details()
            except RuntimeError:
                pass

    def _show_note(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def delete_images(self, images):
        """Delete ``images`` after a confirmation: the shared ``delete_gallery_images`` (text-checked)."""
        # a version's pictures are never deleted here (every version is kept)
        images = [image for image in images or () if image is not None and not image.is_version]
        if not images:
            return 0
        sheets = [image for image in images if image.is_sheet]
        images = [image for image in images if not image.is_sheet]
        if sheets and self.pictures.busy():
            self._show_note(self.pictures.busy())
            return 0
        if self.confirm:
            # one question: the chapter pictures' and, for the characters' pictures, their cards' one
            questions = ([ipc.gallery_delete_confirmation(len(images))] if images else []) + (
                [core.picture_delete_confirmation([(sheet.character, sheet.label) for sheet in sheets])]
                if sheets else [])
            try:
                from review_dialog import confirm_prompt_profile_action
                if not confirm_prompt_profile_action(self, "Delete Images", "\n\n".join(questions)):
                    return 0
            except Exception:
                pass
        removed = self.pictures.delete([(sheet.character, sheet.file) for sheet in sheets], ask=False) if sheets else 0
        if not images:
            self.reload()
            return removed
        result = ipc.delete_gallery_images(self.output_dir, images)
        result.deleted += removed
        _log(self.owner, f"🗑 Interactive Images: deleted {result.deleted} image(s) from {result.chapters} chapter(s)")
        if result.skipped:
            self.note.setText(f"{len(result.skipped)} image(s) were kept: " + "; ".join(
                f"{image.file}: {reason}" for image, reason in result.skipped[:3]))
            self.note.show()
        else:
            self.note.hide()
        self.reload()
        return result.deleted


def open_gallery_dialog(owner, anchor=None, output_dir=None, versions_of=None, toggle=True):
    """The gallery window of one book (toggles: the button that opens it closes it on the second click; ``toggle``
    False only shows it). ``versions_of``: a card's View versions -- the gallery on that character's art versions."""
    existing = getattr(owner, '_interactive_gallery_dialog', None)
    try:
        if existing is not None and existing.isVisible() and \
                not _same_dir(existing.output_dir, output_dir):
            existing.close()                      # another book's gallery: replace it
            owner._interactive_gallery_dialog = None
            existing = None
        elif existing is not None and existing.isVisible() and not toggle:
            existing.raise_()
            existing.activateWindow()
            return existing.show_versions(versions_of) if versions_of else existing
    except RuntimeError:
        owner._interactive_gallery_dialog = None

    def make():
        dialog = InteractiveImagesGalleryDialog(owner, output_dir, None, background=True)
        _stay_above(dialog, anchor)
        return dialog
    dialog = toggle_window(owner, '_interactive_gallery_dialog', make)
    if dialog is not None and versions_of:
        dialog.show_versions(versions_of)
    return dialog


def open_gallery_viewer(owner, anchor=None, output_dir=None, chapter_key=''):
    """Open images (a Progress Manager row): the book's gallery filtered to the chapter ``chapter_key`` and the
    picture viewer on its first picture (the in-app viewer, never the system's), as soon as the gallery has read the
    book. Returns the gallery."""
    gallery = getattr(owner, '_interactive_gallery_dialog', None)
    try:
        same = gallery is not None and gallery.isVisible() and \
            _same_dir(gallery.output_dir, output_dir)
    except RuntimeError:
        same = False
    if same:
        gallery.raise_()
    else:
        gallery = open_gallery_dialog(owner, anchor, output_dir)
    if gallery is None:
        return None

    def show():
        index = gallery.chapter_combo.findData(chapter_key) if chapter_key else -1
        if index >= 0:
            gallery.chapter_combo.setCurrentIndex(index)
        images = gallery.visible_images()
        if images:
            gallery.open_viewer(images[0])
    gallery.reload(show)
    return gallery


# =============================================================================================
# Runs (one at a time; a worker thread with a stop event)
# =============================================================================================

class _RunBridge(QObject):
    progress = Signal(str, str, str)   # output_dir, key, status
    finished = Signal(str, object)     # output_dir, RunResult or exception
    references_finished = Signal(str, object, object)   # output_dir, ReferenceBuildResult or exception, steps
    fix_finished = Signal(str, object)     # output_dir, FixResult / RedrawResult or exception (Fix this image)
    picture_ready = Signal(str, object)    # output_dir, FixResult: one picture of a Fix / Regenerate selected
    state_changed = Signal()           # a job started / ended, or the main window's run buttons changed
    style_expanded = Signal(str, str)  # Expand Art style reference: the new picture, Your own image it was made from
    sheet_created = Signal(str)        # Create Reference sheet: the new sheet
    characters_ended = Signal(str)     # the Characters page's job ended (its window may be gone): its output_dir


def run_bridge(owner):
    bridge = getattr(owner, '_interactive_images_bridge', None)
    if bridge is None:
        bridge = _RunBridge()
        owner._interactive_images_bridge = bridge
        # a run of the Progress Manager ended (queued to the GUI thread): the window's buttons and stop state
        bridge.finished.connect(lambda *_a: job_finished(owner))
        # the same for the Characters page's job: told here, not by the page, which closing the window deletes
        # (owner 2026-12-18: "character step stopped" and Stop Translation stayed red)
        bridge.characters_ended.connect(lambda output_dir: _characters_job_ended(owner, output_dir))
        bridge.style_expanded.connect(lambda path, own: _style_expanded(owner, path, own))
        bridge.sheet_created.connect(lambda path: _sheet_created(owner, path))
    return bridge


def change_expanded_references(owner, change, select=False):
    """Change the Expanded references gallery (``change(config)``, a ``core`` function) and save it at once, whether or
    not the Characters page is open and without its Save; an open page and its gallery show it (``select``: the
    dropdown goes to Expanded reference). Returns what ``change`` gave."""
    result = change(_config(owner))
    _persist(owner)
    for editor in list(_EDITORS):
        try:
            if editor.owner is owner:
                editor.expanded_references_changed(select)
        except RuntimeError:   # being deleted
            pass
    return result


def _style_expanded(owner, path, own=''):
    """The expanded art style picture is there: it joins the gallery, in rotation, and the expanded references become
    the art style."""
    if own:
        _config(owner)[core.STYLE_REFERENCE_PATH_KEY] = own
    change_expanded_references(owner, lambda config: core.set_expanded_style_reference(config, path), select=True)


def _sheet_created(owner, path):
    """The reference sheet of your picture is there: it joins the gallery; the chosen art style stays."""
    change_expanded_references(owner, lambda config: core.add_reference_sheet(config, path))


def _characters_job_ended(owner, output_dir):
    """The Characters page's job ended: the main window's buttons, and when its window was closed meanwhile (the job
    ran on in the background) the book's open Characters page, viewers and gallery show the new pictures."""
    job_finished(owner)
    job = getattr(owner, '_interactive_images_characters_job', None)
    if output_dir and job is not None and job.get('editor') is None:
        pictures_changed(owner, output_dir)


def current_run(owner):
    run = getattr(owner, '_interactive_images_run', None)
    if run and not run.get('done') and run['thread'].is_alive():
        return run
    return None


def characters_job(owner):
    """The Characters page's job while it runs (``{'thread', 'stop', 'done', 'editor'}``), else None. Kept on the
    owner: the job outlives its window when that closes (it keeps running; ``editor`` is None then)."""
    job = getattr(owner, '_interactive_images_characters_job', None)
    if job and not job.get('done') and job['thread'].is_alive():
        return job
    return None


def references_busy(owner):
    """True while the Characters page of the settings window is generating (its own worker thread)."""
    return characters_job(owner) is not None


def busy(owner):
    """True while an Interactive Images job of this window runs: a Progress Manager run (Build or Generate
    references) or the Characters page. The main window counts it as a running process (``update_run_button``)."""
    return bool(current_run(owner) or references_busy(owner))


def other_process_running(owner):
    """True while the window runs something else (translation, glossary extraction, QA scan, EPUB / PDF): an
    Interactive Images job does not start then. The after-translation step runs inside the translation."""
    check = getattr(owner, '_is_any_process_running', None)
    if not callable(check):
        return False
    try:
        return bool(check())
    except Exception:
        return False


def _refuse_start(owner):
    """The reason a job cannot start now ('' = it can)."""
    if busy(owner):
        return "Interactive Images is already running"
    if other_process_running(owner):
        return "Another job is running (translation, glossary, QA scan or EPUB); wait for it or stop it first"
    return ''


def job_stop(owner):
    """The stop event of a new job: its Stop button, the window's Stop (``stop_requested``) and the hard Stop flags."""
    from interactive_images_runner import OwnerStop
    return OwnerStop(owner)


def begin_job(owner):
    """A job starts with nothing else running: clear the previous Stop (the window's latch and the hard Stop flags a
    stop left set, which would cancel every request at once), as a translation run does when it starts."""
    try:
        owner.stop_requested = False
        owner.graceful_stop_active = False
    except Exception:
        pass
    try:
        from stop_control import reset_for_new_run
        reset_for_new_run('translation')
    except Exception:
        pass
    notify_run_state(owner)


def job_finished(owner):
    """A job ended (GUI thread): clear its Stop once the window is idle, and refresh the window's buttons."""
    if not busy(owner) and not other_process_running(owner):
        reset = getattr(owner, '_reset_stop_flags_if_idle', None)
        if callable(reset):
            reset()
        else:
            try:
                owner.stop_requested = False
            except Exception:
                pass
            try:
                from stop_control import reset_stop_env
                reset_stop_env('translation')
                client = sys.modules.get('unified_api_client')
                if client is not None and hasattr(client, 'set_stop_flag'):
                    client.set_stop_flag(False)
            except Exception:
                pass
    notify_run_state(owner)


def notify_run_state(owner, *, from_window=False):
    """Refresh the run buttons: the main window's (unless it is the caller) and the Progress Manager / Characters
    page ones (``state_changed``)."""
    if not from_window:
        update = getattr(owner, 'update_run_button', None)
        if callable(update):
            try:
                update()
            except Exception:
                pass
    bridge = getattr(owner, '_interactive_images_bridge', None)
    if bridge is not None:
        try:
            bridge.state_changed.emit()
        except RuntimeError:
            pass


def stop_jobs(owner):
    """Set the stop of every running Interactive Images job (the Progress Manager run and the Characters page).
    True when one was running."""
    stopped = stop_run(owner)
    job = characters_job(owner)
    if job is not None:
        try:
            job['editor'].stop(log_it=not stopped)   # its page shows "Stopping…"
        except (AttributeError, RuntimeError):   # the window is gone
            job['stop'].set()
        stopped = True
    return stopped


def request_stop(owner):
    """A Stop click on an Interactive Images button. The main window's Stop when it has one (Stop Translation: the
    graceful / immediate / double-click force stop the user set, which also ends a request in flight on an
    immediate stop; it stops these jobs too), else the jobs' own stop with the hard Stop flags."""
    stop = getattr(owner, 'stop_translation', None)
    if callable(stop):
        stop()
        stop_jobs(owner)   # a no-op when the window's Stop already stopped them
        return
    stop_jobs(owner)
    try:
        from stop_control import apply_force_stop_flags
        apply_force_stop_flags()
        client = sys.modules.get('unified_api_client')
        if client is not None and hasattr(client, 'hard_cancel_all'):
            client.hard_cancel_all()
    except Exception:
        pass
    notify_run_state(owner)


def start_references(owner, output_dir, steps):
    """Generate a book's character profiles and/or reference art right now (the Progress Manager's Generate
    references button), without a translation or a chapter run. Same worker thread, Stop and guard as a run
    (it is the run of ``current_run``). ``steps`` is ('profile',), ('art',) or both. Returns False when a run or
    the Characters page is already working."""
    refused = _refuse_start(owner)
    if refused:
        _log(owner, f"⚠️ {refused}")
        return False
    from interactive_images_runner import batch_settings_from_owner, build_character_references, sync_owner_model

    steps = tuple(steps)
    bridge = run_bridge(owner)
    stop = job_stop(owner)
    sync_owner_model(owner)
    config = dict(_config(owner))
    batch = batch_settings_from_owner(owner)
    find_glossary = core.book_glossary_lookup(output_dir, owner)   # settings read here, the folder scan in work()
    skip_rules = ipc.glossary_skip_rules(config, owner)

    def work():
        try:
            glossary_path = find_glossary() or ''
            result = build_character_references(
                config, output_dir, None, steps=steps, stop_event=stop, log=lambda message: _log(owner, message),
                on_progress=lambda who, status: bridge.progress.emit(output_dir, who, status)
                if status in ('done', 'failed') else None,
                glossary_path=glossary_path, batch=batch, skip_rules=skip_rules)
        except Exception as exc:
            _log(owner, f"❌ Interactive Images characters failed: {exc}\n{traceback.format_exc()}")
            result = exc
        run['done'] = True   # before the signals: their slots see the job as ended
        bridge.finished.emit(output_dir, result)
        bridge.references_finished.emit(output_dir, result, steps)

    what = {('profile',): "profiles", ('art',): "reference art"}.get(steps, "profiles and reference art")
    _log(owner, f"👤 Interactive Images: generating the {what} of the characters…")
    thread = threading.Thread(target=work, name='interactive-images-references', daemon=True)
    run = {'thread': thread, 'stop': stop, 'output_dir': output_dir, 'kind': 'references'}
    begin_job(owner)
    owner._interactive_images_run = run
    thread.start()
    notify_run_state(owner)
    return True


def start_fix(owner, output_dir, image, prompt, *, client_factory=None):
    """Fix one picture (Gallery > Fix this image): ``interactive_images_runner.fix_image`` on a worker thread, as an
    Interactive Images job (kind ``'fix'``: Stop Translation shows, other jobs wait, Stop works). ``prompt`` is the
    request text exactly as the user left it. Returns False when something else is running."""
    refused = _refuse_start(owner)
    if refused:
        _log(owner, f"⚠️ {refused}")
        return False
    from interactive_images_runner import fix_image, owner_recompiler, sync_owner_model

    bridge = run_bridge(owner)
    stop = job_stop(owner)
    sync_owner_model(owner)
    config = dict(_config(owner))
    recompile = owner_recompiler(owner)
    name = getattr(image, 'file', image)

    def work():
        try:
            result = fix_image(config, output_dir, name, prompt, stop_event=stop,
                               log=lambda message: _log(owner, message), client_factory=client_factory,
                               recompile=recompile)
        except Exception as exc:
            _log(owner, f"❌ Interactive Images fix failed: {exc}\n{traceback.format_exc()}")
            result = exc
        run['done'] = True   # before the signals: their slots see the job as ended
        bridge.finished.emit(output_dir, result)
        bridge.fix_finished.emit(output_dir, result)

    thread = threading.Thread(target=work, name='interactive-images-fix', daemon=True)
    run = {'thread': thread, 'stop': stop, 'output_dir': output_dir, 'kind': 'fix', 'file': name}
    begin_job(owner)
    owner._interactive_images_run = run
    thread.start()
    notify_run_state(owner)
    return True


def start_regenerate_image(owner, output_dir, image, *, client_factory=None):
    """Gallery › Regenerate image: ``interactive_images_runner.regenerate_image`` on a worker thread, as an
    Interactive Images job (kind ``'regenerate_image'``: Stop Translation stops it, other jobs wait), with the
    translation's batch settings (API call delay) and the book's glossary. The old picture is kept as a version; the
    gallery's ``fix_finished`` slot shows the new one. Returns False when something else is running."""
    refused = _refuse_start(owner)
    if refused:
        _log(owner, f"⚠️ {refused}")
        return False
    from interactive_images_runner import (batch_settings_from_owner, owner_recompiler, regenerate_image,
                                           sync_owner_model)

    bridge = run_bridge(owner)
    stop = job_stop(owner)
    sync_owner_model(owner)
    config = dict(_config(owner))
    batch = batch_settings_from_owner(owner)
    recompile = owner_recompiler(owner)
    find_glossary = core.book_glossary_lookup(output_dir, owner)
    name = getattr(image, 'file', image)

    def work():
        try:
            result = regenerate_image(config, output_dir, name, stop_event=stop,
                                      log=lambda message: _log(owner, message), client_factory=client_factory,
                                      batch=batch, glossary_path=find_glossary() or '', recompile=recompile)
        except Exception as exc:
            _log(owner, f"❌ Interactive Images regenerate failed: {exc}\n{traceback.format_exc()}")
            result = exc
        run['done'] = True   # before the signals: their slots see the job as ended
        bridge.finished.emit(output_dir, result)
        bridge.fix_finished.emit(output_dir, result)

    thread = threading.Thread(target=work, name='interactive-images-regenerate-image', daemon=True)
    run = {'thread': thread, 'stop': stop, 'output_dir': output_dir, 'kind': 'regenerate_image', 'file': name}
    begin_job(owner)
    owner._interactive_images_run = run
    thread.start()
    notify_run_state(owner)
    return True


def start_redraw(owner, output_dir, images, prompt=None, *, client_factory=None, left_out=0):
    """Gallery › Fix selected (``prompt``: the text for every picture) / Regenerate selected (None):
    ``interactive_images_runner.redraw_images`` on a worker thread as one Interactive Images job (kind ``'redraw'``,
    with ``count`` of ``total`` done): the pictures are drawn in parallel, each is shown when it is written
    (``picture_ready``), and Stop ends them all. Returns False when something else is running."""
    refused = _refuse_start(owner)
    if refused:
        _log(owner, f"⚠️ {refused}")
        return False
    from interactive_images_runner import batch_settings_from_owner, owner_recompiler, redraw_images, sync_owner_model

    bridge = run_bridge(owner)
    stop = job_stop(owner)
    sync_owner_model(owner)
    config = dict(_config(owner))
    batch = batch_settings_from_owner(owner)
    recompile = owner_recompiler(owner)
    find_glossary = core.book_glossary_lookup(output_dir, owner)
    names = [getattr(image, 'file', image) for image in images]
    lock = threading.Lock()

    def ready(result):
        with lock:
            run['count'] += 1
        bridge.picture_ready.emit(output_dir, result)

    def work():
        try:
            result = redraw_images(config, output_dir, names, prompt, stop_event=stop,
                                   log=lambda message: _log(owner, message), client_factory=client_factory,
                                   batch=batch, glossary_path=find_glossary() or '', recompile=recompile,
                                   on_result=ready)
        except Exception as exc:
            _log(owner, f"❌ Interactive Images failed: {exc}\n{traceback.format_exc()}")
            result = exc
        run['done'] = True   # before the signals: their slots see the job as ended
        bridge.finished.emit(output_dir, result)
        bridge.fix_finished.emit(output_dir, result)

    thread = threading.Thread(target=work, name='interactive-images-redraw', daemon=True)
    run = {'thread': thread, 'stop': stop, 'output_dir': output_dir, 'kind': 'redraw', 'fix': prompt is not None,
           'count': 0, 'total': len(names), 'left_out': left_out}
    begin_job(owner)
    owner._interactive_images_run = run
    thread.start()
    notify_run_state(owner)
    return True


def start_run(owner, output_dir, keys=None, tts_only=False):
    """Start the Interactive Images step for one book on a worker thread. Returns False when one is running.
    ``tts_only`` runs just the narration pass (the TTS tab's Generate / Redo), kind ``'tts'``."""
    refused = _refuse_start(owner)
    if refused:
        _log(owner, f"⚠️ {refused}")
        return False
    from interactive_images_runner import (batch_settings_from_owner, owner_recompiler, run_interactive_images,
                                           run_tts_only, sync_owner_model)

    bridge = run_bridge(owner)
    stop = job_stop(owner)
    sync_owner_model(owner)   # the model and key the main window shows now, not the last saved ones
    batch = batch_settings_from_owner(owner)   # the translation's batch fields, read here on the GUI thread
    # the glossary translation uses for this book (the Load Glossary button / auto-load / Glossary Mode), also
    # resolved here: it reads the main window's controls
    glossary_path = core.find_book_glossary(output_dir, owner) or ''
    skip_rules = ipc.glossary_skip_rules(_config(owner), owner)   # the glossary's skip settings, read on this thread

    def work():
        try:
            if tts_only:
                result = run_tts_only(
                    _config(owner), output_dir, keys, log=lambda message: _log(owner, message), stop_event=stop,
                    on_progress=lambda key, status: bridge.progress.emit(output_dir, key, status),
                    recompile=owner_recompiler(owner), batch=batch)
            else:
                result = run_interactive_images(
                    _config(owner), output_dir, keys, log=lambda message: _log(owner, message), stop_event=stop,
                    on_progress=lambda key, status: bridge.progress.emit(output_dir, key, status),
                    recompile=owner_recompiler(owner), batch=batch, glossary_path=glossary_path,
                    skip_rules=skip_rules)
        except Exception as exc:
            _log(owner, f"❌ Interactive Images failed: {exc}\n{traceback.format_exc()}")
            result = exc
        run['done'] = True   # before the signal: its slots see the job as ended
        bridge.finished.emit(output_dir, result)

    thread = threading.Thread(target=work, name='interactive-images', daemon=True)
    run = {'thread': thread, 'stop': stop, 'output_dir': output_dir, 'kind': 'tts' if tts_only else 'build'}
    begin_job(owner)
    owner._interactive_images_run = run
    thread.start()
    notify_run_state(owner)
    return True


def stop_run(owner):
    """Set the stop of the Progress Manager run; True when one was running."""
    run = current_run(owner)
    if not run:
        return False
    if not run.get('stopping'):
        run['stopping'] = True
        run['stop'].set()
        _log(owner, "⏹ Interactive Images: stopping…")
        notify_run_state(owner)
    return True


# =============================================================================================
# Progress Manager tab
# =============================================================================================

def _pm_key(path):
    return os.path.normcase(os.path.abspath(str(path or '')))


class ImagesFilePanel(QWidget):
    """One book's Interactive Images progress (the PM tab page of the file in the shared dropdown)."""

    def __init__(self, owner, window, output_dir, parent=None, *, source_path=None):
        super().__init__(parent)
        self.owner = owner
        self.window_ref = window
        self.output_dir = output_dir
        self.source_path = source_path   # the source file (Build asks first when its EPUB already has pictures)
        self.model = ipc.open_progress(output_dir, ipc.glossary_skip_rules(_config(owner), owner))
        self._rows = []
        self._tts_rows = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # the switch, Image Keys and the styles dropdown (the same widget as on the main window)
        self.quick_controls = build_quick_controls(owner, self)
        layout.addWidget(self.quick_controls)

        self.stats_labels = {}
        stats = QHBoxLayout()
        stats.setContentsMargins(0, 3, 0, 3)
        self.total_label = QLabel("Total: 0 | ")
        self.total_label.setStyleSheet("font-size: 9pt;")
        stats.addWidget(self.total_label)
        for group, text, color in ipc.STAT_CHIPS:
            label = QLabel(f"{text}: 0")
            label.setStyleSheet(f"color: {color}; font-size: 9pt;")
            label.setCursor(Qt.PointingHandCursor)
            label.setToolTip("Click to select the next row with this status")
            label.mousePressEvent = self._make_cycle(ipc.STATUS_GROUPS[group])
            stats.addWidget(label)
            if group != ipc.STAT_CHIPS[-1][0]:
                stats.addWidget(QLabel("|"))
            self.stats_labels[group] = (label, text)
        stats.addStretch(1)
        layout.addLayout(stats)

        self.list = QListWidget()
        try:
            owner._apply_compact_inline_list_style(self.list, QFont('Courier', 10))
        except Exception:
            self.list.setFont(QFont('Courier', 10))
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        self.list.itemDoubleClicked.connect(lambda item: self._show_plan([self._row_for(item)]))
        # the image / GIF rows keep their own tab; the narration (TTS) rows, stats and actions have a separate one
        self.tabs = QTabWidget()
        self.tabs.addTab(self.list, "🖼 Images")
        self.tabs.addTab(self._build_tts_tab(), "🔊 TTS")
        layout.addWidget(self.tabs, 1)

        path_row = QHBoxLayout()
        self.path_label = QLabel(f"📁 {core.interactive_dir(output_dir)}")
        self.path_label.setStyleSheet("color: #666; font-size: 8pt;")
        self.path_label.setWordWrap(True)
        path_row.addWidget(self.path_label, 1)
        open_folder = _button("📂 Open Folder", 'default')
        open_folder.clicked.connect(lambda: self._open_path(core.interactive_dir(self.output_dir), make=True))
        path_row.addWidget(open_folder)
        layout.addLayout(path_row)

        actions = QHBoxLayout()
        self.build_btn = _button("▶ Build pending", 'success', "Plan, draw and insert images for chapters that need it")
        # Generate references: profiles / reference art on their own, no translation or chapter run needed (to
        # review them first); the label runs the default choice (set_reference_default), the ▾ the other two
        # owner 2026-12-06: no menu; a click writes the missing profiles and draws the missing reference art
        self.references_split = ReferenceSplitButton("👤 Generate references", 'accent', default='both', up=True,
                                                     menu=False)
        # while a run of this book goes, the button that started it is its Stop
        self.build_stop = RunStopButton(self.build_btn, 'success', "⏹ Stop building")
        settings_btn = _button("⚙ Settings", 'default', "Interactive Images settings and this book's references")
        characters_btn = _button("👤 Characters", 'accent',
                                 "Each character's profile and reference art (made from the glossary and the translated "
                                 "chapters), and how they are picked")
        styles_btn = _button("🎨 Styles", 'info', "Interactive styles and the preview")
        gallery_btn = _button("🖼 Gallery", 'accent', "Browse this book's images; delete them with multi-selection")
        try:
            from Retranslation_GUI import AnimatedRefreshButton
            self.refresh_btn = AnimatedRefreshButton("  Refresh")
        except Exception:
            self.refresh_btn = QPushButton("  Refresh")
        self.build_btn.clicked.connect(self._build_clicked)
        self.references_split.triggered.connect(self._generate_references)
        self.references_split.stop_clicked.connect(lambda: request_stop(self.owner))
        settings_btn.clicked.connect(lambda: _open_with_feedback(
            settings_btn, self.owner, '_interactive_images_dialog',
            lambda: open_settings_dialog(self.owner, self, self.output_dir)))
        characters_btn.clicked.connect(lambda: _open_with_feedback(
            characters_btn, self.owner, None,
            lambda: open_settings_dialog(self.owner, self, self.output_dir, focus='characters')))
        self.settings_btn = settings_btn
        self.characters_btn = characters_btn
        styles_btn.clicked.connect(lambda: _open_with_feedback(
            styles_btn, self.owner, '_interactive_styles_dialog',
            lambda: open_styles_dialog(self.owner, self, self.output_dir)))
        gallery_btn.clicked.connect(lambda: _open_with_feedback(
            gallery_btn, self.owner, '_interactive_gallery_dialog',
            lambda: open_gallery_dialog(self.owner, self, self.output_dir)))
        self.gallery_btn = gallery_btn
        self.refresh_btn.clicked.connect(self.full_refresh)
        actions.setSpacing(6)
        for button in (self.build_btn, self.references_split, settings_btn, characters_btn, styles_btn,
                       gallery_btn, self.refresh_btn):
            button.setFixedHeight(30)
        # run controls | settings and viewers | refresh at the right edge
        actions.addWidget(self.build_btn)
        actions.addWidget(self.references_split)
        actions.addSpacing(14)
        for button in (settings_btn, characters_btn, styles_btn, gallery_btn):
            actions.addWidget(button)
        actions.addStretch(1)
        actions.addWidget(self.refresh_btn)
        layout.addLayout(actions)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        try:
            from progress_core import _PROGRESS_WATCH_DEBOUNCE_MS
        except Exception:
            _PROGRESS_WATCH_DEBOUNCE_MS = 500
        self._debounce.setInterval(_PROGRESS_WATCH_DEBOUNCE_MS)
        self._debounce.timeout.connect(self.refresh)
        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self._on_watch)
        self.watcher.directoryChanged.connect(self._on_watch)
        self._watch()
        self._signature = None
        bridge = run_bridge(owner)
        bridge.progress.connect(self._on_run_progress)
        bridge.finished.connect(self._on_run_finished)
        bridge.references_finished.connect(self._on_references_finished)
        bridge.state_changed.connect(self._update_buttons)
        self.refresh(force=True)
        self._update_buttons()

    # ---- refresh --------------------------------------------------------------------------------
    def _watch(self):
        paths = [core.progress_path(self.output_dir), os.path.join(self.output_dir, 'translation_progress.json'),
                 core.interactive_dir(self.output_dir)]
        present = [p for p in paths if os.path.exists(p)]
        missing = [p for p in present if p not in self.watcher.files() + self.watcher.directories()]
        if missing:
            self.watcher.addPaths(missing)

    def _on_watch(self, *_args):
        if self.isVisible():
            self._debounce.start()

    def _row_for(self, item):
        index = self.list.row(item)
        return self._rows[index] if 0 <= index < len(self._rows) else None

    def refresh(self, force=False):
        if ipc.follow_skip_range(self.model, _config(self.owner)):
            force = True   # the skip range changed: other chapters are left out
        signature = ipc.book_signature(self.output_dir)
        if not force and signature == self._signature:
            return
        self._signature = signature
        self._watch()
        ipc.reload_progress(self.model)
        rows = ipc.image_rows(self.model)
        selected = {self._rows[self.list.row(i)].key for i in self.list.selectedItems()
                    if 0 <= self.list.row(i) < len(self._rows)}
        if [r.key for r in rows] != [r.key for r in self._rows]:
            self.list.clear()
            for row in rows:
                item = QListWidgetItem(row.display)
                try:
                    self.owner._set_compact_inline_item_size(self.list, item)
                except Exception:
                    pass
                self.list.addItem(item)
        for index, row in enumerate(rows):
            item = self.list.item(index)
            if item.text() != row.display:
                item.setText(row.display)
            item.setForeground(QColor(row.color))
            item.setData(Qt.UserRole, row.status)
            item.setToolTip((f"{ipc.MEDIA_NAMES[row.media]}: " if row.media else '')
                            + (row.error or ipc.STATUS_LABELS.get(row.status, row.status)))
            item.setSelected(row.key in selected)
        self._rows = rows
        stats = ipc.image_stats(self.model, rows)
        self.total_label.setText(f"Total: {stats['total']} | {ipc.MEDIA_ICONS['image']} Images: "
                                 f"{stats['still_images']} | {ipc.MEDIA_ICONS['gif']} GIFs: {stats['gifs']} | ")
        for group, (label, text) in self.stats_labels.items():
            label.setText(f"{text}: {stats.get(group, 0)}")
        self.stats = stats
        self._refresh_tts()
        callback = getattr(self, 'on_stats', None)
        if callable(callback):
            callback(self, stats)

    def full_refresh(self):
        try:
            self.refresh_btn.start_animation()
        except Exception:
            pass
        self.refresh(force=True)
        QTimer.singleShot(800, lambda: self._finish_refresh_animation())

    def _finish_refresh_animation(self):
        try:
            self.refresh_btn.stop_animation()
        except Exception:
            pass

    def _make_cycle(self, statuses):
        statuses = set(statuses)

        def handler(_event=None):
            indices = [i for i in range(self.list.count()) if self.list.item(i).data(Qt.UserRole) in statuses]
            if not indices:
                return
            current = self.list.currentRow()
            nxt = next((i for i in indices if i > current), indices[0])
            self.list.setCurrentRow(nxt, QItemSelectionModel.ClearAndSelect)
            self.list.scrollToItem(self.list.item(nxt), QListWidget.PositionAtCenter)
        return handler

    # ---- runs -----------------------------------------------------------------------------------
    def _update_buttons(self):
        """Idle: Build pending and Generate references start a job (when nothing else of the window runs). While a
        job of this book runs, the button that started it is its Stop and the other one waits."""
        try:
            run = current_run(self.owner)
        except RuntimeError:   # the panel is gone
            return
        running_here = bool(run and _pm_key(run['output_dir']) == _pm_key(self.output_dir))
        references_here = running_here and run.get('kind') == 'references'
        build_here = running_here and run.get('kind') not in (   # the gallery's jobs stop from the main window
            'references', 'fix', 'regenerate_image', 'redraw', 'tts')
        tts_here = running_here and run.get('kind') == 'tts'
        stopping = bool(running_here and run.get('stopping'))
        idle = run is None and not references_busy(self.owner) and not other_process_running(self.owner)
        self.build_stop.set_running(build_here, stopping)
        self.references_split.set_running(references_here, stopping)
        if not build_here:
            self.build_btn.setEnabled(idle)
        if not references_here:
            self.references_split.setEnabled(idle)
        self._update_tts_buttons(idle, tts_here, stopping)
        self.set_reference_default()

    def _build_clicked(self):
        if self.build_stop.running:
            request_stop(self.owner)
            return
        self.refresh()   # the count is what is pending now
        pending = sum(1 for row in self._rows if ipc.needs_build(row))
        # nothing pending and no character to make: no question, as before
        self._build(None, core.build_pending_question(pending, self._missing_characters()))

    def _missing_characters(self):
        """How many characters a run makes a missing profile or picture for (0 when the book cannot be read)."""
        from interactive_images_runner import missing_reference_count
        try:
            return missing_reference_count(_config(self.owner), self.output_dir,
                                           core.find_book_glossary(self.output_dir, self.owner) or '')
        except Exception as exc:
            _log(self.owner, f"⚠️ Interactive Images: the missing characters could not be counted: {exc}")
            return 0

    def set_reference_default(self):
        """Generate references runs Profiles + art (owner 2026-12-06: a click "just generated the profiles, it did
        not send the requests to generate the reference of each character"; "we don't need the dropdown"). Only the
        missing ones are made: written profiles and existing art are kept. No disk work: this runs on every button
        refresh."""
        choice = 'both'
        self.references_split.set_default(
            choice, "Generate this book's character references now, without a translation run: writes the missing "
                    "profiles and draws the missing reference pictures (your own art and written profiles are kept).")
        return choice

    def _generate_references(self, choice):
        if not _refuse_start(self.owner) and not _ask(self, core.GENERATE_REFERENCES_TITLE,
                                                      core.generate_references_question(choice)):
            return
        if start_references(self.owner, self.output_dir, REFERENCE_STEPS[choice]):
            self._update_buttons()

    def _on_references_finished(self, output_dir, result, steps):
        """After profiles only, open the Characters page so they can be read and edited before any art."""
        if _pm_key(output_dir) != _pm_key(self.output_dir):
            return
        self._update_buttons()
        if tuple(steps) == REFERENCE_STEPS['profile'] and not isinstance(result, Exception):
            open_settings_dialog(self.owner, self, self.output_dir, focus='characters')

    def _on_run_progress(self, output_dir, _key, _status):
        if _pm_key(output_dir) == _pm_key(self.output_dir):
            self.refresh(force=True)

    def _on_run_finished(self, output_dir, _result):
        self._update_buttons()
        if _pm_key(output_dir) == _pm_key(self.output_dir):
            self.refresh(force=True)

    def _build(self, keys, question=''):
        """Start the run (``keys`` None = every pending chapter); ``question``: Build pending's, in one box with the
        existing-pictures one."""
        if not confirm_existing_images(self.owner, self, [self.source_path], question, core.BUILD_PENDING_TITLE):
            return
        if start_run(self.owner, self.output_dir, keys):
            self._update_buttons()

    # ---- TTS tab (the Audio output mode's progress vocabulary: done / failed / pending / skipped) ----
    def _build_tts_tab(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 4, 0, 0)
        box.setSpacing(4)
        self.tts_stats_label = QLabel("")
        self.tts_stats_label.setStyleSheet("font-size: 9pt;")
        box.addWidget(self.tts_stats_label)
        self.tts_hint = QLabel("")
        self.tts_hint.setStyleSheet("color: #888; font-size: 8pt;")
        self.tts_hint.setWordWrap(True)
        box.addWidget(self.tts_hint)
        self.tts_list = QListWidget()
        try:
            self.owner._apply_compact_inline_list_style(self.tts_list, QFont('Courier', 10))
        except Exception:
            self.tts_list.setFont(QFont('Courier', 10))
        self.tts_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tts_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tts_list.customContextMenuRequested.connect(self._tts_context_menu)
        box.addWidget(self.tts_list, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.tts_generate_btn = _button("▶ Generate TTS", 'success',
                                        "Make the narration for the selected chapters (all pending ones when none "
                                        "is selected) through the Audio / TTS key pool")
        self.tts_redo_btn = _button("🔁 Redo TTS Selected", 'info',
                                    "Delete the selected chapters' narration and make it again")
        self.tts_reset_btn = _button("🗑 Reset TTS Selected", 'danger',
                                     "Forget the selected chapters' narration: delete the audio file and the "
                                     "player in the chapter (the reader then reads it live)")
        self.tts_stop = RunStopButton(self.tts_generate_btn, 'success', "⏹ Stop TTS")
        for button in (self.tts_generate_btn, self.tts_redo_btn, self.tts_reset_btn):
            button.setFixedHeight(30)
            row.addWidget(button)
        row.addStretch(1)
        box.addLayout(row)
        self.tts_generate_btn.clicked.connect(self._tts_generate_clicked)
        self.tts_redo_btn.clicked.connect(lambda: self.run_tts_action('redo', self.selected_tts_rows()))
        self.tts_reset_btn.clicked.connect(lambda: self.run_tts_action('reset', self.selected_tts_rows()))
        return page

    def selected_tts_rows(self):
        rows = []
        for item in self.tts_list.selectedItems():
            index = self.tts_list.row(item)
            if 0 <= index < len(self._tts_rows):
                rows.append(self._tts_rows[index])
        return rows

    def _refresh_tts(self):
        rows = ipc.tts_rows(self.model)
        selected = {row.key for row in self.selected_tts_rows()}
        if [r.key for r in rows] != [r.key for r in self._tts_rows]:
            self.tts_list.clear()
            for row in rows:
                item = QListWidgetItem(row.display)
                try:
                    self.owner._set_compact_inline_item_size(self.tts_list, item)
                except Exception:
                    pass
                self.tts_list.addItem(item)
        colors = {'tts_completed': '#2ecc71', 'failed': '#e74c3c', 'in_progress': '#3498db', 'pending': ipc.STATUS_COLORS['not_built'],
                  'skipped': '#888888', 'no_tts': '#888888', 'waiting': ipc.STATUS_COLORS['waiting']}
        for index, row in enumerate(rows):
            item = self.tts_list.item(index)
            text = f"{row.icon} {row.display}"
            if item.text() != text:
                item.setText(text)
            item.setForeground(QColor(colors.get(row.status, '#cccccc')))
            item.setData(Qt.UserRole, row.status)
            item.setToolTip(row.error or ipc.TTS_STATUS_LABELS.get(row.status, row.status))
            item.setSelected(row.key in selected)
        self._tts_rows = rows
        stats = ipc.tts_stats(self.model, rows)
        self.tts_stats = stats
        self.tts_stats_label.setText(
            f"Total: {stats['total']} | ✅ Done: {stats['done']} | ❌ Failed: {stats['failed']} | "
            f"⬜ Not built: {stats['pending']} | ⏭ Skipped: {stats['skipped']} | "
            f"{ipc.STATUS_ICONS['waiting']} Waiting: {stats.get('waiting', 0)}")
        self.tts_hint.setText("A build narrates every chapter when Narrate chapters aloud is on in the Interactive Images "
                              "settings; Generate TTS here narrates the chapters you choose.")

    def _update_tts_buttons(self, idle, tts_here, stopping):
        if not hasattr(self, 'tts_stop'):
            return
        self.tts_stop.set_running(tts_here, stopping)
        if not tts_here:
            self.tts_generate_btn.setEnabled(idle)
        for button in (self.tts_redo_btn, self.tts_reset_btn):
            button.setEnabled(idle)

    def _tts_generate_clicked(self):
        if self.tts_stop.running:
            request_stop(self.owner)
        else:
            self.run_tts_action('generate', self.selected_tts_rows())

    def _tts_context_menu(self, pos):
        rows = self.selected_tts_rows()
        if not rows:
            item = self.tts_list.itemAt(pos)
            if item is None:
                return
            item.setSelected(True)
            rows = self.selected_tts_rows()
        try:
            from qt_widget_helpers import CONTEXT_MENU_STYLE
        except Exception:
            CONTEXT_MENU_STYLE = ''
        menu = QMenu(self)
        menu.setStyleSheet(CONTEXT_MENU_STYLE)
        running = current_run(self.owner) is not None
        actions = {}
        for action, label in (('generate', f"Generate TTS ({len(rows)})"), ('redo', f"Redo TTS Selected ({len(rows)})"),
                              ('reset', f"Reset TTS Selected ({len(rows)})"), ('open', "Open audio file"),
                              ('folder', "Open audio folder")):
            if action == 'open':
                menu.addSeparator()
            entry = menu.addAction(label)
            if action in ('generate', 'redo', 'reset'):
                entry.setEnabled(not running)
            elif action == 'open':
                entry.setEnabled(any(r.file for r in rows))
            actions[entry] = action
        chosen = menu.exec(self.tts_list.mapToGlobal(pos))
        menu.deleteLater()
        if chosen is not None and chosen in actions:
            self.run_tts_action(actions[chosen], rows)

    def run_tts_action(self, action, rows):
        rows = [r for r in rows if r is not None]
        if action == 'folder':
            self._open_path(core.audio_dir(self.output_dir), make=True)
        elif action == 'open':
            for row in rows[:5]:
                if row.file:
                    self._open_path(os.path.join(core.interactive_dir(self.output_dir), row.file))
        elif action == 'generate':
            targets = ipc.tts_targets(rows)
            if rows and not targets:
                return   # only skipped / not yet translated chapters chosen: nothing to narrate
            self._tts_run([r.key for r in targets] or None)
        elif action in ('reset', 'redo'):
            targets = ipc.tts_targets(rows)
            if not targets:
                return
            verb = "Reset" if action == 'reset' else "Redo"
            try:
                from review_dialog import confirm_prompt_profile_action
                ok = confirm_prompt_profile_action(
                    self, f"{verb} TTS", f"{verb} the narration of {len(targets)} chapter(s)? The audio files are "
                                          f"deleted{' and made again' if action == 'redo' else ''}.")
            except Exception:
                ok = True
            if not ok:
                return
            count = ipc.reset_tts(self.output_dir, [r.key for r in targets])
            _log(self.owner, f"🗑 Interactive Images: reset the TTS of {count} chapter(s)")
            self.refresh(force=True)
            if action == 'redo':
                self._tts_run([r.key for r in targets])

    def _tts_run(self, keys):
        if start_run(self.owner, self.output_dir, keys, tts_only=True):
            self._update_buttons()

    # ---- context menu ---------------------------------------------------------------------------
    def selected_rows(self):
        return [row for row in (self._row_for(item) for item in self.list.selectedItems()) if row is not None]

    def _context_menu(self, pos):
        rows = self.selected_rows()
        if not rows:
            item = self.list.itemAt(pos)
            if item is None:
                return
            item.setSelected(True)
            rows = self.selected_rows()
        try:
            from qt_widget_helpers import CONTEXT_MENU_STYLE
        except Exception:
            CONTEXT_MENU_STYLE = ''
        menu = QMenu(self)
        menu.setStyleSheet(CONTEXT_MENU_STYLE)
        running = current_run(self.owner) is not None
        actions = {}
        for action, _label in ipc.ROW_ACTIONS:   # the shared table (the mobile Images tab shows the same)
            if action in ('delete', 'open_images'):
                menu.addSeparator()
            entry = menu.addAction(ipc.action_label(action, rows))
            entry.setEnabled(ipc.action_reason(action, rows, running=running) is None)
            actions[entry] = action
        chosen = menu.exec(self.list.mapToGlobal(pos))
        menu.deleteLater()
        if chosen is None or chosen not in actions:
            return
        self.run_action(actions[chosen], rows)

    def run_action(self, action, rows):
        targets = ipc.action_targets(action, rows)
        if action in ('build', 'retry'):
            self._build([r.key for r in targets])
        elif action == 'mark':
            ipc.mark_for_rerun(core.progress_path(self.output_dir), targets)
            self.refresh(force=True)
        elif action == 'delete':
            self._delete(targets)
        elif action == 'open_images':   # the in-app picture viewer (the Gallery's), never the system's
            if targets:
                open_gallery_viewer(self.owner, self, self.output_dir, targets[0].key)
        elif action == 'open_chapter':
            for row in targets[:5]:
                self._open_path(ipc.open_targets(self.output_dir, row)['chapter'])
        elif action == 'show_plan':
            self._show_plan(targets)
        elif action == 'open_folder':
            self._open_path(core.interactive_dir(self.output_dir), make=True)

    def _delete(self, rows):
        try:
            from review_dialog import confirm_prompt_profile_action
            ok = confirm_prompt_profile_action(self, "Delete Images", ipc.delete_confirmation(len(rows)))
        except Exception:
            ok = True
        if not ok:
            return
        count = ipc.delete_entries(self.output_dir, rows)
        _log(self.owner, f"🗑 Interactive Images: deleted the images of {count} chapter(s)")
        self.refresh(force=True)

    def _show_plan(self, rows):
        rows = [r for r in rows if r is not None]
        if not rows:
            return
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose, True)
        dialog.setWindowTitle("Interactive Images plan")
        dialog.setStyleSheet(DIALOG_STYLE)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText('\n\n'.join(f"── {row.key} ──\n{ipc.plan_text(row)}" for row in rows))
        layout.addWidget(text)
        close = _button("Close")
        close.clicked.connect(dialog.close)
        layout.addWidget(close, 0, Qt.AlignRight)
        dialog.resize(720, 520)
        dialog.show()

    def _open_path(self, path, make=False):
        open_path(path, make)


def build_images_page(owner, window, host):
    """The Progress Manager's Interactive Images tab (``window._pm_tab_factories['images']``): a per-file stack
    built lazily for the file selected in the shared dropdown, a 2 s fallback refresh that runs only while the
    window is visible and this tab is current, and the tab label count."""
    layout = host.layout()
    title = QLabel("Interactive Images")
    title.setStyleSheet("color: #c084fc; font-size: 11pt; font-weight: bold;")
    layout.addWidget(title)
    note = QLabel("ℹ️ Illustrations and style classes added after translation, per chapter. A chapter shows as stale "
                  "after it is retranslated; rebuild it from the context menu.")
    note.setWordWrap(True)
    note.setStyleSheet("color: #7a8a9e; font-size: 9pt;")
    layout.addWidget(note)
    stack = QStackedWidget(host)
    layout.addWidget(stack, 1)
    empty = QLabel("No translated output for this file yet")
    empty.setAlignment(Qt.AlignCenter)
    empty.setStyleSheet("color: #7a8a9e; font-size: 10pt; font-weight: bold;")
    stack.addWidget(empty)
    loading = QLabel("Loading Interactive Images...")
    loading.setAlignment(Qt.AlignCenter)
    loading.setStyleSheet("color: #94a3b8; font-size: 10pt; font-weight: bold; padding: 18px;")
    stack.addWidget(loading)
    panels = {}
    host._ix_panels = panels
    host._ix_stack = stack

    def output_dir_for(fp):
        dirs = getattr(window, '_pm_images_output_dirs', {}) or {}
        return dirs.get(_pm_key(fp)) if fp is not None else None

    def on_stats(panel, stats):
        try:
            if getattr(window, '_pm_current_file', lambda: None)() is not None and \
                    panels.get(_pm_key(window._pm_current_file())) is panel:
                window._pm_set_tab_count('images', ipc.tab_count_text(stats))
        except RuntimeError:
            pass

    def show_file(fp=None):
        fp = fp if fp is not None else window._pm_current_file()
        folder = output_dir_for(fp)
        if not folder or not os.path.isdir(folder):
            stack.setCurrentWidget(empty)
            window._pm_set_tab_count('images')
            return None
        key = _pm_key(fp)
        panel = panels.get(key)
        images_ready = getattr(window, '_pm_images_ready', None)
        if panel is None and callable(images_ready) and not images_ready(folder, lambda: _show_if_current(fp)):
            # the book's first load (every chapter file) runs on a worker thread
            stack.setCurrentWidget(loading)
            set_loading = getattr(window, '_pm_set_tab_loading', None)
            if callable(set_loading):
                set_loading('images')
            return None
        if panel is None:
            panel = ImagesFilePanel(owner, window, folder, stack, source_path=fp)
            panel.on_stats = on_stats
            panels[key] = panel
            stack.addWidget(panel)
        stack.setCurrentWidget(panel)
        panel.refresh()
        on_stats(panel, getattr(panel, 'stats', {}))
        return panel

    def _show_if_current(fp):
        try:
            current = window._pm_current_file()
            if current is not None and _pm_key(current) == _pm_key(fp) and window._pm_current_tab_name() == 'images':
                show_file(fp)
        except RuntimeError:
            pass

    timer = QTimer(host)
    timer.setInterval(2000)

    def tick():
        try:
            if window.isVisible() and window._pm_tabs.currentWidget() is host:
                panel = stack.currentWidget()
                if isinstance(panel, ImagesFilePanel):
                    panel.refresh()
                    panel._update_buttons()
        except RuntimeError:
            timer.stop()

    timer.timeout.connect(tick)

    def on_shown():
        show_file()
        timer.start()

    def on_hidden():
        timer.stop()

    window._pm_tab_callbacks['images'] = (on_shown, on_hidden)

    def on_file_changed(fp):
        try:
            if window._pm_current_tab_name() == 'images':
                show_file(fp)
        except RuntimeError:
            pass

    window._pm_file_changed_callbacks.append(on_file_changed)
    host._ix_show_file = show_file
    host._ix_timer = timer
    show_file()
    if window.isVisible() and window._pm_tabs.currentWidget() is host:
        timer.start()
    return host


__all__ = [
    'DIALOG_STYLE', 'FALLBACK_NOTE', 'ImageViewerDialog', 'ImagesFilePanel', 'InteractiveImagesDialog',
    'InteractiveImagesGalleryDialog', 'InteractiveStylesDialog', 'PlaceholderTextDialog', 'RatioPopup',
    'ReferencesEditor', 'StylePreview', 'add_interactive_styles_rows', 'build_images_page', 'characters_job',
    'current_run',
    'open_gallery_dialog', 'open_gallery_viewer', 'open_path', 'open_placeholder_dialog', 'open_settings_dialog', 'open_styles_dialog',
    'REFERENCE_CHOICES', 'REFERENCE_STEPS', 'ReferenceChoicePopup', 'ReferenceSplitButton', 'references_busy',
    'run_bridge', 'start_references', 'start_run', 'stop_run', 'toggle_window',
]
