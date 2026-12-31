"""Small Qt widgets / helpers shared by several dialogs (light: PySide6 and the GUI-free prompt_defaults only).

* ``NavComboRow`` - a labelled ◀ combo box ▶ row (the Glossary Manager's "Glossary File:" switcher,
  the QA scanner's glossary name review "Output folder:").
* ``CheckmarkDelegate`` - paints Other Settings' checkbox (``_create_styled_checkbox``) in a tree
  column (EPUB Library raw-file matching, the QA scanner's glossary name review).
* ``CONTEXT_MENU_STYLE`` - the Progress Manager's right-click menu style (no empty icon gutter).
* ``run_with_progress`` - run work on a thread behind a progress window with a centered Cancel (the QA
  scanner's glossary name review, Other Settings' payload summary).
* ``center_messagebox_buttons`` - centered, optionally larger message-box buttons (Other Settings,
  the QA scanner's glossary name check).
* ``HalgakosLoadingWidget`` - the spinning Halgakos over one line of text (the EPUB Library's
  loading screen as a widget; the Relations Diagram shows it while its data is read).
* ``flash_saved`` - the Multi API Key Manager's saved confirmation for any Save button: green,
  "💾 Saved!", the Windows notification sound (the Placeholder Text editor, Manage Models).
* ``dialog_button`` - the Placeholder Text editor's blue Save / red Reset / grey Close bottom-row
  buttons (also the Refinement Prompt dialog).
* ``link_placeholders`` / ``link_placeholders_in_label`` - AI prompt placeholders ({name}) shown like links:
  blue and underlined in a prompt editor, an "Available placeholders" line or a label, with a tooltip
  that says what the placeholder expands to at the moment of the hover (display only).
* ``BackupBrowserDialog`` - Other Settings' Config Backup Manager window (a newest-first list with
  Restore Selected / Create New Backup / Open Folder / Delete Selected / Close) for any set of backups;
  also the Glossary Editor's Restore Backup.
* ``FlowLayout`` / ``FlowRow`` - a wrapping row (the EPUB Library's tag chips and Book Details rows, the
  Interactive Images character cards' controls).
* ``paint_check_box`` - Other Settings' checkbox for item delegates (picture grids, long checklists).
"""

import html
import os
import time

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QPointF, QRect, QSize, Qt, QTimer
from PySide6.QtGui import (QBrush, QColor, QCursor, QFont, QInputMethodEvent, QPainter, QPen, QPixmap,
                           QSyntaxHighlighter, QTextCharFormat, QTextCursor, QTransform)
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout, QLabel,
                               QLayout, QLineEdit, QMessageBox, QPushButton, QSizePolicy, QStyle, QStyledItemDelegate,
                               QStyleOptionViewItem, QToolTip, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

#: an entry that cannot be used now: grey text (and icon), no hover highlight. After the :selected rule of a menu's sheet
MENU_DISABLED_STYLE = ("QMenu::item:disabled, QMenu::item:disabled:selected { color: rgba(255, 255, 255, 80); "
                       "background-color: transparent; }")

# Context menus without the empty icon gutter (Progress Manager rows, the QA scanner's glossary
# name review)
CONTEXT_MENU_STYLE = (
    "QMenu {"
    "  padding: 4px;"
    "  background-color: #2b2b2b;"
    "  color: white;"
    "  border: 1px solid #5a9fd4;"
    "} "
    "QMenu::icon { width: 0px; } "
    "QMenu::item {"
    "  padding: 6px 12px;"
    "  background-color: transparent;"
    "} "
    "QMenu::item:selected {"
    "  background-color: #17a2b8;"
    "  color: white;"
    "} "
    "QMenu::item:pressed {"
    "  background-color: #138496;"
    "} "
    + MENU_DISABLED_STYLE
)

ARROW_STYLE = ("QPushButton { background: #444; color: white; border-radius: 4px; font-size: 10pt; padding: 0; } "
               "QPushButton:hover { background: #666; }")


def wrapped_tooltip_html(text, width=430):
    """Wrap plain tooltip text while preserving line breaks and literal tags (the Glossary Manager's tooltips;
    :func:`install_wrapped_tooltips` shows every plain tooltip of a window this way)."""
    if not text:
        return ""
    safe_text = html.escape(str(text)).replace("\n", "<br>")
    return (
        "<qt><p style='white-space: normal; margin: 0; "
        f"width: {int(width)}px;'>{safe_text}</p></qt>"
    )


#: a plain tooltip longer than this many characters (on any line) is shown wrapped; a shorter one stays as it is
WRAP_TOOLTIP_AFTER = 80


def tooltip_needs_wrap(text):
    """Whether :func:`install_wrapped_tooltips` wraps ``text``: plain text (rich text is left alone) with a line longer
    than :data:`WRAP_TOOLTIP_AFTER` characters."""
    text = str(text or '')
    if not text or text.lstrip()[:1] == '<':   # rich text (Qt's own test: a tag at the start)
        return False
    return any(len(line) > WRAP_TOOLTIP_AFTER for line in str(text).splitlines())


def tooltip_text_at(widget, pos):
    """The tooltip text a tooltip event at ``pos`` of ``widget`` shows: a menu's action, an item view's item (its
    viewport), else the widget's own."""
    from PySide6.QtWidgets import QAbstractItemView, QMenu
    if isinstance(widget, QMenu):
        action = widget.actionAt(pos)
        return action.toolTip() if action is not None and widget.toolTipsVisible() else ''
    view = widget.parentWidget()
    if isinstance(view, QAbstractItemView) and widget is view.viewport():
        index = view.indexAt(pos)
        return str(index.data(Qt.ToolTipRole) or '') if index.isValid() else ''
    return widget.toolTip()


class _WrappedTooltips(QObject):
    """The filter of :func:`install_wrapped_tooltips`, on a window and every widget in it (a widget added later gets
    it when it is added): a long plain tooltip is shown wrapped."""

    def watch(self, widget):
        widget.installEventFilter(self)
        for child in widget.findChildren(QWidget):
            child.installEventFilter(self)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.ChildAdded:
            child = event.child()
            if isinstance(child, QWidget):
                self.watch(child)
            return False
        if kind != QEvent.ToolTip or not isinstance(obj, QWidget):
            return False
        try:
            text = tooltip_text_at(obj, event.pos())
        except RuntimeError:
            return False
        if not tooltip_needs_wrap(text):
            return False
        QToolTip.showText(event.globalPos(), wrapped_tooltip_html(text), obj)
        return True


def install_wrapped_tooltips(window):
    """Show every long plain-text tooltip of ``window`` (its widgets, item views' items and menus' actions, also the
    ones set or added later) wrapped like :func:`wrapped_tooltip_html`; rich-text tooltips are left as they are.
    Returns the filter (kept by ``window``)."""
    if window is None:
        return None
    wrapper = _WrappedTooltips(window)
    wrapper.watch(window)
    return wrapper


def style_combo(combo, extra=""):
    """The app's dropdown look: the Halgakos icon as the arrow (``review_dialog._halgakos_arrow_style``, as on the
    Glossary Manager's "Earlier relations shown"), and the mouse wheel does not change the choice. (Moved here
    from relations_diagram_dialog so the Library settings use the same one.) ``extra`` is appended to the
    sheet (colours, font size; the Progress Manager's file dropdown)."""
    combo.wheelEvent = lambda event: event.ignore()
    try:
        from review_dialog import _halgakos_arrow_style
        combo.setStyleSheet(_halgakos_arrow_style(16) + _disabled_arrow_style(16) + """
            QComboBox { padding-right: 24px; }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 22px;
                border-left: 1px solid #4a5568;
            }
        """ + COMBO_DISABLED_STYLE + (extra or ""))
    except Exception:
        pass


#: A switched-off dropdown looks switched off: dark box, grey text and border (the Glossary Manager's disabled
#: dropdown colours). Put before ``extra`` so a caller's own colours still win.
COMBO_DISABLED_STYLE = """
    QComboBox:disabled { background-color: #1a1a1a; color: #666666; border: 1px solid #3a3a3a; }
    QComboBox::drop-down:disabled { border-left: 1px solid #3a3a3a; }
"""

_dim_arrow_path = None


def _disabled_arrow_style(size):
    """The Halgakos arrow faded and grey on a switched-off dropdown (Halgakos.ico drawn grey at 35% opacity, made
    once per run in the temp folder). Empty if it cannot be made: the normal arrow then shows."""
    global _dim_arrow_path
    if _dim_arrow_path is None:
        _dim_arrow_path = ''
        try:
            import tempfile
            from PySide6.QtGui import QIcon, QImage
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Halgakos.ico')
            image = QIcon(icon_path).pixmap(64, 64).toImage().convertToFormat(QImage.Format_ARGB32)
            if not image.isNull():
                for y in range(image.height()):
                    for x in range(image.width()):
                        color = image.pixelColor(x, y)
                        grey = int(color.red() * .3 + color.green() * .59 + color.blue() * .11)
                        image.setPixelColor(x, y, QColor(grey, grey, grey, int(color.alpha() * .35)))
                path = os.path.join(tempfile.gettempdir(), 'glossarion_halgakos_arrow_disabled.png')
                if image.save(path, 'PNG'):
                    _dim_arrow_path = path.replace('\\', '/')
        except Exception:
            _dim_arrow_path = ''
    if not _dim_arrow_path:
        return ''
    return (f'QComboBox::down-arrow:disabled {{ image: url({_dim_arrow_path}); '
            f'width: {size}px; height: {size}px; }}')


def fill_endpoint_type_combo(combo, endpoint_type, options, normalize):
    """The Endpoint Type dropdown of the custom prefix routes (model manager) and of the custom OpenAI endpoint
    (Other Settings): editable, the preset types (``_CUSTOM_PREFIX_ENDPOINT_TYPES``), the saved value normalized
    (``_normalize_custom_prefix_endpoint_type``); a user-defined path is shown as typed text. Returns ``combo``."""
    combo.setEditable(True)
    combo.addItems(list(options))
    normalized_type = normalize(endpoint_type)
    idx = combo.findText(normalized_type)
    if idx >= 0:
        combo.setCurrentIndex(idx)
    else:
        combo.setEditText(normalized_type)
    return combo


class NavComboRow(QWidget):
    """``label`` ◀ combo ▶: the arrows wrap around and show only when there is more than one item;
    the mouse wheel does not change the selection."""

    def __init__(self, label, previous_tip, next_tip, *, tooltip=None, parent=None):
        super().__init__(parent)
        tooltip = tooltip or (lambda text: text)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(label)
        layout.addWidget(self.label)
        self.prev_button = self._arrow("◀", tooltip(previous_tip), -1)
        layout.addWidget(self.prev_button)
        self.combo = QComboBox()
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo.setStyleSheet("QComboBox { padding: 4px; }")
        self.combo.wheelEvent = lambda e: e.ignore()
        layout.addWidget(self.combo)
        self.next_button = self._arrow("▶", tooltip(next_tip), 1)
        layout.addWidget(self.next_button)
        self.update_arrows()

    def _arrow(self, text, tip, direction):
        button = QPushButton(text)
        button.setFixedSize(24, 24)
        button.setStyleSheet(ARROW_STYLE)
        button.setToolTip(tip)
        button.clicked.connect(lambda: self.step(direction))
        return button

    def step(self, direction):
        """Select the previous (-1) / next (1) item, wrapping around."""
        count = self.combo.count()
        if count <= 1:
            return
        self.combo.setCurrentIndex((self.combo.currentIndex() + direction) % count)

    def update_arrows(self):
        """Show ◀ ▶ only when there is something to switch to."""
        show = self.combo.count() > 1
        self.prev_button.setVisible(show)
        self.next_button.setVisible(show)


def paint_check_box(painter, box, checked, hovered=False, enabled=True):
    """Other Settings' checkbox in ``box`` (a QRect), for item delegates: a rounded square with a #5a9fd4 border,
    filled with a white tick when ``checked``."""
    painter.save()
    try:
        painter.setRenderHint(QPainter.Antialiasing, True)
        if not enabled:
            painter.setOpacity(0.5)
        painter.setPen(QPen(QColor('#7bb3e0' if hovered else '#5a9fd4'), box.width() / 12))
        painter.setBrush(QColor('#5a9fd4') if checked else QColor(45, 45, 45, 220))
        painter.drawRoundedRect(box, 3, 3)
        if checked:
            painter.setPen(QPen(QColor('white'), box.width() / 9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            x, y, s = box.left(), box.top(), box.width()
            painter.drawLine(QPointF(x + s * 0.24, y + s * 0.52), QPointF(x + s * 0.43, y + s * 0.72))
            painter.drawLine(QPointF(x + s * 0.43, y + s * 0.72), QPointF(x + s * 0.77, y + s * 0.30))
    finally:
        painter.restore()


class CheckmarkDelegate(QStyledItemDelegate):
    """Paint an Other-Settings-styled checkbox on column 0.

    Draws a 14×14 rounded square with a #5a9fd4 border and
    #2d2d2d unchecked fill / #5a9fd4 checked fill, plus a
    white “✓” stroke inside the checked state. Rows whose
    flags lack ``ItemIsUserCheckable`` (the “no match”
    rows) render as an empty column so they don’t look
    interactive. Click handling is left to the base class
    — Qt’s default ``editorEvent`` still toggles the check
    state on the model when the user clicks the cell.
    (QTreeView::indicator stylesheets do not draw the tick on Windows.)
    """

    def paint(self, painter, option, index):  # type: ignore[override]
        if index.column() != 0:
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        painter.save()
        try:
            # Row-level background / selection highlight
            # (mirrors the QTreeWidget::item:selected rule).
            if opt.state & QStyle.State_Selected:
                painter.fillRect(opt.rect, QColor("#3a3a5e"))
            flags = index.flags()
            if not (flags & Qt.ItemIsUserCheckable):
                return
            # Read the check state through BOTH ``opt.checkState``
            # (populated by ``initStyleOption``) AND the raw
            # ``CheckStateRole`` data, normalising the value to
            # a plain int (``Qt.Checked`` = 2). PySide6 6.4+
            # ships ``Qt.CheckState`` as a strict Python enum
            # that doesn’t support ``int(enum_value)`` AND on
            # some Windows builds returns the enum from
            # ``data()`` while ``==`` against ``Qt.Checked``
            # silently yields False. Pulling ``.value`` (or
            # falling back to ``int()``) dodges both pitfalls,
            # and comparing against the literal ``2`` (the
            # wire value of ``Qt.Checked``) means we never
            # have to call ``int()`` on the enum constant
            # itself — which is what crashed the previous
            # iteration with ``TypeError: int() argument must
            # be a string, a bytes-like object or a real
            # number, not 'CheckState'``.
            def _cs_int(value):
                if value is None:
                    return 0
                val = getattr(value, "value", value)
                try:
                    return int(val)
                except (TypeError, ValueError):
                    return 0
            opt_cs = _cs_int(opt.checkState)
            raw_cs_int = _cs_int(index.data(Qt.CheckStateRole))
            # 2 == ``Qt.CheckState.Checked.value`` in every Qt
            # build shipped so far; safe to hardcode.
            is_checked = (opt_cs == 2 or raw_cs_int == 2)
            rect = opt.rect
            size = 14
            box_x = rect.x() + max(
                4, (rect.width() - size) // 2)
            box_y = rect.y() + max(
                2, (rect.height() - size) // 2)
            box = QRect(box_x, box_y, size, size)
            painter.setRenderHint(QPainter.Antialiasing, True)
            hovered = bool(opt.state & QStyle.State_MouseOver)
            border_color = (
                QColor("#7bb3e0") if hovered
                else QColor("#5a9fd4"))
            painter.setPen(QPen(border_color, 1))
            if is_checked:
                painter.setBrush(QBrush(QColor("#5a9fd4")))
            else:
                painter.setBrush(QBrush(QColor("#2d2d2d")))
            painter.drawRoundedRect(box, 2, 2)
            if is_checked:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(
                    QColor("white"), 2,
                    Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                # Classic “✓”: short leg from (3,7) to (6,10),
                # long leg from (6,10) to (11,4) inside the box.
                x = box.x()
                y = box.y()
                painter.drawLine(x + 3, y + 7, x + 6, y + 10)
                painter.drawLine(x + 6, y + 10, x + 11, y + 4)
        finally:
            painter.restore()


def center_messagebox_buttons(
    msg_box,
    *,
    min_button_width=None,
    min_button_height=None,
    spacing=None,
):
    """Center message-box buttons and optionally enlarge their click targets."""
    button_box = msg_box.findChild(QDialogButtonBox)
    if button_box:
        button_box.setCenterButtons(True)
        if spacing is not None:
            button_box.layout().setSpacing(spacing)
        for button in button_box.buttons():
            if min_button_width is not None:
                button.setMinimumWidth(min_button_width)
            if min_button_height is not None:
                button.setMinimumHeight(min_button_height)


def run_with_progress(parent, title, work, *, text="Working...", on_tick=None, thread_name="ProgressWork",
                      partial=False):
    """Run ``work(state, cancelled)`` on a worker thread behind a modal progress window, so the GUI
    keeps responding. ``work`` updates ``state`` (``text``; ``value`` / ``maximum``, maximum 0 = busy)
    and checks ``cancelled()``. ``on_tick()`` runs on the GUI thread every 100 ms (e.g. to flush log
    lines). Returns what ``work`` returned; None when cancelled; re-raises ``work``'s error. With
    ``partial`` the button is Stop, and a stop returns what ``work`` had done until then."""
    import threading
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QDialog, QProgressBar, QVBoxLayout

    cancel = threading.Event()
    state = {"text": text, "value": 0, "maximum": 0}
    outcome = {"done": False, "result": None, "error": None}

    def run():
        try:
            outcome["result"] = work(state, cancel.is_set)
        except Exception as e:  # noqa: BLE001 - re-raised on the GUI thread
            outcome["error"] = e
        finally:
            outcome["done"] = True

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setMinimumWidth(460)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(18, 16, 18, 14)
    layout.setSpacing(10)
    label = QLabel(text)
    label.setAlignment(Qt.AlignCenter)
    label.setWordWrap(True)
    layout.addWidget(label)
    bar = QProgressBar()
    bar.setRange(0, 0)
    layout.addWidget(bar)
    # a centered, wider Cancel (QProgressDialog keeps its button at the right)
    cancel_row = QHBoxLayout()
    cancel_button = QPushButton("Stop" if partial else "Cancel")
    cancel_button.setMinimumWidth(120)
    cancel_button.setMinimumHeight(36)
    cancel_row.addStretch()
    cancel_row.addWidget(cancel_button)
    cancel_row.addStretch()
    layout.addLayout(cancel_row)

    def request_cancel(*_args):
        cancel.set()
        cancel_button.setEnabled(False)
        label.setText("Stopping...")

    cancel_button.clicked.connect(request_cancel)
    dialog.rejected.connect(request_cancel)  # Esc / the window's close button
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(100)

    def tick():
        if on_tick is not None:
            on_tick()
        if not cancel.is_set():
            label.setText(state["text"])
            bar.setRange(0, state["maximum"])
            bar.setValue(state["value"])
        if outcome["done"]:
            timer.stop()
            loop.quit()

    timer.timeout.connect(tick)
    threading.Thread(target=run, name=thread_name, daemon=True).start()
    timer.start()
    dialog.show()
    loop.exec()
    dialog.rejected.disconnect(request_cancel)
    dialog.close()
    if on_tick is not None:
        on_tick()
    if cancel.is_set() and (not partial or outcome["error"] is not None):
        return None
    if outcome["error"] is not None:
        raise outcome["error"]
    return outcome["result"]


class HalgakosLoadingWidget(QWidget):
    """A spinning Halgakos over one line of text, centred: "something is loading".

    The same look as the EPUB Library's loading screen (64 px icon, one turn in 1.2 s,
    grey 11 pt text). The frames are rendered once; each tick shows the frame for the time
    that has passed, so the icon keeps its pace when the UI thread is busy between ticks.
    It spins while it is visible.
    """

    ICON_SIZE = 64
    PERIOD_S = 1.2
    STEP_DEGREES = 6
    _FRAMES = {}   # {icon path: the turned icons}, shared by every loading display

    def __init__(self, text="Loading…", parent=None, icon_path=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setContentsMargins(0, 20, 0, 20)
        layout.setSpacing(8)
        self.icon_label = QLabel()
        self.icon_label.setAlignment(Qt.AlignCenter)
        # The icon turned 45 degrees is 64 * sqrt(2) = 91 px across: room for every frame.
        self.icon_label.setFixedSize(96, 96)
        if icon_path is None:
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Halgakos.ico')
        self._frames = self._FRAMES.get(icon_path, [])
        if not self._frames:
            pixmap = QPixmap(icon_path) if icon_path and os.path.exists(icon_path) else QPixmap()
            if not pixmap.isNull():
                base = pixmap.scaled(self.ICON_SIZE, self.ICON_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self._frames = self._FRAMES[icon_path] = [
                    base.transformed(QTransform().rotate(angle), Qt.SmoothTransformation)
                    for angle in range(0, 360, self.STEP_DEGREES)]
        if self._frames:
            self.icon_label.setPixmap(self._frames[0])
        layout.addWidget(self.icon_label, 0, Qt.AlignCenter)
        self.text_label = QLabel(text)
        self.text_label.setAlignment(Qt.AlignCenter)
        self.text_label.setStyleSheet("color: #888; font-size: 11pt; padding-top: 4px;")
        layout.addWidget(self.text_label, 0, Qt.AlignCenter)
        self._frame = -1
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(lambda: self.tick())

    def set_text(self, text):
        self.text_label.setText(text)

    def is_spinning(self):
        return self._timer.isActive()

    def tick(self):
        """Show the frame that matches the time since the widget was shown."""
        if not self._frames:
            return
        index = int((time.perf_counter() - self._started) / self.PERIOD_S * len(self._frames)) % len(self._frames)
        if index != self._frame:
            self._frame = index
            self.icon_label.setPixmap(self._frames[index])

    def showEvent(self, event):
        super().showEvent(event)
        self._started = time.perf_counter()
        self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)


SAVED_FLASH_COLOR = "#2e7d32"  # the Multi API Key Manager's "Saved!" green


class HeaderResizeCursor(QObject):
    """Split cursor on a header's column borders, pointing hand elsewhere (a click opens the column filter).

    A fixed pointing-hand cursor on the header hid Qt's resize cursor, so the columns looked not resizable."""

    def __init__(self, header):
        super().__init__(header)
        self._header = header
        header.viewport().setMouseTracking(True)
        header.viewport().setCursor(Qt.PointingHandCursor)
        header.viewport().installEventFilter(self)

    def on_border(self, x):
        header = self._header
        margin = max(3, header.style().pixelMetric(QStyle.PM_HeaderGripMargin, None, header))
        logical = header.logicalIndexAt(x)
        if logical < 0:
            return False
        left = header.sectionViewportPosition(logical)
        if abs(x - (left + header.sectionSize(logical))) <= margin:
            return True
        return header.visualIndex(logical) > 0 and abs(x - left) <= margin

    def eventFilter(self, obj, event):
        if event.type() == QEvent.MouseMove and not event.buttons():
            shape = Qt.SplitHCursor if self.on_border(int(event.position().x())) else Qt.PointingHandCursor
            if obj.cursor().shape() != shape:
                obj.setCursor(shape)
        return False


def saved_beep():
    """The Windows notification sound of a save (nothing elsewhere)."""
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_OK)
    except Exception:
        pass


def flash_saved(button, text="💾 Saved!", ms=1500, then=None, beep=True):
    """The saved confirmation of a Save button: it turns green and reads ``text`` for ``ms`` milliseconds,
    with the Windows notification sound, then gets its own text and style back and ``then()`` runs (e.g.
    closing the dialog). A second call while it shows restarts the wait. The timer belongs to the button, so
    nothing runs after the button is gone."""
    original = getattr(button, "_saved_flash_original", None)
    if original is None:
        original = (button.text(), button.styleSheet())
        button._saved_flash_original = original
    style = original[1]
    if "{" in style:  # a sheet with selectors: a later rule wins
        style += (f" QPushButton, QPushButton:hover {{ background-color: {SAVED_FLASH_COLOR}; "
                  f"border-color: {SAVED_FLASH_COLOR}; color: white; }}")
    else:  # bare declarations (or none)
        style = f"{style.rstrip().rstrip(';')}; background-color: {SAVED_FLASH_COLOR}; color: white;".lstrip("; ")
    button.setText(text)
    button.setStyleSheet(style)
    if beep:
        saved_beep()
    timer = getattr(button, "_saved_flash_timer", None)
    if timer is None:
        timer = QTimer(button)
        timer.setSingleShot(True)
        button._saved_flash_timer = timer
    else:
        timer.stop()
        try:
            timer.timeout.disconnect()
        except (RuntimeError, TypeError):
            pass

    def restore():
        try:
            button.setText(original[0])
            button.setStyleSheet(original[1])
            button._saved_flash_original = None
        except RuntimeError:  # the button was deleted
            return
        if then is not None:
            then()

    timer.timeout.connect(restore)
    timer.start(int(ms))


# background, border, hover of a dialog's bottom-row buttons (the Placeholder Text editor's row)
DIALOG_BUTTON_COLORS = {
    "save": ("#2f5f8f", "#4a78a8", "#3f78ad"),   # blue
    "reset": ("#6f2f2f", "#944545", "#8a3a3a"),  # red
    "close": ("#3a3a3a", "#555555", "#4a4a4a"),  # grey
}


def dialog_button(text, kind):
    """A bottom-row button of the Placeholder Text editor's style: blue ``"save"``, red ``"reset"`` or grey
    ``"close"``. Its minimum width is its resting width, so a shorter ``flash_saved`` text (e.g. "✅ Reset!")
    does not move the row."""
    background, border, hover = DIALOG_BUTTON_COLORS[kind]
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.setFixedHeight(28)
    button.setStyleSheet(f"""
        QPushButton {{ background-color: {background}; color: #ffffff; font-size: 11px;
            font-weight: bold; border: 1px solid {border}; border-radius: 4px; padding: 0px 12px; }}
        QPushButton:hover {{ background-color: {hover}; }}
    """)
    button.ensurePolished()
    button.setMinimumWidth(button.sizeHint().width())
    return button


#: The answer buttons of a question: all this wide, with this much space between two.
ANSWER_BUTTON_WIDTH = 150
ANSWER_BUTTON_GAP = 14


def centered_buttons(*buttons):
    """A row with a question's answer buttons in the middle, equally wide."""
    row = QHBoxLayout()
    row.setSpacing(ANSWER_BUTTON_GAP)
    width = max([ANSWER_BUTTON_WIDTH] + [button.sizeHint().width() for button in buttons])
    row.addStretch()
    for button in buttons:
        button.setMinimumWidth(width)
        row.addWidget(button)
    row.addStretch()
    return row


# ── AI prompt placeholders shown like links ──────────────────────────────────────────────────────
# Display only: nothing here changes a prompt's text, its undo history or its modified flag.

#: The app's link blue (the "Available placeholders" lines, focus borders, the context menu border).
PLACEHOLDER_LINK_COLOR = "#5a9fd4"
#: The same link on a light input background, where #5a9fd4 reads poorly.
PLACEHOLDER_LINK_COLOR_ON_LIGHT = "#1f5fa8"
# The GUI-free rules (shared with mobile): the {name} token, which ones are marked, what a value shows.
from prompt_defaults import (PLACEHOLDER_RE, described_placeholder_value, placeholder_names as _placeholder_names,
                             placeholder_spans, placeholder_value_parts)
_PLACEHOLDER_HREF = "placeholder:"
_TOOLTIP_WIDTH = 520
_TOOLTIP_MUTED = "#9aa0a6"


def placeholder_at(text, index, names):
    """The ``(start, end, name)`` of the valid placeholder at caret position ``index`` (from its first
    character's left edge to its last character's right edge), or None."""
    for start, end, name in placeholder_spans(text, names):
        if start <= index <= end:
            return start, end, name
    return None


def placeholder_link_color(widget=None):
    """The link blue for ``widget``'s input background: #5a9fd4 on the app's dark inputs, a darker blue on a
    light one."""
    try:
        if widget is not None and widget.palette().base().color().lightness() > 160:
            return PLACEHOLDER_LINK_COLOR_ON_LIGHT
    except Exception:
        pass
    return PLACEHOLDER_LINK_COLOR


def _tooltip_lines(lines, muted=False):
    text = html.escape("\n".join(lines), quote=False).replace("\n", "<br>")
    return f"<span style='color: {_TOOLTIP_MUTED};'>{text}</span>" if muted else text


def _placeholder_tooltip_body(value):
    """``(html, long)`` for one value (see placeholder_tooltip; the lines are prompt_defaults.placeholder_value_parts)."""
    text, notes = placeholder_value_parts(value)
    if isinstance(value, dict) and value.get("error"):
        return _tooltip_lines(notes, muted=True), False
    if not text:
        return _tooltip_lines(notes, muted=True), any(len(line) > 70 for line in notes)
    body = _tooltip_lines([text])
    if notes:
        body += "<br>" + _tooltip_lines(notes, muted=True)
    return body, len(text) > 300 or any(len(line) > 70 for line in [*text.split("\n"), *notes])


def placeholder_tooltip(name, value):
    """The tooltip of ``{name}`` (rich text, the value shown verbatim and wrapped).

    ``value`` is what the placeholder says now: a str (its expansion), a dict with ``text`` and the optional
    keys ``active`` (False: removed from the prompt now), ``inactive`` (what removed means there),
    ``per_request`` (``text`` describes data of each request), ``note`` (shown under an inactive value),
    ``extra`` (a short muted line under the value), ``error``; or a list of ``(label, value)`` pairs, one
    section each (e.g. Balanced/Full and Minimal).
    """
    sections = value if isinstance(value, list) else [(None, value)]
    rows = [f"<b>{html.escape('{' + str(name) + '}', quote=False)}</b>"]
    wide = False
    for label, item in sections:
        body, long_body = _placeholder_tooltip_body(item)
        wide = wide or long_body
        if label:
            rows.append(f"<i>{html.escape(str(label), quote=False)}</i>")
        rows.append(body)
    width = f" width='{_TOOLTIP_WIDTH}'" if wide else ""
    cells = "".join(f"<tr><td style='white-space: pre-wrap; padding-top: 2px;'>{row}</td></tr>" for row in rows)
    return f"<qt><table{width} cellspacing='0' cellpadding='0'>{cells}</table></qt>"


def _resolve_placeholder(resolver, name):
    try:
        return resolver(name)
    except Exception as exc:  # a broken resolver must not break the hover
        return {"error": str(exc) or type(exc).__name__}


class PlaceholderHighlighter(QSyntaxHighlighter):
    """Formats each valid ``{name}`` of a QTextEdit / QPlainTextEdit like a link (blue, underlined).

    ``names``: a callable returning the names valid in that editor now (or a collection); call
    ``rehighlight()`` after it changes without a text change. Formatting only (QTextLayout formats): the
    text, the undo stack and the modified flag are untouched.
    """

    def __init__(self, editor, names):
        super().__init__(editor.document())
        self._editor = editor
        self._names = names
        self._color = None
        self._format = QTextCharFormat()

    def set_names(self, names):
        self._names = names
        self.rehighlight()

    def _link_format(self):
        color = placeholder_link_color(self._editor)
        if color != self._color:
            self._color = color
            self._format = QTextCharFormat()
            self._format.setForeground(QColor(color))
            self._format.setFontUnderline(True)
            self._format.setUnderlineColor(QColor(color))
        return self._format

    def refresh_color(self):
        """Re-format when the editor's background changed between dark and light."""
        if self._color is not None and placeholder_link_color(self._editor) != self._color:
            self.rehighlight()

    def highlightBlock(self, text):
        spans = placeholder_spans(text, self._names)
        if spans:
            link = self._link_format()
            for start, end, _name in spans:
                self.setFormat(start, end - start, link)


class _PlaceholderLinks(QObject):
    """Link look + live hover tooltip for the placeholders of one editor or QLineEdit (link_placeholders)."""

    _LINE_REFORMAT_EVENTS = (QEvent.Show, QEvent.FontChange, QEvent.StyleChange, QEvent.PaletteChange)

    def __init__(self, widget, names, resolver):
        self._widget = widget
        self._line = isinstance(widget, QLineEdit)
        self._target = widget if self._line else widget.viewport()
        super().__init__(self._target)
        self._names = names
        self._resolver = resolver
        self._shown = None
        self._hand = False
        self._rest_cursor = None
        self.highlighter = None if self._line else PlaceholderHighlighter(widget, self._current_names)
        self._target.setMouseTracking(True)
        self._target.installEventFilter(self)
        if self._line:
            self.refresh()

    def _current_names(self):
        return _placeholder_names(self._names)

    def update(self, names=None, resolver=None):
        if names is not None:
            self._names = names
        if resolver is not None:
            self._resolver = resolver
        self.refresh()

    def refresh(self):
        """Re-apply the link look (after the valid names changed without a text change)."""
        if self.highlighter is not None:
            self.highlighter.rehighlight()
            return
        line = self._widget
        link = QTextCharFormat()
        color = QColor(placeholder_link_color(line))
        link.setForeground(color)
        link.setFontUnderline(True)
        link.setUnderlineColor(color)
        cursor = line.cursorPosition()
        # A QLineEdit takes extra character formats only from an input method event (an empty preedit:
        # the text, the cursor and the undo history stay as they are).
        attributes = [QInputMethodEvent.Attribute(QInputMethodEvent.TextFormat, start - cursor, end - start, link)
                      for start, end, _name in placeholder_spans(line.text(), self._current_names)]
        QCoreApplication.sendEvent(line, QInputMethodEvent("", attributes))

    def _hit(self, pos):
        """``(name, rect or None)`` of the placeholder under ``pos`` (target coordinates), or None."""
        widget = self._widget
        if self._line:
            span = placeholder_at(widget.text(), widget.cursorPositionAt(pos), self._current_names)
            return (span[2], None) if span else None
        cursor = widget.cursorForPosition(pos)
        block = cursor.block()
        span = placeholder_at(block.text(), cursor.positionInBlock(), self._current_names)
        if span is None:
            return None
        first, last = QTextCursor(block), QTextCursor(block)
        first.setPosition(block.position() + span[0])
        last.setPosition(block.position() + span[1])
        left, right = widget.cursorRect(first), widget.cursorRect(last)
        if left.top() == right.top():  # on one line: the pointer must be on the token itself
            rect = QRect(left.left(), left.top(), max(1, right.left() - left.left()), left.height())
            return (span[2], rect) if rect.contains(pos) else None
        return (span[2], None) if left.top() <= pos.y() <= right.bottom() else None  # wrapped token

    def _set_hand(self, on):
        if on == self._hand:
            return
        self._hand = on
        if on:
            self._rest_cursor = self._target.cursor()
            self._target.setCursor(Qt.PointingHandCursor)
        elif self._rest_cursor is not None:
            self._target.setCursor(self._rest_cursor)
        else:
            self._target.unsetCursor()

    def _show(self, name, rect, global_pos):
        tip = placeholder_tooltip(name, _resolve_placeholder(self._resolver, name))
        if rect is not None:
            QToolTip.showText(global_pos, tip, self._target, rect)
        else:
            QToolTip.showText(global_pos, tip, self._target)
        self._shown = name

    def _hide(self):
        self._shown = None
        QToolTip.hideText()

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.MouseMove:
            hit = None if event.buttons() != Qt.NoButton else self._hit(event.position().toPoint())
            self._set_hand(hit is not None)
            if self._shown is not None and (hit is None or hit[0] != self._shown):
                if hit is None:
                    self._hide()
                else:
                    self._show(hit[0], hit[1], event.globalPosition().toPoint())
        elif kind == QEvent.ToolTip:
            hit = self._hit(event.pos())
            if hit is not None:
                self._show(hit[0], hit[1], event.globalPos())
                return True
            if self._shown is not None:
                self._hide()
        elif kind == QEvent.Leave:
            self._set_hand(False)
            if self._shown is not None:
                self._hide()
        elif self._line and kind in self._LINE_REFORMAT_EVENTS:
            self.refresh()
        elif kind == QEvent.Show and self.highlighter is not None:
            self.highlighter.refresh_color()
        return False


def link_placeholders(widget, names, resolver):
    """Show the AI prompt placeholders of a prompt editor (QTextEdit / QPlainTextEdit) or a line (QLineEdit)
    like links, with a tooltip of what each says at the moment of the hover.

    ``names``: a callable returning the names the code replaces in that prompt now (or a collection); only
    those are marked. ``resolver(name)``: called at hover time, returns the value (see placeholder_tooltip).
    The pointer becomes a pointing hand over a placeholder; clicking still places the caret. Calling it
    again on the same widget replaces ``names`` / ``resolver``. Returns the helper (``refresh()``).
    """
    links = getattr(widget, "_placeholder_links", None)
    if links is not None:
        links.update(names, resolver)
        return links
    links = _PlaceholderLinks(widget, names, resolver)
    widget._placeholder_links = links
    return links


def link_described_placeholders(widget, descriptions):
    """link_placeholders for a prompt whose placeholders hold data of each request: ``descriptions`` maps
    each name to what it is filled with, which the tooltip shows."""
    return link_placeholders(widget, *described_placeholder_resolver(descriptions))


def placeholder_label_html(text, names, color=PLACEHOLDER_LINK_COLOR):
    """``text`` as label rich text, each valid placeholder a blue, underlined link; reads the same."""
    def plain(part):
        return html.escape(part, quote=False).replace("\n", "<br>")

    out, pos = [], 0
    for start, end, name in placeholder_spans(text or "", names):
        out.append(plain(text[pos:start]))
        out.append(f"<a href='{_PLACEHOLDER_HREF}{name}' style='color: {color}; text-decoration: underline;'>"
                   f"{html.escape(text[start:end], quote=False)}</a>")
        pos = end
    out.append(plain((text or "")[pos:]))
    return "<span style='white-space: pre-wrap;'>" + "".join(out) + "</span>"


class _LabelPlaceholderLinks(QObject):
    """The live hover tooltip of a label's placeholder links (link_placeholders_in_label)."""

    def __init__(self, label):
        super().__init__(label)
        self._label = label
        self.names = ()
        self.resolver = None
        self.hovered = None
        label.linkHovered.connect(self._link_hovered)
        label.installEventFilter(self)

    def _show(self):
        QToolTip.showText(QCursor.pos(), placeholder_tooltip(
            self.hovered, _resolve_placeholder(self.resolver, self.hovered)), self._label)

    def _link_hovered(self, href):
        if href.startswith(_PLACEHOLDER_HREF):
            self.hovered = href[len(_PLACEHOLDER_HREF):]
            self._show()
        elif self.hovered is not None:
            self.hovered = None
            QToolTip.hideText()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.ToolTip and self.hovered is not None:
            self._show()  # the label's own tooltip (if any) waits until the pointer leaves the link
            return True
        if event.type() == QEvent.Leave and self.hovered is not None:
            self.hovered = None
            QToolTip.hideText()
        return False


def link_placeholders_in_label(label, names, resolver, text=None):
    """Show the placeholders of a QLabel's text like links with the live tooltip of link_placeholders.

    ``text``: the label's plain text (default: the text it was given before, or its current text); call
    this again instead of ``setText`` when the text changes. Word wrap, selection, the context menu and
    the visible text stay as they were; clicking a link opens nothing.
    """
    links = getattr(label, "_placeholder_label_links", None)
    if text is None:
        text = links.text if links is not None else label.text()
    if links is None:
        links = _LabelPlaceholderLinks(label)
        label._placeholder_label_links = links
    links.text, links.names, links.resolver = text, names, resolver
    label.setTextFormat(Qt.RichText)
    label.setOpenExternalLinks(False)
    label.setTextInteractionFlags(label.textInteractionFlags() | Qt.LinksAccessibleByMouse)
    label.setText(placeholder_label_html(text, names))
    return links


class _PlaceholderNameTooltip(QObject):
    def __init__(self, widget, name, resolver):
        super().__init__(widget)
        self.name = name
        self.resolver = resolver
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.ToolTip:
            name = self.name() if callable(self.name) else self.name
            if name:
                QToolTip.showText(event.globalPos(), placeholder_tooltip(
                    name, _resolve_placeholder(self.resolver, name)), obj)
                return True
        return False


def placeholder_tooltip_for(widget, name, resolver):
    """``widget``'s tooltip becomes the live value of placeholder ``name`` (a callable: the name now, e.g.
    the one a combo box has selected), resolved at hover time."""
    helper = _PlaceholderNameTooltip(widget, name, resolver)
    widget._placeholder_name_tooltip = helper
    return helper


def described_placeholder_resolver(descriptions):
    """The resolver of placeholders that hold data of each request: ``descriptions`` maps each name (braces
    optional) to what it is filled with. Returns ``(names, resolver)``."""
    descriptions = {str(name).strip("{}"): text for name, text in dict(descriptions).items()}
    return frozenset(descriptions), lambda name: described_placeholder_value(descriptions, name)


def link_described_placeholders_in_label(label, descriptions, text=None):
    """link_placeholders_in_label for placeholders that hold data of each request (see
    described_placeholder_resolver)."""
    names, resolver = described_placeholder_resolver(descriptions)
    return link_placeholders_in_label(label, names, resolver, text=text)


def target_language_now(owner):
    """What ``{target_lang}`` becomes now for ``owner`` (the main window: its target language selector,
    see TranslatorGUI._prompt_placeholder_value), else its saved output language."""
    resolver = getattr(owner, "_prompt_placeholder_value", None)
    if callable(resolver):
        value = resolver("target_lang")
        if isinstance(value, str) and value.strip():
            return value
    config = getattr(owner, "config", None) or {}
    return str(config.get("output_language") or "English")


# ── Backup browser (the Config Backup Manager's window, for any set of backups) ─────────────────────

def format_backup_size(size_bytes):
    """A backup's size as the backup lists show it (B / KB / MB, whole numbers)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes // 1024} KB"
    return f"{size_bytes // (1024 * 1024)} MB"


def _backup_browser_button(text, background, hover, min_width=180):
    button = QPushButton(text)
    button.setMinimumWidth(min_width)
    button.setMinimumHeight(35)
    button.setStyleSheet(f"""
            QPushButton {{
                background-color: {background};
                color: white;
                padding: 8px 20px;
                font-size: 11pt;
                font-weight: bold;
                border-radius: 4px;
            }}
            QPushButton:hover {{
                background-color: {hover};
            }}
        """)
    return button


class BackupBrowserDialog(QDialog):
    """Other Settings' Config Backup Manager window for any set of backups (also the Glossary Editor's
    Restore Backup): a heading, where the backups are and how many, the backups newest first, and
    Restore Selected / Create New Backup / Open Folder / Delete Selected / Close.

    ``columns``: ``[(header, width)]``. ``rows``: one ``{'cells': [text per column], 'key': ...,
    'colors': {column: colour}}`` per backup, newest first (``colors`` optional); ``key`` is what
    the callbacks get. ``on_restore(key)`` and ``on_delete(key)`` run for the selected row (a
    warning without one; ``on_delete`` returns True when the backup is gone, and its row goes),
    ``on_create()`` and ``on_open_folder()`` as they are; the callbacks ask and report through
    :meth:`message`. A button without a callback is not shown. ``sortable``: a click on a column
    header sorts by it. The caller shows the window (``show`` or ``exec``).
    """

    def __init__(self, parent=None, *, window_title, heading, description, location, columns, rows=(),
                 list_title="Available Backups (Newest First)", on_restore=None, on_create=None,
                 on_open_folder=None, on_delete=None, icon=None, sortable=False):
        super().__init__(parent)
        self._location = location
        self._on_restore = on_restore
        self._on_delete = on_delete
        self._sortable = bool(sortable)
        self.setWindowTitle(window_title)
        if icon is not None:
            self.setWindowIcon(icon)

        # Get screen dimensions and calculate size
        screen = QApplication.primaryScreen().geometry()
        self.resize(int(screen.width() * 0.315), int(screen.height() * 0.4))

        # Main layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # Header
        title_label = QLabel(heading)
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title_label.setFont(title_font)
        main_layout.addWidget(title_label)

        desc_label = QLabel(description)
        desc_label.setStyleSheet("color: gray; font-size: 10pt;")
        main_layout.addWidget(desc_label)

        # Info section
        info_group = QGroupBox("Backup Information")
        info_layout = QVBoxLayout()
        info_layout.setContentsMargins(10, 10, 10, 10)
        self.info_label = QLabel()
        self.info_label.setStyleSheet("color: white; font-size: 10pt;")
        info_layout.addWidget(self.info_label)
        info_group.setLayout(info_layout)
        main_layout.addWidget(info_group)

        # Backup list section
        list_group = QGroupBox(list_title)
        list_layout = QVBoxLayout()
        list_layout.setContentsMargins(10, 10, 10, 10)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(columns))
        self.tree.setHeaderLabels([header for header, _width in columns])
        for index, (_header, width) in enumerate(columns):
            self.tree.setColumnWidth(index, width)
        self.tree.setMinimumHeight(300)
        self.tree.setSelectionMode(QTreeWidget.SingleSelection)
        self.tree.setAlternatingRowColors(True)
        list_layout.addWidget(self.tree)
        list_group.setLayout(list_layout)
        main_layout.addWidget(list_group)

        # Action buttons
        button_group = QGroupBox("Actions")
        button_main_layout = QVBoxLayout()
        button_main_layout.setContentsMargins(10, 10, 10, 10)
        button_main_layout.setSpacing(10)
        button_row1 = QHBoxLayout()
        button_row1.setSpacing(10)
        button_row2 = QHBoxLayout()
        button_row2.setSpacing(10)

        # Primary action buttons (Row 1)
        self.restore_button = _backup_browser_button("✅ Restore Selected", "#28a745", "#218838")
        self.restore_button.clicked.connect(self._restore_selected)
        self.restore_button.setVisible(on_restore is not None)
        button_row1.addWidget(self.restore_button)

        self.create_button = _backup_browser_button("💾 Create New Backup", "#007bff", "#0056b3")
        if on_create is not None:
            self.create_button.clicked.connect(lambda: on_create())
        self.create_button.setVisible(on_create is not None)
        button_row1.addWidget(self.create_button)

        self.folder_button = _backup_browser_button("📁 Open Folder", "#17a2b8", "#117a8b")
        if on_open_folder is not None:
            self.folder_button.clicked.connect(lambda: on_open_folder())
        self.folder_button.setVisible(on_open_folder is not None)
        button_row1.addWidget(self.folder_button)
        button_row1.addStretch()

        # Secondary action buttons (Row 2)
        self.delete_button = _backup_browser_button("🗑️ Delete Selected", "#dc3545", "#c82333")
        self.delete_button.clicked.connect(self._delete_selected)
        self.delete_button.setVisible(on_delete is not None)
        button_row2.addWidget(self.delete_button)
        button_row2.addStretch()

        self.close_button = _backup_browser_button("❌ Close", "#6c757d", "#5a6268", min_width=120)
        self.close_button.clicked.connect(self.close)
        button_row2.addWidget(self.close_button)

        button_main_layout.addLayout(button_row1)
        button_main_layout.addLayout(button_row2)
        button_group.setLayout(button_main_layout)
        main_layout.addWidget(button_group)

        self.setLayout(main_layout)
        self.set_rows(rows)

    def set_rows(self, rows):
        """Show ``rows`` (newest first) and select the first one."""
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        for row in rows:
            item = QTreeWidgetItem([str(cell) for cell in row['cells']])
            item.setData(0, Qt.UserRole, row.get('key'))
            for column, colour in (row.get('colors') or {}).items():
                item.setForeground(column, QBrush(QColor(colour)))
            self.tree.addTopLevelItem(item)
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
        if self._sortable:
            # The rows stay as given (newest first) until a header is clicked
            self.tree.header().setSortIndicator(-1, Qt.AscendingOrder)
            self.tree.setSortingEnabled(True)
        self._refresh_info()

    def _refresh_info(self):
        self.info_label.setText(
            f"📁 Backup Location: {self._location}\n📊 Total Backups: {self.tree.topLevelItemCount()}")

    def selected_key(self):
        """The ``key`` of the selected row, None without a selection."""
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else None

    def message(self, icon, title, text, buttons=None, default=None):
        """A message box of this window (``QMessageBox.exec``'s answer)."""
        box = QMessageBox(self)
        box.setIcon(icon)
        box.setWindowTitle(title)
        box.setText(text)
        if buttons is not None:
            box.setStandardButtons(buttons)
        if default is not None:
            box.setDefaultButton(default)
        box.setWindowIcon(self.windowIcon())
        return box.exec()

    def confirm(self, title, text):
        """A Yes / No question (No is the default); True for Yes."""
        return self.message(QMessageBox.Question, title, text,
                            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _restore_selected(self):
        if self.tree.currentItem() is None:
            self.message(QMessageBox.Warning, "No Selection", "Please select a backup to restore.")
            return
        self._on_restore(self.selected_key())

    def _delete_selected(self):
        item = self.tree.currentItem()
        if item is None:
            self.message(QMessageBox.Warning, "No Selection", "Please select a backup to delete.")
            return
        if self._on_delete(self.selected_key()):
            self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(item))
            self._refresh_info()


def open_qa_prompt_editor(parent, title, label, text, default, on_save, *, role=None, placeholders=None, second=None,
                          about=''):
    """The QA Scanner's prompt editor (AI Truncation Detection and AI image review): a dialog with the prompt
    text, Reset to Default and a Save that hands the text (and the prompt role, when ``role`` is given:
    'system' or 'user') to ``on_save(text, role)``. ``placeholders``: ``{name: what it is filled with}``, shown
    as links with a hover tooltip (``qt_widget_helpers.link_described_placeholders``). ``second``: ``(label, text,
    default)`` of another prompt under the first, a system prompt with its user prompt; Reset puts both back and Save
    calls ``on_save(text, second text)``. ``about``: a line above them."""
    from PySide6.QtWidgets import QButtonGroup, QRadioButton, QTextEdit

    prompt_dlg = QDialog(parent)
    prompt_dlg.setWindowTitle(title)
    prompt_dlg.resize(*((620, 400) if second is None else (760, 620)))
    prompt_dlg.setStyleSheet("background-color: #1e1e1e; color: white;")
    playout = QVBoxLayout(prompt_dlg)
    playout.setContentsMargins(12, 12, 12, 12)

    system_radio = user_radio = None
    if role is not None:
        role_row = QWidget()
        role_h = QHBoxLayout(role_row)
        role_h.setContentsMargins(0, 0, 0, 6)
        role_h.setSpacing(12)

        role_label = QLabel("Send prompt as:")
        role_label.setFont(QFont('Arial', 9))
        role_label.setStyleSheet("color: #9ca3af;")
        role_h.addWidget(role_label)

        _radio_style = """
            QRadioButton {
                color: #e0e0e0;
                font-size: 9pt;
                spacing: 4px;
            }
            QRadioButton::indicator {
                width: 14px;
                height: 14px;
            }
            QRadioButton::indicator:checked {
                background-color: #4a90d9;
                border: 2px solid #6bade0;
                border-radius: 7px;
            }
            QRadioButton::indicator:unchecked {
                background-color: #353535;
                border: 2px solid #555;
                border-radius: 7px;
            }
        """

        system_radio = QRadioButton("System prompt")
        system_radio.setStyleSheet(_radio_style)
        system_radio.setToolTip(
            "The prompt is sent as a system message (role='system').\n"
            "Best for models that support system instructions."
        )
        user_radio = QRadioButton("User prompt")
        user_radio.setStyleSheet(_radio_style)
        user_radio.setToolTip(
            "The prompt is prepended to the user message (role='user').\n"
            "Use this for models that ignore or don't support system prompts."
        )
        if role == 'user':
            user_radio.setChecked(True)
        else:
            system_radio.setChecked(True)

        role_group = QButtonGroup(prompt_dlg)
        role_group.addButton(system_radio, 0)
        role_group.addButton(user_radio, 1)
        role_h.addWidget(system_radio)
        role_h.addWidget(user_radio)
        role_h.addStretch()
        playout.addWidget(role_row)

    def _note(note):
        line = QLabel(note)
        line.setFont(QFont('Arial', 9))
        line.setStyleSheet("color: #9ca3af;")
        line.setWordWrap(True)
        playout.addWidget(line)

    def _field(field_label, field_text, stretch):
        _note(field_label)
        edit = QTextEdit()
        edit.setAcceptRichText(False)
        edit.setPlainText(field_text)
        edit.setFont(QFont('Consolas', 10))
        edit.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: #e0e0e0;
                border: 1px solid #4a5568;
                border-radius: 3px;
                padding: 6px;
            }
        """)
        playout.addWidget(edit, stretch)
        return edit

    if about:
        _note(about)
    p_edit = _field(label, text, 2)
    if placeholders:
        link_described_placeholders(p_edit, placeholders)
    second_edit = _field(second[0], second[1], 1) if second is not None else None

    btn_row = QHBoxLayout()
    reset_btn = QPushButton("🔄 Reset to Default")
    reset_btn.setStyleSheet(
        "QPushButton { background-color: #ffc107; color: black; padding: 6px 14px; "
        "border-radius: 3px; font-weight: bold; } "
        "QPushButton:hover { background-color: #e0a800; }"
    )

    def _reset_all_defaults():
        reply = QMessageBox.question(
            prompt_dlg, "Confirm Reset",
            ("Are you sure you want to reset the prompt to its default?" if second is None else
             "Are you sure you want to reset both prompts to their defaults?") + "\nThis action cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            p_edit.setPlainText(default)
            if second_edit is not None:
                second_edit.setPlainText(second[2])
            if system_radio is not None:
                system_radio.setChecked(True)
    reset_btn.clicked.connect(_reset_all_defaults)
    btn_row.addWidget(reset_btn)
    btn_row.addStretch()

    save_btn = QPushButton("💾 Save")
    save_btn.setStyleSheet(
        "QPushButton { background-color: #28a745; color: white; padding: 6px 14px; "
        "border-radius: 3px; font-weight: bold; } "
        "QPushButton:hover { background-color: #218838; }"
    )

    def _save_prompt():
        new_role = None if role is None else ('user' if user_radio.isChecked() else 'system')
        on_save(p_edit.toPlainText().strip(), new_role if second_edit is None else second_edit.toPlainText().strip())
        flash_saved(save_btn, then=prompt_dlg.accept)
    save_btn.clicked.connect(_save_prompt)
    btn_row.addWidget(save_btn)

    cancel_btn = QPushButton("Cancel")
    cancel_btn.setStyleSheet(
        "QPushButton { background-color: #6c757d; color: white; padding: 6px 14px; "
        "border-radius: 3px; } "
        "QPushButton:hover { background-color: #5a6268; }"
    )
    cancel_btn.clicked.connect(prompt_dlg.reject)
    btn_row.addWidget(cancel_btn)

    playout.addLayout(btn_row)
    prompt_dlg.show()
    return prompt_dlg


class FlowLayout(QLayout):
    """Compact wrapping layout used by metadata tag chips and the Book Details action / chapter header rows
    (EPUB Library) and the Interactive Images character cards (hidden widgets take no room)."""

    def __init__(self, parent=None, horizontal_spacing=8, vertical_spacing=8):
        super().__init__(parent)
        self._items = []
        self._horizontal_spacing = int(horizontal_spacing)
        self._vertical_spacing = int(vertical_spacing)
        self._heights = {}      # {width: height} and the smallest size, until something in the row changes: a
        self._minimum = None    # list of rows asks for them again and again while it lays itself out
        self.setContentsMargins(0, 0, 0, 0)

    def invalidate(self):
        self._heights = {}
        self._minimum = None
        super().invalidate()

    def addItem(self, item):
        self._items.append(item)
        self.invalidate()

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index):
        if 0 <= index < len(self._items):
            item = self._items.pop(index)
            self.invalidate()
            return item
        return None

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        width = max(0, int(width))
        if width not in self._heights:
            self._heights[width] = self._do_layout(QRect(0, 0, width, 0), True)
        return self._heights[width]

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        if self._minimum is not None:
            return QSize(self._minimum)
        size = QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        left, top, right, bottom = self.getContentsMargins()
        self._minimum = size + QSize(left + right, top + bottom)
        return QSize(self._minimum)

    def _do_layout(self, rect, test_only):
        left, top, right, bottom = self.getContentsMargins()
        available = rect.adjusted(left, top, -right, -bottom)
        x = available.x()
        y = available.y()
        line_height = 0
        line = []   # (item, x, hint) of the current line: placed centred on the line's height

        def place_line():
            if not test_only:
                for line_item, line_x, line_hint in line:
                    offset = (line_height - line_hint.height()) // 2
                    line_item.setGeometry(QRect(QPoint(line_x, y + offset), line_hint))
            line.clear()

        for item in self._items:
            if item.isEmpty():
                continue
            hint = item.sizeHint().expandedTo(item.minimumSize())
            next_x = x + hint.width()
            if (line_height > 0
                    and next_x > available.right() + 1):
                place_line()
                x = available.x()
                y += line_height + self._vertical_spacing
                next_x = x + hint.width()
                line_height = 0

            line.append((item, x, hint))
            x = next_x + self._horizontal_spacing
            line_height = max(line_height, hint.height())
        place_line()

        return max(0, y + line_height - rect.y() + bottom)


class FlowRow(QWidget):
    """A row of buttons in a :class:`FlowLayout` that asks for the height of its lines at its current width.
    (A box layout inside a box layout uses the size hint, which Qt computes for the narrowest wrap: empty
    space under the row.)"""

    def __init__(self, horizontal_spacing=8, vertical_spacing=8, parent=None):
        super().__init__(parent)
        self.flow = FlowLayout(self, horizontal_spacing=horizontal_spacing, vertical_spacing=vertical_spacing)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)   # exactly the lines' height, no spare room
        self._last_height = -1

    def _height(self):
        width = self.width()
        return self.flow.heightForWidth(width) if width > 0 else self.flow.minimumSize().height()

    def sizeHint(self):
        return QSize(self.flow.minimumSize().width(), self._height())

    def minimumSizeHint(self):
        return QSize(self.flow.minimumSize().width(), self._height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        height = self._height()
        if height != self._last_height:
            self._last_height = height
            self.updateGeometry()
