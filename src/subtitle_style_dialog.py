"""PySide6 editor of the subtitle style (``subtitle_style``): opened from Other Settings > Subtitles and from the "Video
translation" question."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QColorDialog, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFontComboBox, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout,
                               QWidget)

import subtitle_settings
import subtitle_style as st
from hf_search_dialog import DIALOG_STYLE
from ollama_settings_dialog import _styled_checkbox
from qt_widget_helpers import dialog_button, saved_beep, style_combo

_SMALL_BUTTON = ("QPushButton { background-color: #3a3a3a; color: white; border: 1px solid #555555; border-radius: 4px;"
                 " padding: 4px 10px; } QPushButton:hover { background-color: #4a4a4a; }"
                 " QPushButton:disabled { color: #777777; }")


def edit_style(owner: Any, values: Dict[str, Any], output_format: str) -> Optional[Dict[str, Any]]:
    """The style editor over ``owner``; the changed config keys, None when it was closed."""
    dialog = StyleDialog(values, output_format, owner)
    try:
        return dialog.values() if dialog.exec() == QDialog.Accepted else None
    finally:
        dialog.deleteLater()


class StylePreview(QWidget):
    """The style on a picture, drawn like a player would."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(170)
        self.line = ""

    def show_style(self, line: str) -> None:
        self.line = line
        self.update()

    def paintEvent(self, _event: Any) -> None:
        values = st.editor_values(self.line)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.rect())
        sky = QLinearGradient(area.topLeft(), area.bottomRight())
        for at, color in ((0.0, "#3b5d7d"), (0.55, "#8aa6b8"), (1.0, "#d8cdb4")):
            sky.setColorAt(at, QColor(color))
        painter.fillRect(area, sky)
        scale = 0.42   # the picture shows a part of the screen: about 400 of its 1080 lines
        font = QFont(values["font"])
        font.setPixelSize(max(1, round(values["size"] * scale * 0.8)))   # libass measures ascent + descent
        font.setBold(values["bold"])
        font.setItalic(values["italic"])
        font.setUnderline(values["underline"])
        measure = QFontMetricsF(font)
        width, height = measure.horizontalAdvance(st.PREVIEW_TEXT), measure.height()
        column, row = (values["alignment"] - 1) % 3, (values["alignment"] - 1) // 3
        left, right, edge = (values[name] * scale for name in ("margin_left", "margin_right", "margin_vertical"))
        x = (left, (area.width() + left - right - width) / 2, area.width() - right - width)[column]
        y = (area.height() - edge - height, (area.height() - height) / 2, edge)[row]
        path = QPainterPath()
        path.addText(x, y + measure.ascent(), font, st.PREVIEW_TEXT)

        def color(name: str) -> QColor:
            made = QColor(values[name])
            made.setAlphaF(values[name.replace("_color", "") + "_opacity"] / 100)
            return made

        outline, shadow = values["outline"] * scale, values["shadow"] * scale
        if values["box"]:
            box = QRectF(x, y, width, height).adjusted(-outline, -outline, outline, outline)
            if shadow:
                painter.fillRect(box.translated(shadow, shadow), color("shadow_color"))
            painter.fillRect(box, color("outline_color"))
        else:
            def stroke(name: str) -> QPen:
                return QPen(color(name), outline * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            if shadow:
                painter.setPen(stroke("shadow_color") if outline else Qt.NoPen)
                painter.setBrush(color("shadow_color"))
                painter.drawPath(path.translated(shadow, shadow))
            if outline:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(stroke("outline_color"))
                painter.drawPath(path)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color("color"))
        painter.drawPath(path)


class StyleDialog(QDialog):
    """``values``: the four config keys of ``subtitle_settings.style_values``."""

    def __init__(self, values: Dict[str, Any], output_format: str = "same", owner: Any = None):
        from relations_diagram_dialog import _inherited_sheet
        super().__init__(None)   # no Qt parent: the stylesheets above would restyle the number boxes
        self.owner = owner if isinstance(owner, QWidget) else None
        self.output_format = output_format
        self.line = str(values.get(st.STYLE_KEY) or "")
        self.font_file = str(values.get(st.FONT_FILE_KEY) or "")
        self.setWindowTitle(st.EDITOR_TITLE)
        self.setWindowModality(Qt.ApplicationModal)
        if self.owner is not None:
            self.setWindowIcon(self.owner.windowIcon())
        self.setStyleSheet(_inherited_sheet(self.owner) + DIALOG_STYLE)
        box = QVBoxLayout(self)
        box.setContentsMargins(16, 14, 16, 12)
        box.setSpacing(8)

        top = QHBoxLayout()
        self.mode = self._combo(st.STYLE_MODES)
        self.mode.setCurrentIndex(max(0, self.mode.findData(values.get(st.MODE_KEY))))
        top.addWidget(self.mode)
        top.addStretch()
        self.load = self._button(st.LOAD_BUTTON, self.load_style)
        self.reset = self._button(st.RESET_BUTTON, lambda: self.show_line(""))
        top.addWidget(self.load)
        top.addWidget(self.reset)
        box.addLayout(top)

        self.preview = StylePreview()
        box.addWidget(self.preview)
        self.fields: Dict[str, Any] = {}
        self.labels: Dict[str, QLabel] = {}
        self.form = QWidget()
        grid = QGridLayout(self.form)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self._build(grid)
        box.addWidget(self.form)

        self.override = _styled_checkbox(st.OVERRIDE_LABEL)
        self.override.setToolTip(st.OVERRIDE_TIP)
        self.override.setChecked(bool(values.get(st.OVERRIDE_KEY)))
        box.addWidget(self.override)
        self.note = QLabel(st.NOTES.get(output_format, ""))
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #9aa0a6;")
        box.addWidget(self.note)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.save, cancel = dialog_button("💾 Save", "save"), dialog_button("Cancel", "close")
        self.save.setDefault(True)
        self.save.clicked.connect(self._save)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(self.save)
        buttons.addWidget(cancel)
        box.addLayout(buttons)

        self.mode.currentIndexChanged.connect(lambda _index: self._mode_changed())
        self.show_line(self.line)
        self._mode_changed()

    # ---- the fields ------------------------------------------------------------------------------------------------

    @staticmethod
    def _combo(rows: Any) -> QComboBox:
        combo = QComboBox()
        for value, text in rows:
            combo.addItem(text, value)
        style_combo(combo)
        return combo

    @staticmethod
    def _button(text: str, run: Any) -> QPushButton:
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.setStyleSheet(_SMALL_BUTTON)
        button.clicked.connect(lambda _checked=False: run())
        return button

    def _number(self, high: int, decimals: int = 0, low: int = 0) -> Any:
        spin = QDoubleSpinBox() if decimals else QSpinBox()
        if decimals:
            spin.setDecimals(decimals)
        spin.setRange(low, high)
        spin.setFixedWidth(96)
        spin.setFocusPolicy(Qt.StrongFocus)
        spin.wheelEvent = lambda event: event.ignore()
        spin.valueChanged.connect(lambda _value: self._edited())
        return spin

    def _label(self, key: str, text: str) -> QLabel:
        self.labels[key] = label = QLabel(text)
        return label

    def _build(self, grid: QGridLayout) -> None:
        names = {key: label for key, label, _kind in st.EDITOR_FIELDS}

        def add(key: str, widget: Any, row: int, column: int, label: bool = True, span: int = 1) -> None:
            self.fields[key] = widget
            if label:
                grid.addWidget(self._label(key, names[key]), row, column)
                column += 1
            grid.addWidget(widget, row, column, 1, span, Qt.AlignLeft)

        font = QFontComboBox()
        font.wheelEvent = lambda event: event.ignore()
        style_combo(font)
        font.setFixedWidth(230)
        font.currentTextChanged.connect(lambda _text: self._edited())
        add("font", font, 0, 0, span=2)
        self.pick_font = self._button(st.FONT_FILE_BUTTON, self.choose_font_file)
        self.pick_font.setToolTip(st.FONT_FILE_TIP)
        self.font_name = QLabel("")
        self.font_name.setTextFormat(Qt.RichText)
        self.font_name.linkActivated.connect(lambda _link: self._set_font_file(""))
        grid.addWidget(self.pick_font, 0, 3, Qt.AlignLeft)
        grid.addWidget(self.font_name, 0, 4, 1, 3)
        add("size", self._number(400, 1, 1), 1, 0)
        switches = QHBoxLayout()
        switches.setSpacing(18)
        for key in ("bold", "italic", "underline"):
            self.fields[key] = check = _styled_checkbox(names[key])
            check.toggled.connect(lambda _on: self._edited())
            switches.addWidget(check)
        switches.addStretch()
        grid.addLayout(switches, 1, 2, 1, 5)
        for row, key in enumerate(("color", "outline_color", "shadow_color"), 2):
            add(key, self._button("", lambda key=key: self.pick_color(key)), row, 0)
            self.fields[key].setFixedWidth(96)
            add(key.replace("_color", "") + "_opacity", self._number(100), row, 2)
        add("outline", self._number(100, 1), 3, 4)
        add("shadow", self._number(100, 1), 4, 4)
        self.fields["box"] = box = _styled_checkbox(names["box"])
        box.toggled.connect(lambda _on: self._edited())
        grid.addWidget(box, 2, 4, 1, 2)
        position = self._combo(st.ALIGNMENTS)
        position.currentIndexChanged.connect(lambda _index: self._edited())
        add("alignment", position, 5, 0)
        add("margin_vertical", self._number(1000), 5, 2)
        add("margin_left", self._number(1000), 6, 0)
        add("margin_right", self._number(1000), 6, 2)
        grid.setColumnStretch(6, 1)

    def _shown(self) -> Dict[str, Any]:
        """What the fields say."""
        values = {}
        for key, _label, kind in st.EDITOR_FIELDS:
            field = self.fields[key]
            values[key] = (field.isChecked() if kind == "bool" else field.text() if kind == "color"
                           else field.currentText() if kind == "font" else field.currentData() if kind == "alignment"
                           else field.value())
        return values

    def show_line(self, line: str) -> None:
        """Fill the fields from a style line."""
        self._filling = True
        try:
            self.line = line
            for key, value in st.editor_values(line).items():
                field = self.fields[key]
                if key in ("color", "outline_color", "shadow_color"):
                    self._show_color(field, value)
                elif key == "font":
                    field.setEditText(value)
                elif key == "alignment":
                    field.setCurrentIndex(max(0, field.findData(value)))
                elif isinstance(value, bool):
                    field.setChecked(value)
                else:
                    field.setValue(value)
        finally:
            self._filling = False
        self._edited()

    def _edited(self) -> None:
        if getattr(self, "_filling", True):
            return
        self.line = st.with_values(self.line, self._shown())
        self.preview.show_style(self.line if self.mode.currentData() == "custom" else "")

    def _mode_changed(self) -> None:
        custom = self.mode.currentData() == "custom"
        for widget in (self.form, self.override, self.reset):
            widget.setEnabled(custom)
        for key, field in self.fields.items():   # what the output format drops is grey
            kept = st.applies(key, self.output_format)
            field.setEnabled(kept)
            if key in self.labels:
                self.labels[key].setStyleSheet("" if kept else "color: #6f757c;")
        self.pick_font.setEnabled(self.output_format in ("same", "ass"))
        self.override.setEnabled(custom and self.output_format in ("same", "ass"))
        self._set_font_file(self.font_file)
        self._edited()

    # ---- colours, fonts and files ----------------------------------------------------------------------------------

    @staticmethod
    def _show_color(button: QPushButton, color: str) -> None:
        dark = QColor(color).lightness() > 130
        button.setText(color)
        button.setStyleSheet(f"QPushButton {{ background-color: {color}; color: {'#111111' if dark else 'white'};"
                             " border: 1px solid #777777; border-radius: 4px; padding: 4px 6px; }"
                             " QPushButton:disabled { background-color: #333333; color: #777777; }")

    def pick_color(self, key: str) -> None:
        name = next(label for field, label, _kind in st.EDITOR_FIELDS if field == key)
        color = QColorDialog.getColor(QColor(self.fields[key].text()), self, name)
        if color.isValid():
            self._show_color(self.fields[key], color.name().upper())
            self._edited()

    def _set_font_file(self, path: str) -> None:
        self.font_file = path
        self.font_name.setText(f"{os.path.basename(path)} <a href='x' style='color: #f07070;'>✕</a>" if path else "")
        self.font_name.setToolTip(path)
        if path and os.path.isfile(path):   # the preview can draw it
            QFontDatabase.addApplicationFont(path)

    def choose_font_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, st.FONT_FILE_BUTTON, os.path.dirname(self.font_file),
                                                    "Fonts (*.ttf *.otf *.ttc)")
        if path:
            self.use_font_file(path)

    def use_font_file(self, path: str) -> None:
        try:
            family = st.font_family(path)
        except ValueError as exc:
            QMessageBox.warning(self, st.EDITOR_TITLE, str(exc))
            return
        self._set_font_file(os.path.abspath(path))
        self.fields["font"].setEditText(family)

    def load_style(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, st.LOAD_BUTTON.split(" ", 1)[1], "", "ASS styles (*.ass *.ssa)")
        if path:
            self.use_style_file(path)

    def use_style_file(self, path: str) -> None:
        try:
            styles = st.load_styles(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, st.EDITOR_TITLE, str(exc))
            return
        names, name = [name for name, _line in styles], styles[0][0]
        if len(styles) > 1:
            text = st.LOAD_TEXT.format(name=os.path.basename(path), count=len(styles))
            name, chosen = QInputDialog.getItem(self, st.LOAD_TITLE, text, names, 0, False)
            if not chosen:
                return
        self.mode.setCurrentIndex(self.mode.findData("custom"))
        self.show_line(styles[names.index(name)][1])

    # ---- the answer ------------------------------------------------------------------------------------------------

    def values(self) -> Dict[str, Any]:
        return {st.MODE_KEY: self.mode.currentData(), st.STYLE_KEY: "" if st.is_plain(self.line) else self.line,
                st.OVERRIDE_KEY: self.override.isChecked(), st.FONT_FILE_KEY: self.font_file}

    def _save(self) -> None:
        saved_beep()
        self.accept()

    def showEvent(self, event: Any) -> None:
        from relations_diagram_dialog import _stay_above
        if not getattr(self, "_placed", False):
            self._placed = True
            _stay_above(self, self.owner)
        super().showEvent(event)


class StyleRow(QWidget):
    """``Style: <summary> [Change…]``; ``changed(values)`` gets the config keys the editor changed."""

    def __init__(self, values: Dict[str, Any], output_format: Any, changed: Any = None, owner: Any = None):
        super().__init__()
        self.style_values = dict(values)
        self.output_format = output_format   # the format's id, or a function that returns it
        self.changed, self.owner = changed, owner
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(QLabel(st.STYLE_LABEL))
        self.text = QLabel("")
        self.text.setStyleSheet("color: #9ec7ec;")
        row.addWidget(self.text)
        self.button = StyleDialog._button(st.CHANGE_BUTTON, self.change)
        row.addWidget(self.button)
        row.addStretch()
        self.show_values(self.style_values)

    def show_values(self, values: Dict[str, Any]) -> None:
        self.style_values = dict(values)
        self.text.setText(subtitle_settings.style_summary(values))

    def change(self) -> None:
        output_format = self.output_format() if callable(self.output_format) else self.output_format
        values = edit_style(self.owner or self.window(), self.style_values, output_format)
        if values is not None:
            self.show_values(values)
            if self.changed is not None:
                self.changed(values)