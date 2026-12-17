"""Glossary Editor: the change history (diff tracker) toggle and window (PySide6).

The toggle and the "🕓 Diff History" button sit in the Glossary Editor tab's toolbar, next to "📂 Backups"
(:func:`add_editor_controls`). The window lists the glossary's versions (``glossary_history``) and shows what
changed between two of them, like a GitHub diff: per entry (added / removed / modified, with each changed
field) and per line of the file. Both views filter by kind of change, entry type, field and text.
"""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QBrush, QColor, QFont, QFontMetrics, QGuiApplication, QTextBlockFormat, QTextCharFormat, QTextCursor, QTextDocument,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPushButton, QSplitter, QTabWidget, QTextBrowser, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

import glossary_history as gh

ADDED = "#3fb950"
REMOVED = "#f85149"
MODIFIED = "#d29922"
KIND_COLOURS = {"added": ADDED, "removed": REMOVED, "modified": MODIFIED}
KIND_MARKS = {"added": "+", "removed": "−", "modified": "~"}
KIND_NAMES = {"added": "Added", "removed": "Removed", "modified": "Modified"}
BUTTON = ("QPushButton {{ background-color: {0}; color: white; padding: 6px 10px; font-weight: bold; "
          "border-radius: 3px; }} QPushButton:hover {{ background-color: {1}; }} "
          "QPushButton:disabled {{ background-color: #2d3748; color: #666; }}")
KIND_BUTTON = ("QPushButton {{ background-color: #2d3748; color: #9ca3af; padding: 5px 10px; border-radius: 3px; "
               "border: 1px solid #4a5568; font-weight: bold; }} QPushButton:checked {{ background-color: {0}; "
               "color: white; border-color: {0}; }}")
#: File diff line kinds: (background, text colour, mark), GitHub's dark diff colours
LINE_STYLES = {"added": ("#12361f", "#aff5b4", "+"), "removed": ("#4a1d1f", "#ffdcd7", "-"),
               "context": ("#0d1117", "#c9d1d9", " "), "hunk": ("#1c2b41", "#79c0ff", "")}
WRAP_SETTING = "glossary_diff_text_wrap"


def _char_format(colour: str) -> QTextCharFormat:
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(colour))
    return fmt
TIP = ("Keeps every saved version of this glossary in Backups/History and shows what changed between them, "
       "like a GitHub diff: editor saves, extractions, refinements, minimal passes, restores and changes made "
       "outside the editor, unified glossary merges. Every deduplication pass of a run (each batch, chunk or "
       "merge) is kept too, with what it removed, merged or changed, and every run a stop ended, with what it "
       "left behind.")


def _save_config(gm) -> None:
    from translator_gui import CONFIG_FILE as _cfg_path
    from config_store import save_config_file  # backup, encrypted keys, atomic write
    save_config_file(gm.config, _cfg_path)


def _glossary_path(gm) -> str:
    try:
        return gm.editor_file_entry.text().strip()
    except Exception:
        return ""


def set_tracking(gm, on: bool) -> None:
    """Turn the diff tracker on or off, save the setting, record the open glossary as the baseline, and keep
    every toggle showing it."""
    path = _glossary_path(gm)
    first = gh.set_enabled(gm.config, on, path if path and os.path.isfile(path) else "")
    _save_config(gm)
    for box in list(getattr(gm, "_diff_tracking_boxes", [])):
        try:
            if box.isChecked() != bool(on):
                box.blockSignals(True)
                box.setChecked(bool(on))
                box.blockSignals(False)
                # the styled tick follows stateChanged, which the blocked signals skipped
                update_tick = getattr(box, "_update_checkmark", None)
                if update_tick:
                    update_tick()
        except RuntimeError:
            gm._diff_tracking_boxes.remove(box)
    dialog = getattr(gm, "_glossary_history_dialog", None)
    try:
        if dialog is not None and dialog.isVisible():
            dialog.refresh()  # the baseline just recorded, and "tracking on/off" under the versions
    except RuntimeError:
        pass
    if on:
        where = f" (baseline: {os.path.basename(path)})" if first else ""
        gm.append_log(f"🕓 Glossary diff tracking on: every change is kept in Backups/History{where}")
    else:
        gm.append_log("🕓 Glossary diff tracking off: the history already recorded is kept")


def _tracking_box(gm, text):
    box = gm._create_styled_checkbox(text)
    box.setChecked(gh.enabled(gm.config))
    box.toggled.connect(lambda on: set_tracking(gm, on))
    gm.__dict__.setdefault("_diff_tracking_boxes", []).append(box)
    return box


def add_editor_controls(gm, parent, toolbar_layout, reload_editor, tooltip=lambda text: text) -> None:
    """The Glossary Editor toolbar's "Track changes" toggle and "🕓 Diff History" button."""
    box = _tracking_box(gm, "Track changes")
    box.setToolTip(tooltip(TIP))
    toolbar_layout.addWidget(box)
    button = QPushButton("🕓 Diff History")
    button.setStyleSheet(BUTTON.format("#4c3f78", "#5d4e90"))
    button.setToolTip(tooltip("Every saved version of this glossary and what changed between them"))
    button.clicked.connect(lambda: open_history_dialog(gm, parent, reload_editor))
    toolbar_layout.addWidget(button)


def open_history_dialog(gm, parent, reload_editor=None):
    path = _glossary_path(gm)
    if not path or not os.path.isfile(path):
        QMessageBox.warning(parent, "No File", "Load a glossary in the Glossary Editor first.")
        return None
    dialog = GlossaryHistoryDialog(gm, parent, path, reload_editor)
    dialog.show()
    gm._glossary_history_dialog = dialog  # keep it alive (no Qt parent)
    return dialog


class GlossaryHistoryDialog(QDialog):
    """No Qt parent, like Backup Settings: the Glossary Manager's sheet would replace the spinbox buttons and
    leave the window black. It takes the sheets above without their spinbox rules and stays above its owner."""

    def __init__(self, gm, parent, path, reload_editor=None):
        from relations_diagram_dialog import _inherited_sheet, _plain_spinbox, _stay_above
        super().__init__(None)
        self.gm, self.path, self.reload_editor = gm, path, reload_editor
        self.owner_window = parent.window()
        self._stay_above = _stay_above
        self.rows: list[dict] = []
        self.result: dict = {"changes": [], "lines": []}
        self._compared: dict = {}  # compare() results of this window, until the history changes
        self._lines_stale = True  # the File diff tab renders when it is shown
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(250)
        self._search_timer.timeout.connect(self._apply_filters)
        self.setWindowTitle(f"Diff History - {os.path.basename(path)}")
        self.setWindowIcon(self.owner_window.windowIcon())
        self.setFont(parent.font())
        self.setStyleSheet(_inherited_sheet(parent) + "QDialog { background-color: #1e1e1e; color: white; }")
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.72), int(screen.height() * 0.78))
        try:
            parent.window().finished.connect(self.close)
        except Exception:
            pass

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 10)
        title = QLabel("Glossary Diff History")
        title.setStyleSheet("font-size: 18pt; font-weight: bold;")
        layout.addWidget(title)
        where = QLabel(f"{path}\nHistory: {gh.history_dir(path)}")
        where.setStyleSheet("color: gray; font-size: 9pt;")
        where.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(where)

        # tracking is turned on and off by the editor toolbar's "Track changes" toggle only
        settings = QHBoxLayout()
        settings.addWidget(QLabel("Versions to keep:"))
        self.keep_spin = _plain_spinbox(0, 99999, gh.max_versions(gm.config), width=96)
        settings.addWidget(self.keep_spin)
        keep_hint = QLabel("(0 = unlimited; the oldest go first)")
        keep_hint.setStyleSheet("color: gray; font-size: 9pt;")
        settings.addWidget(keep_hint)
        self.save_btn = QPushButton("💾 Save")
        self.save_btn.setStyleSheet(BUTTON.format("#15803d", "#16a34a"))
        self.save_btn.clicked.connect(self._save_settings)
        settings.addWidget(self.save_btn)
        settings.addStretch()
        layout.addLayout(settings)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_versions())
        splitter.addWidget(self._build_diff())
        # the versions list gets half the window: its "What" column carries the dedup pass's source and phase
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([int(self.width() * 0.5), int(self.width() * 0.5)])
        layout.addWidget(splitter, 1)

        buttons = QHBoxLayout()
        self.restore_btn = QPushButton("⏪ Restore this version")
        self.restore_btn.setStyleSheet(BUTTON.format("#0f766e", "#14897f"))
        self.restore_btn.clicked.connect(self._restore)
        buttons.addWidget(self.restore_btn)
        copy_btn = QPushButton("📋 Copy diff")
        copy_btn.setStyleSheet(BUTTON.format("#4a5568", "#5a6a80"))
        copy_btn.clicked.connect(self._copy)
        buttons.addWidget(copy_btn)
        export_btn = QPushButton("💾 Export diff…")
        export_btn.setStyleSheet(BUTTON.format("#4a5568", "#5a6a80"))
        export_btn.clicked.connect(self._export)
        buttons.addWidget(export_btn)
        folder_btn = QPushButton("📂 History folder")
        folder_btn.setStyleSheet(BUTTON.format("#6b5b3a", "#7d6b48"))
        folder_btn.clicked.connect(self._open_folder)
        buttons.addWidget(folder_btn)
        buttons.addStretch()
        clear_btn = QPushButton("🗑 Clear history")
        clear_btn.setStyleSheet(BUTTON.format("#991b1b", "#b91c1c"))
        clear_btn.clicked.connect(self._clear)
        buttons.addWidget(clear_btn)
        close_btn = QPushButton("Close")
        close_btn.setStyleSheet(BUTTON.format("#4a5568", "#5a6a80"))
        close_btn.clicked.connect(self.close)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        gh.catch_up(path, gm.config, "opened")
        self.refresh()

    # ------------------------------------------------------------------------------------------ layout
    def showEvent(self, event):
        self._stay_above(self, self.owner_window)
        super().showEvent(event)

    def _combo(self, items=()):
        from qt_widget_helpers import style_combo
        combo = QComboBox()
        combo.addItems(list(items))
        style_combo(combo)
        return combo

    def _build_versions(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 6, 0)
        head = QLabel("Versions")
        head.setStyleSheet("font-weight: bold; font-size: 11pt;")
        layout.addWidget(head)
        filters = QHBoxLayout()
        self.operation_combo = self._combo(gh.OPERATION_FILTERS)
        self.operation_combo.currentIndexChanged.connect(lambda _i: self._fill_versions())
        filters.addWidget(self.operation_combo, 1)
        self.hide_empty = self.gm._create_styled_checkbox("Hide versions without entry changes")
        self.hide_empty.toggled.connect(lambda _on: self._fill_versions())
        filters.addWidget(self.hide_empty)
        layout.addLayout(filters)
        self.what_filter = QLineEdit()
        self.what_filter.setPlaceholderText("Filter What…")
        self.what_filter.setToolTip("Keep the versions whose What (and its full context) has these words, "
                                    "e.g. \"chunk 2/3\", \"stop extraction\"")
        self.what_filter.setClearButtonEnabled(True)
        self.what_filter.textChanged.connect(lambda _text: self._fill_versions())  # live as you type
        layout.addWidget(self.what_filter)
        self.version_search = QLineEdit()
        self.version_search.setPlaceholderText("Versions that changed a name or value… (Enter)")
        self.version_search.setToolTip("Keep the versions whose changes mention this name or value")
        self.version_search.returnPressed.connect(self._fill_versions)
        self.version_search.textChanged.connect(lambda text: self._fill_versions() if not text else None)
        layout.addWidget(self.version_search)

        self.version_tree = QTreeWidget()
        self.version_tree.setHeaderLabels(["When", "What", "+", "−", "~", "Entries"])
        self.version_tree.setRootIsDecorated(False)
        self.version_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.version_tree.setToolTip("Select one version to see what it changed, or two to compare them")
        header = self.version_tree.header()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setStretchLastSection(False)  # What gets the room, not Entries
        self.version_tree.itemSelectionChanged.connect(self._show_selected)
        layout.addWidget(self.version_tree, 1)
        self.version_count = QLabel("")
        self.version_count.setStyleSheet("color: gray; font-size: 9pt;")
        layout.addWidget(self.version_count)
        return panel

    def _build_diff(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 0, 0, 0)
        compare_row = QHBoxLayout()
        compare_row.addWidget(QLabel("Compare with:"))
        self.base_combo = self._combo()
        self.base_combo.setToolTip("What the selected version is compared with")
        self.base_combo.currentIndexChanged.connect(lambda _i: self._show_selected(from_base=True))
        compare_row.addWidget(self.base_combo, 1)
        layout.addLayout(compare_row)
        self.compare_label = QLabel("")
        self.compare_label.setWordWrap(True)
        self.compare_label.setStyleSheet("color: #cbd5e1;")
        layout.addWidget(self.compare_label)

        filters = QHBoxLayout()
        self.kind_buttons = {}
        for kind in gh.CHANGE_KINDS:
            button = QPushButton(KIND_NAMES[kind])
            button.setCheckable(True)
            button.setChecked(True)
            button.setStyleSheet(KIND_BUTTON.format(KIND_COLOURS[kind]))
            button.toggled.connect(lambda _on: self._apply_filters())
            filters.addWidget(button)
            self.kind_buttons[kind] = button
        filters.addSpacing(8)
        self.type_combo = self._combo(["All types"])
        self.type_combo.currentIndexChanged.connect(lambda _i: self._apply_filters())
        filters.addWidget(self.type_combo)
        self.field_combo = self._combo(["Any field"])
        self.field_combo.setToolTip("Keep the entries where this field changed")
        self.field_combo.currentIndexChanged.connect(lambda _i: self._apply_filters())
        filters.addWidget(self.field_combo)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search names and values…")
        self.search.textChanged.connect(lambda _t: self._search_timer.start())  # after a pause in typing
        filters.addWidget(self.search, 1)
        self.wrap_box = self.gm._create_styled_checkbox("⤶ Text wrap")
        self.wrap_box.setToolTip("Show long names and values on several lines instead of cutting them off")
        self.wrap_box.setChecked(bool(self.gm.config.get(WRAP_SETTING, False)))
        self.wrap_box.toggled.connect(self._set_wrap)
        filters.addWidget(self.wrap_box)
        layout.addLayout(filters)

        self.tabs = QTabWidget()
        self.entry_tree = QTreeWidget()
        self.entry_tree.setHeaderLabels(["", "Type", "Raw name", "Translation", "Changed fields"])
        self.entry_tree.setAlternatingRowColors(False)
        self._set_wrap(self.wrap_box.isChecked(), save=False)
        header = self.entry_tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Interactive)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Interactive)
        self.entry_tree.setColumnWidth(2, 200)
        self.entry_tree.setColumnWidth(4, 180)
        self.tabs.addTab(self.entry_tree, "Entries")

        file_tab = QWidget()
        file_layout = QVBoxLayout(file_tab)
        file_layout.setContentsMargins(0, 4, 0, 0)
        context_row = QHBoxLayout()
        context_row.setContentsMargins(8, 0, 0, 0)  # off the tab's border
        context_row.addWidget(QLabel("Unchanged lines around each change:"))
        self.context_combo = self._combo(["3", "10", "All"])
        self.context_combo.setMinimumWidth(90)
        self.context_combo.currentIndexChanged.connect(lambda _i: self._show_selected(from_base=True))
        context_row.addWidget(self.context_combo)
        context_row.addStretch()
        file_layout.addLayout(context_row)
        self.file_view = QTextBrowser()
        self.file_view.setOpenLinks(False)
        self.file_view.setStyleSheet("QTextBrowser { background-color: #0d1117; border: 1px solid #30363d; }")
        file_layout.addWidget(self.file_view, 1)
        self.tabs.addTab(file_tab, "File diff")
        self.tabs.currentChanged.connect(lambda _i: self._render_lines_if_shown())
        layout.addWidget(self.tabs, 1)
        self.shown_label = QLabel("")
        self.shown_label.setStyleSheet("color: gray; font-size: 9pt;")
        layout.addWidget(self.shown_label)
        return panel

    # ------------------------------------------------------------------------------------------ data
    def refresh(self):
        self.rows = gh.versions(self.path)
        self._compared.clear()
        self._fill_versions()

    def _compare(self, newer, older=None, context=3) -> dict:
        """gh.compare, kept per window: versions never change, the file ("current") may."""
        if "current" in (newer, older):
            return gh.compare(self.path, newer, older, context)
        key = (newer, older, context)
        if key not in self._compared:
            self._compared[key] = gh.compare(self.path, newer, older, context)
        return self._compared[key]

    def _set_wrap(self, on, save=True):
        """Text wrap: long names and values go onto several lines (rows then size to their text)."""
        tree = self.entry_tree
        tree.setWordWrap(bool(on))
        tree.setUniformRowHeights(not on)
        tree.setTextElideMode(Qt.ElideNone if on else Qt.ElideRight)
        tree.doItemsLayout()
        if save:
            self.gm.config[WRAP_SETTING] = bool(on)
            _save_config(self.gm)

    def _version_matches(self, row) -> bool:
        if not gh.in_filter(row, self.operation_combo.currentText()):
            return False
        if not gh.what_matches(row, self.what_filter.text()):
            return False
        if self.hide_empty.isChecked() and not (row.get("added") or row.get("removed") or row.get("modified")):
            return False
        needle = self.version_search.text().strip()
        if needle:
            changes = self._compare(row["id"])["changes"]
            if not gh.filter_changes(changes, query=needle):
                return False
        return True

    def _fill_versions(self):
        selected = {item.data(0, Qt.UserRole) for item in self.version_tree.selectedItems()}
        self.version_tree.blockSignals(True)
        self.version_tree.clear()
        shown = 0
        for row in self.rows:
            if not self._version_matches(row):
                continue
            # one line, every fact once ("Dedup · Extraction batch 3/12 (4 files, parallel)"); the tooltip
            # and the comparison header have the full context
            item = QTreeWidgetItem([gh.format_time(row["time"]), row["label"], str(row.get("added", 0)),
                                    str(row.get("removed", 0)), str(row.get("modified", 0)),
                                    str(row.get("entries", ""))])
            item.setData(0, Qt.UserRole, row["id"])
            for column, kind in ((2, "added"), (3, "removed"), (4, "modified")):
                if row.get(kind):
                    item.setForeground(column, QBrush(QColor(KIND_COLOURS[kind])))
            tip = row["full_label"] + (f" (from version {row['note']})" if row.get("note") else "")
            if gh.is_dedup(row):
                tip += (f"\n{row.get('entries_before', '?')} → {row.get('entries', '?')} entries in this pass; "
                        "its diff is what the pass removed, merged or changed")
            elif gh.is_stop(row):
                tip += (f"\n{row.get('entries_before', '?')} → {row.get('entries', '?')} entries: the glossary when "
                        "the run started → what the stopped run left behind")
            item.setToolTip(1, tip)
            self.version_tree.addTopLevelItem(item)
            if row["id"] in selected:
                item.setSelected(True)
            shown += 1
        self.version_tree.blockSignals(False)
        state = "on" if gh.enabled(self.gm.config) else "off (turn it on to record new changes)"
        self.version_count.setText(f"{shown} of {len(self.rows)} versions · tracking {state}")
        if not self.version_tree.selectedItems() and self.version_tree.topLevelItemCount():
            self.version_tree.blockSignals(True)  # shown once, below
            self.version_tree.topLevelItem(0).setSelected(True)
            self.version_tree.blockSignals(False)
        self._fill_base()
        self._show_selected()

    def _selected_ids(self) -> list[str]:
        ids = [item.data(0, Qt.UserRole) for item in self.version_tree.selectedItems()]
        order = [row["id"] for row in self.rows]  # newest first
        return sorted(ids, key=order.index)

    def _fill_base(self):
        self.base_combo.blockSignals(True)
        current = self.base_combo.currentData()
        self.base_combo.clear()
        self.base_combo.addItem("The version before it", None)
        self.base_combo.addItem("The glossary as it is now", "current")
        self.base_combo.addItem("An empty glossary", "empty")
        for row in self.rows:
            self.base_combo.addItem(f"{gh.format_time(row['time'])} · {row['label']}", row["id"])
        index = self.base_combo.findData(current)
        self.base_combo.setCurrentIndex(max(0, index))
        self.base_combo.blockSignals(False)

    def _show_selected(self, from_base=False):
        ids = self._selected_ids()
        by_id = {row["id"]: row for row in self.rows}
        # a deduplication pass or a stop is not a saved file: nothing to restore
        self.restore_btn.setEnabled(len(ids) == 1 and not gh.is_pass(by_id.get(ids[0])))
        self.base_combo.setEnabled(len(ids) == 1)
        if not ids:
            self.result = {"changes": [], "lines": []}
            self.compare_label.setText("No version selected." if self.rows else
                                       "No versions yet. Turn on tracking: the next change is recorded.")
            self._fill_filters()
            self._apply_filters()
            return
        labels = {row["id"]: f"{gh.format_time(row['time'])} ({row['full_label']})" for row in self.rows}
        context = {"3": 3, "10": 10}.get(self.context_combo.currentText(), 10 ** 6)
        if len(ids) >= 2:
            newer, older = ids[0], ids[-1]
            result = self._compare(newer, older, context)
            what = f"Comparing {labels[older]} → {labels[newer]}"
        else:
            newer = ids[0]
            base = self.base_combo.currentData()
            if base == "current":
                result = self._compare("current", newer, context)
                what = f"{labels[newer]} → the glossary now"
            elif base == "empty":
                result = self._compare(newer, "", context)
                what = f"Everything in {labels[newer]}"
            else:
                result = self._compare(newer, base, context)
                what = gh.comparison_title(result, labels, newer)
        self.result = result
        counts = gh.change_counts(result["changes"])
        self.compare_label.setText(f"{what}   <b style='color:{ADDED}'>+{counts['added']}</b> "
                                   f"<b style='color:{REMOVED}'>−{counts['removed']}</b> "
                                   f"<b style='color:{MODIFIED}'>~{counts['modified']}</b>")
        self.compare_label.setTextFormat(Qt.RichText)
        self._fill_filters()
        self._apply_filters()

    def _fill_filters(self):
        changes = self.result["changes"]
        counts = gh.change_counts(changes)
        for kind, button in self.kind_buttons.items():
            button.setText(f"{KIND_MARKS[kind]} {KIND_NAMES[kind]} ({counts[kind]})")
        for combo, first, values in ((self.type_combo, "All types", gh.entry_types(changes)),
                                     (self.field_combo, "Any field", gh.changed_fields(changes))):
            keep = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(first)
            combo.addItems(values)
            combo.setCurrentIndex(max(0, combo.findText(keep)))
            combo.blockSignals(False)

    def _filtered(self) -> list[dict]:
        kinds = [kind for kind, button in self.kind_buttons.items() if button.isChecked()]
        types_ = None if self.type_combo.currentIndex() <= 0 else [self.type_combo.currentText()]
        field = "" if self.field_combo.currentIndex() <= 0 else self.field_combo.currentText()
        return gh.filter_changes(self.result["changes"], kinds, types_, self.search.text(), field)

    def _apply_filters(self):
        self._search_timer.stop()
        changes = self._filtered()
        self.entry_tree.setUpdatesEnabled(False)
        self.entry_tree.clear()
        for change in changes:
            colour = QColor(KIND_COLOURS[change["kind"]])
            translation = change["translated"] or change["old_translated"]
            if change["kind"] == "modified" and change["old_translated"] != change["translated"]:
                translation = f"{change['old_translated']}  →  {change['translated']}"
            fields = ", ".join(name for name, _a, _b in change["fields"]) if change["kind"] == "modified" else ""
            item = QTreeWidgetItem([KIND_MARKS[change["kind"]], change["type"], change["raw"], translation, fields])
            item.setForeground(0, QBrush(colour))
            item.setForeground(2, QBrush(colour))
            item.setToolTip(2, change["key"])
            for name, old, new in change["fields"]:
                if change["kind"] == "modified":
                    text = f"{old or '(empty)'}  →  {new or '(empty)'}"
                else:
                    text = old if change["kind"] == "removed" else new
                child = QTreeWidgetItem(["", "", name, text, ""])
                child.setForeground(2, QBrush(QColor("#9ca3af")))
                child.setForeground(3, QBrush(colour))
                child.setToolTip(3, text)
                item.addChild(child)
            self.entry_tree.addTopLevelItem(item)
            if change["kind"] == "modified" and len(changes) <= 300:
                item.setExpanded(True)
        self.entry_tree.setUpdatesEnabled(True)
        total = len(self.result["changes"])
        self.shown_label.setText(f"Showing {len(changes)} of {total} changed entries")
        self._lines_stale = True
        self._render_lines_if_shown()

    def _render_lines_if_shown(self):
        """The file diff is the slow part (one HTML row per line): it renders only while its tab is open."""
        if self._lines_stale and self.tabs.currentIndex() == 1:
            self._lines_stale = False
            self._render_lines()

    def _render_lines(self):
        """One coloured text block per line (an HTML table of thousands of rows took seconds to lay out)."""
        needle = self.search.text().strip().lower()
        kinds = {kind for kind, button in self.kind_buttons.items() if button.isChecked()}
        show_added, show_removed = "added" in kinds or "modified" in kinds, "removed" in kinds or "modified" in kinds
        rows = [row for row in self.result.get("lines", [])
                if not ((row["kind"] == "added" and not show_added) or (row["kind"] == "removed" and not show_removed))]
        width = max([len(str(row.get(side) or "")) for row in rows for side in ("old", "new")] + [3])
        doc = QTextDocument(self.file_view)
        doc.setUndoRedoEnabled(False)
        doc.setDefaultFont(QFont("Consolas", 10))
        cursor = QTextCursor(doc)
        number_format = _char_format("#6e7681")
        # a wrapped line continues after the line numbers and the +/- mark, not under them
        indent = QFontMetrics(doc.defaultFont()).horizontalAdvance("0" * (2 * width + 4))
        if not rows:
            cursor.insertText("No line changes for this selection.", _char_format("#8b949e"))
        for index, row in enumerate(rows):
            kind = row["kind"]
            bg, fg, mark = LINE_STYLES[kind]
            block = QTextBlockFormat()
            block.setBackground(QColor(bg))
            if kind != "hunk":
                block.setLeftMargin(indent)
                block.setTextIndent(-indent)
            if index:
                cursor.insertBlock(block)
            else:
                cursor.setBlockFormat(block)
            if kind == "hunk":
                cursor.insertText(row["text"], _char_format(fg))
                continue
            cursor.insertText(f"{str(row['old'] or ''):>{width}} {str(row['new'] or ''):>{width}} ", number_format)
            text_format = _char_format(fg)
            if needle and needle in row["text"].lower():
                text_format.setBackground(QColor("#6e5a00"))
            cursor.insertText(f"{mark} {row['text']}", text_format)
        self.file_view.setDocument(doc)

    # ------------------------------------------------------------------------------------------ actions
    def _save_settings(self):
        from qt_widget_helpers import flash_saved
        self.gm.config[gh.MAX_SETTING] = self.keep_spin.value()
        _save_config(self.gm)
        flash_saved(self.save_btn)

    def _diff_text(self) -> str:
        return (self.compare_label.text().split("   <b")[0] + "\n\n" + gh.changes_as_text(self._filtered())
                + "\n\n" + gh.lines_as_text(self.result.get("lines", [])))

    def _copy(self):
        QGuiApplication.clipboard().setText(self._diff_text())
        self.gm.append_log("📋 Glossary diff copied")

    def _export(self):
        target, _ = QFileDialog.getSaveFileName(self, "Export diff", os.path.splitext(self.path)[0] + "_diff.txt",
                                                "Text files (*.txt)")
        if target:
            with open(target, "w", encoding="utf-8") as f:
                f.write(self._diff_text())
            self.gm.append_log(f"💾 Glossary diff saved: {target}")

    def _open_folder(self):
        folder = gh.history_dir(self.path)
        if not os.path.isdir(folder):
            QMessageBox.information(self, "No History", f"Nothing recorded yet.\n\n{folder}")
            return
        if sys.platform == "win32":
            os.startfile(folder)
        else:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", folder])

    def _restore(self):
        ids = self._selected_ids()
        if len(ids) != 1:
            return
        row = next(row for row in self.rows if row["id"] == ids[0])
        answer = QMessageBox.question(
            self, "Restore this version?",
            f"Replace {os.path.basename(self.path)} with the version from {gh.format_time(row['time'])} "
            f"({row['label']})?\n\nThe glossary as it is now stays in the history.")
        if answer != QMessageBox.Yes:
            return
        try:
            gh.restore(self.path, row["id"], self.gm.config)
        except Exception as exc:
            QMessageBox.critical(self, "Restore failed", str(exc))
            return
        self.gm.append_log(f"⏪ Glossary restored to the version from {gh.format_time(row['time'])}")
        if self.reload_editor:
            try:
                self.reload_editor()
            except Exception:
                pass
        self.refresh()

    def _clear(self):
        answer = QMessageBox.question(
            self, "Clear history?", f"Delete every recorded version of {os.path.basename(self.path)}?\n\n"
            "The glossary itself and its backups are not touched. This cannot be undone.")
        if answer != QMessageBox.Yes:
            return
        gh.clear(self.path)
        self.gm.append_log("🗑 Glossary diff history cleared")
        gh.catch_up(self.path, self.gm.config)
        self.refresh()
