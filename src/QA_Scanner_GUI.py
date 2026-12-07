"""
QA Scanner GUI Methods
These methods can be integrated into TranslatorGUI or used standalone
"""

import os
import sys
import re
import json
import html as _html
from PySide6.QtWidgets import (QApplication, QDialog, QWidget, QLabel, QPushButton,
                               QVBoxLayout, QHBoxLayout, QGridLayout, QFrame,
                               QCheckBox, QSpinBox, QSlider, QTextEdit, QScrollArea,
                               QRadioButton, QButtonGroup, QGroupBox, QComboBox,
                               QFileDialog, QMessageBox, QSizePolicy, QDialogButtonBox)
from PySide6.QtCore import Qt, QTimer, Signal, QThread, QObject, QUrl, QEventLoop
from PySide6.QtGui import QFont, QPixmap, QIcon, QDesktopServices
import threading
import traceback

from language_options import TARGET_LANGUAGES
from settings_rules import delay_field_text, delay_field_values, format_delay_field
from emoticon_patterns import DEFAULT_EMOTICON_PATTERNS
from qa_scan_runtime import is_html_like_path
# Pure helpers, the latest-report lookup and the dialog defaults live in qa_scan_runtime
# (moved in U6 so Glossarion Mobile shares them); imported here under their old names.
from qa_scan_runtime import (
    DEFAULT_AI_TRUNCATION_PROMPT,
    DEFAULT_CUSTOM_MODE_SETTINGS,
    _normalize_source_language,
    _normalize_target_language,
    _qa_owner_output_mode,
    _qa_owner_uses_truncation_context,
    _qa_vision_ocr_source_path,
    check_epub_folder_match,
    find_latest_qa_report,
    normalize_name_for_comparison,
)

DEFAULT_AI_ARTIFACT_PATTERNS = [
    'Sure',
    'Okay',
    'Understood',
    'Of course',
    'Got it',
    'Alright',
    'Certainly',
    "Here's",
    'Here is',
    "I'll translate",
    'I will translate',
    'Let me translate',
    'System:',
    'Assistant:',
    'AI:',
    'User:',
    'Human:',
    'Model:',
    'Translation note',
    'Note',
    "Here's the translation",
    "I've translated",
]

DEFAULT_AI_THINKING_PREAMBLE_PATTERNS = [
    'The user wants a ',
    'The user wants me to ',
    'I need to translate',
    'I need to analyze',
    'I need to verify',
    'Let me translate',
    'Let me analyze',
    'Let me verify',
]

# WindowManager and UIHelper removed - not needed in PySide6
# Qt handles window management and UI utilities automatically
scan_html_folder = None  # Will be lazy-loaded from translator_gui
# ── Dependency availability cache ──────────────────────────────────────
# Uses importlib.util.find_spec() to check if optional heavy packages are
# installed WITHOUT actually importing them (find_spec is instant).
# The result is cached on first call; the splash screen can also pre-cache
# by calling _probe_truncation_deps_fast() during startup.
import importlib.util as _importlib_util

_truncation_deps_probe_result = None  # will be a list of missing dep names


def _wrapped_tooltip_html(text, width=360):
    """Return a bounded rich-text tooltip so Qt wraps long descriptions."""
    safe_text = _html.escape(str(text or "")).replace("\n", "<br>")
    return (
        "<qt><p style='white-space: normal; margin: 0; "
        f"width: {max(200, int(width))}px;'>{safe_text}</p></qt>"
    )

def _probe_truncation_deps_fast():
    """Check for heavy optional deps using find_spec (instant, no imports)."""
    global _truncation_deps_probe_result
    if _truncation_deps_probe_result is not None:
        return _truncation_deps_probe_result
    missing = []
    if _importlib_util.find_spec("sentence_transformers") is None:
        missing.append("sentence-transformers")
    if _importlib_util.find_spec("deep_translator") is None:
        missing.append("deep-translator")
    if _importlib_util.find_spec("sklearn") is None:
        missing.append("scikit-learn")
    _truncation_deps_probe_result = missing
    return missing

def _get_truncation_deps_missing():
    """Return list of missing truncation deps (instant, cached)."""
    return list(_probe_truncation_deps_fast())

# ── Cached module-level helpers ────────────────────────────────────────
_cached_cpu_count = None

def _get_cpu_count():
    """Return os.cpu_count() with lazy caching (avoids re-importing multiprocessing)."""
    global _cached_cpu_count
    if _cached_cpu_count is None:
        import multiprocessing
        _cached_cpu_count = multiprocessing.cpu_count()
    return _cached_cpu_count

_cached_model_options = None

def _get_model_options_cached():
    """Return model option list with lazy caching."""
    global _cached_model_options
    if _cached_model_options is None:
        try:
            from model_options import get_model_options
            _cached_model_options = get_model_options()
        except Exception:
            _cached_model_options = ["gemini-2.5-flash", "gemini-2.0-flash", "gpt-5-mini", "gpt-5-nano"]
    return _cached_model_options


def _prewarm_dialog_offscreen(dialog):
    """Show a dialog offscreen at zero opacity once so Qt creates native resources."""
    if dialog is None:
        return
    def _center_dialog():
        try:
            screen = dialog.screen() or QApplication.primaryScreen()
            if screen is None:
                return
            geo = screen.availableGeometry()
            dialog.move(
                geo.x() + max(0, (geo.width() - dialog.width()) // 2),
                geo.y() + max(0, (geo.height() - dialog.height()) // 2),
            )
        except Exception:
            pass
    app = QApplication.instance()
    was_visible = dialog.isVisible()
    old_opacity = dialog.windowOpacity()
    try:
        dialog.setAttribute(Qt.WA_DontShowOnScreen, False)
        if not was_visible:
            dialog.setWindowOpacity(0.0)
            dialog.move(-20000, -20000)
            dialog.show()
            dialog._fade_native_window_seen = True
            dialog.raise_()
        try:
            dialog.ensurePolished()
            layout = dialog.layout()
            if layout is not None:
                layout.activate()
        except Exception:
            pass
        if app is not None:
            app.processEvents(QEventLoop.ExcludeUserInputEvents)
        if not was_visible:
            dialog.hide()
            _center_dialog()
            dialog.setWindowOpacity(old_opacity)
    except Exception:
        try:
            if not was_visible:
                dialog.hide()
                _center_dialog()
                dialog.setWindowOpacity(old_opacity)
        except Exception:
            pass


def _normalize_qa_dialog_path(value):
    """Normalize a path returned by a Qt file dialog.

    Some native-dialog bridges return ``False`` (or the string ``"false"``)
    when the dialog is cancelled.  Treat those values like Qt's usual empty
    string so they can never become a folder named ``false`` in the scan.
    """
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if value is None or isinstance(value, bool):
        return ''
    try:
        normalized = os.fspath(value).strip()
    except (TypeError, ValueError):
        return ''
    if normalized.casefold() in {'false', 'none', 'null'}:
        return ''
    return normalized


class QAScannerMixin:
    """Mixin class containing QA Scanner methods for TranslatorGUI"""

    def _refresh_qa_settings_source_status(self):
        """Refresh the live source-file row in the QA settings dialog, if open."""
        try:
            refresh = getattr(self, '_qa_settings_refresh_source_status', None)
            if callable(refresh):
                refresh()
        except Exception:
            pass

    def _create_styled_checkbox(self, text):
        """Create a checkbox with all checkmarks disabled"""
        from PySide6.QtWidgets import QCheckBox

        checkbox = QCheckBox(text)
        checkbox.setStyleSheet("""
            QCheckBox {
                color: white;
            }
            QCheckBox::indicator {
                background-image: none;
                image: none;
                content: none;
                text: none;
            }
            QCheckBox::indicator:checked {
                background-image: none;
                image: none;
                content: none;
                text: none;
            }
        """)
        return checkbox

    def _create_styled_radio_button(self, text):
        """Create a radio button with consistent styling"""
        from PySide6.QtWidgets import QRadioButton

        radio = QRadioButton(text)
        radio.setStyleSheet("""
            QRadioButton {
                color: white;
                font-family: Arial;
                font-size: 10pt;
            }
            QRadioButton::indicator {
                width: 13px;
                height: 13px;
                border: 2px solid #0d6efd;
                border-radius: 7px;
                background-color: transparent;
            }
            QRadioButton::indicator:checked {
                background-color: #0d6efd;
                border: 2px solid #0d6efd;
            }
            QRadioButton::indicator:hover {
                border: 2px solid #0b5ed7;
            }
            QRadioButton::indicator:checked:hover {
                background-color: #0b5ed7;
                border: 2px solid #0b5ed7;
            }
        """)
        return radio

    def open_latest_qa_report(self):
        """Open the most recently found QA report (validation_results.html)."""
        try:
            override_dir = os.environ.get('OUTPUT_DIRECTORY') or self.config.get('output_directory')
            newest = find_latest_qa_report(override_dir, getattr(self, 'last_qa_report_path', None))

            if not newest:
                QMessageBox.information(self, "QA Report", "QA report does not exist. Run a QA scan first.")
                return

            self.last_qa_report_path = newest
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(newest)))
            if hasattr(self, 'append_log'):
                self.append_log(f"📄 Opened QA report: {os.path.basename(newest)}")
        except Exception as e:
            try:
                if hasattr(self, 'append_log'):
                    self.append_log(f"❌ Failed to open QA report: {e}")
            except Exception:
                pass
            QMessageBox.warning(self, "QA Report", f"Failed to open QA report:\n{e}")

    def _glossary_name_message(self, parent, title, text, icon=QMessageBox.Information,
                               buttons=QMessageBox.Ok):
        """A name-check message box with centered, wider buttons; returns the button clicked."""
        box = QMessageBox(icon, title, text, buttons, parent)
        try:
            from qt_widget_helpers import center_messagebox_buttons
            center_messagebox_buttons(box, min_button_width=120, min_button_height=36)
        except Exception:
            pass
        return box.exec()

    def _glossary_name_row_menu(self, review, tree, pos, rows):
        """Right-click on a review row: open the file, or preview where the name occurs."""
        from PySide6.QtWidgets import QMenu
        item = tree.itemAt(pos)
        row = next((r for r in rows if r[0] is item), None)
        if row is None:
            return
        _item, folder, output_file, finding = row
        path = os.path.join(folder, output_file)
        from qt_widget_helpers import CONTEXT_MENU_STYLE
        menu = QMenu(tree)
        menu.setStyleSheet(CONTEXT_MENU_STYLE)
        is_html = output_file.lower().endswith(('.html', '.xhtml', '.htm'))
        open_action = menu.addAction("📂 Open HTML file" if is_html else "📂 Open file")
        preview_action = menu.addAction("🔍 Preview")
        chosen = menu.exec(tree.viewport().mapToGlobal(pos))
        if chosen is open_action:
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtCore import QUrl
            if not os.path.isfile(path) or not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
                self._glossary_name_message(review, "Open file", f"Could not open:\n{path}", QMessageBox.Warning)
        elif chosen is preview_action:
            self._glossary_name_preview(review, folder, output_file, finding)

    def _glossary_name_preview(self, parent, folder, output_file, finding):
        """Where a reviewed name occurs: the translation (the variant highlighted) and, for a chapter,
        the source chapter (the raw name highlighted)."""
        import glossary_name_check as name_check
        from PySide6.QtWidgets import QTextBrowser
        try:
            with open(os.path.join(folder, output_file), "r", encoding="utf-8", errors="ignore") as f:
                markup = f.read()
        except OSError as e:
            self._glossary_name_message(parent, "Preview", str(e), QMessageBox.Warning)
            return
        if output_file in name_check.TITLE_FILES:
            translated, source = name_check.finding_snippets(_html.escape(markup), finding), []
        else:
            translated = name_check.finding_snippets(markup, finding)
            source = name_check.source_snippets(name_check.source_chapters_for_folder(folder).get(output_file, ""),
                                                finding)

        def lines(snippets, color):
            if not snippets:
                return "<p style='color:#888'>None found.</p>"
            return "".join(
                f"<p style='margin:4px 0 8px 0'>{_html.escape(before)}"
                f"<span style='color:{color}; font-weight:bold'>{_html.escape(found)}</span>"
                f"{_html.escape(after)}</p>" for before, found, after in snippets)

        origin = finding.origin or "Book glossary"
        body = (f"<p><b>{_html.escape(' / '.join(finding.variants))}</b> → "
                f"<b style='color:#5a9fd4'>{_html.escape(finding.expected)}</b> "
                f"<span style='color:#888'>({_html.escape(finding.raw)}, {_html.escape(finding.entry_type)}, "
                f"{_html.escape(origin)})</span></p>"
                f"<h4>In the translation ({len(translated)})</h4>{lines(translated, '#f0ad4e')}")
        if output_file not in name_check.TITLE_FILES:
            body += f"<h4>In the source chapter ({len(source)})</h4>{lines(source, '#5a9fd4')}"
        dialog = QDialog(parent)
        dialog.setWindowTitle(f"Preview — {output_file}")
        dialog.resize(760, 520)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        view = QTextBrowser()
        view.setOpenLinks(False)
        view.setHtml(body)
        layout.addWidget(view, 1)
        close_row = QHBoxLayout()
        close_btn = QPushButton("Close")
        close_btn.setMinimumWidth(120)
        close_btn.clicked.connect(dialog.accept)
        close_row.addStretch()
        close_row.addWidget(close_btn)
        close_row.addStretch()
        layout.addLayout(close_row)
        dialog.exec()

    def _glossary_name_fix_folders(self, parent):
        """The output folders to check: with the QA scan's Auto-search output on, the output folder of
        every selected input file; else (or when none is found) the folder picker."""
        caption = "Select Output Folder to Check Glossary Names"
        if self._qa_auto_search_enabled():
            sources, _stored_source, _direct_text_only = self._qa_auto_search_sources()
            folders = self._auto_search_output_folders(sources) if sources else []
            if folders:
                return list(dict.fromkeys(folders))
            caption = "Auto-search failed - " + caption
        start = os.environ.get('OUTPUT_DIRECTORY') or self.config.get('output_directory') or os.getcwd()
        folder = _normalize_qa_dialog_path(QFileDialog.getExistingDirectory(parent, caption, start))
        return [folder] if folder else []

    def _glossary_name_review_with_progress(self, parent, title, folders, use_ner):
        """``review_folder`` for each folder on a worker thread behind a progress dialog (the NER model
        download, then the chapters, several at once with NER: QA scanner › Maximum parallel workers),
        so the window keeps responding. Returns the ``FolderReview`` list; None when cancelled."""
        import glossary_name_check as name_check
        scope = self._glossary_name_check_scope()
        # only the glossaries a translation request uses: the book's, then Add Additional Glossary's
        # extension and Enable Unified Glossary's shared file when they are on
        layer_settings = name_check.layer_settings_from_config(self.config)
        try:
            layer_settings.update(self._unified_glossary_env_dict())  # the live checkboxes
        except Exception:
            pass
        log = getattr(self, 'append_log', None)
        mb = 1024 * 1024
        logs = []

        def work(state, cancelled):
            def on_download(report):
                speed = f" · {report.bytes_per_sec / mb:.1f} MB/s" if report.bytes_per_sec else ""
                text = ("Verifying the named-entity model (NER)..." if report.phase == "verify" else
                        f"Downloading the named-entity model (NER): {report.downloaded / mb:.1f} / "
                        f"{report.total / mb:.1f} MB{speed}")
                state.update(text=text, value=report.percent, maximum=100)

            where = {"text": ""}

            def on_chapter(done, total):
                state.update(text=f"{where['text']}Checking chapter {done + 1} of {total}...", value=done,
                             maximum=total)

            ner = name_check.resolve_ner(use_ner, logs.append, progress=on_download, cancel=cancelled, retry=True)
            workers = name_check.chapter_workers(ner, chosen=name_check.workers_from_config(
                {"glossary_name_check_workers": getattr(self, 'glossary_name_check_workers_var',
                                                        self.config.get('glossary_name_check_workers', 0))}))
            reviews = []
            for index, folder in enumerate(folders):
                if cancelled():
                    break
                if len(folders) > 1:
                    where["text"] = f"{os.path.basename(folder)} ({index + 1} of {len(folders)})\n"
                state.update(text=f"{where['text']}Checking glossary names...", value=0, maximum=0)
                reviews.append(name_check.review_folder(folder, scope, stop=cancelled, ner=ner,
                                                        progress=on_chapter, workers=workers,
                                                        settings=layer_settings))
            return reviews

        def flush_logs():
            while logs:
                line = logs.pop(0)
                if log:
                    log(line)

        from qt_widget_helpers import run_with_progress
        return run_with_progress(parent, title, work, text="Checking glossary names...", on_tick=flush_logs,
                                 thread_name="GlossaryNameReview")

    def _glossary_name_check_scope(self):
        """Emergency Glossary Compliance's entry types and the name check's minimum length (live values)."""
        import glossary_name_check as name_check
        config = dict(self.config or {})
        for key in ('emergency_glossary_compliance_mode', 'emergency_glossary_compliance_custom_types',
                    'glossary_name_check_min_chars', 'glossary_name_check_autofix_level',
                    'glossary_name_check_match_numbers', 'glossary_name_check_plural_exclusion',
                    'glossary_name_check_tense_exclusion', 'glossary_name_check_inflection_skip_types'):
            if hasattr(self, key + '_var'):
                config[key] = getattr(self, key + '_var')
        return name_check.settings_from_config(config)

    def open_glossary_name_fix_dialog(self, parent=None):
        """Check glossary names in existing output: review the names that differ from the glossary in
        the output folder of every selected input file and fix the checked ones."""
        import glossary_name_check as name_check
        parent = parent or self
        title = "Check Glossary Names"
        folders = self._glossary_name_fix_folders(parent)
        if not folders:
            return
        use_ner = bool(getattr(self, 'glossary_name_check_use_ner_var',
                               self.config.get('glossary_name_check_use_ner', True)))
        if use_ner:
            import ner_names
            if ner_names.runtime_available() and not ner_names.model_installed():
                answer = self._glossary_name_message(
                    parent, title,
                    "The glossary name check finds names with an English named-entity model (NER, 104 MB).\n"
                    "Download it now? No uses the capitalization heuristic this time.",
                    QMessageBox.Question, QMessageBox.Yes | QMessageBox.No)
                use_ner = answer == QMessageBox.Yes
        try:
            reviews = self._glossary_name_review_with_progress(parent, title, folders, use_ner)
        except Exception as e:
            self._glossary_name_message(parent, title, f"The glossary name check failed:\n{e}", QMessageBox.Warning)
            return
        if reviews is None:
            return
        if not any(r.chapters for r in reviews):
            lines = [r.problem or name_check.ALL_MATCH for r in reviews]
            if len(reviews) > 1:
                lines = [f"{os.path.basename(r.folder)}: {line}" for r, line in zip(reviews, lines)]
            self._glossary_name_message(parent, title, "\n\n".join(lines))
            return

        from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem, QHeaderView, QStackedWidget
        from qt_widget_helpers import CheckmarkDelegate, NavComboRow
        review = QDialog(parent)
        review.setWindowTitle(title)
        review.resize(960, 600)
        layout = QVBoxLayout(review)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        # one page per output folder; the ◀ folder ▶ switcher (as in the glossary editor) when several
        folder_row = NavComboRow("Output folder:", "Previous folder", "Next folder")
        pages = QStackedWidget()
        rows = []  # (item, folder, output file, finding)
        for folder_review in reviews:
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            page_layout.setSpacing(10)
            chapters = folder_review.chapters
            total = sum(len(c.reportable) for c in chapters)
            if chapters:
                text = (f"{total} name(s) in {len(chapters)} file(s) differ from "
                        f"<b>{_html.escape(os.path.basename(folder_review.glossary_path))}</b>.<br>"
                        "Checked rows are replaced with the glossary name. Rows are pre-checked when one close "
                        "spelling of a character name was found; review the others before checking them.<br>"
                        "Each changed file is backed up to <i>glossary_name_check_backup</i> first.")
                label = f"{os.path.basename(folder_review.folder)} — {total} name(s)"
            else:
                text = _html.escape(folder_review.problem or name_check.ALL_MATCH)
                label = f"{os.path.basename(folder_review.folder)} — {'not checked' if folder_review.problem else 'all match'}"
            intro = QLabel(text)
            intro.setTextFormat(Qt.RichText)
            intro.setWordWrap(True)
            page_layout.addWidget(intro)
            tree = QTreeWidget()
            tree.setColumnCount(5)
            tree.setHeaderLabels(["Fix", "Chapter", "Found in output", "Glossary name", "Times"])
            tree.setRootIsDecorated(False)
            tree.header().setSectionResizeMode(QHeaderView.ResizeToContents)
            # the app's checkbox (Other Settings / EPUB Library) instead of Qt's bare tick
            tree.setItemDelegateForColumn(0, CheckmarkDelegate(tree))
            tree.setContextMenuPolicy(Qt.CustomContextMenu)
            tree.customContextMenuRequested.connect(
                lambda pos, t=tree: self._glossary_name_row_menu(review, t, pos, rows))
            for chapter in chapters:
                for finding in chapter.reportable:
                    item = QTreeWidgetItem(["", chapter.output_file, " / ".join(finding.variants),
                                            finding.expected, str(finding.occurrences)])
                    item.setCheckState(0, Qt.Checked if finding.fixable else Qt.Unchecked)
                    item.setToolTip(2, f"Source: {finding.raw} ({finding.entry_type})")
                    item.setToolTip(3, f"From: {finding.origin or 'Book glossary'}")
                    tree.addTopLevelItem(item)
                    rows.append((item, folder_review.folder, chapter.output_file, finding))
            tree.setVisible(bool(chapters))
            page_layout.addWidget(tree, 1)
            pages.addWidget(page)
            folder_row.combo.addItem(label, folder_review.folder)
            folder_row.combo.setItemData(folder_row.combo.count() - 1, folder_review.folder, Qt.ToolTipRole)
        folder_row.combo.currentIndexChanged.connect(pages.setCurrentIndex)
        folder_row.update_arrows()
        folder_row.setVisible(len(reviews) > 1)
        first = next((i for i, r in enumerate(reviews) if r.chapters), 0)
        folder_row.combo.setCurrentIndex(first)
        pages.setCurrentIndex(first)
        layout.addWidget(folder_row)
        layout.addWidget(pages, 1)

        buttons = QHBoxLayout()
        check_all = QPushButton("Check all")
        uncheck_all = QPushButton("Uncheck all")
        apply_btn = QPushButton("Apply checked")
        apply_btn.setStyleSheet("background-color: #28a745; color: white; padding: 4px 12px;")
        cancel_btn = QPushButton("Cancel")
        for button in (check_all, uncheck_all):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(apply_btn)
        buttons.addWidget(cancel_btn)
        layout.addLayout(buttons)

        def _set_shown(state):
            # Check all / Uncheck all act on the folder shown
            folder = folder_row.combo.currentData()
            for item, row_folder, _output_file, _finding in rows:
                if row_folder == folder:
                    item.setCheckState(0, state)

        check_all.clicked.connect(lambda: _set_shown(Qt.Checked))
        uncheck_all.clicked.connect(lambda: _set_shown(Qt.Unchecked))
        cancel_btn.clicked.connect(review.reject)

        def _apply():
            plans = {}
            for item, folder, output_file, finding in rows:
                if item.checkState(0) == Qt.Checked:
                    plans.setdefault(folder, {}).setdefault(output_file, []).append(finding)
            if not plans:
                self._glossary_name_message(review, title, "No rows are checked.")
                return
            files = sum(len(plan) for plan in plans.values())
            where = f" in {len(plans)} output folders" if len(plans) > 1 else ""
            confirm = self._glossary_name_message(
                review, title,
                f"Replace the checked names in {files} file(s){where}?\n"
                "The original files are backed up to glossary_name_check_backup.",
                QMessageBox.Question, QMessageBox.Yes | QMessageBox.No)
            if confirm != QMessageBox.Yes:
                return
            replaced = changed_files = 0
            for folder, plan in plans.items():
                changed = name_check.fix_files(folder, plan)
                replaced += sum(changed.values())
                changed_files += len(changed)
                if hasattr(self, 'append_log'):
                    self.append_log(f"📖 Glossary name fix: {sum(changed.values())} replacement(s) in "
                                    f"{len(changed)} file(s) in {folder}")
            self._glossary_name_message(
                review, title,
                f"Replaced {replaced} name(s) in {changed_files} file(s).\n"
                "Run a QA scan again to clear these chapters' QA issues.")
            review.accept()

        apply_btn.clicked.connect(_apply)
        review.exec()

    def prewarm_qa_scanner_gui(self):
        """Prebuild the QA scanner settings dialog without starting a scan."""
        try:
            qa_settings = dict(self.config.get('qa_scanner_settings', {}) or {})
            if not qa_settings:
                qa_settings = {
                    'foreign_char_threshold': 0,
                    'excluded_characters': '',
                    'whitelist_emoticon_patterns': False,
                    'exclude_ruby_tags': False,
                    'emoticon_patterns': list(DEFAULT_EMOTICON_PATTERNS),
                    'emoticon_patterns_are_regex': False,
                    'target_language': 'english',
                    'source_language': 'auto',
                    'check_encoding_issues': False,
                    'check_repetition': True,
                    'check_translation_artifacts': True,
                    'check_ai_artifacts': False,
                    'ai_artifact_patterns': list(DEFAULT_AI_ARTIFACT_PATTERNS),
                    'ai_artifact_patterns_are_regex': False,
                    'check_ai_thinking_preamble': False,
                    'ai_thinking_preamble_patterns': list(DEFAULT_AI_THINKING_PREAMBLE_PATTERNS),
                    'ai_thinking_preamble_patterns_are_regex': False,
                    'ai_thinking_preamble_sample_size': 500,
                    'check_quotation_mismatch': False,
                    'ignore_excess_quotation_marks': False,
                    'only_check_incomplete_quotations': False,
                    'ignore_consecutive_missing_quotations': False,
                    'skip_stylistic_single_quotes': False,
                    'include_square_brackets_as_quotations': False,
                    'check_glossary_leakage': True,
                    'check_glossary_names': False,
                    'min_file_length': 0,
                    'report_format': 'detailed',
                    'auto_save_report': True,
                    'check_word_count_ratio': True,
                    'check_multiple_headers': True,
                    'warn_name_mismatch': True,
                    'check_missing_html_tag': True,
                    'check_missing_beautifulsoup_tags': True,
                    'sdlxliff_tag_retention_threshold': 0.9,
                    'sdlxliff_tag_surplus_tolerance': 0.05,
                    'sdlxliff_min_source_paragraph_tags': 20,
                    'check_invalid_nesting': False,
                    'check_missing_tag_bracket': True,
                    'cache_enabled': True,
                    'cache_auto_size': False,
                    'cache_show_stats': False,
                }
            self.show_qa_scanner_settings(self, qa_settings, show=False)
            return True
        except Exception as e:
            try:
                print(f"QA scanner prewarm failed: {e}")
            except Exception:
                pass
            return False

    def _qa_auto_search_sources(self):
        """Source files whose output folders auto-search looks for: the current selection, else the
        stored source file. Returns ``(sources, stored_source, direct_text_only)``; Direct Text sources
        are left out (``direct_text_only`` when nothing else was selected)."""
        epub_files_to_scan = []
        primary_epub_path = None
        # First check if current selection contains a supported source file.
        current_epub_files = []
        from instance_runs import user_selection  # every file of a multi-instance run

        selected_files = user_selection(self)
        if selected_files:
            current_epub_files = [
                f for f in selected_files
                if f.lower().endswith(('.epub', '.txt', '.pdf', '.md', '.html', '.htm', '.xhtml'))
            ]
            epub_count = len([f for f in current_epub_files if f.lower().endswith('.epub')])
            txt_count = len([f for f in current_epub_files if f.lower().endswith('.txt')])
            pdf_count = len([f for f in current_epub_files if f.lower().endswith('.pdf')])
            md_count = len([f for f in current_epub_files if f.lower().endswith('.md')])
            html_count = len([
                f for f in current_epub_files
                if f.lower().endswith(('.html', '.htm', '.xhtml'))
            ])
            print(
                f"[DEBUG] Current selection contains {epub_count} EPUB files, "
                f"{txt_count} TXT files, {pdf_count} PDF files, {md_count} MD files, "
                f"and {html_count} HTML files"
            )

        if current_epub_files:
            # Use source files from current selection
            epub_files_to_scan = current_epub_files
            print(f"[DEBUG] Using {len(epub_files_to_scan)} source files from current selection")
        else:
            # No source files in current selection - check if we have stored path
            primary_epub_path = self.get_current_epub_path()
            print(f"[DEBUG] get_current_epub_path returned: {primary_epub_path}")

            if primary_epub_path:
                epub_files_to_scan = [primary_epub_path]
                print(f"[DEBUG] Using stored source file for auto-search")

        # Direct Text owns a separate temporary/persistent output workflow and
        # must never seed automatic QA source or output discovery.
        try:
            from qa_scan_runtime import is_direct_text_qa_path
            direct_text_sources = [
                source_path for source_path in epub_files_to_scan
                if is_direct_text_qa_path(source_path)
            ]
            epub_files_to_scan = [
                source_path for source_path in epub_files_to_scan
                if not is_direct_text_qa_path(source_path)
            ]
            for skipped_source in direct_text_sources:
                self.append_log(f"⏭️ Excluding Direct Text source from QA scan: {skipped_source}")
            if direct_text_sources and not epub_files_to_scan:
                self.append_log("⏭️ QA scan skipped: Direct Text cannot trigger automatic QA scanning.")
                return epub_files_to_scan, primary_epub_path, True
        except Exception:
            pass
        return epub_files_to_scan, primary_epub_path, False

    def _qa_auto_search_enabled(self):
        """The QA scanner's Auto-search output toggle (checkbox, else saved config)."""
        auto_search_enabled = self.config.get('qa_auto_search_output', True)
        if hasattr(self, 'qa_auto_search_output_checkbox'):
            try:
                auto_search_enabled = bool(self.qa_auto_search_output_checkbox.isChecked())
            except Exception:
                pass
        return auto_search_enabled

    def _auto_search_output_folders(self, epub_files_to_scan):
        """Auto-search output: the output folder of each source file that has translated files."""
        folders_to_scan = []
        self.append_log(f"🔍 DEBUG: Auto-search running with {len(epub_files_to_scan)} EPUB files")
        for epub_path in epub_files_to_scan:
            self.append_log(f"🔍 DEBUG: Processing EPUB: {epub_path}")
            try:
                epub_base = os.path.splitext(os.path.basename(epub_path))[0]
                # Use EPUB's parent dir as the primary base (not os.getcwd(), which
                # returns "/" on macOS frozen .app bundles)
                epub_parent_dir = os.path.dirname(os.path.abspath(epub_path))
                current_dir = os.getcwd()
                script_dir = os.path.dirname(os.path.abspath(__file__))

                self.append_log(f"🔍 DEBUG: EPUB base name: '{epub_base}'")
                self.append_log(f"🔍 DEBUG: EPUB parent dir: {epub_parent_dir}")
                self.append_log(f"🔍 DEBUG: Current dir: {current_dir}")
                self.append_log(f"🔍 DEBUG: Script dir: {script_dir}")

                override_dir = os.environ.get('OUTPUT_DIRECTORY') or self.config.get('output_directory')
                if override_dir:
                    self.append_log(f"🔍 DEBUG: Checking override dir: {override_dir}")

                from qa_scan_runtime import automatic_qa_output_candidates
                candidates = automatic_qa_output_candidates(
                    epub_path,
                    current_dir=current_dir,
                    script_dir=script_dir,
                    output_root=override_dir,
                )

                folder_found = None
                for i, candidate in enumerate(candidates):
                    exists = os.path.isdir(candidate)
                    self.append_log(f"  [{epub_base}] Checking candidate {i+1}: {candidate} - {'EXISTS' if exists else 'NOT FOUND'}")

                    if exists:
                        # Verify the folder actually contains appropriate files (HTML/XHTML or TXT)
                        try:
                            files = os.listdir(candidate)
                            # Determine if text file mode is enabled
                            text_file_mode = self.config.get('qa_text_file_mode', False)
                            if hasattr(self, 'qa_text_file_mode_checkbox'):
                                try:
                                    text_file_mode = bool(self.qa_text_file_mode_checkbox.isChecked())
                                except Exception:
                                    pass

                            # Auto-detect text file mode if source file is .txt or .pdf
                            if epub_path and epub_path.lower().endswith(('.txt', '.pdf')):
                                text_file_mode = True

                            if text_file_mode:
                                # For text mode, check for both .txt AND .html files (PDFs generate .html)
                                target_files = [
                                    f for f in files
                                    if f.lower().endswith('.txt') or is_html_like_path(f)
                                ]
                                file_type = "TXT/HTML"
                            else:
                                target_files = [f for f in files if is_html_like_path(f)]
                                file_type = "HTML/XHTML"

                            if target_files:
                                folder_found = candidate
                                self.append_log(f"📁 Auto-selected output folder for {epub_base}: {folder_found}")
                                self.append_log(f"   Found {len(target_files)} {file_type} files to scan")
                                break
                            else:
                                self.append_log(f"  [{epub_base}] Folder exists but contains no {file_type} files: {candidate}")
                        except Exception as e:
                            self.append_log(f"  [{epub_base}] Error checking files in {candidate}: {e}")

                if folder_found:
                    folders_to_scan.append(folder_found)
                    self.append_log(f"🔍 DEBUG: Added to folders_to_scan: {folder_found}")
                else:
                    self.append_log(f"  ⚠️ No output folder found for {epub_base}")

            except Exception as e:
                self.append_log(f"  ❌ Error processing {epub_base}: {e}")

        self.append_log(f"🔍 DEBUG: Final folders_to_scan: {folders_to_scan}")
        return folders_to_scan

    def run_qa_scan(self, mode_override=None, non_interactive=False, preselected_files=None):
        """Run QA scan with mode selection and settings"""
        # Reset stop state machine for fresh scan
        self._qa_stop_phase = 'idle'
        # Removed loading screen - initialize directly for smoother experience
        try:
            # Start a brief auto-scroll delay so first log lines are readable
            try:
                import time as _time
                if hasattr(self, '_start_autoscroll_delay'):
                    self._start_autoscroll_delay(100)
                elif hasattr(self, '_autoscroll_delay_until'):
                    self._autoscroll_delay_until = _time.time() + 0.6
            except Exception:
                pass

            if not self._lazy_load_modules():
                self.append_log("❌ Failed to load QA scanner modules")
                return

            # Reset global cancel flags in case of a previous stop
            from qa_scan_runtime import reset_qa_cancel_flags
            reset_qa_cancel_flags()
            # Reset stop phase state machine for the new scan
            self._qa_stop_phase = 'idle'

            # Check for scan_html_folder in the global scope from translator_gui
            import sys
            translator_module = sys.modules.get('translator_gui')
            if translator_module is None or not hasattr(translator_module, 'scan_html_folder') or translator_module.scan_html_folder is None:
                self.append_log("❌ QA scanner module is not available")
                QMessageBox.critical(None, "Module Error", "QA scanner module is not available.")
                return

            if hasattr(self, 'qa_thread') and self.qa_thread and self.qa_thread.is_alive():
                self.stop_requested = True

                # Instantly kill in-flight API requests
                try:
                    import unified_api_client
                    if hasattr(unified_api_client, 'hard_cancel_all'):
                        unified_api_client.hard_cancel_all()

                    # Stop multi-account key generation logic immediately as well
                    if hasattr(unified_api_client, 'UnifiedClient'):
                        unified_api_client.UnifiedClient._global_cancelled = True
                except Exception:
                    pass

                self.append_log("⛔ QA scan stop requested.")
                return

            self.append_log("✅ QA scanner initialized successfully")

        except Exception as e:
            self.append_log(f"❌ Error initializing QA scanner: {e}")
            return

        def _load_current_qa_settings():
            # Load and normalize QA scanner settings through the shared runtime so
            # post-translation scans and worker-side Failed multipass scans use the
            # same defaults, target-language handling, and word-count multipliers.
            from qa_scan_runtime import load_current_qa_settings
            return load_current_qa_settings(self.config)

        qa_settings = _load_current_qa_settings()

        # Debug: Print current settings
        print(f"[DEBUG] QA Settings: {qa_settings}")
        print(f"[DEBUG] Target language: {qa_settings.get('target_language', 'NOT SET')}")
        print(f"[DEBUG] Word count check enabled: {qa_settings.get('check_word_count_ratio', False)}")

        # Optionally skip mode dialog if a mode override was provided (e.g., scanning phase)
        selected_mode_value = mode_override if mode_override else None
        _qa_mode_dialog_reused = False
        if selected_mode_value is None:
            cached_mode_dialog = getattr(self, "_qa_mode_dialog", None)
            try:
                if cached_mode_dialog is not None:
                    mode_dialog = cached_mode_dialog
                    _qa_mode_dialog_reused = True
                    mode_dialog._selected_mode_value = None
                    mode_dialog._qa_settings_ref = qa_settings
                    mode_dialog.setResult(0)
                    mode_dialog.setModal(False)
                    mode_dialog.setAttribute(Qt.WA_DeleteOnClose, False)
                    try:
                        mode_dialog.setAttribute(Qt.WA_DontShowOnScreen, False)
                    except Exception:
                        pass
                    quick_sample_spinbox = getattr(mode_dialog, "_quick_sample_spinbox", None)
                    if quick_sample_spinbox is not None:
                        try:
                            qs_initial = int(qa_settings.get('quick_scan_sample_size', 1000))
                        except Exception:
                            qs_initial = 1000
                        quick_sample_spinbox.blockSignals(True)
                        quick_sample_spinbox.setValue(qs_initial)
                        quick_sample_spinbox.blockSignals(False)
            except RuntimeError:
                self._qa_mode_dialog = None
                cached_mode_dialog = None
                _qa_mode_dialog_reused = False

            if not _qa_mode_dialog_reused:
                # Show mode selection dialog with settings - calculate proportional sizing (halved)
                screen = QApplication.primaryScreen().geometry()
                screen_width = screen.width()
                screen_height = screen.height()
                dialog_width = int(screen_width * 0.51)  # 50% of screen width
                dialog_height = int(screen_height * 0.43)  # 45% of screen height

                mode_dialog = QDialog(self)
                self._qa_mode_dialog = mode_dialog
                mode_dialog._selected_mode_value = None
                mode_dialog._qa_settings_ref = qa_settings
                mode_dialog.setAttribute(Qt.WA_DeleteOnClose, False)
                # Apply global stylesheet for consistent appearance IMMEDIATELY to prevent white flash
                mode_dialog.setStyleSheet("""
                    QDialog {
                        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                            stop:0 #1a1a2e, stop:1 #16213e);
                    }
                    QPushButton {
                        border: 1px solid #4a5568;
                        border-radius: 4px;
                        padding: 8px 16px;
                        background-color: #2d3748;
                        color: white;
                        font-weight: bold;
                    }
                    QPushButton:hover {
                        background-color: #4a5568;
                        border-color: #718096;
                    }
                    QPushButton:pressed {
                        background-color: #1a202c;
                    }
                """)
                mode_dialog.setWindowTitle("Select QA Scanner Mode")
                mode_dialog.resize(dialog_width, dialog_height)
                # Non-modal, standard OS window stacking
                mode_dialog.setModal(False)
                mode_dialog.setWindowFlags(Qt.Window)
                def handle_mode_close(event):
                    event.ignore()
                    mode_dialog._selected_mode_value = None
                    mode_dialog.reject()
                mode_dialog.closeEvent = handle_mode_close
                # Set window icon
                try:
                    ico_path = os.path.join(self.base_dir, 'Halgakos.ico')
                    if os.path.isfile(ico_path):
                        mode_dialog.setWindowIcon(QIcon(ico_path))
                except Exception:
                    pass

        if selected_mode_value is None and not _qa_mode_dialog_reused:
            # Set minimum size to prevent dialog from being too small (using ratios)
            # 35% width, 35% height for better content fit
            min_width = int(screen_width * 0.45)
            min_height = int(screen_height * 0.35)
            mode_dialog.setMinimumSize(min_width, min_height)

            # Variables
            # selected_mode_value already set above

            # Main container with constrained expansion
            main_layout = QVBoxLayout(mode_dialog)
            main_layout.setContentsMargins(10, 10, 10, 10)

            # Content widget with padding
            content_widget = QWidget()
            content_layout = QVBoxLayout(content_widget)
            content_layout.setContentsMargins(15, 10, 15, 10)
            main_layout.addWidget(content_widget)

            # Pre-create Quick Scan sample size spinbox so click handlers can capture it
            quick_sample_spinbox = QSpinBox()
            quick_sample_spinbox.setMinimum(-1)  # -1 = use full text (no downsampling)
            quick_sample_spinbox.setMaximum(20000)
            quick_sample_spinbox.setSingleStep(500)
            qs_initial = qa_settings.get('quick_scan_sample_size', 1000)
            try:
                qs_initial = int(qs_initial)
            except Exception:
                qs_initial = 1000
            quick_sample_spinbox.setValue(qs_initial)
            quick_sample_spinbox.setMinimumWidth(110)
            quick_sample_spinbox.wheelEvent = lambda event: event.ignore()
            mode_dialog._quick_sample_spinbox = quick_sample_spinbox
            # Auto-save whenever the value changes or editing finishes
            def _save_quick_sample(val):
                try:
                    val = int(val)
                    current_qa_settings = getattr(mode_dialog, "_qa_settings_ref", qa_settings)
                    current_qa_settings['quick_scan_sample_size'] = val
                    if hasattr(self, 'config'):
                        self.config.setdefault('qa_scanner_settings', {})
                        self.config['qa_scanner_settings']['quick_scan_sample_size'] = val
                    if hasattr(self, 'save_config'):
                        self.save_config(show_message=False)
                except Exception:
                    pass
            try:
                quick_sample_spinbox.valueChanged.disconnect()
            except Exception:
                pass
            quick_sample_spinbox.valueChanged.connect(_save_quick_sample)
            try:
                quick_sample_spinbox.editingFinished.disconnect()
            except Exception:
                pass
            quick_sample_spinbox.editingFinished.connect(lambda: _save_quick_sample(quick_sample_spinbox.value()))
            # Persist current value immediately to ensure config key exists
            _save_quick_sample(qs_initial)

            # Title with subtitle
            title_label = QLabel("Select Detection Mode")
            title_label.setFont(QFont("Arial", 20, QFont.Bold))
            title_label.setStyleSheet("color: #f0f0f0;")
            title_label.setAlignment(Qt.AlignCenter)
            content_layout.addWidget(title_label)

            subtitle_label = QLabel("Choose how sensitive the duplicate detection should be")
            subtitle_label.setFont(QFont("Arial", 11))
            subtitle_label.setStyleSheet("color: #d0d0d0;")
            subtitle_label.setAlignment(Qt.AlignCenter)
            content_layout.addWidget(subtitle_label)
            content_layout.addSpacing(8)

            # Mode cards container
            modes_widget = QWidget()
            modes_layout = QGridLayout(modes_widget)
            modes_layout.setSpacing(8)
            content_layout.addWidget(modes_widget)

            mode_data = [
            {
                "value": "ai-hunter",
                "image": "Halgakos.ico",
                "emoji": "🤖",
                "title": "AI HUNTER",
                "subtitle": "30% threshold",
                "features": [
                    "✓ Catches AI retranslations",
                    "✓ Different translation styles",
                    "⚠ MANY false positives",
                    "✓ Same chapter, different words",
                    "✓ Detects paraphrasing",
                    "✓ Ultimate duplicate finder"
                ],
                "bg_color": "#2a1a3e",  # Dark purple
                "hover_color": "#6a4c93",  # Medium purple
                "border_color": "#8b5cf6",
                "accent_color": "#a78bfa",
                "recommendation": "⚡ Best for finding ALL similar content"
            },
            {
                "value": "aggressive",
                "image": os.path.join("ui_icons", "qa_aggressive.png"),
                "emoji": "🔥",
                "title": "AGGRESSIVE",
                "subtitle": "75% threshold",
                "features": [
                    "✓ Catches most duplicates",
                    "✓ Good for similar chapters",
                    "⚠ Some false positives",
                    "✓ Finds edited duplicates",
                    "✓ Moderate detection",
                    "✓ Balanced approach"
                ],
                "bg_color": "#3a1f1f",  # Dark red
                "hover_color": "#8b3a3a",  # Medium red
                "border_color": "#dc2626",
                "accent_color": "#ef4444",
                "recommendation": None
            },
            {
                "value": "quick-scan",
                "image": os.path.join("ui_icons", "qa_quick_scan.png"),
                "emoji": "⚡",
                "title": "QUICK SCAN",
                "subtitle": "85% threshold, Speed optimized",
                "features": [
                    "✓ 3-5x faster scanning",
                    "✓ Checks consecutive chapters only",
                    "✓ Simplified analysis",
                    "✓ Skips AI Hunter",
                    "✓ Good for large libraries",
                    "✓ Minimal resource usage"
                ],
                "bg_color": "#1f2937",  # Dark gray
                "hover_color": "#374151",  # Medium gray
                "border_color": "#059669",
                "accent_color": "#10b981",
                "recommendation": "✅ Recommended for average use"
            },
            {
                "value": "custom",
                "image": os.path.join("ui_icons", "qa_custom.png"),
                "emoji": "⚙️",
                "title": "CUSTOM",
                "subtitle": "Configurable",
                "features": [
                    "✓ Fully customizable",
                    "✓ Set your own thresholds",
                    "✓ Advanced controls",
                    "✓ Fine-tune detection",
                    "✓ Expert mode",
                    "✓ Maximum flexibility"
                ],
                "bg_color": "#1e3a5f",  # Dark blue
                "hover_color": "#2c5aa0",  # Medium blue
                "border_color": "#3b82f6",
                "accent_color": "#60a5fa",
                "recommendation": None
            }
        ]

        # Restore original single-row layout (four cards across)
        if selected_mode_value is None and not _qa_mode_dialog_reused:
            # Scale down the card contents on small screens while keeping the same 4-card row.
            try:
                ui_scale = min(1.0, max(0.75, min(screen_width / 1600.0, screen_height / 900.0)))
            except Exception:
                ui_scale = 1.0

            emoji_px = max(28, int(38 * ui_scale))
            title_pt = max(12, int(16 * ui_scale))
            subtitle_pt = max(8, int(10 * ui_scale))
            feature_pt = max(7, int(9 * ui_scale))
            icon_logical = max(40, int(56 * ui_scale))
            icon_h = max(44, int(60 * ui_scale))

            # Make each column share space evenly
            for col in range(len(mode_data)):
                modes_layout.setColumnStretch(col, 1)

            for idx, mi in enumerate(mode_data):
                # Main card frame with initial background and border
                card = QFrame()
                card.setFrameShape(QFrame.StyledPanel)
                card.setStyleSheet(f"""
                    QFrame {{
                        background-color: {mi["bg_color"]};
                        border: 2px solid {mi["border_color"]};
                        border-radius: 5px;
                    }}
                    QFrame:hover {{
                        background-color: {mi["hover_color"]};
                    }}
                """)
                card.setCursor(Qt.PointingHandCursor)
                modes_layout.addWidget(card, 0, idx)

                # Content layout
                card_layout = QVBoxLayout(card)
                m = max(6, int(10 * ui_scale))
                mb = max(3, int(5 * ui_scale))
                card_layout.setContentsMargins(m, m, m, mb)

                # Icon/Emoji container with fixed height for alignment
                icon_container = QWidget()
                icon_container.setFixedHeight(icon_h)
                icon_container.setStyleSheet("background-color: transparent;")
                icon_container_layout = QVBoxLayout(icon_container)
                icon_container_layout.setContentsMargins(0, 0, 0, 0)
                icon_container_layout.setAlignment(Qt.AlignCenter)

                # Card image (Halgakos art, HiDPI, multi-path, sharp); the emoji only when the image is missing
                if mi.get("image"):
                    icon_label = None
                    try:
                        import sys
                        candidates = [
                            os.path.join(getattr(self, "base_dir", os.getcwd()), mi["image"]),
                            os.path.join(os.path.dirname(os.path.abspath(__file__)), mi["image"]),
                            os.path.join(os.getcwd(), mi["image"]),
                            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), mi["image"]),
                            os.path.join(getattr(sys, "_MEIPASS", os.getcwd()), mi["image"]),
                        ]
                        ico_path = next((p for p in candidates if os.path.isfile(p)), None)
                        if ico_path:
                            icon = QIcon(ico_path)
                            icon_label = QLabel()
                            icon_label.setStyleSheet("background-color: transparent; border: none;")
                            # Use device pixel ratio to avoid blur
                            try:
                                dpr = self.devicePixelRatioF()
                            except Exception:
                                dpr = 1.0
                            target_logical = icon_logical  # requested logical size of label
                            dev_px = int(target_logical * max(1.0, dpr))
                            # Prefer largest available size to reduce scaling blur
                            avail = icon.availableSizes()
                            if avail:
                                best = max(avail, key=lambda s: s.width() * s.height())
                                pm = icon.pixmap(best * int(max(1.0, dpr)))
                            else:
                                pm = icon.pixmap(QSize(dev_px, dev_px))
                            if pm.isNull():
                                pm = QPixmap(ico_path)
                            if not pm.isNull():
                                try:
                                    pm.setDevicePixelRatio(dpr)
                                except Exception:
                                    pass
                                # Fit into logical target size
                                fitted = pm.scaled(
                                    int(target_logical * dpr),
                                    int(target_logical * dpr),
                                    Qt.KeepAspectRatio,
                                    Qt.SmoothTransformation,
                                )
                                try:
                                    fitted.setDevicePixelRatio(dpr)
                                except Exception:
                                    pass
                                icon_label.setPixmap(fitted)
                                icon_label.setFixedSize(target_logical, target_logical)
                                icon_label.setAlignment(Qt.AlignCenter)
                                icon_container_layout.addWidget(icon_label)
                            else:
                                icon_label = None
                    except Exception:
                        icon_label = None
                    if icon_label is None:
                        emoji_label = QLabel(mi["emoji"])
                        emoji_label.setFont(QFont("Arial", emoji_px))
                        emoji_label.setAlignment(Qt.AlignCenter)
                        emoji_label.setStyleSheet("background-color: transparent; color: white; border: none;")
                        icon_container_layout.addWidget(emoji_label)
                else:
                    emoji_label = QLabel(mi["emoji"])
                    emoji_label.setFont(QFont("Arial", emoji_px))
                    emoji_label.setAlignment(Qt.AlignCenter)
                    emoji_label.setStyleSheet("background-color: transparent; color: white; border: none;")
                    icon_container_layout.addWidget(emoji_label)

                card_layout.addWidget(icon_container)

                # Title
                title_label = QLabel(mi["title"])
                title_label.setFont(QFont("Arial", title_pt, QFont.Bold))
                title_label.setWordWrap(True)
                title_label.setAlignment(Qt.AlignCenter)
                title_label.setStyleSheet(f"background-color: transparent; color: white; border: none;")
                card_layout.addWidget(title_label)

                # Subtitle
                subtitle_label = QLabel(mi["subtitle"])
                subtitle_label.setFont(QFont("Arial", subtitle_pt))
                subtitle_label.setWordWrap(True)
                subtitle_label.setAlignment(Qt.AlignCenter)
                subtitle_label.setStyleSheet(f"background-color: transparent; color: {mi['accent_color']}; border: none;")
                card_layout.addWidget(subtitle_label)
                card_layout.addSpacing(6)

                # Features
                for feature in mi["features"]:
                    feature_label = QLabel(feature)
                    feature_label.setFont(QFont("Arial", feature_pt))
                    feature_label.setWordWrap(True)
                    feature_label.setStyleSheet(f"background-color: transparent; color: #e0e0e0; border: none;")
                    card_layout.addWidget(feature_label)

                # Recommendation badge if present
                if mi["recommendation"]:
                    card_layout.addSpacing(6)
                    rec_label = QLabel(mi["recommendation"])
                    rec_label.setFont(QFont("Arial", feature_pt, QFont.Bold))
                    rec_label.setWordWrap(True)
                    rec_label.setStyleSheet(f"""
                        background-color: {mi['accent_color']};
                        color: white;
                        padding: 3px 6px;
                        border-radius: 3px;
                    """)
                    rec_label.setAlignment(Qt.AlignCenter)
                    card_layout.addWidget(rec_label)

                card_layout.addStretch()

                # Click handler
                def make_click_handler(mode_value):
                    def handler():
                        nonlocal selected_mode_value
                        # Persist quick scan sample size before closing
                        current_qa_settings = getattr(mode_dialog, "_qa_settings_ref", qa_settings)
                        current_qa_settings['quick_scan_sample_size'] = quick_sample_spinbox.value()
                        try:
                            if hasattr(self, 'config'):
                                # Persist ONLY the key this handler owns. Do NOT
                                # .update() the whole _qa_settings_ref snapshot here:
                                # it is a stale copy loaded when the scan started and
                                # would overwrite values just saved in the settings
                                # dialog (e.g. excluded_characters), causing settings
                                # to intermittently disappear after restart.
                                self.config.setdefault('qa_scanner_settings', {})['quick_scan_sample_size'] = quick_sample_spinbox.value()
                                # Save quietly to persist between runs
                                if hasattr(self, 'save_config'):
                                    self.save_config(show_message=False)
                        except Exception:
                            pass
                        selected_mode_value = mode_value
                        mode_dialog._selected_mode_value = mode_value
                        mode_dialog.accept()
                    return handler

                # Make card clickable with mouse press event
                card.mousePressEvent = lambda event, handler=make_click_handler(mi["value"]): handler()

        if selected_mode_value is None and not _qa_mode_dialog_reused:
            # Quick Scan sample size control
            qs_row = QWidget()
            qs_layout = QHBoxLayout(qs_row)
            qs_layout.setContentsMargins(4, 8, 4, 4)
            qs_label = QLabel("Quick Scan duplicate check sample size (characters):")
            qs_label.setFont(QFont("Arial", 10))
            qs_label.setStyleSheet("color: #f0f0f0;")
            qs_layout.addWidget(qs_label)
            qs_layout.addWidget(quick_sample_spinbox)
            hint = QLabel("Used only for duplicate detection; -1 = all text, 0 = disable check")
            hint.setStyleSheet("color: #9ca3af;")
            hint.setFont(QFont("Arial", 9))
            qs_layout.addWidget(hint)
            qs_layout.addStretch()
            content_layout.addWidget(qs_row)
            # Add separator line before buttons
            separator = QFrame()
            separator.setFrameShape(QFrame.HLine)
            separator.setStyleSheet("background-color: #cccccc;")
            separator.setFixedHeight(1)
            content_layout.addWidget(separator)
            content_layout.addSpacing(10)

            # Add settings/button layout
            button_layout = QHBoxLayout()
            button_layout.addStretch()

            # Open QA report button (left of auto-search toggle)
            open_report_btn = QPushButton("📁 Open QA Report")
            open_report_btn.setMinimumWidth(130)
            open_report_btn.setStyleSheet("""
                QPushButton {
                    background-color: #17a2b8;
                    color: white;
                    border: 1px solid #17a2b8;
                    padding: 8px 10px;
                    border-radius: 4px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #138496;
                    border-color: #117a8b;
                }
            """)
            open_report_btn.clicked.connect(lambda: self.open_latest_qa_report())
            button_layout.addWidget(open_report_btn)
            button_layout.addSpacing(10)

            def show_qa_settings():
                """Show QA Scanner settings dialog"""
                self.show_qa_scanner_settings(mode_dialog, getattr(mode_dialog, "_qa_settings_ref", qa_settings))

            # Auto-search checkbox
            if not hasattr(self, 'qa_auto_search_output_checkbox'):
                self.qa_auto_search_output_checkbox = self._create_styled_checkbox("Auto-search output")
                # Define the save handler
                def save_auto_search_state(checked):
                    self.config['qa_auto_search_output'] = checked
                    self.save_config(show_message=False)
                self.qa_auto_search_save_handler = save_auto_search_state

            # Always update checkbox state from current config
            # Block signals temporarily to prevent triggering save during programmatic update
            self.qa_auto_search_output_checkbox.blockSignals(True)
            self.qa_auto_search_output_checkbox.setChecked(self.config.get('qa_auto_search_output', True))
            self.qa_auto_search_output_checkbox.blockSignals(False)

            # Connect or reconnect the signal handler
            try:
                self.qa_auto_search_output_checkbox.toggled.disconnect()
            except:
                pass  # No handler was connected
            self.qa_auto_search_output_checkbox.toggled.connect(self.qa_auto_search_save_handler)

            button_layout.addWidget(self.qa_auto_search_output_checkbox)
            button_layout.addSpacing(10)

            settings_btn = QPushButton("⚙️  Scanner Settings")
            settings_btn.setMinimumWidth(140)
            settings_btn.setStyleSheet("""
                QPushButton {
                    background-color: #0d6efd;
                    color: white;
                    border: 1px solid #0d6efd;
                    padding: 8px 10px;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #0b5ed7;
                }
            """)
            settings_btn.clicked.connect(show_qa_settings)
            button_layout.addWidget(settings_btn)
            button_layout.addSpacing(10)

            cancel_btn = QPushButton("Cancel")
            cancel_btn.setMinimumWidth(100)
            cancel_btn.setStyleSheet("""
                QPushButton {
                    background-color: #dc3545;
                    color: white;
                    border: 1px solid #dc3545;
                    padding: 8px 10px;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #bb2d3b;
                }
            """)
            cancel_btn.clicked.connect(lambda: [setattr(mode_dialog, "_selected_mode_value", None), mode_dialog.reject()])
            button_layout.addWidget(cancel_btn)

            button_layout.addStretch()
            content_layout.addLayout(button_layout)

            # Handle window close (X button)
            def on_close():
                nonlocal selected_mode_value
                selected_mode_value = None
                mode_dialog._selected_mode_value = None
            mode_dialog.rejected.connect(on_close)

            # Show dialog non-modally and wait for result using local event loop
            # This allows interaction with the main window while waiting
            try:
                from dialog_animations import show_dialog_with_fade
                show_dialog_with_fade(mode_dialog, duration=180)
            except Exception:
                mode_dialog.show()
            from PySide6.QtCore import QEventLoop
            loop = QEventLoop()
            mode_dialog.finished.connect(loop.quit)
            loop.exec()
            try:
                mode_dialog.finished.disconnect(loop.quit)
            except Exception:
                pass

            result = mode_dialog.result()

            # Check if user canceled or selected a mode
            if result == QDialog.Rejected or selected_mode_value is None:
                self.append_log("⚠️ QA scan canceled.")
                return

        if selected_mode_value is None and _qa_mode_dialog_reused:
            try:
                if hasattr(self, 'qa_auto_search_output_checkbox'):
                    self.qa_auto_search_output_checkbox.blockSignals(True)
                    self.qa_auto_search_output_checkbox.setChecked(self.config.get('qa_auto_search_output', True))
                    self.qa_auto_search_output_checkbox.blockSignals(False)
            except Exception:
                pass

            try:
                from dialog_animations import show_dialog_with_fade
                show_dialog_with_fade(mode_dialog, duration=180)
            except Exception:
                mode_dialog.show()
            mode_dialog.raise_()
            mode_dialog.activateWindow()
            from PySide6.QtCore import QEventLoop
            loop = QEventLoop()
            mode_dialog.finished.connect(loop.quit)
            loop.exec()
            try:
                mode_dialog.finished.disconnect(loop.quit)
            except Exception:
                pass

            selected_mode_value = getattr(mode_dialog, "_selected_mode_value", None)
            result = mode_dialog.result()

            if result == QDialog.Rejected or selected_mode_value is None:
                self.append_log("⚠️ QA scan canceled.")
                return

        # End of optional mode dialog

        # Show custom settings dialog if custom mode is selected
        # BUT skip the dialog if non_interactive=True (e.g., post-translation scan)
        if selected_mode_value == "custom" and not non_interactive:
            # Create custom settings dialog
            custom_dialog = QDialog(self)
            # Apply dark stylesheet IMMEDIATELY to prevent white flash
            custom_dialog.setStyleSheet("""
                QDialog {
                    background-color: #2d2d2d;
                    color: white;
                }
                QGroupBox {
                    color: white;
                    border: 1px solid #555;
                    margin: 10px;
                    padding-top: 10px;
                }
                QGroupBox::title {
                    color: white;
                    left: 10px;
                    padding: 0 5px;
                }
                QLabel {
                    color: white;
                }
                QPushButton {
                    background-color: #404040;
                    color: white;
                    border: 1px solid #555;
                    padding: 5px;
                }
                QPushButton:hover {
                    background-color: #505050;
                }
            """)
            custom_dialog.setWindowTitle("Custom Mode Settings")
            custom_dialog.setModal(True)
            # Use screen ratios: 20% width, 50% height for better content fit
            screen = QApplication.primaryScreen().geometry()
            custom_width = int(screen.width() * 0.51)
            custom_height = int(screen.height() * 0.60)
            custom_dialog.resize(custom_width, custom_height)
            # Set window icon
            try:
                ico_path = os.path.join(self.base_dir, 'Halgakos.ico')
                if os.path.isfile(ico_path):
                    custom_dialog.setWindowIcon(QIcon(ico_path))
            except Exception:
                pass

            # Main layout
            dialog_layout = QVBoxLayout(custom_dialog)

            # Scroll area
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

            # Scrollable content widget
            scroll_widget = QWidget()
            scroll_layout = QVBoxLayout(scroll_widget)
            scroll.setWidget(scroll_widget)
            dialog_layout.addWidget(scroll)

            # Variables for custom settings (using native Python values instead of tk vars)
            # Load saved settings from config if they exist
            saved_custom_settings = self.config.get('qa_scanner_settings', {}).get('custom_mode_settings', {})

            # Default values
            custom_settings = dict(DEFAULT_CUSTOM_MODE_SETTINGS)

            # Override with saved settings if they exist
            if saved_custom_settings:
                # Load threshold values (they're stored as decimals, need to convert to percentages)
                saved_thresholds = saved_custom_settings.get('thresholds', {})
                if saved_thresholds:
                    custom_settings['similarity'] = int(saved_thresholds.get('similarity', 0.85) * 100)
                    custom_settings['semantic'] = int(saved_thresholds.get('semantic', 0.80) * 100)
                    custom_settings['structural'] = int(saved_thresholds.get('structural', 0.90) * 100)
                    custom_settings['word_overlap'] = int(saved_thresholds.get('word_overlap', 0.75) * 100)
                    custom_settings['minhash_threshold'] = int(saved_thresholds.get('minhash_threshold', 0.80) * 100)

                # Load other settings
                custom_settings['consecutive_chapters'] = saved_custom_settings.get('consecutive_chapters', 2)
                custom_settings['check_all_pairs'] = saved_custom_settings.get('check_all_pairs', False)
                custom_settings['sample_size'] = saved_custom_settings.get('sample_size', 3000)
                custom_settings['min_text_length'] = saved_custom_settings.get('min_text_length', 500)
                custom_settings['min_duplicate_word_count'] = saved_custom_settings.get('min_duplicate_word_count', 500)

                self.append_log("📥 Loaded saved custom mode settings from config")

            # Store widget references
            custom_widgets = {}

            # Title with icons on both sides
            title_container = QWidget()
            title_layout = QHBoxLayout(title_container)
            title_layout.setContentsMargins(0, 0, 0, 0)

            # Left icon
            left_icon_label = QLabel()
            try:
                ico_path = os.path.join(self.base_dir, 'Halgakos.ico')
                if os.path.isfile(ico_path):
                    icon = QIcon(ico_path)
                    pixmap = icon.pixmap(48, 48)
                    if not pixmap.isNull():
                        left_icon_label.setPixmap(pixmap)
                        left_icon_label.setAlignment(Qt.AlignCenter)
                        left_icon_label.setStyleSheet("background-color: transparent; border: none;")
            except Exception:
                pass

            # Title text
            title_label = QLabel("Configure Custom Detection Settings")
            title_label.setFont(QFont('Arial', 20, QFont.Bold))
            title_label.setAlignment(Qt.AlignCenter)
            title_label.setStyleSheet("background-color: transparent; border: none;")

            # Right icon
            right_icon_label = QLabel()
            try:
                ico_path = os.path.join(self.base_dir, 'Halgakos.ico')
                if os.path.isfile(ico_path):
                    icon = QIcon(ico_path)
                    pixmap = icon.pixmap(48, 48)
                    if not pixmap.isNull():
                        right_icon_label.setPixmap(pixmap)
                        right_icon_label.setAlignment(Qt.AlignCenter)
                        right_icon_label.setStyleSheet("background-color: transparent; border: none;")
            except Exception:
                pass

            # Add to layout with proper spacing
            title_layout.addStretch()
            title_layout.addWidget(left_icon_label)
            title_layout.addSpacing(15)
            title_layout.addWidget(title_label)
            title_layout.addSpacing(15)
            title_layout.addWidget(right_icon_label)
            title_layout.addStretch()

            scroll_layout.addWidget(title_container)
            scroll_layout.addSpacing(20)

            # Detection Thresholds Section
            threshold_group = QGroupBox("Detection Thresholds (%)")
            threshold_group.setFont(QFont('Arial', 12, QFont.Bold))
            threshold_layout = QVBoxLayout(threshold_group)
            threshold_layout.setContentsMargins(25, 25, 25, 25)
            scroll_layout.addWidget(threshold_group)

            threshold_descriptions = {
                'similarity': ('Text Similarity', 'Character-by-character comparison'),
                'semantic': ('Semantic Analysis', 'Meaning and context matching'),
                'structural': ('Structural Patterns', 'Document structure similarity'),
                'word_overlap': ('Word Overlap', 'Common words between texts'),
                'minhash_threshold': ('MinHash Similarity', 'Fast approximate matching')
            }

            # Create percentage labels dictionary to store references
            percentage_labels = {}

            for setting_key, (label_text, description) in threshold_descriptions.items():
                # Container for each threshold
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 8, 0, 8)

                # Left side - labels
                label_widget = QWidget()
                label_layout = QVBoxLayout(label_widget)
                label_layout.setContentsMargins(0, 0, 0, 0)

                main_label = QLabel(f"{label_text} - {description}:")
                main_label.setFont(QFont('Arial', 11))
                label_layout.addWidget(main_label)
                label_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
                row_layout.addWidget(label_widget)

                # Right side - slider and percentage
                slider_widget = QWidget()
                slider_layout = QHBoxLayout(slider_widget)
                slider_layout.setContentsMargins(20, 0, 0, 0)

                # Create slider
                slider = QSlider(Qt.Horizontal)
                slider.setMinimum(10)
                slider.setMaximum(100)
                slider.setValue(custom_settings[setting_key])
                slider.setMinimumWidth(300)
                # Disable mousewheel scrolling on slider
                slider.wheelEvent = lambda event: event.ignore()
                slider_layout.addWidget(slider)

                # Percentage label (shows current value)
                percentage_label = QLabel(f"{custom_settings[setting_key]}%")
                percentage_label.setFont(QFont('Arial', 12, QFont.Bold))
                percentage_label.setMinimumWidth(50)
                percentage_label.setAlignment(Qt.AlignRight)
                slider_layout.addWidget(percentage_label)
                percentage_labels[setting_key] = percentage_label

                row_layout.addWidget(slider_widget)
                threshold_layout.addWidget(row_widget)

                # Store slider widget reference
                custom_widgets[setting_key] = slider

                # Update percentage label when slider moves
                def create_update_function(key, label, settings_dict):
                    def update_percentage(value):
                        settings_dict[key] = value
                        label.setText(f"{value}%")
                    return update_percentage

                # Connect slider to update function
                update_func = create_update_function(setting_key, percentage_label, custom_settings)
                slider.valueChanged.connect(update_func)

            scroll_layout.addSpacing(15)

            # Processing Options Section
            options_group = QGroupBox("Processing Options")
            options_group.setFont(QFont('Arial', 12, QFont.Bold))
            options_layout = QVBoxLayout(options_group)
            options_layout.setContentsMargins(20, 20, 20, 20)
            scroll_layout.addWidget(options_group)

            # Consecutive chapters option with spinbox
            consec_widget = QWidget()
            consec_layout = QHBoxLayout(consec_widget)
            consec_layout.setContentsMargins(0, 5, 0, 5)

            consec_label = QLabel("Consecutive chapters to check:")
            consec_label.setFont(QFont('Arial', 11))
            consec_layout.addWidget(consec_label)

            consec_spinbox = QSpinBox()
            consec_spinbox.setMinimum(1)
            consec_spinbox.setMaximum(10)
            consec_spinbox.setValue(custom_settings['consecutive_chapters'])
            consec_spinbox.setMinimumWidth(100)
            # Disable mousewheel scrolling
            consec_spinbox.wheelEvent = lambda event: event.ignore()
            consec_layout.addWidget(consec_spinbox)
            consec_layout.addStretch()
            options_layout.addWidget(consec_widget)
            custom_widgets['consecutive_chapters'] = consec_spinbox

            # Sample size option
            sample_widget = QWidget()
            sample_layout = QHBoxLayout(sample_widget)
            sample_layout.setContentsMargins(0, 5, 0, 5)

            sample_label = QLabel("Sample size for comparison (characters):")
            sample_label.setFont(QFont('Arial', 11))
            sample_layout.addWidget(sample_label)

            # Sample size spinbox with larger range
            # -1 = use all characters (no downsampling)
            #  0 = disable duplicate detection
            sample_spinbox = QSpinBox()
            sample_spinbox.setMinimum(-1)
            # QSpinBox requires a maximum; set it extremely high to be effectively "no maximum"
            sample_spinbox.setMaximum(2000000000)
            sample_spinbox.setSingleStep(500)
            sample_spinbox.setValue(custom_settings['sample_size'])
            sample_spinbox.setMinimumWidth(100)
            sample_spinbox.setToolTip("-1 = use all characters, 0 = disable duplicate detection")
            # Disable mousewheel scrolling
            sample_spinbox.wheelEvent = lambda event: event.ignore()
            sample_layout.addWidget(sample_spinbox)
            sample_layout.addStretch()
            options_layout.addWidget(sample_widget)
            custom_widgets['sample_size'] = sample_spinbox

            # Minimum text length option
            min_length_widget = QWidget()
            min_length_layout = QHBoxLayout(min_length_widget)
            min_length_layout.setContentsMargins(0, 5, 0, 5)

            min_length_label = QLabel("Minimum text length to process (characters):")
            min_length_label.setFont(QFont('Arial', 11))
            min_length_layout.addWidget(min_length_label)

            # Minimum length spinbox
            min_length_spinbox = QSpinBox()
            min_length_spinbox.setMinimum(100)
            min_length_spinbox.setMaximum(5000)
            min_length_spinbox.setSingleStep(100)
            min_length_spinbox.setValue(custom_settings['min_text_length'])
            min_length_spinbox.setMinimumWidth(100)
            # Disable mousewheel scrolling
            min_length_spinbox.wheelEvent = lambda event: event.ignore()
            min_length_layout.addWidget(min_length_spinbox)
            min_length_layout.addStretch()
            options_layout.addWidget(min_length_widget)
            custom_widgets['min_text_length'] = min_length_spinbox

            # Check all file pairs option
            check_all_checkbox = self._create_styled_checkbox("Check all file pairs (slower but more thorough)")
            check_all_checkbox.setChecked(custom_settings['check_all_pairs'])
            options_layout.addWidget(check_all_checkbox)
            custom_widgets['check_all_pairs'] = check_all_checkbox

            scroll_layout.addStretch()

            # Create fixed bottom button section (outside scroll area)
            button_widget = QWidget()
            button_layout = QHBoxLayout(button_widget)
            button_layout.setContentsMargins(20, 15, 20, 15)

            # Flag to track if settings were saved
            settings_saved = False

            def save_custom_settings():
                """Save custom settings and close dialog for scan"""
                nonlocal settings_saved
                qa_settings['custom_mode_settings'] = {
                    'thresholds': {
                        'similarity': custom_widgets['similarity'].value() / 100,
                        'semantic': custom_widgets['semantic'].value() / 100,
                        'structural': custom_widgets['structural'].value() / 100,
                        'word_overlap': custom_widgets['word_overlap'].value() / 100,
                        'minhash_threshold': custom_widgets['minhash_threshold'].value() / 100
                    },
                    'consecutive_chapters': custom_widgets['consecutive_chapters'].value(),
                    'check_all_pairs': custom_widgets['check_all_pairs'].isChecked(),
                    'sample_size': custom_widgets['sample_size'].value(),
                    'min_text_length': custom_widgets['min_text_length'].value()
                }
                settings_saved = True
                self.append_log("✅ Custom detection settings saved")
                custom_dialog.accept()

            def save_settings_to_config():
                """Save settings to config.json without closing dialog"""
                try:
                    # Update qa_settings with current values
                    current_custom_settings = {
                        'thresholds': {
                            'similarity': custom_widgets['similarity'].value() / 100,
                            'semantic': custom_widgets['semantic'].value() / 100,
                            'structural': custom_widgets['structural'].value() / 100,
                            'word_overlap': custom_widgets['word_overlap'].value() / 100,
                            'minhash_threshold': custom_widgets['minhash_threshold'].value() / 100
                        },
                        'consecutive_chapters': custom_widgets['consecutive_chapters'].value(),
                        'check_all_pairs': custom_widgets['check_all_pairs'].isChecked(),
                        'sample_size': custom_widgets['sample_size'].value(),
                        'min_text_length': custom_widgets['min_text_length'].value()
                    }

                    # Ensure qa_scanner_settings exists in config
                    if 'qa_scanner_settings' not in self.config:
                        self.config['qa_scanner_settings'] = {}

                    # Update config with current custom settings - FORCE UPDATE
                    self.config['qa_scanner_settings']['custom_mode_settings'] = current_custom_settings

                    # Also update qa_settings dict for this session
                    qa_settings['custom_mode_settings'] = current_custom_settings

                    # Write config directly to ensure persistence
                    import json
                    from api_key_encryption import encrypt_config

                    google_creds_path = self.config.get('google_cloud_credentials')
                    encrypted_config = encrypt_config(self.config)
                    if google_creds_path:
                        encrypted_config['google_cloud_credentials'] = google_creds_path

                    # Get config file path
                    config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')

                    # Write to file (atomically: a failed write never truncates config.json)
                    from app_paths import _atomic_json_write
                    _atomic_json_write(config_file, encrypted_config)

                    # Show success message
                    self.append_log("✅ Custom settings saved to config.json")
                    self.append_log(f"💾 Saved thresholds: similarity={current_custom_settings['thresholds']['similarity']:.0%}, semantic={current_custom_settings['thresholds']['semantic']:.0%}, structural={current_custom_settings['thresholds']['structural']:.0%}")

                    # Animate the save button
                    original_text = save_config_btn.text()
                    original_style = save_config_btn.styleSheet()
                    save_config_btn.setText("💾 Saved!")
                    from qt_widget_helpers import saved_beep
                    saved_beep()  # the Windows sound of a save, like the Multi API Key Manager
                    save_config_btn.setStyleSheet("""
                        QPushButton {
                            background-color: #28a745;
                            color: white;
                            border: 1px solid #28a745;
                            padding: 6px 12px;
                            font-weight: bold;
                        }
                    """)

                    # Reset button after delay
                    def reset_button():
                        save_config_btn.setText(original_text)
                        save_config_btn.setStyleSheet(original_style)

                    QTimer.singleShot(1500, reset_button)

                except Exception as e:
                    self.append_log(f"❌ Error saving settings: {e}")
                    import traceback
                    traceback.print_exc()

            def reset_to_defaults():
                """Reset all values to default settings"""
                reply = QMessageBox.question(custom_dialog, "Reset to Defaults",
                                           "Reset all values to default settings?",
                                           QMessageBox.Yes | QMessageBox.No)
                if reply == QMessageBox.Yes:
                    custom_widgets['similarity'].setValue(85)
                    custom_widgets['semantic'].setValue(80)
                    custom_widgets['structural'].setValue(90)
                    custom_widgets['word_overlap'].setValue(75)
                    custom_widgets['minhash_threshold'].setValue(80)
                    custom_widgets['consecutive_chapters'].setValue(2)
                    custom_widgets['check_all_pairs'].setChecked(False)
                    custom_widgets['sample_size'].setValue(3000)
                    custom_widgets['min_text_length'].setValue(500)
                    self.append_log("ℹ️ Settings reset to defaults")

            # Flag to prevent recursive cancel calls
            cancel_in_progress = False

            def cancel_settings():
                """Cancel without saving"""
                nonlocal settings_saved, cancel_in_progress

                # Prevent recursive calls
                if cancel_in_progress:
                    return

                cancel_in_progress = True
                try:
                    # Disconnect signal before rejecting to prevent loop
                    try:
                        custom_dialog.rejected.disconnect(cancel_settings)
                    except:
                        pass
                    custom_dialog.reject()
                finally:
                    cancel_in_progress = False

            # Create buttons for bottom section
            cancel_btn = QPushButton("Cancel")
            cancel_btn.setMinimumWidth(140)
            cancel_btn.setStyleSheet("background-color: #6c757d; color: white; padding: 6px 12px; font-weight: bold;")
            cancel_btn.clicked.connect(cancel_settings)
            button_layout.addWidget(cancel_btn)

            reset_btn = QPushButton("Reset to Default")
            reset_btn.setMinimumWidth(140)
            reset_btn.setStyleSheet("background-color: #ffc107; color: black; padding: 6px 12px; font-weight: bold;")
            reset_btn.clicked.connect(reset_to_defaults)
            button_layout.addWidget(reset_btn)

            # Save Settings button (saves to config.json)
            save_config_btn = QPushButton("💾 Save Settings")
            save_config_btn.setMinimumWidth(140)
            save_config_btn.setStyleSheet("""
                QPushButton {
                    background-color: #007bff;
                    color: white;
                    border: 1px solid #007bff;
                    padding: 6px 12px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #0056b3;
                }
            """)
            save_config_btn.clicked.connect(save_settings_to_config)
            button_layout.addWidget(save_config_btn)

            start_btn = QPushButton("Start Scan")
            start_btn.setMinimumWidth(140)
            start_btn.setStyleSheet("background-color: #28a745; color: white; padding: 6px 12px; font-weight: bold;")
            start_btn.clicked.connect(save_custom_settings)
            button_layout.addWidget(start_btn)

            # Add button widget to main layout (not scroll layout)
            dialog_layout.addWidget(button_widget)

            # Handle window close properly - treat as cancel
            # Store the connection so we can disconnect it later if needed
            rejected_connection = custom_dialog.rejected.connect(cancel_settings)

            # Show dialog and wait for result
            result = custom_dialog.exec()

            # If user cancelled at this dialog, cancel the whole scan
            if not settings_saved:
                self.append_log("⚠️ QA scan canceled - no custom settings were saved.")
                return
        refreshed_qa_settings = _load_current_qa_settings()
        if selected_mode_value == "custom" and 'custom_mode_settings' in qa_settings:
            refreshed_qa_settings['custom_mode_settings'] = qa_settings['custom_mode_settings']
        qa_settings = refreshed_qa_settings
        try:
            if 'mode_dialog' in locals() and mode_dialog is not None:
                mode_dialog._qa_settings_ref = qa_settings
        except Exception:
            pass

        # Check if word count cross-reference is enabled but no source file is selected
        check_word_count = qa_settings.get('check_word_count_ratio', False)
        disable_word_count_for_run = False
        epub_files_to_scan = []
        primary_epub_path = None

        # Determine if text file mode is enabled
        text_file_mode = self.config.get('qa_text_file_mode', False)
        if hasattr(self, 'qa_text_file_mode_checkbox'):
            try:
                text_file_mode = bool(self.qa_text_file_mode_checkbox.isChecked())
            except Exception:
                pass

        # ALWAYS populate epub_files_to_scan for auto-search, regardless of word count checking
        epub_files_to_scan, primary_epub_path, direct_text_only = self._qa_auto_search_sources()
        if direct_text_only:
            return

        # Now handle word count specific logic if enabled
        if check_word_count:
            print("[DEBUG] Word count check is enabled, validating EPUB availability...")

            # Check if we have source files for word count analysis
            if not epub_files_to_scan:
                # No source files available for word count analysis
                file_type = "text" if text_file_mode else "EPUB/HTML"
                msg = QMessageBox(self)
                msg.setIcon(QMessageBox.Warning)
                msg.setWindowTitle(f"No Source {file_type.upper()} Selected")
                msg.setText(f"Word count cross-reference is enabled but no source {file_type} file is selected.")
                msg.setInformativeText("Would you like to:\n"
                                      "• YES - Continue scan without word count analysis\n"
                                      f"• NO - Select a {file_type} file now\n"
                                      "• CANCEL - Cancel the scan")
                msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
                result = msg.exec()

                if result == QMessageBox.Cancel:
                    self.append_log("⚠️ QA scan canceled.")
                    return
                elif result == QMessageBox.No:  # No - Select source file now
                    if text_file_mode:
                        epub_path, _ = QFileDialog.getOpenFileName(
                            self,
                            "Select Source Text File",
                            "",
                            "Text files (*.txt);;All files (*.*)"
                        )
                    else:
                        epub_path, _ = QFileDialog.getOpenFileName(
                            self,
                            "Select Source EPUB or HTML File",
                            "",
                            "EPUB/HTML files (*.epub *.html *.htm *.xhtml);;EPUB files (*.epub);;HTML files (*.html *.htm *.xhtml);;All files (*.*)"
                        )

                    if not epub_path:
                        retry = QMessageBox.question(
                            self,
                            "No File Selected",
                            f"No {file_type} file was selected.\n\n" +
                            "Do you want to continue the scan without word count analysis?",
                            QMessageBox.Yes | QMessageBox.No
                        )

                        if retry == QMessageBox.No:
                            self.append_log("⚠️ QA scan canceled.")
                            return
                        else:
                            qa_settings = qa_settings.copy()
                            qa_settings['check_word_count_ratio'] = False
                            disable_word_count_for_run = True
                            self.append_log("ℹ️ Proceeding without word count analysis.")
                            epub_files_to_scan = []
                    else:
                        self.selected_epub_path = epub_path
                        self.config['last_epub_path'] = epub_path
                        self.save_config(show_message=False)
                        self.append_log(f"✅ Selected {file_type}: {os.path.basename(epub_path)}")
                        epub_files_to_scan = [epub_path]
                else:  # Yes - Continue without word count
                    qa_settings = qa_settings.copy()
                    qa_settings['check_word_count_ratio'] = False
                    disable_word_count_for_run = True
                    self.append_log("ℹ️ Proceeding without word count analysis.")
                    epub_files_to_scan = []
        # Try to auto-detect output folders based on EPUB files
        folders_to_scan = []
        # Get auto-search preference from checkbox if it exists, otherwise from config
        auto_search_enabled = self._qa_auto_search_enabled()

        if auto_search_enabled and epub_files_to_scan:
            # Process each EPUB file to find its corresponding output folder
            folders_to_scan.extend(self._auto_search_output_folders(epub_files_to_scan))

        # Fallback behavior - if no folders found through auto-detection
        if not folders_to_scan:
            if auto_search_enabled:
                # Auto-search failed, offer manual selection as fallback
                self.append_log("⚠️ Auto-search enabled but no matching output folder found")
                self.append_log("📁 Falling back to manual folder selection...")

                selected_folder = _normalize_qa_dialog_path(
                    QFileDialog.getExistingDirectory(
                        self,
                        "Auto-search failed - Select Output Folder to Scan"
                    )
                )
                if not selected_folder:
                    self.append_log("⚠️ QA scan canceled - no folder selected.")
                    return

                try:
                    from qa_scan_runtime import is_direct_text_qa_path
                    if is_direct_text_qa_path(selected_folder):
                        self.append_log("⏭️ QA scan skipped: Direct Text folders are excluded.")
                        return
                except Exception:
                    pass

                # Verify the selected folder contains scannable files
                try:
                    files = os.listdir(selected_folder)
                    # Respect text file mode when validating manual selection
                    text_file_mode = self.config.get('qa_text_file_mode', False)
                    if hasattr(self, 'qa_text_file_mode_checkbox'):
                        try:
                            text_file_mode = bool(self.qa_text_file_mode_checkbox.isChecked())
                        except Exception:
                            pass

                    if text_file_mode:
                        # For text mode, check for both .txt AND .html files (PDFs generate .html)
                        target_files = [
                            f for f in files
                            if f.lower().endswith('.txt') or is_html_like_path(f)
                        ]
                        file_type = "TXT/HTML"
                    else:
                        target_files = [f for f in files if is_html_like_path(f)]
                        file_type = "HTML/XHTML"

                    if target_files:
                        folders_to_scan.append(selected_folder)
                        self.append_log(f"✓ Manual selection: {os.path.basename(selected_folder)} ({len(target_files)} {file_type} files)")
                    else:
                        self.append_log(f"❌ Selected folder contains no {file_type} files: {selected_folder}")
                        return
                except Exception as e:
                    self.append_log(f"❌ Error checking selected folder: {e}")
                    return
            if non_interactive:
                # Add debug info for scanning phase
                if epub_files_to_scan:
                    self.append_log(f"⚠️ Scanning phase: No matching output folders found for {len(epub_files_to_scan)} EPUB file(s)")
                    for epub_path in epub_files_to_scan:
                        epub_base = os.path.splitext(os.path.basename(epub_path))[0]
                        epub_parent_dir = os.path.dirname(os.path.abspath(epub_path))
                        expected_folder = os.path.join(epub_parent_dir, epub_base)
                        self.append_log(f"  [{epub_base}] Expected: {expected_folder}")
                        self.append_log(f"  [{epub_base}] Exists: {os.path.isdir(expected_folder)}")

                    # List actual folders in EPUB parent directory for debugging
                    try:
                        epub_parent_dir = os.path.dirname(os.path.abspath(epub_files_to_scan[0]))
                        actual_folders = [d for d in os.listdir(epub_parent_dir) if os.path.isdir(os.path.join(epub_parent_dir, d)) and not d.startswith('.')]
                        if actual_folders:
                            self.append_log(f"  Available folders: {', '.join(actual_folders[:10])}{'...' if len(actual_folders) > 10 else ''}")
                    except Exception:
                        pass
                else:
                    self.append_log("⚠️ Scanning phase: No EPUB files available for folder detection")

                self.append_log("⚠️ Skipping scan")
                return

            # Clean single folder selection - no messageboxes, no harassment
            self.append_log("📁 Select folder to scan...")

            folders_to_scan = []

            # Simply select one folder - clean and simple
            # Adjust caption to reflect current file mode
            text_file_mode = self.config.get('qa_text_file_mode', False)
            if hasattr(self, 'qa_text_file_mode_checkbox'):
                try:
                    text_file_mode = bool(self.qa_text_file_mode_checkbox.isChecked())
                except Exception:
                    pass
            caption = "Select Folder with TXT Files" if text_file_mode else "Select Folder with HTML Files"

            selected_folder = _normalize_qa_dialog_path(
                QFileDialog.getExistingDirectory(
                    self,
                    caption
                )
            )
            if not selected_folder:
                self.append_log("⚠️ QA scan canceled - no folder selected.")
                return

            try:
                from qa_scan_runtime import is_direct_text_qa_path
                if is_direct_text_qa_path(selected_folder):
                    self.append_log("⏭️ QA scan skipped: Direct Text folders are excluded.")
                    return
            except Exception:
                pass

            folders_to_scan.append(selected_folder)
            self.append_log(f"  ✓ Selected folder: {os.path.basename(selected_folder)}")
            self.append_log(f"📁 Single folder scan mode - scanning: {os.path.basename(folders_to_scan[0])}")

        # Final hard guard for every automatic/preselected folder path.
        try:
            from qa_scan_runtime import is_direct_text_qa_path
            allowed_folders = []
            for raw_candidate_folder in folders_to_scan:
                candidate_folder = _normalize_qa_dialog_path(raw_candidate_folder)
                if not candidate_folder:
                    self.append_log("⚠️ Ignoring an invalid or canceled output-folder selection.")
                    continue
                candidate_folder = os.path.abspath(candidate_folder)
                if not os.path.isdir(candidate_folder):
                    self.append_log(f"⚠️ Ignoring missing output folder: {candidate_folder}")
                    continue
                if is_direct_text_qa_path(candidate_folder):
                    self.append_log(
                        f"⏭️ Skipping Direct Text folder during QA scan: {candidate_folder}"
                    )
                else:
                    allowed_folders.append(candidate_folder)
            folders_to_scan = allowed_folders
        except Exception:
            pass

        if not folders_to_scan:
            self.append_log("⏭️ QA scan skipped: no non-Direct-Text output folders were selected.")
            return

        mode = selected_mode_value

        # Initialize epub_path for use in run_scan() function
        # This ensures epub_path is always defined even when manually selecting folders
        epub_path = None
        if epub_files_to_scan:
            epub_path = epub_files_to_scan[0]  # Use first EPUB as global fallback
            if len(epub_files_to_scan) > 1:
                self.append_log(f"📚 {len(epub_files_to_scan)} source files selected (primary: {os.path.basename(epub_path)})")
            else:
                self.append_log(f"📚 Using EPUB from scan list: {os.path.basename(epub_path)}")
        elif hasattr(self, 'selected_epub_path') and self.selected_epub_path:
            epub_path = self.selected_epub_path
            self.append_log(f"📚 Using stored EPUB: {os.path.basename(epub_path)}")
        elif primary_epub_path:
            epub_path = primary_epub_path
            self.append_log(f"📚 Using primary EPUB: {os.path.basename(epub_path)}")
        else:
            self.append_log("ℹ️ No EPUB file configured (word count analysis will be disabled if needed)")

        # The scan itself runs in a background executor.  Resolve every
        # interactive mismatch choice here, while we are still on Qt's GUI
        # thread; constructing QMessageBox/QFileDialog in run_scan() can crash
        # Qt when the user closes the dialog.
        if len(folders_to_scan) == 1 and epub_path:
            preflight_settings = _load_current_qa_settings()
            if selected_mode_value == "custom" and 'custom_mode_settings' in qa_settings:
                preflight_settings['custom_mode_settings'] = qa_settings['custom_mode_settings']
            if (
                not disable_word_count_for_run
                and preflight_settings.get('check_word_count_ratio', False)
                and preflight_settings.get('warn_name_mismatch', True)
            ):
                epub_name = os.path.splitext(os.path.basename(epub_path))[0]
                source_kind = (
                    "HTML"
                    if epub_path.lower().endswith(('.html', '.htm', '.xhtml'))
                    else "EPUB"
                )
                folder_name_for_check = os.path.basename(folders_to_scan[0].rstrip('/\\'))
                names_match = check_epub_folder_match(
                    epub_name,
                    folder_name_for_check,
                    preflight_settings.get('custom_output_suffixes', ''),
                )
                if not names_match and not non_interactive:
                    msg = QMessageBox(self)
                    msg.setIcon(QMessageBox.Warning)
                    msg.setWindowTitle("Source/Folder Name Mismatch")
                    msg.setText(
                        "The source file and output folder names don't match:\n\n"
                        f"📖 {source_kind}: {epub_name}\n"
                        f"📁 Folder: {folder_name_for_check}\n\n"
                        "This might mean you're comparing the wrong files."
                    )
                    msg.setInformativeText(
                        "Would you like to:\n"
                        "• YES - Continue anyway (I'm sure these match)\n"
                        "• NO - Select a different source file\n"
                        "• CANCEL - Cancel the scan"
                    )
                    msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
                    result = msg.exec()

                    if result == QMessageBox.Cancel:
                        self.append_log("⚠️ QA scan canceled due to source/folder mismatch.")
                        return
                    if result == QMessageBox.No:
                        current_text_file_mode = self.config.get('qa_text_file_mode', False)
                        if hasattr(self, 'qa_text_file_mode_checkbox'):
                            try:
                                current_text_file_mode = bool(self.qa_text_file_mode_checkbox.isChecked())
                            except Exception:
                                pass

                        if current_text_file_mode:
                            new_epub_path, _ = QFileDialog.getOpenFileName(
                                self,
                                "Select Different Source Text/PDF File",
                                "",
                                "Source files (*.txt *.pdf);;Text files (*.txt);;PDF files (*.pdf);;All files (*.*)",
                            )
                        else:
                            new_epub_path, _ = QFileDialog.getOpenFileName(
                                self,
                                "Select Different Source EPUB or HTML File",
                                "",
                                "EPUB/HTML files (*.epub *.html *.htm *.xhtml);;EPUB files (*.epub);;HTML files (*.html *.htm *.xhtml);;All files (*.*)",
                            )
                        new_epub_path = _normalize_qa_dialog_path(new_epub_path)

                        if new_epub_path:
                            epub_path = new_epub_path
                            epub_files_to_scan = [new_epub_path]
                            self.selected_epub_path = new_epub_path
                            self.config['last_epub_path'] = new_epub_path
                            self.save_config(show_message=False)
                            self.append_log(f"✅ Updated EPUB: {os.path.basename(new_epub_path)}")
                        else:
                            proceed = QMessageBox.question(
                                self,
                                "No File Selected",
                                "No EPUB file was selected.\n\n"
                                "Continue scan without word count analysis?",
                                QMessageBox.Yes | QMessageBox.No,
                            )
                            if proceed == QMessageBox.No:
                                self.append_log("⚠️ QA scan canceled.")
                                return
                            disable_word_count_for_run = True
                            epub_path = None
                            epub_files_to_scan = []
                            self.append_log("ℹ️ Proceeding without word count analysis.")

        # Build lookup map: basename (no extension) -> full path for multi-EPUB matching
        _epub_basename_map = {}
        for _ef in epub_files_to_scan:
            _eb = os.path.splitext(os.path.basename(_ef))[0]
            _epub_basename_map[_eb] = _ef

        # Initialize global selected_files that applies to single-folder scans
        global_selected_files = None
        if len(folders_to_scan) == 1 and preselected_files:
            global_selected_files = list(preselected_files)
        elif len(folders_to_scan) == 1 and (not non_interactive) and (not auto_search_enabled):
            # Scan all files in the folder - no messageboxes asking about specific files
            # User can set up file preselection if they need specific files
            pass

        # Log bulk scan start
        if len(folders_to_scan) == 1:
            self.append_log(f"🔍 Starting QA scan in {mode.upper()} mode for folder: {folders_to_scan[0]}")
        else:
            self.append_log(f"🔍 Starting bulk QA scan in {mode.upper()} mode for {len(folders_to_scan)} folders")

        self.stop_requested = False

        def run_scan():
            try:
                # The bulk loop is qa_scan_runtime.run_bulk_qa_scan (shared with Glossarion Mobile)
                from qa_scan_runtime import run_bulk_qa_scan

                def _remember_report(report_path):
                    # Record last generated report path for quick access
                    self.last_qa_report_path = report_path

                run_bulk_qa_scan(
                    folders_to_scan,
                    mode=mode,
                    epub_path=epub_path,
                    qa_settings=qa_settings,
                    load_settings=_load_current_qa_settings,
                    selected_mode_value=selected_mode_value,
                    disable_word_count_for_run=disable_word_count_for_run,
                    epub_basename_map=_epub_basename_map,
                    global_selected_files=global_selected_files,
                    log=self.append_log,
                    stop_flag=lambda: self.stop_requested,
                    owner=self,
                    on_report=_remember_report,
                )

            except Exception as e:
                self.append_log(f"❌ QA scan error: {e}")
                self.append_log(f"Traceback: {traceback.format_exc()}")
            finally:
                # Clear thread/future refs so buttons re-enable
                self.qa_thread = None
                if hasattr(self, 'qa_future'):
                    try:
                        self.qa_future = None
                    except Exception:
                        pass
                # Emit signal to update button (thread-safe)
                self.thread_complete_signal.emit()

        # Run via shared executor
        self._ensure_executor()
        if self.executor:
            self.qa_future = self.executor.submit(run_scan)
            # Ensure UI is refreshed when QA work completes (button update handled by thread_complete_signal in finally block)
            def _qa_done_callback(f):
                try:
                    self.qa_future = None
                except Exception:
                    pass
            try:
                self.qa_future.add_done_callback(_qa_done_callback)
            except Exception:
                pass
        else:
            self.qa_thread = threading.Thread(target=run_scan, daemon=True)
            self.qa_thread.start()

        # Update button IMMEDIATELY after starting thread (synchronous)
        self.update_run_button()

    def show_qa_scanner_settings(self, parent_dialog, qa_settings, show=True):
        """Show QA Scanner settings dialog"""
        try:
            existing = getattr(self, "_qa_settings_dialog", None)
            if existing is not None:
                # Re-sync widgets with the latest saved config. The dialog is built
                # only once (prewarmed), so without this it keeps showing stale
                # state from the previous edit instead of what's in config.json.
                try:
                    _refresh = getattr(existing, "_refresh_qa_widgets", None)
                    if callable(_refresh):
                        _refresh()
                except Exception:
                    pass
                existing.setModal(False)
                existing.setWindowModality(Qt.NonModal)
                if show:
                    existing.setAttribute(Qt.WA_DontShowOnScreen, False)
                    try:
                        existing.ensurePolished()
                        layout = existing.layout()
                        if layout is not None:
                            layout.activate()
                    except Exception:
                        pass
                    try:
                        from dialog_animations import show_dialog_with_fade
                        show_dialog_with_fade(existing, duration=180)
                    except Exception:
                        try:
                            existing.setWindowOpacity(1.0)
                        except Exception:
                            pass
                        existing.show()
                    try:
                        self._refresh_qa_settings_source_status()
                        existing.raise_()
                        existing.activateWindow()
                    except Exception:
                        pass
                else:
                    _prewarm_dialog_offscreen(existing)
                return existing
        except RuntimeError:
            self._qa_settings_dialog = None

        # Create settings dialog
        dialog = QDialog(parent_dialog)
        try:
            self._qa_settings_dialog = dialog
        except Exception:
            pass
        dialog.setAttribute(Qt.WA_DeleteOnClose, False)
        dialog.setWindowFlags(dialog.windowFlags() | Qt.Window)
        # Apply basic dark stylesheet IMMEDIATELY to prevent white flash
        # Set up icon path
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Halgakos.ico')

        dialog.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
                color: white;
            }
            QGroupBox {
                color: white;
                border: 1px solid #555;
                margin: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                color: white;
                left: 10px;
                padding: 0 5px;
            }
            QLabel {
                color: white;
            }
            QPushButton {
                background-color: #404040;
                color: white;
                border: 1px solid #555;
                padding: 5px;
            }
            QPushButton:hover {
                background-color: #505050;
            }
            QComboBox {
                background-color: #404040;
                color: white;
                border: 1px solid #555;
                padding: 5px;
                padding-right: 25px;
            }
            QComboBox:hover {
                background-color: #505050;
                border: 1px solid #777;
            }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 30px;
                border-left: 1px solid #555;
            }
            QComboBox::down-arrow {
                image: url(""" + icon_path.replace('\\', '/') + """);
                width: 16px;
                height: 16px;
            }
            QComboBox:on {
                border: 1px solid #888;
            }
            QComboBox QAbstractItemView {
                background-color: #404040;
                color: white;
                border: 1px solid #555;
                selection-background-color: #505050;
            }
        """)
        dialog.setWindowTitle("QA Scanner Settings")
        dialog.setModal(False)
        dialog.setWindowModality(Qt.NonModal)
        # Use screen ratios: 40% width, 85% height (decreased from 100%)
        screen = QApplication.primaryScreen().geometry()
        settings_width = int(screen.width() * 0.52)
        settings_height = int(screen.height() * 0.85)
        dialog.resize(settings_width, settings_height)

        # Set window icon and prepare icon path for comboboxes
        try:
            base_dir = sys._MEIPASS if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
            icon_path = os.path.join(base_dir, 'Halgakos.ico')
            if not os.path.exists(icon_path):
                icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Halgakos.ico')
            if not os.path.exists(icon_path):
                icon_path = os.path.join(os.getcwd(), 'Halgakos.ico')
            if os.path.exists(icon_path):
                dialog.setWindowIcon(QIcon(icon_path))
        except Exception:
            icon_path = os.path.join(os.getcwd(), 'Halgakos.ico')

        # Main layout
        main_layout = QVBoxLayout(dialog)

        # Scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # Scrollable content widget
        scroll_widget = QWidget()
        scroll_widget.setObjectName('scroll_widget')
        scroll_layout = QVBoxLayout(scroll_widget)
        scroll_layout.setContentsMargins(30, 20, 30, 20)
        scroll.setWidget(scroll_widget)
        main_layout.addWidget(scroll)

        loading_label = QLabel("Loading settings...")
        loading_label.setFont(QFont('Arial', 11, QFont.Bold))
        loading_label.setAlignment(Qt.AlignCenter)
        loading_label.setStyleSheet("color: #b9c7d5; padding: 24px;")
        scroll_layout.addWidget(loading_label)

        if show:
            try:
                dialog.setAttribute(Qt.WA_DontShowOnScreen, False)
                dialog.setWindowOpacity(1.0)
                dialog.show()
                dialog.raise_()
                dialog.activateWindow()
            except Exception:
                pass

        def _finish_settings_stream():
            try:
                loading_label.hide()
                loading_label.deleteLater()
            except Exception:
                pass
            try:
                dialog._qa_settings_stream_builder = None
                dialog._qa_settings_stream_loading = False
            except Exception:
                pass

        def _run_settings_stream_step(schedule_next=True):
            builder = getattr(dialog, '_qa_settings_stream_builder', None)
            if builder is None:
                return
            try:
                next(builder)
            except StopIteration:
                _finish_settings_stream()
                return
            except RuntimeError:
                _finish_settings_stream()
                return
            except Exception as exc:
                _finish_settings_stream()
                try:
                    print(f"QA settings stream failed: {exc}")
                except Exception:
                    pass
                return
            if schedule_next:
                QTimer.singleShot(8, _run_settings_stream_step)

        def _build_settings_dialog_stream():
            # Helper function to disable mousewheel on spinboxes and comboboxes
            def disable_wheel_event(widget):
                widget.wheelEvent = lambda event: event.ignore()

            # Word count multiplier defaults (factory) - character-based ratios
            base_multiplier_defaults = {
                'english': 1.0, 'spanish': 1.10, 'french': 1.10, 'german': 1.05, 'italian': 1.05,
                'portuguese': 1.10, 'russian': 1.15, 'arabic': 1.15, 'hindi': 1.10, 'turkish': 1.05,
                'chinese': 2.50, 'chinese (simplified)': 2.50, 'chinese (traditional)': 2.50,
                'japanese': 2.20, 'korean': 2.30, 'hebrew': 1.05, 'thai': 1.10,
                'other': 1.0
            }
            # Merge current settings over factory defaults for initial display
            wordcount_defaults = dict(base_multiplier_defaults)
            user_mults = qa_settings.get('word_count_multipliers', {})
            if isinstance(user_mults, dict):
                wordcount_defaults.update(user_mults)
            # Immutable factory defaults for reset
            default_wordcount_defaults = dict(base_multiplier_defaults)
            # Title
            title_label = QLabel("QA Scanner Settings")
            title_label.setFont(QFont('Arial', 24, QFont.Bold))
            title_label.setAlignment(Qt.AlignCenter)
            scroll_layout.addWidget(title_label)
            scroll_layout.addSpacing(20)

            # Foreign Character Settings Section
            foreign_group = QGroupBox("Foreign Character Detection")
            foreign_group.setFont(QFont('Arial', 12, QFont.Bold))
            foreign_layout = QVBoxLayout(foreign_group)
            foreign_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(foreign_group)

            # Source Language setting (for multiplier selection)
            source_lang_widget = QWidget()
            source_lang_layout = QHBoxLayout(source_lang_widget)
            source_lang_layout.setContentsMargins(0, 0, 0, 6)

            source_lang_label = QLabel("Source language (for word-count multiplier):")
            source_lang_label.setFont(QFont('Arial', 10))
            source_lang_layout.addWidget(source_lang_label)

            source_language_options = [
                'Auto', 'Chinese (Simplified)', 'Chinese (Traditional)',
                'Japanese', 'Korean', 'English', 'Spanish', 'French', 'German',
                'Italian', 'Portuguese', 'Russian', 'Arabic', 'Hindi', 'Turkish',
                'Hebrew', 'Thai', 'Other'
            ]
            source_lang_combo = QComboBox()
            source_lang_combo.setEditable(True)
            source_lang_combo.addItems(source_language_options)
            source_lang_combo.setCurrentText(qa_settings.get('source_language', 'Auto').title())
            source_lang_combo.setMinimumWidth(240)
            disable_wheel_event(source_lang_combo)
            source_lang_layout.addWidget(source_lang_combo)

            source_lang_hint = QLabel("(Auto = detect via script/CJK heuristics)")
            source_lang_hint.setFont(QFont('Arial', 9))
            source_lang_hint.setStyleSheet("color: gray;")
            source_lang_layout.addWidget(source_lang_hint)
            source_lang_layout.addStretch()
            foreign_layout.addWidget(source_lang_widget)

            # Target Language setting
            target_lang_widget = QWidget()
            target_lang_layout = QHBoxLayout(target_lang_widget)
            target_lang_layout.setContentsMargins(0, 0, 0, 10)

            target_lang_label = QLabel("Target language:")
            target_lang_label.setFont(QFont('Arial', 10))
            target_lang_layout.addWidget(target_lang_label)

            # Capitalize the stored value for display in combobox
            stored_language = qa_settings.get('target_language', 'english')
            display_language = stored_language.capitalize()
            target_language_combo = QComboBox()
            target_language_combo.setEditable(True)
            target_language_combo.addItems(list(TARGET_LANGUAGES))

            target_language_combo.setMinimumWidth(360)
            target_language_combo.setMinimumContentsLength(24)  # ensure popup and line edit stay wide
            target_language_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            # Prefer the main GUI's target language for display if available
            initial_display = self.config.get('output_language') or display_language
            target_language_combo.setCurrentText(initial_display)
            target_language_combo.setMinimumWidth(150)
            disable_wheel_event(target_language_combo)
            target_lang_layout.addWidget(target_language_combo)

            target_lang_hint = QLabel("(characters from other scripts will be flagged)")
            target_lang_hint.setFont(QFont('Arial', 9))
            target_lang_hint.setStyleSheet("color: gray;")
            target_lang_layout.addWidget(target_lang_hint)
            target_lang_layout.addStretch()
            foreign_layout.addWidget(target_lang_widget)

            # Threshold setting
            threshold_widget = QWidget()
            threshold_layout = QHBoxLayout(threshold_widget)
            threshold_layout.setContentsMargins(0, 10, 0, 10)

            threshold_label = QLabel("Minimum foreign characters to flag:")
            threshold_label.setFont(QFont('Arial', 10))
            threshold_layout.addWidget(threshold_label)

            threshold_spinbox = QSpinBox()
            threshold_spinbox.setMinimum(0)
            threshold_spinbox.setMaximum(1000)
            threshold_spinbox.setValue(qa_settings.get('foreign_char_threshold', 0))
            threshold_spinbox.setMinimumWidth(100)
            disable_wheel_event(threshold_spinbox)
            threshold_layout.addWidget(threshold_spinbox)

            threshold_hint = QLabel("(0 = always flag, higher = more tolerant)")
            threshold_hint.setFont(QFont('Arial', 9))
            threshold_hint.setStyleSheet("color: gray;")
            threshold_layout.addWidget(threshold_hint)
            threshold_layout.addStretch()
            foreign_layout.addWidget(threshold_widget)

            # Whole-pattern whitelist for kaomoji and other mixed-script emoticons.
            emoticon_whitelist_row = QWidget()
            emoticon_whitelist_layout = QHBoxLayout(emoticon_whitelist_row)
            emoticon_whitelist_layout.setContentsMargins(0, 4, 0, 10)
            whitelist_emoticon_patterns_checkbox = self._create_styled_checkbox(
                "Whitelist emoticon patterns"
            )
            whitelist_emoticon_patterns_checkbox.setChecked(
                qa_settings.get('whitelist_emoticon_patterns', False)
            )
            whitelist_emoticon_patterns_checkbox.setToolTip(
                "Ignore complete, listed emoticon patterns during foreign-character detection. "
                "Individual Cyrillic, Korean, Japanese, and other script characters remain detectable elsewhere."
            )
            emoticon_whitelist_layout.addWidget(whitelist_emoticon_patterns_checkbox)
            edit_emoticon_patterns_button = QPushButton("Edit phrases…")
            edit_emoticon_patterns_button.setToolTip(
                "View and edit complete emoticon patterns that should be ignored"
            )
            emoticon_whitelist_layout.addWidget(edit_emoticon_patterns_button)
            emoticon_whitelist_layout.addStretch()
            foreign_layout.addWidget(emoticon_whitelist_row)

            # Ruby annotations keep source-script readings (rt) beside the
            # translated base text; some books want them ignored entirely.
            ruby_row = QWidget()
            ruby_layout = QHBoxLayout(ruby_row)
            ruby_layout.setContentsMargins(0, 0, 0, 10)
            exclude_ruby_tags_checkbox = self._create_styled_checkbox(
                "Exclude ruby annotation tags (ruby / rb / rt) from foreign character detection"
            )
            exclude_ruby_tags_checkbox.setChecked(
                bool(qa_settings.get('exclude_ruby_tags', False))
            )
            exclude_ruby_tags_checkbox.setToolTip(
                "Ignore text inside ruby, rb, rt, rp and rtc tags when counting foreign characters. "
                "Applies to the QA scanner, chunk-level QA, and multipass partial refinement targets."
            )
            ruby_layout.addWidget(exclude_ruby_tags_checkbox)
            ruby_layout.addStretch()
            foreign_layout.addWidget(ruby_row)

            emoticon_patterns_holder = [list(
                qa_settings.get('emoticon_patterns', DEFAULT_EMOTICON_PATTERNS)
            )]
            emoticon_patterns_regex_holder = [bool(
                qa_settings.get('emoticon_patterns_are_regex', False)
            )]

            def show_emoticon_patterns():
                editor_dialog = getattr(self, '_qa_emoticon_patterns_dialog', None)
                if editor_dialog is None:
                    editor_dialog = QDialog(self)
                    editor_dialog.setWindowTitle("Whitelisted Emoticon Patterns")
                    editor_dialog.setModal(False)
                    editor_dialog.setWindowModality(Qt.NonModal)
                    editor_dialog.setMinimumSize(720, 520)
                    editor_layout = QVBoxLayout(editor_dialog)
                    help_label = QLabel(
                        "Enter one complete emoticon per line. Literal entries are matched exactly, "
                        "including capitalization and internal spacing. Only the full matched pattern "
                        "is ignored; the same foreign characters elsewhere are still reported."
                    )
                    help_label.setWordWrap(True)
                    editor_layout.addWidget(help_label)
                    pattern_editor = QTextEdit()
                    pattern_editor.setAcceptRichText(False)
                    pattern_editor.setFont(QFont('Consolas', 11))
                    pattern_editor.setPlaceholderText(
                        "Example:\n¯\\_(ツ)_/¯\n(ㅠ_ㅠ)\nщ(ﾟДﾟщ)"
                    )
                    editor_layout.addWidget(pattern_editor)
                    regex_checkbox = self._create_styled_checkbox(
                        "Advanced: treat each line as a regular expression"
                    )
                    regex_checkbox.setToolTip(
                        "Enable only if you are familiar with Python regular expressions."
                    )
                    editor_layout.addWidget(regex_checkbox)
                    regex_example_label = QLabel(
                        "Example:  [ㅠㅜ]{2,}\n"
                        "Matches a run of two or more Korean crying characters."
                    )
                    regex_example_label.setWordWrap(True)
                    regex_example_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    regex_example_label.setStyleSheet(
                        "color: #b8b8b8; padding: 6px 10px; "
                        "background-color: #252525; border-radius: 4px;"
                    )
                    regex_example_label.setVisible(False)
                    editor_layout.addWidget(regex_example_label)

                    def toggle_regex_help(enabled):
                        regex_example_label.setVisible(enabled)
                        if enabled:
                            pattern_editor.setPlaceholderText(
                                "One Python regular expression per line\nExample: [ㅠㅜ]{2,}"
                            )
                        else:
                            pattern_editor.setPlaceholderText(
                                "Example:\n¯\\_(ツ)_/¯\n(ㅠ_ㅠ)\nщ(ﾟДﾟщ)"
                            )

                    regex_checkbox.toggled.connect(toggle_regex_help)
                    status_label = QLabel("")
                    editor_layout.addWidget(status_label)
                    button_row = QHBoxLayout()
                    restore_button = QPushButton("Restore Defaults")
                    save_button = QPushButton("Save Phrases")
                    close_button = QPushButton("Close")
                    button_row.addWidget(restore_button)
                    button_row.addStretch()
                    button_row.addWidget(save_button)
                    button_row.addWidget(close_button)
                    editor_layout.addLayout(button_row)

                    def save_patterns():
                        patterns = [
                            line.strip()
                            for line in pattern_editor.toPlainText().splitlines()
                            if line.strip()
                        ]
                        invalid = []
                        if regex_checkbox.isChecked():
                            for line_number, pattern in enumerate(patterns, 1):
                                try:
                                    re.compile(pattern)
                                except re.error as exc:
                                    invalid.append(f"Line {line_number}: {exc}")
                        if invalid:
                            status_label.setText("❌ " + invalid[0])
                            QMessageBox.warning(
                                editor_dialog,
                                "Invalid Regular Expression",
                                "The patterns were not saved:\n\n" + "\n".join(invalid),
                            )
                            return
                        emoticon_patterns_holder[0] = patterns
                        emoticon_patterns_regex_holder[0] = regex_checkbox.isChecked()
                        qa_settings['emoticon_patterns'] = list(patterns)
                        qa_settings['emoticon_patterns_are_regex'] = regex_checkbox.isChecked()
                        scanner_settings = self.config.setdefault('qa_scanner_settings', {})
                        scanner_settings['emoticon_patterns'] = list(patterns)
                        scanner_settings['emoticon_patterns_are_regex'] = regex_checkbox.isChecked()
                        noun = "advanced pattern" if regex_checkbox.isChecked() else "phrase"
                        status_label.setText(f"✅ Saved {len(patterns)} {noun}(s)")
                        try:
                            self.save_config(show_message=False)
                        except Exception as exc:
                            status_label.setText(f"❌ Could not save configuration: {exc}")

                    def restore_defaults():
                        confirm_box = QMessageBox(editor_dialog)
                        confirm_box.setIcon(QMessageBox.Question)
                        confirm_box.setWindowTitle("Restore Default Emoticons?")
                        confirm_box.setText(
                            "Replace all emoticon patterns currently shown with the default list?"
                        )
                        confirm_box.setInformativeText(
                            "Your saved patterns will not change until you click Save Phrases."
                        )
                        confirm_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
                        confirm_box.setDefaultButton(QMessageBox.No)
                        if confirm_box.exec() != QMessageBox.Yes:
                            return
                        pattern_editor.setPlainText("\n".join(DEFAULT_EMOTICON_PATTERNS))
                        regex_checkbox.setChecked(False)
                        status_label.setText(
                            "Defaults loaded. Click Save Phrases to keep them."
                        )

                    restore_button.clicked.connect(restore_defaults)
                    save_button.clicked.connect(save_patterns)
                    close_button.clicked.connect(editor_dialog.close)

                    def persist_geometry(_result):
                        try:
                            geometry_hex = bytes(
                                editor_dialog.saveGeometry().toHex()
                            ).decode('ascii')
                            self.config['qa_emoticon_patterns_dialog_geometry'] = geometry_hex
                            self.save_config(show_message=False)
                        except Exception:
                            pass

                    editor_dialog.finished.connect(persist_geometry)
                    editor_dialog._pattern_editor = pattern_editor
                    editor_dialog._regex_checkbox = regex_checkbox
                    editor_dialog._status_label = status_label
                    self._qa_emoticon_patterns_dialog = editor_dialog

                editor_dialog._pattern_editor.setPlainText(
                    "\n".join(emoticon_patterns_holder[0])
                )
                editor_dialog._regex_checkbox.setChecked(
                    emoticon_patterns_regex_holder[0]
                )
                editor_dialog._status_label.setText("")
                geometry_hex = self.config.get(
                    'qa_emoticon_patterns_dialog_geometry', ''
                )
                if geometry_hex and not getattr(
                    editor_dialog, '_geometry_restored', False
                ):
                    try:
                        from PySide6.QtCore import QByteArray
                        editor_dialog.restoreGeometry(
                            QByteArray.fromHex(geometry_hex.encode('ascii'))
                        )
                    except Exception:
                        pass
                    editor_dialog._geometry_restored = True
                editor_dialog.show()
                editor_dialog.raise_()
                editor_dialog.activateWindow()

            edit_emoticon_patterns_button.clicked.connect(show_emoticon_patterns)

            # Excluded characters
            excluded_label = QLabel("Additional characters to exclude from detection:")
            excluded_label.setFont(QFont('Arial', 10))
            foreign_layout.addWidget(excluded_label)

            # Text edit for excluded characters
            excluded_text = QTextEdit()
            excluded_text.setMaximumHeight(150)
            excluded_text.setFont(QFont('Consolas', 10))
            excluded_text.setPlainText(qa_settings.get('excluded_characters', ''))
            foreign_layout.addWidget(excluded_text)

            excluded_hint = QLabel("Enter characters separated by spaces (e.g., ™ © ® • …)")
            excluded_hint.setFont(QFont('Arial', 9))
            excluded_hint.setStyleSheet("color: gray;")
            foreign_layout.addWidget(excluded_hint)

            scroll_layout.addSpacing(20)
            yield

            # Detection Options Section
            detection_group = QGroupBox("Detection Options")
            detection_group.setFont(QFont('Arial', 12, QFont.Bold))
            detection_layout = QVBoxLayout(detection_group)
            detection_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(detection_group)

            # Checkboxes for detection options
            check_encoding_checkbox = self._create_styled_checkbox("Check for encoding issues (�, □, ◇)")
            check_encoding_checkbox.setChecked(qa_settings.get('check_encoding_issues', False))
            detection_layout.addWidget(check_encoding_checkbox)

            check_repetition_checkbox = self._create_styled_checkbox("Check for excessive repetition")
            check_repetition_checkbox.setChecked(qa_settings.get('check_repetition', True))
            detection_layout.addWidget(check_repetition_checkbox)

            check_artifacts_checkbox = self._create_styled_checkbox("Check for translation artifacts (MTL notes, watermarks)")
            check_artifacts_checkbox.setChecked(qa_settings.get('check_translation_artifacts', True))
            detection_layout.addWidget(check_artifacts_checkbox)

            # Separate toggle and editable leading-phrase list for AI artifacts.
            ai_artifact_row = QWidget()
            ai_artifact_layout = QHBoxLayout(ai_artifact_row)
            ai_artifact_layout.setContentsMargins(20, 0, 0, 0)
            check_ai_artifacts_checkbox = self._create_styled_checkbox(
                "Check for AI artifacts (\"Sure, here’s…\", thinking tags, JSON)"
            )
            check_ai_artifacts_checkbox.setChecked(
                qa_settings.get('check_ai_artifacts', False)
            )
            ai_artifact_layout.addWidget(check_ai_artifacts_checkbox)
            edit_ai_artifact_button = QPushButton("Edit phrases…")
            edit_ai_artifact_button.setToolTip(
                "View and edit leading phrases that should be flagged"
            )
            ai_artifact_layout.addWidget(edit_ai_artifact_button)
            ai_artifact_layout.addStretch()
            detection_layout.addWidget(ai_artifact_row)

            ai_artifact_patterns_holder = [list(
                qa_settings.get(
                    'ai_artifact_patterns',
                    DEFAULT_AI_ARTIFACT_PATTERNS,
                )
            )]
            ai_artifact_regex_holder = [bool(
                qa_settings.get('ai_artifact_patterns_are_regex', False)
            )]

            def show_ai_artifact_patterns():
                editor_dialog = getattr(self, '_qa_ai_artifact_patterns_dialog', None)
                if editor_dialog is None:
                    editor_dialog = QDialog(self)
                    editor_dialog.setWindowTitle("AI Artifact Phrases")
                    editor_dialog.setModal(False)
                    editor_dialog.setWindowModality(Qt.NonModal)
                    editor_dialog.setMinimumSize(620, 340)
                    editor_layout = QVBoxLayout(editor_dialog)
                    help_label = QLabel(
                        "Enter one phrase per line. If the first non-empty line starts with any "
                        "phrase, the scanner will flag it. Capitalization does not matter. "
                        "Thinking tags, JSON, and code fences are checked separately."
                    )
                    help_label.setWordWrap(True)
                    editor_layout.addWidget(help_label)
                    pattern_editor = QTextEdit()
                    pattern_editor.setAcceptRichText(False)
                    pattern_editor.setPlaceholderText(
                        "Example:\nSure\nHere's the translation\nI'll translate"
                    )
                    editor_layout.addWidget(pattern_editor)
                    regex_checkbox = self._create_styled_checkbox(
                        "Advanced: treat each line as a regular expression"
                    )
                    regex_checkbox.setToolTip(
                        "Enable only if you are familiar with Python regular expressions."
                    )
                    editor_layout.addWidget(regex_checkbox)
                    regex_example_label = QLabel(
                        "Example:  (Sure|Okay)[,:]?\\s+here\\s+is\n"
                        "Patterns are matched against the beginning of the first non-empty line."
                    )
                    regex_example_label.setWordWrap(True)
                    regex_example_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    regex_example_label.setStyleSheet(
                        "color: #b8b8b8; padding: 6px 10px; "
                        "background-color: #252525; border-radius: 4px;"
                    )
                    regex_example_label.setVisible(False)
                    editor_layout.addWidget(regex_example_label)

                    def toggle_regex_help(enabled):
                        regex_example_label.setVisible(enabled)
                        if enabled:
                            pattern_editor.setPlaceholderText(
                                "One Python regular expression per line\n"
                                "Example: (Sure|Okay)[,:]?\\s+here\\s+is"
                            )
                        else:
                            pattern_editor.setPlaceholderText(
                                "Example:\nSure\nHere's the translation\nI'll translate"
                            )

                    regex_checkbox.toggled.connect(toggle_regex_help)
                    status_label = QLabel("")
                    editor_layout.addWidget(status_label)
                    button_row = QHBoxLayout()
                    restore_button = QPushButton("Restore Defaults")
                    save_button = QPushButton("Save Phrases")
                    close_button = QPushButton("Close")
                    button_row.addWidget(restore_button)
                    button_row.addStretch()
                    button_row.addWidget(save_button)
                    button_row.addWidget(close_button)
                    editor_layout.addLayout(button_row)

                    def save_patterns():
                        patterns = [
                            line.strip() for line in pattern_editor.toPlainText().splitlines()
                            if line.strip()
                        ]
                        invalid = []
                        if regex_checkbox.isChecked():
                            for line_number, pattern in enumerate(patterns, 1):
                                try:
                                    re.compile(pattern, re.IGNORECASE)
                                except re.error as exc:
                                    invalid.append(f"Line {line_number}: {exc}")
                        if invalid:
                            status_label.setText("❌ " + invalid[0])
                            QMessageBox.warning(
                                editor_dialog,
                                "Invalid Regular Expression",
                                "The patterns were not saved:\n\n" + "\n".join(invalid),
                            )
                            return
                        ai_artifact_patterns_holder[0] = patterns
                        ai_artifact_regex_holder[0] = regex_checkbox.isChecked()
                        qa_settings['ai_artifact_patterns'] = list(patterns)
                        qa_settings['ai_artifact_patterns_are_regex'] = (
                            regex_checkbox.isChecked()
                        )
                        scanner_settings = self.config.setdefault(
                            'qa_scanner_settings', {}
                        )
                        scanner_settings['ai_artifact_patterns'] = list(patterns)
                        scanner_settings['ai_artifact_patterns_are_regex'] = (
                            regex_checkbox.isChecked()
                        )
                        noun = "advanced pattern" if regex_checkbox.isChecked() else "phrase"
                        status_label.setText(f"✅ Saved {len(patterns)} {noun}(s)")
                        try:
                            self.save_config(show_message=False)
                        except Exception as exc:
                            status_label.setText(f"❌ Could not save configuration: {exc}")

                    def restore_defaults():
                        confirm_box = QMessageBox(editor_dialog)
                        confirm_box.setIcon(QMessageBox.Question)
                        confirm_box.setWindowTitle("Restore Default Phrases?")
                        confirm_box.setText(
                            "Replace all phrases currently shown with the default list?"
                        )
                        confirm_box.setInformativeText(
                            "Your saved phrases will not change until you click Save Phrases."
                        )
                        confirm_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
                        confirm_box.setDefaultButton(QMessageBox.No)
                        result = confirm_box.exec()
                        if result != QMessageBox.Yes:
                            return
                        pattern_editor.setPlainText(
                            "\n".join(DEFAULT_AI_ARTIFACT_PATTERNS)
                        )
                        regex_checkbox.setChecked(False)
                        status_label.setText(
                            "Defaults loaded. Click Save Phrases to keep them."
                        )

                    restore_button.clicked.connect(restore_defaults)
                    save_button.clicked.connect(save_patterns)
                    close_button.clicked.connect(editor_dialog.close)

                    def persist_geometry(_result):
                        try:
                            geometry_hex = bytes(
                                editor_dialog.saveGeometry().toHex()
                            ).decode('ascii')
                            self.config[
                                'qa_ai_artifact_patterns_dialog_geometry'
                            ] = geometry_hex
                            self.save_config(show_message=False)
                        except Exception:
                            pass

                    editor_dialog.finished.connect(persist_geometry)
                    editor_dialog._pattern_editor = pattern_editor
                    editor_dialog._regex_checkbox = regex_checkbox
                    editor_dialog._status_label = status_label
                    self._qa_ai_artifact_patterns_dialog = editor_dialog

                editor_dialog._pattern_editor.setPlainText(
                    "\n".join(ai_artifact_patterns_holder[0])
                )
                editor_dialog._regex_checkbox.setChecked(ai_artifact_regex_holder[0])
                editor_dialog._status_label.setText("")
                geometry_hex = self.config.get(
                    'qa_ai_artifact_patterns_dialog_geometry', ''
                )
                if geometry_hex and not getattr(
                    editor_dialog, '_geometry_restored', False
                ):
                    try:
                        from PySide6.QtCore import QByteArray
                        editor_dialog.restoreGeometry(
                            QByteArray.fromHex(geometry_hex.encode('ascii'))
                        )
                    except Exception:
                        pass
                    editor_dialog._geometry_restored = True
                editor_dialog.show()
                editor_dialog.raise_()
                editor_dialog.activateWindow()

            edit_ai_artifact_button.clicked.connect(show_ai_artifact_patterns)

            ai_thinking_preamble_row = QWidget()
            ai_thinking_preamble_layout = QHBoxLayout(ai_thinking_preamble_row)
            ai_thinking_preamble_layout.setContentsMargins(40, 0, 0, 0)

            check_ai_thinking_preamble_checkbox = self._create_styled_checkbox(
                "Detect AI thinking preambles (may produce false positives)"
            )
            check_ai_thinking_preamble_checkbox.setChecked(
                qa_settings.get('check_ai_thinking_preamble', False)
            )
            check_ai_thinking_preamble_checkbox.setToolTip(
                "Optionally flags phrases such as 'I need to verify' near the start of a file. "
                "Disabled by default because similar phrases can occur in normal prose."
            )
            ai_thinking_preamble_layout.addWidget(check_ai_thinking_preamble_checkbox)
            edit_ai_thinking_preamble_button = QPushButton("Edit phrases…")
            edit_ai_thinking_preamble_button.setToolTip("View and edit phrases that should be flagged")
            ai_thinking_preamble_layout.addWidget(edit_ai_thinking_preamble_button)
            ai_thinking_preamble_layout.addStretch()
            detection_layout.addWidget(ai_thinking_preamble_row)

            ai_thinking_preamble_patterns_holder = [list(
                qa_settings.get(
                    'ai_thinking_preamble_patterns',
                    DEFAULT_AI_THINKING_PREAMBLE_PATTERNS,
                )
            )]
            ai_thinking_preamble_regex_holder = [bool(
                qa_settings.get('ai_thinking_preamble_patterns_are_regex', False)
            )]
            ai_thinking_preamble_sample_size_holder = [int(
                qa_settings.get('ai_thinking_preamble_sample_size', 500)
            )]

            def show_ai_thinking_preamble_patterns():
                editor_dialog = getattr(self, '_qa_ai_preamble_patterns_dialog', None)
                if editor_dialog is None:
                    editor_dialog = QDialog(self)
                    editor_dialog.setWindowTitle("AI Thinking Preamble Phrases")
                    editor_dialog.setModal(False)
                    editor_dialog.setWindowModality(Qt.NonModal)
                    editor_dialog.setMinimumSize(620, 380)
                    editor_layout = QVBoxLayout(editor_dialog)
                    help_label = QLabel(
                        "Enter one phrase per line. If any phrase appears near the start of a file, "
                        "the scanner will flag it. Capitalization does not matter."
                    )
                    help_label.setWordWrap(True)
                    editor_layout.addWidget(help_label)
                    sample_size_row = QHBoxLayout()
                    sample_size_label = QLabel("Check the first")
                    sample_size_spinbox = QSpinBox()
                    sample_size_spinbox.setRange(1, 1_000_000)
                    sample_size_spinbox.setSingleStep(250)
                    sample_size_spinbox.setValue(500)
                    sample_size_spinbox.setMinimumWidth(110)
                    sample_size_spinbox.setToolTip(
                        "Only this many characters from the beginning of each file are checked."
                    )
                    disable_wheel_event(sample_size_spinbox)
                    sample_size_unit_label = QLabel("characters")
                    sample_size_row.addWidget(sample_size_label)
                    sample_size_row.addWidget(sample_size_spinbox)
                    sample_size_row.addWidget(sample_size_unit_label)
                    sample_size_row.addStretch()
                    editor_layout.addLayout(sample_size_row)
                    pattern_editor = QTextEdit()
                    pattern_editor.setAcceptRichText(False)
                    pattern_editor.setPlaceholderText(
                        "Example:\nI need to verify\nLet me translate"
                    )
                    editor_layout.addWidget(pattern_editor)
                    regex_checkbox = self._create_styled_checkbox(
                        "Advanced: treat each line as a regular expression"
                    )
                    regex_checkbox.setToolTip(
                        "Enable only if you are familiar with Python regular expressions."
                    )
                    editor_layout.addWidget(regex_checkbox)
                    regex_example_label = QLabel(
                        "Example:  I need to (verify|check)\n"
                        "Matches either ‘I need to verify’ or ‘I need to check’."
                    )
                    regex_example_label.setWordWrap(True)
                    regex_example_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    regex_example_label.setStyleSheet(
                        "color: #b8b8b8; padding: 6px 10px; "
                        "background-color: #252525; border-radius: 4px;"
                    )
                    regex_example_label.setVisible(False)
                    editor_layout.addWidget(regex_example_label)

                    def toggle_regex_help(enabled):
                        regex_example_label.setVisible(enabled)
                        if enabled:
                            pattern_editor.setPlaceholderText(
                                "One Python regular expression per line\n"
                                "Example: I need to (verify|check)"
                            )
                        else:
                            pattern_editor.setPlaceholderText(
                                "Example:\nI need to verify\nLet me translate"
                            )

                    regex_checkbox.toggled.connect(toggle_regex_help)
                    status_label = QLabel("")
                    editor_layout.addWidget(status_label)
                    button_row = QHBoxLayout()
                    restore_button = QPushButton("Restore Defaults")
                    save_button = QPushButton("Save Patterns")
                    close_button = QPushButton("Close")
                    button_row.addWidget(restore_button)
                    button_row.addStretch()
                    button_row.addWidget(save_button)
                    button_row.addWidget(close_button)
                    editor_layout.addLayout(button_row)

                    def save_patterns():
                        patterns = [
                            line.strip() for line in pattern_editor.toPlainText().splitlines()
                            if line.strip()
                        ]
                        invalid = []
                        if regex_checkbox.isChecked():
                            for line_number, pattern in enumerate(patterns, 1):
                                try:
                                    re.compile(pattern, re.IGNORECASE)
                                except re.error as exc:
                                    invalid.append(f"Line {line_number}: {exc}")
                        if invalid:
                            status_label.setText("❌ " + invalid[0])
                            QMessageBox.warning(
                                editor_dialog,
                                "Invalid Regular Expression",
                                "The patterns were not saved:\n\n" + "\n".join(invalid),
                            )
                            return
                        ai_thinking_preamble_patterns_holder[0] = patterns
                        ai_thinking_preamble_regex_holder[0] = regex_checkbox.isChecked()
                        ai_thinking_preamble_sample_size_holder[0] = sample_size_spinbox.value()
                        qa_settings['ai_thinking_preamble_patterns'] = list(patterns)
                        qa_settings['ai_thinking_preamble_patterns_are_regex'] = regex_checkbox.isChecked()
                        qa_settings['ai_thinking_preamble_sample_size'] = sample_size_spinbox.value()
                        self.config.setdefault('qa_scanner_settings', {})[
                            'ai_thinking_preamble_patterns'
                        ] = list(patterns)
                        self.config['qa_scanner_settings'][
                            'ai_thinking_preamble_patterns_are_regex'
                        ] = regex_checkbox.isChecked()
                        self.config['qa_scanner_settings'][
                            'ai_thinking_preamble_sample_size'
                        ] = sample_size_spinbox.value()
                        noun = "advanced pattern" if regex_checkbox.isChecked() else "phrase"
                        status_label.setText(f"✅ Saved {len(patterns)} {noun}(s)")
                        try:
                            self.save_config(show_message=False)
                        except Exception as exc:
                            status_label.setText(f"❌ Could not save configuration: {exc}")

                    def restore_defaults():
                        confirm_box = QMessageBox(editor_dialog)
                        confirm_box.setIcon(QMessageBox.Question)
                        confirm_box.setWindowTitle("Restore Default Phrases?")
                        confirm_box.setText(
                            "Replace all phrases currently shown with the default list?"
                        )
                        confirm_box.setInformativeText(
                            "Your saved phrases will not change until you click Save Phrases."
                        )
                        confirm_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
                        confirm_box.setDefaultButton(QMessageBox.No)
                        button_box = confirm_box.findChild(QDialogButtonBox)
                        if button_box is not None:
                            button_box.setCenterButtons(True)
                            if button_box.layout() is not None:
                                button_box.layout().setSpacing(24)
                        for standard_button in (QMessageBox.Yes, QMessageBox.No):
                            button = confirm_box.button(standard_button)
                            if button is not None:
                                button.setMinimumWidth(110)
                        result = confirm_box.exec()
                        if result != QMessageBox.Yes:
                            return
                        pattern_editor.setPlainText("\n".join(DEFAULT_AI_THINKING_PREAMBLE_PATTERNS))
                        regex_checkbox.setChecked(False)
                        sample_size_spinbox.setValue(500)
                        status_label.setText("Defaults loaded. Click Save Phrases to keep them.")
                    restore_button.clicked.connect(restore_defaults)
                    save_button.setText("Save Phrases")
                    save_button.clicked.connect(save_patterns)
                    close_button.clicked.connect(editor_dialog.close)
                    def persist_geometry(_result):
                        try:
                            geometry_hex = bytes(editor_dialog.saveGeometry().toHex()).decode('ascii')
                            self.config['qa_ai_preamble_patterns_dialog_geometry'] = geometry_hex
                            self.save_config(show_message=False)
                        except Exception:
                            pass
                    editor_dialog.finished.connect(persist_geometry)
                    editor_dialog._pattern_editor = pattern_editor
                    editor_dialog._regex_checkbox = regex_checkbox
                    editor_dialog._sample_size_spinbox = sample_size_spinbox
                    editor_dialog._status_label = status_label
                    self._qa_ai_preamble_patterns_dialog = editor_dialog

                editor_dialog._pattern_editor.setPlainText(
                    "\n".join(ai_thinking_preamble_patterns_holder[0])
                )
                editor_dialog._regex_checkbox.setChecked(ai_thinking_preamble_regex_holder[0])
                editor_dialog._sample_size_spinbox.setValue(
                    ai_thinking_preamble_sample_size_holder[0]
                )
                editor_dialog._status_label.setText("")
                geometry_hex = self.config.get('qa_ai_preamble_patterns_dialog_geometry', '')
                if geometry_hex and not getattr(editor_dialog, '_geometry_restored', False):
                    try:
                        from PySide6.QtCore import QByteArray
                        editor_dialog.restoreGeometry(QByteArray.fromHex(geometry_hex.encode('ascii')))
                    except Exception:
                        pass
                    editor_dialog._geometry_restored = True
                editor_dialog.show()
                editor_dialog.raise_()
                editor_dialog.activateWindow()

            edit_ai_thinking_preamble_button.clicked.connect(show_ai_thinking_preamble_patterns)

            def toggle_ai_thinking_preamble(enabled):
                check_ai_thinking_preamble_checkbox.setEnabled(enabled)

            check_ai_artifacts_checkbox.toggled.connect(toggle_ai_thinking_preamble)
            toggle_ai_thinking_preamble(check_ai_artifacts_checkbox.isChecked())

            check_punctuation_checkbox = self._create_styled_checkbox("Check ?! punctuation mismatches (compares with source file)")
            check_punctuation_checkbox.setChecked(qa_settings.get('check_punctuation_mismatch', False))
            detection_layout.addWidget(check_punctuation_checkbox)

            # Punctuation loss threshold setting (indented under the checkbox)
            punct_threshold_widget = QWidget()
            punct_threshold_layout = QHBoxLayout(punct_threshold_widget)
            punct_threshold_layout.setContentsMargins(20, 0, 0, 10)

            punct_threshold_label = QLabel("Flag if lost >")
            punct_threshold_label.setFont(QFont('Arial', 10))
            punct_threshold_layout.addWidget(punct_threshold_label)

            punct_threshold_spinbox = QSpinBox()
            punct_threshold_spinbox.setMinimum(0)
            punct_threshold_spinbox.setMaximum(100)
            punct_threshold_spinbox.setValue(qa_settings.get('punctuation_loss_threshold', 49))
            punct_threshold_spinbox.setSuffix("%")
            punct_threshold_spinbox.setMinimumWidth(80)
            disable_wheel_event(punct_threshold_spinbox)
            punct_threshold_layout.addWidget(punct_threshold_spinbox)

            punct_threshold_hint = QLabel("(0 = flag all, 49 = flag if half lost, 100 = only flag if all lost)")
            punct_threshold_hint.setFont(QFont('Arial', 9))
            punct_threshold_hint.setStyleSheet("color: gray;")
            punct_threshold_layout.addWidget(punct_threshold_hint)
            punct_threshold_layout.addStretch()
            detection_layout.addWidget(punct_threshold_widget)

            # Enable/disable punctuation threshold controls based on checkbox
            def toggle_punctuation_threshold(checked):
                punct_threshold_label.setEnabled(checked)
                punct_threshold_spinbox.setEnabled(checked)
                punct_threshold_hint.setEnabled(checked)
                if checked:
                    punct_threshold_label.setStyleSheet("color: white;")
                    punct_threshold_spinbox.setStyleSheet("color: white;")
                    punct_threshold_hint.setStyleSheet("color: gray;")
                else:
                    punct_threshold_label.setStyleSheet("color: #606060;")
                    punct_threshold_spinbox.setStyleSheet("color: #909090;")
                    punct_threshold_hint.setStyleSheet("color: #404040;")

            check_punctuation_checkbox.toggled.connect(toggle_punctuation_threshold)
            toggle_punctuation_threshold(check_punctuation_checkbox.isChecked())  # Set initial state

            # Excess punctuation checkbox (indented under the punctuation checker)
            excess_punct_widget = QWidget()
            excess_punct_layout = QHBoxLayout(excess_punct_widget)
            excess_punct_layout.setContentsMargins(20, 0, 0, 0)

            excess_punct_checkbox = self._create_styled_checkbox("Flag excess punctuation (more ? or ! than source)")
            excess_punct_checkbox.setChecked(qa_settings.get('flag_excess_punctuation', False))
            excess_punct_layout.addWidget(excess_punct_checkbox)
            excess_punct_layout.addStretch()
            detection_layout.addWidget(excess_punct_widget)

            # Excess punctuation threshold setting (indented under the excess checkbox)
            excess_threshold_widget = QWidget()
            excess_threshold_layout = QHBoxLayout(excess_threshold_widget)
            excess_threshold_layout.setContentsMargins(40, 0, 0, 10)

            excess_threshold_label = QLabel("Flag if excess >")
            excess_threshold_label.setFont(QFont('Arial', 10))
            excess_threshold_layout.addWidget(excess_threshold_label)

            excess_threshold_spinbox = QSpinBox()
            excess_threshold_spinbox.setMinimum(0)
            excess_threshold_spinbox.setMaximum(500)
            excess_threshold_spinbox.setValue(qa_settings.get('excess_punctuation_threshold', 49))
            excess_threshold_spinbox.setSuffix("%")
            excess_threshold_spinbox.setMinimumWidth(80)
            disable_wheel_event(excess_threshold_spinbox)
            excess_threshold_layout.addWidget(excess_threshold_spinbox)

            excess_threshold_hint = QLabel("(0 = flag all excess, 49 = flag if half excess, 100 = only flag if doubled)")
            excess_threshold_hint.setFont(QFont('Arial', 9))
            excess_threshold_hint.setStyleSheet("color: gray;")
            excess_threshold_layout.addWidget(excess_threshold_hint)
            excess_threshold_layout.addStretch()
            detection_layout.addWidget(excess_threshold_widget)

            # Enable/disable excess punctuation controls based on main and excess checkboxes
            def toggle_excess_punct(main_checked):
                excess_enabled = main_checked
                excess_punct_checkbox.setEnabled(excess_enabled)
                # Threshold only enabled if both main and excess checkboxes are checked
                threshold_enabled = main_checked and excess_punct_checkbox.isChecked()
                excess_threshold_label.setEnabled(threshold_enabled)
                excess_threshold_spinbox.setEnabled(threshold_enabled)
                excess_threshold_hint.setEnabled(threshold_enabled)
                if excess_enabled:
                    excess_punct_checkbox.setStyleSheet("color: white;")
                else:
                    excess_punct_checkbox.setStyleSheet("color: #606060;")
                if threshold_enabled:
                    excess_threshold_label.setStyleSheet("color: white;")
                    excess_threshold_spinbox.setStyleSheet("color: white;")
                    excess_threshold_hint.setStyleSheet("color: gray;")
                else:
                    excess_threshold_label.setStyleSheet("color: #606060;")
                    excess_threshold_spinbox.setStyleSheet("color: #909090;")
                    excess_threshold_hint.setStyleSheet("color: #404040;")

            def toggle_excess_threshold(excess_checked):
                # Re-evaluate based on current state
                toggle_excess_punct(check_punctuation_checkbox.isChecked())

            check_punctuation_checkbox.toggled.connect(toggle_excess_punct)
            excess_punct_checkbox.toggled.connect(toggle_excess_threshold)
            toggle_excess_punct(check_punctuation_checkbox.isChecked())  # Set initial state

            check_quotation_checkbox = self._create_styled_checkbox(
                "Check quotation mark mismatches (compares with source file)"
            )
            check_quotation_checkbox.setChecked(qa_settings.get('check_quotation_mismatch', False))
            check_quotation_checkbox.setToolTip(_wrapped_tooltip_html(
                "Compares quotation marks across all visible source and translated text; HTML "
                "attributes and non-visible tags are ignored. Plain non-EPUB text is also supported. "
                "Supports straight, curly, CJK, and HTML-encoded marks. Paragraphs missing a closing "
                "straight, curly, angle, or CJK quotation mark are also flagged."
            ))
            detection_layout.addWidget(check_quotation_checkbox)

            ignore_excess_quotation_widget = QWidget()
            ignore_excess_quotation_layout = QHBoxLayout(ignore_excess_quotation_widget)
            ignore_excess_quotation_layout.setContentsMargins(20, 0, 0, 5)
            ignore_excess_quotation_checkbox = self._create_styled_checkbox(
                "Ignore excess quotation marks (only flag missing marks)"
            )
            ignore_excess_quotation_checkbox.setChecked(
                qa_settings.get('ignore_excess_quotation_marks', False)
            )
            ignore_excess_quotation_checkbox.setToolTip(_wrapped_tooltip_html(
                "Only reports quotation-count differences when the translated output contains "
                "fewer quotation marks than the source. Extra quotation marks are ignored; "
                "incomplete paragraph endings can still be reported."
            ))
            ignore_excess_quotation_layout.addWidget(ignore_excess_quotation_checkbox)
            ignore_excess_quotation_layout.addStretch()
            detection_layout.addWidget(ignore_excess_quotation_widget)

            only_check_incomplete_quotations_widget = QWidget()
            only_check_incomplete_quotations_layout = QHBoxLayout(
                only_check_incomplete_quotations_widget
            )
            only_check_incomplete_quotations_layout.setContentsMargins(20, 0, 0, 5)
            only_check_incomplete_quotations_checkbox = self._create_styled_checkbox(
                "Only check for incomplete quotations"
            )
            only_check_incomplete_quotations_checkbox.setChecked(
                qa_settings.get('only_check_incomplete_quotations', False)
            )
            only_check_incomplete_quotations_checkbox.setToolTip(_wrapped_tooltip_html(
                "Only flags paragraphs with an unmatched ending quotation and skips the "
                "source/output quotation-count comparison."
            ))
            only_check_incomplete_quotations_layout.addWidget(
                only_check_incomplete_quotations_checkbox
            )
            only_check_incomplete_quotations_layout.addStretch()
            detection_layout.addWidget(only_check_incomplete_quotations_widget)

            ignore_consecutive_quotations_widget = QWidget()
            ignore_consecutive_quotations_layout = QHBoxLayout(
                ignore_consecutive_quotations_widget
            )
            ignore_consecutive_quotations_layout.setContentsMargins(20, 0, 0, 5)
            ignore_consecutive_quotations_checkbox = self._create_styled_checkbox(
                "Multi-dialogue mode (ignore adjacent missing endings)"
            )
            ignore_consecutive_quotations_checkbox.setChecked(
                qa_settings.get('ignore_consecutive_missing_quotations', False)
            )
            ignore_consecutive_quotations_checkbox.setToolTip(_wrapped_tooltip_html(
                "Suppresses missing-ending warnings when they occur in two or more consecutive "
                "paragraphs (pN, pN+1, ...). Isolated missing endings and the source/output "
                "quotation-count comparison are still checked."
            ))
            ignore_consecutive_quotations_layout.addWidget(
                ignore_consecutive_quotations_checkbox
            )
            ignore_consecutive_quotations_layout.addStretch()
            detection_layout.addWidget(ignore_consecutive_quotations_widget)

            skip_stylistic_single_quotes_widget = QWidget()
            skip_stylistic_single_quotes_layout = QHBoxLayout(skip_stylistic_single_quotes_widget)
            skip_stylistic_single_quotes_layout.setContentsMargins(20, 0, 0, 5)
            skip_stylistic_single_quotes_checkbox = self._create_styled_checkbox(
                "Skip stylistic quotes and possessive apostrophes"
            )
            skip_stylistic_single_quotes_checkbox.setChecked(
                qa_settings.get('skip_stylistic_single_quotes', False)
            )
            skip_stylistic_single_quotes_checkbox.setToolTip(_wrapped_tooltip_html(
                "Excludes balanced straight pairs such as 'Naught' and \"honey\", plus trailing "
                "possessive apostrophes such as Girls', protagonists', and ladies’, from both totals. "
                "Unmatched straight double quotes are still checked separately."
            ))
            skip_stylistic_single_quotes_layout.addWidget(skip_stylistic_single_quotes_checkbox)
            skip_stylistic_single_quotes_layout.addStretch()
            detection_layout.addWidget(skip_stylistic_single_quotes_widget)

            include_square_brackets_widget = QWidget()
            include_square_brackets_layout = QHBoxLayout(include_square_brackets_widget)
            include_square_brackets_layout.setContentsMargins(20, 0, 0, 5)
            include_square_brackets_checkbox = self._create_styled_checkbox(
                "Treat square brackets [ ] as quotation marks"
            )
            include_square_brackets_checkbox.setChecked(
                qa_settings.get('include_square_brackets_as_quotations', False)
            )
            include_square_brackets_checkbox.setToolTip(_wrapped_tooltip_html(
                "Includes [ and ] in source/output quotation totals and flags an unmatched "
                "[ as an incomplete quotation."
            ))
            include_square_brackets_layout.addWidget(include_square_brackets_checkbox)
            include_square_brackets_layout.addStretch()
            detection_layout.addWidget(include_square_brackets_widget)

            def toggle_quotation_suboptions(_enabled=None):
                enabled = check_quotation_checkbox.isChecked()
                count_comparison_enabled = (
                    enabled and not only_check_incomplete_quotations_checkbox.isChecked()
                )
                only_check_incomplete_quotations_checkbox.setEnabled(enabled)
                ignore_consecutive_quotations_checkbox.setEnabled(enabled)
                ignore_excess_quotation_checkbox.setEnabled(count_comparison_enabled)
                skip_stylistic_single_quotes_checkbox.setEnabled(count_comparison_enabled)
                include_square_brackets_checkbox.setEnabled(enabled)

            check_quotation_checkbox.toggled.connect(toggle_quotation_suboptions)
            only_check_incomplete_quotations_checkbox.toggled.connect(
                toggle_quotation_suboptions
            )
            toggle_quotation_suboptions()

            check_glossary_checkbox = self._create_styled_checkbox("Check for glossary leakage (raw glossary entries in translation)")
            check_glossary_checkbox.setChecked(qa_settings.get('check_glossary_leakage', True))
            detection_layout.addWidget(check_glossary_checkbox)

            # the label says whether NER does the check (owner 2026-10-27: ✓ when its model is installed); it
            # follows "Use Named Entity Recognition model (NER)" below as that changes (owner 2026-10-28)
            import glossary_name_check as name_check
            ner_labels = name_check.NER_TOGGLE_LABELS  # mobile's QA Scanner Settings tile shows the same text
            check_glossary_names_checkbox = self._create_styled_checkbox(ner_labels["installed"])
            check_glossary_names_checkbox.setChecked(qa_settings.get('check_glossary_names', False))
            check_glossary_names_checkbox.setToolTip(
                "Flags chapters where a glossary name from the source chapter was translated with a\n"
                "different spelling (e.g. 'Walter Argent' for glossary 'Valter Argent').\n"
                "Names are found with a named-entity recognition model (NER, 104 MB, downloaded on\n"
                "first use); \"Use Named Entity Recognition model (NER)\" below turns it off for a\n"
                "capitalization heuristic (builds without ONNX Runtime always use the heuristic).\n"
                "The settings below are the same as the name check's in Other Settings (a change in\n"
                "either shows in both). Flagged chapters count as QA failures like other issues.")
            check_glossary_names_row = QWidget()
            check_glossary_names_layout = QHBoxLayout(check_glossary_names_row)
            check_glossary_names_layout.setContentsMargins(0, 0, 0, 0)
            check_glossary_names_layout.addWidget(check_glossary_names_checkbox)
            ner_installed_icon = QLabel("✓")
            ner_installed_icon.setStyleSheet("color: #4caf50; font-weight: bold; font-size: 12pt;")
            ner_installed_icon.setToolTip("The named-entity model (NER) is installed")
            check_glossary_names_layout.addWidget(ner_installed_icon)
            check_glossary_names_layout.addStretch()
            detection_layout.addWidget(check_glossary_names_row)

            def _refresh_ner_label(_checked=None):
                state = name_check.ner_status(bool(getattr(self, 'glossary_name_check_use_ner_var',
                                                           self.config.get('glossary_name_check_use_ner', True))))
                check_glossary_names_checkbox.setText(ner_labels[state])
                ner_installed_icon.setVisible(state == "installed")
            _refresh_ner_label()

            # Other Settings' name check settings, one setting each (a change in either dialog shows in both):
            # entry types, Auto-fix strength, Chapters checked at once, Names keep their numbers, plural / tense
            # exclusion (and the types they skip) and Use NER
            from other_settings import (glossary_entry_types_row, glossary_name_autofix_row,
                                        glossary_name_inflection_types_row, glossary_name_ner_row,
                                        glossary_name_numbers_row, glossary_name_plural_row, glossary_name_tense_row,
                                        glossary_name_workers_row)
            for glossary_names_setting_row in (glossary_entry_types_row(self, lambda: dialog),
                                               glossary_name_autofix_row(self), glossary_name_workers_row(self),
                                               glossary_name_numbers_row(self), glossary_name_plural_row(self),
                                               glossary_name_tense_row(self),
                                               glossary_name_inflection_types_row(self, lambda: dialog),
                                               glossary_name_ner_row(self, on_change=_refresh_ner_label)):
                detection_layout.addWidget(glossary_names_setting_row)
                glossary_names_setting_row.setVisible(check_glossary_names_checkbox.isChecked())
                check_glossary_names_checkbox.toggled.connect(glossary_names_setting_row.setVisible)

            glossary_names_fix_row = QWidget()
            glossary_names_fix_layout = QHBoxLayout(glossary_names_fix_row)
            glossary_names_fix_layout.setContentsMargins(20, 0, 0, 5)
            glossary_names_fix_btn = QPushButton("Check glossary names in existing output…")
            glossary_names_fix_btn.setStyleSheet(
                "background-color: #3a5f8a; color: white; padding: 4px 8px; border-radius: 3px;")
            glossary_names_fix_btn.setToolTip(
                "Scan the output folder of every selected input file (Auto-search output; else pick one),\n"
                "including chapter titles, the TOC and the book metadata, review every name that differs\n"
                "from the glossary and replace the ones you keep checked. Changed files are backed up first.")
            glossary_names_fix_btn.clicked.connect(
                lambda: self.open_glossary_name_fix_dialog(dialog))
            glossary_names_fix_layout.addWidget(glossary_names_fix_btn)
            glossary_names_fix_layout.addStretch()
            detection_layout.addWidget(glossary_names_fix_row)
            glossary_names_fix_row.setVisible(check_glossary_names_checkbox.isChecked())
            check_glossary_names_checkbox.toggled.connect(glossary_names_fix_row.setVisible)

            check_potential_truncation_checkbox = self._create_styled_checkbox("Check for potential truncation (last sentence missing ending punctuation)")
            check_potential_truncation_checkbox.setChecked(qa_settings.get('check_potential_truncation', False))
            detection_layout.addWidget(check_potential_truncation_checkbox)

            check_link_targets_checkbox = self._create_styled_checkbox(
                "Check link targets (links lost or changed from the source)"
            )
            check_link_targets_checkbox.setChecked(qa_settings.get('check_link_targets', False))
            check_link_targets_checkbox.setToolTip(
                _wrapped_tooltip_html(
                    "Flags a chapter whose links differ from its source chapter: a link that is "
                    "missing, or one whose address changed or was added. Needs \"Check source "
                    "resources\" on. Off by default: models often move a picture out of its link "
                    "or turn an address shown as text into a link."
                )
            )
            detection_layout.addWidget(check_link_targets_checkbox)

            check_missing_beautifulsoup_tags_checkbox = self._create_styled_checkbox(
                "Use SDLXLIFF subfolder for source -> output h1/p tag checks"
            )
            check_missing_beautifulsoup_tags_checkbox.setChecked(
                qa_settings.get('check_missing_beautifulsoup_tags', True)
            )
            check_missing_beautifulsoup_tags_checkbox.setToolTip(
                "Compares source and output p and h1-h6 tag counts from matching SDLXLIFF sidecars. "
                "Flags files outside the configured missing-tag retention or surplus-tag tolerance."
            )
            detection_layout.addWidget(check_missing_beautifulsoup_tags_checkbox)

            sdlxliff_tag_retention_widget = QWidget()
            sdlxliff_tag_retention_layout = QHBoxLayout(sdlxliff_tag_retention_widget)
            sdlxliff_tag_retention_layout.setContentsMargins(20, 5, 0, 5)

            sdlxliff_tag_retention_label = QLabel("Minimum source tags retained:")
            sdlxliff_tag_retention_label.setFont(QFont('Arial', 10))
            sdlxliff_tag_retention_layout.addWidget(sdlxliff_tag_retention_label)

            try:
                current_tag_retention = int(round(float(
                    qa_settings.get('sdlxliff_tag_retention_threshold', 0.9)
                ) * 100))
            except (TypeError, ValueError):
                current_tag_retention = 90

            sdlxliff_tag_retention_spinbox = QSpinBox()
            sdlxliff_tag_retention_spinbox.setMinimum(0)
            sdlxliff_tag_retention_spinbox.setMaximum(100)
            sdlxliff_tag_retention_spinbox.setValue(current_tag_retention)
            sdlxliff_tag_retention_spinbox.setSuffix("%")
            sdlxliff_tag_retention_spinbox.setMinimumWidth(90)
            sdlxliff_tag_retention_spinbox.setToolTip(
                "100% preserves the previous strict behavior. 90% allows up to 10% of source "
                "p and h1-h6 tags to be missing."
            )
            disable_wheel_event(sdlxliff_tag_retention_spinbox)
            sdlxliff_tag_retention_layout.addWidget(sdlxliff_tag_retention_spinbox)

            sdlxliff_tag_retention_hint = QLabel("(100% = strict)")
            sdlxliff_tag_retention_hint.setFont(QFont('Arial', 9))
            sdlxliff_tag_retention_hint.setStyleSheet("color: gray;")
            sdlxliff_tag_retention_layout.addWidget(sdlxliff_tag_retention_hint)
            sdlxliff_tag_retention_layout.addStretch()
            detection_layout.addWidget(sdlxliff_tag_retention_widget)

            sdlxliff_tag_surplus_widget = QWidget()
            sdlxliff_tag_surplus_layout = QHBoxLayout(sdlxliff_tag_surplus_widget)
            sdlxliff_tag_surplus_layout.setContentsMargins(20, 0, 0, 5)

            sdlxliff_tag_surplus_label = QLabel("Maximum surplus tags allowed:")
            sdlxliff_tag_surplus_label.setFont(QFont('Arial', 10))
            sdlxliff_tag_surplus_layout.addWidget(sdlxliff_tag_surplus_label)

            try:
                current_tag_surplus_tolerance = int(round(float(
                    qa_settings.get('sdlxliff_tag_surplus_tolerance', 0.05)
                ) * 100))
            except (TypeError, ValueError):
                current_tag_surplus_tolerance = 5

            sdlxliff_tag_surplus_spinbox = QSpinBox()
            sdlxliff_tag_surplus_spinbox.setMinimum(0)
            sdlxliff_tag_surplus_spinbox.setMaximum(100)
            sdlxliff_tag_surplus_spinbox.setValue(current_tag_surplus_tolerance)
            sdlxliff_tag_surplus_spinbox.setSuffix("%")
            sdlxliff_tag_surplus_spinbox.setMinimumWidth(90)
            sdlxliff_tag_surplus_spinbox.setToolTip(
                "Allows this percentage of extra output p and h1-h6 tags relative to the source. "
                "5% allows up to 5 extra tags per 100 source tags."
            )
            disable_wheel_event(sdlxliff_tag_surplus_spinbox)
            sdlxliff_tag_surplus_layout.addWidget(sdlxliff_tag_surplus_spinbox)

            sdlxliff_tag_surplus_hint = QLabel("(0% = strict)")
            sdlxliff_tag_surplus_hint.setFont(QFont('Arial', 9))
            sdlxliff_tag_surplus_hint.setStyleSheet("color: gray;")
            sdlxliff_tag_surplus_layout.addWidget(sdlxliff_tag_surplus_hint)
            sdlxliff_tag_surplus_layout.addStretch()
            detection_layout.addWidget(sdlxliff_tag_surplus_widget)

            sdlxliff_min_source_paragraph_widget = QWidget()
            sdlxliff_min_source_paragraph_layout = QHBoxLayout(
                sdlxliff_min_source_paragraph_widget
            )
            sdlxliff_min_source_paragraph_layout.setContentsMargins(20, 0, 0, 5)

            sdlxliff_min_source_paragraph_label = QLabel(
                "Minimum source paragraph/list-item tags:"
            )
            sdlxliff_min_source_paragraph_label.setFont(QFont('Arial', 10))
            aligned_label_width = max(
                sdlxliff_tag_retention_label.sizeHint().width(),
                sdlxliff_tag_surplus_label.sizeHint().width(),
                sdlxliff_min_source_paragraph_label.sizeHint().width(),
            )
            for aligned_label in (
                sdlxliff_tag_retention_label,
                sdlxliff_tag_surplus_label,
                sdlxliff_min_source_paragraph_label,
            ):
                aligned_label.setFixedWidth(aligned_label_width)
            sdlxliff_min_source_paragraph_layout.addWidget(
                sdlxliff_min_source_paragraph_label
            )

            try:
                current_min_source_paragraph_tags = int(
                    qa_settings.get('sdlxliff_min_source_paragraph_tags', 20)
                )
            except (TypeError, ValueError):
                current_min_source_paragraph_tags = 20

            sdlxliff_min_source_paragraph_spinbox = QSpinBox()
            sdlxliff_min_source_paragraph_spinbox.setMinimum(0)
            sdlxliff_min_source_paragraph_spinbox.setMaximum(10000)
            sdlxliff_min_source_paragraph_spinbox.setValue(
                current_min_source_paragraph_tags
            )
            sdlxliff_min_source_paragraph_spinbox.setMinimumWidth(90)
            sdlxliff_min_source_paragraph_spinbox.setToolTip(
                "Skips this SDLXLIFF tag-count check when the source file contains fewer "
                "non-empty <p> and <li> text-unit tags than this value."
            )
            disable_wheel_event(sdlxliff_min_source_paragraph_spinbox)
            sdlxliff_min_source_paragraph_layout.addWidget(
                sdlxliff_min_source_paragraph_spinbox
            )

            sdlxliff_min_source_paragraph_hint = QLabel("(0 = check all)")
            sdlxliff_min_source_paragraph_hint.setFont(QFont('Arial', 9))
            sdlxliff_min_source_paragraph_hint.setStyleSheet("color: gray;")
            sdlxliff_min_source_paragraph_layout.addWidget(
                sdlxliff_min_source_paragraph_hint
            )
            sdlxliff_min_source_paragraph_layout.addStretch()
            detection_layout.addWidget(sdlxliff_min_source_paragraph_widget)

            def toggle_sdlxliff_tag_retention(checked):
                sdlxliff_tag_retention_widget.setEnabled(checked)
                sdlxliff_tag_surplus_widget.setEnabled(checked)
                sdlxliff_min_source_paragraph_widget.setEnabled(checked)
                label_color = "white" if checked else "#707070"
                hint_color = "gray" if checked else "#555555"
                for label in (
                    sdlxliff_tag_retention_label,
                    sdlxliff_tag_surplus_label,
                    sdlxliff_min_source_paragraph_label,
                ):
                    label.setEnabled(checked)
                    label.setStyleSheet(f"color: {label_color};")
                for hint in (
                    sdlxliff_tag_retention_hint,
                    sdlxliff_tag_surplus_hint,
                    sdlxliff_min_source_paragraph_hint,
                ):
                    hint.setEnabled(checked)
                    hint.setStyleSheet(f"color: {hint_color};")

            check_missing_beautifulsoup_tags_checkbox.toggled.connect(
                toggle_sdlxliff_tag_retention
            )
            toggle_sdlxliff_tag_retention(
                check_missing_beautifulsoup_tags_checkbox.isChecked()
            )

            scroll_layout.addSpacing(20)
            yield

            # File Processing Section
            file_group = QGroupBox("File Processing")
            file_group.setFont(QFont('Arial', 12, QFont.Bold))
            file_layout = QVBoxLayout(file_group)
            file_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(file_group)

            # Minimum file length
            min_length_widget = QWidget()
            min_length_layout = QHBoxLayout(min_length_widget)
            min_length_layout.setContentsMargins(0, 0, 0, 10)

            min_length_label = QLabel("Minimum file length (characters):")
            min_length_label.setFont(QFont('Arial', 10))
            min_length_layout.addWidget(min_length_label)

            min_length_spinbox = QSpinBox()
            min_length_spinbox.setMinimum(0)
            min_length_spinbox.setMaximum(10000)
            min_length_spinbox.setValue(qa_settings.get('min_file_length', 0))
            min_length_spinbox.setMinimumWidth(100)
            disable_wheel_event(min_length_spinbox)
            min_length_layout.addWidget(min_length_spinbox)
            min_length_layout.addStretch()
            file_layout.addWidget(min_length_widget)

            # Minimum duplicate word count
            min_dup_words_widget = QWidget()
            min_dup_words_layout = QHBoxLayout(min_dup_words_widget)
            min_dup_words_layout.setContentsMargins(0, 10, 0, 10)

            min_dup_words_label = QLabel("Skip small files from duplicate and character country check if <N words:")
            min_dup_words_label.setFont(QFont('Arial', 10))
            min_dup_words_layout.addWidget(min_dup_words_label)

            min_dup_words_spinbox = QSpinBox()
            min_dup_words_spinbox.setMinimum(0)
            min_dup_words_spinbox.setMaximum(999999)
            min_dup_words_spinbox.setSingleStep(50)
            min_dup_words_spinbox.setValue(qa_settings.get('min_duplicate_word_count', 500))
            min_dup_words_spinbox.setMinimumWidth(100)
            disable_wheel_event(min_dup_words_spinbox)
            min_dup_words_layout.addWidget(min_dup_words_spinbox)

            min_dup_hint = QLabel("(also skips word-count mismatch for small source chunks)")
            min_dup_hint.setFont(QFont('Arial', 9))
            min_dup_hint.setStyleSheet("color: gray;")
            min_dup_words_layout.addWidget(min_dup_hint)
            min_dup_words_layout.addStretch()
            file_layout.addWidget(min_dup_words_widget)

            # Minimum text length for spacing/linebreaks check
            min_spacing_text_widget = QWidget()
            min_spacing_text_layout = QHBoxLayout(min_spacing_text_widget)
            min_spacing_text_layout.setContentsMargins(0, 10, 0, 10)

            min_spacing_text_label = QLabel("Minimum text length for spacing check (characters):")
            min_spacing_text_label.setFont(QFont('Arial', 10))
            min_spacing_text_layout.addWidget(min_spacing_text_label)

            min_spacing_text_spinbox = QSpinBox()
            min_spacing_text_spinbox.setMinimum(0)
            min_spacing_text_spinbox.setMaximum(999999)
            min_spacing_text_spinbox.setSingleStep(10)
            min_spacing_text_spinbox.setValue(qa_settings.get('min_text_length_for_spacing', 100))
            min_spacing_text_spinbox.setMinimumWidth(100)
            disable_wheel_event(min_spacing_text_spinbox)
            min_spacing_text_layout.addWidget(min_spacing_text_spinbox)

            min_spacing_hint = QLabel("(skips files with very little content like cover pages)")
            min_spacing_hint.setFont(QFont('Arial', 9))
            min_spacing_hint.setStyleSheet("color: gray;")
            min_spacing_text_layout.addWidget(min_spacing_hint)
            min_spacing_text_layout.addStretch()
            file_layout.addWidget(min_spacing_text_widget)

            # The one QA setting that changes the translated files.
            auto_repair_image_links_checkbox = self._create_styled_checkbox(
                "Auto Link / Image Tag Repair (changes the chapter files)"
            )
            auto_repair_image_links_checkbox.setChecked(qa_settings.get('auto_repair_image_links', False))
            auto_repair_image_links_checkbox.setToolTip(
                _wrapped_tooltip_html(
                    "Before a chapter is scanned, repairs its image and link tags when the scan "
                    "would flag them: an image link that points at a renamed or re-encoded file "
                    "or at the wrong folder, and a picture that left the link it has in the "
                    "source. When the extracted images came from another build of the source "
                    "EPUB, it is extracted again first. Chapters without such an issue are not "
                    "touched. Needs \"Check source resources\" on; link issues count only with "
                    "\"Check link targets\" on. Off by default: this is the only QA setting that "
                    "rewrites the translated files."
                )
            )
            file_layout.addWidget(auto_repair_image_links_checkbox)

            scroll_layout.addSpacing(15)
            yield

            # Word Count Cross-Reference Section
            wordcount_group = QGroupBox("Word Count Analysis")
            wordcount_group.setFont(QFont('Arial', 12, QFont.Bold))
            wordcount_layout = QVBoxLayout(wordcount_group)
            wordcount_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(wordcount_group)

            check_word_count_checkbox = self._create_styled_checkbox("Cross-reference word counts with original source file")
            check_word_count_checkbox.setChecked(qa_settings.get('check_word_count_ratio', True))
            wordcount_layout.addWidget(check_word_count_checkbox)

            wordcount_desc = QLabel("Compares word counts between original and translated files to detect missing content.\n" +
                                   "For EPUB: accounts for typical expansion ratios when translating from CJK to English.\n" +
                                   "For standalone HTML: matches the translated file by name and compares its visible content.\n" +
                                   "For Text/PDF: compares generated section files with their source chunks.")
            wordcount_desc.setFont(QFont('Arial', 9))
            wordcount_desc.setStyleSheet("color: gray;")
            wordcount_desc.setWordWrap(True)
            wordcount_desc.setMaximumWidth(700)
            wordcount_layout.addWidget(wordcount_desc)

            # Counting mode options
            counting_mode_widget = QWidget()
            counting_mode_layout = QHBoxLayout(counting_mode_widget)
            counting_mode_layout.setContentsMargins(0, 10, 0, 5)

            counting_mode_label = QLabel("Counting mode:")
            counting_mode_label.setFont(QFont('Arial', 10))
            counting_mode_layout.addWidget(counting_mode_label)

            # Get current mode from saved settings (default: exact)
            saved_counting_mode = qa_settings.get('counting_mode', 'exact')

            counting_mode_combo = QComboBox()
            counting_mode_combo.addItem("Character count (sampled) - Fastest", "sampled")
            counting_mode_combo.addItem("Character count (exact) - Default", "exact")
            counting_mode_combo.addItem("Word count (legacy)", "word")
            counting_mode_combo.setMinimumWidth(250)
            counting_mode_combo.wheelEvent = lambda event: event.ignore()

            # Set current selection based on saved settings
            if saved_counting_mode == 'word':
                counting_mode_combo.setCurrentIndex(2)  # Word count
            elif saved_counting_mode == 'sampled':
                counting_mode_combo.setCurrentIndex(0)  # Sampled
            else:
                counting_mode_combo.setCurrentIndex(1)  # Exact (default)

            counting_mode_layout.addWidget(counting_mode_combo)
            counting_mode_layout.addStretch()
            wordcount_layout.addWidget(counting_mode_widget)

            # Word count multiplier sliders (2-column grid)
            multipliers_label = QLabel("Expected translation length multiplier (translated words ÷ source words)")
            multipliers_label.setFont(QFont('Arial', 10, QFont.Bold))
            wordcount_layout.addWidget(multipliers_label)

            multiplier_hint = QLabel("Adjust per-language expansion. 100% = same length as source; 150% = 1.5x longer.")
            multiplier_hint.setFont(QFont('Arial', 9))
            multiplier_hint.setStyleSheet("color: gray;")
            multiplier_hint.setWordWrap(True)
            multiplier_hint.setMaximumWidth(700)
            wordcount_layout.addWidget(multiplier_hint)

            # Auto toggle for using default multipliers
            auto_multipliers_widget = QWidget()
            auto_multipliers_layout = QHBoxLayout(auto_multipliers_widget)
            auto_multipliers_layout.setContentsMargins(0, 10, 0, 10)

            auto_multipliers_checkbox = self._create_styled_checkbox("Auto: Use recommended default multipliers")
            auto_multipliers_checkbox.setChecked(qa_settings.get('use_auto_multipliers', True))  # Enabled by default
            auto_multipliers_layout.addWidget(auto_multipliers_checkbox)

            auto_multipliers_hint = QLabel("(disable to customize per-language ratios)")
            auto_multipliers_hint.setFont(QFont('Arial', 9))
            auto_multipliers_hint.setStyleSheet("color: gray;")
            auto_multipliers_layout.addWidget(auto_multipliers_hint)
            auto_multipliers_layout.addStretch()
            wordcount_layout.addWidget(auto_multipliers_widget)

            multiplier_grid_widget = QWidget()
            multiplier_grid = QGridLayout(multiplier_grid_widget)
            multiplier_grid.setContentsMargins(0, 6, 0, 6)
            multiplier_grid.setHorizontalSpacing(16)
            multiplier_grid.setVerticalSpacing(8)
            wordcount_layout.addWidget(multiplier_grid_widget)

            # Keep slider refs for saving and enabling/disabling
            word_multiplier_sliders = {}
            word_multiplier_labels = []
            # Ordered language list for stable UI
            multiplier_order = [
                'english', 'spanish', 'french', 'german', 'italian', 'portuguese',
                'russian', 'arabic', 'hindi', 'turkish',
                'chinese', 'chinese (simplified)', 'chinese (traditional)',
                'japanese', 'korean', 'hebrew', 'thai', 'other'
            ]

            # Build sliders in 2 columns
            for idx, lang_key in enumerate(multiplier_order):
                row = idx // 2
                col = idx % 2
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 0, 0, 0)

                display_name = lang_key.capitalize() if '(' not in lang_key else lang_key.title()
                lang_label = QLabel(display_name + ":")
                lang_label.setFont(QFont('Arial', 9))
                row_layout.addWidget(lang_label)

                # Slider
                slider = QSlider(Qt.Horizontal)
                slider.setMinimum(10)   # 0.10x
                slider.setMaximum(1000) # 10.0x
                slider.setSingleStep(5)
                slider.setTickInterval(50)
                slider.setMinimumWidth(140)
                slider.wheelEvent = lambda event: event.ignore()
                current_mult = wordcount_defaults.get(lang_key, 1.0)
                slider.setValue(int(current_mult * 100))
                row_layout.addWidget(slider)

                # Editable spinbox (same range, %)
                spin = QSpinBox()
                spin.setMinimum(10)
                spin.setMaximum(1000)
                spin.setSingleStep(1)
                spin.setValue(int(current_mult * 100))
                spin.setSuffix("%")
                spin.setMinimumWidth(70)
                spin.wheelEvent = lambda event: event.ignore()
                row_layout.addWidget(spin)

                # Keep in sync both ways
                slider.valueChanged.connect(spin.setValue)
                spin.valueChanged.connect(slider.setValue)

                word_multiplier_sliders[lang_key] = slider
                word_multiplier_sliders[f"{lang_key}__spin"] = spin
                word_multiplier_labels.append(lang_label)
                multiplier_grid.addWidget(row_widget, row, col)

            # Function to toggle multiplier controls based on auto checkbox
            def toggle_multiplier_controls(auto_enabled):
                for lang_key in multiplier_order:
                    slider = word_multiplier_sliders.get(lang_key)
                    spin = word_multiplier_sliders.get(f"{lang_key}__spin")

                    if slider:
                        slider.setEnabled(not auto_enabled)

                    if spin:
                        spin.setEnabled(not auto_enabled)
                        # Apply enable/disable styling to spinbox
                        if auto_enabled:
                            spin.setStyleSheet("background-color: #303030; color: #808080;")
                        else:
                            spin.setStyleSheet("background-color: #404040; color: white;")  # Enabled styling

                # Apply enable/disable styling to labels
                for label in word_multiplier_labels:
                    if auto_enabled:
                        label.setStyleSheet("color: #808080;")  # Gray out when disabled
                    else:
                        label.setStyleSheet("color: white;")  # White when enabled

            # Connect auto checkbox to toggle function
            auto_multipliers_checkbox.toggled.connect(toggle_multiplier_controls)

            # Set initial state
            toggle_multiplier_controls(auto_multipliers_checkbox.isChecked())

            wordcount_layout.addSpacing(6)

            # Show current EPUB status and allow selection
            epub_widget = QWidget()
            epub_layout = QHBoxLayout(epub_widget)
            epub_layout.setContentsMargins(0, 10, 0, 5)

            status_label = QLabel()
            status_label.setFont(QFont('Arial', 10))
            epub_layout.addWidget(status_label)

            def _selected_source_files_for_qa():
                source_exts = ('.epub', '.txt', '.pdf', '.md', '.html', '.htm', '.xhtml')
                files = []
                try:
                    from instance_runs import user_selection  # every file of a multi-instance run

                    files = [
                        f for f in user_selection(self)
                        if isinstance(f, str) and f.lower().endswith(source_exts)
                    ]
                except Exception:
                    files = []
                if not files:
                    try:
                        files = [
                            f for f in (getattr(self, 'selected_epub_files', []) or [])
                            if isinstance(f, str) and f.lower().endswith(source_exts)
                        ]
                    except Exception:
                        files = []
                if not files:
                    for attr in ('selected_epub_path',):
                        try:
                            p = getattr(self, attr, None)
                        except Exception:
                            p = None
                        if isinstance(p, str) and p.lower().endswith(source_exts):
                            files = [p]
                            break
                return files

            def _source_file_type(path):
                lower_name = str(path or '').lower()
                if lower_name.endswith('.txt'):
                    return "TXT"
                if lower_name.endswith('.pdf'):
                    return "PDF"
                if lower_name.endswith('.md'):
                    return "MD"
                if lower_name.endswith(('.html', '.htm', '.xhtml')):
                    return "HTML"
                return "EPUB"

            def refresh_source_status():
                current_source_files = _selected_source_files_for_qa()
                if len(current_source_files) > 1:
                    primary_file = os.path.basename(_qa_vision_ocr_source_path(current_source_files[0], self))
                    status_label.setText(f"📖 {len(current_source_files)} source files selected (Primary: {primary_file})")
                    status_label.setStyleSheet("color: green;")
                elif len(current_source_files) == 1:
                    source_path = current_source_files[0]
                    display_source_path = _qa_vision_ocr_source_path(source_path, self)
                    status_label.setText(f"📖 Current {_source_file_type(source_path)}: {os.path.basename(display_source_path)}")
                    status_label.setStyleSheet("color: green;")
                else:
                    status_label.setText("📖 No EPUB/HTML/TXT/PDF/MD in current selection")
                    status_label.setStyleSheet("color: orange;")

            refresh_source_status()
            try:
                self._qa_settings_refresh_source_status = refresh_source_status
            except Exception:
                pass

            def select_epub_for_qa():
                # Allow selecting EPUB, standalone HTML, TXT, PDF, or MD sources.
                epub_path, _ = QFileDialog.getOpenFileName(
                    dialog,
                    "Select Source File",
                    "",
                    "Source files (*.epub *.html *.htm *.xhtml *.txt *.pdf *.md);;EPUB files (*.epub);;HTML files (*.html *.htm *.xhtml);;Text files (*.txt);;PDF files (*.pdf);;Markdown files (*.md);;All files (*.*)"
                )

                if epub_path:
                    self.selected_epub_path = epub_path
                    self.config['last_epub_path'] = epub_path
                    self.save_config(show_message=False)

                    # Clear multiple EPUB tracking when manually selecting a single file
                    if hasattr(self, 'selected_epub_files'):
                        self.selected_epub_files = [epub_path]

                    file_type = _source_file_type(epub_path)
                    display_source_path = _qa_vision_ocr_source_path(epub_path, self)
                    refresh_source_status()
                    self.append_log(f"✅ Selected {file_type} for QA: {os.path.basename(epub_path)}")
                    if display_source_path != epub_path:
                        self.append_log(f"   Vision QA source: {os.path.basename(display_source_path)}")

            select_epub_btn = QPushButton("Select Source File")
            select_epub_btn.setFont(QFont('Arial', 9))
            select_epub_btn.clicked.connect(select_epub_for_qa)
            epub_layout.addWidget(select_epub_btn)
            epub_layout.addStretch()
            wordcount_layout.addWidget(epub_widget)

            # Add option to disable mismatch warning
            warn_mismatch_checkbox = self._create_styled_checkbox("Warn when source and folder names don't match")
            warn_mismatch_checkbox.setChecked(qa_settings.get('warn_name_mismatch', True))
            wordcount_layout.addWidget(warn_mismatch_checkbox)

            wordcount_layout.addSpacing(10)

            # Source resource preservation (requires source file like word count does)
            check_missing_images_checkbox = self._create_styled_checkbox(
                "Check source resources (images, links, tables, and graphics)"
            )
            check_missing_images_checkbox.setChecked(qa_settings.get('check_missing_images', True))
            check_missing_images_checkbox.setToolTip(
                _wrapped_tooltip_html(
                    "Compares each translated chapter with its matched source chapter. "
                    "Detects missing or replaced image references, changed URLs, and lost "
                    "or added table, SVG, canvas, object, embed, picture, video, and CSS "
                    "background elements. PDF files are paired by bookmark section."
                )
            )
            wordcount_layout.addWidget(check_missing_images_checkbox)

            images_desc = QLabel("Compares image tags between original and translated HTML files.\n" +
                                "Detects when <img> tags are lost during translation process.")
            images_desc.setFont(QFont('Arial', 9))
            images_desc.setStyleSheet("color: gray;")
            images_desc.setWordWrap(True)
            images_desc.setMaximumWidth(700)
            wordcount_layout.addWidget(images_desc)

            scroll_layout.addSpacing(20)
            yield

            # Additional Checks Section
            additional_group = QGroupBox("Additional Checks")
            additional_group.setFont(QFont('Arial', 12, QFont.Bold))
            additional_layout = QVBoxLayout(additional_group)
            additional_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(additional_group)

            # Missing header tags check
            check_missing_header_tags_checkbox = self._create_styled_checkbox("Flags HTML files missing header tags (h1-h6)")
            check_missing_header_tags_checkbox.setChecked(qa_settings.get('check_missing_header_tags', True))
            additional_layout.addWidget(check_missing_header_tags_checkbox)
            additional_layout.addSpacing(10)

            # Multiple headers check
            check_multiple_headers_checkbox = self._create_styled_checkbox(
                "Detect unexpected extra headers (h1-h6 tags)"
            )
            check_multiple_headers_checkbox.setChecked(qa_settings.get('check_multiple_headers', True))
            check_multiple_headers_checkbox.setToolTip(
                _wrapped_tooltip_html(
                    "Compares the translated file's header count with its matched source. "
                    "Multiple source headers are allowed; only unexpected header growth is "
                    "flagged. If no source can be resolved, the legacy two-header rule is used."
                )
            )
            additional_layout.addWidget(check_multiple_headers_checkbox)

            headers_desc = QLabel("Identifies files that may have been incorrectly split or merged.\n" +
                                 "Useful for detecting chapters that contain multiple sections.")
            headers_desc.setFont(QFont('Arial', 9))
            headers_desc.setStyleSheet("color: gray;")
            headers_desc.setWordWrap(True)
            headers_desc.setMaximumWidth(700)
            additional_layout.addWidget(headers_desc)
            additional_layout.addSpacing(10)

            # Missing HTML tag check
            check_missing_html_tag_checkbox = self._create_styled_checkbox("Check HTML structure and tag consistency")
            check_missing_html_tag_checkbox.setChecked(qa_settings.get('check_missing_html_tag', True))
            additional_layout.addWidget(check_missing_html_tag_checkbox)

            # Body tag check (separate, disabled by default)
            body_tag_widget = QWidget()
            body_tag_layout = QHBoxLayout(body_tag_widget)
            body_tag_layout.setContentsMargins(0, 0, 0, 5)

            check_body_tag_checkbox = self._create_styled_checkbox("Check for <body> tag consistency")
            check_body_tag_checkbox.setChecked(qa_settings.get('check_body_tag', False))
            body_tag_layout.addWidget(check_body_tag_checkbox)

            body_tag_hint = QLabel("(Disabled by default - body tags not required in EPUBs)")
            body_tag_hint.setFont(QFont('Arial', 9))
            body_tag_hint.setStyleSheet("color: gray;")
            body_tag_layout.addWidget(body_tag_hint)
            body_tag_layout.addStretch()
            additional_layout.addWidget(body_tag_widget)

            # Detect chapters where (almost) all text is wrapped in one header tag
            check_all_text_in_header_checkbox = self._create_styled_checkbox(
                "Detect chapters where all text is inside a single <h1>-<h6> tag"
            )
            check_all_text_in_header_checkbox.setChecked(qa_settings.get('check_all_text_in_header', True))
            additional_layout.addWidget(check_all_text_in_header_checkbox)

            all_text_in_header_desc = QLabel(
                "Flags translations where the chapter body was collapsed into one huge heading,\n"
                "e.g. the entire chapter text appears inside a single <h1>...</h1> wrapper."
            )
            all_text_in_header_desc.setFont(QFont('Arial', 9))
            all_text_in_header_desc.setStyleSheet("color: gray;")
            all_text_in_header_desc.setWordWrap(True)
            all_text_in_header_desc.setMaximumWidth(700)
            all_text_in_header_desc.setContentsMargins(20, 0, 0, 5)
            additional_layout.addWidget(all_text_in_header_desc)

            # Invalid / custom HTML tag mismatch check (e.g. <concept>)
            check_invalid_tag_mismatch_checkbox = self._create_styled_checkbox(
                "Detect invalid/custom HTML tags missing or invisible in translation"
            )
            check_invalid_tag_mismatch_checkbox.setChecked(qa_settings.get('check_invalid_tag_mismatch', False))
            additional_layout.addWidget(check_invalid_tag_mismatch_checkbox)

            invalid_tag_desc = QLabel(
                "Compares source and translated HTML for non-standard tags like <concept>.\n"
                "Flags two issues: (1) tags present in source but dropped from translation\n"
                "(HTML entity forms such as &lt;concept&gt; still count as present),\n"
                "and (2) tags that appear in the translation as raw angle brackets,\n"
                "which are invisible to readers because browsers ignore unknown tags.\n"
                "Requires the original source file (EPUB / word_count folder)."
            )
            invalid_tag_desc.setFont(QFont('Arial', 9))
            invalid_tag_desc.setStyleSheet("color: gray;")
            invalid_tag_desc.setWordWrap(True)
            invalid_tag_desc.setMaximumWidth(700)
            invalid_tag_desc.setContentsMargins(20, 0, 0, 5)
            additional_layout.addWidget(invalid_tag_desc)

            # Invalid nesting check (separate toggle)
            check_invalid_nesting_checkbox = self._create_styled_checkbox("Check for invalid tag nesting")
            check_invalid_nesting_checkbox.setChecked(qa_settings.get('check_invalid_nesting', False))
            additional_layout.addWidget(check_invalid_nesting_checkbox)

            # Missing tag bracket check (LLM token issue, separate toggle)
            check_missing_tag_bracket_checkbox = self._create_styled_checkbox("Check for missing tag brackets (<p\"Hello\"</p>)")
            check_missing_tag_bracket_checkbox.setChecked(qa_settings.get('check_missing_tag_bracket', True))
            additional_layout.addWidget(check_missing_tag_bracket_checkbox)

            # Silent truncation detection (optional, requires heavy deps)
            check_truncation_checkbox = self._create_styled_checkbox("Silent truncation detection (compares tail paragraphs via back-translation + embeddings)")
            additional_layout.addWidget(check_truncation_checkbox)

            # Check if required dependencies are installed (probed in background thread at module load)
            _truncation_deps_missing = _get_truncation_deps_missing()

            if _truncation_deps_missing:
                # Dependencies missing — disable and grey out
                check_truncation_checkbox.setChecked(False)
                check_truncation_checkbox.setEnabled(False)
                check_truncation_checkbox.setStyleSheet("color: #606060;")
                missing_str = ", ".join(_truncation_deps_missing)
                truncation_desc = QLabel(f"⚠️ Not supported in this build. Missing dependencies: {missing_str}\n"
                                         f"Install with: pip install {' '.join(_truncation_deps_missing)}")
                truncation_desc.setFont(QFont('Arial', 9))
                truncation_desc.setStyleSheet("color: #b06040;")
            else:
                # All deps available — normal behavior
                check_truncation_checkbox.setChecked(qa_settings.get('check_silent_truncation', False))
                truncation_desc = QLabel("Detects when translated content silently drops paragraphs from the end of chapters.\n"
                                         "Uses embedding similarity + back-translation to compare source vs translated tails.\n"
                                         "Requires: sentence-transformers, deep-translator, scikit-learn. Loads ~80MB model on first use.")
                truncation_desc.setFont(QFont('Arial', 9))
                truncation_desc.setStyleSheet("color: gray;")

            truncation_desc.setWordWrap(True)
            truncation_desc.setMaximumWidth(700)
            truncation_desc.setContentsMargins(20, 0, 0, 0)
            additional_layout.addWidget(truncation_desc)

            # ---- Truncation threshold sliders ----
            _truncation_deps_ok = not _truncation_deps_missing

            truncation_sliders_widget = QWidget()
            truncation_sliders_layout = QVBoxLayout(truncation_sliders_widget)
            truncation_sliders_layout.setContentsMargins(20, 5, 0, 0)
            truncation_sliders_layout.setSpacing(4)

            def _make_threshold_slider(label_text, setting_key, default_val, tooltip=""):
                """Create a labeled slider (0-100) for a truncation threshold."""
                row = QWidget()
                hl = QHBoxLayout(row)
                hl.setContentsMargins(0, 0, 0, 0)
                hl.setSpacing(8)

                lbl = QLabel(label_text)
                lbl.setFont(QFont('Arial', 9))
                lbl.setFixedWidth(160)
                hl.addWidget(lbl)

                slider = QSlider(Qt.Horizontal)
                slider.setMinimum(0)
                slider.setMaximum(100)
                val = int(qa_settings.get(setting_key, default_val))
                slider.setValue(val)
                slider.setFixedWidth(200)
                if tooltip:
                    slider.setToolTip(tooltip)
                hl.addWidget(slider)

                val_label = QLabel(f"{val / 100:.2f}")
                val_label.setFont(QFont('Arial', 9))
                val_label.setFixedWidth(40)
                hl.addWidget(val_label)

                slider.valueChanged.connect(lambda v: val_label.setText(f"{v / 100:.2f}"))

                hl.addStretch()
                return row, slider, lbl, val_label

            # Collect all slider labels for toggle styling
            _truncation_slider_labels = []

            cheap_row, truncation_cheap_slider, _cl, _cv = _make_threshold_slider(
                "Cheap score threshold:", 'truncation_cheap_threshold', 12,
                "Below this composite score AND below length threshold → immediately flagged (default: 0.12)")
            _truncation_slider_labels.extend([_cl, _cv])
            truncation_sliders_layout.addWidget(cheap_row)

            borderline_row, truncation_borderline_slider, _bl, _bv = _make_threshold_slider(
                "Borderline pass score:", 'truncation_borderline_score', 40,
                "Above this composite score → considered OK without embedding check (default: 0.40)")
            _truncation_slider_labels.extend([_bl, _bv])
            truncation_sliders_layout.addWidget(borderline_row)

            length_row, truncation_length_slider, _ll, _lv = _make_threshold_slider(
                "Length ratio threshold:", 'truncation_length_threshold', 30,
                "Minimum length ratio for the cheap-fail gate (default: 0.30)")
            _truncation_slider_labels.extend([_ll, _lv])
            truncation_sliders_layout.addWidget(length_row)

            embed_row, truncation_embed_slider, _el, _ev = _make_threshold_slider(
                "Embedding threshold:", 'truncation_embed_threshold', 45,
                "Below this embedding similarity → flagged in borderline cases (default: 0.45)")
            _truncation_slider_labels.extend([_el, _ev])
            truncation_sliders_layout.addWidget(embed_row)

            _truncation_all_sliders = [truncation_cheap_slider, truncation_borderline_slider,
                                        truncation_length_slider, truncation_embed_slider]

            additional_layout.addWidget(truncation_sliders_widget)

            # Wire checkbox toggle to enable/disable sliders with explicit label styling
            def _toggle_truncation_sliders(checked):
                enabled = checked and _truncation_deps_ok
                for s in _truncation_all_sliders:
                    s.setEnabled(enabled)
                for lbl in _truncation_slider_labels:
                    if enabled:
                        lbl.setStyleSheet("color: white;")
                    else:
                        lbl.setStyleSheet("color: #808080;")

            check_truncation_checkbox.toggled.connect(_toggle_truncation_sliders)
            # Set initial state
            _toggle_truncation_sliders(check_truncation_checkbox.isChecked())

            additional_layout.addSpacing(10)

            yield
            # ---- AI Truncation Detection (no heavy deps needed) ----
            check_ai_truncation_checkbox = self._create_styled_checkbox(
                "AI Truncation Detection (uses your API to detect truncated chapters)"
            )
            check_ai_truncation_checkbox.setChecked(qa_settings.get('check_ai_truncation_detection', False))
            additional_layout.addWidget(check_ai_truncation_checkbox)

            ai_truncation_desc = QLabel(
                "Sends the tail of source and translated text to your configured AI model and asks whether\n"
                "the translation appears truncated. Much more reliable than heuristic detection.\n"
                "Uses your active API key(s) — works with single and multi-key modes. No extra dependencies."
            )
            ai_truncation_desc.setFont(QFont('Arial', 9))
            ai_truncation_desc.setStyleSheet("color: gray;")
            ai_truncation_desc.setWordWrap(True)
            ai_truncation_desc.setMaximumWidth(700)
            ai_truncation_desc.setContentsMargins(20, 0, 0, 0)
            additional_layout.addWidget(ai_truncation_desc)

            # Tail character count spinbox
            ai_trunc_tail_widget = QWidget()
            ai_trunc_tail_layout = QHBoxLayout(ai_trunc_tail_widget)
            ai_trunc_tail_layout.setContentsMargins(20, 5, 0, 0)
            ai_trunc_tail_layout.setSpacing(8)

            ai_trunc_tail_label = QLabel("Tail characters to send:")
            ai_trunc_tail_label.setFont(QFont('Arial', 9))
            ai_trunc_tail_layout.addWidget(ai_trunc_tail_label)

            ai_truncation_tail_spinbox = QSpinBox()
            ai_truncation_tail_spinbox.setMinimum(200)
            ai_truncation_tail_spinbox.setMaximum(5000)
            ai_truncation_tail_spinbox.setSingleStep(100)
            ai_truncation_tail_spinbox.setValue(int(qa_settings.get('ai_truncation_tail_chars', 400)))
            ai_truncation_tail_spinbox.setMinimumWidth(80)
            disable_wheel_event(ai_truncation_tail_spinbox)
            ai_trunc_tail_layout.addWidget(ai_truncation_tail_spinbox)

            ai_trunc_tail_hint = QLabel("chars from end of source and translated text")
            ai_trunc_tail_hint.setFont(QFont('Arial', 9))
            ai_trunc_tail_hint.setStyleSheet("color: #9ca3af;")
            ai_trunc_tail_layout.addWidget(ai_trunc_tail_hint)
            ai_trunc_tail_layout.addStretch()

            additional_layout.addWidget(ai_trunc_tail_widget)

            # "Edit Prompt" button
            _ai_trunc_default_prompt = DEFAULT_AI_TRUNCATION_PROMPT
            # Store current custom prompt (or default) in a mutable container for the closure
            _ai_trunc_prompt_holder = [qa_settings.get('ai_truncation_prompt', _ai_trunc_default_prompt)]
            # Store prompt role: 'system' or 'user' (default: system)
            _ai_trunc_prompt_role_holder = [qa_settings.get('ai_truncation_prompt_role', 'system')]

            ai_trunc_btn_row = QWidget()
            ai_trunc_btn_layout = QHBoxLayout(ai_trunc_btn_row)
            ai_trunc_btn_layout.setContentsMargins(20, 2, 0, 0)
            ai_trunc_btn_layout.setSpacing(8)

            edit_prompt_btn = QPushButton("✏️  Edit Prompt")
            edit_prompt_btn.setFixedWidth(130)
            edit_prompt_btn.setStyleSheet("""
                QPushButton {
                    background-color: #4a5568;
                    color: white;
                    border: 1px solid #4a5568;
                    padding: 4px 10px;
                    border-radius: 3px;
                    font-size: 9pt;
                }
                QPushButton:hover {
                    background-color: #5a6778;
                    border-color: #6b7a8d;
                }
                QPushButton:disabled {
                    background-color: #2a2a2a;
                    color: #666666;
                    border-color: #3a3a3a;
                }
            """)

            def _open_prompt_editor():
                from qt_widget_helpers import open_qa_prompt_editor
                def _save(new_text, new_role):
                    _ai_trunc_prompt_holder[0] = new_text
                    _ai_trunc_prompt_role_holder[0] = new_role
                    if new_text != _ai_trunc_default_prompt or new_role != 'system':
                        prompt_status_label.setText(f"(custom prompt, {new_role} role)")
                        prompt_status_label.setStyleSheet("color: #f0ad4e;")
                    else:
                        prompt_status_label.setText("(using default prompt)")
                        prompt_status_label.setStyleSheet("color: #808080;")

                open_qa_prompt_editor(
                    dialog, "AI Truncation Detection — Edit Prompt",
                    "Prompt sent to your AI model for each chapter check:",
                    _ai_trunc_prompt_holder[0], _ai_trunc_default_prompt, _save,
                    role=_ai_trunc_prompt_role_holder[0])

            edit_prompt_btn.clicked.connect(_open_prompt_editor)
            ai_trunc_btn_layout.addWidget(edit_prompt_btn)

            prompt_status_label = QLabel("(using default prompt)")
            prompt_status_label.setFont(QFont('Arial', 9))
            prompt_status_label.setStyleSheet("color: #808080;")
            if _ai_trunc_prompt_holder[0] != _ai_trunc_default_prompt or _ai_trunc_prompt_role_holder[0] != 'system':
                prompt_status_label.setText(f"(custom prompt, {_ai_trunc_prompt_role_holder[0]} role)")
                prompt_status_label.setStyleSheet("color: #f0ad4e;")
            ai_trunc_btn_layout.addWidget(prompt_status_label)
            ai_trunc_btn_layout.addStretch()

            additional_layout.addWidget(ai_trunc_btn_row)

            # Toggle spinbox and button enabled state
            def _toggle_ai_truncation(checked):
                ai_truncation_tail_spinbox.setEnabled(checked)
                edit_prompt_btn.setEnabled(checked)
                if checked:
                    ai_trunc_tail_label.setStyleSheet("color: white;")
                    ai_truncation_tail_spinbox.setStyleSheet("color: white;")
                    ai_trunc_tail_hint.setStyleSheet("color: gray;")
                else:
                    ai_trunc_tail_label.setStyleSheet("color: #606060;")
                    ai_truncation_tail_spinbox.setStyleSheet("color: #909090;")
                    ai_trunc_tail_hint.setStyleSheet("color: #404040;")

            def _persist_ai_truncation_toggle(checked):
                """Persist the toggle IMMEDIATELY on click.

                Waiting for the dialog's save button left a window where
                the live config and the QA_SCANNER_SETTINGS_JSON /
                QA_CHECK_AI_TRUNCATION_DETECTION env vars still carried
                the OLD value — any scan started in that window (manual,
                post-translation phase, multipass) ran the AI truncation
                check the user had just visibly turned off.
                """
                try:
                    qa_cfg = self.config.setdefault('qa_scanner_settings', {})
                    qa_cfg['check_ai_truncation_detection'] = bool(checked)
                    qa_settings['check_ai_truncation_detection'] = bool(checked)
                    os.environ['QA_CHECK_AI_TRUNCATION_DETECTION'] = '1' if checked else '0'
                    try:
                        os.environ['QA_SCANNER_SETTINGS_JSON'] = self._get_qa_scanner_settings_json()
                    except Exception:
                        os.environ['QA_SCANNER_SETTINGS_JSON'] = json.dumps(qa_cfg, ensure_ascii=False)
                    self.save_config(show_message=False)
                except Exception:
                    pass

            check_ai_truncation_checkbox.toggled.connect(_toggle_ai_truncation)
            check_ai_truncation_checkbox.toggled.connect(_persist_ai_truncation_toggle)
            _toggle_ai_truncation(check_ai_truncation_checkbox.isChecked())

            yield
            # ── AI Truncation Detector — Dedicated API Settings ──────────────
            ai_api_group = QGroupBox("AI Truncation Detector — API Settings")
            ai_api_group.setFont(QFont('Arial', 10, QFont.Bold))
            ai_api_group.setCheckable(False)
            ai_api_group.setStyleSheet("""
                QGroupBox {
                    color: #e0e0e0;
                    border: 1px solid #4a5568;
                    margin-top: 8px;
                    padding-top: 18px;
                    border-radius: 4px;
                }
                QGroupBox::title {
                    color: #9ca3af;
                    left: 12px;
                    padding: 0 6px;
                    font-size: 10pt;
                }
            """)
            ai_api_layout = QVBoxLayout(ai_api_group)
            ai_api_layout.setContentsMargins(20, 10, 20, 10)
            ai_api_layout.setSpacing(8)

            ai_api_desc_row = QWidget()
            ai_api_desc_layout = QHBoxLayout(ai_api_desc_row)
            ai_api_desc_layout.setContentsMargins(0, 0, 0, 0)
            ai_api_desc_layout.setSpacing(8)

            ai_api_desc = QLabel(
                "Override the global API settings for AI truncation detection only.\n"
                "Leave API key blank to use your main key. Set temperature or output tokens to -1 to use global defaults."
            )
            ai_api_desc.setFont(QFont('Arial', 9))
            ai_api_desc.setStyleSheet("color: #808080;")
            ai_api_desc.setWordWrap(True)
            ai_api_desc_layout.addWidget(ai_api_desc, 1)

            try:
                from multi_api_key_manager import create_preview_pool_button
                qa_scan_keys_btn = create_preview_pool_button(
                    dialog,
                    self,
                    'ai_truncation_detection',
                    "QA Scan Keys",
                    "Open the Multi API Key Manager focused on the QA Scan key pool for AI truncation detection.",
                )
                ai_api_desc_layout.addWidget(qa_scan_keys_btn)
            except Exception:
                pass

            ai_api_layout.addWidget(ai_api_desc_row)

            # ─── Row 1: API Key ───
            ai_key_row = QWidget()
            ai_key_h = QHBoxLayout(ai_key_row)
            ai_key_h.setContentsMargins(0, 0, 0, 0)
            ai_key_h.setSpacing(8)

            ai_key_label = QLabel("API Key:")
            ai_key_label.setFont(QFont('Arial', 9))
            ai_key_label.setFixedWidth(100)
            ai_key_h.addWidget(ai_key_label)

            from PySide6.QtWidgets import QLineEdit as _QLE
            ai_key_entry = _QLE()
            ai_key_entry.setEchoMode(_QLE.Password)
            ai_key_entry.setPlaceholderText("(blank = use main API key)")
            ai_key_entry.setText(qa_settings.get('ai_truncation_api_key', ''))
            ai_key_h.addWidget(ai_key_entry)

            # Toggle visibility button
            ai_key_show_btn = QPushButton("👁")
            ai_key_show_btn.setFixedWidth(32)
            ai_key_show_btn.setToolTip("Toggle API key visibility")
            ai_key_show_btn.setStyleSheet("""
                QPushButton { background-color: #404040; color: white; border: 1px solid #555;
                              padding: 3px; border-radius: 3px; font-size: 10pt; }
                QPushButton:hover { background-color: #505050; }
            """)
            def _toggle_key_vis():
                if ai_key_entry.echoMode() == _QLE.Password:
                    ai_key_entry.setEchoMode(_QLE.Normal)
                    ai_key_show_btn.setText("🔒")
                else:
                    ai_key_entry.setEchoMode(_QLE.Password)
                    ai_key_show_btn.setText("👁")
            ai_key_show_btn.clicked.connect(_toggle_key_vis)
            ai_key_h.addWidget(ai_key_show_btn)

            ai_api_layout.addWidget(ai_key_row)

            # ─── Row 2: Model selector (searchable combobox) ───
            ai_model_row = QWidget()
            ai_model_h = QHBoxLayout(ai_model_row)
            ai_model_h.setContentsMargins(0, 0, 0, 0)
            ai_model_h.setSpacing(8)

            ai_model_label = QLabel("Model:")
            ai_model_label.setFont(QFont('Arial', 9))
            ai_model_label.setFixedWidth(100)
            ai_model_h.addWidget(ai_model_label)

            ai_model_combo = QComboBox()
            ai_model_combo.setEditable(True)
            ai_model_combo.setInsertPolicy(QComboBox.NoInsert)
            # Load model catalog
            _ai_model_list = _get_model_options_cached()
            ai_model_combo.addItems(_ai_model_list)
            # Set completer for search
            from PySide6.QtWidgets import QCompleter
            ai_model_completer = QCompleter(_ai_model_list)
            ai_model_completer.setCaseSensitivity(Qt.CaseInsensitive)
            ai_model_completer.setFilterMode(Qt.MatchContains)
            ai_model_completer.setMaxVisibleItems(15)
            ai_model_combo.setCompleter(ai_model_completer)
            disable_wheel_event(ai_model_combo)

            # Restore saved value or default to blank (= use main model)
            _saved_ai_model = qa_settings.get('ai_truncation_model', '')
            if _saved_ai_model:
                ai_model_combo.setCurrentText(_saved_ai_model)
            else:
                ai_model_combo.setCurrentText('')
            ai_model_combo.lineEdit().setPlaceholderText("(blank = use main model)")
            ai_model_h.addWidget(ai_model_combo)

            ai_api_layout.addWidget(ai_model_row)

            # ─── Row 3: Temperature + Output Tokens ───
            ai_params_row = QWidget()
            ai_params_h = QHBoxLayout(ai_params_row)
            ai_params_h.setContentsMargins(0, 0, 0, 0)
            ai_params_h.setSpacing(16)

            # Temperature
            ai_temp_label = QLabel("Temperature:")
            ai_temp_label.setFont(QFont('Arial', 9))
            ai_params_h.addWidget(ai_temp_label)

            from PySide6.QtWidgets import QDoubleSpinBox
            ai_temp_spin = QDoubleSpinBox()
            ai_temp_spin.setMinimum(-1.0)
            ai_temp_spin.setMaximum(1.0)
            ai_temp_spin.setSingleStep(0.1)
            ai_temp_spin.setDecimals(2)
            ai_temp_spin.setValue(float(qa_settings.get('ai_truncation_temperature', 0.0)))
            ai_temp_spin.setFixedWidth(80)
            ai_temp_spin.setToolTip("-1 = use global temperature")
            disable_wheel_event(ai_temp_spin)
            ai_params_h.addWidget(ai_temp_spin)

            # Snap negative values in-between 0 and -1 directly
            ai_temp_spin.setProperty("last_val", ai_temp_spin.value())
            def enforce_temp_snap(val):
                last_val = ai_temp_spin.property("last_val")
                ai_temp_spin.blockSignals(True)
                if -1.0 < val < 0.0:
                    if last_val >= 0.0:
                        val = -1.0
                    elif last_val <= -1.0:
                        val = 0.0
                    else:
                        val = -1.0
                    ai_temp_spin.setValue(val)
                ai_temp_spin.setProperty("last_val", val)
                ai_temp_spin.blockSignals(False)
            ai_temp_spin.valueChanged.connect(enforce_temp_snap)

            ai_temp_hint = QLabel("(-1 = global)")
            ai_temp_hint.setFont(QFont('Arial', 8))
            ai_temp_hint.setStyleSheet("color: #707070;")
            ai_params_h.addWidget(ai_temp_hint)

            ai_params_h.addSpacing(20)

            # Output Tokens
            ai_tokens_label = QLabel("Output Tokens:")
            ai_tokens_label.setFont(QFont('Arial', 9))
            ai_params_h.addWidget(ai_tokens_label)

            ai_tokens_spin = QSpinBox()
            ai_tokens_spin.setMinimum(-1)
            ai_tokens_spin.setMaximum(1000000)
            ai_tokens_spin.setSingleStep(100)
            ai_tokens_spin.setValue(int(qa_settings.get('ai_truncation_max_tokens', 2000)))
            ai_tokens_spin.setFixedWidth(100)
            ai_tokens_spin.setToolTip("-1 = use global output token limit")
            disable_wheel_event(ai_tokens_spin)
            ai_params_h.addWidget(ai_tokens_spin)

            ai_tokens_hint = QLabel("(-1 = global)")
            ai_tokens_hint.setFont(QFont('Arial', 8))
            ai_tokens_hint.setStyleSheet("color: #707070;")
            ai_params_h.addWidget(ai_tokens_hint)

            ai_params_h.addStretch()
            ai_api_layout.addWidget(ai_params_row)

            # ─── Row 4: API Call Delay ───
            ai_delay_row = QWidget()
            ai_delay_h = QHBoxLayout(ai_delay_row)
            ai_delay_h.setContentsMargins(0, 0, 0, 0)
            ai_delay_h.setSpacing(8)

            ai_delay_label = QLabel("API Call Delay:")
            ai_delay_label.setFont(QFont('Arial', 9))
            ai_delay_label.setFixedWidth(100)
            ai_delay_h.addWidget(ai_delay_label)

            # seconds, or a range like 5-7 (each call waits a random time between the two); -1 = global
            from PySide6.QtWidgets import QLineEdit
            ai_delay_spin = QLineEdit()
            _qa_delay_max = qa_settings.get('ai_truncation_api_call_delay_max', '')
            ai_delay_spin.setText(format_delay_field(
                qa_settings.get('ai_truncation_api_call_delay', -1.0), _qa_delay_max, inherit=-1.0))
            ai_delay_spin.setFixedWidth(100)
            ai_delay_spin.setToolTip("-1 = use global API call delay (and its range)\n"
                                     "A range like 5-7 waits a random time between the two before each call")
            ai_delay_h.addWidget(ai_delay_spin)

            def _qa_delay_values(widget):
                values = delay_field_values(widget.text(), 'ai_truncation_api_call_delay', inherit=-1.0)
                if values is None:
                    raise ValueError(f"not a delay: {widget.text()!r}")
                return values

            def normalize_delay_text():
                values = delay_field_values(ai_delay_spin.text(), 'ai_truncation_api_call_delay', inherit=-1.0)
                if values is not None:
                    ai_delay_spin.setText(delay_field_text(values, 'ai_truncation_api_call_delay', inherit=-1.0))
            ai_delay_spin.editingFinished.connect(normalize_delay_text)

            ai_delay_hint = QLabel("sec or 5-7  (-1 = global)")
            ai_delay_hint.setFont(QFont('Arial', 8))
            ai_delay_hint.setStyleSheet("color: #707070;")
            ai_delay_h.addWidget(ai_delay_hint)

            ai_delay_h.addStretch()
            ai_api_layout.addWidget(ai_delay_row)

            # ─── Row 4: Custom URL endpoint override ───
            ai_url_row = QWidget()
            ai_url_h = QHBoxLayout(ai_url_row)
            ai_url_h.setContentsMargins(0, 0, 0, 0)
            ai_url_h.setSpacing(8)

            ai_url_label = QLabel("Endpoint URL:")
            ai_url_label.setFont(QFont('Arial', 9))
            ai_url_label.setFixedWidth(100)
            ai_url_h.addWidget(ai_url_label)

            ai_url_entry = _QLE()
            ai_url_entry.setPlaceholderText("(blank = use default endpoint, e.g. http://localhost:1234/v1)")
            ai_url_entry.setText(qa_settings.get('ai_truncation_endpoint_url', ''))
            ai_url_h.addWidget(ai_url_entry)
            ai_api_layout.addWidget(ai_url_row)

            # ─── Row 5: Disable Thinking Toggle ───
            ai_thinking_row = QWidget()
            ai_thinking_h = QHBoxLayout(ai_thinking_row)
            ai_thinking_h.setContentsMargins(0, 5, 0, 0)
            ai_thinking_h.setSpacing(8)

            ai_disable_thinking_check = self._create_styled_checkbox("Disable all thinking (removes thinking params for fast checks)")
            ai_disable_thinking_check.setChecked(qa_settings.get('ai_truncation_disable_thinking', True))
            ai_thinking_h.addWidget(ai_disable_thinking_check)
            ai_thinking_h.addStretch()
            ai_api_layout.addWidget(ai_thinking_row)

            # Toggle entire API settings group enabled state with the main checkbox
            def _toggle_ai_api_section(checked):
                ai_api_group.setEnabled(checked)
                color = "white" if checked else "#909090"
                label_color = "white" if checked else "#606060"
                hint_color = "gray" if checked else "#404040"

                ai_api_desc.setStyleSheet(f"color: {hint_color};")

                ai_key_label.setStyleSheet(f"color: {label_color};")
                ai_key_entry.setStyleSheet(f"color: {color};")

                ai_model_label.setStyleSheet(f"color: {label_color};")
                ai_model_combo.setStyleSheet(f"color: {color};")

                ai_temp_label.setStyleSheet(f"color: {label_color};")
                ai_temp_spin.setStyleSheet(f"color: {color};")
                ai_temp_hint.setStyleSheet(f"color: {hint_color};")

                ai_tokens_label.setStyleSheet(f"color: {label_color};")
                ai_tokens_spin.setStyleSheet(f"color: {color};")
                ai_tokens_hint.setStyleSheet(f"color: {hint_color};")

                ai_delay_label.setStyleSheet(f"color: {label_color};")
                ai_delay_spin.setStyleSheet(f"color: {color};")
                ai_delay_hint.setStyleSheet(f"color: {hint_color};")

                ai_url_label.setStyleSheet(f"color: {label_color};")
                ai_url_entry.setStyleSheet(f"color: {color};")
            check_ai_truncation_checkbox.toggled.connect(_toggle_ai_api_section)
            _toggle_ai_api_section(check_ai_truncation_checkbox.isChecked())

            # Indent this group under the main checkbox
            ai_api_group.setContentsMargins(20, 0, 0, 0)
            additional_layout.addWidget(ai_api_group)

            yield
            # ---- AI Image Review (Interactive Images pictures): the AI truncation detector's model and keys ----
            additional_layout.addSpacing(10)
            check_ai_image_review_checkbox = self._create_styled_checkbox(
                "AI Image Review (checks the Interactive Images pictures against the characters and for drawing mistakes)"
            )
            check_ai_image_review_checkbox.setChecked(qa_settings.get('check_ai_image_review', False))
            additional_layout.addWidget(check_ai_image_review_checkbox)

            ai_image_review_desc = QLabel(
                "Sends each chapter's Interactive Images pictures to your AI model with their scene prompt, the text around\n"
                "them, each character's glossary line and profile, and the character reference images, and asks which\n"
                "pictures show a character that does not match, or anatomy errors (fingers, knees, toes, limbs).\n"
                "A failed picture is marked QA failed in the Progress Manager's Interactive Images tab and redone once.\n"
                "Uses the AI Truncation Detector API Settings above (model, key, key pool, endpoint); no other key settings."
            )
            ai_image_review_desc.setFont(QFont('Arial', 9))
            ai_image_review_desc.setStyleSheet("color: gray;")
            ai_image_review_desc.setWordWrap(True)
            ai_image_review_desc.setMaximumWidth(700)
            ai_image_review_desc.setContentsMargins(20, 0, 0, 0)
            additional_layout.addWidget(ai_image_review_desc)

            ai_image_redo_checkbox = self._create_styled_checkbox("Redo failed pictures once (the Fix this image request)")
            ai_image_redo_checkbox.setChecked(bool(qa_settings.get('ai_image_review_redo', True)))
            ai_image_redo_row = QHBoxLayout()
            ai_image_redo_row.setContentsMargins(20, 2, 0, 0)
            ai_image_redo_row.addWidget(ai_image_redo_checkbox)
            ai_image_redo_row.addStretch()
            additional_layout.addLayout(ai_image_redo_row)

            from prompt_defaults import (DEFAULT_QA_IMAGE_REVIEW_PROMPT, DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT,
                                         DEFAULT_QA_IMAGE_REDO_PROMPT, PROMPT_INPUT_PLACEHOLDERS)
            _ai_image_default_prompt = DEFAULT_QA_IMAGE_REVIEW_PROMPT
            _ai_image_picture_default_prompt = DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT
            _ai_image_redo_default_prompt = DEFAULT_QA_IMAGE_REDO_PROMPT
            _ai_image_prompt_holder = [qa_settings.get('ai_image_review_prompt', _ai_image_default_prompt)]
            _ai_image_picture_prompt_holder = [qa_settings.get(
                'ai_image_review_picture_prompt', _ai_image_picture_default_prompt)]
            _ai_image_redo_prompt_holder = [qa_settings.get('ai_image_redo_prompt', _ai_image_redo_default_prompt)]

            ai_image_btn_row = QWidget()
            ai_image_btn_layout = QHBoxLayout(ai_image_btn_row)
            ai_image_btn_layout.setContentsMargins(20, 2, 0, 0)
            ai_image_btn_layout.setSpacing(8)
            ai_image_prompt_buttons = []
            for _btn_text, _btn_title, _btn_label, _btn_holder, _btn_default, _btn_key in (
                ("✏️  Review Prompt", "AI Image Review — Edit Review Prompt",
                 "Prompt sent to your AI model for each chapter's pictures (the pictures follow it):",
                 _ai_image_prompt_holder, _ai_image_default_prompt, 'ai_image_review_prompt'),
                ("✏️  Picture Prompt", "AI Image Review — Edit Picture Prompt",
                 "Text of each picture inside the review prompt ({pictures}):",
                 _ai_image_picture_prompt_holder, _ai_image_picture_default_prompt, 'ai_image_review_picture_prompt'),
                ("✏️  Redo Prompt", "AI Image Review — Edit Redo Prompt",
                 "Fix this image request that redoes a failed picture (the picture follows it):",
                 _ai_image_redo_prompt_holder, _ai_image_redo_default_prompt, 'ai_image_redo_prompt'),
            ):
                _image_prompt_btn = QPushButton(_btn_text)
                _image_prompt_btn.setFixedWidth(150)
                _image_prompt_btn.setStyleSheet(edit_prompt_btn.styleSheet())
                _image_prompt_btn.setToolTip("Edit this prompt; placeholders show what they are filled with on hover.")

                def _open_image_prompt_editor(_checked=False, t=_btn_title, lab=_btn_label, holder=_btn_holder,
                                              default=_btn_default, key=_btn_key):
                    from qt_widget_helpers import open_qa_prompt_editor
                    def _save(new_text, _role):
                        holder[0] = new_text
                    open_qa_prompt_editor(
                        dialog, t, lab, holder[0], default, _save,
                        placeholders=PROMPT_INPUT_PLACEHOLDERS['qa_scanner_settings.' + key])
                _image_prompt_btn.clicked.connect(_open_image_prompt_editor)
                ai_image_btn_layout.addWidget(_image_prompt_btn)
                ai_image_prompt_buttons.append(_image_prompt_btn)
            ai_image_btn_layout.addStretch()
            additional_layout.addWidget(ai_image_btn_row)

            def _toggle_ai_image_review(checked):
                ai_image_redo_checkbox.setEnabled(checked)
                for _image_prompt_btn in ai_image_prompt_buttons:
                    _image_prompt_btn.setEnabled(checked)

            def _persist_ai_image_review_toggle(checked):
                """Persist the toggle on click (see _persist_ai_truncation_toggle)."""
                try:
                    qa_cfg = self.config.setdefault('qa_scanner_settings', {})
                    qa_cfg['check_ai_image_review'] = bool(checked)
                    qa_settings['check_ai_image_review'] = bool(checked)
                    try:
                        os.environ['QA_SCANNER_SETTINGS_JSON'] = self._get_qa_scanner_settings_json()
                    except Exception:
                        os.environ['QA_SCANNER_SETTINGS_JSON'] = json.dumps(qa_cfg, ensure_ascii=False)
                    self.save_config(show_message=False)
                except Exception:
                    pass

            def _sync_ai_api_section(_checked=False):
                # the API settings above serve the AI truncation detector and the image review
                _toggle_ai_api_section(check_ai_truncation_checkbox.isChecked()
                                       or check_ai_image_review_checkbox.isChecked())

            check_ai_image_review_checkbox.toggled.connect(_toggle_ai_image_review)
            check_ai_image_review_checkbox.toggled.connect(_persist_ai_image_review_toggle)
            check_ai_image_review_checkbox.toggled.connect(_sync_ai_api_section)
            check_ai_truncation_checkbox.toggled.connect(_sync_ai_api_section)
            _toggle_ai_image_review(check_ai_image_review_checkbox.isChecked())
            _sync_ai_api_section()

            scroll_layout.addSpacing(20)
            yield

            yield
            # Report Settings Section
            report_group = QGroupBox("Report Settings")
            report_group.setFont(QFont('Arial', 12, QFont.Bold))
            report_layout = QVBoxLayout(report_group)
            report_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(report_group)

            # Report format
            format_widget = QWidget()
            format_layout = QHBoxLayout(format_widget)
            format_layout.setContentsMargins(0, 0, 0, 10)

            format_label = QLabel("Report format:")
            format_label.setFont(QFont('Arial', 10))
            format_layout.addWidget(format_label)

            current_format_value = qa_settings.get('report_format', 'detailed')
            format_options = [
                ("Summary only", "summary"),
                ("Detailed (recommended)", "detailed"),
                ("Verbose (all data)", "verbose")
            ]

            # Create radio buttons for format options
            format_radio_buttons = []
            for idx, (text, value) in enumerate(format_options):
                rb = self._create_styled_radio_button(text)
                if value == current_format_value:
                    rb.setChecked(True)
                format_layout.addWidget(rb)
                format_radio_buttons.append((rb, value))

            format_layout.addStretch()
            report_layout.addWidget(format_widget)

            # Auto-save report
            auto_save_checkbox = self._create_styled_checkbox("Automatically save report after scan")
            auto_save_checkbox.setChecked(qa_settings.get('auto_save_report', True))
            report_layout.addWidget(auto_save_checkbox)

            # Add word count ratio threshold settings
            # Min/Max normalized ratio thresholds
            ratio_thresholds_widget = QWidget()
            ratio_thresholds_layout = QHBoxLayout(ratio_thresholds_widget)
            ratio_thresholds_layout.setContentsMargins(0, 10, 0, 5)

            ratio_min_label = QLabel("Min Ratio (normalized):")
            ratio_min_label.setFont(QFont('Arial', 10))
            ratio_thresholds_layout.addWidget(ratio_min_label)

            # Min ratio spinbox
            ratio_min_spin = QComboBox()
            ratio_min_spin.setEditable(True)
            ratio_min_spin.addItem("Auto")
            # Add reasonable range options
            for val in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                ratio_min_spin.addItem(str(val))

            saved_min = qa_settings.get('word_count_min_ratio', 'Auto')
            ratio_min_spin.setCurrentText(str(saved_min))
            ratio_min_spin.setMinimumWidth(100)  # Increased from 80
            disable_wheel_event(ratio_min_spin)
            ratio_thresholds_layout.addWidget(ratio_min_spin)

            ratio_thresholds_layout.addSpacing(20)

            ratio_max_label = QLabel("Max Ratio (normalized):")
            ratio_max_label.setFont(QFont('Arial', 10))
            ratio_thresholds_layout.addWidget(ratio_max_label)

            # Max ratio spinbox
            ratio_max_spin = QComboBox()
            ratio_max_spin.setEditable(True)
            ratio_max_spin.addItem("Auto")
            # Add reasonable range options
            for val in [1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 4.0, 5.0]:
                ratio_max_spin.addItem(str(val))

            saved_max = qa_settings.get('word_count_max_ratio', 'Auto')
            ratio_max_spin.setCurrentText(str(saved_max))
            ratio_max_spin.setMinimumWidth(100)  # Increased from 80
            disable_wheel_event(ratio_max_spin)
            ratio_thresholds_layout.addWidget(ratio_max_spin)

            ratio_thresholds_layout.addStretch()
            wordcount_layout.addWidget(ratio_thresholds_widget)

            ratio_hint = QLabel("(Auto CJK: Min 0.6, Max 2.0 | Auto Non-CJK: Min 0.7, Max 1.5)\nValues are normalized by the language multiplier above.")
            ratio_hint.setFont(QFont('Arial', 9))
            ratio_hint.setStyleSheet("color: gray;")
            wordcount_layout.addWidget(ratio_hint)

            scroll_layout.addSpacing(15)
            yield

            # HTML Structure Analysis Section
            cache_group = QGroupBox("Performance Cache Settings")
            cache_group.setFont(QFont('Arial', 12, QFont.Bold))
            cache_layout = QVBoxLayout(cache_group)
            cache_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(cache_group)

            # Enable cache checkbox
            cache_enabled_checkbox = self._create_styled_checkbox("Enable performance cache (speeds up duplicate detection)")
            cache_enabled_checkbox.setChecked(qa_settings.get('cache_enabled', True))
            cache_layout.addWidget(cache_enabled_checkbox)

            # ------------------------------------------------------------------
            # Thread vs Process executor toggle.
            #
            # Default (OFF): ProcessPoolExecutor — each worker is a separate
            # Python process. Best CPU parallelism but on Windows every worker
            # pays a large spawn cost (re-import all modules). In dev mode this
            # can add tens of seconds of startup per scan; the bundled .exe
            # doesn't suffer because its PYZ archive loads pre-compiled
            # bytecode.
            #
            # When enabled: ThreadPoolExecutor — workers share the interpreter,
            # zero spawn cost. Great for dev runs and for small scans where
            # startup dominates. Slightly slower on CPU-bound duplicate
            # detection for very large scans because of the GIL, but HTML
            # parsing / I/O dominates most workloads.
            # ------------------------------------------------------------------
            use_threads_checkbox = self._create_styled_checkbox(
                "Use threads instead of processes (faster cold start, good for dev mode)"
            )
            use_threads_checkbox.setChecked(
                bool(qa_settings.get('use_thread_executor', False))
            )
            cache_layout.addWidget(use_threads_checkbox)
            use_threads_hint = QLabel(
                "Avoids the ProcessPoolExecutor spawn overhead (each child re-imports every module).\n"
                "Recommended ON when running from source; .exe builds are fast either way."
            )
            use_threads_hint.setFont(QFont('Arial', 9))
            use_threads_hint.setStyleSheet("color: gray;")
            use_threads_hint.setContentsMargins(20, 0, 0, 0)
            cache_layout.addWidget(use_threads_hint)

            cache_layout.addSpacing(10)

            # Cache size settings
            cache_desc_label = QLabel("Cache sizes (0 = disabled, -1 = unlimited):")
            cache_desc_label.setFont(QFont('Arial', 10))
            cache_layout.addWidget(cache_desc_label)
            cache_layout.addSpacing(5)

            # Cache size variables - store spinboxes and buttons
            cache_spinboxes = {}
            cache_buttons = {}
            cache_defaults = {
                'normalize_text': 10000,
                'similarity_ratio': 20000,
                'content_hashes': 5000,
                'semantic_fingerprint': 2000,
                'structural_signature': 2000,
                'translation_artifacts': 1000
            }

            # Create input fields for each cache type
            for cache_name, default_value in cache_defaults.items():
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 2, 0, 2)

                # Label
                label_text = cache_name.replace('_', ' ').title() + ":"
                cache_label = QLabel(label_text)
                cache_label.setFont(QFont('Arial', 9))
                cache_label.setMinimumWidth(200)
                row_layout.addWidget(cache_label)

                # Get current value
                current_value = qa_settings.get(f'cache_{cache_name}', default_value)

                # Spinbox
                spinbox = QSpinBox()
                spinbox.setMinimum(-1)
                spinbox.setMaximum(50000)
                spinbox.setValue(current_value)
                spinbox.setMinimumWidth(100)
                disable_wheel_event(spinbox)
                row_layout.addWidget(spinbox)
                cache_spinboxes[cache_name] = spinbox

                # Quick preset buttons
                def make_preset_handler(sb, val):
                    return lambda: sb.setValue(val)

                off_btn = QPushButton("Off")
                off_btn.setFont(QFont('Arial', 8))
                off_btn.setMinimumWidth(40)
                off_btn.clicked.connect(make_preset_handler(spinbox, 0))
                row_layout.addWidget(off_btn)

                small_btn = QPushButton("Small")
                small_btn.setFont(QFont('Arial', 8))
                small_btn.setMinimumWidth(50)
                small_btn.clicked.connect(make_preset_handler(spinbox, 1000))
                row_layout.addWidget(small_btn)

                medium_btn = QPushButton("Medium")
                medium_btn.setFont(QFont('Arial', 8))
                medium_btn.setMinimumWidth(60)
                medium_btn.clicked.connect(make_preset_handler(spinbox, default_value))
                row_layout.addWidget(medium_btn)

                large_btn = QPushButton("Large")
                large_btn.setFont(QFont('Arial', 8))
                large_btn.setMinimumWidth(50)
                large_btn.clicked.connect(make_preset_handler(spinbox, default_value * 2))
                row_layout.addWidget(large_btn)

                max_btn = QPushButton("Max")
                max_btn.setFont(QFont('Arial', 8))
                max_btn.setMinimumWidth(40)
                max_btn.clicked.connect(make_preset_handler(spinbox, -1))
                row_layout.addWidget(max_btn)

                # Store buttons for enabling/disabling
                cache_buttons[cache_name] = [cache_label, off_btn, small_btn, medium_btn, large_btn, max_btn]

                row_layout.addStretch()
                cache_layout.addWidget(row_widget)

            # Enable/disable cache size controls based on checkbox
            def toggle_cache_controls(checked):
                for cache_name in cache_defaults.keys():
                    spinbox = cache_spinboxes[cache_name]
                    spinbox.setEnabled(checked)
                    for widget in cache_buttons[cache_name]:
                        widget.setEnabled(checked)

            cache_enabled_checkbox.toggled.connect(toggle_cache_controls)
            toggle_cache_controls(cache_enabled_checkbox.isChecked())  # Set initial state

            cache_layout.addSpacing(10)

            # Auto-size cache option
            auto_size_widget = QWidget()
            auto_size_layout = QHBoxLayout(auto_size_widget)
            auto_size_layout.setContentsMargins(0, 0, 0, 5)

            auto_size_checkbox = self._create_styled_checkbox("Auto-size caches based on available RAM")
            auto_size_checkbox.setChecked(qa_settings.get('cache_auto_size', False))
            auto_size_layout.addWidget(auto_size_checkbox)

            auto_size_hint = QLabel("(overrides manual settings)")
            auto_size_hint.setFont(QFont('Arial', 9))
            auto_size_hint.setStyleSheet("color: gray;")
            auto_size_layout.addWidget(auto_size_hint)
            auto_size_layout.addStretch()
            cache_layout.addWidget(auto_size_widget)

            cache_layout.addSpacing(10)

            # Cache statistics display
            show_stats_checkbox = self._create_styled_checkbox("Show cache hit/miss statistics after scan")
            show_stats_checkbox.setChecked(qa_settings.get('cache_show_stats', False))
            cache_layout.addWidget(show_stats_checkbox)

            cache_layout.addSpacing(10)

            # Info about cache
            cache_info = QLabel("Larger cache sizes use more memory but improve performance for:\n" +
                               "• Large datasets (100+ files)\n" +
                               "• AI Hunter mode (all file pairs compared)\n" +
                               "• Repeated scans of the same folder")
            cache_info.setFont(QFont('Arial', 9))
            cache_info.setStyleSheet("color: gray;")
            cache_info.setWordWrap(True)
            cache_info.setMaximumWidth(700)
            cache_info.setContentsMargins(20, 0, 0, 0)
            cache_layout.addWidget(cache_info)

            scroll_layout.addSpacing(20)
            yield

            yield
            # AI Hunter Performance Section
            ai_hunter_group = QGroupBox("Scanner Performance Settings")
            ai_hunter_group.setFont(QFont('Arial', 12, QFont.Bold))
            ai_hunter_layout = QVBoxLayout(ai_hunter_group)
            ai_hunter_layout.setContentsMargins(20, 15, 20, 15)
            scroll_layout.addWidget(ai_hunter_group)

            # Description
            ai_hunter_desc = QLabel("AI Hunter mode performs exhaustive duplicate detection by comparing every file pair.\n" +
                                   "Parallel processing can significantly speed up this process on multi-core systems.")
            ai_hunter_desc.setFont(QFont('Arial', 9))
            ai_hunter_desc.setStyleSheet("color: gray;")
            ai_hunter_desc.setWordWrap(True)
            ai_hunter_desc.setMaximumWidth(700)
            ai_hunter_layout.addWidget(ai_hunter_desc)
            ai_hunter_layout.addSpacing(10)

            # Parallel workers setting
            workers_widget = QWidget()
            workers_layout = QHBoxLayout(workers_widget)
            workers_layout.setContentsMargins(0, 0, 0, 10)

            workers_label = QLabel("Maximum parallel workers:")
            workers_label.setFont(QFont('Arial', 10))
            workers_layout.addWidget(workers_label)

            # Get current value from AI Hunter config (default: half cores)
            ai_hunter_config = self.config.get('ai_hunter_config', {})
            current_max_workers = ai_hunter_config.get(
                'ai_hunter_max_workers', max(1, (os.cpu_count() or 4) // 2))

            ai_hunter_workers_spinbox = QSpinBox()
            ai_hunter_workers_spinbox.setMinimum(0)
            ai_hunter_workers_spinbox.setMaximum(64)
            ai_hunter_workers_spinbox.setValue(current_max_workers)
            ai_hunter_workers_spinbox.setMinimumWidth(100)
            disable_wheel_event(ai_hunter_workers_spinbox)
            workers_layout.addWidget(ai_hunter_workers_spinbox)

            # CPU count display
            cpu_count = _get_cpu_count()
            cpu_hint = QLabel(f"(0 = use all {cpu_count} cores)")
            cpu_hint.setFont(QFont('Arial', 9))
            cpu_hint.setStyleSheet("color: gray;")
            workers_layout.addWidget(cpu_hint)
            workers_layout.addStretch()
            ai_hunter_layout.addWidget(workers_widget)

            # Quick preset buttons
            preset_widget = QWidget()
            preset_layout = QHBoxLayout(preset_widget)
            preset_layout.setContentsMargins(0, 0, 0, 0)

            preset_label = QLabel("Quick presets:")
            preset_label.setFont(QFont('Arial', 9))
            preset_layout.addWidget(preset_label)
            preset_layout.addSpacing(10)

            all_cores_btn = QPushButton(f"All cores ({cpu_count})")
            all_cores_btn.setFont(QFont('Arial', 9))
            all_cores_btn.clicked.connect(lambda: ai_hunter_workers_spinbox.setValue(0))
            preset_layout.addWidget(all_cores_btn)

            half_cores_btn = QPushButton("Half cores")
            half_cores_btn.setFont(QFont('Arial', 9))
            half_cores_btn.clicked.connect(lambda: ai_hunter_workers_spinbox.setValue(max(1, cpu_count // 2)))
            preset_layout.addWidget(half_cores_btn)

            four_cores_btn = QPushButton("4 cores")
            four_cores_btn.setFont(QFont('Arial', 9))
            four_cores_btn.clicked.connect(lambda: ai_hunter_workers_spinbox.setValue(4))
            preset_layout.addWidget(four_cores_btn)

            eight_cores_btn = QPushButton("8 cores")
            eight_cores_btn.setFont(QFont('Arial', 9))
            eight_cores_btn.clicked.connect(lambda: ai_hunter_workers_spinbox.setValue(8))
            preset_layout.addWidget(eight_cores_btn)

            single_thread_btn = QPushButton("Single thread")
            single_thread_btn.setFont(QFont('Arial', 9))
            single_thread_btn.clicked.connect(lambda: ai_hunter_workers_spinbox.setValue(1))
            preset_layout.addWidget(single_thread_btn)

            preset_layout.addStretch()
            ai_hunter_layout.addWidget(preset_widget)

            # Performance tips
            tips_text = "Performance Tips:\n" + \
                        f"• Your system has {cpu_count} CPU cores available\n" + \
                        "• Using all cores provides maximum speed but may slow other applications\n" + \
                        "• 4-8 cores usually provides good balance of speed and system responsiveness\n" + \
                        "• Single thread (1) disables parallel processing for debugging"

            tips_label = QLabel(tips_text)
            tips_label.setFont(QFont('Arial', 9))
            tips_label.setStyleSheet("color: gray;")
            tips_label.setWordWrap(True)
            tips_label.setMaximumWidth(700)
            tips_label.setContentsMargins(20, 10, 0, 0)
            ai_hunter_layout.addWidget(tips_label)



            def save_settings():
                """Save QA scanner settings with comprehensive debugging"""
                try:
                    # Check if debug mode is enabled
                    debug_mode = self.config.get('show_debug_buttons', False)

                    if debug_mode:
                        self.append_log("🔍 [DEBUG] Starting QA Scanner settings save process...")

                    # Helper to get the selected radio button value
                    def get_selected_radio_value(radio_button_list):
                        for rb, value in radio_button_list:
                            if rb.isChecked():
                                return value
                        return None

                    # Core QA Settings with debugging
                    core_settings_to_save = {
                        'foreign_char_threshold': (threshold_spinbox, lambda x: x.value()),
                        'excluded_characters': (excluded_text, lambda x: x.toPlainText().strip()),
                        'whitelist_emoticon_patterns': (whitelist_emoticon_patterns_checkbox, lambda x: x.isChecked()),
                        'exclude_ruby_tags': (exclude_ruby_tags_checkbox, lambda x: x.isChecked()),
                        'emoticon_patterns': (emoticon_patterns_holder, lambda x: list(x[0])),
                        'emoticon_patterns_are_regex': (emoticon_patterns_regex_holder, lambda x: bool(x[0])),
                        'source_language': (source_lang_combo, lambda x: _normalize_source_language(x.currentText())),
                        'target_language': (target_language_combo, lambda x: _normalize_target_language(x.currentText())),
                        'check_encoding_issues': (check_encoding_checkbox, lambda x: x.isChecked()),
                        'check_repetition': (check_repetition_checkbox, lambda x: x.isChecked()),
                        'check_translation_artifacts': (check_artifacts_checkbox, lambda x: x.isChecked()),
                        'check_ai_artifacts': (check_ai_artifacts_checkbox, lambda x: x.isChecked()),
                        'ai_artifact_patterns': (ai_artifact_patterns_holder, lambda x: list(x[0])),
                        'ai_artifact_patterns_are_regex': (ai_artifact_regex_holder, lambda x: bool(x[0])),
                        'check_ai_thinking_preamble': (check_ai_thinking_preamble_checkbox, lambda x: x.isChecked()),
                        'ai_thinking_preamble_patterns': (ai_thinking_preamble_patterns_holder, lambda x: list(x[0])),
                        'ai_thinking_preamble_patterns_are_regex': (ai_thinking_preamble_regex_holder, lambda x: bool(x[0])),
                        'ai_thinking_preamble_sample_size': (ai_thinking_preamble_sample_size_holder, lambda x: int(x[0])),
                        'check_punctuation_mismatch': (check_punctuation_checkbox, lambda x: x.isChecked()),
                        'punctuation_loss_threshold': (punct_threshold_spinbox, lambda x: x.value()),
                        'flag_excess_punctuation': (excess_punct_checkbox, lambda x: x.isChecked()),
                        'excess_punctuation_threshold': (excess_threshold_spinbox, lambda x: x.value()),
                        'check_quotation_mismatch': (check_quotation_checkbox, lambda x: x.isChecked()),
                        'ignore_excess_quotation_marks': (ignore_excess_quotation_checkbox, lambda x: x.isChecked()),
                        'only_check_incomplete_quotations': (only_check_incomplete_quotations_checkbox, lambda x: x.isChecked()),
                        'ignore_consecutive_missing_quotations': (ignore_consecutive_quotations_checkbox, lambda x: x.isChecked()),
                        'skip_stylistic_single_quotes': (skip_stylistic_single_quotes_checkbox, lambda x: x.isChecked()),
                        'include_square_brackets_as_quotations': (include_square_brackets_checkbox, lambda x: x.isChecked()),
                        'check_glossary_leakage': (check_glossary_checkbox, lambda x: x.isChecked()),
                        'check_glossary_names': (check_glossary_names_checkbox, lambda x: x.isChecked()),
                        'check_potential_truncation': (check_potential_truncation_checkbox, lambda x: x.isChecked()),
                        'check_missing_images': (check_missing_images_checkbox, lambda x: x.isChecked()),
                        'check_link_targets': (check_link_targets_checkbox, lambda x: x.isChecked()),
                        'auto_repair_image_links': (auto_repair_image_links_checkbox, lambda x: x.isChecked()),
                        'min_file_length': (min_length_spinbox, lambda x: x.value()),
                        'min_duplicate_word_count': (min_dup_words_spinbox, lambda x: x.value()),
                        'min_text_length_for_spacing': (min_spacing_text_spinbox, lambda x: x.value()),
                        'report_format': (format_radio_buttons, get_selected_radio_value),
                        'auto_save_report': (auto_save_checkbox, lambda x: x.isChecked()),
                        'check_word_count_ratio': (check_word_count_checkbox, lambda x: x.isChecked()),
                        'counting_mode': (counting_mode_combo, lambda x: x.currentData()),
                        'check_multiple_headers': (check_multiple_headers_checkbox, lambda x: x.isChecked()),
                        'warn_name_mismatch': (warn_mismatch_checkbox, lambda x: x.isChecked()),
                        'check_missing_html_tag': (check_missing_html_tag_checkbox, lambda x: x.isChecked()),
                        'check_missing_beautifulsoup_tags': (check_missing_beautifulsoup_tags_checkbox, lambda x: x.isChecked()),
                        'sdlxliff_tag_retention_threshold': (sdlxliff_tag_retention_spinbox, lambda x: x.value() / 100.0),
                        'sdlxliff_tag_surplus_tolerance': (sdlxliff_tag_surplus_spinbox, lambda x: x.value() / 100.0),
                        'sdlxliff_min_source_paragraph_tags': (sdlxliff_min_source_paragraph_spinbox, lambda x: x.value()),
                        'check_body_tag': (check_body_tag_checkbox, lambda x: x.isChecked()),
                        'check_missing_header_tags': (check_missing_header_tags_checkbox, lambda x: x.isChecked()),
                        'check_all_text_in_header': (check_all_text_in_header_checkbox, lambda x: x.isChecked()),
                        'check_invalid_tag_mismatch': (check_invalid_tag_mismatch_checkbox, lambda x: x.isChecked()),
                        'check_invalid_nesting': (check_invalid_nesting_checkbox, lambda x: x.isChecked()),
                        'check_missing_tag_bracket': (check_missing_tag_bracket_checkbox, lambda x: x.isChecked()),
                        'check_silent_truncation': (check_truncation_checkbox, lambda x: x.isChecked()),
                        'truncation_cheap_threshold': (truncation_cheap_slider, lambda x: x.value()),
                        'truncation_borderline_score': (truncation_borderline_slider, lambda x: x.value()),
                        'truncation_length_threshold': (truncation_length_slider, lambda x: x.value()),
                        'truncation_embed_threshold': (truncation_embed_slider, lambda x: x.value()),
                        'check_ai_truncation_detection': (check_ai_truncation_checkbox, lambda x: x.isChecked()),
                        'ai_truncation_tail_chars': (ai_truncation_tail_spinbox, lambda x: x.value()),
                        'ai_truncation_prompt': (_ai_trunc_prompt_holder, lambda x: x[0]),
                        'ai_truncation_prompt_role': (_ai_trunc_prompt_role_holder, lambda x: x[0]),
                        'ai_truncation_api_key': (ai_key_entry, lambda x: x.text().strip()),
                        'ai_truncation_model': (ai_model_combo, lambda x: x.currentText().strip()),
                        'ai_truncation_temperature': (ai_temp_spin, lambda x: x.value()),
                        'ai_truncation_max_tokens': (ai_tokens_spin, lambda x: x.value()),
                        'ai_truncation_api_call_delay': (ai_delay_spin, lambda x: _qa_delay_values(x)['ai_truncation_api_call_delay']),
                        'ai_truncation_api_call_delay_max': (ai_delay_spin, lambda x: _qa_delay_values(x)['ai_truncation_api_call_delay_max']),
                        'ai_truncation_endpoint_url': (ai_url_entry, lambda x: x.text().strip()),
                        'ai_truncation_disable_thinking': (ai_disable_thinking_check, lambda x: x.isChecked()),
                        'check_ai_image_review': (check_ai_image_review_checkbox, lambda x: x.isChecked()),
                        'ai_image_review_redo': (ai_image_redo_checkbox, lambda x: x.isChecked()),
                        'ai_image_review_prompt': (_ai_image_prompt_holder, lambda x: x[0]),
                        'ai_image_review_picture_prompt': (_ai_image_picture_prompt_holder, lambda x: x[0]),
                        'ai_image_redo_prompt': (_ai_image_redo_prompt_holder, lambda x: x[0]),
                        'word_count_min_ratio': (ratio_min_spin, lambda x: x.currentText()),
                        'word_count_max_ratio': (ratio_max_spin, lambda x: x.currentText()),
                    }

                    failed_core_settings = []
                    for setting_name, (var_obj, converter) in core_settings_to_save.items():
                        try:
                            old_value = qa_settings.get(setting_name, '<NOT SET>')
                            new_value = converter(var_obj)
                            qa_settings[setting_name] = new_value

                            if debug_mode:
                                if old_value != new_value:
                                    self.append_log(f"🔍 [DEBUG] QA {setting_name}: '{old_value}' → '{new_value}'")
                                else:
                                    self.append_log(f"🔍 [DEBUG] QA {setting_name}: unchanged ('{new_value}')")

                        except Exception as e:
                            failed_core_settings.append(f"{setting_name} ({str(e)})")
                            if debug_mode:
                                self.append_log(f"❌ [DEBUG] Failed to save QA {setting_name}: {e}")

                    if failed_core_settings and debug_mode:
                        self.append_log(f"⚠️ [DEBUG] Failed QA core settings: {', '.join(failed_core_settings)}")

                    # Cache settings with debugging
                    if debug_mode:
                        self.append_log("🔍 [DEBUG] Saving QA cache settings...")
                    cache_settings_to_save = {
                        'cache_enabled': (cache_enabled_checkbox, lambda x: x.isChecked()),
                        'cache_auto_size': (auto_size_checkbox, lambda x: x.isChecked()),
                        'cache_show_stats': (show_stats_checkbox, lambda x: x.isChecked()),
                    }

                    failed_cache_settings = []
                    for setting_name, (var_obj, converter) in cache_settings_to_save.items():
                        try:
                            old_value = qa_settings.get(setting_name, '<NOT SET>')
                            new_value = converter(var_obj)
                            qa_settings[setting_name] = new_value

                            if debug_mode:
                                if old_value != new_value:
                                    self.append_log(f"🔍 [DEBUG] QA {setting_name}: '{old_value}' → '{new_value}'")
                                else:
                                    self.append_log(f"🔍 [DEBUG] QA {setting_name}: unchanged ('{new_value}')")
                        except Exception as e:
                            failed_cache_settings.append(f"{setting_name} ({str(e)})")
                            if debug_mode:
                                self.append_log(f"❌ [DEBUG] Failed to save QA {setting_name}: {e}")

                    # Save individual cache sizes with debugging
                    saved_cache_vars = []
                    failed_cache_vars = []
                    for cache_name, cache_spinbox in cache_spinboxes.items():
                        try:
                            cache_key = f'cache_{cache_name}'
                            old_value = qa_settings.get(cache_key, '<NOT SET>')
                            new_value = cache_spinbox.value()
                            qa_settings[cache_key] = new_value
                            saved_cache_vars.append(cache_name)

                            if debug_mode and old_value != new_value:
                                self.append_log(f"🔍 [DEBUG] QA {cache_key}: '{old_value}' → '{new_value}'")
                        except Exception as e:
                            failed_cache_vars.append(f"{cache_name} ({str(e)})")
                            if debug_mode:
                                self.append_log(f"❌ [DEBUG] Failed to save QA cache_{cache_name}: {e}")

                    if debug_mode:
                        if saved_cache_vars:
                            self.append_log(f"🔍 [DEBUG] Saved {len(saved_cache_vars)} cache settings: {', '.join(saved_cache_vars)}")
                        if failed_cache_vars:
                            self.append_log(f"⚠️ [DEBUG] Failed cache settings: {', '.join(failed_cache_vars)}")
                    # Save the thread-vs-process executor toggle so scan_html_folder
                    # can pick it up without relying on env vars (env may be stripped
                    # by subprocess isolation in some runs).
                    try:
                        qa_settings['use_thread_executor'] = bool(use_threads_checkbox.isChecked())
                        if debug_mode:
                            self.append_log(
                                f"🔍 [DEBUG] QA use_thread_executor: {qa_settings['use_thread_executor']}"
                            )
                    except Exception as _e:
                        if debug_mode:
                            self.append_log(f"❌ [DEBUG] Failed to save use_thread_executor: {_e}")

                    # Save word count multipliers
                    try:
                        # Save auto toggle state
                        use_auto = auto_multipliers_checkbox.isChecked()
                        qa_settings['use_auto_multipliers'] = use_auto

                        # If auto is enabled, use default values; otherwise use slider values
                        if use_auto:
                            wc_mults = dict(default_wordcount_defaults)
                            if debug_mode:
                                self.append_log("🔍 [DEBUG] Using default word count multipliers (auto mode)")
                        else:
                            wc_mults = {}
                            for lang_key, widget in word_multiplier_sliders.items():
                                if lang_key.endswith('__spin'):
                                    base_key = lang_key[:-6]
                                    wc_mults[base_key] = widget.value() / 100.0
                                elif f"{lang_key}__spin" not in word_multiplier_sliders:
                                    wc_mults[lang_key] = widget.value() / 100.0
                            if debug_mode:
                                self.append_log("🔍 [DEBUG] Using custom word count multipliers (manual mode)")

                        qa_settings['word_count_multipliers'] = wc_mults
                    except Exception as e:
                        if debug_mode:
                            self.append_log(f"❌ [DEBUG] Failed to save word count multipliers: {e}")

                    # AI Hunter config with debugging
                    if debug_mode:
                        self.append_log("🔍 [DEBUG] Saving AI Hunter config...")
                    try:
                        if 'ai_hunter_config' not in self.config:
                            self.config['ai_hunter_config'] = {}
                            if debug_mode:
                                self.append_log("🔍 [DEBUG] Created new ai_hunter_config section")

                        old_workers = self.config['ai_hunter_config'].get('ai_hunter_max_workers', '<NOT SET>')
                        new_workers = ai_hunter_workers_spinbox.value()
                        self.config['ai_hunter_config']['ai_hunter_max_workers'] = new_workers

                        if debug_mode:
                            if old_workers != new_workers:
                                self.append_log(f"🔍 [DEBUG] AI Hunter max_workers: '{old_workers}' → '{new_workers}'")
                            else:
                                self.append_log(f"🔍 [DEBUG] AI Hunter max_workers: unchanged ('{new_workers}')")

                    except Exception as e:
                        if debug_mode:
                            self.append_log(f"❌ [DEBUG] Failed to save AI Hunter config: {e}")

                    # Save to main config with debugging
                    if debug_mode:
                        self.append_log("🔍 [DEBUG] Saving QA settings to main config...")
                    try:
                        old_qa_config = dict(self.config.get('qa_scanner_settings', {}) or {})
                        # Merge into the LIVE config dict instead of replacing the
                        # object reference. Replacing it created divergent copies:
                        # the scan mode-selection handler keeps a separate snapshot
                        # (_qa_settings_ref) and could clobber values just saved here
                        # (e.g. excluded_characters). Merging keeps a single source
                        # of truth so saves persist consistently.
                        live_qa = self.config.setdefault('qa_scanner_settings', {})
                        live_qa.update(qa_settings)

                        if debug_mode:
                            # Count changed settings
                            changed_settings = []
                            for key, new_value in qa_settings.items():
                                if old_qa_config.get(key) != new_value:
                                    changed_settings.append(key)

                            if changed_settings:
                                self.append_log(f"🔍 [DEBUG] Changed {len(changed_settings)} QA settings: {', '.join(changed_settings[:5])}{'...' if len(changed_settings) > 5 else ''}")
                            else:
                                self.append_log("🔍 [DEBUG] No QA settings changed")

                    except Exception as e:
                        if debug_mode:
                            self.append_log(f"❌ [DEBUG] Failed to update main config: {e}")

                    # Sync target language with the main translation UI so all
                    # dropdowns stay in sync.
                    try:
                        display_lang = target_language_combo.currentText().strip()
                        if display_lang and hasattr(self, 'update_target_language'):
                            self.update_target_language(display_lang)
                    except Exception as e:
                        if debug_mode:
                            self.append_log(f"⚠️ [DEBUG] Failed to sync target language with main UI: {e}")

                    # Environment variables setup for QA Scanner
                    if debug_mode:
                        self.append_log("🔍 [DEBUG] Setting QA Scanner environment variables...")
                    qa_env_vars_set = []

                    try:
                        # QA Scanner environment variables
                        qa_env_mappings = [
                            ('QA_FOREIGN_CHAR_THRESHOLD', str(qa_settings.get('foreign_char_threshold', 0))),
                            ('QA_TARGET_LANGUAGE', qa_settings.get('target_language', 'english')),
                            ('QA_WHITELIST_EMOTICON_PATTERNS', '1' if qa_settings.get('whitelist_emoticon_patterns', False) else '0'),
                            ('QA_EXCLUDE_RUBY_TAGS', '1' if qa_settings.get('exclude_ruby_tags', False) else '0'),
                            ('QA_EMOTICON_PATTERNS_JSON', json.dumps(qa_settings.get('emoticon_patterns', DEFAULT_EMOTICON_PATTERNS), ensure_ascii=False)),
                            ('QA_EMOTICON_PATTERNS_ARE_REGEX', '1' if qa_settings.get('emoticon_patterns_are_regex', False) else '0'),
                            ('QA_CHECK_ENCODING', '1' if qa_settings.get('check_encoding_issues', False) else '0'),
                            ('QA_CHECK_REPETITION', '1' if qa_settings.get('check_repetition', True) else '0'),
                            ('QA_CHECK_ARTIFACTS', '1' if qa_settings.get('check_translation_artifacts', False) else '0'),
                            ('QA_CHECK_AI_ARTIFACTS', '1' if qa_settings.get('check_ai_artifacts', False) else '0'),
                            ('QA_AI_ARTIFACT_PATTERNS_JSON', json.dumps(qa_settings.get('ai_artifact_patterns', DEFAULT_AI_ARTIFACT_PATTERNS))),
                            ('QA_AI_ARTIFACT_PATTERNS_ARE_REGEX', '1' if qa_settings.get('ai_artifact_patterns_are_regex', False) else '0'),
                            ('QA_CHECK_AI_THINKING_PREAMBLE', '1' if qa_settings.get('check_ai_thinking_preamble', False) else '0'),
                            ('QA_AI_THINKING_PREAMBLE_PATTERNS_JSON', json.dumps(qa_settings.get('ai_thinking_preamble_patterns', DEFAULT_AI_THINKING_PREAMBLE_PATTERNS))),
                            ('QA_AI_THINKING_PREAMBLE_PATTERNS_ARE_REGEX', '1' if qa_settings.get('ai_thinking_preamble_patterns_are_regex', False) else '0'),
                            ('QA_AI_THINKING_PREAMBLE_SAMPLE_SIZE', str(qa_settings.get('ai_thinking_preamble_sample_size', 500))),
                            ('QA_CHECK_GLOSSARY_LEAKAGE', '1' if qa_settings.get('check_glossary_leakage', True) else '0'),
                            ('QA_CHECK_GLOSSARY_NAMES', '1' if qa_settings.get('check_glossary_names', False) else '0'),
                            ('QA_CHECK_MISSING_IMAGES', '1' if qa_settings.get('check_missing_images', True) else '0'),
                            ('QA_CHECK_LINK_TARGETS', '1' if qa_settings.get('check_link_targets', False) else '0'),
                            ('QA_AUTO_REPAIR_IMAGE_LINKS', '1' if qa_settings.get('auto_repair_image_links', False) else '0'),
                            ('QA_MIN_FILE_LENGTH', str(qa_settings.get('min_file_length', 0))),
                            ('QA_MIN_DUPLICATE_WORD_COUNT', str(qa_settings.get('min_duplicate_word_count', 500))),
                            ('QA_REPORT_FORMAT', qa_settings.get('report_format', 'detailed')),
                            ('QA_AUTO_SAVE_REPORT', '1' if qa_settings.get('auto_save_report', True) else '0'),
                            ('QA_CACHE_ENABLED', '1' if qa_settings.get('cache_enabled', True) else '0'),
                            ('QA_SDLXLIFF_TAG_RETENTION_THRESHOLD', str(qa_settings.get('sdlxliff_tag_retention_threshold', 0.9))),
                            ('QA_SDLXLIFF_TAG_SURPLUS_TOLERANCE', str(qa_settings.get('sdlxliff_tag_surplus_tolerance', 0.05))),
                            ('QA_SDLXLIFF_MIN_SOURCE_PARAGRAPH_TAGS', str(qa_settings.get('sdlxliff_min_source_paragraph_tags', 20))),
                            # Thread-vs-process executor for the scan
                            ('QA_USE_THREAD_EXECUTOR', '1' if qa_settings.get('use_thread_executor', False) else '0'),
                            ('AI_HUNTER_MAX_WORKERS', str(self.config.get('ai_hunter_config', {}).get('ai_hunter_max_workers', max(1, (os.cpu_count() or 4) // 2)))),
                            # Counting mode: set env vars based on selection
                            ('QA_USE_WORD_COUNT', '1' if qa_settings.get('counting_mode') == 'word' else '0'),
                            ('QA_EXACT_CHAR_COUNT', '1' if qa_settings.get('counting_mode') == 'exact' else '0'),
                            ('QA_CHECK_SILENT_TRUNCATION', '1' if qa_settings.get('check_silent_truncation', False) else '0'),
                            ('QA_CHECK_POTENTIAL_TRUNCATION', '1' if qa_settings.get('check_potential_truncation', False) else '0'),
                            ('QA_CHECK_AI_TRUNCATION_DETECTION', '1' if qa_settings.get('check_ai_truncation_detection', False) else '0'),
                            ('QA_CHECK_WORD_COUNT_RATIO', '1' if qa_settings.get('check_word_count_ratio', True) else '0'),
                            ('QA_CHECK_MISSING_BEAUTIFULSOUP_TAGS', '1' if qa_settings.get('check_missing_beautifulsoup_tags', True) else '0'),
                        ]

                        # CRITICAL: refresh the JSON snapshot too. The
                        # post-translation scanning phase and worker-side
                        # multipass scans load settings from
                        # QA_SCANNER_SETTINGS_JSON *first* and only fall
                        # back to the per-key env vars above when it is
                        # absent — a stale snapshot kept running checks
                        # (e.g. AI truncation detection) the user had just
                        # toggled off in this dialog.
                        try:
                            qa_env_mappings.append(
                                ('QA_SCANNER_SETTINGS_JSON', self._get_qa_scanner_settings_json()))
                        except Exception:
                            try:
                                qa_env_mappings.append(
                                    ('QA_SCANNER_SETTINGS_JSON', json.dumps(qa_settings, ensure_ascii=False)))
                            except Exception:
                                pass

                        for env_key, env_value in qa_env_mappings:
                            try:
                                old_value = os.environ.get(env_key, '<NOT SET>')
                                os.environ[env_key] = str(env_value)
                                new_value = os.environ[env_key]
                                qa_env_vars_set.append(env_key)

                                if debug_mode:
                                    if old_value != new_value:
                                        self.append_log(f"🔍 [DEBUG] ENV {env_key}: '{old_value}' → '{new_value}'")
                                    else:
                                        self.append_log(f"🔍 [DEBUG] ENV {env_key}: unchanged ('{new_value}')")

                            except Exception as e:
                                if debug_mode:
                                    self.append_log(f"❌ [DEBUG] Failed to set {env_key}: {e}")

                        if debug_mode:
                            self.append_log(f"🔍 [DEBUG] Successfully set {len(qa_env_vars_set)} QA environment variables")

                    except Exception as e:
                        if debug_mode:
                            self.append_log(f"❌ [DEBUG] QA environment variable setup failed: {e}")
                            import traceback
                            self.append_log(f"❌ [DEBUG] Traceback: {traceback.format_exc()}")

                    # Call save_config with show_message=False to avoid the error
                    if debug_mode:
                        self.append_log("🔍 [DEBUG] Calling main save_config method...")
                    try:
                        self.save_config(show_message=False)
                        if debug_mode:
                            self.append_log("🔍 [DEBUG] Main save_config completed successfully")
                    except Exception as e:
                        if debug_mode:
                            self.append_log(f"❌ [DEBUG] Main save_config failed: {e}")
                        raise

                    # Final QA environment variable verification
                    if debug_mode:
                        self.append_log("🔍 [DEBUG] Final QA environment variable check:")
                        critical_qa_vars = ['QA_FOREIGN_CHAR_THRESHOLD', 'QA_TARGET_LANGUAGE', 'QA_REPORT_FORMAT', 'AI_HUNTER_MAX_WORKERS']
                        for var in critical_qa_vars:
                            value = os.environ.get(var, '<NOT SET>')
                            if value == '<NOT SET>' or not value:
                                self.append_log(f"❌ [DEBUG] CRITICAL QA: {var} is not set or empty!")
                            else:
                                self.append_log(f"✅ [DEBUG] QA {var}: {value}")

                    self.append_log("✅ QA Scanner settings saved successfully")
                    dialog._cleanup_scrolling()  # Clean up scrolling bindings
                    dialog.hide()

                except Exception as e:
                    # Get debug_mode again in case of early exception
                    debug_mode = self.config.get('show_debug_buttons', False)
                    if debug_mode:
                        self.append_log(f"❌ [DEBUG] QA save_settings full exception: {str(e)}")
                        import traceback
                        self.append_log(f"❌ [DEBUG] QA save_settings traceback: {traceback.format_exc()}")
                    self.append_log(f"❌ Error saving QA settings: {str(e)}")
                    QMessageBox.critical(dialog, "Error", f"Failed to save settings: {str(e)}")

            def _refresh_qa_widgets_from_config():
                """Re-apply ALL current saved settings to the dialog widgets.

                The dialog is cached/prewarmed and built only once, so reopening it
                via the early-return path never re-reads config. Without this the
                dialog showed stale widget state ("settings not initialized") and a
                subsequent Save could write the stale values back. This mirrors the
                full save_settings mapping in reverse so every control reflects what
                is actually persisted. Each access is guarded so a missing/renamed
                widget never breaks the rest of the refresh.
                """
                s = self.config.get('qa_scanner_settings', {}) or {}

                def _apply(getter):
                    try:
                        getter()
                    except Exception:
                        pass

                def _set_value(widget, value):
                    if widget is None:
                        return
                    if hasattr(widget, 'setChecked'):
                        widget.setChecked(bool(value))
                    elif hasattr(widget, 'setPlainText'):
                        widget.setPlainText('' if value is None else str(value))
                    elif hasattr(widget, 'setValue'):
                        widget.setValue(value)
                    elif hasattr(widget, 'setCurrentText'):
                        widget.setCurrentText('' if value is None else str(value))
                    elif hasattr(widget, 'setText'):
                        widget.setText('' if value is None else str(value))

                # --- Simple widgets: (config_key, widget, default) ---
                # Mirrors core_settings_to_save / cache_settings_to_save in reverse.
                simple = (
                    ('foreign_char_threshold', threshold_spinbox, 0),
                    ('excluded_characters', excluded_text, ''),
                    ('whitelist_emoticon_patterns', whitelist_emoticon_patterns_checkbox, False),
                    ('exclude_ruby_tags', exclude_ruby_tags_checkbox, False),
                    ('target_language', target_language_combo, 'english'),
                    ('source_language', source_lang_combo, 'auto'),
                    ('check_encoding_issues', check_encoding_checkbox, False),
                    ('check_repetition', check_repetition_checkbox, True),
                    ('check_translation_artifacts', check_artifacts_checkbox, True),
                    ('check_ai_artifacts', check_ai_artifacts_checkbox, False),
                    ('check_ai_thinking_preamble', check_ai_thinking_preamble_checkbox, False),
                    ('check_punctuation_mismatch', check_punctuation_checkbox, False),
                    ('punctuation_loss_threshold', punct_threshold_spinbox, 49),
                    ('flag_excess_punctuation', excess_punct_checkbox, False),
                    ('excess_punctuation_threshold', excess_threshold_spinbox, 49),
                    ('check_quotation_mismatch', check_quotation_checkbox, False),
                    ('ignore_excess_quotation_marks', ignore_excess_quotation_checkbox, False),
                    ('only_check_incomplete_quotations', only_check_incomplete_quotations_checkbox, False),
                    ('ignore_consecutive_missing_quotations', ignore_consecutive_quotations_checkbox, False),
                    ('skip_stylistic_single_quotes', skip_stylistic_single_quotes_checkbox, False),
                    ('include_square_brackets_as_quotations', include_square_brackets_checkbox, False),
                    ('check_glossary_leakage', check_glossary_checkbox, True),
                    ('check_glossary_names', check_glossary_names_checkbox, False),
                    ('check_potential_truncation', check_potential_truncation_checkbox, False),
                    ('check_missing_images', check_missing_images_checkbox, True),
                    ('check_link_targets', check_link_targets_checkbox, False),
                    ('auto_repair_image_links', auto_repair_image_links_checkbox, False),
                    ('min_file_length', min_length_spinbox, 0),
                    ('min_duplicate_word_count', min_dup_words_spinbox, 500),
                    ('min_text_length_for_spacing', min_spacing_text_spinbox, 0),
                    ('auto_save_report', auto_save_checkbox, True),
                    ('check_word_count_ratio', check_word_count_checkbox, True),
                    ('check_multiple_headers', check_multiple_headers_checkbox, True),
                    ('warn_name_mismatch', warn_mismatch_checkbox, True),
                    ('check_missing_html_tag', check_missing_html_tag_checkbox, True),
                    ('check_missing_beautifulsoup_tags', check_missing_beautifulsoup_tags_checkbox, True),
                    ('sdlxliff_min_source_paragraph_tags', sdlxliff_min_source_paragraph_spinbox, 20),
                    ('check_body_tag', check_body_tag_checkbox, False),
                    ('check_missing_header_tags', check_missing_header_tags_checkbox, True),
                    ('check_all_text_in_header', check_all_text_in_header_checkbox, True),
                    ('check_invalid_tag_mismatch', check_invalid_tag_mismatch_checkbox, False),
                    ('check_invalid_nesting', check_invalid_nesting_checkbox, False),
                    ('check_missing_tag_bracket', check_missing_tag_bracket_checkbox, True),
                    ('check_silent_truncation', check_truncation_checkbox, False),
                    ('truncation_cheap_threshold', truncation_cheap_slider, 12),
                    ('truncation_borderline_score', truncation_borderline_slider, 40),
                    ('truncation_length_threshold', truncation_length_slider, 30),
                    ('truncation_embed_threshold', truncation_embed_slider, 30),
                    ('check_ai_truncation_detection', check_ai_truncation_checkbox, False),
                    ('ai_truncation_tail_chars', ai_truncation_tail_spinbox, 400),
                    ('ai_truncation_api_key', ai_key_entry, ''),
                    ('ai_truncation_model', ai_model_combo, ''),
                    ('ai_truncation_temperature', ai_temp_spin, 0.0),
                    ('ai_truncation_max_tokens', ai_tokens_spin, 0),
                    ('ai_truncation_endpoint_url', ai_url_entry, ''),
                    ('ai_truncation_disable_thinking', ai_disable_thinking_check, False),
                    ('check_ai_image_review', check_ai_image_review_checkbox, False),
                    ('ai_image_review_redo', ai_image_redo_checkbox, True),
                    ('word_count_min_ratio', ratio_min_spin, 'Auto'),
                    ('word_count_max_ratio', ratio_max_spin, 'Auto'),
                    ('cache_enabled', cache_enabled_checkbox, True),
                    ('cache_auto_size', auto_size_checkbox, False),
                    ('cache_show_stats', show_stats_checkbox, False),
                    ('use_thread_executor', use_threads_checkbox, False),
                    ('use_auto_multipliers', auto_multipliers_checkbox, True),
                )
                for key, widget, default in simple:
                    _apply(lambda k=key, w=widget, d=default: _set_value(w, s.get(k, d)))
                # the AI truncation API call delay field: '5', a range '5-7', or -1 (global)
                _apply(lambda: ai_delay_spin.setText(delay_field_text(
                    {'ai_truncation_api_call_delay': s.get('ai_truncation_api_call_delay', 0),
                     'ai_truncation_api_call_delay_max': s.get('ai_truncation_api_call_delay_max', '')},
                    'ai_truncation_api_call_delay', inherit=-1.0)))

                ai_artifact_patterns_holder[0] = list(
                    s.get(
                        'ai_artifact_patterns',
                        DEFAULT_AI_ARTIFACT_PATTERNS,
                    )
                )
                ai_artifact_regex_holder[0] = bool(
                    s.get('ai_artifact_patterns_are_regex', False)
                )

                emoticon_patterns_holder[0] = list(
                    s.get('emoticon_patterns', DEFAULT_EMOTICON_PATTERNS)
                )
                emoticon_patterns_regex_holder[0] = bool(
                    s.get('emoticon_patterns_are_regex', False)
                )

                ai_thinking_preamble_patterns_holder[0] = list(
                    s.get(
                        'ai_thinking_preamble_patterns',
                        DEFAULT_AI_THINKING_PREAMBLE_PATTERNS,
                    )
                )
                ai_thinking_preamble_regex_holder[0] = bool(
                    s.get('ai_thinking_preamble_patterns_are_regex', False)
                )
                ai_thinking_preamble_sample_size_holder[0] = int(
                    s.get('ai_thinking_preamble_sample_size', 500)
                )

                # --- Report format radio group ---
                def _set_report_format():
                    target = s.get('report_format', 'detailed')
                    for rb, value in format_radio_buttons:
                        rb.setChecked(value == target)
                _apply(_set_report_format)

                # --- Counting mode combo (stored as currentData) ---
                def _set_counting_mode():
                    idx = counting_mode_combo.findData(s.get('counting_mode', 'exact'))
                    if idx >= 0:
                        counting_mode_combo.setCurrentIndex(idx)
                _apply(_set_counting_mode)

                # --- SDLXLIFF retention threshold: stored as decimal, widget is percent ---
                def _set_sdlxliff_tag_retention_threshold():
                    val = s.get('sdlxliff_tag_retention_threshold', 0.9)
                    sdlxliff_tag_retention_spinbox.setValue(int(round(float(val) * 100)))
                _apply(_set_sdlxliff_tag_retention_threshold)

                def _set_sdlxliff_tag_surplus_tolerance():
                    val = s.get('sdlxliff_tag_surplus_tolerance', 0.05)
                    sdlxliff_tag_surplus_spinbox.setValue(int(round(float(val) * 100)))
                _apply(_set_sdlxliff_tag_surplus_tolerance)

                # --- AI truncation prompt holders (edited via sub-dialog) ---
                _apply(lambda: _ai_trunc_prompt_holder.__setitem__(
                    0, s.get('ai_truncation_prompt', _ai_trunc_prompt_holder[0])))
                _apply(lambda: _ai_trunc_prompt_role_holder.__setitem__(
                    0, s.get('ai_truncation_prompt_role', _ai_trunc_prompt_role_holder[0])))
                # --- AI image review prompt holders (edited via sub-dialogs) ---
                for _holder, _key in ((_ai_image_prompt_holder, 'ai_image_review_prompt'),
                                      (_ai_image_picture_prompt_holder, 'ai_image_review_picture_prompt'),
                                      (_ai_image_redo_prompt_holder, 'ai_image_redo_prompt')):
                    _apply(lambda h=_holder, k=_key: h.__setitem__(0, s.get(k, h[0])))

                # --- Per-cache size spinboxes ---
                def _set_cache_sizes():
                    for cache_name, spinbox in cache_spinboxes.items():
                        v = s.get(f'cache_{cache_name}', None)
                        if v is not None:
                            try:
                                spinbox.setValue(v)
                            except Exception:
                                pass
                _apply(_set_cache_sizes)

                # --- Word count multipliers (stored as multiplier, widget *100) ---
                def _set_word_multipliers():
                    wc = s.get('word_count_multipliers', {}) or {}
                    for lang_key, widget in word_multiplier_sliders.items():
                        if lang_key.endswith('__spin'):
                            base_key = lang_key[:-6]
                            val = wc.get(base_key, default_wordcount_defaults.get(base_key, 1.0))
                            widget.setValue(int(val * 100))
                        elif f"{lang_key}__spin" not in word_multiplier_sliders:
                            val = wc.get(lang_key, default_wordcount_defaults.get(lang_key, 1.0))
                            widget.setValue(int(val * 100))
                _apply(_set_word_multipliers)

                # --- AI Hunter max workers (lives under ai_hunter_config) ---
                def _set_ai_hunter_workers():
                    default_workers = max(1, (os.cpu_count() or 4) // 2)
                    workers = self.config.get('ai_hunter_config', {}).get(
                        'ai_hunter_max_workers', default_workers)
                    ai_hunter_workers_spinbox.setValue(workers)
                _apply(_set_ai_hunter_workers)

            try:
                dialog._refresh_qa_widgets = _refresh_qa_widgets_from_config
            except Exception:
                pass

            def reset_defaults():
                """Reset to default settings"""
                confirm_box = QMessageBox(dialog)
                confirm_box.setIcon(QMessageBox.Question)
                confirm_box.setWindowTitle("Reset to Defaults")
                confirm_box.setText(
                    "Are you sure you want to reset all settings to defaults?"
                )
                confirm_box.setInformativeText(
                    "Your excluded characters list will be preserved."
                )
                confirm_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
                confirm_box.setDefaultButton(QMessageBox.No)
                button_box = confirm_box.findChild(QDialogButtonBox)
                if button_box is not None:
                    button_box.setCenterButtons(True)
                    if button_box.layout() is not None:
                        button_box.layout().setSpacing(24)
                for standard_button in (QMessageBox.Yes, QMessageBox.No):
                    button = confirm_box.button(standard_button)
                    if button is not None:
                        button.setMinimumWidth(110)
                result = confirm_box.exec()
                if result == QMessageBox.Yes:
                    # Save current excluded characters before reset
                    saved_excluded_chars = excluded_text.toPlainText()

                    # Foreign character / language defaults
                    threshold_spinbox.setValue(0)
                    source_lang_combo.setCurrentText('Auto')
                    target_language_combo.setCurrentText('English')
                    whitelist_emoticon_patterns_checkbox.setChecked(False)
                    exclude_ruby_tags_checkbox.setChecked(False)
                    emoticon_patterns_holder[0] = list(DEFAULT_EMOTICON_PATTERNS)
                    emoticon_patterns_regex_holder[0] = False

                    # Detection defaults
                    check_encoding_checkbox.setChecked(False)
                    check_repetition_checkbox.setChecked(True)
                    check_artifacts_checkbox.setChecked(True)
                    check_ai_artifacts_checkbox.setChecked(False)
                    ai_artifact_patterns_holder[0] = list(
                        DEFAULT_AI_ARTIFACT_PATTERNS
                    )
                    ai_artifact_regex_holder[0] = False
                    check_ai_thinking_preamble_checkbox.setChecked(False)
                    ai_thinking_preamble_patterns_holder[0] = list(
                        DEFAULT_AI_THINKING_PREAMBLE_PATTERNS
                    )
                    ai_thinking_preamble_regex_holder[0] = False
                    ai_thinking_preamble_sample_size_holder[0] = 500
                    check_punctuation_checkbox.setChecked(False)
                    punct_threshold_spinbox.setValue(49)
                    excess_punct_checkbox.setChecked(False)
                    excess_threshold_spinbox.setValue(49)
                    check_quotation_checkbox.setChecked(False)
                    ignore_excess_quotation_checkbox.setChecked(False)
                    only_check_incomplete_quotations_checkbox.setChecked(False)
                    ignore_consecutive_quotations_checkbox.setChecked(False)
                    skip_stylistic_single_quotes_checkbox.setChecked(False)
                    include_square_brackets_checkbox.setChecked(False)

                    # Word count analysis defaults
                    check_word_count_checkbox.setChecked(True)
                    try:
                        idx = counting_mode_combo.findData('exact')
                        counting_mode_combo.setCurrentIndex(idx if idx >= 0 else 1)
                    except Exception:
                        pass
                    ratio_min_spin.setCurrentText('Auto')
                    ratio_max_spin.setCurrentText('Auto')

                    # Reset auto multipliers checkbox to default (enabled)
                    auto_multipliers_checkbox.setChecked(True)

                    # Reset word count multipliers to defaults
                    for lang_key, widget in word_multiplier_sliders.items():
                        if lang_key.endswith('__spin'):
                            base_key = lang_key[:-6]
                            default_val = default_wordcount_defaults.get(base_key, 1.0)
                            widget.setValue(int(default_val * 100))
                        elif f"{lang_key}__spin" not in word_multiplier_sliders:
                            default_val = default_wordcount_defaults.get(lang_key, 1.0)
                            widget.setValue(int(default_val * 100))

                    check_glossary_checkbox.setChecked(True)
                    check_potential_truncation_checkbox.setChecked(False)
                    check_missing_images_checkbox.setChecked(True)
                    check_link_targets_checkbox.setChecked(False)
                    auto_repair_image_links_checkbox.setChecked(False)
                    min_length_spinbox.setValue(0)
                    # Set 'detailed' radio button as checked
                    for rb, value in format_radio_buttons:
                        rb.setChecked(value == 'detailed')
                    auto_save_checkbox.setChecked(True)
                    check_multiple_headers_checkbox.setChecked(True)
                    warn_mismatch_checkbox.setChecked(True)
                    check_missing_html_tag_checkbox.setChecked(True)
                    check_missing_beautifulsoup_tags_checkbox.setChecked(True)
                    sdlxliff_tag_retention_spinbox.setValue(90)
                    sdlxliff_tag_surplus_spinbox.setValue(5)
                    sdlxliff_min_source_paragraph_spinbox.setValue(20)
                    check_missing_header_tags_checkbox.setChecked(True)
                    check_all_text_in_header_checkbox.setChecked(True)
                    check_invalid_tag_mismatch_checkbox.setChecked(False)
                    check_invalid_nesting_checkbox.setChecked(False)
                    check_missing_tag_bracket_checkbox.setChecked(True)
                    check_truncation_checkbox.setChecked(False)
                    truncation_cheap_slider.setValue(12)
                    truncation_borderline_slider.setValue(40)
                    truncation_length_slider.setValue(30)
                    truncation_embed_slider.setValue(30)
                    check_ai_truncation_checkbox.setChecked(False)
                    ai_truncation_tail_spinbox.setValue(400)
                    _ai_trunc_prompt_holder[0] = _ai_trunc_default_prompt
                    _ai_trunc_prompt_role_holder[0] = 'system'
                    check_ai_image_review_checkbox.setChecked(False)
                    ai_image_redo_checkbox.setChecked(True)
                    _ai_image_prompt_holder[0] = _ai_image_default_prompt
                    _ai_image_picture_prompt_holder[0] = _ai_image_picture_default_prompt
                    _ai_image_redo_prompt_holder[0] = _ai_image_redo_default_prompt
                    ai_key_entry.setText('')
                    ai_model_combo.setCurrentText('')
                    ai_temp_spin.setValue(0.0)
                    ai_tokens_spin.setValue(2000)
                    ai_url_entry.setText('')

                    # Reset cache settings
                    cache_enabled_checkbox.setChecked(True)
                    auto_size_checkbox.setChecked(False)
                    show_stats_checkbox.setChecked(False)

                    # Thread-vs-process executor toggle resets to OFF
                    # (ProcessPoolExecutor is the historical default and is
                    # optimal for .exe builds; users running from source can
                    # re-enable threads manually).
                    use_threads_checkbox.setChecked(False)

                    # Reset cache sizes to defaults
                    for cache_name, default_value in cache_defaults.items():
                        cache_spinboxes[cache_name].setValue(default_value)

                    ai_hunter_workers_spinbox.setValue(1)

                    # Restore excluded characters (per confirmation text)
                    excluded_text.setPlainText(saved_excluded_chars)

            scroll_layout.addStretch()

            # Add a dummy _cleanup_scrolling method for compatibility
            dialog._cleanup_scrolling = lambda: None

            def hide_qa_settings_dialog():
                try:
                    dialog._cleanup_scrolling()
                except Exception:
                    pass
                try:
                    dialog.setResult(QDialog.Rejected)
                except Exception:
                    pass
                dialog.hide()

            # Create fixed bottom button section (outside scroll area)
            button_widget = QWidget()
            button_layout = QHBoxLayout(button_widget)
            button_layout.setContentsMargins(20, 15, 20, 15)

            save_btn = QPushButton("Save Settings")
            save_btn.setMinimumWidth(120)
            save_btn.setStyleSheet("background-color: #28a745; color: white; padding: 8px; font-weight: bold;")
            save_btn.clicked.connect(save_settings)
            button_layout.addWidget(save_btn)

            cancel_btn = QPushButton("Cancel")
            cancel_btn.setMinimumWidth(120)
            cancel_btn.setStyleSheet("background-color: #6c757d; color: white; padding: 8px;")
            cancel_btn.clicked.connect(hide_qa_settings_dialog)
            button_layout.addWidget(cancel_btn)

            reset_btn = QPushButton("Reset to Default")
            reset_btn.setMinimumWidth(120)
            reset_btn.setStyleSheet("background-color: #ffc107; color: black; padding: 8px;")
            reset_btn.clicked.connect(reset_defaults)
            button_layout.addWidget(reset_btn)

            # Add button widget to main layout (not scroll layout)
            main_layout.addWidget(button_widget)

            # Show the dialog (PySide6 handles sizing automatically)
            # Note: The dialog size is already set in the constructor (800x600)

            # Handle window close - hide instead of destroying so reopen is instant
            def handle_close_event(event):
                try:
                    event.ignore()
                    hide_qa_settings_dialog()
                except Exception:
                    dialog.hide()
            dialog.closeEvent = handle_close_event
            try:
                dialog.destroyed.connect(
                    lambda *_: setattr(self, '_qa_settings_refresh_source_status', None)
                )
            except Exception:
                pass

            if not show:
                _prewarm_dialog_offscreen(dialog)
                return dialog
            dialog.setAttribute(Qt.WA_DontShowOnScreen, False)

            if dialog.isVisible():
                try:
                    dialog.raise_()
                    dialog.activateWindow()
                except Exception:
                    pass
                return dialog

            # Show the dialog with fade animation and keep it alive for reuse
            try:
                from dialog_animations import show_dialog_with_fade
                show_dialog_with_fade(dialog, duration=250)
            except Exception:
                dialog.show()
            return dialog



        dialog._qa_settings_stream_builder = _build_settings_dialog_stream()
        dialog._qa_settings_stream_loading = True
        if show:
            QTimer.singleShot(25, _run_settings_stream_step)
        else:
            _prewarm_app = QApplication.instance()
            while getattr(dialog, '_qa_settings_stream_builder', None) is not None:
                _run_settings_stream_step(schedule_next=False)
                # Pump event loop between steps so the main GUI stays responsive
                if _prewarm_app is not None:
                    _prewarm_app.processEvents(QEventLoop.ExcludeUserInputEvents)
        return dialog
def show_custom_detection_dialog(parent=None):
    """
    Standalone function to show the custom detection settings dialog.
    Returns a dictionary with the settings if user confirms, None if cancelled.

    This function can be called from anywhere, including scan_html_folder.py
    """
    from PySide6.QtWidgets import (QApplication, QDialog, QWidget, QLabel, QPushButton,
                                   QVBoxLayout, QHBoxLayout, QScrollArea, QGroupBox,
                                   QCheckBox, QSpinBox, QSlider, QMessageBox, QSizePolicy)
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont, QIcon
    import os

    # Create dialog
    custom_dialog = QDialog(parent)
    custom_dialog.setWindowTitle("Custom Mode Settings")
    custom_dialog.setModal(True)

    # Set dialog size
    screen = QApplication.primaryScreen().geometry()
    custom_width = int(screen.width() * 0.51)
    custom_height = int(screen.height() * 0.60)
    custom_dialog.resize(custom_width, custom_height)

    # Set window icon
    try:
        # Try to find the icon in common locations
        possible_paths = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Halgakos.ico'),
            os.path.join(os.getcwd(), 'Halgakos.ico'),
        ]
        for ico_path in possible_paths:
            if os.path.isfile(ico_path):
                custom_dialog.setWindowIcon(QIcon(ico_path))
                break
    except Exception:
        pass

    # Main layout
    dialog_layout = QVBoxLayout(custom_dialog)

    # Scroll area
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

    # Scrollable content widget
    scroll_widget = QWidget()
    scroll_layout = QVBoxLayout(scroll_widget)
    scroll.setWidget(scroll_widget)
    dialog_layout.addWidget(scroll)

    # Default settings
    default_settings = {
        'text_similarity': 85,
        'semantic_analysis': 80,
        'structural_patterns': 90,
        'word_overlap': 75,
        'minhash_similarity': 80,
        'consecutive_chapters': 2,
        'check_all_pairs': False,
        'sample_size': 3000,
        'min_text_length': 500,
        'min_duplicate_word_count': 500
    }

    # Store widget references
    custom_widgets = {}

    # Title
    title_label = QLabel("Configure Custom Detection Settings")
    title_label.setFont(QFont('Arial', 20, QFont.Bold))
    title_label.setAlignment(Qt.AlignCenter)
    scroll_layout.addWidget(title_label)
    scroll_layout.addSpacing(20)

    # Detection Thresholds Section
    threshold_group = QGroupBox("Detection Thresholds (%)")
    threshold_group.setFont(QFont('Arial', 12, QFont.Bold))
    threshold_layout = QVBoxLayout(threshold_group)
    threshold_layout.setContentsMargins(25, 25, 25, 25)
    scroll_layout.addWidget(threshold_group)

    threshold_descriptions = {
        'text_similarity': ('Text Similarity', 'Character-by-character comparison'),
        'semantic_analysis': ('Semantic Analysis', 'Meaning and context matching'),
        'structural_patterns': ('Structural Patterns', 'Document structure similarity'),
        'word_overlap': ('Word Overlap', 'Common words between texts'),
        'minhash_similarity': ('MinHash Similarity', 'Fast approximate matching')
    }

    # Create percentage labels dictionary
    percentage_labels = {}

    for setting_key, (label_text, description) in threshold_descriptions.items():
        # Container for each threshold
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 8, 0, 8)

        # Left side - labels
        label_widget = QWidget()
        label_layout = QVBoxLayout(label_widget)
        label_layout.setContentsMargins(0, 0, 0, 0)

        main_label = QLabel(f"{label_text} - {description}:")
        main_label.setFont(QFont('Arial', 11))
        label_layout.addWidget(main_label)
        label_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        row_layout.addWidget(label_widget)

        # Right side - slider and percentage
        slider_widget = QWidget()
        slider_layout = QHBoxLayout(slider_widget)
        slider_layout.setContentsMargins(20, 0, 0, 0)

        # Create slider
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(10)
        slider.setMaximum(100)
        slider.setValue(custom_settings[setting_key])
        slider.setMinimumWidth(300)
        slider.wheelEvent = lambda event: event.ignore()
        slider_layout.addWidget(slider)

        # Percentage label
        percentage_label = QLabel(f"{custom_settings[setting_key]}%")
        percentage_label.setFont(QFont('Arial', 12, QFont.Bold))
        percentage_label.setMinimumWidth(50)
        percentage_label.setAlignment(Qt.AlignRight)
        slider_layout.addWidget(percentage_label)
        percentage_labels[setting_key] = percentage_label

        row_layout.addWidget(slider_widget)
        threshold_layout.addWidget(row_widget)

        # Store slider widget reference
        custom_widgets[setting_key] = slider

        # Update percentage label when slider moves
        def create_update_function(key, label, settings_dict):
            def update_percentage(value):
                settings_dict[key] = value
                label.setText(f"{value}%")
            return update_percentage

        update_func = create_update_function(setting_key, percentage_label, custom_settings)
        slider.valueChanged.connect(update_func)

    scroll_layout.addSpacing(15)

    # Processing Options Section
    options_group = QGroupBox("Processing Options")
    options_group.setFont(QFont('Arial', 12, QFont.Bold))
    options_layout = QVBoxLayout(options_group)
    options_layout.setContentsMargins(20, 20, 20, 20)
    scroll_layout.addWidget(options_group)

    # Consecutive chapters option
    consec_widget = QWidget()
    consec_layout = QHBoxLayout(consec_widget)
    consec_layout.setContentsMargins(0, 5, 0, 5)

    consec_label = QLabel("Consecutive chapters to check:")
    consec_label.setFont(QFont('Arial', 11))
    consec_layout.addWidget(consec_label)

    consec_spinbox = QSpinBox()
    consec_spinbox.setMinimum(1)
    consec_spinbox.setMaximum(10)
    consec_spinbox.setValue(custom_settings['consecutive_chapters'])
    consec_spinbox.setMinimumWidth(100)
    consec_spinbox.wheelEvent = lambda event: event.ignore()
    consec_layout.addWidget(consec_spinbox)
    consec_layout.addStretch()
    options_layout.addWidget(consec_widget)
    custom_widgets['consecutive_chapters'] = consec_spinbox

    # Sample size option
    sample_widget = QWidget()
    sample_layout = QHBoxLayout(sample_widget)
    sample_layout.setContentsMargins(0, 5, 0, 5)

    sample_label = QLabel("Sample size for comparison (characters):")
    sample_label.setFont(QFont('Arial', 11))
    sample_layout.addWidget(sample_label)

    sample_spinbox = QSpinBox()
    sample_spinbox.setMinimum(-1)
    # QSpinBox requires a maximum; set it extremely high to be effectively "no maximum"
    sample_spinbox.setMaximum(2000000000)
    sample_spinbox.setSingleStep(500)
    sample_spinbox.setValue(custom_settings['sample_size'])
    sample_spinbox.setMinimumWidth(100)
    sample_spinbox.setToolTip("-1 = use all characters, 0 = disable duplicate detection")
    sample_spinbox.wheelEvent = lambda event: event.ignore()
    sample_layout.addWidget(sample_spinbox)
    sample_layout.addStretch()
    options_layout.addWidget(sample_widget)
    custom_widgets['sample_size'] = sample_spinbox

    # Minimum text length option
    min_length_widget = QWidget()
    min_length_layout = QHBoxLayout(min_length_widget)
    min_length_layout.setContentsMargins(0, 5, 0, 5)

    min_length_label = QLabel("Minimum text length to process (characters):")
    min_length_label.setFont(QFont('Arial', 11))
    min_length_layout.addWidget(min_length_label)

    min_length_spinbox = QSpinBox()
    min_length_spinbox.setMinimum(100)
    min_length_spinbox.setMaximum(5000)
    min_length_spinbox.setSingleStep(100)
    min_length_spinbox.setValue(custom_settings['min_text_length'])
    min_length_spinbox.setMinimumWidth(100)
    min_length_spinbox.wheelEvent = lambda event: event.ignore()
    min_length_layout.addWidget(min_length_spinbox)
    min_length_layout.addStretch()
    options_layout.addWidget(min_length_widget)
    custom_widgets['min_text_length'] = min_length_spinbox

    # Minimum word count for duplicate detection
    min_dup_words_widget = QWidget()
    min_dup_words_layout = QHBoxLayout(min_dup_words_widget)
    min_dup_words_layout.setContentsMargins(0, 5, 0, 5)

    min_dup_words_label = QLabel("Skip small files from duplicate and character country check if <N words:")
    min_dup_words_label.setFont(QFont('Arial', 11))
    min_dup_words_layout.addWidget(min_dup_words_label)

    min_dup_words_spinbox = QSpinBox()
    min_dup_words_spinbox.setMinimum(100)
    min_dup_words_spinbox.setMaximum(2000)
    min_dup_words_spinbox.setSingleStep(50)
    min_dup_words_spinbox.setValue(custom_settings.get('min_duplicate_word_count', 500))
    min_dup_words_spinbox.setMinimumWidth(100)
    min_dup_words_spinbox.wheelEvent = lambda event: event.ignore()
    min_dup_words_layout.addWidget(min_dup_words_spinbox)
    min_dup_words_layout.addStretch()
    options_layout.addWidget(min_dup_words_widget)
    custom_widgets['min_duplicate_word_count'] = min_dup_words_spinbox

    # Check all file pairs option
    check_all_checkbox = QCheckBox("Check all file pairs (slower but more thorough)")
    check_all_checkbox.setChecked(custom_settings['check_all_pairs'])
    options_layout.addWidget(check_all_checkbox)
    custom_widgets['check_all_pairs'] = check_all_checkbox

    scroll_layout.addSpacing(30)

    # Button layout
    button_widget = QWidget()
    button_layout = QHBoxLayout(button_widget)
    button_layout.addStretch()
    scroll_layout.addWidget(button_widget)

    # Flag to track if settings were confirmed
    settings_confirmed = False
    result_settings = None

    def confirm_settings():
        """Confirm settings and close dialog"""
        nonlocal settings_confirmed, result_settings

        result_settings = {
            'text_similarity': custom_widgets['text_similarity'].value(),
            'semantic_analysis': custom_widgets['semantic_analysis'].value(),
            'structural_patterns': custom_widgets['structural_patterns'].value(),
            'word_overlap': custom_widgets['word_overlap'].value(),
            'minhash_similarity': custom_widgets['minhash_similarity'].value(),
            'consecutive_chapters': custom_widgets['consecutive_chapters'].value(),
            'check_all_pairs': custom_widgets['check_all_pairs'].isChecked(),
            'sample_size': custom_widgets['sample_size'].value(),
            'min_text_length': custom_widgets['min_text_length'].value(),
            'min_duplicate_word_count': custom_widgets['min_duplicate_word_count'].value()
        }
        settings_confirmed = True
        custom_dialog.accept()

    def reset_to_defaults():
        """Reset all values to defaults"""
        reply = QMessageBox.question(custom_dialog, "Reset to Defaults",
                                   "Reset all values to default settings?",
                                   QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            custom_widgets['text_similarity'].setValue(85)
            custom_widgets['semantic_analysis'].setValue(80)
            custom_widgets['structural_patterns'].setValue(90)
            custom_widgets['word_overlap'].setValue(75)
            custom_widgets['minhash_similarity'].setValue(80)
            custom_widgets['consecutive_chapters'].setValue(2)
            custom_widgets['check_all_pairs'].setChecked(False)
            custom_widgets['sample_size'].setValue(3000)
            custom_widgets['min_text_length'].setValue(500)
            custom_widgets['min_duplicate_word_count'].setValue(500)

    # Create buttons
    cancel_btn = QPushButton("Cancel")
    cancel_btn.setMinimumWidth(120)
    cancel_btn.clicked.connect(custom_dialog.reject)
    button_layout.addWidget(cancel_btn)

    reset_btn = QPushButton("Reset Defaults")
    reset_btn.setMinimumWidth(120)
    reset_btn.clicked.connect(reset_to_defaults)
    button_layout.addWidget(reset_btn)

    start_btn = QPushButton("Start Scan")
    start_btn.setMinimumWidth(120)
    start_btn.setStyleSheet("""
        QPushButton {
            background-color: #28a745;
            color: white;
            border: 1px solid #28a745;
            padding: 6px 12px;
            border-radius: 4px;
        }
        QPushButton:hover {
            background-color: #218838;
        }
    """)
    start_btn.clicked.connect(confirm_settings)
    button_layout.addWidget(start_btn)

    button_layout.addStretch()

    # Show dialog with fade animation and return result
    try:
        from dialog_animations import exec_dialog_with_fade
        exec_dialog_with_fade(custom_dialog, duration=250)
    except Exception:
        custom_dialog.exec()

    # Return settings if confirmed, None otherwise
    return result_settings if settings_confirmed else None
