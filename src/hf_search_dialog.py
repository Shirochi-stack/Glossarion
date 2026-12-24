"""Desktop Hugging Face search: find a GGUF model and use it through the ``ollamapull/`` route.

``HfSearchDialog`` searches the public model list (``hf_search_core.search_models``, no sign-in), lists the
chosen repository's GGUF files with their quant, size and a fit hint for this PC (``hf_search_core.fit_hint``
over the RAM / GPU memory ``ollama_settings_dialog._hardware_status`` measures), and "Use with Ollama" sets
``ollamapull/hf.co/<user>/<repo>:<quant>`` as the model (``ollamapull.normalize_pull_name``): Ollama pulls
it through the route's own download path the first time it is used (or from 🦙 Ollama Settings).

Opened from the welcome dialog's Local section (``welcome_model_page``) and from the main window's model
dropdown ("🔍 Search Hugging Face…", ``HfSearchComboItem``). Network work runs on the Qt thread pool; a
newer search or closing the window cancels what is still running.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, Qt, QThreadPool, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog,QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import hf_search_core as hf

#: the dropdown entry that opens the search (never a model name: it is taken out again once chosen)
SEARCH_ITEM_TEXT = "🔍 Search Hugging Face…"
#: item data role marking that entry in a model combo box
SEARCH_ITEM_ROLE = Qt.UserRole + 41
OLLAMAPULL_PREFIX = "ollamapull/"
#: how many result repositories have their file sizes looked up in the background after a search
PREFETCH_SIZES = 10

_FIT_COLORS = {"gpu": "#6ee7a8", "ram": "#e6d27a", "tight": "#f0a050", "too_big": "#f07070", "unknown": "#9aa0a6"}
#: ``dialog_button`` keeps its colours when disabled; these buttons are often off (no file, no next page)
_DISABLED_BUTTON = "QPushButton:disabled { background-color: #2a2a2a; color: #777777; border-color: #3a3a3a; }"

DIALOG_STYLE = """
    QDialog { background-color: #1e1e1e; color: white; }
    QLabel { color: #e0e0e0; background: transparent; }
    QLineEdit { background-color: #2d2d2d; color: white; border: 1px solid #4a5568; border-radius: 3px;
                padding: 4px 6px; }
    QLineEdit:focus { border-color: #5a9fd4; }
    QComboBox { background-color: #2d2d2d; color: white; border: 1px solid #4a5568; border-radius: 3px;
                padding: 3px 6px; }
    QComboBox QAbstractItemView { background-color: #2d2d2d; color: #f0f0f0; selection-background-color: #3d5a7a; }
    QTreeWidget { background-color: #252526; alternate-background-color: #2b2b2c; color: #e8e8e8;
                  border: 1px solid #3a3f47; }
    QTreeWidget::item { padding: 2px 0px; }
    QTreeWidget::item:selected { background-color: #2f5f8f; color: white; }
    QHeaderView::section { background-color: #2d2d2d; color: #c8c8c8; border: none;
                           border-right: 1px solid #3a3f47; padding: 3px 6px; }
    QSplitter::handle { background-color: #2d2d2d; }
"""


def is_hf_model(model: Any) -> bool:
    """True for a model that runs a Hugging Face GGUF through Ollama (``ollamapull/hf.co/...``, or a
    ``huggingface.co`` link typed after the prefix): "Hugging Face is the selected source"."""
    text = str(model or "").strip().lower()
    if text.startswith(OLLAMAPULL_PREFIX):
        text = text[len(OLLAMAPULL_PREFIX):]
        for scheme in ("https://", "http://"):
            if text.startswith(scheme):
                text = text[len(scheme):]
        return text.startswith(("hf.co/", "huggingface.co/", "www.huggingface.co/"))
    return False


def ollama_model_for(repo: str, quant: str) -> str:
    """``ollamapull/hf.co/<user>/<repo>:<quant>``, checked by the route's own name rules."""
    import ollamapull

    return OLLAMAPULL_PREFIX + ollamapull.normalize_pull_name(hf.ollama_ref(repo, quant))


def kobold_model_for(repo: str, path: str) -> str:
    """``koboldpull/hf.co/<user>/<repo>/<file>``, checked by the route's own name rules."""
    import koboldpull

    model = koboldpull.model_name(repo, path)
    koboldpull.parse_model(model)
    return model


def ask_transcription_gpu(window: Any, gpu: str, size: int) -> str:
    """"Speed up transcription?": ``gpu`` / ``cpu`` / ``api``, '' when closed. "Don't ask again" keeps the answer in the
    window's config (the Transcription Keys view and the Subtitles settings change it back)."""
    from PySide6.QtWidgets import QMessageBox

    import transcription_core
    from ollama_settings_dialog import _styled_checkbox
    from qt_widget_helpers import ANSWER_BUTTON_GAP, ANSWER_BUTTON_WIDTH, center_messagebox_buttons

    box = QMessageBox(QMessageBox.Question, transcription_core.GPU_TITLE, transcription_core.GPU_TEXT.format(gpu=gpu),
                      QMessageBox.NoButton, window)
    buttons = {box.addButton(text, QMessageBox.AcceptRole): answer
               for answer, text in transcription_core.gpu_answers(size)}
    close = box.addButton(QMessageBox.Cancel)
    box.setEscapeButton(close)
    remember = _styled_checkbox(transcription_core.GPU_REMEMBER)
    box.setCheckBox(remember)
    center_messagebox_buttons(box, min_button_width=ANSWER_BUTTON_WIDTH, spacing=ANSWER_BUTTON_GAP)
    box.exec()
    answer = buttons.get(box.clickedButton(), "")
    config = getattr(window, "config", None)
    if answer and remember.isChecked() and isinstance(config, dict):
        transcription_core.remember_gpu_answer(config, answer)
        window.save_config(show_message=False)
    box.deleteLater()
    return answer


def install_kobold_confirm(window: Any) -> None:
    """What a worker may ask the user. KoboldCpp asks here before any download (``koboldpull.set_confirm``) and before transcribing with an NVIDIA GPU
    whose build is missing (``koboldpull.set_gpu_question``): a box over ``window``, shown on the Qt thread even when a
    translation or read-aloud worker needs the file (the worker waits for the answer)."""
    from PySide6.QtCore import QThread, Signal
    from PySide6.QtWidgets import QMessageBox

    import koboldpull
    from qt_widget_helpers import ANSWER_BUTTON_GAP, ANSWER_BUTTON_WIDTH, center_messagebox_buttons

    class _Ask(QObject):
        """``box(*args)`` on the Qt thread; its answer, ``default`` when it fails."""
        asked = Signal(object, object)

        def __init__(self, box: Callable[..., Any], default: Any):
            super().__init__(window)
            self.box, self.default = box, default
            self.asked.connect(self._show, Qt.QueuedConnection)

        def _show(self, args: tuple, reply: dict) -> None:
            try:
                reply["answer"] = self.box(*args)
            finally:
                reply["done"].set()

        def __call__(self, *args: Any) -> Any:
            if QThread.currentThread() is self.thread():
                return self.box(*args)
            reply = {"answer": self.default, "done": threading.Event()}
            self.asked.emit(args, reply)
            reply["done"].wait()
            return reply["answer"]

    def download(title: str, text: str) -> bool:
        box = QMessageBox(QMessageBox.Question, title, text, QMessageBox.Yes | QMessageBox.No, window)
        box.setDefaultButton(QMessageBox.No)
        center_messagebox_buttons(box, min_button_width=ANSWER_BUTTON_WIDTH, spacing=ANSWER_BUTTON_GAP)
        answer = box.exec()
        box.deleteLater()
        return answer == QMessageBox.Yes

    window._kobold_confirm = _Ask(download, False)
    koboldpull.set_confirm(window._kobold_confirm)
    window._kobold_gpu_question = _Ask(lambda gpu, size: ask_transcription_gpu(window, gpu, size), "")
    koboldpull.set_gpu_question(window._kobold_gpu_question)
    import video_subtitle_dialogs
    video_subtitle_dialogs.install(window, _Ask)   # the questions of a run with videos
    try:  # the same question before Glossarion's own browser download (no Chromium-based browser installed)
        import chrome_for_testing
        chrome_for_testing.set_confirm(window._kobold_confirm)
    except Exception:
        pass


def _job(operation: str, function: Callable[[Callable[[str], None]], Any]):
    """The Ollama dialog's thread-pool job (``(id, operation, result, error)`` on ``signals.finished``)."""
    from ollama_settings_dialog import _OllamaJob

    return _OllamaJob(operation, function)


_count = hf.count_text

#: the model type toggles (checked: highlighted like the dialog's selection)
TYPE_BUTTON_STYLE = """
    QPushButton { background-color: #2d2d2d; color: #c8c8c8; border: 1px solid #4a5568; border-radius: 3px;
                  padding: 4px 10px; }
    QPushButton:hover { border-color: #5a9fd4; }
    QPushButton:checked { background-color: #2f5f8f; color: white; border-color: #5a9fd4; font-weight: bold; }
"""


class _SortItem(QTreeWidgetItem):
    """Numeric columns sort by their number (stored in UserRole), not their text."""

    def __lt__(self, other):
        tree = self.treeWidget()
        column = tree.sortColumn() if tree is not None else 0
        mine, theirs = self.data(column, Qt.UserRole), other.data(column, Qt.UserRole)
        if mine is not None and theirs is not None:
            try:
                return mine < theirs
            except TypeError:
                pass
        return self.text(column).lower() < other.text(column).lower()


class HfSearchDialog(QDialog):
    """Search Hugging Face for GGUF models; ``chosen_model`` is the ``ollamapull/hf.co/...`` model the user
    picked ("Use with Ollama" accepts the dialog; Close leaves it None)."""

    RESULT_COLUMNS = ("Repository", "Downloads", "Likes", "Updated", "Sizes")
    SEARCH_TEXT = "🔍 Search"
    #: the Search button's frames while a search runs (the magnifier swings, the dots count up)
    SEARCHING_FRAMES = tuple(f"{glass} Searching{'.' * dots}{chr(0x2008) * (3 - dots)}"  # U+2008: a dot-wide space
                             for dots, glass in enumerate("🔍🔎🔍🔎"))
    #: a pause in typing this long (ms) searches by itself
    TYPING_PAUSE_MS = 600
    #: the results column each ``hf.SORTS`` key orders by (Trending: none, the API's order)
    SORT_COLUMNS = {"downloads": 1, "likes": 2, "updated": 3}
    FILE_COLUMNS = ("Quant", "Size", "Fit on this PC", "File")

    def __init__(self, parent=None, on_use: Optional[Callable[[str], Any]] = None, query: str = "",
                 auto_search: bool = True, kinds: Any = hf.DEFAULT_TYPES):
        super().__init__(parent)
        self.setWindowTitle("Search Hugging Face")
        self.setStyleSheet(DIALOG_STYLE)
        self.on_use = on_use
        self.chosen_model: Optional[str] = None
        self._jobs: dict = {}
        self._search_cancel = threading.Event()
        self._detail_cancel = threading.Event()
        self._prefetch_cancel = threading.Event()
        self._generation = 0
        self._next_urls: tuple = ()  # the next page of each searched type
        self._listings: dict = {}  # repo -> hf.RepoFiles
        self._listing_errors: dict = {}  # repo -> message
        self._models: dict = {}  # repo -> hf.HfModel
        self._prefetch: list = []
        self._prefetching = False
        self._listing_running: set = set()  # repos with a listing job in flight (detail or prefetch)
        self._hardware: dict = {}
        self._searched: Optional[tuple] = None  # (query, sort) of the last search started
        self._build(query)
        self.set_kinds(kinds, search=False)
        self.resize(1280, 620)
        self._start(_job("hardware", self._hardware_task))
        if auto_search:
            QTimer.singleShot(0, self.search)

    # ---- layout --------------------------------------------------------------------------------

    def _build(self, query: str) -> None:
        from qt_widget_helpers import dialog_button, style_combo

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.query_edit = QLineEdit(query)
        self.query_edit.setPlaceholderText("Search GGUF models (qwen3.5, gemma 4 12b, translate …) or leave empty")
        self.query_edit.setClearButtonEnabled(True)
        self.query_edit.returnPressed.connect(self.search)
        # typing searches by itself once it pauses (Enter or Search still search at once)
        self._typing_timer = QTimer(self)
        self._typing_timer.setSingleShot(True)
        self._typing_timer.setInterval(self.TYPING_PAUSE_MS)
        self._typing_timer.timeout.connect(self._typing_paused)
        self.query_edit.textEdited.connect(lambda _text: self._typing_timer.start())
        row.addWidget(self.query_edit, 1)
        # model types: any number checked (none: every type); each change searches
        self.type_buttons: dict = {}
        for key, label, tag in hf.MODEL_TYPES:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(f"Show {label.lower()} models (Hugging Face task: {tag}). Check several to "
                              "combine them; none checked shows every type.")
            button.setStyleSheet(TYPE_BUTTON_STYLE)
            button.toggled.connect(lambda _on: self._types_changed())
            self.type_buttons[key] = button
            row.addWidget(button)
        self.sort_combo = QComboBox()
        for key, label, _field in hf.SORTS:
            self.sort_combo.addItem(label, key)
        style_combo(self.sort_combo)
        self.sort_combo.setMinimumWidth(150)
        self.sort_combo.currentIndexChanged.connect(lambda _i: self.search())
        row.addWidget(self.sort_combo)
        self.search_button = dialog_button(self.SEARCH_TEXT, "save")
        self.search_button.clicked.connect(self.search)
        row.addWidget(self.search_button)
        self._search_frame = 0
        self._search_anim = QTimer(self)
        self._search_anim.setInterval(260)
        self._search_anim.timeout.connect(self._tick_search_animation)
        layout.addLayout(row)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        layout.addWidget(self.status_label)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.results = QTreeWidget()
        self.results.setHeaderLabels(list(self.RESULT_COLUMNS))
        self.results.setRootIsDecorated(False)
        self.results.setAlternatingRowColors(True)
        self.results.setUniformRowHeights(True)
        self.results.setSelectionMode(QAbstractItemView.SingleSelection)
        self.results.setSortingEnabled(True)
        self.results.sortByColumn(1, Qt.DescendingOrder)
        self.results.setTextElideMode(Qt.ElideMiddle)
        header = self.results.header()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column in range(1, len(self.RESULT_COLUMNS)):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setSectionsClickable(True)
        header.sectionClicked.connect(self._header_clicked)
        self.results.itemSelectionChanged.connect(self._result_selected)
        splitter.addWidget(self.results)

        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(6, 0, 0, 0)
        detail_layout.setSpacing(4)
        self.repo_label = QLabel("Choose a repository")
        self.repo_label.setStyleSheet("font-size: 11pt; font-weight: bold; color: white;")
        self.repo_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.repo_label.setWordWrap(True)
        detail_layout.addWidget(self.repo_label)
        self.repo_info = QLabel("")
        self.repo_info.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        self.repo_info.setWordWrap(True)
        detail_layout.addWidget(self.repo_info)
        self.files = QTreeWidget()
        self.files.setHeaderLabels(list(self.FILE_COLUMNS))
        self.files.setRootIsDecorated(False)
        self.files.setAlternatingRowColors(True)
        self.files.setUniformRowHeights(True)
        self.files.setSelectionMode(QAbstractItemView.SingleSelection)
        file_header = self.files.header()
        for column in range(3):
            file_header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        file_header.setSectionResizeMode(3, QHeaderView.Stretch)
        self.files.itemSelectionChanged.connect(self._update_use_button)
        self.files.itemDoubleClicked.connect(lambda *_a: self.use_selected())
        detail_layout.addWidget(self.files, 1)
        self.hardware_label = QLabel("This PC: checking memory…")
        self.hardware_label.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        self.hardware_label.setWordWrap(True)
        detail_layout.addWidget(self.hardware_label)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.open_button = dialog_button("🌐 Open page", "close")
        self.open_button.setToolTip("Open the repository on huggingface.co in your browser")
        self.open_button.clicked.connect(self.open_page)
        actions.addWidget(self.open_button)
        # why "Use with Ollama" is off for the chosen file (split, gated, ambiguous quant), not only in a tooltip
        self.use_note = QLabel("")
        self.use_note.setStyleSheet("color: #f0a050; font-size: 9pt;")
        self.use_note.setWordWrap(True)
        self.use_note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        actions.addWidget(self.use_note, 1)
        self.use_button = dialog_button("Use with Ollama", "save")
        try:  # the green-haired Halgakos of the welcome page's Use buttons
            from PySide6.QtGui import QIcon
            from welcome_model_page import use_icon_path

            self.use_button.setIcon(QIcon(use_icon_path()))
        except Exception:
            pass
        self.use_button.clicked.connect(self.use_selected)
        actions.addWidget(self.use_button)
        detail_layout.addLayout(actions)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([790, 490])
        layout.addWidget(splitter, 1)

        bottom = QHBoxLayout()
        self.more_button = dialog_button("Load more", "close")
        self.more_button.clicked.connect(self.load_more)
        self.more_button.setEnabled(False)
        bottom.addWidget(self.more_button)
        note = QLabel("Ollama downloads the file the first time the model runs (or from 🦙 Ollama Settings).")
        note.setStyleSheet("color: #9aa0a6; font-size: 9pt;")
        bottom.addWidget(note, 1)
        close_button = dialog_button("Close", "close")
        close_button.clicked.connect(self.reject)
        bottom.addWidget(close_button)
        layout.addLayout(bottom)
        for button in (self.open_button, self.use_button, self.more_button):
            button.setStyleSheet(button.styleSheet() + _DISABLED_BUTTON)
        self._update_use_button()
        self.open_button.setEnabled(False)

    # ---- jobs ----------------------------------------------------------------------------------

    def _start(self, job) -> None:
        self._jobs[id(job)] = job
        job.signals.finished.connect(self._job_finished)
        QThreadPool.globalInstance().start(job)

    @staticmethod
    def _hardware_task(_progress):
        from ollama_settings_dialog import _hardware_status

        return _hardware_status()

    def _job_finished(self, payload) -> None:
        job_id, operation, result, error = payload
        self._jobs.pop(job_id, None)
        try:
            kind, generation, extra = operation
        except (TypeError, ValueError):
            kind, generation, extra = operation, None, None
        if kind == "hardware":
            self._hardware = (result or {}) if not error else {}
            self._show_hardware()
            self._refresh_fit()
            return
        if kind in ("search", "more"):
            if generation != self._generation:
                return  # an older search
            self._stop_search_animation()
            self.search_button.setEnabled(True)
            if error:
                if not isinstance(error, str) or error != "Cancelled":
                    self.status_label.setText(f"⚠ {error}")
                self.more_button.setEnabled(bool(self._next_urls))
                return
            self._add_page(result, append=kind == "more")
            return
        if kind in ("detail", "prefetch"):
            repo = extra
            self._listing_running.discard(repo)
            if error:
                if error != "Cancelled":
                    self._listing_errors[repo] = error
                elif repo == self.selected_repo() and repo not in self._listings:
                    QTimer.singleShot(0, self._result_selected)  # cancelled with an old search: list it again
            else:
                self._listings[repo] = result
                self._listing_errors.pop(repo, None)
            self._set_sizes(repo)
            if kind == "prefetch":
                self._prefetching = False
                self._pump_prefetch()
            if repo == self.selected_repo():
                self._show_listing(repo)

    # ---- search --------------------------------------------------------------------------------

    def kinds(self) -> tuple:
        """The checked model types, in ``hf.MODEL_TYPES`` order (empty: every type)."""
        return tuple(key for key, button in self.type_buttons.items() if button.isChecked())

    def set_kinds(self, kinds: Any, search: bool = True) -> None:
        """Check exactly ``kinds``; searches again when that changed what is checked (and ``search``)."""
        wanted = set(kinds or ())
        if wanted == set(self.kinds()):
            return
        for key, button in self.type_buttons.items():
            blocked = button.blockSignals(True)
            button.setChecked(key in wanted)
            button.blockSignals(blocked)
        if search:
            self.search()

    def _types_changed(self) -> None:
        self.search()

    def search(self) -> None:
        """Start a new search (cancels the running one and the size lookups of the old results)."""
        self._search_cancel.set()
        self._prefetch_cancel.set()
        self._search_cancel = threading.Event()
        self._prefetch_cancel = threading.Event()
        self._prefetch = []
        self._typing_timer.stop()
        self._generation += 1
        self._next_urls = ()
        self.more_button.setEnabled(False)
        query = self.query_edit.text().strip()
        sort = self.sort_combo.currentData() or "downloads"
        kinds = self.kinds()
        self._searched = (query, sort, kinds)
        self._start_search_animation()
        self._match_sort(sort)
        self.status_label.setText(f"Searching Hugging Face for “{query}”…" if query
                                  else "Loading the most popular GGUF models…")
        cancel = self._search_cancel

        def task(_progress):
            return hf.search_types(query, kinds=kinds, sort=sort, cancel=cancel)

        self._start(_job(("search", self._generation, (query, sort, kinds)), task))

    def _typing_paused(self) -> None:
        """Typing stopped: search for the new text (nothing when it is what was searched last)."""
        if (self.query_edit.text().strip(), self.sort_combo.currentData() or "downloads",
                self.kinds()) != self._searched:
            self.search()

    def _tick_search_animation(self) -> None:
        self._search_frame = (self._search_frame + 1) % len(self.SEARCHING_FRAMES)
        self.search_button.setText(self.SEARCHING_FRAMES[self._search_frame])

    def _start_search_animation(self) -> None:
        if not self._search_anim.isActive():  # wide enough for every frame, so the row does not jiggle
            metrics = self.search_button.fontMetrics()
            extra = self.search_button.sizeHint().width() - metrics.horizontalAdvance(self.search_button.text())
            self.search_button.setMinimumWidth(extra + max(metrics.horizontalAdvance(t) for t in self.SEARCHING_FRAMES))
        self._search_frame = -1
        self._tick_search_animation()
        self._search_anim.start()

    def _stop_search_animation(self) -> None:
        self._search_anim.stop()
        self.search_button.setMinimumWidth(0)
        self.search_button.setText(self.SEARCH_TEXT)

    def _match_sort(self, sort: str) -> None:
        """Order the results like the chosen Hugging Face sort: its column, descending; Trending has no
        column, so the list keeps the API's order until a column header is clicked."""
        column = self.SORT_COLUMNS.get(sort)
        if column is None:
            self.results.setSortingEnabled(False)
            self.results.header().setSortIndicator(-1, Qt.DescendingOrder)
        else:
            self.results.setSortingEnabled(True)
            self.results.sortByColumn(column, Qt.DescendingOrder)

    def _header_clicked(self, column: int) -> None:
        """A header click in the API's own order (Trending) sorts by that column, like with the other sorts."""
        if not self.results.isSortingEnabled():
            self.results.setSortingEnabled(True)
            self.results.sortByColumn(column, Qt.DescendingOrder)

    def load_more(self) -> None:
        if not self._next_urls:
            return
        urls, cancel = self._next_urls, self._search_cancel
        sort = self.sort_combo.currentData() or "downloads"
        self.more_button.setEnabled(False)
        self.status_label.setText("Loading more…")

        def task(_progress):
            return hf.search_more(urls, sort=sort, cancel=cancel)

        self._start(_job(("more", self._generation, None), task))

    def _add_page(self, page: "hf.SearchPage", append: bool) -> None:
        if not append:
            self.results.clear()
            self._models.clear()
        sorting = self.results.isSortingEnabled()
        self.results.setSortingEnabled(False)
        for model in page.results:
            if model.repo in self._models:
                continue
            self._models[model.repo] = model
            self.results.addTopLevelItem(self._result_item(model))
            self._prefetch.append(model.repo)
        self.results.setSortingEnabled(sorting)
        self._next_urls = tuple(page.next_urls or ((page.next_url,) if page.next_url else ()))
        self.more_button.setEnabled(bool(self._next_urls))
        total = self.results.topLevelItemCount()
        self.status_label.setText(f"{total} repositories" + (" · more available" if page.next_url else "")
                                  if total else "No GGUF repositories of that type match that search.")
        del self._prefetch[PREFETCH_SIZES:]
        self._pump_prefetch()
        if not append and total:
            self.results.setCurrentItem(self.results.topLevelItem(0))

    def _result_item(self, model: "hf.HfModel") -> QTreeWidgetItem:
        mark = " 🔒" if model.gated or model.private else ""
        item = _SortItem([model.repo + mark, _count(model.downloads), _count(model.likes), model.updated, "…"])
        item.setData(0, Qt.UserRole + 1, model.repo)
        item.setData(1, Qt.UserRole, model.downloads)
        item.setData(2, Qt.UserRole, model.likes)
        item.setData(3, Qt.UserRole, model.updated)
        for column in (1, 2):
            item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)
        item.setToolTip(0, model.repo + (" · gated: needs a Hugging Face sign-in to download" if mark else ""))
        return item

    def _pump_prefetch(self) -> None:
        """Look up the next result's file sizes (one at a time, so a search costs few API calls)."""
        if self._prefetching:
            return
        while self._prefetch:
            repo = self._prefetch.pop(0)
            if repo in self._listings or repo in self._listing_errors or repo in self._listing_running:
                continue
            self._prefetching = True
            self._listing_running.add(repo)
            cancel = self._prefetch_cancel
            self._start(_job(("prefetch", self._generation, repo),
                             lambda _p, r=repo: hf.list_repo(hf.HfRef(r), cancel=cancel)))
            return

    def _item_for(self, repo: str) -> Optional[QTreeWidgetItem]:
        for row in range(self.results.topLevelItemCount()):
            item = self.results.topLevelItem(row)
            if item.data(0, Qt.UserRole + 1) == repo:
                return item
        return None

    def _set_sizes(self, repo: str) -> None:
        item = self._item_for(repo)
        if item is None:
            return
        listing = self._listings.get(repo)
        if listing is not None:
            item.setText(4, hf.size_range(listing.files))
            sizes = [f.model_size for f in listing.files if f.model_size]
            item.setData(4, Qt.UserRole, min(sizes) if sizes else 0)
        elif repo in self._listing_errors:
            item.setText(4, "—")
            item.setToolTip(4, self._listing_errors[repo])

    # ---- details -------------------------------------------------------------------------------

    def selected_repo(self) -> Optional[str]:
        item = self.results.currentItem()
        return item.data(0, Qt.UserRole + 1) if item is not None else None

    def _result_selected(self) -> None:
        repo = self.selected_repo()
        self.open_button.setEnabled(bool(repo))
        self.files.clear()
        self._update_use_button()
        if not repo:
            return
        model = self._models.get(repo)
        self.repo_label.setText(repo)
        info = []
        if model is not None:
            info.append(f"⬇ {_count(model.downloads)} · ♥ {_count(model.likes)}")
            if model.updated:
                info.append(f"updated {model.updated}")
            if model.pipeline_tag:
                info.append(model.pipeline_tag)
            if model.gated or model.private:
                info.append("🔒 gated: Ollama cannot download it without a Hugging Face sign-in")
        self.repo_info.setText(" · ".join(info))
        if repo in self._listings or repo in self._listing_errors:
            self._show_listing(repo)
            return
        self._detail_cancel.set()
        self._detail_cancel = threading.Event()
        cancel = self._detail_cancel
        self.files.addTopLevelItem(QTreeWidgetItem(["", "", "", "Listing GGUF files…"]))
        if repo in self._listing_running:
            return  # a size lookup is listing it already; its answer fills this pane
        self._listing_running.add(repo)
        self._start(_job(("detail", self._generation, repo),
                         lambda _p: hf.list_repo(hf.HfRef(repo), cancel=cancel)))

    def _show_listing(self, repo: str) -> None:
        self.files.clear()
        error = self._listing_errors.get(repo)
        listing = self._listings.get(repo)
        if listing is None:
            self.files.addTopLevelItem(QTreeWidgetItem(["", "", "", f"⚠ {error or 'No listing'}"]))
            self._update_use_button()
            return
        if not listing.files:
            self.files.addTopLevelItem(QTreeWidgetItem(["", "", "", "This repository has no GGUF model files."]))
        best = None
        for file in sorted(listing.files, key=lambda f: (f.model_size or 0, f.path)):
            quant = hf.quant_label(file.name)
            size = hf.size_text(file.model_size) + (" (split)" if file.split else "")
            item = QTreeWidgetItem([quant or "—", size, "", file.path])
            item.setData(0, Qt.UserRole, file)
            item.setToolTip(3, file.path)
            self.files.addTopLevelItem(item)
            # the usual pick, Unsloth's "UD-Q4_K_M" too (a split one as well: Glossarion pulls its parts)
            if best is None and quant.removeprefix("UD-") in hf.QUANT_ORDER[:1]:
                best = item
        self._refresh_fit()
        if best is not None:
            self.files.setCurrentItem(best)
        self._update_use_button()

    def _memory(self) -> tuple:
        return self._hardware.get("ram_total_bytes"), self._hardware.get("vram_total_bytes")

    def _show_hardware(self) -> None:
        ram, vram = self._memory()
        parts = []
        if ram:
            parts.append(f"RAM {hf.size_text(ram)}")
        if vram:
            parts.append(f"GPU memory {hf.size_text(vram)}")
        gpu = str(self._hardware.get("gpu") or "")
        if gpu and gpu != "Unavailable":
            parts.append(gpu)
        self.hardware_label.setText("This PC: " + (" · ".join(parts) if parts else "memory unknown"))

    def _refresh_fit(self) -> None:
        ram, vram = self._memory()
        for row in range(self.files.topLevelItemCount()):
            item = self.files.topLevelItem(row)
            file = item.data(0, Qt.UserRole)
            if file is None:
                continue
            level, text = hf.fit_hint(file.model_size, ram, vram)
            item.setText(2, text or ("checking…" if not self._hardware else "unknown"))
            item.setForeground(2, QColor(_FIT_COLORS.get(level, "#9aa0a6")))

    # ---- actions -------------------------------------------------------------------------------

    def selected_file(self) -> Optional["hf.HfFile"]:
        item = self.files.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else None

    def _use_problem(self) -> Optional[str]:
        """Why the selected file cannot be used with Ollama (None when it can)."""
        repo, file = self.selected_repo(), self.selected_file()
        if not repo or file is None:
            return "Choose a GGUF file"
        model = self._models.get(repo)
        if self._kobold():
            if model is not None and (model.gated or model.private):
                return "Gated repository: KoboldCpp cannot download it without a Hugging Face sign-in"
            if file.split and not file.shards:
                return "Hugging Face does not list every part of this split file"
            return None
        if model is not None and (model.gated or model.private):
            return "Gated repository: Ollama cannot download it without a Hugging Face sign-in"
        if model is not None and hf.ollama_cannot_run(model.pipeline_tag):
            return hf.ollama_cannot_run(model.pipeline_tag)
        if file.split and not file.shards:
            return "Hugging Face does not list every part of this split file"
        quant = hf.quant_label(file.name)
        if not quant:
            return "This file names no quant Ollama can pick"
        listing = self._listings.get(repo)
        if listing is not None and sum(hf.quant_label(f.name) == quant for f in listing.files) > 1:
            return f"Several files in this repository are {quant}: Ollama could pull any of them"
        return None

    def _kobold(self) -> bool:
        """The selected repository is a voice / image model: it runs on KoboldCpp (``koboldpull/``), not Ollama."""
        model = self._models.get(self.selected_repo() or "")
        return model is not None and hf.koboldcpp_runs(model.pipeline_tag)

    def _chosen_model(self) -> str:
        repo, file = self.selected_repo(), self.selected_file()
        if self._kobold():
            return kobold_model_for(repo, file.path)
        return ollama_model_for(repo, hf.quant_label(file.name))

    def _update_use_button(self) -> None:
        problem = self._use_problem()
        self.use_button.setEnabled(problem is None)
        self.use_button.setText("Use with KoboldCpp" if self._kobold() else "Use with Ollama")
        if problem is None:
            self.use_button.setToolTip(f"Set the model to {self._chosen_model()}")
        else:
            self.use_button.setToolTip(problem)
        file = self.selected_file()
        note = problem if problem and file is not None else ""
        if not note and file is not None and self._kobold():
            note = "KoboldCpp runs it: Glossarion asks before downloading KoboldCpp and the model on first use"
        elif not note and file is not None and file.split:  # not a problem: say who downloads it
            note = (f"Split into {len(file.shards)} files: Glossarion downloads them and adds the model to "
                    "Ollama the first time it runs")
        self.use_note.setStyleSheet(f"color: {'#f0a050' if problem else '#9aa0a6'}; font-size: 9pt;")
        self.use_note.setText(note)

    def use_selected(self) -> Optional[str]:
        """Use the selected file: the ``ollamapull/hf.co/...`` model goes to ``on_use`` and the dialog closes."""
        if self._use_problem() is not None:
            return None
        model = self._chosen_model()
        self.chosen_model = model
        if self.on_use is not None:
            self.on_use(model)
        self.accept()
        return model

    def open_page(self) -> None:
        repo = self.selected_repo()
        if repo:
            QDesktopServices.openUrl(QUrl(hf.repo_url(repo)))

    def done(self, result: int) -> None:
        self._search_cancel.set()
        self._detail_cancel.set()
        self._prefetch_cancel.set()
        super().done(result)


def _use_target(owner: Any, on_use: Optional[Callable[[str], Any]]) -> Callable[[str], None]:
    """Where "Use with Ollama" puts the model: ``on_use`` (a key pool's field), else the main model field."""
    if on_use is not None:
        return on_use

    def use(model: str) -> None:
        combo = getattr(owner, "model_combo", None)
        if combo is not None:
            combo.setCurrentText(model)
        log = getattr(owner, "append_log", None)
        if callable(log):
            runner = "KoboldCpp" if model.lower().startswith("koboldpull/") else "Ollama"
            log(f"🤗 Model set to {model} ({runner} downloads it on first use)")

    return use


def open_hf_search(owner: Any, parent=None, query: str = "",
                   on_use: Optional[Callable[[str], Any]] = None, kinds: Any = None) -> "HfSearchDialog":
    """Open the search as a normal window, like the Progress Manager (it never blocks the other windows; a second
    call brings the open one to the front). "Use with Ollama" puts the model in the main window's model field
    (``owner.model_combo``), or hands it to ``on_use`` (a key pool's own model field). Opened from a modal window
    (the welcome dialog), that window owns it, so it is not blocked. ``kinds``: the model types it starts with
    (``hf.types_for_pool``; default text and vision); an open search switches to them. Returns the dialog."""
    kinds = tuple(kinds) if kinds is not None else hf.DEFAULT_TYPES
    existing = getattr(owner, "_hf_search_dialog", None)
    if existing is not None:
        try:
            if existing.isVisible():
                existing.on_use = _use_target(owner, on_use)  # the field it was opened from this time
                existing.set_kinds(kinds)
                existing.setWindowState((existing.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
                existing.raise_()
                existing.activateWindow()
                return existing
        except RuntimeError:  # closed and deleted
            pass

    use = _use_target(owner, on_use)
    host = parent if parent is not None else (QApplication.activeModalWidget() or owner)
    dialog = HfSearchDialog(host if isinstance(host, QWidget) else None, on_use=use, query=query, kinds=kinds)
    try:
        icon = getattr(owner, "windowIcon", None)
        if callable(icon):
            dialog.setWindowIcon(icon())
    except Exception:
        pass
    dialog.setWindowModality(Qt.NonModal)
    dialog.setAttribute(Qt.WA_DeleteOnClose, True)
    try:
        owner._hf_search_dialog = dialog
    except Exception:
        pass
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


class HfSearchComboItem(QObject):
    """The "🔍 Search Hugging Face…" entry of an editable model combo box.

    The entry is in the list only while the popup is open (so the Model Manager, the catalog diff and the
    saved model list never see it): first when the field holds a Hugging Face model (``is_hf_model``),
    otherwise at the head of the ``ollamapull/`` group (the end of the list without one). Choosing it puts
    the previous model back and calls ``on_search()``; the owner's own text/index handlers ask
    ``is_search_text`` / ``is_search_index`` first and ignore the entry."""

    def __init__(self, combo: QComboBox, on_search: Callable[[], Any], previous_model: Callable[[], str]):
        super().__init__(combo)
        self.combo = combo
        self.on_search = on_search
        self.previous_model = previous_model
        self._original_show = combo.showPopup
        self._original_hide = combo.hidePopup
        combo.showPopup = self.show_popup
        combo.hidePopup = self.hide_popup

    @staticmethod
    def is_search_text(text: Any) -> bool:
        return str(text or "") == SEARCH_ITEM_TEXT

    def index(self) -> int:
        for row in range(self.combo.count()):
            if self.combo.itemData(row, SEARCH_ITEM_ROLE):
                return row
        return -1

    def is_search_index(self, index: int) -> bool:
        return index >= 0 and bool(self.combo.itemData(index, SEARCH_ITEM_ROLE))

    def target_row(self) -> int:
        if is_hf_model(self.combo.currentText()):
            return 0
        for row in range(self.combo.count()):
            if str(self.combo.itemText(row)).lower().startswith(OLLAMAPULL_PREFIX):
                return row
        return self.combo.count()

    def ensure_present(self) -> None:
        """Put the entry in its place (once); the field's text and selection stay as they are."""
        if self.index() >= 0:
            return
        line_edit = self.combo.lineEdit()
        text = line_edit.text() if line_edit is not None else self.combo.currentText()
        blocked = self.combo.blockSignals(True)
        try:
            row = self.target_row()
            self.combo.insertItem(row, SEARCH_ITEM_TEXT)
            self.combo.setItemData(row, True, SEARCH_ITEM_ROLE)
            self.combo.setItemData(row, "Find a GGUF model on Hugging Face and run it with Ollama", Qt.ToolTipRole)
            self.combo.setCurrentIndex(self.combo.findText(text) if text != SEARCH_ITEM_TEXT else -1)
            if line_edit is not None and line_edit.text() != text:
                line_edit.setText(text)
        finally:
            self.combo.blockSignals(blocked)

    def remove(self) -> None:
        row = self.index()
        if row < 0:
            return
        line_edit = self.combo.lineEdit()
        text = line_edit.text() if line_edit is not None else self.combo.currentText()
        blocked = self.combo.blockSignals(True)
        try:
            self.combo.removeItem(row)
            if text != SEARCH_ITEM_TEXT:
                self.combo.setCurrentIndex(self.combo.findText(text))
                if line_edit is not None and line_edit.text() != text:
                    line_edit.setText(text)
        finally:
            self.combo.blockSignals(blocked)

    def show_popup(self) -> None:
        self.ensure_present()
        self._original_show()

    def hide_popup(self) -> None:
        self._original_hide()
        # after the click's own index/activated signals ran
        QTimer.singleShot(0, self.remove)

    def chosen(self) -> None:
        """The entry was picked: the previous model comes back, then the search opens."""
        previous = str(self.previous_model() or "")
        self.remove()
        # back on the previous model's row (removing the entry left the index on a neighbour), so the arrow
        # keys and the wheel step from it; a typed model that is not in the list only sets the text
        row = self.combo.findText(previous)
        if row >= 0:
            self.combo.setCurrentIndex(row)
        self.combo.setCurrentText(previous)
        QTimer.singleShot(0, self.on_search)
