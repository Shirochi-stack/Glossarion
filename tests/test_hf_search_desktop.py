"""Desktop Hugging Face search (hf_search_dialog), the model dropdown's "🔍 Search Hugging Face…" entry
(translator_gui) and the welcome dialog's compact model page (welcome_model_page), against a local fake
Hugging Face and a fake main window (no network, no real TranslatorGUI)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtWidgets import QAbstractItemView, QApplication, QComboBox, QDialog, QLabel, QLineEdit, QPushButton, QWidget  # noqa: E402

import hf_search_core as hf  # noqa: E402
import hf_search_dialog as hsd  # noqa: E402
import welcome_model_page as wmp  # noqa: E402
from test_hf_search_core import FakeHub  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src"
GIB = 1024 ** 3


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def delete_widgets_after_test(qapp):
    """Dialogs built directly must be deleted before the QApplication (Linux CI crashes at exit otherwise)."""
    before = list(qapp.topLevelWidgets())
    yield
    for widget in qapp.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        if isinstance(widget, QAbstractItemView) and widget.windowType() == Qt.Popup:
            continue  # a QCompleter's popup: its completer deletes it (deleting it here too corrupts the heap)
        widget.close()
        widget.deleteLater()
    for _ in range(3):
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture(autouse=True)
def no_local_probes(monkeypatch):
    """Ollama's status (it asks GitHub for the latest release) and the hardware probe are canned."""
    import ollama_settings_dialog
    import ollamapull

    monkeypatch.setattr(ollamapull, "get_status", lambda *a, **k: {
        "installed": True, "server_running": True, "installed_version": "0.40.17"})
    monkeypatch.setattr(ollama_settings_dialog, "_hardware_status", lambda: {
        "ram": "32.0 GiB total", "gpu": "Test GPU", "vram": "8.0 GiB total", "cpu": "Test CPU",
        "ram_total_bytes": 32 * GIB, "vram_total_bytes": 8 * GIB})


@pytest.fixture
def hub(monkeypatch):
    fake = FakeHub()
    monkeypatch.setattr(hf, "HF_ENDPOINT", fake.url)
    monkeypatch.setattr(hf, "TIMEOUT", 5.0)
    yield fake
    fake.close()


def wait_for(predicate, timeout=10.0):
    """Process Qt events (with real sleeps, so the pool's threads get the GIL) until ``predicate()``."""
    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


# ---- the search dialog -------------------------------------------------------------------------------


def test_search_lists_results_and_uses_the_chosen_quant_with_ollama(qapp, hub):
    used = []
    dialog = hsd.HfSearchDialog(None, on_use=used.append, query="qwen", auto_search=False)
    dialog.search()
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 3)
    repos = [dialog.results.topLevelItem(i).data(0, Qt.UserRole + 1) for i in range(3)]
    assert repos == ["unsloth/Qwen3.5-2B-GGUF", "bartowski/gated-GGUF", "ggml-org/tiny-GGUF"]
    assert dialog.more_button.isEnabled()
    # the first repo is selected; its listing arrives and Q4_K_M (the usual pick) is preselected
    assert dialog.selected_repo() == "unsloth/Qwen3.5-2B-GGUF"
    assert wait_for(lambda: dialog.selected_file() is not None)
    assert dialog.files.topLevelItemCount() == 2  # the vision projector is not a model
    assert dialog.selected_file().name == "Qwen3.5-2B-Q4_K_M.gguf"
    assert wait_for(lambda: dialog._hardware.get("vram_total_bytes"))
    item = dialog.files.currentItem()
    assert item.text(0) == "Q4_K_M" and item.text(1) == "1.2 GB" and item.text(2) == "Fits in GPU memory"
    assert "8.0 GB" in dialog.hardware_label.text()
    assert dialog.use_button.isEnabled()
    model = dialog.use_selected()
    assert model == "ollamapull/hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M"
    assert used == [model] and dialog.chosen_model == model and dialog.result() == QDialog.Accepted


def test_search_button_animates_and_a_typing_pause_searches(qapp, hub):
    # owner 2026-12-07: "i want this search button animated. also auto search when the user stops typing"
    dialog = hsd.HfSearchDialog(None, query="", auto_search=False)
    dialog.TYPING_PAUSE_MS = 0
    dialog._typing_timer.setInterval(0)
    dialog.search()
    assert dialog.search_button.text() in dialog.SEARCHING_FRAMES and dialog._search_anim.isActive()
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 3)
    assert wait_for(lambda: dialog.search_button.text() == dialog.SEARCH_TEXT)
    assert not dialog._search_anim.isActive()
    generation = dialog._generation
    dialog.query_edit.textEdited.emit(dialog.query_edit.text())  # same text: no new search
    assert wait_for(lambda: not dialog._typing_timer.isActive())
    assert dialog._generation == generation
    dialog.query_edit.setText("qwen")
    dialog.query_edit.textEdited.emit("qwen")  # what typing emits (setText alone does not)
    assert wait_for(lambda: dialog._generation == generation + 1)
    assert dialog._searched[0] == "qwen"
    assert wait_for(lambda: dialog.search_button.text() == dialog.SEARCH_TEXT)  # done before the dialog is deleted
    assert wait_for(lambda: not dialog._jobs)


def test_gated_repository_cannot_be_used(qapp, hub):
    dialog = hsd.HfSearchDialog(None, query="qwen", auto_search=False)
    dialog.search()
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 3)
    gated = next(dialog.results.topLevelItem(i) for i in range(3)
                 if dialog.results.topLevelItem(i).data(0, Qt.UserRole + 1) == "bartowski/gated-GGUF")
    assert "🔒" in gated.text(0)
    dialog.results.setCurrentItem(gated)
    assert wait_for(lambda: dialog.selected_file() is not None or dialog.files.topLevelItemCount() == 2)
    dialog.files.setCurrentItem(dialog.files.topLevelItem(0))
    assert not dialog.use_button.isEnabled()
    assert "Gated" in dialog.use_button.toolTip()
    assert dialog.use_selected() is None


def test_load_more_appends_the_next_page_and_errors_show(qapp, hub):
    dialog = hsd.HfSearchDialog(None, auto_search=False)
    dialog.search()
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 3)
    dialog.load_more()
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 4)
    assert not dialog.more_button.isEnabled()
    hub.status = 429
    dialog.search()
    assert wait_for(lambda: "rate limiting" in dialog.status_label.text())


def test_open_hf_search_puts_the_model_in_the_main_window(qapp, monkeypatch):
    owner = FakeOwner()

    monkeypatch.setattr(hsd.HfSearchDialog, "search", lambda self: None)
    # a normal window like the Progress Manager (owner 2026-12-07): it does not block, a second call raises it
    dialog = hsd.open_hf_search(owner)
    try:
        assert dialog.isVisible() and not dialog.isModal()
        assert hsd.open_hf_search(owner) is dialog
        dialog.on_use("ollamapull/hf.co/a/b-GGUF:Q4_K_M")
        assert owner.model_combo.currentText() == "ollamapull/hf.co/a/b-GGUF:Q4_K_M"
        assert any("ollamapull/hf.co/a/b-GGUF:Q4_K_M" in line for line in owner.logs)
    finally:
        dialog.setAttribute(Qt.WA_DeleteOnClose, False)
        dialog.close()
        dialog.deleteLater()
    # closed without "Use with Ollama": the field keeps its model
    second = hsd.open_hf_search(owner)
    assert second is not dialog
    second.setAttribute(Qt.WA_DeleteOnClose, False)
    second.close()
    second.deleteLater()
    assert owner.model_combo.currentText() == "ollamapull/hf.co/a/b-GGUF:Q4_K_M"  # unchanged


def test_is_hf_model():
    assert hsd.is_hf_model("ollamapull/hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M")
    assert hsd.is_hf_model("ollamapull/https://huggingface.co/unsloth/x-GGUF")
    assert not hsd.is_hf_model("ollamapull/qwen3.5:2b")
    assert not hsd.is_hf_model("hf.co/unsloth/x")  # not an ollamapull model
    assert not hsd.is_hf_model("gpt-5")


# ---- the dropdown entry --------------------------------------------------------------------------------


def _combo(items, text):
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItems(items)
    combo.setCurrentText(text)
    return combo


ITEMS = ["gpt-5", "claude-sonnet-5", "ollamapull/qwen3.5:2b", "ollamapull/gemma4:e4b", "ollama/qwen3.5:2b"]


def test_entry_sits_at_the_head_of_the_ollamapull_group_only_while_open(qapp):
    combo = _combo(ITEMS, "gpt-5")
    item = hsd.HfSearchComboItem(combo, lambda: None, lambda: "gpt-5")
    assert combo.count() == len(ITEMS) and item.index() == -1
    item.ensure_present()
    assert item.index() == 2 and combo.itemText(2) == hsd.SEARCH_ITEM_TEXT
    assert combo.currentText() == "gpt-5"
    item.ensure_present()  # once
    assert combo.count() == len(ITEMS) + 1
    item.remove()
    assert [combo.itemText(i) for i in range(combo.count())] == ITEMS and combo.currentText() == "gpt-5"


def test_entry_comes_first_when_a_hugging_face_model_is_selected(qapp):
    combo = _combo(ITEMS, "ollamapull/hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M")
    item = hsd.HfSearchComboItem(combo, lambda: None, lambda: "")
    item.ensure_present()
    assert item.index() == 0
    assert combo.currentText() == "ollamapull/hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M"
    item.remove()
    no_local = _combo(["gpt-5", "claude-sonnet-5"], "gpt-5")
    other = hsd.HfSearchComboItem(no_local, lambda: None, lambda: "")
    other.ensure_present()
    assert other.index() == 2  # the end of a list without ollamapull/ models


def test_choosing_the_entry_restores_the_model_and_opens_the_search(qapp):
    opened = []
    combo = _combo(ITEMS, "claude-sonnet-5")
    item = hsd.HfSearchComboItem(combo, lambda: opened.append(True), lambda: "claude-sonnet-5")
    item.ensure_present()
    combo.setCurrentIndex(item.index())  # what a click on the entry does
    assert item.is_search_index(combo.currentIndex()) and item.is_search_text(combo.currentText())
    item.chosen()
    assert wait_for(lambda: opened == [True], 2)
    assert combo.currentText() == "claude-sonnet-5" and item.index() == -1


def test_main_window_handlers_ignore_the_entry_and_redirect_to_the_search(qapp):
    import translator_gui

    gui = SimpleNamespace(model_var="claude-sonnet-5", _update_ollama_settings_button=lambda text: None)
    chosen = []
    gui._hf_search_item = SimpleNamespace(is_search_text=hsd.HfSearchComboItem.is_search_text,
                                          is_search_index=lambda index: index == 3,
                                          chosen=lambda: chosen.append(True))
    translator_gui.TranslatorGUI._on_model_text_changed(gui, hsd.SEARCH_ITEM_TEXT)
    assert gui.model_var == "claude-sonnet-5"  # never a model
    translator_gui.TranslatorGUI._on_model_index_changed(gui, 3)
    assert wait_for(lambda: chosen == [True], 2)
    assert gui.model_var == "claude-sonnet-5"


def test_main_window_wires_the_entry_and_its_opener():
    source = (SRC / "translator_gui.py").read_text(encoding="utf-8-sig")
    assert "HfSearchComboItem(\n            self.model_combo, self._open_hf_search" in source.replace("\r\n", "\n")
    assert "from hf_search_dialog import open_hf_search" in source
    # the long provider-prefix card list is gone from the welcome dialog
    assert "prefix_data" not in source and "WelcomeModelPage(self)" in source


# ---- the welcome page ----------------------------------------------------------------------------------


class FakeOwner(QWidget):
    """The parts of TranslatorGUI the welcome page and the search use."""

    def __init__(self, model="gpt-5", models=None):
        super().__init__()
        self.base_dir = str(SRC)
        self.config = {"glossary_mode_dialog_shown": False}
        self._model_all_values = list(models or [
            "gpt-5", "gpt-5-mini", "claude-sonnet-5", "gemini-3-pro", "or/deepseek/deepseek-v3.2",
            "authgpt/gpt-6-luna", "authcd/claude-sonnet-5", "authgem/gemini-4-neon", "authgem-vertex/gemini-3-flash",
            "authchatgpt/auto", "search/gemini", "autharena/claude", "ollamapull/qwen3.5:2b",
        ])
        self.model_combo = QComboBox(self)
        self.model_combo.setEditable(True)
        self.model_combo.addItems(self._model_all_values)
        self.model_combo.setCurrentText(model)
        self.model_var = model
        self.model_combo.currentTextChanged.connect(lambda t: setattr(self, "model_var", t))
        self.api_key_entry = QLineEdit(self)
        self.logs, self.saves, self.clicked = [], [], []
        for _key, label, _route, attr, handler in wmp.SIGN_INS:
            button = QPushButton(f"🔐 {label} Login", self)
            setattr(self, attr, button)
            if handler:
                setattr(self, handler, lambda h=handler: self.clicked.append(h))
            else:
                button.clicked.connect(lambda _c=False, a=attr: self.clicked.append(a))

    def save_config(self, show_message=True):
        self.saves.append(show_message)
        return True

    def append_log(self, text):
        self.logs.append(text)

    def _set_scan_phase_enabled(self, value):
        self.config["scan_phase_enabled"] = value


def test_sign_in_uses_a_route_model_then_the_main_window_sign_in(qapp):
    owner = FakeOwner()
    page = wmp.WelcomeModelPage(owner)
    assert page.stack.currentIndex() == 0
    assert page.sign_in("authcd")
    # owner 2026-12-15: the model is picked after the sign-in and its poll (this owner has no catalog poll)
    assert owner.model_combo.currentText() == "gpt-5"
    assert owner.clicked == ["_authcd_login_clicked"]
    owner.authcd_login_btn.setText("✅ Claude")
    page._mirror_sign_ins()
    assert owner.model_combo.currentText() == "authcd/claude-sonnet-5"
    page.sign_in("autharena")  # Arena's shared login controls: its button is clicked
    owner.autharena_login_btn.setText("✅ Arena")
    page._mirror_sign_ins()
    assert owner.clicked[-1] == "autharena_login_btn" and owner.model_var == "autharena/claude"
    owner.authgpt_login_btn.setText("✅ ChatGPT")
    page._mirror_sign_ins()
    assert page.sign_in_buttons["authgpt"].text() == "✓ ChatGPT"
    assert page.use_keyless("authchatgpt/") == "authchatgpt/auto"
    assert "authchatgpt/auto" in page.current_label.text()


def test_api_key_saves_the_model_and_key_into_the_main_window(qapp):
    owner = FakeOwner(model="claude-sonnet-5")
    page = wmp.WelcomeModelPage(owner)
    providers = [page.provider_combo.itemData(i) for i in range(page.provider_combo.count())]
    assert providers[:3] == ["openai", "anthropic", "gemini"] and "openrouter" in providers
    assert "authgpt" not in providers and "ollamapull" not in providers
    assert page.provider_combo.currentData() == "anthropic"  # the current model's provider
    page.provider_combo.setCurrentIndex(page.provider_combo.findData("openai"))
    assert [page.key_model_combo.itemText(i) for i in range(page.key_model_combo.count())] == ["gpt-5", "gpt-5-mini"]
    page.key_model_combo.setCurrentText("gpt-5-mini")
    page.key_edit.setText("sk-test-not-a-real-key")
    assert page.key_edit.echoMode() == QLineEdit.Password
    assert page.save_api_key()
    assert owner.model_combo.currentText() == "gpt-5-mini"
    assert owner.api_key_entry.text() == "sk-test-not-a-real-key"
    assert owner.saves == [False]
    assert not any("sk-test" in line for line in owner.logs)


def test_local_checks_suggest_a_fitting_ollama_model(qapp, monkeypatch):
    owner = FakeOwner()
    page = wmp.WelcomeModelPage(owner)
    page.show_tab(2)
    assert wait_for(lambda: page._hardware and page._ollama_status is not None)
    assert page.check_labels["ollama"].text().startswith("✓")
    assert page.check_labels["ram"].text() == "32.0 GB" and page.check_labels["vram"].text() == "8.0 GB"
    tags = [page.local_combo.itemData(i) for i in range(page.local_combo.count())]
    assert tags and all(t.split(":")[0] in wmp.SUGGESTED_FAMILIES for t in tags)
    # the largest qwen3.5 that fits 8 GB of GPU memory
    assert page.local_combo.currentData() == "qwen3.5:9b"
    assert "Fits in GPU memory" in page.local_combo.currentText()
    assert page.use_local() == "ollamapull/qwen3.5:9b" and owner.model_var == "ollamapull/qwen3.5:9b"
    assert page.ollama_button.isVisible() or not page.isVisible()
    opened = []
    monkeypatch.setattr(hsd, "open_hf_search", lambda o, parent=None: opened.append(o) or None)
    page.open_hf_search()
    assert opened == [owner]


def test_suggestion_rules():
    tags = wmp.suggested_tags(("qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b", "phi4:14b", "gemma4:e4b"))
    assert tags == ["qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b", "gemma4:e4b"]
    assert wmp.tag_billions("gemma4:e4b") == 4 and wmp.tag_billions("qwen3:0.6b") == 0.6
    assert wmp.pick_suggestion(tags) == "qwen3.5:4b"  # memory unknown
    assert wmp.pick_suggestion(tags, ram=8 * GIB) == "qwen3.5:4b"
    assert wmp.pick_suggestion(tags, ram=4 * GIB) == "qwen3.5:2b"
    assert wmp.pick_suggestion(tags, ram=64 * GIB, vram=24 * GIB) == "qwen3.5:9b"


# ---- the welcome dialog itself ---------------------------------------------------------------------------


def _run_welcome(monkeypatch, drive):
    import translator_gui

    owner = FakeOwner()
    seen = {}

    def fake_exec(dialog):
        dialog.show()
        QApplication.processEvents()
        seen["result"] = drive(dialog, owner, seen)
        wait_for(lambda: False, 0.7)  # the dialog's 0.5 s double-click lock ends before the dialog goes
        dialog.close()
        return 0

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    translator_gui.TranslatorGUI._show_glossary_mode_welcome(owner)
    return owner, seen


def _next(dialog):
    button = next(b for b in dialog.findChildren(QPushButton) if b.text().startswith(("Next", "✅ Get Started")))
    wait_for(lambda: button.isEnabled(), 2)
    button.click()
    QApplication.processEvents()


def test_welcome_page_four_is_the_compact_model_page_and_skip_still_works(qapp, monkeypatch):
    def drive(dialog, owner, seen):
        start_height = dialog.height()
        for _ in range(3):
            _next(dialog)
        page = dialog.findChild(wmp.WelcomeModelPage)
        seen["page_visible"] = page.isVisible()
        seen["title"] = next(l.text() for l in dialog.findChildren(QLabel) if "AI Model" in l.text())
        seen["shrunk"] = dialog.height() < start_height
        seen["prefix_cards"] = [l.text() for l in dialog.findChildren(QLabel) if l.text() == "<code>lr/</code>"]
        skip = next(b for b in dialog.findChildren(QPushButton) if b.text() == "Skip Welcome Setup")
        wait_for(lambda: skip.isEnabled(), 2)
        skip.click()
        seen["armed_only"] = owner.config["glossary_mode_dialog_shown"]
        skip.click()
        wait_for(lambda: False, 2.7)  # the "Click again to skip" reset timer fires while the dialog lives
        return dialog.result()

    owner, seen = _run_welcome(monkeypatch, drive)
    assert seen["page_visible"] and seen["title"] == "🤖 Choose Your AI Model"
    assert seen["shrunk"]
    assert seen["prefix_cards"] == []
    assert seen["armed_only"] is False
    assert owner.config["glossary_mode_dialog_shown"] is True and owner.saves
    assert seen["result"] == QDialog.Accepted


def test_welcome_get_started_saves_and_keeps_the_page_four_model(qapp, monkeypatch):
    def drive(dialog, owner, seen):
        for _ in range(3):
            _next(dialog)
        dialog.findChild(wmp.WelcomeModelPage).use_keyless("search/gemini")
        _next(dialog)
        _next(dialog)  # Get Started
        return dialog.result()

    owner, seen = _run_welcome(monkeypatch, drive)
    assert owner.config["glossary_mode_dialog_shown"] is True
    assert owner.config["auto_glossary_mode"] == "balanced"
    assert owner.model_var == "search/gemini" and owner.saves


# ---- review fixes --------------------------------------------------------------------------------------


def _shown_repos(dialog):
    return [dialog.results.topLevelItem(i).data(0, Qt.UserRole + 1) for i in range(dialog.results.topLevelItemCount())]


def test_results_follow_the_chosen_sort(qapp, hub):
    # "Recently updated" / "Trending": Hugging Face's order, not re-sorted by downloads
    hub.pages[0] = [hf_model("a/newest-GGUF", 5, 1, "2026-12-01T00:00:00.000Z"),
                    hf_model("b/older-GGUF", 500, 90, "2026-01-01T00:00:00.000Z")]
    dialog = hsd.HfSearchDialog(None, auto_search=False)
    for key, expected in (("updated", ["a/newest-GGUF", "b/older-GGUF"]), ("trending", ["a/newest-GGUF", "b/older-GGUF"]),
                          ("downloads", ["b/older-GGUF", "a/newest-GGUF"]), ("likes", ["b/older-GGUF", "a/newest-GGUF"])):
        dialog.sort_combo.blockSignals(True)
        dialog.sort_combo.setCurrentIndex(dialog.sort_combo.findData(key))
        dialog.sort_combo.blockSignals(False)
        dialog.results.clear()
        dialog.search()
        assert wait_for(lambda: dialog.results.topLevelItemCount() == 2), key
        assert _shown_repos(dialog) == expected, key
        assert dialog.results.isSortingEnabled() is (key != "trending"), key
    # Trending: a header click still sorts
    dialog.sort_combo.setCurrentIndex(dialog.sort_combo.findData("trending"))
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 2 and not dialog.results.isSortingEnabled())
    dialog._header_clicked(1)
    assert _shown_repos(dialog) == ["b/older-GGUF", "a/newest-GGUF"]


def hf_model(repo, downloads, likes, modified):
    from test_hf_search_core import _model

    entry = _model(repo, downloads, likes)
    entry["lastModified"] = modified
    return entry


def test_a_quant_two_files_share_cannot_be_used(qapp, hub):
    hub.tree.append({"type": "file", "path": "Qwen3.5-2B-Instruct-Q4_K_M.gguf", "size": 1,
                     "lfs": {"oid": "d" * 64, "size": int(1.3 * GIB)}})
    dialog = hsd.HfSearchDialog(None, query="qwen", auto_search=False)
    dialog.search()
    assert wait_for(lambda: dialog.files.topLevelItemCount() == 3)
    q4 = [dialog.files.topLevelItem(i) for i in range(3) if dialog.files.topLevelItem(i).text(0) == "Q4_K_M"]
    assert len(q4) == 2
    dialog.files.setCurrentItem(q4[0])
    assert not dialog.use_button.isEnabled() and "Several files" in dialog.use_button.toolTip()
    q8 = next(dialog.files.topLevelItem(i) for i in range(3) if dialog.files.topLevelItem(i).text(0) == "Q8_0")
    dialog.files.setCurrentItem(q8)
    assert dialog.use_button.isEnabled()


def test_the_selected_repo_is_listed_once(qapp, hub):
    # the first result's size lookup and its details share one listing (one revision request)
    dialog = hsd.HfSearchDialog(None, query="qwen", auto_search=False)
    dialog.search()
    assert wait_for(lambda: dialog.selected_file() is not None)
    assert wait_for(lambda: not dialog._listing_running and not dialog._prefetching)
    revisions = [p for p in hub.requests if "Qwen3.5-2B-GGUF/revision" in p]
    assert len(revisions) == 1, hub.requests


def test_choosing_the_entry_puts_the_index_back_on_the_previous_model(qapp):
    combo = _combo(ITEMS, "claude-sonnet-5")
    item = hsd.HfSearchComboItem(combo, lambda: None, lambda: "claude-sonnet-5")
    item.ensure_present()
    combo.setCurrentIndex(item.index())
    item.chosen()
    assert combo.currentIndex() == ITEMS.index("claude-sonnet-5") and combo.currentText() == "claude-sonnet-5"
    typed = _combo(ITEMS, "my-own/model")  # not in the list: only the text comes back
    other = hsd.HfSearchComboItem(typed, lambda: None, lambda: "my-own/model")
    other.ensure_present()
    typed.setCurrentIndex(other.index())
    other.chosen()
    assert typed.currentText() == "my-own/model" and other.index() == -1


def test_sign_in_without_a_route_model_falls_back_to_the_catalog_or_says_so(qapp, monkeypatch):
    import model_options

    owner = FakeOwner(models=["gpt-5", "authnan/"])
    page = wmp.WelcomeModelPage(owner)
    monkeypatch.setattr(model_options, "get_model_options", lambda: ["authnan/", "authds/flash", "search/gemini"])
    assert page.first_model("authds/") == "authds/flash"
    page.sign_in("authds")
    owner.authds_login_btn.setText("✅ DeepSeek")  # picked once signed in (owner 2026-12-15)
    page._mirror_sign_ins()
    assert owner.model_var == "authds/flash" and owner.clicked == ["_authds_login_clicked"]
    assert page.use_keyless("search/gemini") == "search/gemini"
    page.sign_in("authnan")  # only the bare prefix exists: the model stays, the page says why
    owner.authnan_login_btn.setText("✅ NanoGPT")
    page._mirror_sign_ins()
    assert owner.model_var == "search/gemini" and owner.clicked[-1] == "_authnan_login_clicked"
    assert "No authnan/ model found" in page.current_label.text()
    assert page.use_keyless("authchatgpt/") is None
    assert "No authchatgpt/ model found" in page.current_label.text()


def test_ollama_install_progress_goes_over_an_open_modal_window(qapp, monkeypatch):
    from ollama_settings_dialog import OllamaRouteButtonController

    owner = FakeOwner()
    modal = QDialog()
    button = QPushButton()
    controller = OllamaRouteButtonController(button, owner, lambda: "ollamapull/qwen3.5:2b", owner)
    monkeypatch.setattr(controller, "_start_job", lambda *a, **k: None)
    monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: modal))
    controller._begin_install()
    assert controller._progress_dialog.parent() is modal  # the welcome dialog: its Cancel can be clicked
    controller._progress_dialog.close()
    monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: None))
    controller._progress_dialog = None
    controller._begin_install()
    assert controller._progress_dialog.parent() is owner  # no modal window: the main window, as before
    controller._progress_dialog.close()



# ---- screenshot review fixes -----------------------------------------------------------------------------


def test_split_files_show_their_whole_size_and_can_be_used(qapp, hub):
    hub.tree = [
        {"type": "file", "path": "Q8/M-Q8_0-00001-of-00002.gguf", "size": 1, "lfs": {"oid": "a" * 64, "size": 10_000_000}},
        {"type": "file", "path": "Q8/M-Q8_0-00002-of-00002.gguf", "size": 1, "lfs": {"oid": "b" * 64, "size": 10 * GIB}},
        {"type": "file", "path": "M-UD-Q4_K_M.gguf", "size": 1, "lfs": {"oid": "c" * 64, "size": 3 * GIB}},
        {"type": "file", "path": "M-Q6_K.gguf", "size": 1, "lfs": {"oid": "d" * 64, "size": 5 * GIB}},
    ]
    dialog = hsd.HfSearchDialog(None, query="m", auto_search=False)
    dialog.search()
    assert wait_for(lambda: dialog.selected_file() is not None)
    # Unsloth's "UD-Q4_K_M" is the usual pick too
    assert dialog.selected_file().name == "M-UD-Q4_K_M.gguf"
    assert dialog.use_button.isEnabled() and dialog.use_note.text() == ""
    split = next(dialog.files.topLevelItem(i) for i in range(dialog.files.topLevelItemCount())
                 if dialog.files.topLevelItem(i).data(0, Qt.UserRole).split)
    assert split.text(1) == "10.0 GB (split)"  # all shards, not the 10 MB first one
    assert split.text(2) == "Fits in RAM (partly on the GPU)"  # past the test PC's 8 GB GPU
    dialog.files.setCurrentItem(split)
    # Glossarion pulls the parts itself (ollamapull._pull_split): usable, with a grey note saying so
    assert dialog.use_button.isEnabled()
    assert dialog.use_note.text().startswith("Split into 2 files: Glossarion downloads them")
    assert "#9aa0a6" in dialog.use_note.styleSheet()
    # the off buttons look off (dialog_button alone keeps its colours when disabled)
    for button in (dialog.use_button, dialog.more_button, dialog.open_button):
        assert "QPushButton:disabled" in button.styleSheet()


def test_welcome_page_lets_the_welcome_gradient_through(qapp):
    """The main window's sheet paints every QWidget #1e1e1e; the page and its tab widgets stay transparent,
    like the welcome dialog's other pages."""
    owner = FakeOwner()
    page = wmp.WelcomeModelPage(owner)
    assert page.objectName() == "welcomeModelPage" and page.stack.objectName() == "welcomeModelStack"
    tabs = [page.stack.widget(i).layout().itemAt(0).widget() for i in range(page.stack.count())]
    assert [t.objectName() for t in tabs] == ["welcomeModelTab"] * 3
    rule = wmp.PAGE_STYLE.strip().splitlines()[0]
    for name in ("QWidget#welcomeModelPage", "QStackedWidget#welcomeModelStack", "QWidget#welcomeModelTab"):
        assert name in rule
    assert "background: transparent" in rule


def test_voice_models_are_used_with_koboldcpp(qapp, hub):
    dialog = hsd.HfSearchDialog(None, auto_search=False)
    assert dialog.kinds() == ("text", "vision")                         # what Ollama runs, by default
    dialog.set_kinds(("voice",))                                          # searches by itself
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 1)
    assert dialog.selected_repo() == "someone/tts-GGUF" and dialog._searched[2] == ("voice",)
    assert [k for k, b in dialog.type_buttons.items() if b.isChecked()] == ["voice"]
    assert wait_for(lambda: dialog.selected_file() is not None)
    assert dialog.use_button.isEnabled()
    assert dialog.use_button.text() == "Use with KoboldCpp" and not dialog.use_button.icon().isNull()
    expected = f"koboldpull/hf.co/someone/tts-GGUF/{dialog.selected_file().path}"
    assert dialog.use_button.toolTip() == f"Set the model to {expected}"
    assert "asks before downloading" in dialog.use_note.text()
    assert wait_for(lambda: not dialog._jobs)
    assert dialog.use_selected() == expected
    dialog.deleteLater()


def test_kobold_confirm_asks_on_the_qt_thread_and_waits(qapp, monkeypatch):
    import threading

    import koboldpull
    from PySide6.QtWidgets import QMessageBox, QWidget

    window = QWidget()
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(threading.current_thread()) or QMessageBox.Yes))
    hsd.install_kobold_confirm(window)
    try:
        answers = []
        worker = threading.Thread(target=lambda: answers.append(koboldpull._confirm[0]("t", "text")))
        worker.start()
        assert wait_for(lambda: answers)
        worker.join(5)
        assert answers == [True] and asked == [threading.main_thread()]
    finally:
        koboldpull.set_confirm(None)
        window.deleteLater()


def test_every_pool_has_search_hugging_face_beside_its_region_field(qapp, monkeypatch):
    # owner 2026-12-08: in every pool and the Schedules tab, next to Region, whatever prefix is typed
    import multi_api_key_manager as mkm

    owner = FakeOwner()
    statuses = []
    manager = SimpleNamespace(translator_gui=owner, _show_status=statuses.append)
    manager._open_pool_hf_search = lambda combo: mkm.MultiAPIKeyDialog._open_pool_hf_search(manager, combo)
    monkeypatch.setattr(hsd.HfSearchDialog, "search", lambda self: None)
    combo = QComboBox()
    combo.setEditable(True)
    combo.setCurrentText("gpt-5.4")
    region = QLineEdit("us-east5")
    manager._open_pool_hf_search = (lambda combo, pool=None:
                                    mkm.MultiAPIKeyDialog._open_pool_hf_search(manager, combo, pool))
    row = mkm.MultiAPIKeyDialog._region_with_hf_search(manager, region, combo, "tts")
    button = combo._hf_search_button
    assert button.parent() is row and region.parent() is row and button.isEnabled()
    button.click()
    dialog = owner._hf_search_dialog
    try:
        dialog.on_use("ollamapull/hf.co/a/b-GGUF:Q4_K_M")
        assert combo.currentText() == "ollamapull/hf.co/a/b-GGUF:Q4_K_M"   # this pool's field
        assert owner.model_combo.currentText() != combo.currentText()      # not the main window's
        assert statuses and "ollamapull/hf.co/a/b-GGUF:Q4_K_M" in statuses[-1]
        assert dialog.kinds() == ("voice",)                               # opened from Audio/TTS
        # the main window opening the same window points it back at the main model field (text + vision)
        assert hsd.open_hf_search(owner) is dialog
        assert dialog.kinds() == ("text", "vision")
        dialog.on_use("ollamapull/hf.co/c/d-GGUF:Q8_0")
        assert owner.model_combo.currentText() == "ollamapull/hf.co/c/d-GGUF:Q8_0"
        assert combo.currentText() == "ollamapull/hf.co/a/b-GGUF:Q4_K_M"
    finally:
        dialog.setAttribute(Qt.WA_DeleteOnClose, False)
        dialog.close()
        dialog.deleteLater()
        row.deleteLater()
        combo.deleteLater()
    source = (Path(mkm.__file__)).read_text(encoding="utf-8")
    assert source.count("self._region_with_hf_search(") == 4   # Translation, Fallback, Glossary, dedicated pools

def test_type_toggles_combine_and_none_checked_searches_every_type(qapp, hub):
    hub.typed.append(hf_model_entry := {"id": "someone/vl-GGUF", "author": "someone", "downloads": 700,
                                        "likes": 2, "pipeline_tag": "image-text-to-text", "tags": ["gguf"]})
    dialog = hsd.HfSearchDialog(None, auto_search=False)
    dialog.search()
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 4)      # text + vision merged
    assert "someone/vl-GGUF" in _shown_repos(dialog)
    dialog.type_buttons["text"].setChecked(False)                          # vision only
    assert wait_for(lambda: _shown_repos(dialog) == ["someone/vl-GGUF"])
    dialog.type_buttons["vision"].setChecked(False)                        # none: every type
    assert wait_for(lambda: dialog.results.topLevelItemCount() == 3 and dialog._searched[2] == ())
    assert hf_model_entry["id"] not in _shown_repos(dialog)                # the untyped page has no extras
    assert wait_for(lambda: not dialog._jobs)
