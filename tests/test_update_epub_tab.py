"""The Progress Manager's "+ Update EPUB" tab (src/update_epub_tab.py): EPUB books only,
the Current / After update panels coloured by status, the spinner while the EPUBs are read
on a worker thread, and Update applying the shown plan and refreshing the Progress Manager."""

import os
import sys
import threading
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import source_update  # noqa: E402
from parity import progress_legacy as pl  # noqa: E402
from test_source_update import book, make_epub  # noqa: E402,F401  (book is a fixture)

GREEN, ORANGE, RED = (source_update.STATUS_COLOURS[s] for s in (
    source_update.STATUS_NEW, source_update.STATUS_OVERWRITTEN, source_update.STATUS_DELETED))


@pytest.fixture(autouse=True)
def delete_widgets_after_test():
    """Close and delete every window a test built (Linux CI crashes at exit otherwise)."""
    from PySide6.QtCore import QCoreApplication, QEvent

    app = pl.qapp()
    before = list(app.topLevelWidgets())
    yield
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _revised(book):
    """Chapters 1, 3, 4, 5, 6 with chapter 3's text changed: all four statuses."""
    return str(make_epub(book["books"] / "Novel revised.epub", [1, 3, 4, 5, 6], texts={3: "Revised 3"}))


def _window(book, **attrs):
    host = pl.make_host(pl.current_rg(), dict(book["config"]), **attrs)
    window = host._build_progress_manager_window(
        "Progress Manager", tab_names=("translation", "glossary", "images", "update_epub"))
    window._pm_add_file(os.path.abspath(book["source"]), "Novel 1-3")
    return host, window


def _open_tab(window):
    window._pm_show_tab("update_epub")
    page = window._pm_tab_pages["update_epub"]._ue_page
    return page


def _wait(page):
    assert pl.pump(10, until=lambda: not page.is_loading(), timeout=10)


def _rows(widget):
    out = []
    for i in range(widget.count()):
        item = widget.item(i)
        out.append((item.text(), item.data(0x0100), item.foreground().color().name()))
    return out


def _tab_text(window):
    tabs = window._pm_tabs
    return tabs.tabText(tabs.indexOf(window._pm_tab_pages["update_epub"]))


def test_tab_only_for_epub_books(book, tmp_path):
    host = pl.make_host(pl.current_rg(), dict(book["config"]))
    window = host._show_retranslation_shell_then_build(book["source"])
    tabs = window._pm_tabs
    page = window._pm_tab_pages["update_epub"]
    assert tabs.indexOf(page) == tabs.count() - 1
    assert _tab_text(window) == source_update.TAB_TITLE == "+ Update EPUB"
    assert not tabs.tabIcon(tabs.indexOf(page)).isNull()  # Halgakos.ico
    pl.pump(30, until=lambda: window._pm_page_data, timeout=10)

    (tmp_path / "text").mkdir()
    source, _out, config = pl.text_workspace(tmp_path / "text")
    host = pl.make_host(pl.current_rg(), config)
    window = host._show_retranslation_shell_then_build(str(source))
    assert "update_epub" not in window._pm_tab_pages
    assert "update_epub" not in window._pm_tab_factories
    pl.pump(30, until=lambda: window._pm_page_data or not window.isVisible(), timeout=10)


def test_loading_widget_shows_until_the_worker_is_done(book, monkeypatch):
    release = threading.Event()
    real = source_update.current_files

    def slow(*args, **kwargs):
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(source_update, "current_files", slow)
    _host, window = _window(book)
    page = _open_tab(window)
    assert page.is_loading()
    assert page.stack.currentWidget() is page.loading
    assert page.loading.text_label.text() == source_update.LOADING
    assert _tab_text(window) == "⏳ Loading Update EPUB…"
    assert not page.pick_button.isEnabled() and not page.update_button.isEnabled()
    pl.pump(20, timeout=0.2)
    assert page.stack.currentWidget() is page.loading  # still reading
    release.set()
    _wait(page)
    assert page.stack.currentWidget() is page.panels
    assert _tab_text(window) == "+ Update EPUB"
    assert page.current_list.count() == 3 and page.after_list.count() == 0
    assert page.pick_button.isEnabled() and not page.update_button.isEnabled()


def test_rows_coloured_by_status(book):
    revised = _revised(book)
    host, window = _window(book)
    host._update_epub_pick_file = lambda parent, source: revised
    page = _open_tab(window)
    _wait(page)
    # before a pick: the current files in the default colour with their translation status
    assert [r[1] for r in _rows(page.current_list)] == ["", "", ""]
    assert _rows(page.current_list)[0][0] == "1. chapter0001.xhtml  [completed]"
    assert not page.counts_label.isVisibleTo(page) and not page.warning_label.isVisibleTo(page)

    assert page.pick_new_epub() == revised
    assert page.stack.currentWidget() is page.loading
    _wait(page)
    current = _rows(page.current_list)
    assert [(r[1], r[2]) for r in current] == [
        ("unchanged", current[0][2]), ("deleted", RED), ("overwritten", ORANGE)]
    assert current[0][2] not in (GREEN, ORANGE, RED)
    after = _rows(page.after_list)
    assert [(r[1], r[2]) for r in after][1:] == [
        ("overwritten", ORANGE), ("new", GREEN), ("new", GREEN), ("new", GREEN)]
    assert page.current_list.item(2).font().bold()  # a translated chapter is overwritten
    assert page.counts_label.text().count("<span") == 3
    assert "3 new" in page.counts_label.text() and "1 unchanged" in page.counts_label.text()
    assert page.warning_label.isVisibleTo(page)
    assert page.warning_label.text() == (
        "Warning: 1 current HTML file will be overwritten with different content (1 translated).")
    assert page.new_label.text() == "Novel revised.epub"
    assert page.update_button.isEnabled()


def test_refused_pick_is_shown_and_keeps_the_current_panel(book):
    host, window = _window(book)
    host._update_epub_pick_file = lambda parent, source: book["source"]
    refused = []
    host._update_epub_refuse = lambda parent, message: refused.append(message)
    page = _open_tab(window)
    _wait(page)
    page.pick_new_epub()
    _wait(page)
    assert refused == [source_update.REFUSE_SAME_FILE]
    assert page.current_list.count() == 3 and page.after_list.count() == 0
    assert not page.update_button.isEnabled()


def test_update_applies_and_refreshes(book):
    revised = _revised(book)
    confirmed, refreshed = [], []
    host, window = _window(book)
    host._update_epub_pick_file = lambda parent, source: revised

    def confirm(parent, plan, text=None):
        confirmed.append((plan, text))
        return True

    host._update_epub_confirm = confirm
    host._refresh_progress_managers_after_source_update = lambda path: refreshed.append(path)
    page = _open_tab(window)
    _wait(page)
    page.pick_new_epub()
    _wait(page)
    comparison = page.comparison
    pl.MESSAGES.clear()
    page.update_button.click()
    assert confirmed == [(comparison.plan, comparison.confirm_text)]
    assert refreshed == [comparison.source_path]
    assert os.path.isfile(book["source"] + ".bak")
    assert pl.MESSAGES and "Novel 1-3.epub.bak" in pl.MESSAGES[-1][2]
    _wait(page)  # the open page reads the updated book again
    assert page.current_list.count() == 5 and not page.update_button.isEnabled()


def test_update_cancelled_changes_nothing(book):
    revised = _revised(book)
    host, window = _window(book)
    host._update_epub_pick_file = lambda parent, source: revised
    host._update_epub_confirm = lambda parent, plan, text=None: False
    page = _open_tab(window)
    _wait(page)
    page.pick_new_epub()
    _wait(page)
    assert page.apply_update() is None
    assert not os.path.exists(book["source"] + ".bak")
