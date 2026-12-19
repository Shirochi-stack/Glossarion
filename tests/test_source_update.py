"""Update EPUB (src/source_update.py): plan summary, apply, refusals, PySide6 wiring."""

import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import progress_core  # noqa: E402
import source_update  # noqa: E402


def make_epub(path, chapters, texts=None, folder=""):
    """A minimal EPUB whose spine is ``chapters`` (numbers -> chapterNNNN.xhtml).

    ``texts`` replaces the paragraph of the given chapter numbers; ``folder``
    ("Text/") puts the chapters in a sub-folder of OEBPS.
    """
    texts = texts or {}
    manifest = []
    spine = []
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        for number in chapters:
            name = f"{folder}chapter{number:04d}.xhtml"
            zf.writestr(
                f"OEBPS/{name}",
                f"<html><body><h1>Chapter {number}</h1>"
                f"<p>{texts.get(number, f'Text {number}')}</p></body></html>",
            )
            manifest.append(
                f'<item id="c{number}" href="{name}" media-type="application/xhtml+xml"/>'
            )
            spine.append(f'<itemref idref="c{number}"/>')
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
            'version="3.0"><metadata/><manifest>' + "".join(manifest)
            + "</manifest><spine>" + "".join(spine) + "</spine></package>",
        )
    return path


@pytest.fixture
def book(tmp_path, monkeypatch):
    """A book "Novel 1-3.epub" with chapters 1-3 translated, and "Novel 1-6.epub"
    whose spine is 1, 3, 4, 5, 6 (chapter 2 was removed)."""
    monkeypatch.delenv("OUTPUT_DIRECTORY", raising=False)
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    # the Progress Manager refresh records the source in the Library registry
    monkeypatch.setenv("GLOSSARION_LIBRARY_DIR", str(tmp_path / "_library"))
    books = tmp_path / "books"
    books.mkdir()
    out_root = tmp_path / "out"
    source = make_epub(books / "Novel 1-3.epub", [1, 2, 3])
    newer = make_epub(books / "Novel 1-6.epub", [1, 3, 4, 5, 6])
    output_dir = out_root / "Novel 1-3"
    output_dir.mkdir(parents=True)
    chapters = {}
    for number in (1, 2, 3):
        out_name = f"response_chapter{number:04d}.html"
        (output_dir / out_name).write_text(f"<p>Translated {number}</p>", encoding="utf-8")
        chapters[str(number)] = {
            "actual_num": number,
            "content_hash": f"hash{number}",
            "output_file": out_name,
            "status": "completed",
            "original_basename": f"chapter{number:04d}.xhtml",
            "qa_issues_found": ["note"] if number == 3 else [],
            "last_updated": 1.0,
        }
    progress = {"chapters": chapters, "chapter_chunks": {}, "version": "2.1"}
    (output_dir / "translation_progress.json").write_text(
        json.dumps(progress), encoding="utf-8"
    )
    config = {"output_directory": str(out_root)}
    return {
        "source": str(source),
        "newer": str(newer),
        "output_dir": str(output_dir),
        "config": config,
        "books": books,
    }


def test_plan_counts_kept_new_missing(book):
    plan = source_update.plan_update(book["source"], book["newer"], config=book["config"])
    assert plan.output_dir == book["output_dir"]
    assert (plan.old_chapters, plan.new_chapters) == (3, 5)
    assert (plan.kept, plan.new, plan.missing) == (2, 3, 1)
    assert plan.missing_files == ["chapter0002.xhtml"]
    assert plan.backup_path == book["source"] + ".bak"
    text = plan.text
    assert "Current file: Novel 1-3.epub (3 chapters)" in text
    assert "New file: Novel 1-6.epub (5 chapters)" in text
    assert "Kept (translated chapters found in the new file): 2" in text
    assert "New chapters (pending): 3" in text
    assert "Missing from the new file: 1 (their translations stay in the output folder)" in text
    assert "chapter0002.xhtml" in text
    assert "Novel 1-3.epub.bak" in text
    # planning changes nothing
    assert not os.path.exists(book["source"] + ".bak")


def test_apply_keeps_progress_and_adds_pending(book):
    progress_path = Path(book["output_dir"]) / "translation_progress.json"
    before = json.loads(progress_path.read_text(encoding="utf-8"))
    plan = source_update.plan_update(book["source"], book["newer"], config=book["config"])
    result = source_update.apply_update(plan, config=book["config"])

    assert result.backup_path == book["source"] + ".bak"
    # the original is kept as .bak, the new file sits under the old name
    with zipfile.ZipFile(result.backup_path) as zf:
        assert "OEBPS/chapter0002.xhtml" in zf.namelist()
    with zipfile.ZipFile(book["source"]) as zf:
        assert "OEBPS/chapter0006.xhtml" in zf.namelist()
    assert os.path.isfile(book["newer"])  # copied, not moved
    assert "Novel 1-3.epub.bak" in result.message

    after = json.loads(progress_path.read_text(encoding="utf-8"))
    for key in ("1", "2", "3"):
        assert after["chapters"][key]["status"] == "completed"
        assert after["chapters"][key]["output_file"] == before["chapters"][key]["output_file"]
    assert after["chapters"]["3"]["qa_issues_found"] == ["note"]
    for number in (1, 2, 3):
        assert (Path(book["output_dir"]) / f"response_chapter{number:04d}.html").is_file()

    # the refreshed rows: 1 and 3 completed, 4-6 not translated yet
    assert result.book is not None
    statuses = {
        info["original_filename"]: info["status"]
        for info in result.book.data["chapter_display_info"]
        if "opf_position" in info
    }
    assert statuses == {
        "chapter0001.xhtml": "completed",
        "chapter0003.xhtml": "completed",
        "chapter0004.xhtml": "not_translated",
        "chapter0005.xhtml": "not_translated",
        "chapter0006.xhtml": "not_translated",
    }
    summary = progress_core.compute_book_summary(book["source"], book["config"])
    assert summary.chapters_completed == 2


def test_second_backup_is_numbered(book):
    first = source_update.apply_update(
        source_update.plan_update(book["source"], book["newer"], config=book["config"]),
        config=book["config"],
    )
    newest = make_epub(book["books"] / "Novel 1-8.epub", [1, 3, 4, 5, 6, 7, 8])
    plan = source_update.plan_update(book["source"], str(newest), config=book["config"])
    assert plan.backup_path == book["source"] + ".bak2"
    assert (plan.kept, plan.new, plan.missing) == (2, 5, 0)
    second = source_update.apply_update(plan, config=book["config"])
    assert first.backup_path == book["source"] + ".bak"
    assert second.backup_path == book["source"] + ".bak2"
    assert os.path.isfile(first.backup_path) and os.path.isfile(second.backup_path)
    assert source_update.backup_path_for(book["source"]) == book["source"] + ".bak3"


def test_refuses_running_job(book):
    with pytest.raises(source_update.UpdateRefused) as exc:
        source_update.plan_update(
            book["source"], book["newer"], config=book["config"], job_running=lambda: True
        )
    assert str(exc.value) == source_update.REFUSE_RUNNING
    plan = source_update.plan_update(book["source"], book["newer"], config=book["config"])
    owner = progress_core.ProgressOwner(book["config"], job_running=lambda: True)
    with pytest.raises(source_update.UpdateRefused) as exc:
        source_update.apply_update(plan, owner=owner)
    assert str(exc.value) == source_update.REFUSE_RUNNING
    assert not os.path.exists(book["source"] + ".bak")


def test_refuses_same_file(book):
    with pytest.raises(source_update.UpdateRefused) as exc:
        source_update.plan_update(book["source"], book["source"], config=book["config"])
    assert str(exc.value) == source_update.REFUSE_SAME_FILE


def test_refuses_not_an_epub(book, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("hello", encoding="utf-8")
    broken = tmp_path / "broken.epub"
    broken.write_text("not a zip", encoding="utf-8")
    for path in (text, broken):
        with pytest.raises(source_update.UpdateRefused) as exc:
            source_update.plan_update(book["source"], str(path), config=book["config"])
        assert str(exc.value) == source_update.REFUSE_NOT_EPUB.format(name=path.name)
    assert source_update.check_refusal("") == source_update.REFUSE_NO_BOOK
    assert source_update.check_refusal(str(text)) == (
        source_update.REFUSE_SOURCE_NOT_EPUB.format(name="notes.txt")
    )


def test_failed_copy_puts_the_original_back(book, monkeypatch):
    plan = source_update.plan_update(book["source"], book["newer"], config=book["config"])
    original = Path(book["source"]).read_bytes()

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(source_update.shutil, "copyfile", boom)
    with pytest.raises(source_update.UpdateRefused) as exc:
        source_update.apply_update(plan, config=book["config"])
    assert "disk full" in str(exc.value)
    assert Path(book["source"]).read_bytes() == original
    assert not os.path.exists(book["source"] + ".bak")


# ---------------------------------------------------------------------------
# The "+ Update EPUB" tab: Current / After update panels
# ---------------------------------------------------------------------------


def _panel(rows):
    return [(row.name, row.status, row.counterpart, row.translation) for row in rows]


def test_current_files_lists_the_spine_with_translation(book):
    comparison = source_update.current_files(book["source"], config=book["config"])
    assert comparison.plan is None and comparison.after == []
    assert comparison.output_dir == book["output_dir"]
    assert _panel(comparison.current) == [
        ("chapter0001.xhtml", "", "", "completed"),
        ("chapter0002.xhtml", "", "", "completed"),
        ("chapter0003.xhtml", "", "", "completed"),
    ]
    assert comparison.counts_text == "" and comparison.warning_text == ""
    with pytest.raises(source_update.UpdateRefused) as exc:
        source_update.current_files(str(book["books"] / "notes.txt"))
    assert str(exc.value) == source_update.REFUSE_SOURCE_NOT_EPUB.format(name="notes.txt")


def test_compare_marks_new_overwritten_deleted_unchanged(book):
    newer = make_epub(
        book["books"] / "Novel 1-6 revised.epub", [1, 3, 4, 5, 6], texts={3: "Revised 3"}
    )
    comparison = source_update.compare_update(book["source"], str(newer), config=book["config"])
    assert _panel(comparison.current) == [
        ("chapter0001.xhtml", "unchanged", "chapter0001.xhtml", "completed"),
        ("chapter0002.xhtml", "deleted", "", "completed"),
        ("chapter0003.xhtml", "overwritten", "chapter0003.xhtml", "completed"),
    ]
    assert _panel(comparison.after) == [
        ("chapter0001.xhtml", "unchanged", "chapter0001.xhtml", "completed"),
        ("chapter0003.xhtml", "overwritten", "chapter0003.xhtml", "completed"),
        ("chapter0004.xhtml", "new", "", ""),
        ("chapter0005.xhtml", "new", "", ""),
        ("chapter0006.xhtml", "new", "", ""),
    ]
    assert [r.position for r in comparison.after] == [0, 1, 2, 3, 4]
    assert (comparison.new, comparison.overwritten, comparison.deleted, comparison.unchanged) == (
        3, 1, 1, 1
    )
    assert comparison.counts_text == "3 new · 1 overwritten · 1 deleted · 1 unchanged"
    assert comparison.warning_text == (
        "Warning: 1 current HTML file will be overwritten with different content (1 translated)."
    )
    # the plan is plan_update's, so Update applies exactly what was shown
    plan = source_update.plan_update(book["source"], str(newer), config=book["config"])
    assert comparison.plan == plan
    assert comparison.confirm_text == (
        comparison.counts_text + "\n" + comparison.warning_text + "\n\n" + plan.text
    )
    # comparing changes nothing
    assert not os.path.exists(book["source"] + ".bak")


def test_compare_only_added_files_has_no_warning(book):
    comparison = source_update.compare_update(book["source"], book["newer"], config=book["config"])
    assert comparison.overwritten == 0
    assert comparison.warning_text == ""
    assert comparison.counts_text == "3 new · 0 overwritten · 1 deleted · 2 unchanged"
    assert comparison.confirm_text.startswith(comparison.counts_text + "\n\n")


def test_compare_without_output_folder_matches_by_file_name(book, tmp_path):
    """No progress to match: the path inside the EPUB, then a unique file name."""
    moved = make_epub(
        book["books"] / "Novel moved.epub", [1, 2, 3], texts={2: "Changed"}, folder="Text/"
    )
    config = {"output_directory": str(tmp_path / "elsewhere")}
    comparison = source_update.compare_update(book["source"], str(moved), config=config)
    assert _panel(comparison.current) == [
        ("chapter0001.xhtml", "unchanged", "Text/chapter0001.xhtml", ""),
        ("chapter0002.xhtml", "overwritten", "Text/chapter0002.xhtml", ""),
        ("chapter0003.xhtml", "unchanged", "Text/chapter0003.xhtml", ""),
    ]
    assert comparison.warning_text == (
        "Warning: 1 current HTML file will be overwritten with different content."
    )
    assert source_update.current_files(book["source"], config=config).current[0].translation == ""


def test_compare_refuses_like_plan_update(book):
    with pytest.raises(source_update.UpdateRefused) as exc:
        source_update.compare_update(book["source"], book["source"], config=book["config"])
    assert str(exc.value) == source_update.REFUSE_SAME_FILE
    with pytest.raises(source_update.UpdateRefused) as exc:
        source_update.compare_update(
            book["source"], book["newer"], config=book["config"], job_running=True
        )
    assert str(exc.value) == source_update.REFUSE_RUNNING
    # the Current panel still shows while a job runs
    owner = progress_core.ProgressOwner(book["config"], job_running=lambda: True)
    assert len(source_update.current_files(book["source"], owner=owner).current) == 3


# ---------------------------------------------------------------------------
# PySide6: the buttons, the confirmation and the Progress Manager refresh
# ---------------------------------------------------------------------------


@pytest.fixture
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def _gui(book, *, new_path, confirm=True, running=False):
    from Retranslation_GUI import RetranslationMixin

    gui = RetranslationMixin()
    gui.config = dict(book["config"])
    gui.calls = {"messages": [], "confirm": [], "logs": [], "refreshed": []}
    gui._progress_manager_current_input_paths = lambda: [book["source"]]
    gui._is_any_process_running = lambda: running
    gui._update_epub_pick_file = lambda parent, source: new_path
    gui.append_log = lambda text: gui.calls["logs"].append(text)

    def _confirm(parent, plan):
        gui.calls["confirm"].append(plan)
        return confirm

    gui._update_epub_confirm = _confirm
    gui._styled_msgbox = lambda icon, parent, title, message, buttons=None: gui.calls[
        "messages"
    ].append((title, message))
    gui._refresh_progress_managers_after_source_update = (
        lambda path: gui.calls["refreshed"].append(path)
    )
    return gui


def test_qt_update_confirmed_replaces_and_refreshes(qt_app, book):
    gui = _gui(book, new_path=book["newer"], confirm=True)
    result = gui.update_source_epub()
    assert result is not None and result.backup_path == book["source"] + ".bak"
    plan = gui.calls["confirm"][0]
    assert (plan.kept, plan.new, plan.missing) == (2, 3, 1)
    assert gui.calls["refreshed"] == [book["source"]]
    assert gui.calls["messages"][-1][0] == source_update.TITLE
    assert "Novel 1-3.epub.bak" in gui.calls["messages"][-1][1]
    with zipfile.ZipFile(book["source"]) as zf:
        assert "OEBPS/chapter0006.xhtml" in zf.namelist()


def test_qt_update_cancelled_changes_nothing(qt_app, book):
    original = Path(book["source"]).read_bytes()
    gui = _gui(book, new_path=book["newer"], confirm=False)
    assert gui.update_source_epub() is None
    assert len(gui.calls["confirm"]) == 1
    assert Path(book["source"]).read_bytes() == original
    assert not os.path.exists(book["source"] + ".bak")
    assert gui.calls["refreshed"] == []
    # no file picked: no summary at all
    gui = _gui(book, new_path="", confirm=True)
    assert gui.update_source_epub() is None
    assert gui.calls["confirm"] == []


def test_qt_update_refusals_are_shown(qt_app, book):
    gui = _gui(book, new_path=book["newer"], running=True)
    assert gui.update_source_epub() is None
    assert gui.calls["messages"] == [(source_update.TITLE, source_update.REFUSE_RUNNING)]
    gui = _gui(book, new_path=book["source"])
    assert gui.update_source_epub() is None
    assert gui.calls["messages"] == [(source_update.TITLE, source_update.REFUSE_SAME_FILE)]
    gui = _gui(book, new_path=book["newer"])
    gui._progress_manager_current_input_paths = lambda: []
    assert gui.update_source_epub() is None
    assert gui.calls["messages"] == [(source_update.TITLE, source_update.REFUSE_NO_BOOK)]
    assert not os.path.exists(book["source"] + ".bak")


def test_qt_confirm_dialog_update_and_cancel(qt_app, book):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox
    from Retranslation_GUI import RetranslationMixin

    plan = source_update.plan_update(book["source"], book["newer"], config=book["config"])
    gui = RetranslationMixin()
    seen = []

    def _press(label):
        def _click():
            for widget in QApplication.topLevelWidgets():
                if isinstance(widget, QMessageBox) and widget.isVisible():
                    seen.append((widget.windowTitle(), widget.text()))
                    for button in widget.buttons():
                        if button.text() == label:
                            button.click()
                            return
            QTimer.singleShot(20, _click)
        QTimer.singleShot(20, _click)

    _press("Update")
    assert gui._update_epub_confirm(None, plan) is True
    _press("Cancel")
    assert gui._update_epub_confirm(None, plan) is False
    assert seen[0] == ("Update EPUB", plan.text)
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, QMessageBox):
            widget.deleteLater()
    QApplication.processEvents()


def test_qt_progress_manager_views_follow_the_update(qt_app, book):
    from Retranslation_GUI import RetranslationMixin

    class _Dialog:
        def __init__(self, visible):
            self.visible = visible
            self.deleted = False

        def isVisible(self):
            return self.visible

        def deleteLater(self):
            self.deleted = True

    gui = RetranslationMixin()
    shown, hidden, other = _Dialog(True), _Dialog(False), _Dialog(True)
    gui._retranslation_dialog_cache = {
        os.path.abspath(book["source"]): {"file_path": book["source"], "dialog": shown},
        os.path.abspath(book["source"]) + "x": {"file_path": book["source"], "dialog": hidden},
        os.path.abspath(book["newer"]): {"file_path": book["newer"], "dialog": other},
    }
    rebuilt = []
    gui._refresh_open_progress_managers_for_input_change = lambda: rebuilt.append(1)
    gui._refresh_progress_managers_after_source_update(book["source"])
    assert rebuilt == [1]
    assert shown._progress_manager_input_signature == ("source updated",)
    assert hidden.deleted and not shown.deleted
    assert not hasattr(other, "_progress_manager_input_signature")
    assert len(gui._retranslation_dialog_cache) == 2


class _TabWindow:
    """The Progress Manager window bits the "+ Update EPUB" page uses; UI calls are queued."""

    def __init__(self, source):
        self.source = source
        self.queued = []
        self.tab_titles = []
        self._pm_images_output_dirs = {}

    def _pm_current_file(self):
        return self.source

    def _pm_call_on_ui(self, callback):
        self.queued.append(callback)

    def _pm_set_tab_loading(self, name):
        self.tab_titles.append(("loading", name))

    def _pm_set_tab_count(self, name, text=None):
        self.tab_titles.append(("done", name))

    def drain(self, timeout=20.0):
        import time

        end = time.monotonic() + timeout
        while not self.queued and time.monotonic() < end:
            time.sleep(0.02)
        assert self.queued, "the worker thread never answered"
        while self.queued:
            self.queued.pop(0)()


def test_qt_update_epub_tab_loads_off_the_ui_thread_and_colours_rows(qt_app, book):
    import threading

    from PySide6.QtCore import Qt
    from qt_widget_helpers import HalgakosLoadingWidget
    from update_epub_tab import UpdateEpubPage

    newer = make_epub(book["books"] / "Novel revised.epub", [1, 3, 4], texts={3: "Revised 3"})
    gui = _gui(book, new_path=str(newer))
    confirm_texts = []
    gui._update_epub_confirm = lambda parent, plan, text=None: confirm_texts.append(text) or True
    window = _TabWindow(book["source"])
    page = UpdateEpubPage(gui, window)
    try:
        ui_thread = threading.get_ident()
        seen_threads = []
        real_current_files = source_update.current_files

        def spy(*args, **kwargs):
            seen_threads.append(threading.get_ident())
            return real_current_files(*args, **kwargs)

        source_update.current_files = spy
        try:
            page.load()
            # entering the tab: the spinning Halgakos shows until the worker answers
            assert isinstance(page.stack.currentWidget(), HalgakosLoadingWidget)
            assert window.tab_titles[-1] == ("loading", "update_epub")
            window.drain()
        finally:
            source_update.current_files = real_current_files
        assert seen_threads and ui_thread not in seen_threads
        assert page.stack.currentWidget() is page.panels
        assert page.current_list.count() == 3 and page.after_list.count() == 0
        assert not page.update_button.isEnabled()

        # a running job: refused before the picker opens
        gui._is_any_process_running = lambda: True
        picked = []
        gui._update_epub_pick_file = lambda parent, source: picked.append(source) or str(newer)
        assert page.pick_new_epub() is None
        assert picked == [] and gui.calls["messages"][-1] == (source_update.TITLE, source_update.REFUSE_RUNNING)
        gui._is_any_process_running = lambda: False

        assert page.pick_new_epub() == str(newer)
        window.drain()
        colours = {
            page.current_list.item(i).data(Qt.UserRole): page.current_list.item(i).foreground().color().name()
            for i in range(page.current_list.count())
        }
        assert colours == {
            "unchanged": colours["unchanged"],
            "deleted": source_update.STATUS_COLOURS["deleted"],
            "overwritten": source_update.STATUS_COLOURS["overwritten"],
        }
        after = [page.after_list.item(i).data(Qt.UserRole) for i in range(page.after_list.count())]
        assert after == ["unchanged", "overwritten", "new"]
        assert page.after_list.item(2).foreground().color().name() == source_update.STATUS_COLOURS["new"]
        assert "1 new" in page.counts_label.text() and page.warning_label.text().startswith("Warning: 1 ")
        assert page.update_button.isEnabled()

        result = page.apply_update()
        assert result is not None
        assert confirm_texts[0].startswith("1 new · 1 overwritten · 1 deleted · 1 unchanged\nWarning: ")
        assert gui.calls["refreshed"] == [book["source"]]
        window.drain()  # the Current panel of the updated book
        assert page.current_list.count() == 3 and page.after_list.count() == 0
    finally:
        page.deleteLater()
        qt_app.processEvents()


def test_update_epub_has_no_button_or_menu_item():
    """Removed from the main window and the Progress Manager until it is made safe to use."""
    import inspect
    from Retranslation_GUI import RetranslationMixin

    main = (SRC / "translator_gui.py").read_text(encoding="utf-8")
    assert "update_source_epub" not in main and "update_epub" not in main
    assert not hasattr(RetranslationMixin, "_create_update_epub_button")
    assert not hasattr(RetranslationMixin, "_add_update_epub_action")
    opf = inspect.getsource(RetranslationMixin._add_retranslation_buttons_opf)
    assert "self.update_source_epub(" not in opf and "update_epub_button" not in opf
