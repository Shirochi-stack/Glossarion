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


def make_epub(path, chapters):
    """A minimal EPUB whose spine is ``chapters`` (numbers -> chapterNNNN.xhtml)."""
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
            name = f"chapter{number:04d}.xhtml"
            zf.writestr(
                f"OEBPS/{name}",
                f"<html><body><h1>Chapter {number}</h1><p>Text {number}</p></body></html>",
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


def test_qt_browse_menu_item_label_tooltip_and_click(qt_app):
    from PySide6.QtWidgets import QMenu
    from Retranslation_GUI import RetranslationMixin

    class _Gui(RetranslationMixin):
        def __init__(self):
            self.calls = []

        def update_source_epub(self, source_path=None, parent=None, output_dir=None):
            self.calls.append(parent)

    gui = _Gui()
    menu = QMenu()
    try:
        action = gui._add_update_epub_action(menu)
        assert action.text() == "🔄️ Update Existing EPUB"
        assert action.toolTip() == (
            "Replace this book's source EPUB with a newer one (any file name). "
            "Translated chapters keep their progress; the old file is kept as .bak."
        )
        assert menu.toolTipsVisible()
        action.trigger()
        assert gui.calls == [gui]
    finally:
        menu.deleteLater()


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


def test_update_epub_is_only_in_the_browse_menu():
    import inspect
    from Retranslation_GUI import RetranslationMixin

    file_section = (SRC / "translator_gui.py").read_text(encoding="utf-8")
    start = file_section.index("def create_file_section(self):")
    menu_start = file_section.index("self.browse_menu = QMenu(self)", start)
    menu_end = file_section.index("self.btn_browse_menu.setMenu(self.browse_menu)", menu_start)
    menu = file_section[menu_start:menu_end]
    # after Glossary Parallel EPUB Pair, before the separator and Clear Selection
    assert menu.index("Glossary Parallel EPUB Pair") < menu.index(
        "self._add_update_epub_action(self.browse_menu)") < menu.index("addSeparator()")
    assert "btn_update_epub" not in file_section
    opf = inspect.getsource(RetranslationMixin._add_retranslation_buttons_opf)
    assert "self.update_source_epub(" not in opf and "update_epub_button" not in opf
