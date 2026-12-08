"""Interactive styles reach the compile and the reader, exclude "Attach CSS to Chapters", and take .css files as
styles of your own (upload or drop)."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import interactive_css_presets as icp  # noqa: E402


def _on(preset="Halgakos Rose", **extra):
    return {icp.ENABLED_KEY: True, icp.PRESET_KEY: preset, **extra}


# ---- the book's stylesheet follows the choice ---------------------------------------------------

def test_sync_writes_the_chosen_style_over_an_older_one(tmp_path):
    icp.write_book_stylesheet(str(tmp_path), icp.BUILTIN_PRESETS[icp.DEFAULT_PRESET])
    name, _warnings = icp.sync_book_stylesheet(_on(), str(tmp_path))
    assert name == "Halgakos Rose"
    assert icp.read_book_stylesheet(str(tmp_path)) == icp.stylesheet_text(icp.BUILTIN_PRESETS["Halgakos Rose"])[0]


def test_sync_leaves_the_book_alone_while_the_styles_are_off(tmp_path):
    path, _ = icp.write_book_stylesheet(str(tmp_path), icp.BUILTIN_PRESETS[icp.DEFAULT_PRESET])
    before = Path(path).read_text(encoding="utf-8")
    assert icp.sync_book_stylesheet({icp.ENABLED_KEY: False, icp.PRESET_KEY: "Halgakos Rose"}, str(tmp_path)) == (None, [])
    assert Path(path).read_text(encoding="utf-8") == before


def test_sync_does_not_rewrite_an_unchanged_file(tmp_path):
    icp.sync_book_stylesheet(_on(), str(tmp_path))
    path = icp.book_stylesheet_path(str(tmp_path))
    os.utime(path, (1, 1))
    icp.sync_book_stylesheet(_on(), str(tmp_path))
    assert os.stat(path).st_mtime == 1


def test_a_user_style_reaches_the_book(tmp_path):
    config = _on("Mine")
    icp.save_user_preset(config, "Mine", ".glx-callout { color: #123456; }")
    icp.sync_book_stylesheet(config, str(tmp_path))
    assert "#123456" in icp.read_book_stylesheet(str(tmp_path))


def test_the_reader_shows_the_chosen_style_on_an_output_folder(tmp_path):
    import reader_doc

    icp.write_book_stylesheet(str(tmp_path), icp.BUILTIN_PRESETS[icp.DEFAULT_PRESET])
    folders = [str(tmp_path / icp.INTERACTIVE_FOLDER)]
    rose = icp.stylesheet_text(icp.BUILTIN_PRESETS["Halgakos Rose"])[0].replace("<", "\\3C ")
    doc = reader_doc.ReaderDocument("", theme="Dark", font_family="Georgia", translated_css_dirs=folders,
                                    config=_on())
    assert doc._book_interactive_css() == rose
    # off: the book's own file
    doc = reader_doc.ReaderDocument("", theme="Dark", font_family="Georgia", translated_css_dirs=folders,
                                    config={icp.ENABLED_KEY: False, icp.PRESET_KEY: "Halgakos Rose"})
    assert doc._book_interactive_css() != rose


# ---- Interactive styles and Attach CSS exclude each other ---------------------------------------

def test_styles_on_turn_attach_css_off_everywhere(monkeypatch):
    monkeypatch.setenv("ATTACH_CSS_TO_CHAPTERS", "1")
    owner = SimpleNamespace(config=_on(attach_css_to_chapters=True), attach_css_to_chapters_var=True)
    assert icp.exclude_attach_css(owner) is True
    assert owner.config["attach_css_to_chapters"] is False and owner.attach_css_to_chapters_var is False
    assert os.environ["ATTACH_CSS_TO_CHAPTERS"] == "0"


def test_styles_off_leave_attach_css_as_it_is(monkeypatch):
    monkeypatch.setenv("ATTACH_CSS_TO_CHAPTERS", "1")
    owner = SimpleNamespace(config={icp.ENABLED_KEY: False, "attach_css_to_chapters": True},
                            attach_css_to_chapters_var=True)
    assert icp.exclude_attach_css(owner) is False
    assert owner.config["attach_css_to_chapters"] is True and owner.attach_css_to_chapters_var is True
    assert os.environ["ATTACH_CSS_TO_CHAPTERS"] == "1"


def _compiler(tmp_path, attach):
    import epub_converter

    compiler = epub_converter.EPUBCompiler.__new__(epub_converter.EPUBCompiler)
    compiler.output_dir = str(tmp_path)
    compiler.css_dir = str(tmp_path / "css")
    compiler.attach_css_to_chapters = attach
    compiler.image_passthrough = False
    compiler.logs = []
    compiler.log = compiler.logs.append
    compiler._create_default_css = lambda: "body {}"
    return compiler


@pytest.mark.parametrize("attach", [True, False])
def test_the_loaded_css_is_used_only_while_attach_css_is_on(tmp_path, monkeypatch, attach):
    from ebooklib import epub

    loaded = tmp_path / "mine.css"
    loaded.write_text("p { color: red; }", encoding="utf-8")
    monkeypatch.setenv("EPUB_CSS_OVERRIDE_PATH", str(loaded))
    monkeypatch.delenv("IMAGE_MODE_EPUB_PASSTHROUGH", raising=False)
    items = _compiler(tmp_path, attach)._add_css_files(epub.EpubBook())
    names = [item.file_name for item in items]
    if attach:
        assert names == ["css/mine.css"]
    else:
        assert names == ["css/default.css"]
        assert not (tmp_path / "css" / "mine.css").exists()


# ---- .css files become styles of your own --------------------------------------------------------

def test_import_css_file_names_the_style_after_the_file(tmp_path):
    path = tmp_path / "night_owl.css"
    path.write_text(".glx-callout { color: #00ff00; }", encoding="utf-8")
    config = {}
    name, _warnings = icp.import_css_file(config, str(path))
    assert name == "night owl"
    assert "#00ff00" in icp.preset_css(config, name)
    again, _ = icp.import_css_file(config, str(path))
    assert again == "night owl 2"
    assert {"night owl", "night owl 2"} <= set(icp.preset_names(config))


def test_import_css_file_refuses_an_empty_file(tmp_path):
    path = tmp_path / "empty.css"
    path.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError):
        icp.import_css_file({}, str(path))


def _app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def qt_cleanup():
    from PySide6.QtCore import QCoreApplication, QEvent

    app = _app()
    before = list(app.topLevelWidgets())
    yield app
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _owner(config):
    owner = SimpleNamespace(config=dict(config), saves=[])
    owner.save_config = lambda show_message=False: owner.saves.append(dict(owner.config)) or True
    owner.append_log = lambda *_a: None
    return owner


def test_other_settings_attach_css_row_is_locked_while_styles_are_on(qt_cleanup, monkeypatch):
    from PySide6.QtWidgets import QCheckBox, QPushButton
    import interactive_images_gui as ixg

    monkeypatch.setenv("ATTACH_CSS_TO_CHAPTERS", "1")
    owner = _owner({icp.ENABLED_KEY: False, "attach_css_to_chapters": True})
    owner.attach_css_to_chapters_var = True
    checkbox, load, clear = QCheckBox("Attach CSS"), QPushButton("Load CSS…"), QPushButton("Clear")
    checkbox.setChecked(True)
    checkbox.toggled.connect(lambda on: owner.config.__setitem__("attach_css_to_chapters", bool(on)))
    owner._attach_css_widgets = (checkbox, load, clear)
    ixg.notify_quick_controls(owner)
    assert checkbox.isEnabled() and checkbox.isChecked()
    owner.config[icp.ENABLED_KEY] = True
    ixg.notify_quick_controls(owner)
    assert not checkbox.isChecked()
    assert not any(widget.isEnabled() for widget in (checkbox, load, clear))
    assert owner.config["attach_css_to_chapters"] is False and owner.attach_css_to_chapters_var is False
    assert os.environ["ATTACH_CSS_TO_CHAPTERS"] == "0"
    owner.config[icp.ENABLED_KEY] = False
    ixg.notify_quick_controls(owner)
    assert all(widget.isEnabled() for widget in (checkbox, load, clear))
    for widget in (checkbox, load, clear):
        widget.deleteLater()


def test_dropping_css_files_adds_them_to_every_dropdown(qt_cleanup, tmp_path):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QComboBox, QWidget
    import interactive_images_gui as ixg

    path = tmp_path / "Sea Breeze.css"
    path.write_text(".glx-callout { color: #0088aa; }", encoding="utf-8")
    owner = _owner({icp.ENABLED_KEY: True})
    host = QWidget()
    ixg.add_interactive_styles_rows(owner, __import__("PySide6.QtWidgets", fromlist=["QVBoxLayout"]).QVBoxLayout(host))
    dialog = ixg.InteractiveStylesDialog(owner, None, force_fallback=True)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    drop = QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    assert dialog._css_drop_filter.eventFilter(dialog, drop) is True
    assert dialog.current_name() == "Sea Breeze"
    assert owner.config[icp.PRESET_KEY] == "Sea Breeze" and owner.saves
    combo = owner.interactive_css_preset_combo
    assert isinstance(combo, QComboBox) and combo.findText("Sea Breeze") >= 0
    assert combo.currentText() == "Sea Breeze"
    # a drop on the Other Settings dropdown works the same way
    other = tmp_path / "second.css"
    other.write_text(".glx-callout { color: #aa8800; }", encoding="utf-8")
    mime2 = QMimeData()
    mime2.setUrls([QUrl.fromLocalFile(str(other))])
    drop2 = QDropEvent(QPointF(5, 5), Qt.CopyAction, mime2, Qt.LeftButton, Qt.NoModifier)
    assert combo._css_drop_filter.eventFilter(combo, drop2) is True
    assert combo.currentText() == "second"
    host.deleteLater()
    dialog.deleteLater()


def test_upload_button_stores_the_picked_files(qt_cleanup, tmp_path, monkeypatch):
    import interactive_images_gui as ixg

    path = tmp_path / "paper.css"
    path.write_text(".glx-callout { color: #333333; }", encoding="utf-8")
    owner = _owner({})
    dialog = ixg.InteractiveStylesDialog(owner, None, force_fallback=True)
    monkeypatch.setattr(ixg.QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(path)], "")))
    dialog.upload_btn.click()
    assert dialog.current_name() == "paper"
    assert "#333333" in icp.preset_css(owner.config, "paper")
    dialog.deleteLater()


def test_the_real_attach_css_row_dims_load_css_and_clear_while_styles_are_on(qt_cleanup):
    """Owner report: the Attach CSS checkbox greyed out, but Load CSS… and Clear still looked enabled. The row is run
    from other_settings.py's own source."""
    import textwrap
    from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget
    import interactive_images_gui as ixg

    source = (SRC / "other_settings.py").read_text(encoding="utf-8")
    block = textwrap.dedent(source[source.index("    # CSS Attachment toggle"):
                                   source.index("    def _on_load_css_clicked():")])
    host = QWidget()
    owner = SimpleNamespace(config={icp.ENABLED_KEY: True, icp.PRESET_KEY: "Halgakos Rose",
                                    "attach_css_to_chapters": True}, attach_css_to_chapters_var=True,
                            save_config=lambda show_message=False: True)
    owner._create_styled_checkbox = lambda text: ixg._create_styled_checkbox(owner, text)
    exec(block, {"self": owner, "parent": host, "section_v": QVBoxLayout(host), "os": os, "QWidget": QWidget,
                 "QLabel": QLabel, "QPushButton": QPushButton})
    checkbox, load, clear = owner._attach_css_widgets
    assert not checkbox.isChecked() and not any(w.isEnabled() for w in (checkbox, load, clear))
    for button in (load, clear):
        assert "QPushButton:disabled { background-color: #555; color: #999; }" in button.styleSheet()
    host.deleteLater()
