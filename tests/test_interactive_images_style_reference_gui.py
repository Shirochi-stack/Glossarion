"""Interactive Images, the Art style reference box on the desktop Characters page: the dropdown (house style), the
thumbnail of the chosen picture, Choose image for Your own image, and the keys it saves with the settings."""
import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
pytest.importorskip("PySide6")

import interactive_images_core as core  # noqa: E402
from test_interactive_images_characters import _png, book  # noqa: E402,F401
from test_interactive_images_characters_gui import _editor, delete_widgets_after_test  # noqa: E402,F401


def _choose(editor, value):
    editor.style_ref_combo.setCurrentIndex(editor.style_ref_combo.findData(value))


def test_the_box_lists_the_choices_in_the_house_dropdown_and_shows_the_default_picture(book):
    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'halgakos_human'})
    combo = editor.style_ref_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [label for _v, label in core.style_reference_options({})]
    assert [combo.itemData(i) for i in range(combo.count())] == [value for value, _l in core.style_reference_options({})]
    assert "Halgakos.ico" in combo.styleSheet() and "width: 22px" in combo.styleSheet()
    assert combo.currentData() == 'halgakos_human'
    assert not editor.style_ref_thumb.pixmap().isNull() and editor.style_ref_pick.isHidden()
    assert editor.style_ref_thumb.toolTip().splitlines()[0].endswith('halgakos_human.jpg')
    assert core.STYLE_REFERENCE_HINT == combo.toolTip()
    assert editor.scope_config()[core.STYLE_REFERENCE_KEY] == 'halgakos_human'
    _choose(editor, 'lilith')
    assert (editor.style_ref_thumb.toolTip().splitlines()[0].endswith('lilith.jpg')
            and not editor.style_ref_thumb.pixmap().isNull())
    assert editor._settings().style_reference == 'lilith'          # a Generate here uses the shown choice
    _choose(editor, 'none')
    assert editor.style_ref_thumb.isHidden() and editor.scope_config()[core.STYLE_REFERENCE_KEY] == 'none'


def test_clicking_the_thumbnail_opens_the_picture_at_full_size(book, monkeypatch):
    # owner 2026-12-07: a closer look at the reference image by clicking on it, like the profile images
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    import interactive_images_gui as ixg

    # owner 2026-12-21: in Glossarion's own picture viewer (the Gallery's), never the system's image app
    monkeypatch.setattr(ixg, 'open_path', lambda *_a: pytest.fail("the system viewer opened"))
    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'halgakos_human'})
    opened = []
    real_show = editor._show_viewer

    def show(image):
        viewer = real_show(image)
        opened.append(viewer)
        return viewer
    monkeypatch.setattr(editor, '_show_viewer', show)
    thumb = editor.style_ref_thumb
    assert thumb.cursor().shape() == Qt.PointingHandCursor and "Click to open" in thumb.toolTip()

    def click(button):
        thumb.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, QPointF(5, 5), QPointF(5, 5), button, button,
                                            Qt.NoModifier))

    click(Qt.RightButton)
    assert opened == []
    click(Qt.LeftButton)
    assert len(opened) == 1
    viewer = opened[0]
    try:
        assert isinstance(viewer, ixg.ImageViewerDialog) and viewer.image.kind == 'picture'
        assert viewer.image.path.endswith('halgakos_human.jpg') and os.path.isfile(viewer.image.path)
        assert viewer.image.label.startswith("Art style reference: ")
        assert all(button.isHidden() for button in viewer.chapter_buttons)   # no chapter, fix or delete
        assert viewer._delete() is False
    finally:
        viewer.close()
        viewer.deleteLater()
    _choose(editor, 'none')
    editor._open_style_reference()
    assert len(opened) == 1   # nothing shown, nothing opened


def test_an_unset_config_shows_the_default_halgakos_human(book):
    owner, editor = _editor(book)
    assert owner.config[core.STYLE_REFERENCE_KEY] == 'none'      # the shared test CONFIG
    import interactive_images_gui as ixg

    owner.config.pop(core.STYLE_REFERENCE_KEY)
    fresh = ixg.ReferencesEditor(owner, output_dir=str(book))
    assert fresh.style_reference_value() == 'halgakos_human'


def test_your_own_image_asks_for_a_file_and_remembers_its_path(book, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'none'})
    own = tmp_path / 'my style.png'
    own.write_bytes(_png((9, 90, 9)))
    picks = []

    def fake_open(*_args, **_kwargs):
        picks.append(1)
        return str(own), 'Images'

    monkeypatch.setattr(QFileDialog, 'getOpenFileName', staticmethod(fake_open))
    _choose(editor, 'custom')
    assert not editor.style_ref_pick.isHidden() and editor.style_ref_thumb.text() == 'No image chosen'
    editor._style_reference_activated()          # chosen by hand with no file yet: the picker opens
    assert picks == [1]
    assert editor.style_ref_path == str(own) and not editor.style_ref_thumb.pixmap().isNull()
    assert editor.scope_config()[core.STYLE_REFERENCE_PATH_KEY] == str(own)
    assert core.style_reference_file(editor.scope_config()) == str(own)
    editor._style_reference_activated()          # a file is set: no second picker
    assert picks == [1]
    # a file that is no picture is refused
    bad = tmp_path / 'bad.png'
    bad.write_text('nope', encoding='utf-8')
    warnings = []
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(bad), 'Images')))
    monkeypatch.setattr(QMessageBox, 'warning', staticmethod(lambda *a, **k: warnings.append(a[2])))
    assert editor._pick_style_reference() is None and warnings and editor.style_ref_path == str(own)


def test_books_own_image_shows_the_cover_and_picks_another_of_the_books_pictures(book, monkeypatch):
    import interactive_images_gui as ixg

    (book / 'images').mkdir()
    (book / 'images' / 'cover.png').write_bytes(_png((200, 0, 0)))
    (book / 'images' / 'scene.png').write_bytes(_png((0, 200, 0)))
    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'none'})
    _choose(editor, 'book')
    assert editor.style_ref_thumb.toolTip().splitlines()[0].endswith('cover.png') and not editor.style_ref_thumb.pixmap().isNull()
    assert not editor.style_ref_pick.isHidden() and editor.style_ref_pick.text() == "🖼 Choose picture…"
    shown = []

    def pick(parent, paths, **kwargs):
        shown.append(kwargs)
        return [paths[1]]
    monkeypatch.setattr(ixg, 'pick_book_images', pick)
    editor.style_ref_pick.click()
    assert shown[0]['multiple'] is False and shown[0]['current'].endswith('cover.png')
    assert editor.style_ref_thumb.toolTip().splitlines()[0].endswith('scene.png')
    assert core.load_references(str(book))[core.STYLE_BOOK_KEY] == 'images/scene.png'   # kept with the book
    assert editor.scope_config()[core.STYLE_REFERENCE_KEY] == 'book'


def test_books_own_image_with_a_book_that_has_no_pictures(book):
    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'book'})
    assert editor.style_ref_thumb.text() == "This book has no pictures" and editor.style_ref_pick.isHidden()


def test_the_settings_dialog_saves_the_choice(book, monkeypatch):
    import interactive_images_gui as ixg

    _owner, editor = _editor(book)
    owner = editor.owner
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))
    try:
        _choose(dialog.references, 'halgakos_features')
        dialog.apply_settings()
        assert owner.config[core.STYLE_REFERENCE_KEY] == 'halgakos_features'
        assert owner.config[core.STYLE_REFERENCE_PATH_KEY] == ''
        assert core.settings_from_config(dialog.references.config_source() | dialog.references.scope_config()) \
            .style_reference == 'halgakos_features'
    finally:
        dialog.hide()
        dialog.deleteLater()


def _two_drawn_sheets(book):
    refs = core.load_references(str(book))
    first = core.add_generated_image(str(book), refs, 'Mira', _png((200, 0, 0)), 'png')
    second = core.add_generated_image(str(book), refs, 'Mira', _png((0, 0, 200)), 'png')
    core.save_references(str(book), refs)
    folder = core.interactive_dir(str(book))
    return os.path.join(folder, first), os.path.join(folder, second)


def test_generated_image_uses_the_galleries_pictures_through_the_replace_art_picker(book, monkeypatch):
    # owner 2026-12-21: "the art style reference should include the generated gallery images too"
    import interactive_images_gui as ixg

    first, second = _two_drawn_sheets(book)
    labels = [label for _v, label in core.style_reference_options({})]
    assert labels[-3:] == ["Book's own image", "Generated image", "Your own image"]
    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'none'})
    _choose(editor, 'generated')
    # the first generated picture until one is picked
    assert editor.style_ref_thumb.toolTip().splitlines()[0].endswith(os.path.basename(first))
    assert not editor.style_ref_thumb.pixmap().isNull()
    assert not editor.style_ref_pick.isHidden() and editor.style_ref_pick.text() == "🖼 Choose picture…"
    shown = []

    def pick(parent, paths, **kwargs):       # the one picker Replace art › From generated images… uses
        shown.append((paths, kwargs))
        return [paths[1]]
    monkeypatch.setattr(ixg, 'pick_book_images', pick)
    editor.style_ref_pick.click()
    paths, kwargs = shown[0]
    assert [item.path for item in editor.generated_images()] == paths
    assert kwargs['multiple'] is False and kwargs['labels'] and kwargs['current'].endswith(os.path.basename(first))
    assert kwargs['title'] == core.STYLE_REFERENCE_GENERATED_TITLE
    assert editor.style_ref_thumb.toolTip().splitlines()[0].endswith(os.path.basename(second))
    saved = core.load_references(str(book))[core.STYLE_GENERATED_KEY]   # kept with the book
    assert saved.endswith(os.path.basename(second)) and not os.path.isabs(saved)
    # attached as the art style like the other choices
    config = dict(editor.scope_config())
    assert config[core.STYLE_REFERENCE_KEY] == 'generated'
    assert os.path.samefile(core.style_reference_file(config, str(book)), second)
    # the picture viewer opens on it (the app's own)
    opened = []
    monkeypatch.setattr(editor, '_show_viewer', lambda image: opened.append(image))
    editor._open_style_reference()
    assert opened[0].path.endswith(os.path.basename(second)) and opened[0].label == "Art style reference: Generated image"
    # a picked file that is gone: the first one again
    os.remove(second)
    assert os.path.samefile(core.generated_style_image(str(book)), first)


def test_generated_image_with_a_book_that_has_none(book):
    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'generated'})
    assert editor.style_ref_thumb.text() == core.STYLE_REFERENCE_NO_GENERATED and editor.style_ref_pick.isHidden()
    assert core.generated_style_image(None) is None
    assert core.style_reference_file({core.STYLE_REFERENCE_KEY: 'generated'}, str(book)) is None