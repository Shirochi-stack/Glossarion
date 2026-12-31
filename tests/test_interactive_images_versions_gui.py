"""Interactive Images (desktop): a card's art versions (◀ Previous, "v2 / 5", Next ▶, 🖼 View versions),
Regenerate art ▾ with the number of versions (a native spin box, the ▾ toggles), the Gallery on a character's
versions with ✔ Use this version (button, right-click menu and the picture viewer), and the Progress Manager's Open
images in the in-app picture viewer (owner 2026-12-21)."""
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
import interactive_images_progress_core as ipc  # noqa: E402
from test_interactive_images_characters import Fleet, _png, book  # noqa: E402,F401
from test_interactive_images_sheet_tools_gui import _editor, _order, _wait, delete_widgets_after_test  # noqa: E402,F401


def _versions(book, editor, count=3):
    """``count`` versions of Mira's art: the card's, then ``count - 1`` drawn by Regenerate art."""
    for _ in range(count - 1):
        editor.pictures.delete([('Mira', _order(book)[-1])], ask=False)
    return core.load_references(str(book))


def test_the_regenerate_menu_draws_the_number_of_versions_asked(book, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    owner, editor, plan, rels, _tomas = _editor(book)
    card = editor._cards['Mira']
    assert card.art_versions_btn.text() == '▾' and card.art_versions_btn.toolTip() == core.REGENERATE_VERSIONS_TIP
    popup = card.art_versions_popup
    card.art_versions_btn.click()
    assert popup.isVisible() and popup.label.text() == core.REGENERATE_VERSIONS_LABEL
    spin = popup.spin
    assert spin.styleSheet() == '' and spin.minimum() == 1 and spin.maximum() == core.MAX_REGENERATE_VERSIONS
    assert spin.value() == 1 and spin.width() == 96
    card.art_versions_btn.click()                                           # the ▾ toggles
    assert not popup.isVisible()
    calls = []
    monkeypatch.setattr(editor, '_start', lambda names, regenerate, steps, sheets=None, versions=1: calls.append(
        (names, regenerate, steps, versions)) or True)
    popup.closed_at = 0.0
    card.art_versions_btn.click()
    spin.setValue(4)
    popup.go_btn.click()
    assert not popup.isVisible() and calls == [(['Mira'], True, ('art',), 4)]
    card.art_btn.click()                                                    # a plain click: one version
    assert calls[-1] == (['Mira'], True, ('art',), 1)
    popup.closed_at = 0.0
    card.art_versions_btn.click()
    spin.setValue(2)
    QTest.keyClick(spin.lineEdit(), Qt.Key_Return)
    assert calls[-1][-1] == 2
    card.set_busy(True)
    assert not card.art_versions_btn.isEnabled() and not popup.isVisible()


def test_regenerate_with_versions_keeps_the_card_and_files_each_version(book, monkeypatch):
    import interactive_images_runner as runner

    owner, editor, plan, rels, _tomas = _editor(book)
    monkeypatch.setattr(runner, 'batch_settings_from_owner', lambda o: runner.BatchSettings(True, 2, '0', '', '0'))
    fleet = Fleet()
    editor.client_factory = fleet.factory
    before = _order(book)
    editor.generate('Tomas', 'art', versions=3)
    _wait(editor)
    refs = core.load_references(str(book))
    assert core.art_version_position(refs, 'Tomas') == (0, 4)
    assert editor._cards['Tomas'].version_label.text() == 'v1 / 4' and _order(book) == before
    assert len(fleet.of('image')) >= 3


def test_view_versions_opens_the_gallery_on_them_and_use_this_version_makes_one_current(book):
    import interactive_images_gui as ixg

    owner, editor, plan, rels, _tomas = _editor(book)
    refs = _versions(book, editor, 3)
    card = editor._cards['Mira']
    assert card.version_label.text() == 'v3 / 3' and card.versions_btn.text() == core.VIEW_VERSIONS_LABEL
    card.versions_btn.click()
    gallery = owner._interactive_gallery_dialog
    assert isinstance(gallery, ixg.InteractiveImagesGalleryDialog) and gallery.isVisible()
    gallery.ensure_loaded()   # (it opens at once and reads the book on a thread)
    assert gallery.chapter_combo.currentData() == ipc.gallery_versions_key('Mira')
    assert gallery.chapter_combo.currentText() == "Mira: art versions"
    shown = gallery.visible_images()
    assert shown and all(image.is_version for image in shown)
    assert {image.version for image in shown} == {0, 1, 2}
    assert not gallery.use_version_btn.isHidden() and not gallery.use_version_btn.isEnabled()   # nothing picked
    first = next(image for image in shown if image.version == 0)
    menu, actions = gallery.context_menu_for(first)
    assert [a.text() for a in actions] == [core.USE_VERSION_LABEL, "🔍 Open full size", "💾 Save image…"]
    menu.deleteLater()
    current = next(image for image in shown if image.current)
    menu, actions = gallery.context_menu_for(current)
    assert not next(a for a in actions if actions[a] == 'use_version').isEnabled()
    menu.deleteLater()
    # the picture viewer: ✔ Use this version, no chapter buttons
    viewer = gallery.open_viewer(first)
    assert not viewer.version_btn.isHidden() and viewer.version_btn.isEnabled()
    assert all(button.isHidden() for button in viewer.chapter_buttons)
    assert viewer.use_version()
    refs = core.load_references(str(book))
    assert core.art_version_position(refs, 'Mira') == (0, 3) and len(_order(book)) == 5
    assert editor._cards['Mira'].version_label.text() == 'v1 / 3'
    viewer.close()
    # the gallery's own button on a highlighted version
    gallery.reload()
    gallery.ensure_loaded()
    item = next(gallery.list.item(i) for i in range(gallery.list.count())
                if gallery._image_for(gallery.list.item(i)).version == 2)
    gallery.list.setCurrentItem(item)
    item.setSelected(True)
    assert gallery.use_version_btn.isEnabled()
    gallery.use_version_btn.click()
    assert core.art_version_position(core.load_references(str(book)), 'Mira') == (2, 3) and len(_order(book)) == 3
    # a version picture is never deleted from the gallery
    assert gallery.delete_images(gallery.visible_images()) == 0
    # the plain gallery (its toggle) has no versions item
    gallery.versions_of = ''
    gallery.reload()
    gallery.ensure_loaded()
    assert gallery.chapter_combo.findData(ipc.gallery_versions_key('Mira')) == -1
    assert gallery.use_version_btn.isHidden()


def test_open_images_shows_the_chapter_in_the_in_app_viewer(book, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor, plan, rels, _tomas = _editor(book)
    monkeypatch.setattr(ixg, 'open_path', lambda *_a: pytest.fail("the system viewer opened"))
    folder = core.interactive_dir(str(book))
    scene = os.path.join(folder, 'ch1_1.png')
    Path(scene).write_bytes(_png((3, 3, 3)))
    monkeypatch.setattr(ipc, 'gallery_images', lambda model: [ipc.GalleryImage(
        id='ch1|ch1_1.png', key='response_001_ch1.html', chapter_number=1, chapter_title='One', index=1,
        file='ch1_1.png', path=scene)])
    gallery = ixg.open_gallery_viewer(owner, editor, str(book), 'response_001_ch1.html')
    gallery.ensure_loaded()
    viewer = gallery._viewers[-1]
    assert isinstance(viewer, ixg.ImageViewerDialog) and viewer.image.file == 'ch1_1.png'
    assert owner._interactive_gallery_dialog.chapter_combo.currentData() == 'response_001_ch1.html'
    viewer.close()
    assert ixg.open_gallery_viewer(owner, editor, str(book), 'nope.html') is gallery   # all chapters: the first
    gallery.ensure_loaded()
    assert gallery._viewers[-1] is not viewer and gallery._viewers[-1].image.file == 'ch1_1.png'
