"""Interactive Images (desktop): a card's picture strip (drag to reorder, the picture menu), the art versions,
the picture viewer (fit, zoom, pan, ← / → / ↑ / ↓, the sheet actions), Regenerate sheet on the card's job path, the
gallery's Reference sheets and the wrapped tooltips of the Interactive Images windows."""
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
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
pytest.importorskip("PySide6")

import TransateKRtoEN  # noqa: E402,F401  (the worker thread imports it lazily; warm it up here)
import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
from test_interactive_images_characters import CONFIG, Fleet, _png, book  # noqa: E402,F401
from test_interactive_images_sheet_tools import _drawn_book  # noqa: E402


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def delete_widgets_after_test(monkeypatch):
    """Close and delete every window a test built (Linux CI crashes at exit otherwise); every question says yes."""
    from PySide6.QtCore import QCoreApplication, QEvent

    import qt_widget_helpers
    import review_dialog

    monkeypatch.setattr(qt_widget_helpers, 'saved_beep', lambda: None)
    monkeypatch.setattr(review_dialog, 'confirm_prompt_profile_action', lambda *a, **k: True)
    app = _app()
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


def _owner():
    owner = SimpleNamespace(config=dict(CONFIG), logs=[])
    owner.save_config = lambda show_message=False: True
    owner.append_log = owner.logs.append
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    return owner


def _editor(book):
    import interactive_images_gui as ixg

    _app()
    _refs, plan, rels = _drawn_book(book, own=True)
    refs = core.load_references(str(book))
    tomas = core.add_reference_image(str(book), refs, None, 'Tomas', data=_png((0, 90, 0)), ext='.png')
    core.save_references(str(book), refs)
    owner = _owner()
    editor = ixg.ReferencesEditor(owner, output_dir=str(book))
    editor.resize(1100, 800)
    editor.show()
    return owner, editor, plan, rels, tomas


def _wait(editor, seconds=20):
    from PySide6.QtTest import QTest

    waited = 0
    while editor._running is not None and waited < seconds * 1000:
        QTest.qWait(20)
        waited += 20
    QTest.qWait(30)
    assert editor._running is None, "the job did not finish"


def _order(book):
    return [rel for rel, _d in core.character_pictures(core.load_references(str(book)), 'Mira')]


# ---------------------------------------------------------------------------------------------
# The card: picture strip, picture menu, undo / redo
# ---------------------------------------------------------------------------------------------

def test_the_strip_shows_the_card_order_and_a_drag_reorders_as_one_undo_step(book):
    from PySide6.QtCore import QModelIndex

    owner, editor, plan, rels, _tomas = _editor(book)
    card = editor._cards['Mira']
    card.set_expanded(True)
    assert card.thumbs.pictures() == rels and card.thumbs.dragEnabled()
    assert 'drag to reorder' in card.thumbs.item(1).toolTip() and 'school uniform' in card.thumbs.item(1).toolTip()
    assert card.undo_art_btn.text() == '◀ Previous version' and card.redo_art_btn.text() == 'Next version ▶'
    assert card.version_label.text() == 'v1 / 1' and not card.versions_btn.isHidden()
    assert not card.undo_art_btn.isHidden() and not card.undo_art_btn.isEnabled()
    assert card.undo_art_btn.toolTip() == "This is the first version"
    assert editor._cards['Hana'].undo_art_btn.isHidden()                 # no pictures, no versions
    assert editor._cards['Hana'].version_label.isHidden() and editor._cards['Hana'].versions_btn.isHidden()
    # a drag: Qt's own list move -- it edits the version (no new one)
    assert card.thumbs.model().moveRows(QModelIndex(), 4, 1, QModelIndex(), 0)
    assert _order(book) == [rels[4]] + rels[:4]
    card = editor._cards['Mira']
    assert card.thumbs.pictures() == [rels[4]] + rels[:4] and card.version_label.text() == 'v1 / 1'
    # a deleted picture is a new version: ◀ brings the five back, ▶ goes to v2 again
    assert editor.pictures.delete([('Mira', rels[2])], ask=False) == 1
    card = editor._cards['Mira']
    assert card.version_label.text() == 'v2 / 2' and card.undo_art_btn.isEnabled()
    assert card.undo_art_btn.toolTip().startswith('Show v1 (First art, 5 pictures')
    card.undo_art_btn.click()
    card = editor._cards['Mira']
    assert len(_order(book)) == 5 and card.version_label.text() == 'v1 / 2' and card.redo_art_btn.isEnabled()
    card.redo_art_btn.click()
    assert len(_order(book)) == 4 and editor._cards['Mira'].version_label.text() == 'v2 / 2'
    # busy: no drag, no switching, no Regenerate ▾
    card = editor._cards['Mira']
    card.set_busy(True)
    assert not card.thumbs.dragEnabled() and not card.undo_art_btn.isEnabled()
    assert not card.versions_btn.isEnabled() and not card.art_versions_btn.isEnabled()
    card.set_busy(False)


def test_the_picture_menu_offers_the_sheet_actions(book, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor, plan, rels, _tomas = _editor(book)
    own, first, headband, battle, gym = rels
    pictures = editor.pictures
    menu, actions = ixg.build_picture_menu(None, pictures.state('Mira', battle))
    texts = [action.text() for action in menu.actions() if not action.isSeparator()]
    assert texts == ['🔍 Open', '🔄 Regenerate sheet', 'Regenerate sheet from…', '✏ Rename sheet…', '◀ Move left',
                     'Move right ▶', '🗑 Delete sheet…']
    sub = next(action.menu() for action in menu.actions() if action.text() == 'Regenerate sheet from…')
    assert [a.text() for a in sub.actions()] == ['school uniform', 'school uniform + red headband, gold earrings',
                                                 'gym day']
    menu.deleteLater()
    menu, actions = ixg.build_picture_menu(None, pictures.state('Mira', first))
    sub = next(action for action in menu.actions() if action.text() == 'Regenerate sheet from…')
    assert not sub.isEnabled() and sub.toolTip() == ixg.FIRST_SHEET_NOTE
    menu.deleteLater()
    menu, actions = ixg.build_picture_menu(None, pictures.state('Mira', own))
    texts = [action.text() for action in menu.actions() if not action.isSeparator()]
    assert texts == ['🔍 Open', '✏ Rename image…', '◀ Move left', 'Move right ▶', '🗑 Delete image…']
    assert not next(a for a in menu.actions() if a.text() == '◀ Move left').isEnabled()
    menu.deleteLater()
    # rename (asked) and move edit the version; delete (one question) is a new one
    from PySide6.QtWidgets import QInputDialog
    monkeypatch.setattr(QInputDialog, 'getText', staticmethod(lambda *a, **k: ('Fight', True)))
    assert ixg.run_picture_action(pictures, 'Mira', battle, 'rename') == 'Fight'
    assert 'Reference sheet: Fight' in editor._cards['Mira'].thumbs.item(3).toolTip()
    assert ixg.run_picture_action(pictures, 'Mira', battle, 'left')
    assert _order(book) == [own, first, battle, headband, gym]
    assert ixg.run_picture_action(pictures, 'Mira', battle, 'delete') == 1
    refs = core.load_references(str(book))
    assert battle not in _order(book) and core.art_version_position(refs, 'Mira') == (1, 2)
    assert editor.undo_art('Mira') == core.ART_STEP_DELETE and battle in _order(book)
    assert core.picture_name(core.load_references(str(book)), battle) == 'Fight'        # the rename stayed


# ---------------------------------------------------------------------------------------------
# The viewer
# ---------------------------------------------------------------------------------------------

def test_the_viewer_fits_zooms_and_walks_the_pictures_and_characters(book):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest

    from PIL import Image

    owner, editor, plan, rels, tomas = _editor(book)
    for rel in rels:   # pictures the size the image model draws (3:4)
        Image.new('RGB', (600, 800), (90, 40, 40)).save(Path(core.interactive_dir(str(book))) / rel)
    editor._cards['Mira'].set_expanded(True)
    viewer = editor.open_picture('Mira', rels[1])
    QTest.qWait(30)
    assert viewer.windowTitle() == 'Mira — school uniform (2 / 5)'
    assert viewer._zoom is None and viewer.fits() and viewer.zoom_label.text().startswith('Fit · ')
    assert not viewer.chapter_btn.isVisibleTo(viewer) and viewer.regenerate_btn.isVisibleTo(viewer)
    QTest.keyClick(viewer, Qt.Key_Right)
    assert viewer.windowTitle().startswith('Mira — school uniform + red headband') and viewer._zoom is None
    QTest.keyClick(viewer, Qt.Key_Left)
    QTest.keyClick(viewer, Qt.Key_Left)
    assert viewer.windowTitle() == 'Mira — your image (1 / 5)' and not viewer.prev_btn.isEnabled()
    assert not viewer.regenerate_btn.isVisibleTo(viewer) and viewer.rename_btn.text() == '✏ Rename image…'
    # zoom: 1 = 100%, + / -, 0 = fit; the wheel zooms while the picture fits
    QTest.keyClick(viewer, Qt.Key_1)
    assert viewer._zoom == 1.0 and viewer.zoom_label.text() == '100%'
    QTest.keyClick(viewer, Qt.Key_Plus)
    assert viewer._zoom == pytest.approx(1.25)
    QTest.keyClick(viewer, Qt.Key_Minus)
    assert viewer._zoom == pytest.approx(1.0)
    QTest.keyClick(viewer, Qt.Key_0)
    assert viewer._zoom is None
    fitted = viewer.scale()
    wheel = QWheelEvent(QPointF(20, 20), QPointF(20, 20), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                        Qt.NoScrollPhase, False)
    viewer.eventFilter(viewer.scroll.viewport(), wheel)
    assert viewer._zoom == pytest.approx(fitted * 1.25)
    viewer.set_zoom(6.0)
    assert not viewer.fits()
    bar = viewer.scroll.horizontalScrollBar()
    plain = QWheelEvent(QPointF(20, 20), QPointF(20, 20), QPoint(0, 0), QPoint(0, -120), Qt.NoButton, Qt.NoModifier,
                        Qt.NoScrollPhase, False)
    assert not viewer.eventFilter(viewer.scroll.viewport(), plain)       # zoomed in: the wheel scrolls
    # drag to pan
    start = bar.value()
    QTest.mousePress(viewer.scroll.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(100, 100))
    QTest.mouseMove(viewer.scroll.viewport(), QPoint(60, 100))
    QTest.mouseRelease(viewer.scroll.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(60, 100))
    assert bar.value() == min(bar.maximum(), start + 40)
    QTest.mouseDClick(viewer.scroll.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(60, 100))
    assert viewer._zoom is None
    # down: the next character with pictures (Tomas), up: back to Mira's first
    QTest.keyClick(viewer, Qt.Key_Down)
    assert viewer.windowTitle() == 'Tomas — your image (1 / 1)'
    QTest.keyClick(viewer, Qt.Key_Up)
    assert viewer.windowTitle() == 'Mira — your image (1 / 5)'
    QTest.keyClick(viewer, Qt.Key_Escape)
    assert not viewer.isVisible()


def test_the_viewer_moves_renames_and_deletes_a_sheet(book, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QInputDialog

    owner, editor, plan, rels, _tomas = _editor(book)
    own, first, headband, battle, gym = rels
    viewer = editor.open_picture('Mira', battle)
    assert viewer.windowTitle() == 'Mira — battle gear (4 / 5)'
    assert [a.text() for a in viewer.regenerate_from_menu.actions()] == [
        'school uniform', 'school uniform + red headband, gold earrings', 'gym day']
    QTest.keyClick(viewer, Qt.Key_Left, Qt.AltModifier)
    assert _order(book) == [own, first, battle, headband, gym] and viewer.windowTitle() == 'Mira — battle gear (3 / 5)'
    monkeypatch.setattr(QInputDialog, 'getText', staticmethod(lambda *a, **k: ('Fight', True)))
    viewer.rename_btn.click()
    assert viewer.windowTitle() == 'Mira — Fight (3 / 5)'
    QTest.keyClick(viewer, Qt.Key_Delete)
    assert battle not in _order(book)
    assert viewer.windowTitle() == 'Mira — school uniform + red headband, gold earrings (3 / 4)'
    viewer.close()


def test_regenerate_sheet_runs_as_the_cards_job_and_the_viewer_follows_the_new_picture(book):
    owner, editor, plan, rels, _tomas = _editor(book)
    own, first, headband, battle, gym = rels
    fleet = Fleet()
    editor.client_factory = fleet.factory
    viewer = editor.open_picture('Mira', battle)
    viewer.regenerate_btn.click()
    assert editor._running is not None and editor._cards['Mira'].status.text() in ('', 'working…')
    assert not viewer.regenerate_btn.isEnabled() or editor._running is not None
    _wait(editor)
    order = _order(book)
    assert len(order) == 5 and order[3] != battle and order[:3] == [own, first, headband]
    assert len(fleet.of('image')) == 1
    assert viewer.image.file == order[3] and viewer.windowTitle() == 'Mira — battle gear (4 / 5)'
    card = editor._cards['Mira']
    assert card.undo_art_btn.isEnabled() and card.undo_art_btn.toolTip().startswith('Show v1 (First art')
    assert card.version_label.text() == 'v2 / 2'
    # Regenerate sheet from…: the chosen sheet becomes the parent
    action = next(a for a in viewer.regenerate_from_menu.actions() if a.text() == 'gym day')
    viewer.regenerate_from_menu.triggered.emit(action)
    _wait(editor)
    refs = core.load_references(str(book))
    assert refs[core.SHEET_PARENTS_KEY]['Mira'] == {plan[2]['id']: plan[3]['id']}
    viewer.close()


# ---------------------------------------------------------------------------------------------
# The gallery's Reference sheets
# ---------------------------------------------------------------------------------------------

def test_the_gallery_lists_reference_sheets_and_deletes_them_from_their_card(book):
    import interactive_images_gui as ixg

    owner, editor, plan, rels, tomas = _editor(book)
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None)
    gallery.show()
    chapters = [gallery.chapter_combo.itemData(i) for i in range(gallery.chapter_combo.count())]
    assert chapters[-1] == ipc.GALLERY_SHEETS_KEY and gallery.chapter_combo.itemText(len(chapters) - 1) == \
        'Reference sheets'
    assert gallery.list.count() == 0                                    # "All chapters": the chapter pictures
    gallery.chapter_combo.setCurrentIndex(len(chapters) - 1)
    assert gallery.list.count() == 6 and gallery.list.item(0).text() == 'Mira (your image)'
    assert gallery.list.item(1).text() == 'Mira (school uniform)'
    assert gallery.count_label.text().startswith('6 of 6 images')
    gallery.character_combo.setCurrentIndex(gallery.character_combo.findText('Tomas'))
    assert gallery.list.count() == 1
    gallery.character_combo.setCurrentIndex(gallery.character_combo.findText('Mira'))
    sheet = gallery.visible_images()[3]
    gallery.list.setCurrentRow(3)
    assert not gallery.chapter_btn.isEnabled() and gallery.chapter_btn.toolTip() == "A reference sheet has no chapter"
    menu, actions = gallery.context_menu_for(sheet)
    fix = next(a for a, name in actions.items() if name == 'fix')
    chapter = next(a for a, name in actions.items() if name == 'chapter')
    assert not fix.isEnabled() and fix.toolTip() == "Use Regenerate sheet on the card for reference sheets"
    assert not chapter.isEnabled() and any(name == 'rename' for name in actions.values())
    menu.deleteLater()
    # the viewer walks the gallery's list; a sheet shows the sheet actions
    viewer = gallery.open_viewer(sheet)
    assert viewer.windowTitle() == 'Mira — battle gear (4 / 5)' and viewer.delete_sheet_btn.isVisibleTo(viewer)
    viewer.close()
    gallery.list.item(3).setCheckState(ixg.Qt.Checked)
    assert gallery.delete_selected() == 1
    assert rels[3] not in _order(book) and rels[3] not in editor._cards['Mira'].thumbs.pictures()
    assert gallery.list.count() == 4
    assert editor.undo_art('Mira') == core.ART_STEP_DELETE and rels[3] in _order(book)


# ---------------------------------------------------------------------------------------------
# Wrapped tooltips
# ---------------------------------------------------------------------------------------------

def test_long_plain_tooltips_wrap_in_the_interactive_images_windows():
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QToolTip, QVBoxLayout

    import interactive_images_gui as ixg
    import qt_widget_helpers as qwh
    from GlossaryManager_GUI import _wrapped_tooltip_html

    _app()
    assert _wrapped_tooltip_html is qwh.wrapped_tooltip_html
    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    qwh.install_wrapped_tooltips(dialog)
    long_button, short_button = QPushButton("long"), QPushButton("short")
    layout.addWidget(long_button)
    layout.addWidget(short_button)                                       # added after: still watched
    text = "A long tooltip " * 12
    long_button.setToolTip(text)
    short_button.setToolTip("Short")
    dialog.show()
    QApplication.sendEvent(long_button, QHelpEvent(QEvent.ToolTip, QPoint(2, 2), long_button.mapToGlobal(QPoint(2, 2))))
    assert QToolTip.text() == qwh.wrapped_tooltip_html(text) and "white-space: normal" in QToolTip.text()
    QToolTip.hideText()
    assert not qwh.tooltip_needs_wrap("Short") and not qwh.tooltip_needs_wrap("<qt><b>rich</b> " + "x" * 100)
    assert qwh.tooltip_needs_wrap(text)
    # the Interactive Images windows have it
    viewer_host = SimpleNamespace(viewer_items=lambda image: [image], viewer_characters=lambda: None, pictures=None)
    image = ipc.GalleryImage('a', 'k', 1, '', 1, 'x.png', 'missing.png', ['Mira'])
    viewer = ixg.ImageViewerDialog(viewer_host, image)
    assert isinstance(viewer._wrapped_tooltips, qwh._WrappedTooltips)
    assert viewer.picture.text() == "The picture cannot be read"
    viewer.deleteLater()
    dialog.deleteLater()
