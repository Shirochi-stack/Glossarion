"""Interactive Images (desktop): a card's picture strip (drag to reorder, the picture menu), the art versions,
the picture viewer (fit, zoom, pan, ← / → / ↑ / ↓, the sheet actions), Regenerate sheet on the card's job path, the
gallery's Reference sheets and the wrapped tooltips of the Interactive Images windows."""
import os
import sys
import threading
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
    assert card.undo_art_btn.text() == '◀ Previous' and card.redo_art_btn.text() == 'Next ▶'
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
    assert texts == ['🔍 Open', '📋 Create reference sheet…', '✏ Rename image…', '◀ Move left', 'Move right ▶', '🗑 Delete image…']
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


# ---------------------------------------------------------------------------------------------
# Create reference sheet from a picture; entries that cannot be used
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def questions(monkeypatch):
    """Every question's (title, text), answered ``answer``; every crop step's (title, picture), answered by the next
    of ``crops`` (None = the whole picture, 'cancel')."""
    import interactive_images_gui as ixg

    class Asked(list):
        answer = True
        crops = ()
    found = Asked()
    found.cropped = []
    monkeypatch.setattr(ixg, '_ask', lambda _p, title, text: found.append((title, text)) or found.answer)

    def run(dialog):
        found.cropped.append(dialog.windowTitle())
        assert core.PICTURE_SHEET_CROP_HINT in [label.text() for label in dialog.findChildren(ixg.QLabel)]
        assert dialog.save_btn.text() == 'OK'
        crop = found.crops[len(found.cropped) - 1] if found.crops else None
        if crop == 'cancel':
            dialog.cancel_btn.click()
        else:
            if crop:
                dialog.selection.set_box(crop)
            dialog.save_btn.click()
        return dialog.result()
    monkeypatch.setattr(ixg.CropPictureDialog, 'exec', run)
    return found


def _painted(editor, **kwargs):
    from test_interactive_images_fix import Painter, _picture
    painter = Painter(reply=_picture((9, 9, 9)), **kwargs)
    editor.client_factory = painter.factory
    return painter


def test_a_reference_sheet_takes_the_place_of_your_picture_after_the_question_and_the_crop(book, questions):
    import interactive_images_gui as ixg

    owner, editor, _plan, rels, _tomas = _editor(book)
    painter, own = _painted(editor), rels[0]
    questions.answer = False
    assert not ixg.run_picture_action(editor.pictures, 'Mira', own, 'create_sheet')
    assert questions == [(core.PICTURE_SHEET_TITLE, core.picture_sheet_question('Mira'))] and not questions.cropped
    questions.answer, questions.crops = True, ['cancel']
    assert not ixg.run_picture_action(editor.pictures, 'Mira', own, 'create_sheet')
    assert editor._running is None and not painter.sent                        # Cancel: nothing is sent
    questions.crops = [None, None, (0.0, 0.0, 0.5, 1.0)]
    assert ixg.run_picture_action(editor.pictures, 'Mira', own, 'create_sheet')
    assert editor.generate_split.main.text().startswith('⏹') and not editor._cards['Mira'].art_btn.isEnabled()
    _wait(editor)
    assert questions.cropped[-1] == 'Crop the picture: Mira' and len(painter.sent) == 1
    order = _order(book)
    assert order[1:] == rels[1:] and order[0] != own and core.picture_name(editor.refs, order[0]) == 'Reference sheet'
    assert order[0] not in editor.refs['generated']
    assert editor.status.text() == core.picture_sheet_note(1) and editor._cards['Mira'].status.text() == 'done'
    assert ixg.run_picture_action(editor.pictures, 'Mira', order[0], 'create_sheet')   # cropped this time
    _wait(editor)
    assert len(painter.sent) == 2 and painter.sent[0]['messages'] != painter.sent[1]['messages']
    assert core.STYLE_REFERENCE_CROPS_KEY not in owner.config or not owner.config[core.STYLE_REFERENCE_CROPS_KEY]
    editor.undo_art('Mira')
    editor.undo_art('Mira')
    assert _order(book) == rels


def test_a_failed_reference_sheet_leaves_the_picture_and_says_why(book, questions):
    _owner_, editor, _plan, rels, _tomas = _editor(book)
    _painted(editor, error=RuntimeError('no picture today'))
    assert editor.create_picture_sheets('Mira', [rels[0]])
    _wait(editor)
    assert _order(book) == rels and 'The picture is unchanged.' in editor.status.text()
    assert 'profile(s)' not in editor.status.text()


def test_replace_art_offers_a_sheet_of_each_added_picture(book, questions, monkeypatch, tmp_path):
    _owner_, editor, _plan, _rels, _tomas = _editor(book)
    painter = _painted(editor)
    paths = []
    for number in range(2):
        path = tmp_path / f'mine_{number}.png'
        path.write_bytes(_png((number * 90, 0, 60)))
        paths.append(str(path))
    monkeypatch.setattr(editor, '_pick_images', lambda: paths)
    assert editor.replace_art('Hana')
    assert questions == [(core.PICTURE_SHEET_TITLE, core.picture_sheet_question('Hana', 2))]
    assert questions.cropped == ['Crop the picture: Hana (1 of 2)', 'Crop the picture: Hana (2 of 2)']
    _wait(editor)
    assert len(painter.sent) == 2
    pictures = core.character_pictures(editor.refs, 'Hana')
    assert [drawn for _rel, drawn in pictures] == [False, False]
    assert all(core.picture_name(editor.refs, rel) == 'Reference sheet' for rel, _d in pictures)


def test_the_viewer_offers_it_for_your_own_pictures_and_follows_the_sheet(book, questions):
    _owner_, editor, _plan, rels, _tomas = _editor(book)
    _painted(editor)
    viewer = editor.open_picture('Mira', rels[1])                              # a drawn sheet: Regenerate sheet
    assert viewer.create_sheet_btn.isHidden() and not viewer.regenerate_btn.isHidden()
    viewer.step(-1)
    assert viewer.image.file == rels[0] and not viewer.create_sheet_btn.isHidden()
    assert viewer.regenerate_btn.isHidden() and viewer.create_sheet_btn.toolTip() == core.PICTURE_SHEET_TIP
    assert not viewer.move_left_btn.isEnabled() and viewer.move_right_btn.isEnabled()
    viewer.create_sheet_btn.click()
    assert not viewer.create_sheet_btn.isEnabled()                             # a job runs
    _wait(editor)
    assert viewer.image.file == _order(book)[0] != rels[0] and viewer.create_sheet_btn.isEnabled()
    viewer.close()


def test_a_menu_entry_that_cannot_be_used_is_grey_and_not_highlighted(book):
    import interactive_images_gui as ixg
    from qt_widget_helpers import CONTEXT_MENU_STYLE

    _owner_, editor, _plan, rels, _tomas = _editor(book)
    state = editor.pictures.state('Mira', rels[0])
    menu, actions = ixg.build_picture_menu(None, dict(state, busy=core.PICTURE_BUSY_NOTE))
    create = next(action for action, what in actions.items() if what[0] == 'create_sheet')
    assert not create.isEnabled() and create.toolTip() == core.PICTURE_BUSY_NOTE and menu.toolTipsVisible()
    menu.deleteLater()

    def looks(style):
        menu, actions = ixg.build_picture_menu(None, state)
        menu.setStyleSheet(style)
        menu.resize(menu.sizeHint())
        out = []
        for wanted in ('left', 'right'):                                       # cannot / can be used
            action = next(action for action, what in actions.items() if what[0] == wanted)
            at = menu.actionGeometry(action)
            shots = []
            for active in (None, action):
                menu.setActiveAction(active) if active is not None else None
                image = menu.grab(at).toImage()
                shots.append(image.pixelColor(image.width() - 6, 3).name())
            out.append(shots)
        menu.deleteLater()
        return out
    for style in (ixg.CARD_MENU_STYLE, CONTEXT_MENU_STYLE):
        (off, off_active), (on, on_active) = looks(style)
        assert off == off_active and on != on_active == '#17a2b8', style


def test_a_stopped_reference_sheet_leaves_no_working_card(book, questions):
    _owner_, editor, _plan, rels, _tomas = _editor(book)
    painter = _painted(editor, release=threading.Event())
    assert editor.create_picture_sheets('Mira', [rels[0]])
    from PySide6.QtTest import QTest
    for _ in range(300):
        QTest.qWait(10)
        if painter.sent and editor._cards['Mira'].status.text():
            break
    assert editor._cards['Mira'].status.text() == 'working…'
    editor.generate_split.main.click()
    _wait(editor)
    assert _order(book) == rels and editor.status.text() == 'Stopped; the picture is unchanged.'
    assert editor._cards['Mira'].status.text() == '' and editor._cards['Mira'].status.isHidden()


def test_a_picture_that_is_gone_asks_and_sends_nothing(book, questions):
    _owner_, editor, _plan, rels, _tomas = _editor(book)
    painter = _painted(editor)
    os.remove(os.path.join(core.interactive_dir(str(book)), rels[0]))
    assert not editor.create_picture_sheets('Mira', [rels[0]])
    assert not questions and not questions.cropped and not painter.sent
    assert 'missing or not an image' in editor.status.text()
