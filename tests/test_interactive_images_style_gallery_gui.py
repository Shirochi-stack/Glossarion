"""Interactive Images (desktop): the Expanded references gallery, 📋 Create Reference sheet, 💾 Save image… of the
picture viewer and the 16:9 preview of the character cards."""
import os
import sys
import threading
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
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import _png, book  # noqa: E402,F401
from test_interactive_images_characters_gui import _app, _editor, _wait, delete_widgets_after_test  # noqa: E402,F401
from test_interactive_images_expand_select_gui import _combo_values, asked  # noqa: E402,F401
from test_interactive_images_fix import Painter, _picture  # noqa: E402

LIST = core.STYLE_REFERENCE_EXPANDED_KEY
OLD = core.STYLE_REFERENCE_EXPANDED_PATH_KEY


def _pictures(folder, count=3, size=(320, 180)):
    paths = []
    for i in range(count):
        path = Path(folder) / f'style_{i}.png'
        path.write_bytes(_picture(size=size))
        paths.append(str(path))
    return paths


def _rows(paths, kind='expanded', on=True):
    return [{'path': path, 'on': on, 'kind': kind} for path in paths]


def _until(ready):
    from PySide6.QtTest import QTest
    for _ in range(500):
        if ready():
            return True
        QTest.qWait(10)
    return False


def _gallery(book, folder, count=3, **config):
    """``(owner, editor, the open gallery, its pictures, the saved configs)``."""
    paths = _pictures(folder, count)
    owner, editor = _editor(book, **{LIST: _rows(paths), core.STYLE_REFERENCE_KEY: 'expanded', **config})
    saved = []
    owner.save_config = lambda show_message=False: saved.append(dict(owner.config)) or True
    editor.style_ref_pick.click()
    return owner, editor, editor._expanded_gallery, paths, saved


# ---- the gallery ---------------------------------------------------------------------------------------------------

def test_the_choose_button_opens_the_gallery_and_the_count_is_shown(book, tmp_path):
    owner, editor, gallery, paths, _saved = _gallery(book, tmp_path)
    assert editor.style_ref_pick.text() == core.EXPANDED_GALLERY_LABEL and editor.expanded_btn.isHidden()
    assert editor.expanded_count.text() == gallery.count_label.text() == '3 pictures, 3 in rotation'
    assert gallery.isVisible() and list(gallery.tiles) == paths and gallery.parent() is editor.window()
    assert _until(lambda: all(not tile.picture.pixmap().isNull() for tile in gallery.tiles.values()))
    editor.style_ref_pick.click()                                              # the second click closes it
    assert not gallery.isVisible()
    editor.style_ref_combo.setCurrentIndex(editor.style_ref_combo.findData('lilith'))
    assert editor.style_ref_pick.isHidden() and not editor.expanded_btn.isHidden()   # still reachable
    editor.expanded_btn.click()
    assert _until(lambda: editor._expanded_gallery is not None and editor._expanded_gallery.isVisible())


def test_every_change_is_saved_at_once_and_shown_on_the_page(book, tmp_path):
    owner, editor, gallery, paths, saved = _gallery(book, tmp_path)
    assert editor._style_ref_source == paths[2]                                # the newest
    gallery.tiles[paths[2]].on_cb.setChecked(False)
    assert [row['on'] for row in saved[-1][LIST]] == [True, True, False] and saved[-1][OLD] == paths[1]
    assert editor._style_ref_source == paths[1] and editor.expanded_count.text() == '3 pictures, 2 in rotation'
    assert editor.scope_config()[LIST] == owner.config[LIST] and editor.scope_config()[OLD] == paths[1]
    gallery.none_btn.click()
    assert not any(tile.on_cb.isChecked() for tile in gallery.tiles.values())
    assert editor._style_ref_source == paths[2]                                # none ticked: the newest one
    gallery.all_btn.click()
    assert all(row['on'] for row in saved[-1][LIST]) and len(saved) == 3


def test_the_drawn_tick_follows_select_all_and_none(book, tmp_path):
    _owner, _page, gallery, _paths, _saved = _gallery(book, tmp_path)
    ticks = [tile.on_cb._checkmark_label for tile in gallery.tiles.values()]     # the box's ✓ is a label over it
    gallery.none_btn.click()
    assert all(tick.isHidden() for tick in ticks)
    gallery.all_btn.click()
    assert not any(tick.isHidden() for tick in ticks)


def test_the_notes_link_brings_the_open_gallery_to_the_front(book, tmp_path, monkeypatch):
    import interactive_images_gui as ixg

    _owner, editor, gallery, _paths, _saved = _gallery(book, tmp_path)
    raised = []
    monkeypatch.setattr(ixg.ExpandedReferencesDialog, 'raise_', lambda self: raised.append(self))
    editor.expand_note.linkActivated.emit('gallery')
    assert raised == [gallery] and gallery.isVisible() and editor._expanded_gallery is gallery


def test_added_pictures_are_your_own_and_in_rotation(book, tmp_path, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor, gallery, paths, _saved = _gallery(book, tmp_path, count=1)
    kept = gallery.tiles[paths[0]]
    own = tmp_path / 'mine.png'
    own.write_bytes(_picture(size=(90, 160)))
    fake = tmp_path / 'text.png'
    fake.write_text('no picture')
    warned = []
    monkeypatch.setattr(ixg.QMessageBox, 'warning', lambda *a: warned.append(a[-1]))
    monkeypatch.setattr(ixg.QFileDialog, 'getOpenFileNames', lambda *_a, **_k: ([str(own), str(fake)], ''))
    gallery.add_btn.click()
    assert owner.config[LIST][1:] == [{'path': str(own), 'on': True, 'kind': 'own'}] and len(warned) == 1
    assert gallery.tiles[paths[0]] is kept and gallery.tiles[str(own)].kind.text() == 'Your picture'


def test_remove_keeps_the_file_and_the_last_one_ends_the_choice(book, tmp_path):
    owner, editor, gallery, paths, _saved = _gallery(book, tmp_path, count=2)
    gallery.tiles[paths[0]].remove_btn.click()
    assert os.path.isfile(paths[0]) and [row['path'] for row in owner.config[LIST]] == [paths[1]]
    assert "The file stays in the book's folder" in gallery.note.text() and list(gallery.tiles) == [paths[1]]
    gallery.tiles[paths[1]].remove_btn.click()
    assert owner.config[LIST] == [] and owner.config[OLD] == '' and not gallery.tiles
    assert editor.style_reference_value() == core.STYLE_REFERENCE_DEFAULT and 'expanded' not in _combo_values(editor)
    assert editor.expanded_btn.isHidden() and editor.expanded_count.isHidden()


def test_the_page_never_saves_an_old_copy_of_the_list(book, tmp_path):
    owner, editor = _editor(book)
    path = _pictures(tmp_path, 1)[0]
    core.add_expanded_references(owner.config, [path])                          # changed elsewhere
    assert editor.scope_config()[LIST] == owner.config[LIST] and editor.scope_config()[OLD] == path


def test_the_picture_of_an_older_version_is_the_gallery(book, tmp_path):
    path = _pictures(tmp_path, 1)[0]
    _owner, editor = _editor(book, **{OLD: path, core.STYLE_REFERENCE_KEY: 'expanded'})
    assert editor._style_ref_source == path and editor.expanded_count.text() == '1 picture, 1 in rotation'


def test_crop_works_per_picture(book, tmp_path, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor, gallery, paths, _saved = _gallery(book, tmp_path)
    assert _until(lambda: gallery.tiles[paths[1]].crop_btn.isEnabled())

    def answer(dialog):
        dialog.selection.set_box((0.0, 0.0, 0.25, 1.0))
        dialog.save_btn.click()
        return dialog.result()
    monkeypatch.setattr(ixg.CropPictureDialog, 'exec', answer)
    whole = gallery.tiles[paths[1]].key
    gallery.tiles[paths[1]].crop_btn.click()
    crops = owner.config[core.STYLE_REFERENCE_CROPS_KEY]
    assert core.style_reference_crop(crops, paths[1]) == (0.0, 0.0, 0.25, 1.0)
    assert core.style_reference_crop(crops, paths[0]) is None
    assert _until(lambda: gallery.tiles[paths[1]].key != whole)
    assert _until(lambda: gallery.tiles[paths[1]].picture.pixmap().width() < gallery.tiles[paths[0]].picture.pixmap().width())


def test_a_tile_opens_the_viewer_on_the_whole_gallery(book, tmp_path):
    _owner, _editor_page, gallery, paths, _saved = _gallery(book, tmp_path)
    os.remove(paths[2])
    gallery.refresh()
    assert _until(lambda: gallery.tiles[paths[2]].picture.text() == 'Image not found')
    assert gallery.open_picture(paths[2]) is None
    viewer = gallery.open_picture(paths[0])
    assert [item.path for item in viewer.items] == paths[:2] and not viewer.prev_btn.isEnabled()
    viewer.next_btn.click()
    assert viewer.image.path == paths[1] and not viewer.next_btn.isEnabled()
    gallery.remove(paths[1])                                                    # the shown one goes
    assert viewer.image.path == paths[0]


def test_a_second_expansion_is_added(book, tmp_path, asked):
    owner, editor, gallery, paths, _saved = _gallery(book, tmp_path, count=1)
    editor.client_factory = Painter(reply=_picture()).factory
    editor.expand_btn.click()
    _wait(editor)
    rows = owner.config[LIST]
    assert rows[0]['path'] == paths[0] and len(rows) == 2 and rows[1]['on'] and rows[1]['kind'] == 'expanded'
    assert list(gallery.tiles) == [row['path'] for row in rows]


# ---- Create Reference sheet ----------------------------------------------------------------------------------------

@pytest.fixture
def picked(monkeypatch, tmp_path):
    """The file the picker gives."""
    import interactive_images_gui as ixg

    path = tmp_path / 'My hero.png'
    path.write_bytes(_png((5, 6, 7)))
    monkeypatch.setattr(ixg.QFileDialog, 'getOpenFileName', lambda *_a, **_k: (str(path), ''))
    return str(path)


def test_create_reference_sheet_asks_draws_and_adds_the_sheet_unticked(book, tmp_path, asked, picked):
    paths = _pictures(tmp_path, 1)
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'none', LIST: _rows(paths)})
    row = editor.sheet_btn.parentWidget().flow
    assert row.itemAt(0).widget() is editor.sheet_btn and row.itemAt(1).widget() is editor.expand_btn
    assert editor.sheet_btn.isEnabled() and not editor.expand_btn.isEnabled()   # it needs no selected style picture
    asked.answer = False
    editor.sheet_btn.click()
    assert asked == [(core.CREATE_SHEET_TITLE, core.create_reference_sheet_question(picked))]
    assert 'My hero.png' in asked[0][1] and editor._running is None
    asked.answer = True
    painter = Painter(reply=_picture())
    editor.client_factory = painter.factory
    editor.sheet_btn.click()
    assert editor.sheet_btn.text() == '⏹ Stop creating' and not editor.expand_btn.isEnabled()
    assert editor.expand_btn.text() == core.EXPAND_STYLE_LABEL and not editor.generate_split.isEnabled()
    _wait(editor)
    assert len(painter.sent) == 1
    sheet = owner.config[LIST][1]
    assert os.path.basename(sheet['path']) == 'reference_sheet_1.png' and sheet['kind'] == 'sheet' and not sheet['on']
    assert editor.style_reference_value() == 'none' and owner.config[core.STYLE_REFERENCE_KEY] == 'none'
    assert core.reference_sheet_added_note(owner.config, sheet['path']) in editor.expand_note.text()
    assert editor.sheet_btn.text() == core.CREATE_SHEET_LABEL and editor.sheet_btn.isEnabled()
    editor.expand_note.linkActivated.emit('gallery')
    assert list(editor._expanded_gallery.tiles) == [paths[0], sheet['path']]


def test_create_reference_sheet_stops_and_says_so(book, asked, picked, monkeypatch):
    started = threading.Event()

    def fake(config, output_dir, picture, *, stop_event=None, **_kwargs):
        started.set()
        for _ in range(500):
            if stop_event.is_set():
                break
            threading.Event().wait(0.01)
        return runner.FixResult(stopped=stop_event.is_set())
    monkeypatch.setattr(runner, 'create_reference_sheet', fake)
    owner, editor = _editor(book)
    editor.sheet_btn.click()
    assert started.wait(10)
    editor._render()                                                            # a filter changed meanwhile
    assert not editor.generate_split.isEnabled()                                # Generate is not this job's Stop
    editor.sheet_btn.click()
    assert len(asked) == 1 and editor.sheet_btn.text() == 'Stopping…'
    _wait(editor)
    assert 'no reference sheet was created' in editor.expand_note.text() and not owner.config.get(LIST)


def test_create_reference_sheet_waits_for_another_job_and_refuses_other_files(book, asked, picked, monkeypatch):
    import interactive_images_gui as ixg

    warned = []
    monkeypatch.setattr(ixg.QMessageBox, 'warning', lambda *a: warned.append(a[-1]))
    owner, editor = _editor(book)
    Path(picked).write_text('no picture')
    editor.sheet_btn.click()
    assert len(warned) == 1 and not asked
    owner._is_any_process_running = lambda: True
    editor._sync_idle()
    assert not editor.sheet_btn.isEnabled()
    assert editor.create_reference_sheet() is False and 'Another job' in editor.expand_note.text()


def test_the_sheet_is_kept_when_the_page_and_its_gallery_closed_meanwhile(book, tmp_path, asked, picked, monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent

    gate = threading.Event()
    monkeypatch.setattr(runner, 'create_reference_sheet',
                        lambda *_a, **_k: gate.wait(10) and runner.FixResult(path=picked))
    owner, editor, gallery, paths, saved = _gallery(book, tmp_path, count=1)
    editor.sheet_btn.click()
    job = editor._running
    gallery.close()
    editor.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gate.set()
    job['thread'].join(10)
    assert _until(lambda: len(owner.config[LIST]) == 2)
    assert owner.config[LIST][1] == {'path': picked, 'on': False, 'kind': 'sheet'} and saved[-1][LIST] == owner.config[LIST]
    assert owner.config[LIST][0]['path'] == paths[0] and owner.config[core.STYLE_REFERENCE_KEY] == 'expanded'


# ---- Save image… ---------------------------------------------------------------------------------------------------

@pytest.fixture
def save_dialog(monkeypatch):
    """The Save dialog's calls (its suggested path); ``save_dialog.answer`` is the chosen file."""
    import interactive_images_gui as ixg

    class Calls(list):
        answer = ''
    calls = Calls()
    monkeypatch.setattr(ixg.QFileDialog, 'getSaveFileName',
                        lambda _p, _t, suggested, _f: calls.append(suggested) or (calls.answer, ''))
    monkeypatch.setattr(ixg, '_SAVE_FOLDER', [])
    return calls


def test_the_viewer_saves_the_file_as_it_is(book, tmp_path, save_dialog, monkeypatch):
    import interactive_images_gui as ixg
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    _owner, _page, gallery, paths, _saved = _gallery(book, tmp_path)
    viewer = gallery.open_picture(paths[1])
    viewer.save_btn.click()                                                     # cancelled
    assert os.path.basename(save_dialog[0]) == 'style_1.png' and viewer.save_btn.text() == ixg.SAVE_IMAGE_LABEL
    out = tmp_path / 'out'
    out.mkdir()
    save_dialog.answer = str(out / 'copy')                                      # no extension typed
    QTest.keyClick(viewer, Qt.Key_S, Qt.ControlModifier)
    assert (out / 'copy.png').read_bytes() == Path(paths[1]).read_bytes()
    assert viewer.save_btn.text() != ixg.SAVE_IMAGE_LABEL                       # Saved!
    save_dialog.answer = paths[1]                                               # onto itself: nothing is lost
    before = Path(paths[1]).read_bytes()
    assert viewer.save_image() == paths[1] and Path(paths[1]).read_bytes() == before
    assert os.path.dirname(save_dialog[-1]) == str(out)                         # the last folder is suggested
    warned = []
    monkeypatch.setattr(ixg.QMessageBox, 'warning', lambda *a: warned.append(a[-1]))
    save_dialog.answer = str(tmp_path / 'missing' / 'x.png')
    assert viewer.save_image() is None and 'could not be saved' in warned[0]


def test_a_cropped_style_picture_is_saved_under_a_readable_name(book, tmp_path, save_dialog):
    path = _pictures(tmp_path, 1)[0]
    _owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'custom', core.STYLE_REFERENCE_PATH_KEY: path})
    editor.set_style_reference_crop(path, (0, 0, .5, 1))
    viewer = editor._open_style_reference()
    viewer.save_btn.click()
    assert os.path.basename(save_dialog[0]) == 'style_0_crop.png'


def test_the_book_gallery_menu_saves_an_image(book, save_dialog, monkeypatch):
    import interactive_images_gui as ixg
    import interactive_images_progress_core as ipc

    _owner, editor = _editor(book)
    gallery = ixg.InteractiveImagesGalleryDialog(editor.owner, str(book), None)
    folder = Path(core.interactive_dir(str(book)))
    folder.mkdir(exist_ok=True)
    source = folder / 'a.png'
    source.write_bytes(_picture())
    for kind in ('image', 'sheet', 'version'):
        image = ipc.GalleryImage('x|a.png', 'x.html', 1, '', 1, 'a.png', str(source), ['Mira'], kind=kind)
        menu, actions = gallery.context_menu_for(image)
        assert [a.text() for a, name in actions.items() if name == 'save'] == [ixg.SAVE_IMAGE_LABEL]
        menu.deleteLater()


# ---- the card preview ----------------------------------------------------------------------------------------------

def test_a_wide_sheet_fills_the_card_preview_and_a_portrait_is_whole(book, tmp_path):
    import interactive_images_gui as ixg

    width, height = ixg.COMPACT_THUMB
    assert width / height == pytest.approx(16 / 9, abs=.01)
    owner, editor = _editor(book)
    for name, size in (('Mira', (1600, 900)), ('Tomas', (600, 800))):
        path = tmp_path / f'{name}.png'
        path.write_bytes(_picture(size=size))
        core.add_reference_image(editor.output_dir, editor.refs, str(path), name)
    editor.save()
    editor.reload_refs()
    shown = {name: editor._cards[name].thumb for name in ('Mira', 'Tomas')}
    assert _until(lambda: all(not thumb.pixmap().isNull() for thumb in shown.values()))
    sizes = {name: thumb.pixmap().deviceIndependentSize().toTuple() for name, thumb in shown.items()}
    assert sizes['Mira'] == pytest.approx((width, height), abs=1)
    assert sizes['Tomas'] == pytest.approx((48, 64), abs=1)
    assert all(thumb.size().toTuple() == (width + 2, height + 2) for thumb in shown.values())   # the frame around it
