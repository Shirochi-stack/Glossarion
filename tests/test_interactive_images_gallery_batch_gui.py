"""Interactive Images (desktop): the gallery refreshes by itself and redraws several pictures in one job, the Art
style reference is cropped, and the settings window, its Characters page, Pick characters and the gallery open at once
and read the book on threads."""
import json
import os
import shutil
import sys
import threading
import time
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
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters_gui import delete_widgets_after_test  # noqa: E402,F401
from test_interactive_images_fix import IMAGE, Painter, _app, _owner, _picture, _wait_idle, book  # noqa: E402,F401

NEW = (250, 0, 250)


def _wait(done, seconds=20):
    from PySide6.QtTest import QTest
    until = time.monotonic() + seconds
    while not done() and time.monotonic() < until:
        QTest.qWait(5)
    assert done()


def _more_pictures(book, count):
    """``count`` chapter pictures in all (the fixture has one), and a GIF."""
    folder, html = book / core.INTERACTIVE_FOLDER, '<html><body><p>Mira.</p></body></html>'
    names = [IMAGE] + [f'Glossarion_ch001_{n}.png' for n in range(2, count + 1)] + ['Glossarion_ch001_9.gif']
    for name in names[1:]:
        (folder / name).write_bytes(_picture(fmt='GIF' if name.endswith('.gif') else 'PNG'))
    html = html.replace('</body>', ''.join(core.figure_html(core.image_src(name)) for name in names) + '</body>')
    (book / 'response_001_c.html').write_text(html, encoding='utf-8')
    ipc.set_entry(core.progress_path(str(book)), 'response_001_c.html', {
        'chapter': 1, 'status': 'completed', 'source_hash': core.visible_text_hash(html), 'classes': [],
        'images': [dict({'file': name, 'status': 'completed', 'characters': ['Mira'], 'prompt': 'Mira',
                         'aspect_ratio': '3:4'}, **({'media': 'gif'} if name.endswith('.gif') else {}))
                   for name in names]})
    return names


def _shown(gallery, row=0):
    pixmap = gallery.list.pixmap(gallery.list.item(row))
    if pixmap is None:
        return None
    image = pixmap.toImage()
    return image.pixelColor(image.width() // 2, image.height() // 2).getRgb()[:3]


# ---- the gallery shows new pictures by itself ----------------------------------------------------------------

@pytest.mark.parametrize('background', [False, True])
@pytest.mark.parametrize('where', ['same', 'gallery relative', 'job relative', 'other case'])
def test_the_gallery_shows_a_regenerated_picture_however_its_folder_is_written(book, monkeypatch, where, background):
    import interactive_images_gui as ixg

    _app()
    monkeypatch.chdir(book.parent)
    full = str(book)
    gallery_dir = {'gallery relative': book.name}.get(where, full)
    job_dir = {'job relative': book.name, 'other case': full.upper() if os.name == 'nt' else full + '/'}.get(where, full)
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, gallery_dir, None, background=background)
    gallery._poll_timer.stop()   # the job's own signals do it, not the 2 s check
    gallery.show()
    _wait(gallery.fully_loaded)
    viewer = gallery.open_viewer(gallery.images[0])
    old = _shown(gallery)
    ended = []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    assert ixg.start_regenerate_image(owner, job_dir, IMAGE, client_factory=Painter(reply=_picture(NEW)).factory)
    _wait_idle(owner, lambda: ended)
    assert ended[0][1].ok, ended[0][1].error
    _wait(lambda: _shown(gallery) == NEW)
    assert old != NEW and gallery.list._notes[gallery.images[0].id] == 'v2 / 2'
    assert viewer._source.toImage().pixelColor(3, 3).getRgb()[:3] == NEW
    viewer.close()


def test_the_gallery_follows_a_rebuild_and_what_another_program_writes(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, background=True)
    gallery._poll_timer.stop()
    gallery.show()
    _wait(gallery.fully_loaded)
    picture = book / core.INTERACTIVE_FOLDER / IMAGE
    picture.write_bytes(_picture(NEW, (61, 90)))
    ixg.run_bridge(owner).progress.emit(str(book), 'response_001_c.html', 'completed')   # Progress Manager › Build
    _wait(lambda: _shown(gallery) == NEW)
    picture.write_bytes(_picture((0, 250, 0), (62, 90)))
    gallery._poll()
    assert not gallery._reading                                            # nothing in the progress file changed
    path = core.progress_path(str(book))
    ipc.set_entry(path, 'response_001_c.html', dict(ipc.read_progress_file(path)['chapters']['response_001_c.html'],
                                                    note='x'))
    gallery._poll()
    _wait(lambda: _shown(gallery) == (0, 250, 0))


def test_a_reload_keeps_the_ticks_the_highlight_and_the_place(book):
    import interactive_images_gui as ixg

    _app()
    _more_pictures(book, 6)
    gallery = ixg.InteractiveImagesGalleryDialog(_owner(), str(book), None)
    gallery.resize(500, 320)
    gallery.show()
    gallery.list.item(1).setCheckState(ixg.Qt.Checked)
    gallery.list.item(2).setSelected(True)
    bar = gallery.list.verticalScrollBar()
    _app().processEvents()
    bar.setValue(bar.maximum())
    place, item = bar.value(), gallery.list.item(1)
    assert place > 0
    gallery.reload()
    assert gallery.list.item(1) is item and item.checkState() == ixg.Qt.Checked and bar.value() == place
    assert gallery.list.item(2).isSelected() and gallery.list.item(2).checkState() == ixg.Qt.Unchecked


def test_the_rows_fill_the_width_and_every_picture_keeps_its_shape(book):
    import interactive_images_gui as ixg

    _app()
    names = _more_pictures(book, 6)
    for i, name in enumerate(names[:6]):
        (book / core.INTERACTIVE_FOLDER / name).write_bytes(_picture(size=((160, 90), (90, 160), (100, 100))[i % 3]))
    gallery = ixg.InteractiveImagesGalleryDialog(_owner(), str(book), None)
    gallery.resize(900, 700)
    gallery.show()
    _app().processEvents()
    grid = gallery.list
    rects = [grid.visualItemRect(grid.item(row)) for row in range(grid.count())]
    first = [rect for rect in rects if rect.top() == rects[0].top()]
    assert len(first) > 1 and grid.viewport().width() - 40 <= sum(r.width() for r in first) <= grid.viewport().width()
    for rect, shape in zip(first, (160 / 90, 90 / 160, 1.0)):
        inside = (rect.width() - grid.GAP) / (rect.height() - grid.GAP - grid.caption_height())
        assert abs(inside - shape) < 0.05


# ---- Fix / Regenerate selected ---------------------------------------------------------------------------------

def test_regenerate_selected_draws_them_in_parallel_and_each_card_follows(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    names = _more_pictures(book, 3)
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None)
    gallery.show()
    assert not gallery.regenerate_btn.isEnabled() and not gallery.fix_btn.isEnabled()
    gallery.select_all()
    assert gallery.regenerate_btn.text() == '🔄 Regenerate selected (3)' and gallery.fix_btn.text() == '🛠 Fix selected (3)…'
    assert '1 left out' in gallery.regenerate_btn.toolTip()                # the GIF
    asked = []
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: asked.append(text) or False)
    gallery.regenerate_btn.click()
    assert len(asked) == 1 and '3 images' in asked[0] and not ixg.busy(owner)
    monkeypatch.setattr(ixg, '_ask', lambda *a: True)
    release, lock, flying = threading.Event(), threading.Lock(), []

    def on_send():
        with lock:
            flying.append(1)
    painter = Painter(reply=_picture(NEW), release=release, on_send=on_send)
    gallery.client_factory = painter.factory
    ended, ready = [], []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    ixg.run_bridge(owner).picture_ready.connect(lambda _dir, result: ready.append(result.file))
    gallery.regenerate_btn.click()
    _wait(lambda: len(flying) == 3)                                         # three requests at the same time
    assert owner._interactive_images_run['kind'] == 'redraw'
    assert '0 of 3 done' in gallery.note.text() and '1 left out' in gallery.note.text()
    assert not gallery.regenerate_btn.isEnabled()
    release.set()
    _wait_idle(owner, lambda: ended)
    result = ended[0][1]
    assert result.ok and result.done == 3 and sorted(ready) == sorted(names[:3])
    _wait(lambda: all(_shown(gallery, row) == NEW for row in range(3)))
    assert '3 of 3 pictures regenerated' in gallery.note.text() and gallery.regenerate_btn.isEnabled()


def test_fix_selected_asks_once_uses_one_text_and_names_the_failed_pictures(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    names = _more_pictures(book, 3)
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None)
    seen = []

    def redraw(config, output_dir, images, prompt=None, *, on_result=None, **_kwargs):
        seen.append((list(images), prompt))
        out = runner.RedrawResult(fix=True)
        for name in images:
            out.results.append(runner.FixResult(file=name, error='' if name == IMAGE else 'refused'))
            on_result(out.results[-1])
        return out
    monkeypatch.setattr(runner, 'redraw_images', redraw)
    gallery.select_all()
    dialog = gallery.fix_selected()
    assert isinstance(dialog, ixg.FixImageDialog) and len(dialog.images) == 3 and '3' in dialog.windowTitle()
    dialog.editor.setPlainText('Five fingers.')
    ended = []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    assert dialog.fix()
    _wait_idle(owner, lambda: ended)
    assert seen == [(names[:3], 'Five fingers.')]
    note = gallery.note.text()
    assert '1 of 3 pictures fixed' in note and names[1] in note and names[2] in note


def test_stop_ends_the_whole_job_and_a_second_one_waits(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    names = _more_pictures(book, 6)
    before = {name: (book / core.INTERACTIVE_FOLDER / name).read_bytes() for name in names}
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, background=True)
    gallery.show()
    _wait(gallery.fully_loaded)
    painter = Painter(reply=_picture(NEW), release=threading.Event())
    gallery.client_factory, gallery.confirm = painter.factory, False
    gallery.select_all()
    ended = []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    assert gallery.regenerate_selected()
    _wait(lambda: len(painter.sent) == 4)                                   # 4 at a time
    assert not gallery.regenerate_selected()                                # one job at a time
    ixg.request_stop(owner)
    _wait_idle(owner, lambda: ended)
    result = ended[0][1]
    assert result.stopped and not result.done and len(painter.sent) == 4 and 'stopped' in gallery.note.text()
    assert {name: (book / core.INTERACTIVE_FOLDER / name).read_bytes() for name in names} == before
    _wait(lambda: gallery.regenerate_btn.isEnabled())


def test_a_job_goes_on_when_its_gallery_closes(book):
    from PySide6.QtCore import QCoreApplication, QEvent

    import interactive_images_gui as ixg

    _app()
    names = _more_pictures(book, 3)
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, background=True)
    gallery.show()
    _wait(gallery.fully_loaded)
    release, ended = threading.Event(), []
    painter = Painter(reply=_picture(NEW), release=release)
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    assert ixg.start_redraw(owner, str(book), gallery.images[:3], client_factory=painter.factory)
    _wait(lambda: painter.sent)
    gallery.close()
    gallery.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    release.set()
    _wait_idle(owner, lambda: ended)
    assert ended[0][1].done == 3
    again = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, background=True)
    again.show()
    _wait(again.fully_loaded)
    assert all(_shown(again, row) == NEW for row in range(3)) and names


def test_a_fixed_picture_is_kept_while_the_gallery_reads_the_old_one(book):
    path = book / core.INTERACTIVE_FOLDER / IMAGE
    reading = open(path, 'rb')                                              # Windows: it cannot be replaced meanwhile
    timer = threading.Timer(0.4, reading.close)
    timer.start()
    try:
        result = runner.fix_image({'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview'},
                                  str(book), IMAGE, 'Fix it.', client_factory=Painter(reply=_picture(NEW)).factory,
                                  log=lambda _m: None)
    finally:
        timer.join()
    assert result.ok, result.error
    assert path.read_bytes() == _picture(NEW)


def test_a_picture_deleted_while_it_is_fixed_does_not_come_back(book):
    path = book / core.INTERACTIVE_FOLDER / IMAGE
    result = runner.fix_image({'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview'},
                              str(book), IMAGE, 'Fix it.', log=lambda _m: None,
                              client_factory=Painter(reply=_picture(NEW), on_send=path.unlink).factory)
    assert 'deleted' in result.error and not path.exists()


def test_pictures_in_view_come_back_when_the_cache_is_full(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    _more_pictures(book, 6)
    ixg._PORTRAIT_CACHE.clear()
    monkeypatch.setattr(ixg, '_PORTRAIT_BYTES', 60 * 90 * 4 * 3)            # room for three of them
    gallery = ixg.InteractiveImagesGalleryDialog(_owner(), str(book), None, background=True)
    gallery.resize(700, 330)                                                # a row of them is in view
    gallery.show()
    _wait(lambda: gallery._loaded and gallery.list.count())
    _wait(lambda: _shown(gallery) is not None)
    from PySide6.QtTest import QTest
    QTest.qWait(300)
    key = gallery.list._facts[gallery.images[0].id][0]
    ixg._PORTRAIT_CACHE.pop(key, None)                                      # it had to go: a paint asks for it again
    gallery.list.viewport().update()
    _wait(lambda: key in ixg._PORTRAIT_CACHE)


# ---- Crop --------------------------------------------------------------------------------------------------------

def test_a_rotated_photo_and_a_tiny_picture_are_cropped_as_they_are_seen(book):
    from PIL import Image

    import interactive_images_gui as ixg

    _app()
    photo = Image.new('RGB', (400, 200), (255, 0, 0))
    photo.paste((0, 0, 255), (0, 0, 200, 200))
    exif = Image.Exif()
    exif[0x0112] = 6                                                        # shown turned: 200 x 400, blue on top
    path = book / 'photo.jpg'
    photo.save(path, exif=exif, quality=95)
    dialog = ixg.CropPictureDialog(str(path), (0.0, 0.0, 1.0, 0.5))
    assert '200 × 200 of 200 × 400 px' in dialog.size_label.text()
    seen = dialog.selection.picture.toImage()
    assert seen.height() == 2 * seen.width() and seen.pixelColor(5, 5).blue() > 200
    with Image.open(core.cropped_style_reference(str(path), dialog.box())) as cut:
        assert cut.size == (200, 200) and cut.convert('RGB').getpixel((100, 190))[2] > 200
    tiny = book / 'tiny.png'
    tiny.write_bytes(_picture(size=(1, 3)))
    dialog = ixg.CropPictureDialog(str(tiny), (0.0, 0.4, 0.5, 0.6))
    dialog.show()
    _app().processEvents()
    with Image.open(core.cropped_style_reference(str(tiny), dialog.box())) as cut:
        assert cut.size[0] == 1 and 1 <= cut.size[1] <= 2


def test_a_crop_of_a_picture_that_is_gone_saves_nothing(book):
    own = book / 'own.png'
    own.write_bytes(_picture())
    owner, editor = _editor(book, interactive_images_style_reference='custom',
                            interactive_images_style_reference_path=str(own))
    own.unlink()
    editor.set_style_reference_crop(str(own), (0, 0, .5, .5))
    assert not owner.config.get(core.STYLE_REFERENCE_CROPS_KEY) and not editor.style_ref_crop.isEnabled()


def _editor(book, **extra):
    import interactive_images_gui as ixg

    _app()
    owner = _owner(**extra)
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    return owner, ixg.ReferencesEditor(owner, output_dir=str(book))


def test_the_crop_dialog_moves_resizes_and_resets_the_frame(book):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    import interactive_images_gui as ixg

    _app()
    path = book / 'style.png'
    path.write_bytes(_picture(size=(400, 200)))
    dialog = ixg.CropPictureDialog(str(path), (0.25, 0.25, 0.75, 0.75))
    dialog.show()
    _app().processEvents()
    view = dialog.selection

    def drag(start, by):
        start = start.toPoint()
        QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, start)
        QTest.mouseMove(view, start + by)
        QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, start + by)
    area = view.picture_rect()
    drag(view.box_rect().center(), QPoint(int(area.width() * 0.1), 0))       # inside: moved
    left, top, right, bottom = view.box()
    assert abs(left - .35) < .01 and abs(right - .85) < .01 and (top, bottom) == (0.25, 0.75)
    drag(view.handles()['rb'].center(), QPoint(2000, 2000))                  # a corner: resized, within the picture
    assert view.box()[2:] == (1.0, 1.0) and abs(view.box()[0] - .35) < .01
    drag(view.handles()['l'].center(), QPoint(-int(area.width() * 0.1), 50))  # an edge: only that side
    assert abs(view.box()[0] - .25) < .01 and view.box()[1] == 0.25
    assert '× 150 of 400 × 200 px' in dialog.size_label.text()
    dialog.reset_btn.click()
    assert dialog.box() is None and not dialog.reset_btn.isEnabled()


def test_the_crop_is_stored_for_the_picture_and_shown(book, monkeypatch):
    import interactive_images_gui as ixg

    own = book / 'own.png'
    own.write_bytes(_picture(size=(400, 200)))
    before = own.read_bytes()
    owner, editor = _editor(book, interactive_images_style_reference='custom',
                            interactive_images_style_reference_path=str(own))
    assert not editor.style_ref_crop.isHidden() and editor.style_ref_crop.isEnabled()

    def answer(dialog):
        dialog.selection.set_box((0.0, 0.0, 0.25, 1.0))
        dialog.save_btn.click()
        return dialog.result()
    monkeypatch.setattr(ixg.CropPictureDialog, 'exec', answer)
    editor.style_ref_crop.click()
    crops = owner.config[core.STYLE_REFERENCE_CROPS_KEY]
    assert core.style_reference_crop(crops, str(own)) == (0.0, 0.0, 0.25, 1.0)
    assert editor.scope_config()[core.STYLE_REFERENCE_CROPS_KEY] == crops
    size = editor.style_ref_thumb.pixmap().size()
    assert size.width() * 2 == pytest.approx(size.height(), abs=3)          # 100 x 200
    assert editor._style_ref_shown != str(own) and own.read_bytes() == before
    assert core.style_reference_file(core.settings_from_config(owner.config), str(book), editor.refs) \
        == editor._style_ref_shown
    editor.style_ref_combo.setCurrentIndex(editor.style_ref_combo.findData('none'))
    editor._sync_style_reference()
    assert editor.style_ref_crop.isHidden()


# ---- nothing waits for the book ------------------------------------------------------------------------------------

@pytest.fixture
def slow_glossary(monkeypatch):
    """The glossary takes until ``go`` is set to read (on a thread; on the GUI thread the test would hang)."""
    go, real, threads = threading.Event(), core.load_glossary_entries, []

    def load(*args, **kwargs):
        threads.append(threading.current_thread())
        assert threads[-1] is not threading.main_thread()
        go.wait(20)
        return real(*args, **kwargs)
    monkeypatch.setattr(core, 'load_glossary_entries', load)
    yield go
    go.set()


def _window(book, owner=None):
    import interactive_images_gui as ixg

    _app()
    owner = owner or _owner()
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    window = ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))
    window.main_tabs.setCurrentWidget(window.references)
    window.show()
    return owner, window


def test_the_characters_page_loads_behind_halgakos_and_saves_nothing_meanwhile(book, slow_glossary):
    before = Path(core.references_path(str(book))).read_bytes()
    _owner_, window = _window(book)
    page = window.references
    _wait(lambda: page._loading)
    assert page.loading() and page.loading_view.isVisible() and not page.scroll.isVisible()
    assert not page.pick_btn.isEnabled() and not page.generate_split.isEnabled()
    page.save()
    page.pick_characters()
    assert Path(core.references_path(str(book))).read_bytes() == before     # half-loaded: nothing written
    import interactive_images_gui as ixg
    assert ixg._book_editor(str(book)) is None
    slow_glossary.set()
    _wait(lambda: not page.loading() and 'Mira' in page._cards)
    assert page.scroll.isVisible() and not page.loading_view.isVisible() and page.pick_btn.isEnabled()
    assert page.refs['characters'] == {'Mira': ['refs/mira.png']}


def test_switching_the_book_or_closing_while_it_loads_is_safe(book, slow_glossary):
    other = book.parent / 'other'
    shutil.copytree(book, other)
    core.save_references(str(other), core.empty_references())
    (other / 'glossary.csv').write_text('type,raw_name,translated_name\ncharacter,하나,Hana\n', encoding='utf-8')
    _owner_, window = _window(book)
    page = window.references
    _wait(lambda: page._loading)
    page._load(str(other))
    slow_glossary.set()
    _wait(lambda: not page.loading() and page._cards)
    assert list(page._cards) == ['Hana'] and page.output_dir == str(other)
    page._load(str(book))
    window.close()
    window.deleteLater()
    from PySide6.QtTest import QTest
    QTest.qWait(200)
    assert core.load_references(str(book))['characters'] == {'Mira': ['refs/mira.png']}


def test_the_page_follows_the_relations_tracker_too(book):
    """The glossary file stays the same; the tracker beside it (or its setting) changes who is listed."""
    import relations_tracking as rt

    glossary = str(book / 'glossary.csv')
    off = ipc.glossary_signature(glossary, {})
    on = ipc.glossary_signature(glossary, {rt.CONFIG_ENABLE: True})
    Path(rt.tracker_path_for_glossary(glossary)).write_text('{}', encoding='utf-8')
    assert len({off, on, ipc.glossary_signature(glossary, {rt.CONFIG_ENABLE: True})}) == 3
    assert ipc.glossary_signature(glossary, {}) == off


def test_many_cards_are_made_in_slices_in_the_list_order(book):
    rows = ''.join(f'character,이름{n},Person {n:03d}\n' for n in range(60))
    (book / 'glossary.csv').write_text('type,raw_name,translated_name\n' + rows, encoding='utf-8')
    core.save_references(str(book), core.empty_references())
    owner = _owner(interactive_images_reference_max_characters=60)
    _owner_, window = _window(book, owner)
    page, made = window.references, []
    work = page._work_cards
    page._work_cards = lambda *args: (work(*args), made.append(len(page._cards)))
    _wait(lambda: not page.loading() and not page._cards_todo and len(page._cards) == 60)
    assert len(made) > 2                                                    # not all in one go
    shown = [page.cards_layout.itemAt(i).widget() for i in range(60)]
    assert [card.name for card in shown] == page._card_names == [f'Person {n:03d}' for n in range(60)]
    assert not page.empty_label.isVisible()


def test_pick_characters_opens_at_once_and_cannot_be_saved_before_it_is_filled(book, monkeypatch):
    _owner_, window = _window(book)
    page = window.references
    _wait(lambda: not page.loading())
    go, real = threading.Event(), core.pick_pool

    def pool(entries):
        assert threading.current_thread() is not threading.main_thread()
        go.wait(20)
        return real(entries)
    monkeypatch.setattr(core, 'pick_pool', pool)
    dialog = page.pick_dialog()
    dialog.show()
    assert dialog.loading.isVisible() and not dialog.checkboxes and not dialog.list.isVisible()
    assert not dialog.save_btn.isEnabled()
    dialog.save_btn.click()
    assert dialog.selected is None and dialog.isVisible()
    go.set()
    _wait(lambda: 'Mira' in dialog.checkboxes)
    assert dialog.list.isVisible() and not dialog.loading.isVisible() and dialog.checkboxes['Mira'].isChecked()
    dialog.reject()


def test_a_thousand_entries_are_one_list_not_a_thousand_widgets(book):
    from PySide6.QtWidgets import QCheckBox

    rows = ''.join(f'term,말{n},Word {n:04d}\n' for n in range(1100))
    (book / 'glossary.csv').write_text('type,raw_name,translated_name\n' + rows, encoding='utf-8')
    _owner_, editor = _editor(book)
    dialog = editor.pick_dialog()
    assert len(dialog.checkboxes) == 1100 and not dialog.list.findChildren(QCheckBox)
    dialog.reject()


def test_the_gallery_opens_at_once(book, slow_glossary):
    import interactive_images_gui as ixg

    _app()
    owner = _owner()
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    started = time.perf_counter()
    gallery = ixg.open_gallery_dialog(owner, None, str(book))
    assert time.perf_counter() - started < 5 and gallery.loading_view.isVisible() and gallery.images == []
    slow_glossary.set()
    _wait(gallery.fully_loaded)
    assert gallery.list.isVisible() and gallery.list.count() == 1 and gallery.character_combo.findText('Mira') > 0


# ---- No glossary mode -------------------------------------------------------------------------------------------------

def test_the_characters_are_listed_in_no_glossary_mode(book):
    import interactive_images_gui as ixg
    from run_env import GlossaryResolver

    _app()
    owner = GlossaryResolver({'auto_glossary_mode': 'no_glossary', 'model': 'gpt-test'})
    owner.save_config = lambda show_message=False: True
    owner.append_log = lambda _message: None
    editor = ixg.ReferencesEditor(owner, output_dir=str(book))
    assert 'Mira' in editor._cards and 'No glossary' in editor.glossary_label.text()
    assert '(not in glossary)' not in editor._cards['Mira'].note.text()
    dialog = editor.pick_dialog()
    assert list(dialog.checkboxes) == ['Mira']
    dialog.reject()
    assert not owner._resolve_book_glossary(str(book))                       # translation itself stays without one
