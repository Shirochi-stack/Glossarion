"""Interactive Images, Gallery › Regenerate image: one chapter picture is drawn again from its own record (prompt,
characters, references, ratio) through the chapter build's own request, paced like every image request; the old
picture is kept as a version (``interactive_images_progress_core`` picture versions) and the new one is shown."""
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

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_fix import CONFIG, IMAGE, Painter, _picture, _pixel, book  # noqa: E402,F401
# the autouse fixture that closes and deletes every window a test built (Linux CI crashes at exit otherwise)
from test_interactive_images_characters_gui import delete_widgets_after_test  # noqa: E402,F401

OLD = (10, 20, 30)
NEW = (250, 250, 250)


def _regenerate(book, painter, **kwargs):
    logs = kwargs.pop('log_to', [])
    return runner.regenerate_image(dict(kwargs.pop('config', CONFIG)), str(book), IMAGE,
                                   client_factory=painter.factory, log=logs.append, glossary_path='', **kwargs)


def _record(book):
    data = ipc.read_progress_file(core.progress_path(str(book)))
    return data['chapters']['response_001_c.html']['images'][0]


def _folder(book):
    return Path(core.interactive_dir(str(book)))


def _gallery(book):
    return ipc.gallery_images(ipc.open_progress(str(book)))


def test_regenerate_redraws_from_the_record_and_keeps_the_old_picture(book):
    painter = Painter(reply=_picture(NEW, (60, 90), 'JPEG'))   # another format: the chapter keeps its PNG name
    result = _regenerate(book, painter)
    assert result.ok and (result.version, result.versions) == (1, 2) and result.ratio == '3:4'
    assert result.references == 1      # Mira's picture; the art-style image stays out beside it
    sent = painter.sent[0]
    assert sent['kind'] == 'image' and sent['context'] == runner.IMAGE_CONTEXT and sent['ratio'] == '3:4'
    content = sent['messages'][-1]['content']
    assert 'Mira at the gate' in content[0]['text']                # the profile's image prompt, its own scene
    assert sum(1 for part in content if part['type'] == 'image_url') == 1   # its reference, not the picture
    fmt, _size, pixel = _pixel(_folder(book) / IMAGE)
    assert fmt == 'PNG' and pixel == NEW                           # the chapter shows the new picture
    record = _record(book)
    assert [v['made'] for v in ipc.picture_versions(record)] == [ipc.FIRST_PICTURE_LABEL,
                                                                 ipc.REGENERATED_PICTURE_LABEL]
    assert record['version'] == 1
    v1, v2 = (_folder(book) / v['file'] for v in ipc.picture_versions(record))
    assert v1.name == 'Glossarion_ch001_1_v1.png' and _pixel(v1)[2] == OLD   # the old picture is kept
    assert _pixel(v2)[2] == NEW
    item = _gallery(book)[0]
    assert (item.picture_versions, item.picture_version, item.picture_version_text) == (2, 1, 'v2 / 2')


def test_new_versions_are_added_at_the_end_and_the_versions_switch(book):
    _regenerate(book, Painter(reply=_picture((200, 0, 0), (60, 90))))
    result = _regenerate(book, Painter(reply=_picture((0, 0, 200), (60, 90))))
    assert (result.version, result.versions) == (2, 3)
    assert ipc.switch_picture_version(str(book), IMAGE, 0) == (0, 3)
    assert _pixel(_folder(book) / IMAGE)[2] == OLD and _record(book)['version'] == 0
    assert ipc.step_picture_version(str(book), IMAGE, 1) == (1, 3)
    assert _pixel(_folder(book) / IMAGE)[2] == (200, 0, 0)
    assert ipc.step_picture_version(str(book), IMAGE, 5) is None    # no such version: nothing changes
    assert _record(book)['version'] == 1
    # a fourth goes at the end again, and nothing was deleted
    result = _regenerate(book, Painter(reply=_picture((0, 200, 0), (60, 90))))
    assert (result.version, result.versions) == (3, 4)
    assert len(list((_folder(book) / ipc.PICTURE_VERSIONS_FOLDER).iterdir())) == 4


def test_stop_and_a_failed_request_leave_the_picture_unchanged(book):
    release = threading.Event()
    stop = threading.Event()
    painter = Painter(release=release)
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault('r', _regenerate(book, painter, stop_event=stop)))
    worker.start()
    assert painter.started.wait(5)
    stop.set()
    worker.join(5)
    assert out['r'].stopped and out['r'].version == -1
    assert _pixel(_folder(book) / IMAGE)[2] == OLD and 'versions' not in _record(book)
    failed = _regenerate(book, Painter(error=RuntimeError('quota')))
    assert 'quota' in failed.error and not failed.ok
    assert _pixel(_folder(book) / IMAGE)[2] == OLD and not (_folder(book) / ipc.PICTURE_VERSIONS_FOLDER).exists()


def test_a_gif_and_a_picture_without_a_prompt_are_refused(book):
    import json
    path = core.progress_path(str(book))
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    data['chapters']['response_001_c.html']['images'][0]['prompt'] = ''
    Path(path).write_text(json.dumps(data), encoding='utf-8')
    painter = Painter()
    assert 'no saved prompt' in _regenerate(book, painter).error and not painter.sent
    gif = runner.regenerate_image(dict(CONFIG), str(book), 'Glossarion_ch001_2.gif', client_factory=painter.factory,
                                  log=lambda m: None)
    assert gif.error and not painter.sent


def test_the_request_is_paced_like_every_image_request(book, monkeypatch):
    kinds = []
    real = runner._Dispatcher.request

    def recording(self, kind='text'):
        kinds.append(kind)
        return real(self, kind)
    monkeypatch.setattr(runner._Dispatcher, 'request', recording)
    seen = []
    painter = Painter()
    factory = painter.factory

    def watching(kind, *args):
        seen.append(os.environ.get('SEND_INTERVAL_SECONDS'))
        return factory(kind, *args)
    painter.factory = watching
    monkeypatch.delenv('SEND_INTERVAL_SECONDS', raising=False)
    result = _regenerate(book, painter, batch=runner.BatchSettings(True, 3, '4', '6', '0'))
    assert result.ok and kinds == ['image'] and seen == ['4']
    assert os.environ.get('SEND_INTERVAL_SECONDS') is None


def test_fix_keeps_the_current_version_and_delete_removes_the_versions(book):
    _regenerate(book, Painter(reply=_picture((200, 0, 0), (60, 90))))
    fixed = runner.fix_image(dict(CONFIG), str(book), IMAGE, 'Fix the hands',
                             client_factory=Painter(reply=_picture((0, 0, 200), (60, 90))).factory,
                             log=lambda m: None)
    assert fixed.ok
    current = _folder(book) / ipc.picture_versions(_record(book))[1]['file']
    assert _pixel(current)[2] == (0, 0, 200)                       # switching away and back keeps the fix
    ipc.switch_picture_version(str(book), IMAGE, 0)
    ipc.switch_picture_version(str(book), IMAGE, 1)
    assert _pixel(_folder(book) / IMAGE)[2] == (0, 0, 200)
    result = ipc.delete_gallery_images(str(book), _gallery(book))
    assert result.deleted == 1
    assert not list((_folder(book) / ipc.PICTURE_VERSIONS_FOLDER).iterdir())


def test_the_build_and_regenerate_share_one_request_builder():
    import inspect
    source = inspect.getsource(runner._run_chapter)
    assert '_picture_content(' in source and '_draw_picture(' in source
    assert 'fill_placeholders(' not in source.split('def make_image', 1)[1].split('def ', 1)[0]


# ---------------------------------------------------------------------------------------------
# PySide6: the Gallery viewer's Regenerate image and version row, the right-click menu, the job
# ---------------------------------------------------------------------------------------------

def test_the_viewer_regenerates_the_picture_and_switches_its_versions(book):
    import interactive_images_gui as ixg
    from test_interactive_images_fix import _app, _owner, _wait_idle
    _app()
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, confirm=False)
    gallery.show()
    menu, actions = gallery.context_menu_for(gallery.images[0])
    texts = [action.text() for action in menu.actions() if not action.isSeparator()]
    assert texts[:2] == ['🛠 Fix this image…', core.REGENERATE_IMAGE_LABEL]
    assert next(a for a, name in actions.items() if name == 'regenerate').isEnabled()
    menu.deleteLater()
    viewer = gallery.open_viewer(gallery.images[0])
    buttons = viewer.findChildren(ixg.QPushButton)
    texts = [b.text() for b in buttons]
    assert texts.index(core.REGENERATE_IMAGE_LABEL) == texts.index('🛠 Fix this image…') + 1   # next to Fix
    assert viewer.regenerate_image_btn.isVisible() and viewer.regenerate_image_btn.isEnabled()
    assert not viewer.picture_version_label.isVisible()                       # one version: no row
    release = threading.Event()
    painter = Painter(reply=_picture(NEW, (60, 90)), release=release)
    gallery.client_factory = painter.factory
    ended = []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    assert viewer.regenerate_image() is True
    assert painter.started.wait(10)
    from PySide6.QtTest import QTest
    QTest.qWait(50)
    assert gallery.note.text().startswith('🔄 Regenerating ' + IMAGE)
    assert not viewer.regenerate_image_btn.isEnabled()                        # one job at a time
    release.set()
    _wait_idle(owner, lambda: ended)
    assert ended[0][1].ok and ended[0][1].versions == 2
    assert viewer.picture_version_label.isVisible() and viewer.picture_version_label.text() == 'v2 / 2'
    assert viewer.previous_version_btn.isEnabled() and not viewer.next_version_btn.isEnabled()
    assert 'v2 / 2' in viewer.info.text()
    assert viewer.regenerate_image_btn.isEnabled()
    assert viewer._source.toImage().pixelColor(1, 1).getRgb()[:3] == NEW      # the viewer shows the new one
    assert viewer.step_picture_version(-1) == (0, 2)
    assert viewer.picture_version_label.text() == 'v1 / 2' and not viewer.previous_version_btn.isEnabled()
    assert viewer._source.toImage().pixelColor(1, 1).getRgb()[:3] == OLD
    assert _pixel(_folder(book) / IMAGE)[2] == OLD                            # the chapter shows it too


def test_stop_ends_the_regenerate_job_and_the_picture_stays(book):
    import interactive_images_gui as ixg
    from test_interactive_images_fix import _app, _owner, _wait_idle
    _app()
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, confirm=False)
    painter = Painter(release=threading.Event())                              # only Stop ends it
    original = (_folder(book) / IMAGE).read_bytes()
    ended = []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    assert ixg.start_regenerate_image(owner, str(book), gallery.images[0], client_factory=painter.factory)
    assert painter.started.wait(10)
    assert ixg.stop_jobs(owner)
    _wait_idle(owner, lambda: ended)
    assert ended[0][1].stopped and (_folder(book) / IMAGE).read_bytes() == original
    assert 'regeneration' in gallery.note.text() and 'stopped' in gallery.note.text()