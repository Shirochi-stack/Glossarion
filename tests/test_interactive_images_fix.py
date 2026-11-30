"""Interactive Images, Fix this image: one picture goes back to the image model with the user's fix text
(``interactive_images_runner.fix_image``, GUI-free) and is replaced; the fix presets (built-ins read-only, the
user's own in the config); the desktop dialog, the Gallery's right-click "Fix this image…" and the job it runs."""
import json
import os
import sys
import threading
from io import BytesIO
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

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import prompt_defaults  # noqa: E402
# the autouse fixture that closes and deletes every window a test built (Linux CI crashes at exit otherwise) and
# mutes the save sound
from test_interactive_images_characters_gui import delete_widgets_after_test  # noqa: E402,F401

CONFIG = {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview'}
IMAGE = 'Glossarion_ch001_1.png'


def _picture(color=(10, 20, 30), size=(60, 90), fmt='PNG'):
    from PIL import Image
    buffer = BytesIO()
    Image.new('RGB', size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def _pixel(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.format, image.size, image.convert('RGB').getpixel((1, 1))


@pytest.fixture
def book(tmp_path):
    out = tmp_path / 'book'
    out.mkdir()
    folder = out / core.INTERACTIVE_FOLDER
    folder.mkdir()
    html = '<html><body><p>Mira walked.</p>' + core.figure_html(core.image_src(IMAGE)) + '</body></html>'
    (out / 'response_001_c.html').write_text(html, encoding='utf-8')
    (folder / IMAGE).write_bytes(_picture())                           # portrait 60 x 90 (2:3)
    (folder / 'refs').mkdir()
    (folder / 'refs' / 'mira.png').write_bytes(_picture((200, 0, 0), (8, 8)))
    (folder / 'refs' / 'style.png').write_bytes(_picture((0, 200, 0), (8, 8)))
    refs = core.empty_references()
    refs['characters'] = {'Mira': ['refs/mira.png']}
    refs['style'] = ['refs/style.png']
    core.save_references(str(out), refs)
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': {
        '1': {'actual_num': 1, 'output_file': 'response_001_c.html', 'status': 'completed'}}}), encoding='utf-8')
    (out / 'glossary.csv').write_text('type,raw_name,translated_name\ncharacter,미라,Mira\n', encoding='utf-8')
    ipc.set_entry(core.progress_path(str(out)), 'response_001_c.html', {
        'chapter': 1, 'status': 'completed', 'source_hash': core.visible_text_hash(html), 'classes': [],
        'images': [{'file': IMAGE, 'status': 'completed', 'characters': ['Mira'], 'scene': ['Mira'],
                    'prompt': 'Mira at the gate', 'refs': ['refs/mira.png', 'refs/style.png'], 'aspect_ratio': '3:4'}]})
    return out


class Painter:
    """A recording image client: answers with ``reply`` (bytes), or waits on ``release`` first (a job in flight)
    and gives up when the request's cancel check fires (Stop)."""

    def __init__(self, reply=None, release=None, error=None, on_send=None):
        self.reply = reply if reply is not None else _picture((250, 250, 250))
        self.release = release
        self.error = error
        self.on_send = on_send
        self.sent = []
        self.started = threading.Event()

    def factory(self, kind, model, config, output_dir):
        painter = self

        class Client:
            def __init__(self):
                self.tls = threading.local()
                self._forced_image_output_aspect_ratio = 'unset'

            def _get_thread_local_client(self):
                return self.tls

            def send(self, messages, temperature=None, max_tokens=None, context=None):
                painter.sent.append({'kind': kind, 'model': model, 'context': context, 'messages': messages,
                                     'ratio': self._forced_image_output_aspect_ratio})
                painter.started.set()
                if painter.on_send is not None:
                    painter.on_send()
                if painter.release is not None:
                    cancel = getattr(self.tls, 'local_cancel_check', None)
                    while not painter.release.wait(0.02):
                        if cancel is not None and cancel():
                            raise RuntimeError('cancelled')
                if painter.error is not None:
                    raise painter.error
                self.tls._last_generated_image_bytes = painter.reply
                return '', 'stop'

        return Client()


def _fix(book, painter, prompt, **kwargs):
    logs = kwargs.pop('log_to', [])
    return runner.fix_image(dict(kwargs.pop('config', CONFIG)), str(book), IMAGE, prompt,
                            client_factory=painter.factory, log=logs.append, **kwargs)


# ---------------------------------------------------------------------------------------------
# The presets
# ---------------------------------------------------------------------------------------------

def test_the_built_in_fix_presets_are_short_and_the_first_is_the_generic_default():
    presets = prompt_defaults.INTERACTIVE_IMAGES_FIX_PRESETS
    names = [name for name, _text in presets]
    assert names[0] == core.fix_default_preset() == 'Find and fix mistakes'
    assert names == ['Find and fix mistakes', 'Hands and fingers', 'Arms, legs and pose', 'Face and eyes',
                     'Extra or missing things', 'Text in the picture', 'Match the character references']
    assert all(len(text) <= 200 for _name, text in presets)
    # only the reference preset uses {reference_list}; no other placeholder appears in any of them
    assert [name for name, text in presets if '{reference_list}' in text] == ['Match the character references']
    assert all(text.count('{') == text.count('{reference_list}') for _name, text in presets)


def test_user_fix_presets_are_stored_in_the_config_and_built_ins_are_read_only():
    config = {}
    assert core.fix_preset_names(config) == list(core.fix_builtin_presets())
    assert core.last_fix_preset(config) == 'Find and fix mistakes'
    assert core.save_fix_preset(config, '  My   hands ', 'Six fingers to five.') == 'My hands'
    assert config[core.FIX_USER_PRESETS_KEY] == {'My hands': 'Six fingers to five.'}
    assert core.fix_preset_names(config)[-1] == 'My hands'
    assert core.fix_preset_text(config, 'My hands') == 'Six fingers to five.'
    assert not core.is_builtin_fix_preset('My hands') and core.is_builtin_fix_preset('Hands and fingers')
    for name, text in (('Hands and fingers', 'x'), ('', 'x'), ('Mine', '  ')):
        with pytest.raises(ValueError):
            core.save_fix_preset(config, name, text)
    config[core.FIX_LAST_PRESET_KEY] = 'My hands'
    assert core.last_fix_preset(config) == 'My hands'
    assert core.delete_fix_preset(config, 'My hands') and not core.delete_fix_preset(config, 'Hands and fingers')
    assert core.last_fix_preset(config) == 'Find and fix mistakes' and core.FIX_LAST_PRESET_KEY not in config


def test_the_ratio_comes_from_the_pictures_own_size():
    assert core.aspect_ratio_for_size(60, 90) == '2:3'
    assert core.aspect_ratio_for_size(1024, 1024) == '1:1'
    assert core.aspect_ratio_for_size(1920, 1080) == '16:9'
    assert core.aspect_ratio_for_size(768, 1024) == '3:4'
    assert core.aspect_ratio_for_size(0, 5) == ''


# ---------------------------------------------------------------------------------------------
# fix_image (GUI-free)
# ---------------------------------------------------------------------------------------------

def test_fix_sends_exactly_the_prompt_and_the_current_picture_then_replaces_the_file(book):
    path = book / core.INTERACTIVE_FOLDER / IMAGE
    before_url = runner._data_url(str(path))
    progress_before = (book / core.INTERACTIVE_FOLDER / core.PROGRESS_FILENAME).read_bytes()
    painter, logs = Painter(), []
    prompt = 'Fix the hands: five fingers.\nKeep the rest.'
    result = _fix(book, painter, prompt, log_to=logs)
    assert result.ok and result.file == IMAGE and result.chapter_key == 'response_001_c.html'
    (request,) = painter.sent
    assert request['kind'] == 'image' and request['model'] == 'gemini-3-pro-image-preview'
    assert request['context'] == runner.IMAGE_CONTEXT
    assert request['ratio'] == '2:3' == result.ratio                      # from the picture's 60 x 90
    # the request text is the prompt and nothing else; no system message; the picture goes with it
    assert request['messages'] == [{'role': 'user', 'content': [
        {'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': {'url': before_url}}]}]
    assert _pixel(path)[2] == (250, 250, 250)                              # replaced
    names = os.listdir(path.parent)
    assert [n for n in names if n.startswith('Glossarion_')] == [IMAGE] and not [n for n in names if n.endswith('.tmp')]
    assert not [n for n in os.listdir(book) if n.startswith('image_generation_response')]
    assert (book / core.INTERACTIVE_FOLDER / core.PROGRESS_FILENAME).read_bytes() == progress_before
    assert 'data-glx' in (book / 'response_001_c.html').read_text(encoding='utf-8')
    assert any('fixed' in line for line in logs)


def test_another_format_back_is_re_encoded_so_the_chapter_keeps_its_file_name(book):
    painter = Painter(reply=_picture((0, 0, 250), (60, 90), 'JPEG'))
    assert _fix(book, painter, 'Fix it.').ok
    fmt, size, (r, g, b) = _pixel(book / core.INTERACTIVE_FOLDER / IMAGE)
    assert fmt == 'PNG' and size == (60, 90) and b > 200 and r < 30
    assert not list((book / core.INTERACTIVE_FOLDER).glob('Glossarion_ch001_1.jp*'))


def test_reference_list_sends_the_pictures_references_first_and_the_picture_last(book):
    folder = book / core.INTERACTIVE_FOLDER
    urls = [runner._data_url(str(folder / 'refs' / 'mira.png')), runner._data_url(str(folder / 'refs' / 'style.png')),
            runner._data_url(str(folder / IMAGE))]                         # the picture as it was before the fix
    painter = Painter()
    text = core.fix_preset_text({}, 'Match the character references')
    result = _fix(book, painter, text)
    assert result.ok and result.references == 2
    content = painter.sent[0]['messages'][-1]['content']
    assert content[0] == {'type': 'text', 'text': (
        'Redraw the characters in the last image so they look like their reference images:\n'
        'Image 1: Mira\nImage 2: ' + core.placeholder_text({}, 'style_reference') + '\n'
        'Keep the scene, pose and composition the same.')}
    assert [part['image_url']['url'] for part in content[1:]] == urls
    # no {reference_list} in the text: no reference goes with it
    painter = Painter()
    assert _fix(book, painter, 'Fix the faces.').references == 0
    assert len(painter.sent[0]['messages'][-1]['content']) == 2


def test_with_no_references_the_reference_line_is_removed(book):
    entry = ipc.read_progress_file(core.progress_path(str(book)))['chapters']['response_001_c.html']
    entry['images'][0]['refs'] = []
    ipc.set_entry(core.progress_path(str(book)), 'response_001_c.html', entry)
    painter = Painter()
    _fix(book, painter, 'Match them:\n{reference_list}\nKeep the rest.')
    assert painter.sent[0]['messages'][-1]['content'][0]['text'] == 'Match them:\nKeep the rest.'


def test_stop_before_or_during_the_request_leaves_the_picture_as_it_was(book):
    path = book / core.INTERACTIVE_FOLDER / IMAGE
    original = path.read_bytes()
    stop = threading.Event()
    stop.set()
    painter = Painter()
    result = _fix(book, painter, 'Fix it.', stop_event=stop)
    assert result.stopped and not result.ok and painter.sent == [] and path.read_bytes() == original
    stop = threading.Event()
    painter = Painter(on_send=stop.set)                                    # Stop while the request is in flight
    result = _fix(book, painter, 'Fix it.', stop_event=stop)
    assert result.stopped and len(painter.sent) == 1 and path.read_bytes() == original
    assert not list(path.parent.glob('*.tmp'))


def test_a_failed_request_or_a_missing_model_changes_nothing(book, monkeypatch):
    path = book / core.INTERACTIVE_FOLDER / IMAGE
    original = path.read_bytes()
    logs = []
    result = _fix(book, Painter(error=RuntimeError('the model is down')), 'Fix it.', log_to=logs)
    assert 'the model is down' in result.error and path.read_bytes() == original
    assert any('❌' in line for line in logs)
    with monkeypatch.context() as patch:
        patch.setattr(runner, 'resolve_image_model', lambda *a: runner.ImageModelChoice())
        painter = Painter()
        result = _fix(book, painter, 'Fix it.')
    assert 'no image-capable model' in result.error and painter.sent == [] and path.read_bytes() == original
    assert _fix(book, Painter(), '   ').error == 'the fix text is empty'
    assert runner.fix_image(dict(CONFIG), str(book), 'Glossarion_ch009_1.png', 'x',
                            client_factory=Painter().factory, log=lambda m: None).error == 'the picture file is missing'


def test_a_compiled_book_is_recompiled_after_a_fix_when_the_setting_is_on(book):
    calls = []
    assert not _fix(book, Painter(), 'Fix it.', recompile=calls.append).recompiled and calls == []   # no EPUB yet
    (book / 'Book.epub').write_bytes(b'PK')
    result = _fix(book, Painter(), 'Fix it.', recompile=calls.append)
    assert result.recompiled and calls == [str(book)]
    config = dict(CONFIG, interactive_images_recompile_after=False)
    assert not _fix(book, Painter(), 'Fix it.', recompile=calls.append, config=config).recompiled
    assert calls == [str(book)]


# ---------------------------------------------------------------------------------------------
# Desktop: the dialog, the Gallery menu and the job
# ---------------------------------------------------------------------------------------------

def _app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _owner(**extra):
    logs = []
    owner = SimpleNamespace(config=dict(CONFIG, **extra), logs=logs)
    owner.save_config = lambda show_message=False: True
    owner.append_log = logs.append
    return owner


def _wait_idle(owner, arrived=lambda: True, seconds=20):
    import interactive_images_gui as ixg
    from PySide6.QtTest import QTest

    waited = 0
    while ixg.busy(owner) and waited < seconds * 1000:
        QTest.qWait(20)
        waited += 20
    assert not ixg.busy(owner), "the fix did not finish"
    owner._interactive_images_run['thread'].join(10)
    # the job's signals are queued to this thread: let them arrive (``arrived`` says when the last one did)
    waited = 0
    while waited < 5000 and not arrived():
        QTest.qWait(20)
        waited += 20
    QTest.qWait(20)


def test_the_dialog_lists_the_presets_and_saves_your_own(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    owner = _owner()
    dialog = ixg.FixImageDialog(owner, str(book), IMAGE)
    names = [dialog.combo.itemText(i) for i in range(dialog.combo.count())]
    assert names == core.fix_preset_names(owner.config)
    assert dialog.preset_name() == 'Find and fix mistakes' and "Halgakos.ico" in dialog.combo.styleSheet()
    assert dialog.text() == core.fix_preset_text({}, 'Find and fix mistakes')
    assert dialog.parent() is None and not dialog.delete_btn.isEnabled()
    assert dialog.save_btn.text().startswith('💾') and dialog.fix_btn.text() == '🛠 Fix'
    dialog.combo.setCurrentText('Hands and fingers')
    assert dialog.text() == core.fix_preset_text({}, 'Hands and fingers')
    # edit, then save as a preset of your own
    dialog.editor.setPlainText('Six fingers on the left hand: five.')
    assert dialog.save_preset('Left hand') == 'Left hand'
    assert owner.config[core.FIX_USER_PRESETS_KEY] == {'Left hand': 'Six fingers on the left hand: five.'}
    assert dialog.preset_name() == 'Left hand' and dialog.delete_btn.isEnabled()
    assert dialog.text() == 'Six fingers on the left hand: five.'
    assert dialog.save_btn.text() == '💾 Saved!'                         # the house flash (with the save sound)
    # a built-in name is refused with a note; the built-in text stays
    assert dialog.save_preset('Face and eyes') is None and 'built-in' in dialog.note.text()
    assert core.fix_preset_text(owner.config, 'Face and eyes') == core.fix_builtin_presets()['Face and eyes']
    # the name is asked for when none is given
    monkeypatch.setattr(ixg, 'QInputDialog', SimpleNamespace(getText=lambda *a, **k: ('Asked', True)))
    assert dialog.save_preset() == 'Asked' and dialog.preset_name() == 'Asked'
    import review_dialog
    monkeypatch.setattr(review_dialog, 'confirm_prompt_profile_action', lambda *a: True)
    assert dialog.delete_preset() and 'Asked' not in owner.config[core.FIX_USER_PRESETS_KEY]
    assert dialog.preset_name() == 'Find and fix mistakes'


def test_the_gallery_right_click_menu_and_the_viewer_offer_fix_this_image(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, confirm=False)
    gallery.show()
    assert gallery.list.count() == 1
    image = gallery.images[0]
    menu, actions = gallery.context_menu_for(image)
    texts = [action.text() for action in menu.actions() if not action.isSeparator()]
    assert texts[0] == '🛠 Fix this image…' and ixg.FIX_MENU_ACTION in texts[0]
    fix = next(action for action, name in actions.items() if name == 'fix')
    assert fix.isEnabled()
    menu.deleteLater()
    dialog = gallery.fix_image(image)
    assert isinstance(dialog, ixg.FixImageDialog) and dialog.isVisible() and dialog.parent() is None
    assert owner._interactive_fix_dialog is dialog and dialog.file == IMAGE
    viewer = gallery.open_viewer(image)
    assert viewer.fix_btn.text() == '🛠 Fix this image…'
    viewer.fix_btn.click()                                                # the same picture: a fresh window
    assert owner._interactive_fix_dialog is not None and owner._interactive_fix_dialog.file == IMAGE
    viewer.close()


def test_fix_runs_as_an_interactive_images_job_and_the_gallery_shows_the_new_picture(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, confirm=False)
    gallery.show()
    release = threading.Event()
    painter = Painter(release=release)
    gallery.client_factory = painter.factory
    ended = []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    dialog = gallery.fix_image(gallery.images[0])
    dialog.combo.setCurrentText('Hands and fingers')
    dialog.editor.setPlainText('Five fingers, please.')
    assert dialog.fix()
    assert painter.started.wait(10)
    run = owner._interactive_images_run
    assert ixg.busy(owner) and run['kind'] == 'fix' and not run.get('done')
    assert owner.config[core.FIX_LAST_PRESET_KEY] == 'Hands and fingers'
    assert ixg._refuse_start(owner) == "Interactive Images is already running"
    assert not ixg.start_fix(owner, str(book), IMAGE, 'again', client_factory=painter.factory)   # one job at a time
    menu, actions = gallery.context_menu_for(gallery.images[0])
    assert not next(a for a, name in actions.items() if name == 'fix').isEnabled()
    menu.deleteLater()
    from PySide6.QtTest import QTest
    QTest.qWait(50)
    assert gallery.note.text().startswith('🛠 Fixing ' + IMAGE)
    release.set()
    _wait_idle(owner, lambda: ended)
    assert ended[0][1].ok and run['done'] and painter.sent[0]['messages'][-1]['content'][0]['text'] == 'Five fingers, please.'
    assert _pixel(book / core.INTERACTIVE_FOLDER / IMAGE)[2] == (250, 250, 250)
    assert gallery.list.count() == 1 and gallery.note.isHidden()
    assert any('fixed' in line for line in owner.logs)


def test_stop_ends_a_fix_job_and_keeps_the_picture(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner()
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None, confirm=False)
    painter = Painter(release=threading.Event())                          # never released: only Stop ends it
    original = (book / core.INTERACTIVE_FOLDER / IMAGE).read_bytes()
    ended = []
    ixg.run_bridge(owner).fix_finished.connect(lambda *args: ended.append(args))
    assert ixg.start_fix(owner, str(book), gallery.images[0], 'Fix it.', client_factory=painter.factory)
    assert painter.started.wait(10)
    assert ixg.stop_jobs(owner)                                           # what Stop Translation calls
    _wait_idle(owner, lambda: ended)
    assert ended[0][1].stopped
    assert (book / core.INTERACTIVE_FOLDER / IMAGE).read_bytes() == original
    assert 'stopped' in gallery.note.text()
