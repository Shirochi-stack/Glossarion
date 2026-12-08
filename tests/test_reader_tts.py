"""Read-aloud: the shared playback core (tts_core.ReadAloud), embedded-audio resolution, and the PySide6 reader's bar
(reader_tts_ui). Providers are never called: the synth and the player are fakes."""
import json
import os
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import tts_core  # noqa: E402

HTML = ("<html><body><h1>Chapter One</h1><p>First paragraph of text.</p><p>Second paragraph of text.</p>"
        "<p>Third paragraph of text.</p></body></html>")
HTML_AUDIO = ('<html><body><audio controls data-glx="audio" src="Interactive_Images/audio/Glossarion_ch001.mp3"></audio>'
              "<p>First paragraph of text.</p></body></html>")


class FakePlayer:
    def __init__(self):
        self.events = []
        self.played = []

    def play(self, path, rate):
        self.events.append(('play', path, rate))
        self.played.append(path)

    def pause(self):
        self.events.append(('pause',))

    def resume(self):
        self.events.append(('resume',))

    def stop(self):
        self.events.append(('stop',))


def _wait(predicate, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _synth_factory(calls):
    def synth(text, out_path):
        calls.append(text)
        with open(out_path, 'wb') as fh:
            fh.write(b'ID3' + text.encode('utf-8'))
    return synth


def _read(tmp_path, **kw):
    log = {'highlight': [], 'state': [], 'error': [], 'end': 0}
    player = FakePlayer()
    read = tts_core.ReadAloud(
        player, cache_dir=str(tmp_path / 'cache'),
        on_highlight=log['highlight'].append, on_state=log['state'].append, on_error=log['error'].append,
        on_end=lambda: log.__setitem__('end', log['end'] + 1), **kw)
    return read, player, log


def test_embedded_audio_is_played_instead_of_reading_live(tmp_path):
    read, player, log = _read(tmp_path)
    calls = []
    read.configure(_synth_factory(calls), {'ok': True})
    mode = read.load(HTML_AUDIO, lambda src: '/book/' + os.path.basename(src))
    assert mode == tts_core.MODE_EMBEDDED
    read.start()
    assert player.played == ['/book/Glossarion_ch001.mp3'] and not calls
    assert read.state == tts_core.READ_PLAYING
    read.clip_finished()
    assert log['end'] == 1 and read.state == tts_core.READ_IDLE


def test_live_reading_goes_paragraph_by_paragraph_and_prefetches_the_next(tmp_path):
    calls = []
    read, player, log = _read(tmp_path, prefetch=1)
    read.configure(_synth_factory(calls), {'ok': True, 'voice': 'v', 'model': 'm'})
    assert read.load(HTML) == tts_core.MODE_LIVE
    assert [p['text'] for p in read.paragraphs][0] == 'Chapter One'
    read.start()
    assert _wait(lambda: len(player.played) == 1)
    assert log['highlight'][0] == read.paragraphs[0]['n']
    assert _wait(lambda: len(calls) >= 2)  # paragraph 2 is generated while 1 plays
    first = player.played[0]
    assert os.path.isfile(first) and first.startswith(str(tmp_path / 'cache'))
    read.clip_finished()
    assert _wait(lambda: len(player.played) == 2)
    assert log['highlight'][1] == read.paragraphs[1]['n']
    assert calls[:2] == [read.paragraphs[0]['text'], read.paragraphs[1]['text']]
    read.close()


def test_previous_next_pause_resume_stop_and_speed(tmp_path):
    calls = []
    read, player, log = _read(tmp_path)
    read.configure(_synth_factory(calls), {'ok': True})
    read.load(HTML)
    read.start()
    assert _wait(lambda: len(player.played) == 1)
    assert read.next_paragraph() and _wait(lambda: len(player.played) == 2)
    assert read.queue.index == 1
    assert read.prev_paragraph() and _wait(lambda: len(player.played) == 3)
    assert read.queue.index == 0 and not read.prev_paragraph()
    assert _wait(lambda: read.state == tts_core.READ_PLAYING)
    read.pause()
    assert read.state == tts_core.READ_PAUSED and ('pause',) in player.events
    read.resume()
    assert read.state == tts_core.READ_PLAYING and ('resume',) in player.events
    assert read.set_speed(1.5) == 1.5 and read.queue.speed == 1.5
    read.stop()
    assert read.state == tts_core.READ_IDLE and player.events[-1] == ('stop',)
    read.close()


def test_the_end_of_the_chapter_calls_on_end_once(tmp_path):
    calls = []
    read, player, log = _read(tmp_path)
    read.configure(_synth_factory(calls), {'ok': True})
    read.load("<p>Only one paragraph here.</p>")
    read.start()
    assert _wait(lambda: len(player.played) == 1)
    read.clip_finished()
    assert log['end'] == 1 and read.state == tts_core.READ_IDLE


def test_no_provider_is_a_clear_error_and_nothing_plays(tmp_path):
    read, player, log = _read(tmp_path)
    read.configure(None, {'ok': False, 'error': 'No text-to-speech provider is set.'})
    read.load(HTML)
    read.start()
    assert log['error'] == ['No text-to-speech provider is set.'] and not player.played
    assert read.state == tts_core.READ_IDLE


def test_a_failing_synth_reports_and_goes_idle(tmp_path):
    def synth(text, out_path):
        raise RuntimeError('boom')

    read, player, log = _read(tmp_path)
    read.configure(synth, {'ok': True})
    read.load(HTML)
    read.start()
    assert _wait(lambda: bool(log['error']))
    assert 'boom' in log['error'][0] and not player.played and read.state == tts_core.READ_IDLE
    read.close()


def test_an_empty_chapter_has_nothing_to_read(tmp_path):
    read, player, log = _read(tmp_path)
    read.configure(_synth_factory([]), {'ok': True})
    assert read.load('<html><body></body></html>') == tts_core.MODE_EMPTY
    read.start()
    assert log['error'] and not player.played


def test_a_stale_clip_after_stop_is_dropped(tmp_path):
    gate = threading.Event()

    def slow(text, out_path):
        gate.wait(3)
        with open(out_path, 'wb') as fh:
            fh.write(b'x')

    read, player, log = _read(tmp_path)
    read.configure(slow, {'ok': True})
    read.load(HTML)
    read.start()
    read.stop()
    gate.set()
    time.sleep(0.3)
    assert not player.played
    read.close()


def test_resolve_embedded_audio_from_the_output_folder_and_from_the_epub(tmp_path):
    out = tmp_path / 'Interactive_Images'
    (out / 'audio').mkdir(parents=True)
    clip = out / 'audio' / 'Glossarion_ch001.mp3'
    clip.write_bytes(b'ID3abc')
    got = tts_core.resolve_embedded_audio('../Interactive_Images/audio/Glossarion_ch001.mp3', [str(out)], '', '')
    assert os.path.normpath(got) == str(clip)
    epub = tmp_path / 'book.epub'
    with zipfile.ZipFile(epub, 'w') as zf:
        zf.writestr('OEBPS/Interactive_Images/audio/Glossarion_ch002.mp3', b'ID3zip')
    cache = tmp_path / 'cache'
    got = tts_core.resolve_embedded_audio('Interactive_Images/audio/Glossarion_ch002.mp3', [], str(epub), str(cache))
    assert got and Path(got).read_bytes() == b'ID3zip' and str(cache) in got
    assert tts_core.resolve_embedded_audio('https://x/y.mp3', [], '', '') == ''
    assert tts_core.resolve_embedded_audio('missing.mp3', [], str(epub), str(cache)) == ''


def test_make_live_synth_reports_a_missing_provider():
    synth, info = tts_core.make_live_synth({})
    assert synth is None and not info['ok'] and 'No text-to-speech provider' in info['error']


# ---- the PySide6 reader bar -------------------------------------------------------------------------------

pyside = pytest.importorskip("PySide6")


def _app():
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


def _harness(tmp_path, html=HTML, config=None):
    from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout
    import reader_tts_ui as rtu

    scripts = []

    class Page:
        def runJavaScript(self, script, callback=None):
            scripts.append(script)
            if callback is not None:
                callback(-1)

        def settings(self):
            class S:
                def setAttribute(self, *a):
                    pass
            return S()

    class View:
        def page(self):
            return Page()

    class Dialog(rtu.ReaderTtsMixin, QDialog):
        def __init__(self):
            super().__init__()
            self._config = dict(config or {})
            self._chapters = [('c1', html)]
            self._current_row = 0
            self._reader = View()
            self._extra_image_dirs = []
            self._epub_path = ''
            self._layout = QVBoxLayout(self)
            self._layout.addWidget(QPushButton('nav'))
            self._tts_install(self._layout)

        def _make_toolbar_btn(self, text, tip, width=36):
            return QPushButton(text)

        def _tts_cache_dir(self):
            return str(tmp_path / 'clips')

    return Dialog(), scripts


def test_the_pyside_reader_has_the_read_aloud_hooks():
    text = (SRC / 'epub_library.py').read_text(encoding='utf-8')
    assert 'class EpubReaderDialog(ReaderTtsMixin, ' in text
    for needle in ('self._tts_add_toolbar_button(toolbar)', 'self._tts_install(reader_layout)',
                   'self._tts_on_page_loaded()', 'self._tts_shutdown()'):
        assert needle in text
    ui = (SRC / 'reader_tts_ui.py').read_text(encoding='utf-8')
    assert 'create_preview_pool_button' in ui and "POOL = 'tts'" in ui
    assert 'import QMediaPlayer' not in ui and 'PySide6.QtMultimedia' not in ui


def test_the_bar_has_the_controls_and_remembers_speed_and_auto_continue(tmp_path, qt_cleanup):
    import reader_tts_ui as rtu
    dialog, scripts = _harness(tmp_path, config={rtu.SPEED_KEY: 1.5, rtu.AUTO_CONTINUE_KEY: True})
    try:
        bar = dialog._tts_ensure()
        assert bar is not None
        assert dialog._tts_speed.currentData() == 1.5 and dialog._tts_auto.isChecked()
        dialog._tts_speed.setCurrentIndex(dialog._tts_speed.findData(2.0))
        assert dialog._config[rtu.SPEED_KEY] == 2.0 and dialog._tts_read.speed == 2.0
        dialog._tts_auto.setChecked(False)
        assert dialog._config[rtu.AUTO_CONTINUE_KEY] is False
        assert 'TTS Keys' in dialog._tts_keys_btn.text()
        assert dialog._layout.indexOf(bar) < dialog._layout.count() - 1  # above the nav bar
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_bar_shows_the_no_provider_error_and_the_pool_redirect(tmp_path, qt_cleanup, monkeypatch):
    import multi_api_key_manager as manager
    opened = []
    monkeypatch.setattr(manager, 'open_multi_api_key_pool_preview', lambda parent, owner, pool: opened.append(pool))
    dialog, scripts = _harness(tmp_path)
    try:
        dialog._tts_ensure()
        dialog._tts_toggle_bar()
        dialog._tts_play_pause()
        _app().processEvents()
        assert 'No text-to-speech provider' in dialog._tts_status.text()
        assert dialog._tts_read.state == tts_core.READ_IDLE
        dialog._tts_keys_btn.click()
        assert opened == ['tts']
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_live_reading_drives_the_page_audio_and_the_highlight(tmp_path, qt_cleanup):
    dialog, scripts = _harness(tmp_path)
    calls = []
    try:
        dialog._tts_ensure()
        dialog._tts_prepare_chapter()
        dialog._tts_read.configure(_synth_factory(calls), {'ok': True})
        dialog._tts_start()
        assert _wait(lambda: any('new Audio' in s for s in scripts) or (_app().processEvents() or False), 5)
        _app().processEvents()
        assert any('new Audio' in s and 'Chapter One' not in s for s in scripts)
        assert any('glx-tts-now' in s and 'Chapter One' in s for s in scripts)
        assert dialog._tts_poll.isActive()
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_embedded_audio_chapter_points_the_page_controls_at_the_file(tmp_path, qt_cleanup):
    out = tmp_path / 'Interactive_Images' / 'audio'
    out.mkdir(parents=True)
    (out / 'Glossarion_ch001.mp3').write_bytes(b'ID3abc')
    dialog, scripts = _harness(tmp_path, html=HTML_AUDIO)
    dialog._extra_image_dirs = [str(tmp_path / 'Interactive_Images')]
    try:
        dialog._tts_ensure()
        assert dialog._tts_prepare_chapter() == tts_core.MODE_EMBEDDED
        assert any("querySelectorAll('audio')" in s and 'Glossarion_ch001.mp3' in s for s in scripts)
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_highlight_script_carries_the_text_as_a_json_literal():
    import reader_tts_ui as rtu
    script = rtu.highlight_script('He said "hi"\nthen left')
    assert json.dumps('He said "hi"\nthen left', ensure_ascii=False) in script
    assert 'glx-tts-now' in script
    assert json.dumps('/a b/c.mp3') in rtu.play_script('/a b/c.mp3', 1.25)


def test_a_cut_short_play_is_not_an_error_and_errors_belong_to_the_current_clip():
    """Review finding: Pause / Next right after a clip started made play()'s AbortError stop reading."""
    import reader_tts_ui as rtu
    script = rtu.play_script('/c.mp3', 1.0)
    assert "e.name === 'AbortError'" in script and 'window.__glxTts === a' in script
    resumed = rtu.play_script('/c.mp3', 1.0, 12.5, True)
    assert 'a.currentTime = start' in resumed and resumed.rstrip().endswith('12.5, true)')
    assert 'currentTime' in rtu._POLL_JS


def test_a_re_render_of_the_same_chapter_keeps_reading(tmp_path, qt_cleanup):
    """Review finding: every font / theme / layout re-render (loadFinished) stopped read-aloud."""
    dialog, scripts = _harness(tmp_path)
    calls = []
    try:
        dialog._tts_ensure()
        dialog._tts_bar.show()
        dialog._tts_prepare_chapter()
        dialog._tts_read.configure(_synth_factory(calls), {'ok': True})
        dialog._tts_start()
        assert _wait(lambda: (_app().processEvents() or False) or dialog._tts_read.state == tts_core.READ_PLAYING, 5)
        _app().processEvents()
        dialog._tts_now_time = 3.25
        scripts.clear()
        dialog._tts_on_page_loaded()                       # the same chapter rendered again
        assert dialog._tts_read.state == tts_core.READ_PLAYING
        assert any('new Audio' in s and '3.25, false)' in s for s in scripts)
        dialog._chapters.append(('c2', HTML))
        dialog._current_row = 1                            # a real chapter change loads that chapter
        dialog._tts_on_page_loaded()
        assert dialog._tts_row == 1
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_other_language_or_chapter_on_the_page_is_what_gets_read(tmp_path, qt_cleanup, monkeypatch):
    """Owner report: read-aloud kept reading the raw prologue after the reader switched to the translation."""
    calls = []
    monkeypatch.setattr(tts_core, 'make_live_synth', lambda config, out, formats=None: (_synth_factory(calls), {'ok': True}))
    raw = '<html><body><p>Raw prologue line.</p><p>Second raw line.</p></body></html>'
    translated = '<html><body><p>Translated prologue line.</p><p>Second translated line.</p></body></html>'
    dialog, scripts = _harness(tmp_path, html=raw)
    try:
        dialog._tts_ensure()
        dialog._tts_bar.show()
        dialog._tts_prepare_chapter()
        dialog._tts_start()
        assert _wait(lambda: (_app().processEvents() or False) or dialog._tts_read.state == tts_core.READ_PLAYING, 5)
        dialog._chapters = [('c1', translated)]            # the raw / translated toggle: same chapter row
        dialog._tts_on_page_loaded()
        assert dialog._tts_read.paragraphs[0]['text'] == 'Translated prologue line.'
        assert _wait(lambda: (_app().processEvents() or False) or dialog._tts_read.state == tts_core.READ_PLAYING, 5)
        assert _wait(lambda: (_app().processEvents() or False) or 'Translated prologue line.' in calls, 5)
        dialog._chapters.append(('c2', '<html><body><p>Chapter two.</p></body></html>'))
        dialog._current_row = 1                            # the next chapter while reading: read on in it
        dialog._tts_on_page_loaded()
        assert dialog._tts_read.paragraphs[0]['text'] == 'Chapter two.'
        assert dialog._tts_read.state != tts_core.READ_IDLE
        dialog._tts_read.toggle()                          # paused, then the page changes: loaded, not started
        assert _wait(lambda: (_app().processEvents() or False) or dialog._tts_read.state == tts_core.READ_PAUSED, 5)
        dialog._chapters[1] = ('c2', '<html><body><p>Chapter two, raw.</p></body></html>')
        dialog._tts_on_page_loaded()
        assert dialog._tts_read.paragraphs[0]['text'] == 'Chapter two, raw.'
        assert dialog._tts_read.state == tts_core.READ_IDLE
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_auto_continue_is_on_by_default_and_has_the_apps_tick(tmp_path, qt_cleanup):
    from PySide6.QtWidgets import QLabel
    dialog, scripts = _harness(tmp_path)
    try:
        dialog._tts_ensure()
        assert dialog._tts_auto.isChecked()
        _app().processEvents()
        tick = dialog._tts_auto.findChild(QLabel)
        assert tick is not None and tick.text() == '✓' and not tick.isHidden()
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_end_of_a_clip_is_seen_through_the_pages_json_answer(tmp_path, qt_cleanup):
    """Owner report "stuck on the first sentence": WebEngine hands a JavaScript array back as '', so the poll never
    saw a clip end. The poll asks for a JSON string."""
    import reader_tts_ui as rtu
    assert rtu._POLL_JS.startswith('JSON.stringify(')
    dialog, scripts = _harness(tmp_path)
    finished = []
    try:
        dialog._tts_ensure()
        dialog._tts_read.clip_finished = lambda: finished.append(1)
        dialog._tts_js = lambda script, callback=None: callback('[1, "", 0.5]') if callback else None
        dialog._tts_ended_seen = 0
        dialog._tts_poll_page()
        assert finished == [1] and dialog._tts_now_time == 0.5
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_reader_page_may_play_read_aloud_clips_without_a_click_in_it(qt_cleanup):
    import epub_library
    if not epub_library._HAS_WEBENGINE:
        pytest.skip('no WebEngine')
    from PySide6.QtWebEngineCore import QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    view = QWebEngineView()
    try:
        assert epub_library._configure_epub_reader_web_settings(view)
        assert not view.settings().testAttribute(QWebEngineSettings.PlaybackRequiresUserGesture)
    finally:
        view.deleteLater()
