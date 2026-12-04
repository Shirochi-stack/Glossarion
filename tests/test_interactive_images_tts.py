"""Interactive Images "Enable TTS": the setting, the narration pass of a run (resume, failure isolation, toggle off = no
change), the <audio> insertion / strip, the progress records and the EPUB manifest. HTTP / providers are mocked."""
import json
import os
import sys
import threading
import zipfile
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import CH1, CONFIG, Fleet, PLAN  # noqa: E402,F401

POOL = {'use_tts_keys': True, 'tts_keys': [{'api_key': 'k', 'model': 'inworld-tts-2', 'enabled': True,
                                            'tts_provider': 'inworld', 'tts_voice': 'community-x'}]}


class TtsFleet(Fleet):
    """Fleet + a ``tts`` client whose ``text_to_speech`` writes a tiny MP3 and records the text."""

    def __init__(self, fail_on=None):
        super().__init__()
        self.spoken = []
        self.fail_on = fail_on
        self.tts_kinds = 0

    def factory(self, kind, model, config, output_dir):
        if kind != 'tts':
            return super().factory(kind, model, config, output_dir)
        fleet = self
        fleet.tts_kinds += 1

        class Client:
            model = 'gpt-test'
            api_key = 'k'

            def text_to_speech(self, text, output_path, voice=None, audio_format=None):
                with fleet.lock:
                    fleet.spoken.append((text, voice, audio_format))
                if fleet.fail_on and fleet.fail_on in text:
                    raise RuntimeError('provider down')
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, 'wb') as handle:
                    handle.write(b'ID3\x03\x00\x00\x00\x00\x00\x00frame')
                return output_path

        return Client()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ('TTS_PROVIDER', 'TTS_MODEL', 'TTS_AUDIO_FORMAT', 'TTS_VOICE', 'OPENAI_TTS_ENDPOINT',
                 'GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_TTS_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(runner, 'configure_image_key_pool', lambda config, log: None)
    import image_job
    monkeypatch.setattr(image_job, 'configure_tts_key_pool', lambda config, log=None, only_if_changed=False: None)


@pytest.fixture
def book(tmp_path):
    out = tmp_path / 'book'
    out.mkdir()
    (out / 'response_001_ch1.html').write_text(CH1, encoding='utf-8')
    (out / 'response_002_ch2.html').write_text('<html><body><nav>x</nav></body></html>', encoding='utf-8')
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': {
        'a': {'actual_num': 1, 'output_file': 'response_001_ch1.html', 'status': 'completed'},
        'b': {'actual_num': 2, 'output_file': 'response_002_ch2.html', 'status': 'completed'}}}), encoding='utf-8')
    return out


def _config(**extra):
    return dict(CONFIG, interactive_images_per_chapter='1', interactive_images_skip_without_glossary=False,
                interactive_images_tts=True, **POOL, **extra)


def test_the_setting_is_off_by_default_typed_and_read_by_settings_from_config():
    assert core.DEFAULTS['interactive_images_tts'] is False
    assert core.settings_from_config({}).tts is False
    assert core.settings_from_config({'interactive_images_tts': True}).tts is True
    assert core.coerce_setting('interactive_images_tts', 'false') is False
    assert core.settings_values({'interactive_images_tts': True})['interactive_images_tts'] is True


def test_audio_names_paths_and_the_player_element():
    assert core.audio_filename(12) == 'Glossarion_ch012.mp3'
    assert core.audio_src('Glossarion_ch012.mp3') == 'Interactive_Images/audio/Glossarion_ch012.mp3'
    assert core.is_interactive_audio_src('../Interactive_Images/audio/a.mp3')
    assert not core.is_interactive_audio_src('audio/a.mp3') and not core.is_interactive_audio_src('Interactive_Images/a.png')
    html = '<html><body><h1>T</h1><p>Text.</p></body></html>'
    once = core.apply_audio(html, 'Interactive_Images/audio/a.mp3')
    assert once.index('<audio') < once.index('<h1>') and 'controls' in once and 'data-glx="audio"' in once
    assert core.apply_audio(once, 'Interactive_Images/audio/a.mp3') == once        # a rerun never doubles it
    assert core.has_audio(once) and core.has_injections(once)
    assert core.strip_injections(once) == html and core.strip_injections(core.strip_injections(once)) == html
    wrapped = f'<html><body>{core.BOOK_WRAPPER_OPEN}<p>x</p></div></body></html>'
    assert core.apply_audio(wrapped, 's.mp3').index('<audio') > wrapped.index('glx-book')
    ok, _ = core.check_text_unchanged(html, once)
    assert ok


def test_toggle_off_makes_no_tts_client_and_leaves_the_chapter_as_before(book):
    fleet = TtsFleet()
    config = _config()
    config['interactive_images_tts'] = False
    result = runner.run_interactive_images(config, str(book), client_factory=fleet.factory, log=lambda *_a: None)
    assert fleet.tts_kinds == 0 and fleet.spoken == [] and result.tts_done == 0
    html = (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    assert '<audio' not in html and 'Interactive_Images/Glossarion_ch001_1.png' in html
    assert not (book / core.INTERACTIVE_FOLDER / 'audio').exists()
    assert not ipc.read_progress_file(core.progress_path(str(book))).get('tts')


def test_toggle_on_narrates_each_chapter_with_text_after_the_images(book):
    fleet = TtsFleet()
    logs = []
    result = runner.run_interactive_images(_config(), str(book), client_factory=fleet.factory, log=logs.append)
    assert result.tts_done == 1 and result.tts_failed == 0
    audio = book / core.INTERACTIVE_FOLDER / 'audio' / 'Glossarion_ch001.mp3'
    assert audio.is_file() and audio.stat().st_size > 0
    assert not (book / core.INTERACTIVE_FOLDER / 'audio' / 'Glossarion_ch002.mp3').exists()   # a chapter with no text
    html = (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    assert html.count('<audio') == 1 and 'src="Interactive_Images/audio/Glossarion_ch001.mp3"' in html
    assert 'Interactive_Images/Glossarion_ch001_1.png' in html          # the image work is intact
    assert len(fleet.spoken) == 1 and 'Mira walked to the lantern gate.' in fleet.spoken[0][0]
    assert fleet.spoken[0][1] is None or isinstance(fleet.spoken[0][1], str)
    data = ipc.read_progress_file(core.progress_path(str(book)))
    assert data['tts']['response_001_ch1.html']['tts_status'] == 'tts_completed'
    assert data['tts']['response_001_ch1.html']['tts_file'] == 'audio/Glossarion_ch001.mp3'
    assert data['tts']['response_002_ch2.html']['tts_status'] == 'no_tts'
    assert data['chapters']['response_001_ch1.html']['status'] == 'completed'


def test_a_rerun_reuses_the_audio_file_and_makes_no_tts_request(book):
    fleet = TtsFleet()
    runner.run_interactive_images(_config(), str(book), client_factory=fleet.factory, log=lambda *_a: None)
    first = len(fleet.spoken)
    before = (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    runner.run_tts_only(_config(), str(book), ['response_001_ch1.html'], client_factory=fleet.factory, log=lambda *_a: None)
    assert len(fleet.spoken) == first
    assert (book / 'response_001_ch1.html').read_text(encoding='utf-8') == before
    # a full rebuild (images again) strips and re-adds the player: exactly one, same file, still no new TTS request
    runner.run_interactive_images(_config(), str(book), ['response_001_ch1.html'], client_factory=fleet.factory,
                                  log=lambda *_a: None)
    html = (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    assert html.count('<audio') == 1 and len(fleet.spoken) == first


def test_a_tts_failure_logs_clearly_keeps_the_images_and_leaves_no_player(book):
    fleet = TtsFleet(fail_on='lantern')
    logs = []
    result = runner.run_interactive_images(_config(), str(book), client_factory=fleet.factory, log=logs.append)
    assert result.completed == 1 and result.tts_failed == 1 and result.tts_done == 0
    html = (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    assert '<audio' not in html and 'Interactive_Images/Glossarion_ch001_1.png' in html
    assert any('TTS failed' in line and 'provider down' in line for line in logs)
    data = ipc.read_progress_file(core.progress_path(str(book)))
    assert data['tts']['response_001_ch1.html']['tts_status'] == 'failed'
    assert 'provider down' in data['tts']['response_001_ch1.html']['tts_error']
    assert data['chapters']['response_001_ch1.html']['status'] == 'completed'


def test_no_tts_provider_logs_once_and_changes_nothing(book):
    fleet = TtsFleet()
    config = _config()
    config.pop('use_tts_keys'), config.pop('tts_keys')
    config.pop('api_key', None)
    logs = []
    result = runner.run_interactive_images(config, str(book), client_factory=fleet.factory, log=logs.append)
    assert fleet.spoken == [] and result.completed == 1
    assert sum('no text-to-speech provider' in line.lower() for line in logs) == 1


def test_run_tts_only_skips_done_chapters_and_the_progress_rows_follow(book):
    fleet = TtsFleet()
    config = _config()
    model = ipc.open_progress(str(book))
    assert [row.status for row in ipc.tts_rows(model)] == ['pending', 'pending']
    result = runner.run_tts_only(config, str(book), log=lambda *_a: None, client_factory=fleet.factory)
    assert (result.tts_done, result.tts_failed) == (1, 0)
    model = ipc.open_progress(str(book))
    rows = {row.key: row for row in ipc.tts_rows(model)}
    assert rows['response_001_ch1.html'].status == 'tts_completed' and rows['response_001_ch1.html'].icon == '✅'
    assert rows['response_002_ch2.html'].status == 'skipped'                 # no text
    stats = ipc.tts_stats(model)
    assert (stats['done'], stats['failed'], stats['pending'], stats['skipped']) == (1, 0, 0, 1)
    # "Reset TTS Selected": the record, the file and the player are gone
    assert ipc.reset_tts(str(book), ['response_001_ch1.html']) == 1
    assert not (book / core.INTERACTIVE_FOLDER / 'audio' / 'Glossarion_ch001.mp3').exists()
    assert '<audio' not in (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    assert ipc.tts_rows(ipc.open_progress(str(book)))[0].status == 'pending'
    # a missing audio file turns a done row back into pending
    runner.run_tts_only(config, str(book), log=lambda *_a: None, client_factory=fleet.factory)
    os.remove(book / core.INTERACTIVE_FOLDER / 'audio' / 'Glossarion_ch001.mp3')
    assert ipc.tts_rows(ipc.open_progress(str(book)))[0].status == 'pending'


def test_the_epub_gets_the_audio_manifest_item_and_the_player(book, monkeypatch):
    monkeypatch.setenv('EPUB_LAYOUT_MODE', 'epub3')
    monkeypatch.setenv('LEGACY_EPUB_STRUCTURE', '0')
    for name in ('EPUB_CSS_OVERRIDE_PATH', 'OUTPUT_DIRECTORY'):
        monkeypatch.delenv(name, raising=False)
    fleet = TtsFleet()
    runner.run_interactive_images(_config(), str(book), client_factory=fleet.factory, log=lambda *_a: None)
    (book / core.INTERACTIVE_FOLDER / 'audio' / 'Glossarion_ch009.mp3').write_bytes(b'ID3unused')   # referenced by no chapter
    import epub_converter
    epub_converter.compile_epub(str(book), log_callback=lambda _m: None)
    epub = next(p for p in book.iterdir() if p.suffix == '.epub')
    with zipfile.ZipFile(epub) as zf:
        names = zf.namelist()
        opf = zf.read(next(n for n in names if n.endswith('.opf'))).decode('utf-8')
        chapter = zf.read(next(n for n in names if n.endswith('response_001_ch1.html'))).decode('utf-8')
    assert any(n.endswith('Interactive_Images/audio/Glossarion_ch001.mp3') for n in names)
    assert not any('Glossarion_ch009' in n for n in names)
    assert 'href="Interactive_Images/audio/Glossarion_ch001.mp3"' in opf and 'media-type="audio/mpeg"' in opf
    assert '<audio' in chapter and 'src="Interactive_Images/audio/Glossarion_ch001.mp3"' in chapter and 'controls' in chapter


def test_the_epub_player_src_follows_the_legacy_structure_prefix(book, monkeypatch):
    monkeypatch.setenv('EPUB_LAYOUT_MODE', 'epub2')
    monkeypatch.setenv('LEGACY_EPUB_STRUCTURE', '1')
    for name in ('EPUB_CSS_OVERRIDE_PATH', 'OUTPUT_DIRECTORY'):
        monkeypatch.delenv(name, raising=False)
    runner.run_tts_only(_config(), str(book), log=lambda *_a: None, client_factory=TtsFleet().factory)
    import epub_converter
    epub_converter.compile_epub(str(book), log_callback=lambda _m: None)
    epub = next(p for p in book.iterdir() if p.suffix == '.epub')
    with zipfile.ZipFile(epub) as zf:
        chapter = zf.read(next(n for n in zf.namelist() if n.endswith('response_001_ch1.html'))).decode('utf-8')
    assert 'src="../Interactive_Images/audio/Glossarion_ch001.mp3"' in chapter


def test_the_tts_pool_is_set_up_through_the_shared_pool_helper(monkeypatch):
    """Review finding: setting up the TTS pool reset the Image Gen / Edit pool too (a running job lost its rotation)."""
    import image_job
    calls, image_calls = [], []
    monkeypatch.setattr(runner, 'configure_image_key_pool', lambda config, log: image_calls.append(config))
    monkeypatch.setattr(image_job, 'configure_tts_key_pool',
                        lambda config, log=None, only_if_changed=False: calls.append((config, only_if_changed)))
    runner.configure_tts_key_pool({'x': 1}, print)
    runner.configure_tts_key_pool({'x': 2}, print, only_if_changed=True)
    assert calls == [({'x': 1}, False), ({'x': 2}, True)] and image_calls == []
    assert runner.tts_model_for({'model': 'gpt-4o'}) == 'gpt-4o-mini-tts'   # never a chat model
    assert runner.tts_model_for({'interactive_images_text_model': 'gpt-5', 'tts_model': 'tts-1'}) == 'tts-1'


def test_the_tts_environment_comes_from_the_config_and_is_put_back(monkeypatch):
    monkeypatch.delenv('TTS_VOICE', raising=False)
    monkeypatch.setenv('OPENAI_TTS_ENDPOINT', 'http://already/set')
    with runner._tts_environment({'tts_voice': 'alloy', 'openai_tts_endpoint': 'http://other'}):
        assert os.environ['TTS_VOICE'] == 'alloy' and os.environ['OPENAI_TTS_ENDPOINT'] == 'http://already/set'
    assert 'TTS_VOICE' not in os.environ


def test_the_narration_client_model_is_the_shared_tts_model_never_the_text_model():
    """Review finding: the narration client was built from the Interactive Images text (chat) model."""
    chat = {'interactive_images_text_model': 'gemini-2.5-pro', 'model': 'claude-sonnet'}
    assert runner.tts_model_for(chat) == 'gpt-4o-mini-tts'
    assert runner.tts_model_for(dict(chat, tts_model='inworld-tts-2')) == 'inworld-tts-2'
    pool = dict(chat, use_tts_keys=True, tts_keys=[{'api_key': 'k', 'enabled': False, 'model': 'x'},
                                                    {'api_key': 'k', 'enabled': True, 'model': 'inworld-tts-2-flash'}])
    assert runner.tts_model_for(pool) == 'inworld-tts-2-flash'                  # the first enabled key's model
    assert runner.tts_model_for(dict(pool, tts_model='local-kokoro')) == 'local-kokoro'


def test_the_tts_model_and_format_settings_reach_the_environment_and_are_put_back(monkeypatch):
    for name in ('TTS_MODEL', 'TTS_AUDIO_FORMAT'):
        monkeypatch.delenv(name, raising=False)
    with runner._tts_environment({'tts_model': 'inworld-tts-2', 'tts_audio_format': 'MP3'}):
        assert os.environ['TTS_MODEL'] == 'inworld-tts-2' and os.environ['TTS_AUDIO_FORMAT'] == 'mp3'
    assert 'TTS_MODEL' not in os.environ and 'TTS_AUDIO_FORMAT' not in os.environ


def test_the_tts_client_is_made_from_the_tts_model(book):
    fleet = TtsFleet()
    seen = []
    base = fleet.factory

    def factory(kind, model, config, output_dir):
        if kind == 'tts':
            seen.append(model)
        return base(kind, model, config, output_dir)

    runner.run_tts_only(_config(interactive_images_text_model='gemini-2.5-pro', tts_model='inworld-tts-2'), str(book),
                        log=lambda *_a: None, client_factory=factory)
    assert seen and set(seen) == {'inworld-tts-2'}


# ---- review fixes ------------------------------------------------------------------------------------------------

def test_overlapping_tts_environments_keep_the_values_until_the_last_one_leaves(monkeypatch):
    """Review finding: read-aloud's two prefetch workers raced; the first to leave popped the voice and endpoint
    while the second request still waited on the client lock."""
    for name in ('TTS_VOICE', 'OPENAI_TTS_ENDPOINT'):
        monkeypatch.delenv(name, raising=False)
    config = {'tts_voice': 'v1', 'openai_tts_endpoint': 'http://localhost:8000/v1/audio/speech'}
    first, second = runner._tts_environment(config), runner._tts_environment(config)
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert os.environ.get('TTS_VOICE') == 'v1'
    assert os.environ.get('OPENAI_TTS_ENDPOINT') == 'http://localhost:8000/v1/audio/speech'
    second.__exit__(None, None, None)
    assert 'TTS_VOICE' not in os.environ and 'OPENAI_TTS_ENDPOINT' not in os.environ
    # threads: every request sees the voice while it runs
    seen, barrier = [], threading.Barrier(2)

    def worker():
        with runner._tts_environment(config):
            barrier.wait()
            seen.append(os.environ.get('TTS_VOICE'))
            barrier.wait()

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == ['v1', 'v1'] and 'TTS_VOICE' not in os.environ


def test_stop_during_narration_leaves_the_chapter_pending_not_in_progress(book):
    fleet = TtsFleet()
    stop = threading.Event()
    base = fleet.factory

    def factory(kind, model, config, output_dir):
        client = base(kind, model, config, output_dir)
        if kind == 'tts':
            def speak(text, output_path, voice=None, audio_format=None):
                stop.set()
                raise RuntimeError('cancelled')
            client.text_to_speech = speak
        return client

    result = runner.run_tts_only(_config(), str(book), log=lambda *_a: None, client_factory=factory, stop_event=stop)
    assert result.stopped
    data = ipc.read_progress_file(core.progress_path(str(book)))
    assert 'response_001_ch1.html' not in (data.get('tts') or {})
    assert ipc.tts_rows(ipc.open_progress(str(book)))[0].status == 'pending'


def test_the_tts_pass_reports_progress_per_chapter(book):
    calls = []
    runner.run_tts_only(_config(), str(book), log=lambda *_a: None, client_factory=TtsFleet().factory,
                        on_progress=lambda key, status: calls.append((key, status)))
    assert ('response_001_ch1.html', 'done') in calls and len(calls) == 2


def test_an_image_rebuild_or_reset_keeps_the_narration_player(book):
    """Review finding: rebuilding a chapter's images (or Enable TTS off, or Reset images) dropped its <audio> while the
    TTS record still said done."""
    fleet = TtsFleet()
    runner.run_interactive_images(_config(), str(book), client_factory=fleet.factory, log=lambda *_a: None)
    config = _config()
    config['interactive_images_tts'] = False
    runner.run_interactive_images(config, str(book), ['response_001_ch1.html'], client_factory=fleet.factory,
                                  log=lambda *_a: None)
    html = (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    assert html.count('<audio') == 1 and 'Interactive_Images/Glossarion_ch001_1.png' in html
    assert ipc.delete_entries(str(book), ['response_001_ch1.html']) == 1
    html = (book / 'response_001_ch1.html').read_text(encoding='utf-8')
    assert html.count('<audio') == 1 and 'Glossarion_ch001_1.png' not in html
    assert ipc.tts_rows(ipc.open_progress(str(book)))[0].status == 'tts_completed'


def test_live_read_aloud_sets_up_only_the_tts_pool_once_per_config(monkeypatch, tmp_path):
    """Review finding: every chapter load reset both shared pools (a running job lost its rotation state)."""
    import image_job
    import tts_core
    calls, built = [], []
    monkeypatch.setattr(image_job, 'configure_tts_key_pool',
                        lambda config, log=None, only_if_changed=False: calls.append(only_if_changed))
    monkeypatch.setattr(runner, 'configure_image_key_pool', lambda config, log: pytest.fail('image pool reset'))
    monkeypatch.setattr(runner, '_default_client_factory',
                        lambda kind, model, config, output_dir: built.append(model) or type('C', (), {'model': model})())
    tts_core._LIVE_SYNTH.clear()
    config = dict(POOL)
    first = tts_core.make_live_synth(config, str(tmp_path))
    second = tts_core.make_live_synth(dict(config), str(tmp_path))
    assert first[0] is second[0] and calls == [True] and len(built) == 1
    assert first[1]['ext'] == 'mp3'                    # an Inworld pool entry
    tts_core._LIVE_SYNTH.clear()
