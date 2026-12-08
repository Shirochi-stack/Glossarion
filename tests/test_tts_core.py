"""tts_core: text cleanup / extension rule (moved from the Audio output mode), splitting and joining, chapter narration
(resume, no text, failure), and the reader helpers (paragraph numbering, queue + prefetch, embedded audio, cache key)."""
import os
import sys
import threading
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import tts_core  # noqa: E402


class FakeClient:
    """Records the requests and writes a tiny fake MP3 (ID3 header + frame bytes)."""

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on
        self.lock = threading.Lock()
        self.model = 'tts-1'
        self.api_key = 'k'

    def text_to_speech(self, text, output_path, voice=None, audio_format=None):
        with self.lock:
            self.calls.append((text, voice, audio_format))
        if self.fail_on and self.fail_on in text:
            raise RuntimeError('provider down')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as handle:
            handle.write(b'ID3\x03\x00\x00\x00\x00\x00\x00' + text.encode('utf-8')[:8].ljust(8, b'.'))
        return output_path


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ('TTS_PROVIDER', 'TTS_MODEL', 'TTS_AUDIO_FORMAT', 'OPENAI_TTS_ENDPOINT', 'OPENAI_CUSTOM_BASE_URL',
                 'USE_CUSTOM_OPENAI_ENDPOINT', 'GOOGLE_TTS_API_KEY', 'GOOGLE_API_KEY', 'GEMINI_API_KEY'):
        monkeypatch.delenv(name, raising=False)


def test_html_to_tts_text_drops_script_style_and_nav():
    html = '<html><head><style>p{}</style></head><body><nav>menu</nav><p>One.</p><script>x()</script><p>Two.</p></body></html>'
    assert tts_core.html_to_tts_text(html) == 'One.\nTwo.'


def test_translation_pipeline_keeps_aliases_of_the_moved_helpers():
    import TransateKRtoEN as tk
    assert tk._html_to_tts_text is tts_core.html_to_tts_text
    assert tk._preferred_tts_audio_extension is tts_core.preferred_tts_audio_extension


def test_extension_rule_matches_the_route(monkeypatch):
    client = FakeClient()
    assert tts_core.preferred_tts_audio_extension({}, client) == 'mp3'
    client.model = 'gemini-2.5-flash-preview-tts'
    assert tts_core.preferred_tts_audio_extension({}, client) == 'wav'
    client.model = 'inworld-tts-2'
    assert tts_core.preferred_tts_audio_extension({}, client) == 'mp3'
    # Inworld wins over an AIza key's Gemini auto-route
    client.api_key = 'AIzaSy-test'
    assert tts_core.preferred_tts_audio_extension({}, client) == 'mp3'
    monkeypatch.setenv('TTS_PROVIDER', 'inworld')
    client.model = 'whatever'
    assert tts_core.preferred_tts_audio_extension({}, client) == 'mp3'


def test_split_keeps_short_text_whole_and_splits_on_paragraphs_then_sentences():
    assert tts_core.split_tts_text('Hello there.', 100) == ['Hello there.']
    assert tts_core.split_tts_text('', 100) == []
    text = 'A' * 30 + '\n' + 'B' * 30 + '\n' + 'C' * 30
    parts = tts_core.split_tts_text(text, 65)
    assert parts == ['A' * 30 + '\n' + 'B' * 30, 'C' * 30]
    sentences = 'First sentence here. Second sentence here! Third one? ' * 5
    parts = tts_core.split_tts_text(sentences, 60)
    assert all(tts_core.utf16_len(p) <= 60 for p in parts)
    assert ' '.join(' '.join(parts).split()) == ' '.join(sentences.split())
    assert all(p.rstrip()[-1] in '.!?' for p in parts)   # cut on sentence ends


def test_split_counts_utf16_units_and_hard_splits_a_run_without_punctuation():
    emoji = '\U0001F600' * 50          # 100 UTF-16 units, 50 characters
    parts = tts_core.split_tts_text(emoji, 40)
    assert all(tts_core.utf16_len(p) <= 40 for p in parts)
    assert ''.join(parts) == emoji
    assert tts_core.utf16_len(emoji) == 100
    long = 'x' * 4500
    parts = tts_core.split_tts_text(long, tts_core.INWORLD_CHUNK_UNITS)
    assert [len(p) for p in parts] == [1800, 1800, 900]


def test_join_mp3_drops_the_later_id3_headers():
    id3 = b'ID3\x03\x00\x00\x00\x00\x00\x05' + b'xxxxx'
    joined = tts_core.join_mp3([id3 + b'AAA', id3 + b'BBB', b'CCC'])
    assert joined == id3 + b'AAA' + b'BBB' + b'CCC'
    assert tts_core.join_mp3([]) == b''


def test_chapter_audio_writes_the_file_resumes_and_skips_empty_text(tmp_path):
    client = FakeClient()
    html = '<html><body><p>Mira walked to the gate.</p></body></html>'
    status, rel, error = tts_core.chapter_audio(client, html, str(tmp_path), 'Glossarion_ch001')
    assert (status, rel, error) == ('tts_completed', 'audio/Glossarion_ch001.mp3', '')
    assert (tmp_path / 'audio' / 'Glossarion_ch001.mp3').stat().st_size > 0
    assert len(client.calls) == 1 and client.calls[0][2] == 'mp3'
    # a second call reuses the file: no request
    assert tts_core.chapter_audio(client, html, str(tmp_path), 'Glossarion_ch001')[0] == 'tts_completed'
    assert len(client.calls) == 1
    assert tts_core.chapter_audio(client, '<html><body><nav>x</nav></body></html>', str(tmp_path), 'Glossarion_ch002')[0] == 'no_tts'
    assert not (tmp_path / 'audio' / 'Glossarion_ch002.mp3').exists()


def test_chapter_audio_chunks_a_long_chapter_and_joins_the_parts(tmp_path):
    client = FakeClient()
    paragraphs = ''.join(f'<p>{"w" * 900}{i}.</p>' for i in range(5))
    status, rel, _ = tts_core.chapter_audio(client, f'<body>{paragraphs}</body>', str(tmp_path), 'ch', chunk_chars=2000)
    assert status == 'tts_completed' and len(client.calls) == 3
    data = (tmp_path / rel).read_bytes()
    assert data.count(b'ID3') == 1                       # one header, the later parts' headers are stripped
    assert not [n for n in os.listdir(tmp_path / 'audio') if n.endswith(('.part0', '.tmp'))]


def test_chapter_audio_failure_is_a_failed_record_and_leaves_no_file(tmp_path):
    client = FakeClient(fail_on='boom')
    logs = []
    status, rel, error = tts_core.chapter_audio(client, '<body><p>boom</p></body>', str(tmp_path), 'ch', log=logs.append)
    assert status == 'failed' and rel == '' and 'provider down' in error
    assert logs and not (tmp_path / 'audio').exists() or not os.listdir(tmp_path / 'audio')
    record = tts_core.tts_record(status, rel, error)
    assert record['tts_status'] == 'failed' and record['tts_error'] == error and 'tts_file' not in record


def test_paragraph_numbers_equal_interactive_images_blocks():
    import interactive_images_core as core
    html = ('<html><body><h1>Title</h1><p>One.</p><blockquote><p>Two.</p><p>Three.</p></blockquote>'
            '<figure data-glx="img"><img src="a.png"/></figure><ul><li>Four</li></ul></body></html>')
    expected = [(b.n, b.text) for b in core.number_blocks(html)]
    got = [(p['n'], p['text']) for p in tts_core.paragraphs_from_html(html)]
    assert got == expected and [n for n, _ in got] == [1, 2, 3, 4, 5]


def test_embedded_audio_first_src_wins_and_resolver_filters():
    html = '<body><audio controls src="Interactive_Images/audio/a.mp3"></audio><audio><source src="b.ogg"/></audio></body>'
    assert tts_core.embedded_audio_for(html) == 'Interactive_Images/audio/a.mp3'
    assert tts_core.embedded_audio_for(html, lambda src: '/cache/' + os.path.basename(src)) == '/cache/a.mp3'
    assert tts_core.embedded_audio_for(html, lambda src: '' if src.endswith('mp3') else 'got-' + src) == 'got-b.ogg'
    assert tts_core.embedded_audio_for('<p>none</p>') == ''
    assert tts_core.embedded_audio_for('<audio src="data:audio/mp3;base64,AAA"></audio>') == ''


def test_clip_cache_key_is_stable_and_depends_on_every_part():
    base = tts_core.clip_cache_key('hi', 'v', 'm', 'p', 'e')
    assert base == tts_core.clip_cache_key('hi', 'v', 'm', 'p', 'e')
    for variant in (('ho', 'v', 'm', 'p', 'e'), ('hi', 'V', 'm', 'p', 'e'), ('hi', 'v', 'M', 'p', 'e'),
                    ('hi', 'v', 'm', 'P', 'e'), ('hi', 'v', 'm', 'p', 'E')):
        assert tts_core.clip_cache_key(*variant) != base


def _synth_factory(log, delay=0.0):
    def synth(text, out):
        log.append(text)
        if delay:
            time.sleep(delay)
        with open(out, 'wb') as handle:
            handle.write(text.encode('utf-8'))
    return synth


def test_queue_prefetches_the_next_paragraph_and_caches_clips(tmp_path):
    made = []
    paragraphs = [{'n': i, 'text': f'para {i}'} for i in range(1, 5)]
    queue = tts_core.TtsQueue(paragraphs, _synth_factory(made), str(tmp_path), voice='v', model='m', prefetch=1)
    first = queue.clip(0)
    assert open(first, 'rb').read() == b'para 1'
    deadline = time.time() + 5
    while 'para 2' not in made and time.time() < deadline:
        time.sleep(0.01)
    assert made == ['para 1', 'para 2']                   # N+1 was fetched in the background
    assert queue.next()['n'] == 2
    queue.clip()                                          # already prefetched: no new request for it
    queue.close()
    assert made.count('para 2') == 1
    # a second queue (new session) hits the disk cache
    again = tts_core.TtsQueue(paragraphs, _synth_factory(made), str(tmp_path), voice='v', model='m', prefetch=0)
    again.clip(0)
    again.close()
    assert made.count('para 1') == 1
    # another voice is another clip
    other = tts_core.TtsQueue(paragraphs, _synth_factory(made), str(tmp_path), voice='w', model='m', prefetch=0)
    other.clip(0)
    other.close()
    assert made.count('para 1') == 2


def test_queue_navigation_speed_and_cancel(tmp_path):
    paragraphs = [{'n': i, 'text': f't{i}'} for i in range(1, 4)]
    queue = tts_core.TtsQueue(paragraphs, _synth_factory([]), str(tmp_path), prefetch=0)
    assert queue.current['n'] == 1 and queue.prev() is None
    assert queue.next()['n'] == 2 and queue.next()['n'] == 3 and queue.next() is None
    assert queue.prev()['n'] == 2 and queue.seek(99)['n'] == 3 and queue.seek(-4)['n'] == 1
    assert queue.set_speed(9) == 3.0 and queue.set_speed(0.1) == 0.5 and queue.set_speed('1.25') == 1.25
    queue.cancel()
    with pytest.raises(Exception):
        queue.clip(1, timeout=5)
    queue.close()


def test_queue_failure_is_retried_on_the_next_request(tmp_path):
    calls = {'n': 0}

    def flaky(text, out):
        calls['n'] += 1
        if calls['n'] == 1:
            raise RuntimeError('network')
        with open(out, 'wb') as handle:
            handle.write(b'ok')

    queue = tts_core.TtsQueue([{'n': 1, 'text': 'x'}], flaky, str(tmp_path), prefetch=0)
    with pytest.raises(RuntimeError):
        queue.clip(0)
    assert open(queue.clip(0), 'rb').read() == b'ok'
    queue.close()


def test_resolve_tts_setup_reports_the_missing_provider_and_the_pool_entry():
    empty = tts_core.resolve_tts_setup({})
    assert not empty['ok'] and 'key pool' in empty['error']
    pool = tts_core.resolve_tts_setup({'use_tts_keys': True, 'tts_voice': 'alloy', 'tts_keys': [
        {'api_key': 'k', 'model': 'inworld-tts-2', 'tts_provider': 'inworld', 'tts_voice': 'community-x', 'enabled': True}]})
    assert pool['ok'] and pool['source'] == 'pool' and pool['voice'] == 'community-x' and pool['provider'] == 'inworld'
    local = tts_core.resolve_tts_setup({'openai_tts_endpoint': 'http://localhost:8000/v1/audio/speech'})
    assert local['ok'] and local['source'] == 'endpoint'
    assert not tts_core.resolve_tts_setup({'use_tts_keys': True, 'tts_keys': [{'enabled': False}]})['ok']


def test_a_cancelled_prefetch_is_not_reused_after_stop_and_start(tmp_path):
    """Review finding: cancel() cancelled queued prefetch futures; the next clip() of such an index raised
    CancelledError from ``fut.exception()``. A cancelled future is stale: the clip is requested again."""
    gate = threading.Event()
    made = []

    def slow(text, out):
        gate.wait(5)
        made.append(text)
        with open(out, 'wb') as handle:
            handle.write(text.encode('utf-8'))

    paragraphs = [{'n': i, 'text': f'p{i}'} for i in range(1, 8)]
    queue = tts_core.TtsQueue(paragraphs, slow, str(tmp_path), prefetch=3, workers=1)
    queue.prefetch(-1)                      # 0 runs (blocked), 1-2 wait in the pool
    queue.prefetch(0)                       # 1-3 queued behind it
    queue.cancel()
    queue.cancelled = False                 # what ReadAloud.start() did before the fix
    gate.set()
    assert open(queue.clip(3, timeout=5), 'rb').read() == b'p4'
    queue.close()


def test_stop_then_start_builds_a_fresh_queue_and_reads_a_prefetched_paragraph(tmp_path):
    gate = threading.Event()
    calls = []

    def slow(text, out):
        gate.wait(5)
        calls.append(text)
        with open(out, 'wb') as handle:
            handle.write(text.encode('utf-8'))

    html = '<html><body>' + ''.join(f'<p>Paragraph {i} here.</p>' for i in range(1, 7)) + '</body></html>'
    played = []

    class Player:
        def play(self, path, rate):
            played.append(os.path.basename(path))

        def pause(self):
            pass

        def resume(self):
            pass

        def stop(self):
            pass

    read = tts_core.ReadAloud(Player(), cache_dir=str(tmp_path / 'cache'), prefetch=3)
    read.configure(slow, {'ok': True, 'voice': 'v', 'model': 'm'})
    assert read.load(html) == tts_core.MODE_LIVE
    read.start()
    first_queue = read.queue
    read.stop()
    assert read.queue is None and first_queue.cancelled      # the stopped queue is closed, never reused
    gate.set()
    errors = []
    read.on_error = errors.append
    read.start(paragraph=4)
    deadline = time.time() + 5
    while not played and time.time() < deadline:
        time.sleep(0.01)
    assert played and not errors and read.queue is not first_queue
    read.close()


def _wait(predicate, seconds=5):
    deadline = time.time() + seconds
    while not predicate() and time.time() < deadline:
        time.sleep(0.01)
    return predicate()


def test_local_voice_reads_a_long_paragraph_in_sentence_clips_under_its_paragraph(tmp_path):
    texts = []

    def synth(text, out):
        texts.append(text)
        with open(out, 'wb') as handle:
            handle.write(b'x')

    long_para = ' '.join(f'Sentence number {i} is in this rather long paragraph of the chapter.' for i in range(1, 7))
    html = f'<html><body><h1>Title</h1><p>{long_para}</p></body></html>'
    lit, played = [], []

    class Player:
        def play(self, path, rate):
            played.append(path)
            threading.Timer(0.01, read.clip_finished).start()

        def pause(self):
            pass

        def resume(self):
            pass

        def stop(self):
            pass

    read = tts_core.ReadAloud(Player(), cache_dir=str(tmp_path / 'cache'), on_highlight=lit.append)
    read.configure(synth, {'ok': True, 'provider': 'halgakos_local', 'voice': 'halgakos', 'model': 'm', 'ext': 'wav'})
    ended = threading.Event()
    read.on_end = ended.set
    read.load(html)
    read.start()
    read_pieces = list(read.queue.paragraphs)
    assert ended.wait(10)
    pieces = [p['text'] for p in read_pieces]
    assert pieces[0] == 'Title' and len(pieces) > 2                     # the paragraph came in several clips
    assert sorted(texts) == sorted(pieces)                              # each clip generated once (two workers)
    assert all(len(t) <= tts_core.LOCAL_CLIP_CHARS for t in pieces)
    assert ' '.join(pieces[1:]).split() == long_para.split()            # whole sentences, nothing lost
    assert set(lit) == {1, 2}                                           # every clip lights its own paragraph
    read.close()


def test_sentence_clips_split_on_sentences_and_never_cut_one():
    paragraphs = [{'n': 1, 'text': 'One. ' * 80}]
    assert len(tts_core.sentence_clips(paragraphs)) > 1
    assert tts_core.split_tts_text('A' * 400, 150, whole_sentences=True) == ['A' * 400]   # never cut mid-sentence


def test_pause_while_a_clip_is_generated_holds_it_until_resume(tmp_path):
    gate = threading.Event()

    def slow(text, out):
        gate.wait(5)
        with open(out, 'wb') as handle:
            handle.write(b'x')

    played, states = [], []

    class Player:
        def play(self, path, rate):
            played.append(path)

        def pause(self):
            pass

        def resume(self):
            raise AssertionError('nothing was playing to resume')

        def stop(self):
            pass

    read = tts_core.ReadAloud(Player(), cache_dir=str(tmp_path / 'cache'), on_state=states.append)
    read.configure(slow, {'ok': True, 'voice': 'v', 'model': 'm'})
    read.load('<html><body><p>Only paragraph.</p></body></html>')
    read.start()
    assert read.state == tts_core.READ_LOADING
    read.toggle()                                                       # Pause while it is generated
    assert read.state == tts_core.READ_PAUSED
    gate.set()
    assert _wait(lambda: read._held not in (None, tts_core._HELD_LOADING))
    assert not played                                                   # held, not played
    read.toggle()                                                       # Play
    assert played and read.state == tts_core.READ_PLAYING
    read.close()


# ---- review fixes ------------------------------------------------------------------------------------------------

def _wav(frames=b'\x00\x01' * 50, rate=24000):
    import io
    import wave
    out = io.BytesIO()
    with wave.open(out, 'wb') as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(frames)
    return out.getvalue()


class GeminiLikeClient(FakeClient):
    """What ``_text_to_speech_gemini`` does: any path that is not .wav / .pcm is written as ``<stem>.wav`` (WAV)."""

    def text_to_speech(self, text, output_path, voice=None, audio_format=None):
        with self.lock:
            self.calls.append((text, voice, audio_format))
        if os.path.splitext(output_path)[1].lower() not in ('.wav', '.pcm'):
            output_path = os.path.splitext(output_path)[0] + '.wav'
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'wb') as handle:
            handle.write(_wav())
        return output_path


def test_chapter_audio_uses_the_path_a_gemini_key_really_wrote(tmp_path):
    """Review finding: Gemini renamed ``ch.wav.part0`` to ``ch.wav.wav`` and the chapter failed with FileNotFoundError."""
    client = GeminiLikeClient()
    html = '<body><p>Mira walked.</p></body>'
    status, rel, error = tts_core.chapter_audio(client, html, str(tmp_path), 'ch', ext='wav')
    assert (status, rel, error) == ('tts_completed', 'audio/ch.wav', '')
    # asked for mp3, got WAV: the file is named by what it is
    status, rel, error = tts_core.chapter_audio(client, html, str(tmp_path), 'ch2', ext='mp3')
    assert (status, rel, error) == ('tts_completed', 'audio/ch2.wav', '')
    assert (tmp_path / rel).read_bytes()[:4] == b'RIFF'
    assert sorted(os.listdir(tmp_path / 'audio')) == ['ch.wav', 'ch2.wav']      # no orphan parts


def test_chapter_audio_chunks_and_joins_wav_parts(tmp_path):
    client = GeminiLikeClient()
    paragraphs = ''.join(f'<p>{"w" * 900}{i}.</p>' for i in range(5))
    status, rel, _ = tts_core.chapter_audio(client, f'<body>{paragraphs}</body>', str(tmp_path), 'ch', ext='wav',
                                            chunk_chars=2000)
    assert status == 'tts_completed' and len(client.calls) == 3 and rel == 'audio/ch.wav'
    import io
    import wave
    with wave.open(io.BytesIO((tmp_path / rel).read_bytes()), 'rb') as reader:
        assert reader.getnframes() == 3 * 50
    assert os.listdir(tmp_path / 'audio') == ['ch.wav']


def test_a_long_chapter_in_a_format_that_cannot_be_joined_fails_before_any_request(tmp_path):
    client = FakeClient()
    paragraphs = ''.join(f'<p>{"w" * 900}{i}.</p>' for i in range(5))
    status, rel, error = tts_core.chapter_audio(client, f'<body>{paragraphs}</body>', str(tmp_path), 'ch', ext='flac',
                                                chunk_chars=2000)
    assert status == 'failed' and 'mp3' in error and client.calls == []
    # a short chapter is still one request in any format
    assert tts_core.chapter_audio(client, '<body><p>Hi.</p></body>', str(tmp_path), 'c2', ext='flac')[0] == 'tts_completed'


def test_queue_clip_follows_the_returned_path_and_cleans_up_a_failed_temp(tmp_path):
    client = GeminiLikeClient()
    paragraphs = [{'n': 1, 'text': 'one'}, {'n': 2, 'text': 'two'}]
    queue = tts_core.TtsQueue(paragraphs, lambda text, out: client.text_to_speech(text, out), str(tmp_path),
                              ext='mp3', prefetch=0)
    path = queue.clip(0)
    assert path.endswith('.wav') and open(path, 'rb').read(4) == b'RIFF'
    assert queue.clip(0) == path and len(client.calls) == 1            # the cache finds the .wav clip
    queue.close()

    def broken(text, out):
        with open(out, 'wb') as handle:
            handle.write(b'partial')
        raise RuntimeError('provider down')

    queue = tts_core.TtsQueue(paragraphs, broken, str(tmp_path), ext='mp3', prefetch=0)
    with pytest.raises(RuntimeError):
        queue.clip(1)
    queue.close()
    assert not [n for n in os.listdir(tmp_path) if '.tmp' in n]


def test_extension_follows_the_pool_entry_not_the_process_google_key(monkeypatch):
    """Review finding: GEMINI_API_KEY (the main key after a translation) made an OpenAI / Inworld pool write WAV."""
    monkeypatch.setenv('GEMINI_API_KEY', 'AIza-main')
    client = FakeClient()

    def pool(**entry):
        return {'use_tts_keys': True, 'tts_keys': [dict({'api_key': 'sk-x', 'enabled': True}, **entry)]}

    assert tts_core.preferred_tts_audio_extension(pool(model='gpt-4o-mini-tts'), client) == 'mp3'
    assert tts_core.preferred_tts_audio_extension(pool(tts_provider='inworld'), client) == 'mp3'
    assert tts_core.preferred_tts_audio_extension(pool(tts_provider='openai'), client) == 'mp3'
    assert tts_core.preferred_tts_audio_extension(pool(api_key='AIza-pool'), client) == 'wav'
    assert tts_core.preferred_tts_audio_extension(pool(model='gemini-2.5-flash-preview-tts'), client) == 'wav'
    # no pool: the process keys still count (the Audio output mode's rule)
    assert tts_core.preferred_tts_audio_extension({}, client) == 'wav'


def test_join_audio_parts_by_what_the_parts_are():
    id3 = b'ID3\x03\x00\x00\x00\x00\x00\x00'
    assert tts_core.join_audio_parts([id3 + b'A', id3 + b'B'])[1] == 'mp3'
    data, kind = tts_core.join_audio_parts([_wav(), _wav()])
    assert kind == 'wav' and data[:4] == b'RIFF'
    with pytest.raises(ValueError):
        tts_core.join_audio_parts([id3 + b'A', _wav()])
    with pytest.raises(ValueError):
        tts_core.join_audio_parts([_wav(rate=24000), _wav(rate=16000)])
