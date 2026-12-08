"""Text to Speech Reasoning (tts_reasoning): settings, requests (the editable prompt only), reply parsing, the
read-aloud plumbing (tts_core: the voices that take a direction, the clip cache key, the synth's instructions) and the
desktop UI (Other Settings section, the EPUB reader's toggle beside the speaker button, kept in step both ways).
No provider is ever called: the text request and the synth are fakes."""
import os
import sys
import threading
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import tts_core  # noqa: E402
import tts_reasoning as tr  # noqa: E402

PARAGRAPH_DEFAULT = ("Read this passage from a story and say how a narrator should voice it: the emotion, tone and "
                     "pace, in one short sentence. Reply with that sentence only.\n\n{text}")
CHAPTER_DEFAULT = ("Read these numbered paragraphs from a story. For each one, say how a narrator should voice it: the "
                   "emotion, tone and pace, in one short sentence. Reply with JSON only, mapping each paragraph number "
                   "to its sentence, like {\"1\": \"...\", \"2\": \"...\"}.\n\n{paragraphs}")
HTML = ("<html><body><p>First paragraph of text.</p><p>Second paragraph of text.</p>"
        "<p>Third paragraph of text.</p></body></html>")


@pytest.fixture(autouse=True)
def _fresh_cache():
    tr.clear_cache()
    yield
    tr.clear_cache()


# ---- settings ----------------------------------------------------------------------------------------------

def test_it_is_off_by_default_and_the_defaults_are_the_given_texts():
    assert tr.enabled({}) is False and tr.signature({}) == ''
    assert tr.mode({}) == 'chapter' and tr.mode({tr.MODE_KEY: 'nonsense'}) == 'chapter'
    assert tr.DEFAULT_PARAGRAPH_PROMPT == PARAGRAPH_DEFAULT
    assert tr.DEFAULT_CHAPTER_PROMPT == CHAPTER_DEFAULT
    import settings_schema as schema
    assert schema.effective_default('tts_reasoning_enabled') is False
    assert schema.effective_default('tts_reasoning_mode') == 'chapter'
    assert schema.effective_default('tts_reasoning_model') == ''
    assert schema.effective_default('tts_reasoning_paragraph_prompt') == PARAGRAPH_DEFAULT
    assert schema.effective_default('tts_reasoning_chapter_prompt') == CHAPTER_DEFAULT
    section = schema.section('other.tts_reasoning')
    assert section.title == 'Text to Speech Reasoning'
    assert set(tr.KEYS) <= {getattr(k, 'key', k) for k in section.keys}
    assert schema.choice_values('tts_reasoning_mode') == ('chapter', 'paragraph')


def test_blank_model_is_the_main_model_and_a_blank_prompt_is_the_default():
    assert tr.model_for({'model': 'gpt-5'}) == 'gpt-5'
    assert tr.model_for({'model': 'gpt-5', tr.MODEL_KEY: ' local/qwen '}) == 'local/qwen'
    assert tr.prompt_for({tr.PARAGRAPH_PROMPT_KEY: '  '}, 'paragraph') == PARAGRAPH_DEFAULT
    assert tr.prompt_for({tr.CHAPTER_PROMPT_KEY: 'Mine {paragraphs}'}, 'chapter') == 'Mine {paragraphs}'


def test_the_signature_follows_what_shapes_a_direction():
    on = {tr.ENABLED_KEY: True, 'model': 'm'}
    base = tr.signature(on)
    assert base and tr.signature(dict(on, **{tr.ENABLED_KEY: False})) == ''
    assert tr.signature(dict(on, **{tr.MODE_KEY: 'paragraph'})) != base
    assert tr.signature(dict(on, model='other')) != base
    assert tr.signature(dict(on, **{tr.CHAPTER_PROMPT_KEY: 'x {paragraphs}'})) != base
    assert tr.signature(dict(on, **{tr.ENABLED_KEY: 'true'})) == base   # a string switch still counts


# ---- requests: the prompt only, placeholders filled in -------------------------------------------------------

def test_the_requests_hold_the_editable_prompt_and_nothing_else():
    config = {tr.PARAGRAPH_PROMPT_KEY: 'Voice this: {text}', tr.CHAPTER_PROMPT_KEY: 'JSON {"1": "..."} for\n{paragraphs}'}
    assert tr.paragraph_request(config, 'Hello there.') == 'Voice this: Hello there.'
    assert tr.chapter_request(config, ['One.', 'Two.']) == 'JSON {"1": "..."} for\n1. One.\n\n2. Two.'
    assert tr.messages_for('X') == [{'role': 'user', 'content': 'X'}]   # no system prompt
    assert tr.paragraph_request({}, 'P') == PARAGRAPH_DEFAULT.replace('{text}', 'P')
    assert tr.chapter_request({}, ['A']) == CHAPTER_DEFAULT.replace('{paragraphs}', '1. A')


def test_the_client_send_path_sends_one_user_message(monkeypatch):
    sent = []

    class FakeClient:
        def __init__(self, model=None, api_key=None, output_dir=None):
            self.model = model

        def send(self, messages, temperature=None, max_tokens=None, context=None):
            sent.append((self.model, messages, context))
            return ('"Calm, slow."', 'stop')

    import unified_api_client
    monkeypatch.setattr(unified_api_client, 'UnifiedClient', FakeClient)
    reasoner = tr.Reasoner({tr.ENABLED_KEY: True, tr.MODE_KEY: 'paragraph', 'model': 'main-model',
                            tr.PARAGRAPH_PROMPT_KEY: 'Say {text}'}, log=lambda *a: None)
    assert reasoner.direction([{'n': 1, 'text': 'Rain fell.'}], 0) == 'Calm, slow.'
    assert sent == [('main-model', [{'role': 'user', 'content': 'Say Rain fell.'}], 'tts_reasoning')]


# ---- replies ------------------------------------------------------------------------------------------------

def test_a_paragraph_reply_is_cleaned_to_one_line():
    assert tr.parse_direction('```\n"Tense,\n quick."\n```') == 'Tense, quick.'
    assert tr.parse_direction('<think>hmm</think> Soft and sad.') == 'Soft and sad.'


@pytest.mark.parametrize("reply", [
    '{"1": "Calm.", "2": "Angry, fast."}',
    '```json\n{"1": "Calm.", "2": "Angry, fast."}\n```',
    'Sure! Here you go:\n{"1": "Calm.", "2": "Angry, fast."}\nHope it helps.',
    '["Calm.", "Angry, fast."]',
    '{"paragraphs": {"1": "Calm.", "2": "Angry, fast."}}',
    '1: Calm.\n2. Angry, fast.',
])
def test_a_chapter_reply_is_parsed_robustly(reply):
    assert tr.parse_chapter_directions(reply, 3) == {1: 'Calm.', 2: 'Angry, fast.'}


def test_chapter_reply_edge_cases():
    assert tr.parse_chapter_directions('{"1": {"emotion": "joy", "pace": "fast"}, "9": "x"}', 2) == \
        {1: 'emotion: joy; pace: fast'}
    assert tr.parse_chapter_directions('no json at all', 2) == {}
    assert tr.parse_chapter_directions('', 2) == {}


# ---- the reasoner ---------------------------------------------------------------------------------------------

def _items(*texts):
    return [{'n': i, 'text': t} for i, t in enumerate(texts, 1)]


def test_paragraph_mode_asks_once_per_clip_and_caches(tmp_path):
    asked = []

    def send(prompt):
        asked.append(prompt)
        return f"Direction {len(asked)}"

    config = {tr.ENABLED_KEY: True, tr.MODE_KEY: 'paragraph'}
    reasoner = tr.Reasoner(config, send=send, log=lambda *a: None)
    items = _items('One.', 'Two.')
    assert reasoner.direction(items, 0) == 'Direction 1'
    assert reasoner.direction(items, 1) == 'Direction 2'
    assert reasoner.direction(items, 0) == 'Direction 1' and len(asked) == 2
    assert asked[0] == PARAGRAPH_DEFAULT.replace('{text}', 'One.')


def test_chapter_mode_sends_one_request_for_the_chapter_and_caches_it(tmp_path):
    asked = []
    gate = threading.Event()

    def send(prompt):
        asked.append(prompt)
        gate.wait(2)
        return '```json\n{"1": "Calm.", "3": "Shouting."}\n```'

    config = {tr.ENABLED_KEY: True}
    reasoner = tr.Reasoner(config, send=send, log=lambda *a: None, cache_dir=str(tmp_path))
    # clips of one paragraph (a local voice's sentences) share its number and direction
    items = [{'n': 1, 'text': 'A.'}, {'n': 1, 'text': 'B.'}, {'n': 2, 'text': 'C.'}, {'n': 3, 'text': 'D.'}]
    results = {}
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, reasoner.direction(items, i)))
               for i in range(4)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join(5)
    assert results == {0: 'Calm.', 1: 'Calm.', 2: '', 3: 'Shouting.'}   # a number left out: no direction
    assert len(asked) == 1 and asked[0] == CHAPTER_DEFAULT.replace('{paragraphs}', '1. A. B.\n\n2. C.\n\n3. D.')
    tr.clear_cache()   # a new run: the chapter comes from the disk cache, no request
    again = tr.Reasoner(config, send=lambda p: pytest.fail('asked again'), log=lambda *a: None,
                        cache_dir=str(tmp_path))
    assert again.direction(items, 3) == 'Shouting.'


def test_a_failing_request_speaks_without_a_direction():
    def send(prompt):
        raise RuntimeError('model down')

    logs = []
    for which in ('chapter', 'paragraph'):
        reasoner = tr.Reasoner({tr.ENABLED_KEY: True, tr.MODE_KEY: which}, send=send, log=logs.append)
        assert reasoner.direction(_items('One.'), 0) == ''
    assert any('model down' in line for line in logs)


# ---- the voices that take a direction ------------------------------------------------------------------------

@pytest.mark.parametrize("entry,expected", [
    ({'tts_provider': '', 'model': 'koboldpull/Qwen3-TTS-CustomVoice'}, True),
    ({'tts_provider': 'openai', 'model': 'gpt-4o-mini-tts'}, True),
    ({'tts_provider': 'halgakos_local', 'model': 'Qwen3-TTS-Base'}, False),
    ({'tts_provider': 'inworld', 'model': 'inworld-tts-2'}, False),
    ({'tts_provider': 'gemini', 'model': 'gemini-2.5-flash-preview-tts'}, False),
    ({'tts_provider': '', 'model': 'tts-1', 'api_key': 'AIzaXYZ'}, False),
    ({'tts_provider': 'google_cloud', 'model': 'google-tts'}, False),
])
def test_which_voices_take_a_direction(monkeypatch, entry, expected):
    for name in ('TTS_PROVIDER', 'OPENAI_TTS_ENDPOINT', 'USE_CUSTOM_OPENAI_ENDPOINT', 'OPENAI_CUSTOM_BASE_URL'):
        monkeypatch.delenv(name, raising=False)
    config = {'use_tts_keys': True, 'tts_keys': [dict(entry, enabled=True)]}
    assert tts_core.voice_takes_directions(config) is expected
    reasoner = tr.reasoner_for(dict(config, **{tr.ENABLED_KEY: True}),
                               takes_directions=tts_core.voice_takes_directions(config))
    assert (reasoner is not None) is expected
    assert tr.reasoner_for(config, takes_directions=True) is None   # off: never a reasoner


# ---- the clip queue / cache key / live synth -----------------------------------------------------------------

def test_the_clip_key_is_unchanged_without_reasoning_and_differs_with_it():
    import hashlib
    old = hashlib.sha1('\x1f'.join(('t', 'v', 'm', 'p', 'e')).encode('utf-8')).hexdigest()
    assert tts_core.clip_cache_key('t', 'v', 'm', 'p', 'e') == old
    assert tts_core.clip_cache_key('t', 'v', 'm', 'p', 'e', '') == old
    assert tts_core.clip_cache_key('t', 'v', 'm', 'p', 'e', 'sig') != old


class _Director:
    def __init__(self, signature='sig1', text='Whispered.'):
        self.signature = signature
        self.text = text
        self.cache_dir = ''
        self.asked = []

    def direction(self, items, index):
        self.asked.append(index)
        return self.text


def _synth(calls, director=None):
    def synth(text, out_path, instructions=None):
        calls.append((text, instructions))
        with open(out_path, 'wb') as fh:
            fh.write(b'ID3' + text.encode('utf-8'))
    if director is not None:
        synth.director = director
    return synth


def test_the_queue_passes_the_direction_and_keeps_it_with_the_clip(tmp_path):
    calls = []
    director = _Director()
    queue = tts_core.TtsQueue(_items('One.', 'Two.'), _synth(calls, director), str(tmp_path), voice='v', prefetch=0)
    try:
        path = queue.clip(0)
        assert calls == [('One.', 'Whispered.')]
        assert Path(path).with_suffix('.direction.txt').read_text(encoding='utf-8') == 'Whispered.'
        assert director.cache_dir == str(tmp_path)
        assert os.path.basename(path).startswith(tts_core.clip_cache_key('One.', 'v', '', '', '', 'sig1'))
    finally:
        queue.close()
    # the cached clip is not reasoned again
    again = tts_core.TtsQueue(_items('One.', 'Two.'), _synth(calls, _Director()), str(tmp_path), voice='v',
                              prefetch=0)
    try:
        assert again.clip(0) == path and again.director.asked == [] and len(calls) == 1
    finally:
        again.close()
    # without reasoning: another clip, the old key, and no instructions argument at all
    plain_calls = []

    def plain(text, out_path):
        plain_calls.append(text)
        with open(out_path, 'wb') as fh:
            fh.write(b'ID3x')

    queue = tts_core.TtsQueue(_items('One.'), plain, str(tmp_path), voice='v', prefetch=0)
    try:
        other = queue.clip(0)
        assert other != path and plain_calls == ['One.']
        assert os.path.basename(other).startswith(tts_core.clip_cache_key('One.', 'v'))
    finally:
        queue.close()


def test_read_aloud_reads_with_directions_and_a_failing_director_never_stops_it(tmp_path):
    class Player:
        def __init__(self):
            self.played = []

        def play(self, path, rate):
            self.played.append(path)

        pause = resume = stop = lambda self: None

    class Broken(_Director):
        def direction(self, items, index):
            raise RuntimeError('no')

    for director, expected in ((_Director(text='Gentle.'), 'Gentle.'), (Broken(), None)):
        calls = []
        player = Player()
        read = tts_core.ReadAloud(player, cache_dir=str(tmp_path / director.__class__.__name__))
        read.configure(_synth(calls, director), {'ok': True})
        read.load(HTML)
        read.start()
        import time
        end = time.time() + 5
        while not player.played and time.time() < end:
            time.sleep(0.01)
        assert player.played and calls[0] == ('First paragraph of text.', expected)
        assert read.current_number() == 1
        read.close()


def test_make_live_synth_attaches_the_reasoner_only_for_voices_that_take_one(monkeypatch, tmp_path):
    import interactive_images_runner as runner

    sent = []

    class Client:
        model = 'koboldpull/Qwen3-TTS-VoiceDesign'
        api_key = ''

        def text_to_speech(self, text, out_path, voice=None, audio_format=None, **kw):
            sent.append(kw)
            return out_path

    monkeypatch.setattr(runner, 'configure_tts_key_pool', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_default_client_factory', lambda kind, model, config, out: Client())
    for name in ('TTS_PROVIDER', 'TTS_MODEL', 'OPENAI_TTS_ENDPOINT'):
        monkeypatch.delenv(name, raising=False)
    entry = {'enabled': True, 'tts_provider': '', 'model': 'koboldpull/Qwen3-TTS-VoiceDesign', 'api_key': ''}
    config = {'use_tts_keys': True, 'tts_keys': [entry]}
    with tts_core._LIVE_LOCK:
        tts_core._LIVE_SYNTH.clear()
    synth, info = tts_core.make_live_synth(config)
    assert getattr(synth, 'director', None) is None and not info.get('reasoning')   # off by default
    synth('Hi.', str(tmp_path / 'a.wav'))
    synth('Hi.', str(tmp_path / 'b.wav'), instructions='Warm.')
    assert sent == [{}, {'instructions': 'Warm.'}]
    on = dict(config, **{tr.ENABLED_KEY: True})
    synth_on, info_on = tts_core.make_live_synth(on)
    assert synth_on is not synth and info_on['reasoning'] is True and synth_on.director.signature == tr.signature(on)
    local = {'use_tts_keys': True, tr.ENABLED_KEY: True,
             'tts_keys': [{'enabled': True, 'tts_provider': 'halgakos_local', 'model': 'Qwen3-TTS-Base'}]}
    synth_local, info_local = tts_core.make_live_synth(local)
    assert getattr(synth_local, 'director', None) is None and info_local['reasoning'] is False
    with tts_core._LIVE_LOCK:
        tts_core._LIVE_SYNTH.clear()


def _live_client(monkeypatch, model, spoken):
    import interactive_images_runner as runner

    class Client:
        api_key = ''

        def text_to_speech(self, text, out_path, voice=None, audio_format=None, **kw):
            spoken.append((text, kw.get('instructions')))
            Path(out_path).write_bytes(b'ID3' + text.encode('utf-8'))
            return out_path

    Client.model = model
    monkeypatch.setattr(runner, 'configure_tts_key_pool', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_default_client_factory', lambda kind, m, config, out: Client())
    for name in ('TTS_PROVIDER', 'TTS_MODEL', 'OPENAI_TTS_ENDPOINT'):
        monkeypatch.delenv(name, raising=False)
    with tts_core._LIVE_LOCK:
        tts_core._LIVE_SYNTH.clear()


def test_a_voice_without_directions_logs_the_skip_once_per_chapter(monkeypatch, capsys):
    _live_client(monkeypatch, 'Qwen3-TTS-Base', [])
    local = {'use_tts_keys': True, tr.ENABLED_KEY: True,
             'tts_keys': [{'enabled': True, 'tts_provider': 'halgakos_local', 'model': 'Qwen3-TTS-Base'}]}
    for _chapter in range(2):   # the readers call make_live_synth on every chapter load
        tts_core.make_live_synth(local)
    lines = [line for line in capsys.readouterr().out.splitlines() if 'Text to Speech Reasoning: skipped' in line]
    assert lines == ['🧠 ' + tr.skipped_note('Qwen3-TTS-Base')] * 2
    assert 'Qwen3-TTS-Base takes no speaking direction (works with koboldpull/' in lines[0]
    assert tts_core.reasoning_voice_note(local) == tr.skipped_note('Qwen3-TTS-Base')
    kobold = {'use_tts_keys': True, 'tts_keys': [{'enabled': True, 'model': 'koboldpull/Qwen3-TTS-CustomVoice'}]}
    assert tts_core.reasoning_voice_note(kobold) == ''
    with tts_core._LIVE_LOCK:
        tts_core._LIVE_SYNTH.clear()


def test_toggling_reasoning_on_sends_exactly_the_users_prompt_and_off_sends_none(monkeypatch, tmp_path, capsys):
    """Read-aloud through the live synth with a voice that takes directions: on, the one request holds exactly the
    user's prompt with the paragraph filled in (and the log shows the request and the direction); off, nothing is
    asked and the voice gets no instructions."""
    spoken, asked = [], []
    _live_client(monkeypatch, 'koboldpull/Qwen3-TTS-CustomVoice', spoken)
    monkeypatch.setattr(tr.Reasoner, 'send_with_client', lambda self, prompt: asked.append(prompt) or 'Hushed.')

    class Player:
        def __init__(self):
            self.played = []

        def play(self, path, rate):
            self.played.append(path)

        pause = resume = stop = lambda self: None

    def read_first_paragraph(config, folder):
        player = Player()
        read = tts_core.ReadAloud(player, cache_dir=str(tmp_path / folder))
        read.configure(*tts_core.make_live_synth(config, str(tmp_path / folder)))
        read.load(HTML)
        read.start()
        import time
        end = time.time() + 5
        while not player.played and time.time() < end:
            time.sleep(0.01)
        read.close()
        assert player.played

    base = {'use_tts_keys': True, 'model': 'main-model', tr.MODE_KEY: 'paragraph',
            tr.PARAGRAPH_PROMPT_KEY: 'Mine, only mine: {text}',
            'tts_keys': [{'enabled': True, 'tts_provider': '', 'model': 'koboldpull/Qwen3-TTS-CustomVoice'}]}
    read_first_paragraph(dict(base, **{tr.ENABLED_KEY: True}), 'on')
    assert asked[0] == 'Mine, only mine: First paragraph of text.'
    assert spoken[0] == ('First paragraph of text.', 'Hushed.')
    out = capsys.readouterr().out
    assert 'Text to Speech Reasoning: asking main-model (per paragraph)' in out
    assert 'Text to Speech Reasoning direction: Hushed.' in out
    asked.clear()
    spoken.clear()
    read_first_paragraph(dict(base, **{tr.ENABLED_KEY: False}), 'off')
    assert asked == [] and spoken[0] == ('First paragraph of text.', None)
    with tts_core._LIVE_LOCK:
        tts_core._LIVE_SYNTH.clear()


def test_text_to_speech_passes_instructions_to_the_routes_that_take_them():
    text = (SRC / 'unified_api_client.py').read_text(encoding='utf-8')
    assert 'instructions: Optional[str] = None) -> str:' in text
    assert 'payload["instructions"] = str(instructions)' in text
    assert 'instructions=str(instructions or \'\').strip(),' in text
    import inspect
    import koboldpull
    assert 'instructions' in inspect.signature(koboldpull.speech).parameters


def test_the_new_module_is_in_every_spec():
    import ast
    for spec in sorted(SRC.glob('*.spec')):
        tree = ast.parse(spec.read_text(encoding='utf-8'))
        files, modules = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ('app_files', 'app_modules'):
                    try:
                        value = ast.literal_eval(node.value)
                    except Exception:
                        continue
                    if name == 'app_files':
                        files |= {f[0] for f in value if isinstance(f, tuple)}
                    else:
                        modules |= set(value)
        assert 'tts_reasoning.py' in files and 'tts_reasoning' in modules, spec.name


# ---- desktop UI ----------------------------------------------------------------------------------------------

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
    with tr._LISTENERS_LOCK:
        tr._LISTENERS.clear()


def _other_settings_section(config):
    import types
    from PySide6.QtWidgets import QGridLayout, QWidget
    import other_settings

    owner = types.SimpleNamespace(config=config)
    owner._create_styled_checkbox = types.MethodType(other_settings._create_styled_checkbox, owner)
    container = QWidget()
    QGridLayout(container)
    box = other_settings._create_tts_reasoning_section(owner, container)
    return owner, container, box


class _QuietPlayer:
    """Stands in for tts_playback's backend (test_tts_voice_setup needs QtMultimedia never imported before it)."""
    formats = None

    def __getattr__(self, name):
        return lambda *a, **k: None


def _reader_harness(config):
    from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout
    import reader_tts_ui as rtu

    class Dialog(rtu.ReaderTtsMixin, QDialog):
        def __init__(self):
            super().__init__()
            self._config = config
            self._chapters = [('c1', HTML)]
            self._current_row = 0
            self._reader = None
            self._tts_backend = _QuietPlayer()   # never the real player: it would import QtMultimedia for good
            layout = QVBoxLayout(self)
            self.toolbar = QHBoxLayout()
            layout.addLayout(self.toolbar)
            self._tts_install(layout)
            self._tts_add_toolbar_button(self.toolbar)

        def _make_toolbar_btn(self, text, tip, width=36):
            btn = QPushButton(text)
            btn.setToolTip(tip)
            return btn

    return Dialog()


def test_the_other_settings_section_edits_the_shared_keys(qt_cleanup, monkeypatch):
    config = {}
    owner, container, box = _other_settings_section(config)
    try:
        assert box.title() == 'Text to Speech Reasoning'
        assert not owner.tts_reasoning_enabled_checkbox.isChecked()   # off by default
        assert owner.tts_reasoning_mode_combo.currentData() == 'chapter'
        assert owner.tts_reasoning_paragraph_prompt_edit.toPlainText() == PARAGRAPH_DEFAULT
        assert owner.tts_reasoning_chapter_prompt_edit.toPlainText() == CHAPTER_DEFAULT
        owner.tts_reasoning_enabled_checkbox.setChecked(True)
        owner.tts_reasoning_mode_combo.setCurrentIndex(owner.tts_reasoning_mode_combo.findData('paragraph'))
        owner.tts_reasoning_model_combo.setEditText('my-model')
        owner.tts_reasoning_paragraph_prompt_edit.setPlainText('Mine: {text}')
        assert config == {tr.ENABLED_KEY: True, tr.MODE_KEY: 'paragraph', tr.MODEL_KEY: 'my-model',
                          tr.PARAGRAPH_PROMPT_KEY: 'Mine: {text}'}
        from PySide6.QtWidgets import QMessageBox, QPushButton
        resets = [b for b in box.findChildren(QPushButton) if 'Reset to default' in b.text()]
        assert len(resets) == 2
        asked = []
        answer = [QMessageBox.No]

        def question(parent, title, text, buttons, default):
            asked.append((title, text, default))
            return answer[0]

        monkeypatch.setattr(QMessageBox, 'question', staticmethod(question))
        resets[0].click()   # "No": the prompt stays
        assert asked == [('Reset Prompt', 'Reset the per paragraph prompt to its default?', QMessageBox.No)]
        assert config[tr.PARAGRAPH_PROMPT_KEY] == 'Mine: {text}'
        answer[0] = QMessageBox.Yes
        resets[0].click()
        assert config[tr.PARAGRAPH_PROMPT_KEY] == PARAGRAPH_DEFAULT and len(asked) == 2
        texts = ' '.join(lbl.text() for lbl in box.findChildren(__import__('PySide6.QtWidgets').QtWidgets.QLabel))
        assert 'koboldpull/' in texts and 'Inworld' in texts   # which voices use it
    finally:
        container.deleteLater()


def _settle(app, condition, seconds=2.0):
    import time
    end = time.time() + seconds
    while not condition() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    return condition()


def test_the_other_settings_section_shows_only_its_switch_while_off(qt_cleanup, monkeypatch):
    """Off: only the checkbox (mode, model, prompts with their resets and the notes are hidden, faded like
    Anti-Duplicate Parameters); on: all of it. The reader's toggle shows and hides it too."""
    app = qt_cleanup
    config = {}
    owner, container, box = _other_settings_section(config)
    content = owner.tts_reasoning_content
    try:
        assert content.isHidden()   # built off: hidden at once, no fade
        for widget in (owner.tts_reasoning_mode_combo, owner.tts_reasoning_model_combo,
                       owner.tts_reasoning_paragraph_prompt_edit, owner.tts_reasoning_chapter_prompt_edit):
            assert content.isAncestorOf(widget)
        assert not content.isAncestorOf(owner.tts_reasoning_enabled_checkbox)
        owner.tts_reasoning_enabled_checkbox.setChecked(True)
        assert not content.isHidden()
        owner.tts_reasoning_enabled_checkbox.setChecked(False)
        assert _settle(app, content.isHidden)   # hidden once the fade is over
        tr.set_enabled(config, True)   # the reader's toggle
        assert owner.tts_reasoning_enabled_checkbox.isChecked() and not content.isHidden()
    finally:
        container.deleteLater()


def test_the_settings_note_says_when_the_voice_takes_no_direction(qt_cleanup):
    local = {'use_tts_keys': True, tr.ENABLED_KEY: True,
             'tts_keys': [{'enabled': True, 'tts_provider': 'halgakos_local', 'model': 'Qwen3-TTS-Base'}]}
    owner, container, _box = _other_settings_section(local)
    try:
        label = owner.tts_reasoning_voice_note_label
        assert not label.isHidden() and tr.skipped_note('Qwen3-TTS-Base') in label.text()
    finally:
        container.deleteLater()
    owner, container, _box = _other_settings_section({})
    try:
        assert owner.tts_reasoning_voice_note_label.isHidden()
    finally:
        container.deleteLater()


def test_the_reader_toggle_and_other_settings_stay_in_step(qt_cleanup, monkeypatch):
    import epub_library
    monkeypatch.setattr(epub_library, '_persist_config_via_parent', lambda widget: None)
    config = {}
    owner, container, _box = _other_settings_section(config)
    reader = _reader_harness(config)
    try:
        btn = reader._tts_reason_btn
        assert btn.isCheckable() and not btn.isChecked()
        assert reader.toolbar.indexOf(btn) > reader.toolbar.indexOf(reader._tts_btn)   # right after the speaker
        assert 'Text to Speech Reasoning: a text model reads each passage first' in btn.toolTip()
        assert not btn.property('voiceTakesNoDirection') and btn.graphicsEffect() is None   # no voice set up
        assert not btn.icon().isNull() or btn.text() == '🧠'
        btn.click()
        assert config[tr.ENABLED_KEY] is True and owner.tts_reasoning_enabled_checkbox.isChecked()
        owner.tts_reasoning_enabled_checkbox.setChecked(False)
        assert config[tr.ENABLED_KEY] is False and not btn.isChecked()
        owner.tts_reasoning_enabled_checkbox.setChecked(True)
        assert btn.isChecked()
    finally:
        reader._tts_shutdown()
        reader.deleteLater()
        container.deleteLater()


def test_the_reader_toggle_looks_inactive_when_the_voice_takes_no_direction(qt_cleanup, monkeypatch):
    import epub_library
    monkeypatch.setattr(epub_library, '_persist_config_via_parent', lambda widget: None)
    local = {'use_tts_keys': True,
             'tts_keys': [{'enabled': True, 'tts_provider': 'halgakos_local', 'model': 'Qwen3-TTS-Base'}]}
    reader = _reader_harness(local)
    try:
        btn = reader._tts_reason_btn
        assert btn.property('voiceTakesNoDirection') is True
        assert btn.graphicsEffect() is not None and btn.graphicsEffect().opacity() < 1
        assert 'Qwen3-TTS-Base takes no speaking direction' in btn.toolTip() and btn.toolTip().startswith('<qt>')
        assert btn.isEnabled()
        btn.click()   # still a working, synced switch
        assert local[tr.ENABLED_KEY] is True and btn.isChecked()
        local['tts_keys'] = [{'enabled': True, 'model': 'koboldpull/Qwen3-TTS-CustomVoice'}]   # another voice
        reader._tts_reasoning_refresh_look()
        assert not btn.property('voiceTakesNoDirection') and btn.graphicsEffect() is None
        assert 'takes no speaking direction' not in btn.toolTip()
    finally:
        reader._tts_shutdown()
        reader.deleteLater()


def test_the_reader_toggle_while_reading_reaches_the_read_aloud_core(qt_cleanup, monkeypatch):
    """Toggled while reading live: the chapter is set up again with the new setting (a new live synth, with or
    without the reasoner) and reading goes on from the paragraph being read."""
    import epub_library
    monkeypatch.setattr(epub_library, '_persist_config_via_parent', lambda widget: None)
    config = {}
    reader = _reader_harness(config)
    events = []

    class Read:
        state, mode, synth = tts_core.READ_PLAYING, tts_core.MODE_LIVE, object()

        def current_number(self):
            return 2

        def stop(self):
            events.append('stop')

        def start(self, number=None):
            events.append(('start', number))

    reader._tts_read = Read()
    monkeypatch.setattr(type(reader), '_tts_prepare_chapter',
                        lambda self: events.append(('prepare', tr.enabled(self._config))) or tts_core.MODE_LIVE)
    try:
        reader._tts_reason_btn.click()
        assert events == ['stop', ('prepare', True), ('start', 2)]
        events.clear()
        reader._tts_reason_btn.click()
        assert events == ['stop', ('prepare', False), ('start', 2)]
    finally:
        reader.deleteLater()


def test_long_reader_tooltips_wrap_with_the_apps_helper():
    import epub_library
    import other_settings
    assert epub_library.wrapped_tooltip('Short tip') == 'Short tip'
    assert epub_library.wrapped_tooltip('<b>rich</b> ' * 20) == '<b>rich</b> ' * 20
    assert epub_library.wrapped_tooltip(tr.TOGGLE_TOOLTIP) == other_settings._wrapped_tooltip_html(tr.TOGGLE_TOOLTIP,
                                                                                                  width=360)


def test_the_reader_toggle_falls_back_to_a_glyph_without_the_icon(qt_cleanup, monkeypatch):
    import reader_tts_ui as rtu
    monkeypatch.setattr(rtu, 'reasoning_icon_path', lambda: '')
    reader = _reader_harness({tr.ENABLED_KEY: True})
    try:
        assert reader._tts_reason_btn.text() == '🧠' and reader._tts_reason_btn.isChecked()
    finally:
        reader.deleteLater()


def test_the_reasoning_icon_ships_for_both_apps():
    import reader_tts_ui as rtu
    assert rtu.reasoning_icon_path().endswith(os.path.join('ui_icons', 'tts_reasoning.png'))
    flet_copy = SRC / 'mobile' / 'app' / 'assets' / 'tts_reasoning.png'
    assert flet_copy.is_file() and flet_copy.read_bytes() == (SRC / 'ui_icons' / 'tts_reasoning.png').read_bytes()


def test_the_speaker_button_starts_reading_at_once(qt_cleanup, monkeypatch):
    from PySide6.QtCore import Qt
    reader = _reader_harness({})
    reader.setAttribute(Qt.WA_DontShowOnScreen, True)
    reader.show()
    pressed = []
    monkeypatch.setattr(type(reader), '_tts_play_pause', lambda self: pressed.append('play'))
    try:
        reader._tts_btn.click()   # opens the bar and presses Play
        assert reader._tts_bar.isVisibleTo(reader) and pressed == ['play']
        reader._tts_btn.click()   # closes it and stops
        assert not reader._tts_bar.isVisibleTo(reader) and pressed == ['play']
    finally:
        reader._tts_shutdown()
        reader.deleteLater()


def test_the_speaker_button_reads_after_the_voice_setup_is_answered(qt_cleanup, monkeypatch):
    import reader_tts_ui as rtu
    reader = _reader_harness({})
    started = []
    monkeypatch.setattr(rtu.tts_voice_setup, 'tts_setup_needed', lambda config: True)
    monkeypatch.setattr(rtu.TtsSetupDialog, 'open', lambda self: None)   # never on the screen
    monkeypatch.setattr(type(reader), '_tts_start', lambda self: started.append('start'))
    try:
        reader._tts_btn.click()
        dialog = reader._tts_setup_dialog
        assert dialog is not None and started == []   # the voice question first
        reader._tts_read.configure(_synth([]), {'ok': True})
        dialog.reject()   # "Not now": reading starts
        assert started == ['start']
        dialog.deleteLater()
    finally:
        reader._tts_shutdown()
        reader.deleteLater()


def test_reader_tooltips_take_the_reader_colours_and_stay_in_the_reader():
    import epub_library
    sheet = epub_library.reader_dialog_sheet('#fdf6e3', '#3b2f2f', '#c9b99a', '#efe4cc', '#e5d6b8', '#8b4513')
    assert 'QToolTip { background-color: #efe4cc; color: #3b2f2f; border: 1px solid #c9b99a;' in sheet
    source = (SRC / 'epub_library.py').read_text(encoding='utf-8')
    assert 'QApplication.instance().setStyleSheet' not in source.split('def reader_dialog_sheet', 1)[1][:3000]


def _on_screen():
    """A point on the primary screen for QToolTip.showText (where the tip sits does not change its style)."""
    from PySide6.QtGui import QGuiApplication
    return QGuiApplication.primaryScreen().availableGeometry().center()


@pytest.fixture
def tips(qt_cleanup):
    """Keeps Qt's tooltip windows off the screen (WA_DontShowOnScreen as they are polished) and remembers them, so a
    test never walks app.allWidgets() for them. Each is deleted before the widgets it was shown for: a tip keeps a
    raw pointer to its widget for its style."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt
    from PySide6.QtWidgets import QToolTip

    class Guard(QObject):
        def __init__(self):
            super().__init__()
            self.labels = []

        def eventFilter(self, obj, event):
            if event.type() == QEvent.Polish and obj.metaObject().className() == 'QTipLabel':
                obj.setAttribute(Qt.WA_DontShowOnScreen, True)
                self.labels.append(obj)
            return False

        def show(self, widget, text='tip'):
            """The tip window ``widget``'s tooltip gets (None on a platform without one)."""
            QToolTip.showText(_on_screen(), text, widget)
            qt_cleanup.processEvents()
            return next((w for w in reversed(self.labels) if shiboken6.isValid(w)), None)

        def drop(self):
            QToolTip.hideText()
            for label in self.labels:
                if shiboken6.isValid(label):
                    label.close()
                    label.deleteLater()
            self.labels.clear()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    # No fade or slide-in: Windows animates a tip through a helper window of its own that would outlive the
    # deleted tip and crash later.
    effects = {e: qt_cleanup.isEffectEnabled(e) for e in (Qt.UI_FadeTooltip, Qt.UI_AnimateTooltip)}
    for effect in effects:
        qt_cleanup.setEffectEnabled(effect, False)
    guard = Guard()
    qt_cleanup.installEventFilter(guard)
    yield guard
    qt_cleanup.removeEventFilter(guard)
    guard.drop()
    for effect, on in effects.items():
        qt_cleanup.setEffectEnabled(effect, on)


def _colours(tip):
    return tip.palette().color(tip.backgroundRole()).name(), tip.palette().color(tip.foregroundRole()).name()


def test_a_reader_button_tooltip_is_drawn_in_the_reader_colours(tips):
    """The real tooltip window of a reader button (kept off the screen) takes the reader sheet's colours, and a
    widget outside the reader keeps the app's tooltip."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QPushButton, QVBoxLayout, QWidget
    import epub_library

    reader = QDialog()
    reader.setObjectName('epubReaderDialog')
    reader.setAttribute(Qt.WA_DontShowOnScreen, True)
    reader.setStyleSheet(epub_library.reader_dialog_sheet('#fdf6e3', '#3b2f2f', '#c9b99a', '#efe4cc', '#e5d6b8',
                                                          '#8b4513'))
    button = QPushButton('🔊', reader)
    button.setStyleSheet('QPushButton { background: #2a2a3e; }')   # its own sheet, as the reader's buttons have
    QVBoxLayout(reader).addWidget(button)
    outside = QWidget()
    outside.setAttribute(Qt.WA_DontShowOnScreen, True)
    try:
        reader.show()
        outside.show()
        tip = tips.show(button, 'Read aloud (text-to-speech)')
        if tip is None:
            pytest.skip('no tooltip window on this platform')
        assert tip.testAttribute(Qt.WA_DontShowOnScreen)   # kept off the screen
        assert _colours(tip) == ('#efe4cc', '#3b2f2f')
        tips.drop()
        tip = tips.show(outside, 'Main window tip')
        if tip is not None:
            assert _colours(tip)[1] != '#3b2f2f'
        tips.drop()
    finally:
        tips.drop()
        reader.deleteLater()
        outside.deleteLater()

def test_a_bar_sheet_of_bare_declarations_still_gets_the_tooltip_rule():
    import epub_library
    sheet = epub_library.with_tooltip_rule('background: #1e1e1e;', '#2a2a3e', '#e0e0e0', '#4a4a5e')
    assert sheet.startswith('* { background: #1e1e1e; }QToolTip { background-color: #2a2a3e; color: #e0e0e0;')
    assert epub_library.with_tooltip_rule('QWidget#x { a: b; }', '#1', '#2', '#3').startswith('QWidget#x { a: b; }')


def test_the_real_reader_toolbar_tooltips_match_the_bar(tips, monkeypatch, tmp_path):
    """The real reader's top bar buttons: the tooltip takes the bar's colours (the dark bar, or the interactive
    style's), readable on every reader theme (on Light the page colours under the dark bar's sheet were dark on
    dark). One reader, switched between Light, Dark and an interactive style."""
    import zipfile
    from PySide6.QtCore import Qt
    import epub_library

    epub = tmp_path / 'book.epub'
    with zipfile.ZipFile(epub, 'w') as zf:
        zf.writestr('mimetype', 'application/epub+zip')
    monkeypatch.setattr(epub_library, '_HAS_WEBENGINE', False)
    monkeypatch.setattr(epub_library, '_persist_config_via_parent', lambda widget: None)
    monkeypatch.setattr(epub_library.EpubReaderDialog, '_start_loading', lambda self, preserve_shell=False: None)
    monkeypatch.setattr(epub_library.EpubReaderDialog, '_render_current', lambda self, *a, **k: None)
    dialog = epub_library.EpubReaderDialog(str(epub), config={'epub_reader_theme': 1})   # Light
    dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
    dark_bar = tuple(epub_library.READER_CHROME_TOOLTIP[:2])

    def tip_colours(button):
        tip = tips.show(button, button.toolTip() or 'tip')
        if tip is None:
            pytest.skip('no tooltip window on this platform')
        assert tip.testAttribute(Qt.WA_DontShowOnScreen)   # kept off the screen
        colours = _colours(tip)
        tips.drop()
        return colours

    try:
        dialog.show()
        tips.drop()
        # the long tooltip wraps (one shared pass over the reader), a short one stays plain
        assert dialog._tts_reason_btn.toolTip().startswith('<qt>')
        assert 'a text model reads each passage first' in dialog._tts_reason_btn.toolTip()
        assert not dialog._tts_btn.toolTip().startswith('<qt>')
        buttons = (dialog._tts_reason_btn, dialog._tts_btn, dialog._settings_btn)
        for button in buttons:
            assert tip_colours(button) == dark_bar
        dialog._theme_index = 0   # Dark
        dialog._apply_reader_style()
        assert tip_colours(dialog._tts_reason_btn) == dark_bar
        dialog._style_preset = 'Classic Book'
        dialog._apply_reader_style()
        palette = dialog._chrome_palette()
        assert palette
        for button in buttons:
            assert tip_colours(button) == (palette['code_bg'].lower(), palette['fg'].lower())
    finally:
        tips.drop()
        dialog._tts_shutdown()
        dialog.close()
        dialog.deleteLater()