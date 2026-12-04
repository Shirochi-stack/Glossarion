"""Inworld TTS and the flexible (any voice model) Audio / TTS pool, with every HTTP call mocked: the request shape,
chunking and joining, routing by model prefix / provider, keyless local OpenAI-compatible servers, and the pool
entry's own provider / voice."""
import base64
import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import unified_api_client  # noqa: E402
from unified_api_client import UnifiedClient, UnifiedClientError  # noqa: E402

VOICE = 'community-5fwhmdpiq45g'
KEY = 'QUJDOkRFRg=='   # a Base64 "id:secret" like the Inworld portal's
ID3 = b'ID3\x03\x00\x00\x00\x00\x00\x00'


class Resp:
    def __init__(self, status=200, json_body=None, body=b'', content_type='application/json', text=''):
        self.status_code = status
        self._json = json_body
        self.content = body or (b'{}' if json_body is not None else b'')
        self.headers = {'content-type': content_type}
        self.text = text

    def json(self):
        if self._json is None:
            raise ValueError('no json')
        return self._json


@pytest.fixture
def http(monkeypatch, tmp_path):
    """Patches the one TTS HTTP call; ``http.calls`` = (url, payload, headers); ``http.respond`` builds the answer."""
    for name in ('TTS_PROVIDER', 'TTS_MODEL', 'TTS_VOICE', 'TTS_AUDIO_FORMAT', 'OPENAI_TTS_ENDPOINT', 'OPENAI_CUSTOM_BASE_URL',
                 'USE_CUSTOM_OPENAI_ENDPOINT', 'GOOGLE_TTS_API_KEY', 'GOOGLE_API_KEY', 'GEMINI_API_KEY', 'USE_TTS_KEYS',
                 'TTS_API_KEYS', 'INWORLD_TTS_ENDPOINT'):
        monkeypatch.delenv(name, raising=False)
    state = type('Http', (), {})()
    state.calls = []
    state.tmp = tmp_path

    def inworld_ok(payload):
        audio = ID3 + payload['text'].encode('utf-8')[:6].ljust(6, b'.')
        return Resp(json_body={'audioContent': base64.b64encode(audio).decode(), 'usage': {'processedCharactersCount': len(payload['text'])}})

    state.respond = inworld_ok

    def post(self, url, payload, headers, timeout):
        state.calls.append((url, payload, dict(headers)))
        return state.respond(payload)

    monkeypatch.setattr(UnifiedClient, '_tts_post_json', post)
    yield state
    UnifiedClient.clear_in_memory_tts_keys()


def _client(model='inworld-tts-2', api_key=KEY, tmp=None):
    return UnifiedClient(model=model, api_key=api_key, output_dir=str(tmp or '.'))


def test_inworld_request_shape_and_base64_decode(http):
    client = _client(tmp=http.tmp)
    out = http.tmp / 'a.mp3'
    assert client.text_to_speech('Hello world.', str(out), voice=VOICE) == str(out)
    (url, payload, headers), = http.calls
    assert url == 'https://api.inworld.ai/tts/v1/voice'
    assert headers['Authorization'] == f'Basic {KEY}'            # the key as given, not re-encoded
    assert payload == {'text': 'Hello world.', 'voiceId': VOICE, 'modelId': 'inworld-tts-2',
                       'audioConfig': {'audioEncoding': 'MP3', 'sampleRateHertz': 24000}}
    assert out.read_bytes() == ID3 + b'Hello '


def test_inworld_flash_model_and_tts_voice_env(http, monkeypatch):
    monkeypatch.setenv('TTS_VOICE', VOICE)
    _client('inworld-tts-2-flash', tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'))
    assert http.calls[0][1]['modelId'] == 'inworld-tts-2-flash' and http.calls[0][1]['voiceId'] == VOICE


def test_inworld_long_text_is_split_under_the_limit_and_the_mp3s_joined(http):
    text = ' '.join(f'Sentence number {i} is here.' for i in range(300))        # ~9,000 characters
    out = http.tmp / 'long.mp3'
    _client(tmp=http.tmp).text_to_speech(text, str(out), voice=VOICE)
    assert len(http.calls) >= 5
    for _url, payload, _headers in http.calls:
        assert len(payload['text'].encode('utf-16-le')) // 2 <= 1800
    sent = ' '.join(p['text'] for _u, p, _h in http.calls)
    assert ' '.join(sent.split()) == ' '.join(text.split())
    data = out.read_bytes()
    assert data.count(b'ID3') == 1 and data.startswith(ID3)


def test_inworld_needs_a_key_and_a_voice_and_reports_api_errors(http):
    with pytest.raises(UnifiedClientError, match='voice id'):
        _client(tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'))
    with pytest.raises(UnifiedClientError, match='API key'):
        _client(api_key='dummy-key-for-dedicated-endpoint', tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)
    assert http.calls == []
    http.respond = lambda payload: Resp(401, {'message': 'Invalid credentials'}, text='bad')
    with pytest.raises(UnifiedClientError, match='401.*Invalid credentials'):
        _client(tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)
    http.respond = lambda payload: Resp(json_body={'result': {'audioContent': ''}})
    with pytest.raises(UnifiedClientError, match='no audioContent'):
        _client(tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)


def test_inworld_accepts_the_stream_result_wrapper(http):
    audio = ID3 + b'WRAP'
    http.respond = lambda payload: Resp(json_body={'result': {'audioContent': base64.b64encode(audio).decode()}})
    _client(tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)
    assert (http.tmp / 'a.mp3').read_bytes() == audio


def test_inworld_model_prefix_wins_over_an_aiza_key_auto_route(http, monkeypatch):
    # an AIza main key would auto-route to Gemini; the inworld- model id decides first
    monkeypatch.setenv('GEMINI_API_KEY', 'AIza-test')
    monkeypatch.setattr(UnifiedClient, '_text_to_speech_gemini', lambda *a, **k: pytest.fail('routed to Gemini'))
    client = _client('inworld-tts-2', api_key='AIzaSy-main', tmp=http.tmp)
    client.api_key = KEY
    client.text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)
    assert http.calls[0][0].startswith('https://api.inworld.ai/')


def test_provider_setting_routes_to_inworld_and_openai_provider_beats_the_gemini_auto_route(http, monkeypatch):
    monkeypatch.setenv('TTS_PROVIDER', 'inworld')
    monkeypatch.setenv('TTS_MODEL', 'inworld-tts-2-flash')
    _client('gpt-test', tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)
    assert http.calls[-1][0].startswith('https://api.inworld.ai/') and http.calls[-1][1]['modelId'] == 'inworld-tts-2-flash'
    # explicit OpenAI-compatible provider with an AIza key: not Gemini
    monkeypatch.setenv('TTS_PROVIDER', 'openai')
    monkeypatch.delenv('TTS_MODEL')
    monkeypatch.setenv('OPENAI_TTS_ENDPOINT', 'http://localhost:8000/v1/audio/speech')
    monkeypatch.setattr(UnifiedClient, '_text_to_speech_gemini', lambda *a, **k: pytest.fail('routed to Gemini'))
    http.respond = lambda payload: Resp(body=b'RIFFxxxx', content_type='audio/wav')
    _client('gpt-test', api_key='AIzaSy-main', tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'b.wav'), voice='v')
    assert http.calls[-1][0] == 'http://localhost:8000/v1/audio/speech'


def _pool(monkeypatch, entries):
    monkeypatch.setenv('USE_TTS_KEYS', '1')
    assert UnifiedClient.set_in_memory_tts_keys(entries)


def test_keyless_local_openai_compatible_entry_sends_no_authorization_header(http, monkeypatch):
    http.respond = lambda payload: Resp(body=b'ID3-local-audio', content_type='audio/mpeg')
    _pool(monkeypatch, [{'api_key': '', 'model': 'kokoro', 'enabled': True, 'use_individual_endpoint': True,
                         'azure_endpoint': 'http://localhost:8000/v1', 'tts_voice': 'af_heart'}])
    client = _client('gpt-test', api_key='sk-main', tmp=http.tmp)
    out = http.tmp / 'local.mp3'
    client.text_to_speech('Hello local.', str(out), voice='ignored-global-voice')
    (url, payload, headers), = http.calls
    assert url == 'http://localhost:8000/v1/audio/speech'
    assert 'Authorization' not in headers                       # not even the dummy key
    assert payload['model'] == 'kokoro' and payload['voice'] == 'af_heart' and payload['input'] == 'Hello local.'
    assert out.read_bytes() == b'ID3-local-audio'


def test_a_keyed_entry_still_sends_its_bearer_key(http, monkeypatch):
    http.respond = lambda payload: Resp(body=b'AUDIO', content_type='audio/mpeg')
    _pool(monkeypatch, [{'api_key': 'sk-tts-key', 'model': 'gpt-4o-mini-tts', 'enabled': True,
                         'use_individual_endpoint': True, 'azure_endpoint': 'https://tts.example.test/v1'}])
    _client('gpt-test', tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice='alloy')
    (url, payload, headers), = http.calls
    assert url == 'https://tts.example.test/v1/audio/speech' and headers['Authorization'] == 'Bearer sk-tts-key'
    assert payload['voice'] == 'alloy'


def test_pool_entry_provider_and_voice_override_the_global_settings(http, monkeypatch):
    # model is an OpenAI one, but the entry says Inworld: the entry's provider and voice decide
    _pool(monkeypatch, [{'api_key': KEY, 'model': 'my-voice-model', 'enabled': True, 'tts_provider': 'inworld',
                         'tts_voice': VOICE}])
    monkeypatch.setenv('TTS_VOICE', 'global-voice')
    _client('gpt-test', tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice='call-voice')
    (url, payload, headers), = http.calls
    assert url.startswith('https://api.inworld.ai/') and payload['voiceId'] == VOICE
    assert payload['modelId'] == 'inworld-tts-2'                # an inworld provider with a foreign model id: the default
    assert headers['Authorization'] == f'Basic {KEY}'


def test_pool_entry_fields_round_trip_and_are_written_only_when_set():
    from multi_api_key_manager import APIKeyEntry
    import key_pool_service as kps

    entry = APIKeyEntry.from_dict({'api_key': KEY, 'model': 'inworld-tts-2', 'tts_provider': 'inworld', 'tts_voice': VOICE})
    data = entry.to_dict()
    assert data['tts_provider'] == 'inworld' and data['tts_voice'] == VOICE
    plain = APIKeyEntry.from_dict({'api_key': 'k', 'model': 'gpt-4'}).to_dict()
    assert 'tts_provider' not in plain and 'tts_voice' not in plain          # other pools' configs are unchanged
    made = kps.new_key_entry('k', 'inworld-tts-2', tts_provider='inworld', tts_voice=VOICE)
    assert made['tts_provider'] == 'inworld' and made['tts_voice'] == VOICE
    assert 'tts_provider' not in kps.new_key_entry('k', 'gpt-4')
    assert kps.tts_provider_from_label('Inworld') == 'inworld'
    assert kps.tts_provider_from_label('Auto (from model / key)') == ''
    assert kps.tts_provider_from_label('OpenAI-compatible / local') == 'openai'


def test_inworld_long_text_in_a_format_that_cannot_be_joined_is_a_clear_error_before_any_request(http):
    """Review finding: WAV / FLAC / OGG parts each carry a header, so joining them corrupts the file."""
    text = ' '.join(f'Sentence number {i} is here.' for i in range(300))
    for fmt in ('wav', 'flac', 'ogg'):
        out = http.tmp / f'long.{fmt}'
        with pytest.raises(Exception) as excinfo:
            _client(tmp=http.tmp).text_to_speech(text, str(out), voice=VOICE, audio_format=fmt)
        assert 'mp3' in str(excinfo.value).lower()
        assert not out.exists()
    assert http.calls == []
    # a short text still works in every format (one request, no join)
    out = http.tmp / 'short.wav'
    _client(tmp=http.tmp).text_to_speech('Hello.', str(out), voice=VOICE, audio_format='wav')
    assert http.calls[0][1]['audioConfig']['audioEncoding'] == 'LINEAR16' and out.exists()


# ---- review fixes ------------------------------------------------------------------------------------------------

def test_the_main_translation_key_is_never_sent_to_inworld(http, monkeypatch):
    """Review finding: with no TTS pool and TTS_MODEL=inworld-tts-2 the OpenAI / Gemini main key went to Inworld."""
    monkeypatch.setenv('TTS_MODEL', 'inworld-tts-2')
    for main_key in ('sk-proj-main-openai-key', 'AIzaSy-main-gemini-key'):
        with pytest.raises(UnifiedClientError, match='Audio / TTS key pool'):
            _client('gpt-test', api_key=main_key, tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)
    assert http.calls == []
    # an Inworld portal key (Base64 id:secret) still works without a pool, and a pool key always does
    _client('gpt-test', api_key=KEY, tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'b.mp3'), voice=VOICE)
    _pool(monkeypatch, [{'api_key': 'opaque-pool-key', 'model': 'inworld-tts-2', 'enabled': True, 'tts_voice': VOICE}])
    _client('gpt-test', api_key='sk-proj-main', tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'c.mp3'))
    assert len(http.calls) == 2 and http.calls[-1][2]['Authorization'] == 'Basic opaque-pool-key'


def test_inworld_sends_one_request_even_with_zero_retries(http, monkeypatch):
    monkeypatch.setattr(UnifiedClient, '_get_max_retries', lambda self: 0)
    _client(tmp=http.tmp).text_to_speech('Hi.', str(http.tmp / 'a.mp3'), voice=VOICE)
    assert len(http.calls) == 1


def test_the_same_tts_key_with_another_voice_is_not_a_duplicate():
    import key_pool_service as kps

    keys = [{'api_key': KEY, 'model': 'inworld-tts-2', 'tts_provider': 'inworld', 'tts_voice': 'voice-a'}]
    assert kps.find_duplicate_key(keys, dict(keys[0], tts_voice='voice-b')) is None
    assert kps.find_duplicate_key(keys, dict(keys[0])) == 0
    assert kps.find_duplicate_key([{'api_key': 'k', 'model': 'm'}], {'api_key': 'k', 'model': 'm'}) == 0


def test_desktop_edits_an_existing_tts_entrys_provider_and_voice():
    """Review finding: desktop could set provider / voice only when adding a key (the Flet key editor edits them)."""
    from types import SimpleNamespace
    from multi_api_key_manager import MultiAPIKeyDialog

    keys = [{'api_key': KEY, 'model': 'inworld-tts-2', 'tts_provider': 'openai', 'tts_voice': 'old'}]
    saved, status = [], []
    owner = SimpleNamespace(
        _dedicated_keys=lambda pool: keys, _dedicated_set_keys=lambda pool, value: saved.append([dict(k) for k in value]),
        _dedicated_load_keys=lambda pool: None, _dedicated_status=lambda pool, text: status.append(text))
    answers = iter([('Inworld', True), ('community-new', True)])
    asked = []

    def ask(kind, title, label, data, index=0):
        asked.append((kind, data, index))
        return next(answers)

    assert MultiAPIKeyDialog._dedicated_edit_tts_voice(owner, 'tts', 0, ask=ask)
    assert asked[0][2] == 2 and asked[1][1] == 'old'                       # the current provider and voice shown
    assert saved[-1][0]['tts_provider'] == 'inworld' and saved[-1][0]['tts_voice'] == 'community-new'
    answers = iter([('Auto (from model / key)', True), ('', True)])
    assert MultiAPIKeyDialog._dedicated_edit_tts_voice(owner, 'tts', 0, ask=ask)
    assert 'tts_provider' not in saved[-1][0] and 'tts_voice' not in saved[-1][0]   # written only when set
