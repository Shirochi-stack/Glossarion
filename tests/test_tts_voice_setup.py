"""Read-aloud quick setup and lite playback: the "choose a voice" popup (the Halgakos voice on Inworld, the local
Halgakos voice on PyTorch builds, the TTS key pool), the pool entries it adds, the local engine's dispatch route and
the playback backend chain for readers without WebEngine / QtMultimedia. Every network / model call is a fake."""
import ast
import base64
import os
import sys
import wave
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import tts_core  # noqa: E402
import tts_playback  # noqa: E402
import tts_voice_setup as setup  # noqa: E402

KEY = base64.b64encode(b"id:secret").decode()
HTML = ("<html><body><h1>Chapter One</h1><p>First paragraph of text.</p><p>Second paragraph of text.</p>"
        "</body></html>")


# ---- when the popup shows, and the entries ----------------------------------------------------------------------

def test_setup_is_needed_only_without_any_tts_model():
    assert setup.tts_setup_needed({})
    assert setup.tts_setup_needed({'api_key': 'sk-main'})             # the main key is not a voice
    assert setup.tts_setup_needed({'use_tts_keys': False, 'tts_keys': [{'model': 'x', 'enabled': True}]})
    assert setup.tts_setup_needed({'use_tts_keys': True, 'tts_keys': [{'model': 'x', 'enabled': False}]})
    assert not setup.tts_setup_needed({'use_tts_keys': True, 'tts_keys': [{'model': 'x', 'enabled': True}]})
    assert not setup.tts_setup_needed({'tts_model': 'gpt-4o-mini-tts'})
    assert not setup.tts_setup_needed({'openai_tts_endpoint': 'http://localhost:8000/v1/audio/speech'})


def test_the_inworld_entry_uses_the_shared_halgakos_voice_and_never_the_private_one():
    entry = setup.inworld_entry(f"  {KEY} ")
    assert entry['api_key'] == KEY and entry['model'] == 'inworld-tts-2' and entry['enabled'] is True
    assert entry['tts_provider'] == 'inworld' and entry['tts_voice'] == 'community-5fwhmdpiq45g'
    text = (SRC / 'tts_voice_setup.py').read_text(encoding='utf-8')
    assert 'Halgakos 19' not in text and 'https://platform.inworld.ai' in text
    assert setup.inworld_key_error('') and setup.inworld_key_error('sk-not-inworld')
    assert setup.inworld_key_error(KEY) == '' and setup.inworld_key_error('Basic ' + KEY) == ''


def test_adding_an_entry_enables_the_pool_puts_it_first_and_does_not_duplicate():
    other = {'api_key': 'sk', 'model': 'gpt-4o-mini-tts', 'enabled': True}
    config = {'use_tts_keys': False, 'tts_keys': [other]}
    keys, index = setup.add_tts_pool_entry(config, setup.inworld_entry(KEY))
    assert index == 0 and config['use_tts_keys'] is True and config['tts_keys'] is keys
    assert keys[0]['tts_voice'] == setup.INWORLD_VOICE_ID and keys[1] == other
    keys[0]['enabled'] = False
    keys, _ = setup.add_tts_pool_entry(config, setup.inworld_entry(KEY))
    assert len(keys) == 2 and keys[0]['enabled'] is True
    local = setup.local_voice_entry('Qwen/Qwen3-TTS-12Hz-0.6B-Base')
    keys, _ = setup.add_tts_pool_entry(config, local)
    assert keys[0]['model'] == 'Qwen/Qwen3-TTS-12Hz-0.6B-Base' and keys[0]['api_key'] == ''
    assert keys[0]['tts_provider'] == 'halgakos_local' and keys[0]['tts_voice'] == 'halgakos'
    assert not setup.tts_setup_needed(config)


# ---- the local voice gate ---------------------------------------------------------------------------------------

@pytest.fixture
def gate(monkeypatch, tmp_path):
    """find_spec answers from ``present``; the asset roots point at a temp folder with (or without) the clip."""
    present = {'torch', 'faster_qwen3_tts', 'packaging'}
    monkeypatch.setattr(setup, '_has_module', lambda name: name in present)
    monkeypatch.setattr(setup, '_is_phone', lambda: False)
    monkeypatch.delenv(setup.LOCAL_DISABLE_ENV, raising=False)
    monkeypatch.setenv('BUBBLE_CACHE_DIR', str(tmp_path / 'models'))
    root = tmp_path / 'app'
    (root / 'local_voice').mkdir(parents=True)
    (root / 'local_voice' / 'halgakos.wav').write_bytes(b'RIFF')
    monkeypatch.setattr(setup, '_asset_roots', lambda: [str(root)])
    return present, root


def test_the_local_voice_is_offered_with_torch_and_the_bundled_clip(gate):
    status = setup.local_voice_status()
    assert status['offered'] and status['ready'] and status['engine'] == 'faster_qwen3_tts'


def test_the_local_voice_falls_back_to_qwen_tts_and_explains_a_missing_engine(gate):
    present, _root = gate
    present.discard('faster_qwen3_tts')
    present.add('qwen_tts')
    assert setup.local_voice_status()['engine'] == 'qwen_tts'
    present.discard('qwen_tts')
    status = setup.local_voice_status()
    assert status['offered'] and not status['ready'] and status['installable']
    assert 'downloads the speech engine' in status['reason']
    present.discard('packaging')
    status = setup.local_voice_status()
    assert status['offered'] and not status['installable'] and 'packaging' in status['reason']


def test_the_local_voice_is_never_offered_without_torch_on_phones_or_lite_builds(gate, monkeypatch):
    present, root = gate
    present.discard('torch')
    assert not setup.local_voice_status()['offered']                    # lite builds: no torch
    present.add('torch')
    (root / 'local_voice' / 'halgakos.wav').unlink()
    assert not setup.local_voice_status()['offered']                    # a build without the clip (Heavy, lite)
    (root / 'local_voice' / 'halgakos.wav').write_bytes(b'RIFF')
    monkeypatch.setattr(setup, '_is_phone', lambda: True)
    assert not setup.local_voice_status()['offered']                    # phones
    monkeypatch.setattr(setup, '_is_phone', lambda: False)
    monkeypatch.setenv(setup.LOCAL_DISABLE_ENV, '0')
    assert not setup.local_voice_status()['offered']


def test_flet_on_a_computer_is_not_a_phone(monkeypatch):
    """Every Flet run sets GLOSSARION_MOBILE (Flet Mini on Windows too): the phone check is runtime_packages'."""
    monkeypatch.setenv('GLOSSARION_MOBILE', '1')
    monkeypatch.setenv('GLOSSARION_PLATFORM', 'windows')
    monkeypatch.delenv('FLET_PLATFORM', raising=False)
    assert not setup._is_phone()
    monkeypatch.setenv('GLOSSARION_PLATFORM', 'android')
    assert setup._is_phone()
    monkeypatch.delenv('GLOSSARION_PLATFORM')
    monkeypatch.setenv('FLET_PLATFORM', 'ios')
    assert setup._is_phone()


def test_why_the_local_voice_is_not_offered_is_said_in_plain_words(gate, monkeypatch):
    present, root = gate
    (root / 'local_voice' / 'halgakos.wav').unlink()   # Flet Mini ships neither the clip nor the engine
    status = setup.local_voice_status()
    assert not status['offered'] and status['reason'] == setup.LOCAL_REASON_NOT_IN_BUILD
    assert status['reason'].startswith('This app does not include the Halgakos voice clip')
    (root / 'local_voice' / 'halgakos.wav').write_bytes(b'RIFF')
    present.discard('torch')
    assert setup.local_voice_status()['reason'] == setup.LOCAL_REASON_NO_TORCH
    monkeypatch.setattr(setup, '_is_phone', lambda: True)
    assert setup.local_voice_status()['reason'] == setup.LOCAL_REASON_PHONE
    import runtime_packages as rp
    monkeypatch.setattr(setup, '_is_phone', lambda: False)
    monkeypatch.setattr(rp, 'on_phone', lambda: False)
    present.add('torch')
    (root / 'local_voice' / 'halgakos.wav').unlink()
    row = rp._local_voice_status(rp.PackageStatus('local_voice', 'Local voice engine', '', 'optional', 'missing'))
    assert row.state == rp.STATE_UNAVAILABLE and row.reason == setup.LOCAL_REASON_NOT_IN_BUILD
    (root / 'local_voice' / 'halgakos.wav').write_bytes(b'RIFF')
    present.discard('torch')
    row = rp._local_voice_status(rp.PackageStatus('local_voice', 'Local voice engine', '', 'optional', 'missing'))
    assert row.state == rp.STATE_MISSING and row.installable and not row.reason   # comes with PyTorch


# ---- the external speech-engine folder ---------------------------------------------------------------------

def test_the_engine_folder_sits_beside_the_manga_models(monkeypatch, tmp_path):
    monkeypatch.setenv('BUBBLE_CACHE_DIR', str(tmp_path / 'models'))
    folder = setup.engine_dir()
    assert folder.startswith(str(tmp_path / 'models' / 'voice_engine'))
    assert f"cp{sys.version_info[0]}{sys.version_info[1]}" in os.path.basename(folder)


def test_the_wheel_for_this_interpreter_wins_and_an_sdist_is_the_fallback():
    from packaging.tags import sys_tags
    best = next(iter(sys_tags()))
    files = [("pkg-1.0-cp27-cp27m-win32.whl", "u1", ""),
             (f"pkg-1.0-{best.interpreter}-{best.abi}-{best.platform}.whl", "u2", ""),
             ("pkg-1.0-py3-none-any.whl", "u3", ""),
             ("pkg-1.0.tar.gz", "u4", "")]
    assert setup._pick_wheel(files)[1] == "u2"
    assert setup._pick_wheel(files[2:])[1] == "u3"
    assert setup._pick_wheel([files[0], files[3]])[1] == "u4"
    assert setup._pick_wheel([files[0]]) is None


def test_only_modules_the_app_lacks_are_fetched_and_torchaudio_follows_torch(monkeypatch):
    present = {'numpy', 'scipy', 'librosa'}
    monkeypatch.setattr(setup, '_has_module', lambda name: name in present)
    monkeypatch.setattr(setup, '_torch_version', lambda: '2.11.0+cpu')
    wanted = {name: version for name, version, _module in setup._engine_wheels()}
    assert 'scipy' not in wanted and 'librosa' not in wanted and wanted['qwen-tts'] == '0.1.1'
    assert wanted['torchaudio'] == '2.11.0'


def test_the_engine_installs_into_its_folder_without_pip(monkeypatch, tmp_path):
    import io
    import tarfile
    import zipfile
    monkeypatch.setenv('BUBBLE_CACHE_DIR', str(tmp_path / 'models'))
    monkeypatch.setattr(setup, '_torch_version', lambda: '2.11.0')
    monkeypatch.setattr(setup, 'LOCAL_ENGINE_WHEELS', (('fake-engine', '1.0', 'fake_engine_mod'),
                                                         ('fakesdist', '2.0', 'fakesdist_mod')))
    sources = tmp_path / 'pypi'
    sources.mkdir()
    with zipfile.ZipFile(sources / 'fake_engine-1.0-py3-none-any.whl', 'w') as wheel:
        wheel.writestr('fake_engine_mod/__init__.py', 'VALUE = 1\n')
    with tarfile.open(sources / 'fakesdist-2.0.tar.gz', 'w:gz') as sdist:
        data = b'VALUE = 2\n'
        info = tarfile.TarInfo('fakesdist-2.0/fakesdist_mod/__init__.py')
        info.size = len(data)
        sdist.addfile(info, io.BytesIO(data))
        info = tarfile.TarInfo('fakesdist-2.0/setup.py')
        info.size = 0
        sdist.addfile(info, io.BytesIO(b''))
    files = {'fake-engine': [('fake_engine-1.0-py3-none-any.whl', 'fake-engine', '')],
             'fakesdist': [('fakesdist-2.0.tar.gz', 'fakesdist', '')],
             'torchaudio': [('torchaudio-2.11.0-py3-none-any.whl', 'torchaudio', '')]}
    monkeypatch.setattr(setup, '_pypi_files', lambda name, version: files[name])
    real_has = setup._has_module
    monkeypatch.setattr(setup, '_has_module',
                        lambda name: True if name in ('torchaudio', 'packaging', 'qwen_tts') else real_has(name))
    picked = {'fake-engine': sources / 'fake_engine-1.0-py3-none-any.whl',
              'fakesdist': sources / 'fakesdist-2.0.tar.gz'}

    def download(url, target, sha, on_bytes):
        data = picked[url].read_bytes()
        Path(target).write_bytes(data)
        on_bytes(len(data))

    monkeypatch.setattr(setup, '_download', download)

    class NoSize:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(setup, '_http_get', lambda url, **kw: NoSize())
    seen = []
    setup.install_local_engine(lambda done, total: seen.append((done, total)))
    folder = Path(setup.engine_dir())
    assert (folder / 'fake_engine_mod' / '__init__.py').read_text() == 'VALUE = 1\n'
    assert (folder / 'fakesdist_mod' / '__init__.py').read_text() == 'VALUE = 2\n'
    assert not (folder / 'setup.py').exists()       # an sdist adds only its package
    assert str(folder) in sys.path and seen and all(total < 0 for _done, total in seen)
    sys.path.remove(str(folder))


def test_the_source_tree_ships_the_reference_clip():
    assets = setup.local_voice_assets()
    assert assets and assets[0].endswith(os.path.join('local_voice', 'halgakos.wav')) and os.path.getsize(assets[0])
    assert assets[1] and Path(assets[1]).read_text(encoding='utf-8').strip()


# ---- the local engine and its dispatch route --------------------------------------------------------------------

class FakeVoice:
    made = []

    def __init__(self, model_id, reference):
        FakeVoice.made.append((model_id, reference))

    def speak(self, text):
        import numpy as np
        return np.zeros(2400, dtype=np.float32) + 0.1, 24000


def test_the_local_engine_writes_a_wav_with_the_bundled_clip(tmp_path):
    import halgakos_local_voice as engine
    engine.unload()
    FakeVoice.made.clear()
    out = engine.synthesize('Hello there.', str(tmp_path / 'a.wav'), 'Qwen/Qwen3-TTS-12Hz-1.7B-Base',
                            factory=FakeVoice)
    with wave.open(out, 'rb') as w:
        assert w.getframerate() == 24000 and w.getnchannels() == 1 and w.getnframes() == 2400
    assert FakeVoice.made[0][1].endswith('halgakos.wav')
    engine.synthesize('Again.', str(tmp_path / 'b.wav'), 'Qwen/Qwen3-TTS-12Hz-1.7B-Base', factory=FakeVoice)
    assert len(FakeVoice.made) == 1                                     # the model stays loaded
    with pytest.raises(RuntimeError):
        engine.synthesize('x', str(tmp_path / 'c.wav'), voice='alloy', factory=FakeVoice)
    engine.unload()


def test_a_clip_is_capped_near_the_length_of_its_words():
    import halgakos_local_voice as engine
    assert engine.frame_cap('001') < 3 * 12                              # "001" may not run on for a minute
    assert engine.frame_cap('가' * 60) > engine.frame_cap('a' * 60)       # hangul reads slower than Latin
    assert engine.frame_cap('a' * 150) / 12 < 25                          # 150 Latin characters: at most ~20 s


def test_cancel_stops_the_clip_being_generated_and_the_ones_waiting(tmp_path):
    import threading
    import halgakos_local_voice as engine
    entered, release = threading.Event(), threading.Event()

    class SlowVoice(FakeVoice):
        def speak(self, text):
            entered.set()
            while not release.is_set():                                   # the talker's per-frame check
                engine._check_cancelled(engine._SPEAKING[0])
                release.wait(0.01)
            return super().speak(text)

    engine.unload()
    errors = []

    def run(name):
        try:
            engine.synthesize('Hello.', str(tmp_path / f'{name}.wav'), factory=SlowVoice)
        except engine.Cancelled as exc:
            errors.append(str(exc))

    first = threading.Thread(target=run, args=('a',))
    first.start()
    assert entered.wait(5)
    waiting = threading.Thread(target=run, args=('b',))                  # queued behind the model lock
    waiting.start()
    threading.Event().wait(0.3)                                          # it is waiting for the model by now
    try:
        assert setup.interrupt_local_voice('Read-aloud stopped: a translation started.')
        first.join(5)
        waiting.join(5)
    finally:
        release.set()
    assert errors == ['Read-aloud stopped: a translation started.'] * 2
    engine.unload()
    assert not setup.interrupt_local_voice()                              # no voice loaded: nothing to stop


def test_stop_cancels_a_synth_that_computes_here(tmp_path):
    import threading
    import tts_core
    stopped = []

    def synth(text, out):
        threading.Event().wait(0.2)
        with open(out, 'wb') as handle:
            handle.write(b'x')

    synth.cancel = lambda: stopped.append(True)

    class Player:
        def play(self, path, rate):
            pass

        def pause(self):
            pass

        def resume(self):
            pass

        def stop(self):
            pass

    read = tts_core.ReadAloud(Player(), cache_dir=str(tmp_path / 'c'))
    read.configure(synth, {'ok': True, 'voice': 'v', 'model': 'm'})
    read.load('<html><body><p>Words.</p></body></html>')
    read.start()
    read.stop()
    assert stopped == [True]
    read.close()


def test_the_gpu_voice_process_takes_its_packages_from_the_gpu_folder_first(tmp_path):
    from runtime_packages import PreferFolders   # the voice worker's finder (shared with the app's packages)
    (tmp_path / 'packaging').mkdir()
    (tmp_path / 'packaging' / '__init__.py').write_text('', encoding='utf-8')
    finder = PreferFolders([str(tmp_path)], ('packaging',))
    spec = finder.find_spec('packaging')
    assert spec is not None and Path(spec.origin).parent == tmp_path / 'packaging'
    assert finder.find_spec('json') is None                               # other modules: the app's own


def test_a_gpu_voice_process_that_cannot_start_says_why(monkeypatch, tmp_path):
    import halgakos_local_voice as engine
    monkeypatch.setattr(setup, 'gpu_dir', lambda: str(tmp_path / 'no-gpu-engine'))
    with pytest.raises(RuntimeError) as failure:
        engine._WorkerVoice(setup.LOCAL_DEFAULT_MODEL, 'ref.wav')
    assert 'Error' in str(failure.value)                                  # the process's own reason, e.g. no module


class FakeGpuVoice:
    fast = True
    device = 'NVIDIA GeForce RTX 4090'
    made, closed = [], []

    def __init__(self, model_id, reference):
        FakeGpuVoice.made.append(model_id)

    def speak_to(self, text, path):
        with open(path, 'wb') as handle:
            handle.write(b'RIFF')
        return 1.5

    def close(self):
        FakeGpuVoice.closed.append(True)


def test_the_gpu_voice_is_used_once_downloaded_and_the_processor_reads_until_then(monkeypatch, tmp_path):
    import halgakos_local_voice as engine
    engine.unload()
    ready, started = [False], []
    monkeypatch.setattr(engine, '_GPU_FAILED', [])
    monkeypatch.setattr(setup, 'gpu_ready', lambda: ready[0])
    monkeypatch.setattr(setup, 'nvidia_gpu', lambda: 'NVIDIA GeForce RTX 4090')
    monkeypatch.setattr(setup, 'install_gpu_engine_in_background', lambda: started.append(True) or True)
    monkeypatch.setattr(setup, 'local_voice_assets', lambda: ('ref.wav', 'ref.txt'))
    monkeypatch.setattr(engine, 'model_installed', lambda model_id: True)
    monkeypatch.setattr(engine, '_Voice', FakeVoice)
    monkeypatch.setattr(engine, '_WorkerVoice', FakeGpuVoice)
    FakeGpuVoice.made.clear(), FakeGpuVoice.closed.clear()
    engine.synthesize('One.', str(tmp_path / 'a.wav'))
    assert started == [] and isinstance(engine._VOICES[setup.LOCAL_DEFAULT_MODEL], FakeVoice)   # no silent download
    ready[0] = True                                                       # the background download finished
    engine.synthesize('Two.', str(tmp_path / 'b.wav'))
    assert FakeGpuVoice.made == [setup.LOCAL_DEFAULT_MODEL] and (tmp_path / 'b.wav').read_bytes() == b'RIFF'
    engine.unload()
    assert FakeGpuVoice.closed == [True]


def test_a_gpu_download_cut_off_half_way_is_not_taken_as_ready(monkeypatch, tmp_path):
    folder = tmp_path / 'engine-cu128'
    monkeypatch.setattr(setup, 'gpu_dir', lambda: str(folder))
    for name in ('torch', 'faster_qwen3_tts'):                           # the app was closed during hf_xet
        (folder / name).mkdir(parents=True)
        (folder / name / '__init__.py').write_text('', encoding='utf-8')
    assert not setup.gpu_ready()
    (folder / setup.GPU_MARKER).write_text('cu128 torch==2.0.0', encoding='utf-8')   # an older package list
    assert not setup.gpu_ready()
    (folder / setup.GPU_MARKER).write_text(setup._gpu_fingerprint(), encoding='utf-8')
    assert setup.gpu_ready()


def test_the_gpu_engine_is_offered_only_with_the_card_and_without_the_engine(monkeypatch):
    import halgakos_local_voice as engine
    monkeypatch.setattr(engine, 'model_installed', lambda model_id: True)
    monkeypatch.setattr(setup, '_engine_wheels', lambda: [])
    monkeypatch.setattr(setup, 'nvidia_gpu', lambda: 'NVIDIA GeForce RTX 4090')
    monkeypatch.setattr(setup, 'gpu_ready', lambda: False)
    text = setup.gpu_offer()
    assert 'RTX 4090' in text and f'about {setup.GPU_DOWNLOAD_GB:g} GB' in text and setup.gpu_dir() in text
    monkeypatch.setattr(setup, 'gpu_ready', lambda: True)
    assert setup.gpu_offer() == ''
    monkeypatch.setattr(setup, '_engine_wheels', lambda: [('sox', '1.5.0', 'sox')])   # a piece of the engine missing
    assert 'sox' in setup.gpu_offer()
    monkeypatch.setattr(setup, 'gpu_ready', lambda: False)
    monkeypatch.setattr(setup, 'nvidia_gpu', lambda: '')
    assert setup.gpu_offer() == ''


def test_the_processor_reads_when_the_gpu_voice_process_fails(monkeypatch, tmp_path):
    import halgakos_local_voice as engine
    engine.unload()
    tries = []

    def broken(model_id, reference):
        tries.append(model_id)
        raise RuntimeError('CUDA is not available')

    monkeypatch.setattr(engine, '_GPU_FAILED', [])
    monkeypatch.setattr(setup, 'gpu_ready', lambda: True)
    monkeypatch.setattr(setup, 'nvidia_gpu', lambda: 'NVIDIA GeForce RTX 4090')
    monkeypatch.setattr(setup, 'local_voice_assets', lambda: ('ref.wav', 'ref.txt'))
    monkeypatch.setattr(engine, 'model_installed', lambda model_id: True)
    monkeypatch.setattr(engine, '_Voice', FakeVoice)
    monkeypatch.setattr(engine, '_WorkerVoice', broken)
    engine.synthesize('One.', str(tmp_path / 'a.wav'))
    engine.synthesize('Two.', str(tmp_path / 'b.wav'))
    assert tries == [setup.LOCAL_DEFAULT_MODEL]                           # tried once per run, then the processor
    assert isinstance(engine._VOICES[setup.LOCAL_DEFAULT_MODEL], FakeVoice)
    engine.unload()


def test_the_local_engine_settings_mirror_halgakos_ai():
    import halgakos_local_voice as engine
    assert setup.LOCAL_CLONE_MODE == 'xvec' and setup.LOCAL_CHUNK_STEPS == 12
    assert setup.LOCAL_DEFAULT_MODEL == 'Qwen/Qwen3-TTS-12Hz-1.7B-Base'
    text = (SRC / 'halgakos_local_voice.py').read_text(encoding='utf-8')
    assert 'x_vector_only_mode=True' in text and 'chunk_size=setup.LOCAL_CHUNK_STEPS' in text
    assert engine.speech_language('こんにちは') == 'Japanese' and engine.speech_language('Hello') == 'English'
    assert engine.speech_language('안녕') == 'Korean' and engine.speech_language('x', ['auto', 'english']) == 'English'


def test_the_spoken_language_follows_the_script_most_of_the_text_is_in():
    import halgakos_local_voice as engine
    langs = ['auto', 'chinese', 'english', 'japanese', 'korean', 'russian', 'french']
    assert engine.speech_language('Kim Dokja-ssi (김독자) looked up at the sky.', langs) == 'English'
    assert engine.speech_language('김독자는 하늘을 올려다보았다. (Kim Dokja)', langs) == 'Korean'
    assert engine.speech_language('彼は空を見上げた。', langs) == 'Japanese'
    assert engine.speech_language('他抬头看着天空。', langs) == 'Chinese'
    assert engine.speech_language('Он посмотрел на небо.', langs) == 'Russian'
    assert engine.speech_language('Il a levé les yeux vers le ciel, déçu.', langs) == 'Auto'   # the model decides
    assert engine.speech_language('彼は空を見上げた。', ['english']) == 'English'                 # not offered


def test_downloads_are_logged_with_size_speed_and_time_left():
    lines = []
    report = setup.progress_log('GPU speech engine', lines.append)
    for done in range(0, 101, 5):
        report(done * 1048576, 100 * 1048576)
    assert len(lines) == 11 and 'of 100 MB (50%' in lines[5] and 'MB/s' in lines[5] and 'left' in lines[5]
    assert lines[-1].endswith('MB/s)') and '(100%' in lines[-1]


def test_install_and_read_lists_every_download_with_size_and_folder(monkeypatch):
    monkeypatch.setattr(setup, '_engine_wheels', lambda: [])
    monkeypatch.setattr(setup, 'nvidia_gpu', lambda: 'NVIDIA GeForce RTX 4090')
    monkeypatch.setattr(setup, 'gpu_ready', lambda: False)
    import halgakos_local_voice as engine
    monkeypatch.setattr(engine, 'model_installed', lambda model_id: False)
    plan = setup.download_plan('Qwen/Qwen3-TTS-12Hz-1.7B-Base')
    assert [round(size, 2) for _w, size, _f in plan] == [setup.GPU_DOWNLOAD_GB, 4.3]
    text = setup.download_question(plan)
    assert 'about 7.1 GB' in text and setup.gpu_dir() in text and 'RTX 4090' in text and 'Download now?' in text
    monkeypatch.setattr(engine, 'model_installed', lambda model_id: True)
    monkeypatch.setattr(setup, 'gpu_ready', lambda: True)
    assert setup.download_plan() == []


def test_install_downloads_and_reports_progress(monkeypatch):
    import halgakos_local_voice as engine
    seen, asked = [], []
    monkeypatch.setattr(engine, '_cache_bytes', lambda model_id: 1024)
    path = engine.install('Qwen/Qwen3-TTS-12Hz-0.6B-Base', progress=lambda d, t: seen.append((d, t)),
                          download=lambda repo_id: asked.append(repo_id) or '/snap')
    assert path == '/snap' and asked == ['Qwen/Qwen3-TTS-12Hz-0.6B-Base']
    total = int(2.5 * 1024 ** 3)
    assert seen[-1] == (total, total)


def test_a_local_pool_entry_needs_no_key_and_routes_to_the_local_engine(monkeypatch, tmp_path):
    from unified_api_client import UnifiedClient
    for name in ('TTS_PROVIDER', 'TTS_MODEL', 'TTS_VOICE', 'OPENAI_TTS_ENDPOINT', 'GOOGLE_API_KEY', 'GEMINI_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    entry = setup.local_voice_entry()
    assert UnifiedClient._key_data_needs_api_key(entry, entry['model']) is False
    assert UnifiedClient._key_data_is_usable(entry)
    calls = []

    class Engine:
        @staticmethod
        def synthesize(text, output_path, model_id, voice, audio_format):
            calls.append((text, model_id, voice, audio_format))
            Path(output_path).write_bytes(b'RIFF....WAVE')
            return output_path

    monkeypatch.setattr(setup, 'local_voice_module', lambda: Engine)
    monkeypatch.setattr(UnifiedClient, '_tts_post_json', lambda *a, **k: pytest.fail('no HTTP for the local voice'))
    monkeypatch.setenv('USE_TTS_KEYS', '1')
    try:
        assert UnifiedClient.set_in_memory_tts_keys([entry])
        client = UnifiedClient(model=entry['model'], api_key='', output_dir=str(tmp_path))
        out = client.text_to_speech('Hello.', str(tmp_path / 'a.wav'), audio_format='wav')
    finally:
        UnifiedClient.clear_in_memory_tts_keys()
    assert Path(out).read_bytes().startswith(b'RIFF')
    assert calls == [('Hello.', 'Qwen/Qwen3-TTS-12Hz-1.7B-Base', 'halgakos', 'wav')]


def test_the_local_provider_writes_wav_and_a_wav_only_player_gets_wav(monkeypatch):
    config = {'use_tts_keys': True, 'tts_keys': [setup.local_voice_entry()]}
    assert tts_core.preferred_tts_audio_extension(config, None) == 'wav'
    import interactive_images_runner as runner
    monkeypatch.setattr(runner, 'configure_tts_key_pool', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_default_client_factory', lambda *a, **k: object())
    inworld = {'use_tts_keys': True, 'tts_keys': [setup.inworld_entry(KEY)]}
    tts_core._LIVE_SYNTH.clear()
    _synth, info = tts_core.make_live_synth(inworld, '', formats=frozenset({'wav'}))
    assert info['ext'] == 'wav'
    _synth, info = tts_core.make_live_synth(inworld, '', formats=frozenset({'mp3', 'wav'}))
    assert info['ext'] == 'mp3'
    tts_core._LIVE_SYNTH.clear()


# ---- the playback backend chain ---------------------------------------------------------------------------------

class FakeMci:
    def __init__(self):
        self.commands = []
        self.mode = 'playing'

    def __call__(self, command):
        self.commands.append(command)
        if command.startswith('status glxtts mode'):
            return self.mode
        if command.startswith('status glxtts position'):
            return '1500'
        return ''


def test_mci_plays_pauses_resumes_and_reports_the_end():
    mci = FakeMci()
    backend = tts_playback.MciBackend(mci)
    backend.play('C:/clips/a.mp3', 1.25)
    assert mci.commands[0] == f'open "{os.path.abspath("C:/clips/a.mp3")}" type mpegvideo alias glxtts'
    assert 'set glxtts speed 1250' in mci.commands and 'play glxtts' in mci.commands
    assert backend.poll() == ('playing', '') and backend.position() == 1.5
    backend.pause()
    assert mci.commands[-1] == 'pause glxtts' and backend.poll()[0] == 'paused'
    backend.resume()
    assert mci.commands[-1] == 'resume glxtts'
    mci.mode = 'stopped'
    assert backend.poll()[0] == 'ended' and mci.commands[-1] == 'close glxtts'


def test_an_mci_error_is_reported_not_raised():
    def mci(command):
        if command.startswith('open'):
            raise tts_playback.MciError('The specified file cannot be played')
        return ''

    backend = tts_playback.MciBackend(mci)
    backend.play('x.mp3')
    state, error = backend.poll()
    assert state == 'error' and 'cannot be played' in error


class FakeProc:
    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.code = None
        self.signals = []

    def poll(self):
        return self.code

    def send_signal(self, sig):
        self.signals.append(sig)

    def terminate(self):
        self.signals.append('term')


def test_the_os_player_chain_on_linux_and_macos():
    procs = []

    def popen(cmd, **kwargs):
        procs.append(FakeProc(cmd, **kwargs))
        return procs[-1]

    backend = tts_playback.make_backend(platform='linux', qt=False, popen=popen,
                                        which=lambda name: '/usr/bin/paplay' if name == 'paplay' else None)
    assert backend.name == 'paplay' and backend.formats == frozenset({'wav'})
    backend.play('/c/a.mp3')
    assert backend.poll()[0] == 'error' and not procs                  # paplay cannot play MP3
    backend.play('/c/a.wav')
    assert procs[-1].cmd == ['/usr/bin/paplay', '/c/a.wav'] and backend.poll()[0] == 'playing'
    procs[-1].code = 0
    assert backend.poll()[0] == 'ended'
    mac = tts_playback.make_backend(platform='darwin', qt=False, popen=popen, which=lambda n: '/usr/bin/' + n)
    mac.play('/c/a.mp3', 1.5)
    assert procs[-1].cmd == ['/usr/bin/afplay', '-q', '1', '-r', '1.5', '/c/a.mp3']
    none = tts_playback.make_backend(platform='linux', qt=False, which=lambda n: None)
    none.play('/c/a.wav')
    assert isinstance(none, tts_playback.NullBackend) and 'ffplay' in none.poll()[1]


def test_without_qtmultimedia_windows_falls_back_to_mci(monkeypatch):
    monkeypatch.setitem(sys.modules, 'PySide6.QtMultimedia', None)     # the lite builds strip it
    backend = tts_playback.make_backend(platform='win32', mci=FakeMci())
    assert isinstance(backend, tts_playback.MciBackend)


# ---- the PySide6 reader: QTextBrowser view, no QtMultimedia, and the popup ---------------------------------------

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


class FakeBackend:
    name = 'fake'
    formats = frozenset({'mp3', 'wav'})

    def __init__(self):
        self.events = []
        self.state = 'idle'

    def play(self, path, rate=1.0):
        self.events.append(('play', path))
        self.state = 'playing'

    def pause(self):
        self.events.append(('pause',))

    def resume(self):
        self.events.append(('resume',))

    def stop(self):
        self.events.append(('stop',))
        self.state = 'idle'

    def set_rate(self, rate):
        self.events.append(('rate', rate))

    def position(self):
        return 0.0

    def poll(self):
        return self.state, ''

    def close(self):
        pass


def _text_reader(tmp_path, config=None, html=HTML):
    """The lite reader: a QTextBrowser (no WebEngine page) and the rest of the read-aloud mixin."""
    from PySide6.QtWidgets import QDialog, QPushButton, QTextBrowser, QVBoxLayout
    import reader_tts_ui as rtu

    class Dialog(rtu.ReaderTtsMixin, QDialog):
        def __init__(self):
            super().__init__()
            self._config = dict(config or {})
            self._chapters = [('c1', html)]
            self._current_row = 0
            self._reader = QTextBrowser()
            self._reader.setHtml(html)
            self._extra_image_dirs = []
            self._epub_path = ''
            self._layout = QVBoxLayout(self)
            self._layout.addWidget(self._reader)
            self._layout.addWidget(QPushButton('nav'))
            self._tts_install(self._layout)
            self._tts_backend = FakeBackend()

        def _make_toolbar_btn(self, text, tip, width=36):
            return QPushButton(text)

        def _tts_cache_dir(self):
            return str(tmp_path / 'clips')

    return Dialog()


def _wait(predicate, timeout=5.0):
    import time
    end = time.time() + timeout
    while time.time() < end:
        _app().processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _synth(calls):
    def synth(text, out_path):
        calls.append(text)
        Path(out_path).write_bytes(b'ID3' + text.encode('utf-8'))
    return synth


def test_the_text_view_reader_plays_through_the_backend_and_marks_the_paragraph(tmp_path, qt_cleanup, monkeypatch):
    monkeypatch.setitem(sys.modules, 'PySide6.QtMultimedia', None)
    dialog = _text_reader(tmp_path)
    calls = []
    try:
        dialog._tts_ensure()
        assert dialog._tts_page() is None
        dialog._tts_prepare_chapter()
        dialog._tts_read.configure(_synth(calls), {'ok': True})
        dialog._tts_start()
        backend = dialog._tts_backend
        assert _wait(lambda: any(e[0] == 'play' for e in backend.events))
        sel = dialog._reader.extraSelections()
        assert len(sel) == 1 and 'Chapter One' in sel[0].cursor.selectedText()
        backend.state = 'ended'                                           # the clip played to its end
        assert _wait(lambda: sum(e[0] == 'play' for e in backend.events) >= 2)
        assert 'First paragraph' in dialog._reader.extraSelections()[0].cursor.selectedText()
        dialog._tts_read.pause()
        _app().processEvents()
        assert ('pause',) in backend.events
        dialog._tts_speed.setCurrentIndex(dialog._tts_speed.findData(1.5))
        assert ('rate', 1.5) in backend.events
        dialog._tts_read.stop()
        _app().processEvents()
        assert ('stop',) in backend.events and dialog._reader.extraSelections() == []
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_lite_reader_without_webengine_or_qtmultimedia_gets_an_os_player(tmp_path, qt_cleanup, monkeypatch):
    monkeypatch.setitem(sys.modules, 'PySide6.QtMultimedia', None)
    monkeypatch.setitem(sys.modules, 'PySide6.QtWebEngineWidgets', None)
    dialog = _text_reader(tmp_path)
    try:
        dialog._tts_backend = None
        backend = dialog._tts_playback()
        assert not isinstance(backend, tts_playback.QtMediaBackend)
        if sys.platform == 'win32':
            assert isinstance(backend, tts_playback.MciBackend)
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def _open_setup(dialog, monkeypatch, status):
    import reader_tts_ui as rtu
    monkeypatch.setattr(setup, 'local_voice_status', lambda: dict(status))
    dialog._tts_ensure()
    dialog._tts_play_pause()
    _app().processEvents()
    popup = getattr(dialog, '_tts_setup_dialog', None)
    assert isinstance(popup, rtu.TtsSetupDialog) and popup.isVisible()
    return popup


def test_no_tts_model_opens_the_popup_and_the_inworld_key_starts_reading(tmp_path, qt_cleanup, monkeypatch):
    calls, configs = [], []

    def live(config, output_dir='', formats=None):
        configs.append(dict(config))
        if not config.get('use_tts_keys'):
            return None, tts_core.resolve_tts_setup(config)
        return _synth(calls), {'ok': True, 'ext': 'mp3'}

    monkeypatch.setattr(tts_core, 'make_live_synth', live)
    dialog = _text_reader(tmp_path)
    try:
        popup = _open_setup(dialog, monkeypatch, {'offered': False})
        assert popup.local_combo is None                                  # not a PyTorch build: no local choice
        popup.key_edit.setText('not-a-key')
        popup.inworld_btn.click()
        assert popup.inworld_error.isVisibleTo(popup) and popup.isVisible()
        popup.key_edit.setText(KEY)
        popup.inworld_btn.click()
        assert not popup.isVisible()
        entry = dialog._config['tts_keys'][0]
        assert dialog._config['use_tts_keys'] is True and entry['api_key'] == KEY
        assert entry['tts_voice'] == 'community-5fwhmdpiq45g' and entry['model'] == 'inworld-tts-2'
        assert _wait(lambda: any(e[0] == 'play' for e in dialog._tts_backend.events))
        assert calls and calls[0] == 'Chapter One'
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_popup_installs_the_local_voice_and_reads_with_it(tmp_path, qt_cleanup, monkeypatch):
    import reader_tts_ui as rtu
    monkeypatch.setattr(tts_core, 'make_live_synth',
                        lambda config, output_dir='', formats=None: (_synth([]), {'ok': True, 'ext': 'wav'})
                        if config.get('use_tts_keys') else (None, tts_core.resolve_tts_setup(config)))
    installed = []
    real_init = rtu.TtsSetupDialog.__init__

    def init(self, parent=None, **kw):
        kw['installer'] = lambda model_id, progress: (progress(1, 2), installed.append(model_id))
        real_init(self, parent, **kw)

    monkeypatch.setattr(rtu.TtsSetupDialog, '__init__', init)
    dialog = _text_reader(tmp_path)
    try:
        popup = _open_setup(dialog, monkeypatch, {'offered': True, 'ready': True, 'engine': 'qwen_tts'})
        assert popup.local_combo.count() == 2 and 'GB' in popup.local_combo.itemText(0)
        popup.local_combo.setCurrentIndex(1)
        popup.local_btn.click()
        assert _wait(lambda: installed and not popup.isVisible())
        entry = dialog._config['tts_keys'][0]
        assert installed == ['Qwen/Qwen3-TTS-12Hz-0.6B-Base'] and entry['model'] == installed[0]
        assert entry['tts_provider'] == 'halgakos_local' and entry['tts_voice'] == 'halgakos' and entry['enabled']
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_play_with_the_local_voice_offers_the_gpu_engine_once_and_shows_its_download(tmp_path, qt_cleanup,
                                                                                   monkeypatch):
    import reader_tts_ui as rtu
    calls, downloads = [], []
    monkeypatch.setattr(rtu, '_GPU_ASKED', [])
    monkeypatch.setattr(tts_core, 'make_live_synth', lambda config, output_dir='', formats=None: (
        _synth(calls), {'ok': True, 'ext': 'wav', 'provider': 'halgakos_local'}))
    monkeypatch.setattr(setup, 'gpu_offer', lambda: 'Your NVIDIA GeForce RTX 4090 can speak ... Download?')

    def background(log=print, on_progress=None, on_done=None):
        downloads.append(True)
        on_progress(512 * 1024 ** 2, 2048 * 1024 ** 2)
        on_done('')
        return True

    monkeypatch.setattr(setup, 'install_gpu_engine_in_background', background)
    dialog = _text_reader(tmp_path, config={'use_tts_keys': True, 'tts_keys': [setup.local_voice_entry()]})
    shown = []
    real_status = dialog._tts_set_status
    monkeypatch.setattr(dialog, '_tts_set_status', lambda text, error=False: (shown.append(text),
                                                                              real_status(text, error)))
    try:
        dialog._tts_ensure()
        dialog._tts_play_pause()
        box = dialog._tts_gpu_box
        assert box.isVisible() and 'RTX 4090' in box.text() and not calls        # reading waits for the answer
        next(b for b in box.buttons() if 'Download' in b.text()).click()
        assert _wait(lambda: calls) and downloads == [True]                       # reading starts as well
        assert _wait(lambda: any('graphics card' in text for text in shown))
        assert any('512 of 2,048 MB' in text for text in shown)
        dialog._tts_read.stop()
        dialog._tts_play_pause()                                                  # asked once per run
        assert _wait(lambda: len(calls) >= 2) and downloads == [True]
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_install_and_read_asks_before_downloading_and_no_downloads_nothing(qt_cleanup, monkeypatch):
    import reader_tts_ui as rtu
    from PySide6.QtWidgets import QMessageBox
    installed = []
    monkeypatch.setattr(setup, 'download_plan', lambda model_id: [(f'the voice model {model_id}', 4.3, 'C:/hf')])
    monkeypatch.setattr(setup, 'install_local_voice', lambda model_id, progress=None, log=None: installed.append(model_id))
    popup = rtu.TtsSetupDialog(local_status={'offered': True, 'ready': True, 'engine': 'qwen_tts'})
    try:
        popup.local_btn.click()
        box = popup._download_box
        assert box.isVisible() and '4.3 GB' in box.text() and 'C:/hf' in box.text()
        box.button(QMessageBox.No).click()
        assert _wait(lambda: not box.isVisible()) and not popup._installing and installed == []
        popup.local_btn.click()
        popup._download_box.button(QMessageBox.Yes).click()
        assert _wait(lambda: installed == [setup.LOCAL_DEFAULT_MODEL])
    finally:
        popup.hide()
        popup.deleteLater()


def test_a_downloadable_engine_keeps_install_and_read_and_shows_its_download(tmp_path, qt_cleanup, monkeypatch):
    import reader_tts_ui as rtu
    labels = []
    real_init = rtu.TtsSetupDialog.__init__

    def init(self, parent=None, **kw):
        def installer(model_id, progress):
            progress(5 * 1024 ** 2, -(40 * 1024 ** 2))   # the speech engine first (a negative total)
            labels.append(model_id)
        kw['installer'] = installer
        real_init(self, parent, **kw)

    monkeypatch.setattr(rtu.TtsSetupDialog, '__init__', init)
    dialog = _text_reader(tmp_path)
    try:
        popup = _open_setup(dialog, monkeypatch, {'offered': True, 'ready': False, 'installable': True,
                                                  'reason': 'downloads the speech engine'})
        assert popup.local_btn.isEnabled()
        seen = []
        popup._progress.connect(lambda done, total: seen.append(popup.local_label.text()))
        popup.local_btn.click()
        assert _wait(lambda: labels and not popup.isVisible())
        assert seen and 'speech engine' in seen[0] and '5 of 40 MB' in seen[0]
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_local_choice_is_disabled_with_the_reason_when_no_engine(tmp_path, qt_cleanup, monkeypatch):
    dialog = _text_reader(tmp_path)
    try:
        popup = _open_setup(dialog, monkeypatch, {'offered': True, 'ready': False, 'reason': 'pip install x'})
        assert not popup.local_btn.isEnabled() and 'pip install x' in popup.local_label.text()
        popup.reject()
        _app().processEvents()
        assert 'No text-to-speech provider' in dialog._tts_status.text()
        dialog._tts_play_pause()                         # still no voice: Play offers the popup again
        _app().processEvents()
        again = dialog._tts_setup_dialog
        assert again is not popup and again.isVisible()
        again.reject()
        _app().processEvents()
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_another_model_opens_the_tts_key_pool(tmp_path, qt_cleanup, monkeypatch):
    import multi_api_key_manager as manager
    opened = []
    monkeypatch.setattr(manager, 'open_multi_api_key_pool_preview', lambda parent, owner, pool: opened.append(pool))
    dialog = _text_reader(tmp_path)
    try:
        popup = _open_setup(dialog, monkeypatch, {'offered': False})
        popup.other_btn.click()
        assert opened == ['tts'] and not popup.isVisible()
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_a_configured_voice_never_shows_the_popup(tmp_path, qt_cleanup, monkeypatch):
    dialog = _text_reader(tmp_path, config={'tts_model': 'gpt-4o-mini-tts'})
    monkeypatch.setattr(tts_core, 'make_live_synth', lambda *a, **k: (_synth([]), {'ok': True, 'ext': 'mp3'}))
    try:
        dialog._tts_ensure()
        dialog._tts_play_pause()
        assert getattr(dialog, '_tts_setup_dialog', None) is None
        assert _wait(lambda: any(e[0] == 'play' for e in dialog._tts_backend.events))
    finally:
        dialog._tts_shutdown()
        dialog.deleteLater()


def test_the_text_view_reader_hears_of_new_pages():
    text = (SRC / 'epub_library.py').read_text(encoding='utf-8')
    assert text.count('self._tts_on_page_loaded()') == 2
    assert 'if not _HAS_WEBENGINE:\n            # no loadFinished without WebEngine' in text.replace('\r\n', '\n')


# ---- packaging ------------------------------------------------------------------------------------------------

def _spec_list(source, name):
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{name} = ["))
    end = next(j for j in range(start + 1, len(lines)) if lines[j].rstrip() == "]")
    return ast.literal_eval("\n".join(lines[start:end + 1]).split("=", 1)[1].strip())


def test_the_specs_ship_the_setup_everywhere_and_the_local_voice_only_in_the_pytorch_nocuda_builds():
    # the Windows folder build (the setup installer's PySide6 app) offers the local voice once PyTorch is
    # installed as a package
    local_specs = {'translator_NoCuda.spec', 'translator_linux_NoCuda.spec', 'translatoronefileoff.spec'}
    specs = sorted(SRC.glob('translator*.spec'))
    assert len(specs) == 14
    for spec in specs:
        source = spec.read_text(encoding='utf-8')
        files = [Path(entry[0]).stem for entry in _spec_list(source, 'app_files')]
        modules = _spec_list(source, 'app_modules')
        for name in ('tts_voice_setup', 'tts_playback'):
            assert files.count(name) == 1 and modules.count(name) == 1, (spec.name, name)
        local = spec.name in local_specs
        for name in ('halgakos_local_voice', 'halgakos_voice_worker'):
            assert (files.count(name), modules.count(name)) == ((1, 1) if local else (0, 0)), (spec.name, name)
        assert ("'halgakos.wav'), 'local_voice'))" in source) == local, spec.name


def test_provider_labels_hide_the_local_voice_where_it_is_not_offered(monkeypatch):
    import key_pool_service as kps
    monkeypatch.setattr(setup, "local_voice_status", lambda: {"offered": False})
    values = [v for _l, v in kps.tts_provider_labels('')]
    assert 'halgakos_local' not in values and 'inworld' in values
    # an entry that already stores it keeps it, so the editor can show it
    assert 'halgakos_local' in [v for _l, v in kps.tts_provider_labels('halgakos_local')]
    monkeypatch.setattr(setup, "local_voice_status", lambda: {"offered": True})
    assert 'halgakos_local' in [v for _l, v in kps.tts_provider_labels('')]


def _dead_worker(code_and_error):
    import collections
    import subprocess
    import sys
    import threading
    import halgakos_local_voice as engine
    voice = engine._WorkerVoice.__new__(engine._WorkerVoice)
    voice.process = subprocess.Popen(
        [sys.executable, '-c', f'import sys; sys.stderr.write({code_and_error[1]!r} + "\\n"); sys.exit({code_and_error[0]})'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    voice.tail = collections.deque(maxlen=30)
    voice.err_thread = threading.Thread(target=voice._read_errors, daemon=True)
    voice.err_thread.start()
    voice.process.wait(timeout=30)
    return voice


def test_a_dead_gpu_voice_process_reports_its_exit_code_and_stderr_instead_of_errno_22():
    import halgakos_local_voice as engine
    voice = _dead_worker((3, 'torch.OutOfMemoryError: CUDA out of memory'))
    assert not voice.alive()
    with pytest.raises(engine._WorkerDied) as died:
        voice._send({'op': 'speak', 'id': 1})
    assert 'exit 3' in str(died.value) and 'CUDA out of memory' in str(died.value)
    voice.close()
    if engine.os.name == 'nt':
        assert engine._exit_text(3221225477).endswith('0xC0000005')    # access violation


class DyingGpuVoice(FakeGpuVoice):
    deaths = [0]
    last_language = 'English'

    def alive(self):
        return True

    def speak_to(self, text, path):
        import halgakos_local_voice as engine
        if DyingGpuVoice.deaths[0] > 0:
            DyingGpuVoice.deaths[0] -= 1
            raise engine._WorkerDied('the GPU voice process ended (exit 3): CUDA error')
        return super().speak_to(text, path)


def _gpu_setup(monkeypatch, voice_class):
    import halgakos_local_voice as engine
    engine.unload()
    monkeypatch.setattr(engine, '_GPU_FAILED', [])
    monkeypatch.setattr(engine, '_LAST_LANGUAGE', [''])
    monkeypatch.setattr(setup, 'gpu_ready', lambda: True)
    monkeypatch.setattr(setup, 'nvidia_gpu', lambda: 'NVIDIA GeForce RTX 4090')
    monkeypatch.setattr(setup, 'local_voice_assets', lambda: ('ref.wav', 'ref.txt'))
    monkeypatch.setattr(engine, 'model_installed', lambda model_id: True)
    monkeypatch.setattr(engine, '_Voice', FakeVoice)
    monkeypatch.setattr(engine, '_WorkerVoice', voice_class)
    FakeGpuVoice.made.clear(), FakeGpuVoice.closed.clear()
    return engine


def test_a_gpu_voice_process_that_died_is_started_again_once(monkeypatch, tmp_path):
    engine = _gpu_setup(monkeypatch, DyingGpuVoice)
    DyingGpuVoice.deaths[0] = 1
    engine.synthesize('One.', str(tmp_path / 'a.wav'))
    assert FakeGpuVoice.made == [setup.LOCAL_DEFAULT_MODEL] * 2 and (tmp_path / 'a.wav').read_bytes() == b'RIFF'
    assert FakeGpuVoice.closed == [True] and not engine._GPU_FAILED
    DyingGpuVoice.deaths[0] = 2                                           # dies again after the restart
    with pytest.raises(RuntimeError, match='ended twice.*CUDA error'):
        engine.synthesize('Two.', str(tmp_path / 'b.wav'))
    assert engine._GPU_FAILED and setup.LOCAL_DEFAULT_MODEL not in engine._VOICES
    engine.synthesize('Three.', str(tmp_path / 'c.wav'))                  # the processor reads on
    assert isinstance(engine._VOICES[setup.LOCAL_DEFAULT_MODEL], FakeVoice)
    engine.unload()


class DeadGpuVoice(DyingGpuVoice):
    def alive(self):
        return len(FakeGpuVoice.made) > 1

    def _died(self):
        import halgakos_local_voice as engine
        return engine._WorkerDied('the GPU voice process ended (exit 3)')


def test_a_dead_gpu_voice_process_is_not_kept_for_the_next_clip(monkeypatch, tmp_path):
    engine = _gpu_setup(monkeypatch, DeadGpuVoice)
    DyingGpuVoice.deaths[0] = 0
    engine._voice(setup.LOCAL_DEFAULT_MODEL)                              # the cached process, which then died
    engine.synthesize('One.', str(tmp_path / 'a.wav'))
    assert FakeGpuVoice.made == [setup.LOCAL_DEFAULT_MODEL] * 2 and (tmp_path / 'a.wav').read_bytes() == b'RIFF'
    engine.unload()


def test_a_clip_without_letters_speaks_the_language_of_the_clips_around_it(monkeypatch, tmp_path):
    langs = ['auto', 'english', 'korean', 'japanese']
    import halgakos_local_voice as engine
    assert engine.speech_language('001', langs, 'Korean') == 'Korean'
    assert engine.speech_language('001', langs, 'Auto') == 'English'      # never Auto
    assert engine.speech_language('001', langs) == 'English'
    assert engine.speech_language('— 3 —', langs, 'Japanese') == 'Japanese'
    engine = _gpu_setup(monkeypatch, DyingGpuVoice)
    DyingGpuVoice.deaths[0] = 0
    DyingGpuVoice.last_language = 'Korean'
    engine.synthesize('김독자는 하늘을 보았다.', str(tmp_path / 'a.wav'))
    assert engine._LAST_LANGUAGE == ['Korean']
    DyingGpuVoice.last_language = 'English'
    engine.synthesize('001', str(tmp_path / 'b.wav'))                     # a letterless clip does not change it
    assert engine._LAST_LANGUAGE == ['Korean']
    DyingGpuVoice.last_language = 'Auto'
    engine.synthesize('Déjà vu.', str(tmp_path / 'c.wav'))
    assert engine._LAST_LANGUAGE == ['Korean']
    DyingGpuVoice.last_language = 'English'
    engine.unload()
