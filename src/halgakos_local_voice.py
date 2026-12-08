"""The local Halgakos voice: Qwen3-TTS cloning the bundled reference clip, in this process.

Only builds that bundle PyTorch reach this module (``tts_voice_setup.local_voice_status``); it is imported by name
(``importlib``), never by the phone bundle. Settings mirror the Halgakos AI local voice (Halgakos-AI brain/tts.py and
config.toml ``[tts]``): timbre-only cloning (``xvec``) of ``local_voice/halgakos.wav``, 12 steps per chunk.

Engines: ``faster_qwen3_tts`` (CUDA graphs, the Halgakos AI engine) when a CUDA device is available, otherwise the
``qwen_tts`` package it is built on, on the CPU (faster-qwen3-tts's torch backend refuses a CPU device, and the NoCuda
builds have CPU torch). Requests reach :func:`synthesize` through ``UnifiedClient.text_to_speech`` with an Audio /
TTS pool entry whose provider is ``halgakos_local`` (``tts_voice_setup.local_voice_entry``).
"""
from __future__ import annotations

import os
import re
import threading
import time
import wave

import tts_voice_setup as setup

_LOCK = threading.Lock()        # one model, one sentence at a time
_VOICES = {}                    # model id -> _Voice
_CANCELS = [0, ""]              # how many times speech was stopped, and why (the last time)
_SPEAKING = [None]              # the cancel count the clip being generated started under


class Cancelled(RuntimeError):
    """The clip was stopped while it was generated (:func:`cancel`)."""


def cancel(reason="Read-aloud stopped."):
    """Stop the clip being generated (within one audio frame) and every clip waiting for the model."""
    _CANCELS[1] = str(reason or "Read-aloud stopped.")
    _CANCELS[0] += 1


def _check_cancelled(started):
    if started is not None and _CANCELS[0] != started:
        raise Cancelled(_CANCELS[1])


#: audio frames per second of the 12 Hz Qwen3-TTS codec
_FRAME_RATE = 12
_WIDE = re.compile(r"[぀-ヿ가-힯ᄀ-ᇿ一-鿿]")


def frame_cap(text) -> int:
    """The most audio frames a clip of ``text`` may take: about twice a slow reading of it. Without a cap the model
    may go on past the words (2048 frames, nearly three minutes: "001" came back as 9 s of babble) and a short line
    then takes minutes on a CPU."""
    text = str(text or "")
    wide = len(_WIDE.findall(text))   # a kana / hangul / han character takes about as long as three Latin ones
    return int(2 * _FRAME_RATE + 4 * wide + 1.5 * (len(text) - wide))


# ---- install (download from Hugging Face) ------------------------------------------------------------------------

def _hub():
    import huggingface_hub
    return huggingface_hub


def model_installed(model_id) -> bool:
    """The model's weights are in the Hugging Face cache already."""
    try:
        hub = _hub()
        for name in ("config.json", "model.safetensors"):
            found = hub.try_to_load_from_cache(model_id, name)
            if not isinstance(found, str) or not os.path.isfile(found):
                return False
        return True
    except Exception:
        return False


def _cache_bytes(model_id) -> int:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:
        return 0
    root = os.path.join(HF_HUB_CACHE, "models--" + str(model_id).replace("/", "--"))
    total = 0
    for folder, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(folder, name))
            except OSError:
                pass
    return total


def install(model_id=setup.LOCAL_DEFAULT_MODEL, progress=None, download=None):
    """Download ``model_id`` (a no-op when it is cached). ``progress(done_bytes, total_bytes)`` is called about twice a
    second from a watcher thread while the files arrive. Returns the local snapshot folder."""
    total = int(setup.local_model_size_gb(model_id) * 1024 ** 3)
    done = threading.Event()
    logged = setup.progress_log(f"model {model_id}")

    def watch():
        start = _cache_bytes(model_id)
        while not done.wait(0.5):
            try:
                have = _cache_bytes(model_id)
                if have > start:
                    logged(have, total)
                if progress is not None:
                    progress(have, total)
            except Exception:
                pass

    watcher = threading.Thread(target=watch, name="local-voice-download", daemon=True)
    watcher.start()
    try:
        fetch = download or _hub().snapshot_download
        path = fetch(repo_id=model_id)
    finally:
        done.set()
    if progress is not None:
        progress(total, total)
    return path


# ---- speech -------------------------------------------------------------------------------------------------------

_KANA = re.compile(r"[぀-ヿ]")
_HANGUL = re.compile(r"[가-힯ᄀ-ᇿ]")
_HAN = re.compile(r"[一-鿿]")
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_ACCENTED = re.compile(r"[À-ÖØ-öø-ɏ]")
_CYRILLIC = re.compile(r"[Ѐ-ӿ]")


#: the language of the last clip that had letters: a clip with none ("001", "* * *") is spoken in it, not guessed
_LAST_LANGUAGE = [""]


def speech_language(text, supported=None, fallback=None) -> str:
    """The language the model is told, from the script most of ``text`` is written in (a Korean name inside an
    English translation keeps it English): Korean, Japanese, Chinese, Russian, or English for plain Latin letters.
    Accented Latin (French, German...) is left to the model (Auto) when it offers that. A clip without letters gets
    ``fallback`` (the surrounding text's language), else English: never Auto."""
    text = str(text or "")
    supported = {str(s).lower() for s in (supported or ())}
    kana, hangul, han = len(_KANA.findall(text)), len(_HANGUL.findall(text)), len(_HAN.findall(text))
    latin, accented, cyrillic = len(_ASCII_LETTER.findall(text)), len(_ACCENTED.findall(text)), len(
        _CYRILLIC.findall(text))
    letters = latin + accented
    if not (kana or hangul or han or letters or cyrillic):
        name = fallback if fallback and fallback != "Auto" else "English"
        if supported and name.lower() not in supported:
            return "English"
        return name
    if hangul and hangul >= max(kana + han, letters, cyrillic):
        name = "Korean"
    elif kana and kana + han >= max(letters, cyrillic):
        name = "Japanese"
    elif han and han >= max(letters, cyrillic):
        name = "Chinese"
    elif cyrillic and cyrillic >= letters:
        name = "Russian"
    elif accented and "auto" in supported:
        name = "Auto"
    else:
        name = "English"
    if supported and name.lower() not in supported:
        return "Auto" if "auto" in supported else "English"
    return name


def _rate(seconds_audio, seconds_taken) -> str:
    return f"{seconds_audio / seconds_taken:.1f}x real time" if seconds_taken > 0 else "instant"


def _mono(audio):
    import numpy as np
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    return np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))


def _import_sox_quietly():
    """qwen_tts imports ``sox`` (used only by its 25 Hz tokenizer; the 12 Hz models here never call SoX), and ``sox``
    probes for the SoX program on import with ``os.popen('sox -h')``: a console window flashes in a windowed build
    and a warning is logged. Import it with that one probe answered "not found"."""
    import io
    import sys
    if "sox" in sys.modules:
        return
    real_popen = os.popen

    def popen(command, *args, **kwargs):
        if str(command).strip().startswith("sox "):
            return io.StringIO("")
        return real_popen(command, *args, **kwargs)

    import logging
    sox_log = logging.getLogger("sox")   # sox sets its own level on import: a filter drops the probe's warning
    quiet = logging.Filter("sox.never")
    os.popen = popen
    sox_log.addFilter(quiet)
    try:
        import sox  # noqa: F401
    except ImportError:
        pass
    finally:
        os.popen = real_popen
        sox_log.removeFilter(quiet)


class _Voice:
    def __init__(self, model_id, reference):
        import torch

        setup.use_engine_dir()   # the downloaded engine (tts_voice_setup.install_local_engine) lives outside the app
        _import_sox_quietly()
        loading = time.time()
        self.model_id = model_id
        self.fast = False
        self.last_language = ""
        if torch.cuda.is_available():
            try:
                from faster_qwen3_tts import FasterQwen3TTS
                self.model = FasterQwen3TTS.from_pretrained(model_id)
                self.base = self.model.model
                self.fast = True
            except ImportError:
                pass
        if not self.fast:
            from qwen_tts import Qwen3TTSModel
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.model = self.base = Qwen3TTSModel.from_pretrained(model_id, device_map=device, dtype=dtype)
        try:
            self.languages = list(self.base.get_supported_languages() or [])
        except Exception:
            self.languages = []
        # timbre only: no accent carried over, clean switching between languages (Halgakos AI clone_mode "xvec")
        self.prompt = self.base.create_voice_clone_prompt(ref_audio=reference, ref_text="", x_vector_only_mode=True)
        # Stop / a starting translation end a clip mid-generation: the talker runs once per audio frame, and a
        # check before each run raises (qwen_tts passes no stopping criteria through to generate)
        talker = getattr(getattr(self.base, "model", None), "talker", None)
        if talker is not None and hasattr(talker, "register_forward_pre_hook"):
            talker.register_forward_pre_hook(lambda _module, _args: _check_cancelled(_SPEAKING[0]))
        self.device = "the graphics card" if torch.cuda.is_available() else "the processor"
        print(f"🔊 Local Halgakos voice: {model_id} loaded on {self.device} in {time.time() - loading:.1f} s")

    def speak(self, text):
        """``(float32 mono samples, sample rate)``."""
        import numpy as np

        language = self.last_language = speech_language(text, self.languages, _LAST_LANGUAGE[0])
        if self.fast:
            pieces, rate = [], 24000
            for audio, rate, _timing in self.model.generate_voice_clone_streaming(
                    text=text, language=language, chunk_size=setup.LOCAL_CHUNK_STEPS,
                    voice_clone_prompt=self.prompt):
                pieces.append(_mono(audio))
                _check_cancelled(_SPEAKING[0])
            return (np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)), int(rate)
        wavs, rate = self.base.generate_voice_clone(text=text, language=language, voice_clone_prompt=self.prompt,
                                                    max_new_tokens=frame_cap(text))
        audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        return _mono(audio), int(rate)


def _speech_threads() -> int:
    """CPU threads for generating speech: the physical cores (PyTorch's own default)."""
    try:
        import psutil
        cores = psutil.cpu_count(logical=False)
        if cores:
            return int(cores)
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


class _AllCores:
    """PyTorch uses every physical core while speech is generated, then gets back the thread count it had. The manga
    tab single-threads torch at start-up (``manga_env.apply_manga_startup_thread_limits``, parallel processing off),
    and on one thread Qwen3-TTS takes minutes per paragraph."""

    def __enter__(self):
        self.before = None
        try:
            import torch
            self.before = torch.get_num_threads()
            wanted = _speech_threads()
            if self.before < wanted:
                torch.set_num_threads(wanted)
        except Exception:
            self.before = None
        return self

    def __exit__(self, *exc):
        if self.before is not None:
            try:
                import torch
                torch.set_num_threads(self.before)
            except Exception:
                pass
        return False


class _WorkerDied(RuntimeError):
    """The GPU voice process ended (crashed or was killed); ``synthesize`` starts a new one once."""


def _exit_text(code) -> str:
    if code is None:
        return "still running"
    code = int(code)
    if code < 0 or code >= 0x80000000:   # a Windows NTSTATUS (0xC0000005: access violation) or a POSIX signal
        return f"{code} = 0x{code & 0xFFFFFFFF:08X}" if os.name == "nt" else f"{code} (signal {-code})"
    return str(code)


class _WorkerVoice:
    """The voice on the NVIDIA card: faster-qwen3-tts in its own process (``halgakos_voice_worker``), with the GPU
    folder's CUDA PyTorch and transformers 5 (``tts_voice_setup.install_gpu_engine``)."""

    fast = True

    def __init__(self, model_id, reference):
        import collections
        import queue
        import subprocess
        import sys

        self.model_id, self.reference = model_id, reference
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--halgakos-voice-worker"]
        else:
            command = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "halgakos_voice_worker.py")]
        command += [setup.gpu_dir(), setup.engine_dir()]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        self.last_language, started = "", time.time()
        print("🔊 Local Halgakos voice: starting the GPU voice process (CUDA PyTorch from the GPU engine folder)")
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.replies, self.tail, self.next_id = queue.Queue(), collections.deque(maxlen=30), 0
        threading.Thread(target=self._read_replies, name="local-voice-worker-out", daemon=True).start()
        self.err_thread = threading.Thread(target=self._read_errors, name="local-voice-worker-err", daemon=True)
        self.err_thread.start()
        first = self._reply(None)
        if not first.get("ready"):
            self.close()
            raise RuntimeError(first.get("fatal") or "the GPU voice process did not start")
        self.device = first.get("device", "")
        print(f"🔊 Local Halgakos voice: GPU voice process ready on {self.device} in {time.time() - started:.1f} s "
              f"(PyTorch {first.get('torch', '?')})")

    def _read_replies(self):
        import json
        for line in self.process.stdout:
            try:
                self.replies.put(json.loads(line.decode("utf-8", "replace")))
            except ValueError:
                continue
        self.replies.put(None)

    def _read_errors(self):
        for line in self.process.stderr:
            self.tail.append(line.decode("utf-8", "replace").rstrip())

    def alive(self) -> bool:
        return self.process.poll() is None

    def _died(self) -> _WorkerDied:
        """Why the process ended: its exit code and the last lines it wrote to stderr (a traceback, a CUDA error)."""
        try:
            self.process.wait(timeout=2)
        except Exception:
            pass
        self.err_thread.join(timeout=2)   # the rest of stderr, once the process is gone
        tail = " | ".join(line for line in self.tail if line.strip() and "it/s]" not in line)[-900:]
        return _WorkerDied(f"the GPU voice process ended (exit {_exit_text(self.process.poll())})"
                           + (f": {tail}" if tail else ""))

    def _send(self, message):
        import json
        if not self.alive():
            raise self._died()
        try:
            self.process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except (OSError, ValueError):   # [Errno 22] / broken pipe: it died between the check and the write
            raise self._died() from None

    def _reply(self, rid, started=None):
        import queue
        cancel_sent = False
        while True:
            try:
                reply = self.replies.get(timeout=0.1)
            except queue.Empty:
                if rid is not None and not cancel_sent and started is not None and _CANCELS[0] != started:
                    try:
                        self._send({"op": "cancel", "id": rid})
                    except (OSError, _WorkerDied):
                        pass   # the reply loop sees the end of the process next
                    cancel_sent = True
                continue
            if reply is None:
                raise self._died()
            if "log" in reply:   # the process says what it is doing (loading the model, capturing CUDA graphs)
                print(f"🔊 Local Halgakos voice: {reply['log']}")
                continue
            if rid is None or reply.get("id") == rid:
                return reply

    def speak_to(self, text, path):
        """Speak ``text`` into the WAV file ``path``; the length of the audio in seconds."""
        self.next_id += 1
        rid = self.next_id
        self._send({"op": "speak", "id": rid, "text": text, "out": os.path.abspath(path), "model": self.model_id,
                    "ref": self.reference, "max_new_tokens": frame_cap(text), "fallback_language": _LAST_LANGUAGE[0]})
        reply = self._reply(rid, _SPEAKING[0])
        if reply.get("cancelled"):
            raise Cancelled(_CANCELS[1])
        if not reply.get("ok"):
            raise RuntimeError(f"GPU voice: {reply.get('error') or 'failed'}")
        self.last_language = str(reply.get("language") or "")
        return float(reply.get("seconds") or 0.0)

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass


_GPU_FAILED = []   # why the GPU voice process could not start this run (then the processor reads)


def _gpu_voice_usable() -> bool:
    try:
        return not _GPU_FAILED and setup.gpu_ready() and bool(setup.nvidia_gpu())
    except Exception:
        return False


def _new_voice(model_id, reference):
    """The GPU voice process when the GPU engine is downloaded, else this process (the processor, or the card
    through qwen-tts). The GPU engine is downloaded when the reader's offer is accepted (``tts_voice_setup.gpu_offer``)
    or by "Install and read"."""
    if _gpu_voice_usable():
        try:
            voice = _WorkerVoice(model_id, reference)
            print(f"🔊 Local Halgakos voice: speaking on {voice.device} (faster-qwen3-tts, its own process)")
            return voice
        except Exception as exc:
            _GPU_FAILED.append(str(exc))
            print(f"🔊 Local Halgakos voice: the GPU voice could not start ({exc}); the processor reads.")
    print("🔊 Local Halgakos voice: loading the voice on the processor (the first clip takes about half a minute)")
    return _Voice(model_id, reference)


def _close(voice):
    close = getattr(voice, "close", None)
    if close is not None:
        close()


def _voice(model_id, factory=None):
    voice = _VOICES.get(model_id)
    if voice is not None and hasattr(voice, "alive") and not voice.alive():
        print(f"🔊 Local Halgakos voice: {voice._died()}; starting it again")
        _VOICES.pop(model_id, None)   # a dead GPU process must not stay cached (every clip failed with Errno 22)
        voice = None
    if voice is not None and factory is None and not getattr(voice, "fast", False) and _gpu_voice_usable():
        voice = None             # the GPU engine finished downloading while the processor read: switch to it
    if voice is None:
        assets = setup.local_voice_assets()
        if assets is None:
            raise RuntimeError("The local Halgakos voice clip (local_voice/halgakos.wav) is not in this build.")
        for old in _VOICES.values():
            _close(old)
        _VOICES.clear()          # one model in memory at a time
        voice = (factory or _new_voice)(model_id, assets[0])
        _VOICES[model_id] = voice
    return voice


def write_wav(path, samples, rate):
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with wave.open(tmp, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(rate))
        out.writeframes(pcm.tobytes())
    os.replace(tmp, path)
    return path


def _has_letters(text) -> bool:
    return any(ch.isalpha() for ch in str(text or ""))


def _speak(speaker, text, output_path):
    if hasattr(speaker, "speak_to"):
        return speaker.speak_to(text, output_path), output_path, None, None
    samples, rate = speaker.speak(text)
    return len(samples) / max(1, rate), None, samples, rate


def _drop(model_id, speaker):
    if _VOICES.get(model_id) is speaker:
        _VOICES.pop(model_id, None)
    try:
        _close(speaker)
    except Exception:
        pass


def synthesize(text, output_path, model_id=setup.LOCAL_DEFAULT_MODEL, voice=setup.LOCAL_VOICE, audio_format="wav",
               factory=None):
    """Speak ``text`` with the local Halgakos voice into ``output_path`` (always WAV: ``audio_format`` is
    accepted for the dispatch's signature). Loads the model on first use (tens of seconds)."""
    if voice and str(voice).strip().lower() not in (setup.LOCAL_VOICE, ""):
        raise RuntimeError(f"The local voice only speaks as {setup.LOCAL_VOICE!r}, not {voice!r}.")
    if not model_installed(model_id) and factory is None:
        raise RuntimeError(f"The local voice model {model_id} is not downloaded: start read-aloud in the reader and "
                           "choose \"Install the local Halgakos voice\".")
    token = _CANCELS[0]
    with _LOCK, _AllCores():
        _check_cancelled(token)   # stopped while it waited for the model
        started = time.time()
        _SPEAKING[0] = token
        try:
            speaker = _voice(model_id, factory)
            try:
                seconds, path, samples, rate = _speak(speaker, text, output_path)
            except _WorkerDied as exc:
                _check_cancelled(token)
                print(f"🔊 Local Halgakos voice: {exc}; starting it again")
                _drop(model_id, speaker)
                speaker = _voice(model_id, factory)
                try:
                    seconds, path, samples, rate = _speak(speaker, text, output_path)
                except _WorkerDied as again:
                    _drop(model_id, speaker)
                    _GPU_FAILED.append(str(again))   # the next clips read on the processor
                    print(f"🔊 Local Halgakos voice: the GPU voice process ended again; the processor reads the "
                          f"next clips. {again}")
                    raise RuntimeError(f"The GPU voice process ended twice: {again}") from None
        finally:
            _SPEAKING[0] = None
    if _has_letters(text):   # a letterless clip ("001") speaks the language of the clips around it
        spoken = getattr(speaker, "last_language", "") or ""
        if spoken and spoken != "Auto":
            _LAST_LANGUAGE[0] = spoken
    if path is None:
        path = write_wav(output_path, samples, rate)
    try:
        taken = time.time() - started
        language = getattr(speaker, "last_language", "") or "?"
        where = getattr(speaker, "device", "") or "?"
        print(f"🔊 Local Halgakos voice: {len(text):,} chars in {language} on {where} -> {seconds:.1f} s of audio "
              f"in {taken:.1f} s ({_rate(seconds, taken)})")
    except Exception:   # a console that cannot print the emoji must not cost the clip
        pass
    return path


def unload():
    with _LOCK:
        for voice in _VOICES.values():
            _close(voice)
        _VOICES.clear()
