"""Whisper inside the app, for phones, which cannot start KoboldCpp: whisper.cpp through pywhispercpp's binding
(``mobile/ci/wheels/recipes/pywhispercpp``).

``koboldpull`` owns the model files (the same ones KoboldCpp uses, the same question before a download) and who may
transcribe when; this module loads one model, keeps it for the next part and answers like KoboldCpp's
``/v1/audio/transcriptions``: ``{"language", "segments": [{"start", "end", "text"}]}`` with seconds. The binding is used
directly, without ``pywhispercpp.model`` (which downloads models itself).
"""
from __future__ import annotations

import atexit
import importlib
import importlib.util
import os
import sys
import threading
import time
import wave
from typing import Any, Callable, Dict, Optional

import runtime_packages

MODULE = "_pywhispercpp"
#: The same module built for CPUs with dotprod and half floats (arm64 phones only): several times faster.
FAST_MODULE = "_pywhispercpp_fast"
THREADS = 4   # more would put Whisper on a phone's slow cores, which the fast ones then wait for
_REPORT_SECONDS = 15

_lock = threading.RLock()
_loaded: Dict[str, Any] = {"path": "", "context": None, "binding": None}
_make_room: list[Optional[Callable[[], Any]]] = [None]


class WhisperError(RuntimeError):
    """The model or the audio could not be used."""


class WhisperStopped(WhisperError):
    """Stop was pressed."""


def available() -> bool:
    """This is a phone and its app has the engine."""
    return runtime_packages.on_phone() and importlib.util.find_spec(MODULE) is not None


def _fast_cpu() -> bool:
    """The CPU has the instructions :data:`FAST_MODULE` is built with; running it on another one ends the app."""
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        if sys.platform == "ios":
            def has(feature: str) -> bool:
                value, size = ctypes.c_int(0), ctypes.c_size_t(4)
                name = f"hw.optional.arm.{feature}".encode()
                return libc.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0) == 0 and value.value == 1
            return has("FEAT_DotProd") and has("FEAT_FP16")
        libc.getauxval.argtypes, libc.getauxval.restype = [ctypes.c_ulong], ctypes.c_ulong
        needed = 1 << 10 | 1 << 20   # HWCAP_ASIMDHP, HWCAP_ASIMDDP
        return libc.getauxval(16) & needed == needed   # AT_HWCAP
    except (AttributeError, OSError, ValueError, TypeError):
        return False


def binding() -> Any:
    """The extension module that suits this CPU."""
    if _loaded["binding"] is None:
        name = FAST_MODULE if importlib.util.find_spec(FAST_MODULE) is not None and _fast_cpu() else MODULE
        engine = _loaded["binding"] = importlib.import_module(name)
        engine.whisper_log_set(lambda _level, _text: None)
        atexit.register(engine.whisper_log_set, None)   # it outlives Python and would end the program with a crash
    return _loaded["binding"]


def describe() -> str:
    """Which module runs and what the CPU build uses (the app's self-test)."""
    engine = binding()
    return f"{engine.__name__}: {engine.whisper_print_system_info()}"


def set_make_room(callback: Optional[Callable[[], Any]]) -> None:
    """``callback()`` frees the app's own large memory (its translation model) when Whisper needs the room."""
    _make_room[0] = callback


def _free_memory() -> int:
    """Bytes the app can still take, 0 when the system does not say."""
    try:
        if sys.platform == "ios":
            import ctypes
            free = ctypes.CDLL(None).os_proc_available_memory
            free.restype = ctypes.c_size_t
            return int(free())
        with open("/proc/meminfo", encoding="ascii") as source:
            return next((int(line.split()[1]) * 1024 for line in source if line.startswith("MemAvailable:")), 0)
    except (AttributeError, OSError, ValueError):
        return 0


def _check_memory(path: str) -> None:
    """Refuse a model the phone has no room for: the system would end the app in the middle of the run."""
    needed, free = int(os.path.getsize(path) * 1.5) + 200_000_000, _free_memory()
    if 0 < free < needed and _make_room[0]:
        _make_room[0]()
        free = _free_memory()
    if 0 < free < needed:
        raise WhisperError(f"Not enough free memory for {os.path.basename(path)}: it needs about {needed / 1e9:.1f} GB and "
                           f"{free / 1e9:.1f} GB is free. Close other apps, or choose a smaller Whisper model in "
                           "Transcription Keys.")


def unload(wait: bool = True) -> bool:
    """Free the model's memory; the next transcription loads it again. A part that is being transcribed is waited for
    (minutes); without ``wait`` the answer is False then and nothing is freed."""
    if not _lock.acquire(blocking=wait):
        return False
    try:
        context, _loaded["context"], _loaded["path"] = _loaded["context"], None, ""
        if context is not None:
            _loaded["binding"].whisper_free(context)
        return True
    finally:
        _lock.release()


def _load(path: str) -> Any:
    if _loaded["context"] is None or _loaded["path"] != path:
        unload()
        _check_memory(path)
        engine = binding()
        options = engine.whisper_context_default_params()
        options.use_gpu = False
        context = engine.whisper_init_from_file_with_params(path, options)
        if not context:
            raise WhisperError(f"Whisper could not load {os.path.basename(path)}.")
        _loaded.update(context=context, path=path)
    return _loaded["context"]


def _samples(path: str) -> Any:
    """The WAV ``video_media`` extracts (16 kHz, mono, 16 bits) as Whisper takes it."""
    import numpy
    with wave.open(path, "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise WhisperError(f"{os.path.basename(path)} is not 16 kHz mono sound.")
        data = source.readframes(source.getnframes())
    return numpy.frombuffer(data, dtype="<i2").astype("float32") / 32768.0


def transcribe(model: str, path: str, *, language: str = "", hint: str = "",
               should_stop: Optional[Callable[[], bool]] = None,
               progress: Optional[Callable[[str], None]] = None,
               heard: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """The speech in the WAV ``path`` with the Whisper file ``model``. ``language``: a code, "" to detect it; ``hint``:
    Whisper's prompt (names and terms); ``heard(segment)`` is told each segment as soon as Whisper has it."""
    stopped = [False]

    def go_on(*_args: Any) -> bool:
        stopped[0] = stopped[0] or bool(should_stop and should_stop())
        return not stopped[0]

    with _lock:
        engine, samples = binding(), _samples(path)
        if not len(samples):
            return {"language": language, "segments": []}
        context = _load(model)
        if not go_on():
            raise WhisperStopped("Transcription stopped.")
        options = engine.whisper_full_default_params(engine.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY)
        options.n_threads = max(1, min(THREADS, os.cpu_count() or 1))
        options.language = language or "auto"
        options.initial_prompt = hint
        options.no_context = True
        options.suppress_nst = True
        options.print_progress = options.print_realtime = options.print_timestamps = options.print_special = False
        said = [time.monotonic()]

        def report(percent: int) -> None:
            if progress and time.monotonic() - said[0] >= _REPORT_SECONDS:
                said[0] = time.monotonic()
                progress(f"{percent}%")

        def segment(number: int) -> Dict[str, Any]:
            return {"start": engine.whisper_full_get_segment_t0(context, number) / 100,
                    "end": engine.whisper_full_get_segment_t1(context, number) / 100,
                    "text": _text(engine.whisper_full_get_segment_text(context, number))}

        def tell(_context: Any, new: int) -> None:
            total = engine.whisper_full_n_segments(context)
            for number in range(total - new, total):
                heard(segment(number))

        options.set_progress_callback(report)
        if heard:
            options.set_new_segment_callback(tell)
        options.set_encoder_begin_callback(go_on)
        options.set_abort_callback(lambda: not go_on())
        code = engine.whisper_full(context, options, samples, len(samples))
        if stopped[0]:
            raise WhisperStopped("Transcription stopped.")
        if code:
            raise WhisperError(f"Whisper failed on {os.path.basename(path)} (code {code}).")
        segments = [segment(number) for number in range(engine.whisper_full_n_segments(context))]
        return {"language": engine.whisper_lang_str(engine.whisper_full_lang_id(context)), "segments": segments}


def _text(value: Any) -> str:
    """A segment can end inside a character of several bytes."""
    return value.decode("utf-8", errors="ignore") if isinstance(value, bytes) else str(value or "")
