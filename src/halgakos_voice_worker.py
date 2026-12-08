"""The local Halgakos voice on an NVIDIA graphics card, in a process of its own.

faster-qwen3-tts (the Halgakos AI engine: CUDA graphs, live speed) needs transformers 5 and CUDA PyTorch; the app has
transformers 4 (manga OCR pins) and, in most builds and source runs, CPU PyTorch. So the voice runs here, in a process
that takes those packages from the GPU folder (``tts_voice_setup.gpu_dir``) ahead of the app's own, including in a
compiled build, whose bundled modules would otherwise win (a meta-path finder goes first).

Started by ``halgakos_local_voice`` as ``python halgakos_voice_worker.py <gpu dir> <engine dir>`` (source runs) or
``<exe> --halgakos-voice-worker <gpu dir> <engine dir>`` (compiled builds; translator_gui dispatches it before any GUI
import). Protocol, one JSON object per line: in ``{"op": "speak", "id", "text", "out", "model", "ref",
"max_new_tokens", "fallback_language"}`` / ``{"op": "cancel", "id"}``; out ``{"ready": true, "device"}`` once, then
``{"log"}`` lines and ``{"id", "ok": true, "seconds", "language"}`` / ``{"id", "error", "cancelled"}``. Everything else the libraries print goes to stderr.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import queue
import sys
import threading
import time

WORKER_FLAG = "--halgakos-voice-worker"


class _PreferFolders(importlib.abc.MetaPathFinder):
    """Import ``names`` (and their submodules) from ``folders`` before anything else, the frozen importer included."""

    def __init__(self, folders, names):
        self.folders = [f for f in folders if f and os.path.isdir(f)]
        self.names = set(names)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] not in self.names:
            return None
        search = list(path) if path is not None and "." in fullname else self.folders
        return importlib.machinery.PathFinder.find_spec(fullname, search)


def _prefer(gpu_dir, engine_dir):
    import tts_voice_setup as setup
    sys.meta_path.insert(0, _PreferFolders([gpu_dir], setup.GPU_PREFERRED))
    sys.path[0:0] = [gpu_dir]
    if engine_dir and os.path.isdir(engine_dir):
        sys.path.append(engine_dir)   # librosa, sox, onnxruntime... (the CPU engine's download)
    importlib.invalidate_caches()


def _send(stream, message):
    stream.write(json.dumps(message) + "\n")
    stream.flush()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == WORKER_FLAG:
        argv = argv[1:]
    gpu_dir, engine_dir = (argv + ["", ""])[:2]
    # the protocol keeps the real stdout (fd 1); anything printed (progress bars, warnings) goes to stderr (fd 2). A
    # windowed build may start with sys.stdin / stdout / stderr set to None, so the descriptors are used directly.
    # The protocol's input moves to a private copy and fd 0 becomes NUL: on Windows a thread blocked reading a pipe
    # blocks every other call on that pipe, and the model loader asks stdin whether it is a terminal (isatty), which
    # then hung forever while the reader thread waited for the next request.
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    proto_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
    nul = os.open(os.devnull, os.O_RDWR)
    os.dup2(nul, 0)
    os.dup2(2, 1)
    if sys.stderr is None:
        sys.stderr = os.fdopen(2, "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stdout = sys.stderr
    sys.stdin = os.fdopen(nul, "r", encoding="utf-8")
    try:
        _prefer(gpu_dir, engine_dir)
        import halgakos_local_voice as voice
        voice._import_sox_quietly()
        import torch
        from faster_qwen3_tts import FasterQwen3TTS
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is not available to PyTorch {torch.__version__}")
        device = torch.cuda.get_device_name(0)
    except Exception as exc:
        _send(proto, {"fatal": f"{type(exc).__name__}: {exc}"})
        return 1
    _send(proto, {"ready": True, "device": device, "torch": torch.__version__})

    requests, cancelled = queue.Queue(), set()

    def read():
        for line in proto_in:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("op") == "cancel":
                cancelled.add(message.get("id"))
            else:
                requests.put(message)
        requests.put(None)

    threading.Thread(target=read, name="voice-worker-stdin", daemon=True).start()
    models = {}
    while True:
        message = requests.get()
        if message is None:
            return 0
        rid = message.get("id")
        try:
            model_id = message["model"]
            entry = models.get(model_id)
            if entry is None:
                models.clear()
                loading = time.time()
                _send(proto, {"log": f"loading {model_id} on {device} (once per run)"})
                model = FasterQwen3TTS.from_pretrained(model_id)
                try:
                    languages = list(model.model.get_supported_languages() or [])
                except Exception:
                    languages = []
                prompt = model.model.create_voice_clone_prompt(ref_audio=message["ref"], ref_text="",
                                                               x_vector_only_mode=True)
                entry = models[model_id] = (model, prompt, languages)
                _send(proto, {"log": f"{model_id} loaded on {device} in {time.time() - loading:.1f} s; the first "
                                     "clip captures CUDA graphs (a few seconds more)"})
            model, prompt, languages = entry
            text = message["text"]
            language = voice.speech_language(text, languages, message.get("fallback_language"))
            pieces, rate = [], 24000
            for audio, rate, _timing in model.generate_voice_clone_streaming(
                    text=text, language=language, chunk_size=12,
                    voice_clone_prompt=prompt, max_new_tokens=int(message.get("max_new_tokens") or 2048)):
                if rid in cancelled:
                    raise voice.Cancelled("cancelled")
                pieces.append(voice._mono(audio))
            import numpy as np
            samples = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
            voice.write_wav(message["out"], samples, rate)
            _send(proto, {"id": rid, "ok": True, "seconds": len(samples) / max(1, int(rate)), "language": language})
        except Exception as exc:
            if type(exc).__name__ != "Cancelled":
                import traceback
                traceback.print_exc()   # stderr: the parent keeps its tail for the error it shows
            _send(proto, {"id": rid, "error": f"{exc}", "cancelled": type(exc).__name__ == "Cancelled"})
        finally:
            cancelled.discard(rid)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    raise SystemExit(main())
