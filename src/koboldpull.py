"""``koboldpull/``: local voice (text-to-speech), image generation and transcription through a managed KoboldCpp.

KoboldCpp (github.com/LostRuins/koboldcpp) is one self-contained program for Windows, Linux and macOS that runs GGUF
voice models (Kokoro, Qwen3-TTS, OuteTTS, Parler, Dia), image models (Stable Diffusion / SDXL GGUF) and Whisper with
an OpenAI-compatible server. This module does for it what ``ollamapull`` does for Ollama:

* downloads the right KoboldCpp build for this computer into ``<models>/koboldcpp/bin/<version>/`` (the CUDA build
  with an NVIDIA card, otherwise the small no-CUDA one; Apple Silicon on macOS);
* downloads the model named after the prefix from Hugging Face into ``<models>/koboldcpp/models/``, with the
  companion file a voice model needs (Qwen3-TTS's audio tokenizer, OuteTTS's WavTokenizer);
* asks before every download, naming each file and its size (:func:`set_confirm`; a "No" stands for this run);
* starts one KoboldCpp server on 127.0.0.1 for the loaded voice and/or image model and restarts it when another
  model is needed.

Model names: ``koboldpull/hf.co/<user>/<repo>/<file.gguf>`` (one file) or ``koboldpull/hf.co/<user>/<repo>:<QUANT>``
(the repository's one GGUF with that quant in its name). ``hf.co/`` may be left out. Transcription (kind ``stt``) also
takes the names in :data:`STT_MODELS` (``koboldpull/whisper-large-v3-turbo``).

A phone cannot start KoboldCpp. It uses one on the user's PC (``KOBOLDPULL_BASE_URL``); without that, transcription runs
inside the app with the same Whisper files (:func:`on_device`, :func:`transcribe_here`; ``whisper_on_device``).
"""
from __future__ import annotations

import atexit
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

import runtime_packages

PREFIX = "koboldpull/"
DEFAULT_PORT = 5011            # KoboldCpp's own default 5001 is left to a KoboldCpp the user runs themself
_RELEASE_URL = "https://api.github.com/repos/LostRuins/koboldcpp/releases/latest"
_HF = "https://huggingface.co"
_START_SECONDS = 900           # loading a several-GB model from a slow disk
_REPORT_SECONDS = 15

#: the file a voice model needs beside it: (pattern on the model file name, repository, file, KoboldCpp flag)
COMPANIONS = (
    (re.compile(r"qwen3[-_]?tts(?!.*tokenizer)", re.I), "koboldcpp/tts", "qwen3-tts-tokenizer-q8_0.gguf",
     "--ttswavtokenizer"),
    (re.compile(r"outetts", re.I), "koboldcpp/tts", "WavTokenizer-Large-75-Q4_0.gguf", "--ttswavtokenizer"),
)
#: transcription: Whisper files of whisper.cpp, pinned (name: file, size, SHA-256)
STT_REPO = "ggerganov/whisper.cpp"
STT_MODELS = {
    "whisper-large-v3-turbo": ("ggml-large-v3-turbo-q5_0.bin", 574041195,
                               "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"),
    "whisper-large-v3": ("ggml-large-v3-q5_0.bin", 1081140203,
                         "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1"),
    "whisper-medium": ("ggml-medium-q5_0.bin", 539212467,
                       "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f"),
    "whisper-small": ("ggml-small-q5_1.bin", 190085487,
                      "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb"),
    "whisper-base": ("ggml-base-q5_1.bin", 59707625,
                     "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"),
    "whisper-tiny": ("ggml-tiny-q5_1.bin", 32152673,
                     "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7"),
}
#: the first KoboldCpp that gives Whisper's segment times (1.126.2 answers with the text alone)
STT_VERSION = (1, 127)
_KIND_NAMES = {"tts": "Voice", "image": "Image", "stt": "Transcription"}
_NOT_MODELS = re.compile(r"(mmproj|tokenizer|wavtokenizer|vae|clip|t5xxl)", re.I)
_SPLIT_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)

_lock = threading.RLock()
_server: dict[str, Any] = {"proc": None, "config": None, "port": 0, "log": None, "binary": None}
_declined: set = set()
_confirm: list = [None]
#: transcription: the saved "runs on" setting, this run's answer to the GPU question ("closed" when its dialog was
#: closed), and who asks it
_stt: dict[str, Any] = {"device": "ask", "answer": "", "ask": None}
_stt_turn = threading.Lock()   # KoboldCpp transcribes one part at a time


class KoboldPullError(RuntimeError):
    """A koboldpull/ setup or request failure the user can act on."""


class KoboldPullCancelled(KoboldPullError):
    """The request was stopped, or a download was declined."""


class KoboldPullUseApi(KoboldPullError):
    """The GPU question was answered with "Use an API key instead"."""


# ---------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------

_PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
_NAME_RE = re.compile(rf"^(?:hf\.co/|huggingface\.co/)?({_PART})/({_PART})(?:/(.+\.(?:gguf|safetensors|bin))|:([A-Za-z0-9][A-Za-z0-9._-]{{0,63}}))$",
                      re.I)


def is_koboldpull(model: Any) -> bool:
    return str(model or "").strip().lower().startswith(PREFIX)


def parse_model(model: Any) -> tuple[str, str, str]:
    """``(repo, file, quant)`` of a ``koboldpull/`` model; one of ``file`` / ``quant`` is ''."""
    text = str(model or "").strip()
    if text.lower().startswith(PREFIX):
        text = text[len(PREFIX):]
    if text.lower() in STT_MODELS:
        return STT_REPO, STT_MODELS[text.lower()][0], ""
    match = _NAME_RE.match(text)
    if not match or ".." in (match.group(3) or ""):
        raise KoboldPullError(
            f"'{PREFIX}{text}' is not a KoboldCpp model name. Use {PREFIX}hf.co/<user>/<repo>/<file.gguf> or "
            f"{PREFIX}hf.co/<user>/<repo>:<QUANT> (Search Hugging Face's \"Use with KoboldCpp\" fills it in).")
    return f"{match.group(1)}/{match.group(2)}", match.group(3) or "", match.group(4) or ""


def model_name(repo: str, file: str) -> str:
    """The ``koboldpull/`` name of one Hugging Face file."""
    return f"{PREFIX}hf.co/{repo}/{file}"


def companion_for(file: str) -> Optional[tuple[str, str, str]]:
    """``(repo, file, flag)`` of the file a voice model needs beside it, or None."""
    name = os.path.basename(file)
    for pattern, repo, companion, flag in COMPANIONS:
        if pattern.search(name) and name.lower() != companion.lower():
            return repo, companion, flag
    return None


# ---------------------------------------------------------------------------------------------
# Folders, downloads and the question before them
# ---------------------------------------------------------------------------------------------

def root_dir() -> Path:
    """``<models>/koboldcpp`` beside the manga models (RT-DETR's ``models`` folder), like the voice engine."""
    try:
        import manga_models
        root = manga_models.cache_dir("BUBBLE_CACHE_DIR")
    except Exception:
        root = "models"
    return Path(os.path.abspath(os.path.expanduser(root))) / "koboldcpp"


def set_confirm(callback: Optional[Callable[[str, str], bool]]) -> None:
    """``callback(title, text) -> bool`` asks the user before a download (the desktop app registers a dialog).
    Without one (command line), downloads go ahead and their sizes are printed first."""
    _confirm[0] = callback


def _size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def _ask(items: list[dict[str, Any]], what: str, who: str = "KoboldCpp") -> None:
    """Ask once for everything ``what`` needs to download; a "No" is remembered for this run."""
    key = tuple(sorted(item["target"] for item in items))
    if key in _declined:
        raise KoboldPullCancelled(f"{who}: the download for {what} was declined (restart to be asked again).")
    total = sum(item["size"] for item in items)
    lines = "\n".join(f"  • {item['label']}: {_size(item['size'])} ({item['source']})" for item in items)
    text = (f"{what} needs a one-time download of {_size(total)}:\n\n{lines}\n\n"
            f"Into: {root_dir()}\n\nDownload now?")
    callback = _confirm[0]
    if callback is None:
        print(f"⬇️ {who}: {text.replace(chr(10) + chr(10), chr(10))}")
        return
    if not callback(f"{who} download", text):
        _declined.add(key)
        raise KoboldPullCancelled(f"{who}: the download for {what} was declined.")


def _http(url: str, timeout: float = 60, stream: bool = False, *, who: str = "KoboldCpp", error=None):
    import requests
    response = requests.get(url, headers={"User-Agent": "Glossarion"}, timeout=timeout, stream=stream)
    if response.status_code >= 400:
        raise (error or KoboldPullError)(f"{who}: {url} answered HTTP {response.status_code}.")
    return response


def _eta(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def _download(item: dict[str, Any], progress: Callable[[str], None],
              should_stop: Optional[Callable[[], bool]], *, who: str = "KoboldCpp", error=None,
              cancelled=None) -> None:
    """Fetch one file to ``<target>.part`` with MB / % / speed / ETA lines, check its SHA-256, then move it in place.
    ``who`` / ``error`` / ``cancelled``: the caller's name and exception classes (``chrome_for_testing`` reuses it)."""
    error = error or KoboldPullError
    cancelled = cancelled or KoboldPullCancelled
    import hashlib
    target = Path(item["target"])
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    done, size, started, reported = 0, item["size"], time.time(), 0.0
    progress(f"Downloading {item['label']} ({_size(size)}) from {item['source']}...")
    with _http(item["url"], timeout=120, stream=True, who=who, error=error) as response, open(part, "wb") as out:
        for block in response.iter_content(1 << 20):
            if should_stop and should_stop():
                out.close()
                part.unlink(missing_ok=True)
                raise cancelled(f"{who}: download of {item['label']} stopped.")
            out.write(block)
            digest.update(block)
            done += len(block)
            now = time.time()
            if now - reported >= 2 or done >= size:
                reported = now
                speed = done / max(now - started, 1e-6)
                left = (size - done) / speed if speed and size > done else 0
                percent = f"{done * 100 / size:.0f}%" if size else ""
                progress(f"  {item['label']}: {done / 1e6:,.0f} / {size / 1e6:,.0f} MB {percent} "
                         f"({speed / 1e6:.1f} MB/s, {_eta(left)} left)")
    if item.get("sha256") and digest.hexdigest() != item["sha256"].lower():
        part.unlink(missing_ok=True)
        raise error(f"{who}: {item['label']} did not match its published checksum; try again.")
    os.replace(part, target)


# ---------------------------------------------------------------------------------------------
# The KoboldCpp program
# ---------------------------------------------------------------------------------------------

def _nvidia() -> bool:
    if sys.platform.startswith("win"):
        try:
            import tts_voice_setup
            return bool(tts_voice_setup.nvidia_gpu())
        except Exception:
            return False
    return sys.platform.startswith("linux") and os.path.exists("/proc/driver/nvidia/version")


def gpu_name() -> str:
    """The NVIDIA card's name, or '' without one."""
    if not _nvidia():
        return ""
    if sys.platform.startswith("win"):
        import tts_voice_setup
        return tts_voice_setup.nvidia_gpu()
    for info in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        try:
            found = re.search(r"^Model:\s*(.+)$", info.read_text("utf-8", "replace"), re.M)
        except OSError:
            continue
        if found:
            return found.group(1).strip()
    return "NVIDIA GPU"


def asset_name(cuda: Optional[bool] = None) -> str:
    """The KoboldCpp release file for this computer; ``cuda``: the GPU build or not (None: with an NVIDIA card)."""
    import platform
    machine = (platform.machine() or "").lower()
    cuda = _nvidia() if cuda is None else cuda
    if sys.platform.startswith("win") and machine in ("amd64", "x86_64"):
        return "koboldcpp.exe" if cuda else "koboldcpp-nocuda.exe"
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        return "koboldcpp-linux-x64" if cuda else "koboldcpp-linux-x64-nocuda"
    if sys.platform == "darwin" and machine == "arm64":
        return "koboldcpp-mac-arm64"
    raise KoboldPullError(f"KoboldCpp has no ready-made build for {sys.platform} {machine or '?'} (it ships Windows "
                          "x64, Linux x64 and Apple Silicon macOS).")


def _version(binary: Path) -> tuple:
    """``(1, 127)`` of ``.../bin/v1.127/koboldcpp.exe``; () for a folder that names no version."""
    return tuple(int(n) for n in re.findall(r"\d+", binary.parent.name))


def installed_binary(name: str = "", oldest: tuple = ()) -> Optional[Path]:
    """The newest KoboldCpp already downloaded for this computer (the build ``name``, at least version ``oldest``),
    or None."""
    try:
        name = name or asset_name()
    except KoboldPullError:
        return None
    found = sorted((p for p in (root_dir() / "bin").glob(f"*/{name}") if _version(p) >= tuple(oldest)),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


def _binary_item(name: str = "", oldest: tuple = ()) -> Optional[dict[str, Any]]:
    """The download for KoboldCpp itself, or None when it is already here (it updates only when missing, or older than
    ``oldest``)."""
    if installed_binary(name, oldest) is not None:
        return None
    name = name or asset_name()
    release = _http(_RELEASE_URL, timeout=30).json()
    tag = str(release.get("tag_name") or "latest")
    for asset in release.get("assets") or ():
        if asset.get("name") == name:
            digest = str(asset.get("digest") or "")
            return {"label": f"KoboldCpp {tag} ({name})", "url": asset["browser_download_url"],
                    "size": int(asset.get("size") or 0), "source": "GitHub, LostRuins/koboldcpp",
                    "target": str(root_dir() / "bin" / re.sub(r"[^A-Za-z0-9._-]", "_", tag) / name),
                    "sha256": digest.split(":", 1)[1] if digest.startswith("sha256:") else "", "binary": True}
    raise KoboldPullError(f"KoboldCpp {tag} has no {name} download.")


# ---- transcription: the GPU build or the CPU one ------------------------------------------------------------------

def set_stt_device(device: str) -> None:
    """What transcription runs on (``ask`` / ``gpu`` / ``cpu``), set when a run starts: "ask" asks again."""
    _stt.update(device=device if device in ("gpu", "cpu") else "ask", answer="")


def set_gpu_question(callback: Optional[Callable[[str, int], str]]) -> None:
    """``callback(gpu_name, download_size) -> 'gpu' | 'cpu' | 'api' | ''`` asks "Speed up transcription?" ('' when the
    dialog was closed). Without one (command line) the GPU build is used, as for voices and images."""
    _stt["ask"] = callback


def stt_build() -> str:
    """The KoboldCpp build transcription uses. Asks when an NVIDIA card is there, its build is not installed yet, and
    neither the setting nor this run has an answer."""
    if not _nvidia():
        return asset_name(False)
    choice = _stt["device"] if _stt["device"] != "ask" else _stt["answer"]
    if not choice and (installed_binary(asset_name(True), STT_VERSION) is not None or _stt["ask"] is None):
        choice = "gpu"
    if not choice:
        item = _binary_item(asset_name(True), STT_VERSION)
        choice = _stt["answer"] = _stt["ask"](gpu_name(), item["size"] if item else 0) or "closed"
    if choice == "closed":   # the parts that were waiting stop too, without another question
        raise KoboldPullCancelled("Transcription stopped: no answer to the GPU question.")
    if choice == "api":
        raise KoboldPullUseApi("Transcribe with an API key instead.")
    return asset_name(choice == "gpu")


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------

_tree_cache: dict[str, list] = {}


def _tree(repo: str) -> list[dict[str, Any]]:
    if repo not in _tree_cache:
        response = _http(f"{_HF}/api/models/{repo}/tree/main?recursive=1", timeout=30)
        _tree_cache[repo] = [f for f in response.json() if f.get("type") == "file"]
    return _tree_cache[repo]


def _model_path(repo: str, file: str) -> Path:
    return root_dir() / "models" / repo.replace("/", "__") / file


def _file_item(repo: str, entry: dict[str, Any]) -> dict[str, Any]:
    lfs = entry.get("lfs") or {}
    path = entry["path"]
    return {"label": f"{repo}/{path}", "url": f"{_HF}/{repo}/resolve/main/{path}",
            "size": int(lfs.get("size") or entry.get("size") or 0), "source": "Hugging Face",
            "target": str(_model_path(repo, path)), "sha256": str(lfs.get("oid") or "")}


def _pick(repo: str, file: str, quant: str) -> list[dict[str, Any]]:
    """The tree entries of the model (every part of a split GGUF)."""
    files = _tree(repo)
    if file:
        chosen = [f for f in files if f["path"] == file]
        if not chosen:
            raise KoboldPullError(f"KoboldCpp: {repo} has no file {file}.")
    else:
        q = quant.lower()
        chosen = [f for f in files if f["path"].lower().endswith(".gguf") and q in os.path.basename(f["path"]).lower()
                  and not _NOT_MODELS.search(os.path.basename(f["path"]))]
        firsts = [f for f in chosen if not _SPLIT_PART.search(f["path"]) or _SPLIT_PART.search(f["path"]).group(1) == "00001"]
        if not firsts:
            raise KoboldPullError(f"KoboldCpp: {repo} has no {quant} GGUF file.")
        if len(firsts) > 1:
            raise KoboldPullError(f"KoboldCpp: several {quant} files in {repo} ({', '.join(f['path'] for f in firsts)}); "
                                  "name the file instead.")
        chosen = firsts
    split = _SPLIT_PART.search(chosen[0]["path"])
    if split:
        stem = chosen[0]["path"][:split.start()]
        chosen = sorted((f for f in files if f["path"].startswith(stem) and _SPLIT_PART.search(f["path"])),
                        key=lambda f: f["path"])
    return chosen


def plan(model: str, kind: str) -> dict[str, Any]:
    """What ``model`` needs: ``{'model': path, 'companion': (flag, path) | None, 'downloads': [item, ...]}``.
    Files already downloaded are not asked for again (and need no network)."""
    repo, file, quant = parse_model(model)
    local = _model_path(repo, file) if file else None
    companion = companion_for(file) if (file and kind == "tts") else None
    if local is not None and local.is_file() and not _SPLIT_PART.search(file) and (
            companion is None or _model_path(companion[0], companion[1]).is_file()):
        return {"model": str(local), "downloads": [],
                "companion": (companion[2], str(_model_path(companion[0], companion[1]))) if companion else None}
    pinned = next((m for m in STT_MODELS.values() if repo == STT_REPO and m[0] == file), None)
    entries = [{"path": file, "size": pinned[1], "lfs": {"oid": pinned[2]}}] if pinned else _pick(repo, file, quant)
    items = [_file_item(repo, e) for e in entries]
    companion = companion_for(entries[0]["path"]) if kind == "tts" else None
    companion_out = None
    if companion:
        c_repo, c_file, flag = companion
        match = [e for e in _tree(c_repo) if e["path"] == c_file]
        if not match:
            raise KoboldPullError(f"KoboldCpp: the companion file {c_repo}/{c_file} is missing on Hugging Face.")
        items.append(_file_item(c_repo, match[0]))
        companion_out = (flag, str(_model_path(c_repo, c_file)))
    return {"model": items[0]["target"], "companion": companion_out,
            "downloads": [i for i in items if not Path(i["target"]).is_file()]}


# ---------------------------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------------------------

def _hidden() -> dict[str, Any]:
    if sys.platform.startswith("win"):
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {"start_new_session": True}


def _free_port(start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise KoboldPullError(f"KoboldCpp: no free port from {start}.")


def base_url() -> str:
    return remote_url() or f"http://127.0.0.1:{_server['port']}"


#: phones cannot run KoboldCpp: there koboldpull/ uses one on the user's PC (``KOBOLDPULL_BASE_URL``)
MOBILE_HINT = ("koboldpull/ on a phone uses KoboldCpp on your PC: start it there with the voice, image or Whisper model "
               "(koboldcpp --host 0.0.0.0 --ttsmodel ... / --sdmodel ... / --transcribemodel ...) and set its address in Settings › Local AI")


def remote_url() -> str:
    """``KOBOLDPULL_BASE_URL``: a KoboldCpp the user runs (no install, no start), or ''."""
    return os.environ.get("KOBOLDPULL_BASE_URL", "").strip().rstrip("/")


def _phone() -> bool:
    """No programs can be started here: a phone. Not ``mobile_runtime.subprocesses_available()``: that is False in every
    Flet run, and the Flet app on a computer runs KoboldCpp like the Qt app does."""
    return runtime_packages.on_phone()


# ---- transcription inside the app: phones -----------------------------------------------------------------------

def on_device() -> bool:
    """Transcription runs inside this app: a phone without the address of a KoboldCpp on a PC."""
    if not _phone() or remote_url():
        return False
    import whisper_on_device
    return whisper_on_device.available()


def stt_models() -> list[dict[str, Any]]:
    """The Whisper models with their size and whether they are downloaded, smallest first (for a settings page)."""
    rows = [{"model": PREFIX + name, "name": name, "size": size, "path": str(_model_path(STT_REPO, file)),
             "downloaded": _model_path(STT_REPO, file).is_file()} for name, (file, size, _sha256) in STT_MODELS.items()]
    return sorted(rows, key=lambda row: row["size"])


def delete_stt_model(model: str) -> bool:
    """Remove a downloaded Whisper model; False when it was not there. Refused while Whisper is transcribing here: a
    part takes minutes, and the next one would ask for the download again."""
    repo, file, _quant = parse_model(model)
    if on_device():
        import whisper_on_device
        if not whisper_on_device.unload(wait=False):
            raise KoboldPullError("Whisper is transcribing on this device. Stop the run first, then delete the file.")
    path = _model_path(repo, file)
    if not file or not path.is_file():
        return False
    path.unlink()
    return True


def transcribe_here(model: str, wav: str, *, language: str = "", hint: str = "",
                    progress: Optional[Callable[[str], None]] = None,
                    should_stop: Optional[Callable[[], bool]] = None,
                    heard: Optional[Callable[[dict[str, Any]], None]] = None) -> dict[str, Any]:
    """KoboldCpp's transcription answer from Whisper inside the app (:func:`on_device`); the model is downloaded on
    first use, after asking. ``heard(segment)``: each segment as soon as Whisper has it."""
    import whisper_on_device
    report = progress or (lambda message: print(f"🎙️ Whisper: {message}"))
    name = model[len(PREFIX):] if is_koboldpull(model) else model
    with _lock:
        need = plan(model, "stt")
        if not need["model"].lower().endswith(".bin"):
            raise KoboldPullError(f"Only Whisper .bin models transcribe on this device, not {model}. "
                                  f"Use {PREFIX}whisper-small.")
        if need["downloads"]:
            _ask(need["downloads"], f"Transcription model {name}", "Whisper")
            for item in need["downloads"]:
                _download(item, report, should_stop, who="Whisper")
    try:
        return whisper_on_device.transcribe(need["model"], wav, language=language, hint=hint, should_stop=should_stop,
                                            progress=lambda done: report(f"{name} {done}"), heard=heard)
    except whisper_on_device.WhisperStopped as exc:
        raise KoboldPullCancelled(str(exc)) from exc
    except whisper_on_device.WhisperError as exc:
        raise KoboldPullError(str(exc)) from exc


def transcription_done() -> None:
    """The audio of a file is transcribed: a phone gives the model's memory back (it may load a translation model
    next). KoboldCpp keeps running for the next file."""
    if on_device():
        import whisper_on_device
        whisper_on_device.unload()


def _voice_dir() -> str:
    """The folder of voices KoboldCpp can clone (``--ttsdir``): the bundled Halgakos clip when this build has it."""
    try:
        import tts_voice_setup
        assets = tts_voice_setup.local_voice_assets()
        return os.path.dirname(assets[0]) if assets else ""
    except Exception:
        return ""


def _command(binary: Path, config: dict[str, Any], port: int) -> list[str]:
    command = [str(binary), "--skiplauncher", "--quiet", "--host", "127.0.0.1", "--port", str(port)]
    cuda = binary.name in ("koboldcpp.exe", "koboldcpp-linux-x64")
    if cuda:
        command += ["--usecuda", "--gpulayers", "99"]
    tts = config.get("tts")
    if tts:
        command += ["--ttsmodel", tts["model"]]
        if tts.get("companion"):
            command += [tts["companion"][0], tts["companion"][1]]
        if cuda or sys.platform == "darwin":
            command.append("--ttsgpu")
        voices = _voice_dir()
        if voices:
            command += ["--ttsdir", voices]
    if config.get("image"):
        command += ["--sdmodel", config["image"]["model"]]
    if config.get("stt"):
        command += ["--transcribemodel", config["stt"]["model"]]
    return command


def _alive() -> bool:
    proc = _server.get("proc")
    return proc is not None and proc.poll() is None


def _log_tail(lines: int = 12) -> str:
    path = _server.get("log")
    try:
        return "\n".join(Path(path).read_text("utf-8", "replace").splitlines()[-lines:]) if path else ""
    except OSError:
        return ""


def _start(binary: Path, config: dict[str, Any], progress: Callable[[str], None],
           should_stop: Optional[Callable[[], bool]]) -> None:
    import requests
    if _phone():   # phones: KoboldCpp runs on the PC (KOBOLDPULL_BASE_URL)
        raise KoboldPullError(MOBILE_HINT)
    stop_server()
    port = _free_port(int(os.environ.get("KOBOLDPULL_PORT") or DEFAULT_PORT))
    log_path = root_dir() / "koboldcpp.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    loaded = ", ".join(f"{kind} {os.path.basename(c['model'])}" for kind, c in config.items() if c)
    progress(f"Starting KoboldCpp on port {port} with {loaded} (log: {log_path})...")
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    try:
        proc = subprocess.Popen(_command(binary, config, port), stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=str(binary.parent), **_hidden())
    finally:
        log.close()
    _server.update(proc=proc, config=config, port=port, log=str(log_path), binary=str(binary))
    started = reported = time.time()
    while True:
        if should_stop and should_stop():
            stop_server()
            raise KoboldPullCancelled("KoboldCpp: stopped while the model was loading.")
        if proc.poll() is not None:
            _server.update(proc=None, config=None)
            raise KoboldPullError(f"KoboldCpp exited while loading (code {proc.returncode}). Last lines of its log:\n"
                                  f"{_log_tail()}")
        try:
            if requests.get(f"{base_url()}/api/extra/version", timeout=2).ok:
                progress(f"KoboldCpp is ready ({time.time() - started:.0f}s).")
                return
        except requests.RequestException:
            pass
        now = time.time()
        if now - started > _START_SECONDS:
            stop_server()
            raise KoboldPullError(f"KoboldCpp did not finish loading in {_START_SECONDS // 60} minutes.\n{_log_tail()}")
        if now - reported >= _REPORT_SECONDS:
            reported = now
            progress(f"KoboldCpp is still loading the model ({now - started:.0f}s)...")
        time.sleep(1)


def stop_server() -> bool:
    """Stop the managed KoboldCpp (the app's exit does this too)."""
    proc = _server.get("proc")
    _server.update(proc=None, config=None)
    if proc is None or _phone():
        return False
    # KoboldCpp is a one-file bundle: its launcher starts the real server as a child, which outlives a plain
    # terminate() of the launcher (found live: each leftover held ~2 GB). End the whole tree.
    if sys.platform.startswith("win"):
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, **_hidden())
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGTERM)   # started in its own session (_hidden)
        except OSError:
            proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    return True


atexit.register(stop_server)


def ensure_ready(model: str, kind: str, *, progress: Optional[Callable[[str], None]] = None,
                 should_stop: Optional[Callable[[], bool]] = None) -> str:
    """Install KoboldCpp and ``model`` when missing (asking first), and serve it as the ``kind`` ('tts' / 'image' /
    'stt') model; the other kinds stay loaded unless this one needs another build. Returns the server's base URL."""
    if kind not in _KIND_NAMES:
        raise KoboldPullError(f"KoboldCpp: unknown model kind {kind!r}.")
    repo, file, _quant = parse_model(model)
    if kind != "stt" and (repo == STT_REPO or file.lower().endswith(".bin")):
        raise KoboldPullError(f"{model} is a Whisper model: it only transcribes audio (Transcription Keys).")
    remote = remote_url()
    if remote:  # a KoboldCpp the user runs themself (their PC, for the phone): it serves what it was started with
        return remote
    if _phone():
        raise KoboldPullError(MOBILE_HINT)
    report = progress or (lambda message: print(f"🐉 KoboldCpp: {message}"))
    with _lock:
        build = (stt_build(), STT_VERSION) if kind == "stt" else ()   # it asks before anything is downloaded
        need = plan(model, kind)
        if kind == "stt" and not need["model"].lower().endswith(".bin"):
            raise KoboldPullError(f"KoboldCpp gives subtitle times only for Whisper .bin models, not {model}. "
                                  f"Use {PREFIX}whisper-large-v3-turbo.")
        downloads = list(need["downloads"])
        binary_item = _binary_item(*build)
        if binary_item:
            downloads.insert(0, binary_item)
        if downloads:
            _ask(downloads, f"{_KIND_NAMES[kind]} model {model[len(PREFIX):] if is_koboldpull(model) else model}")
            for item in downloads:
                _download(item, report, should_stop)
                if item.get("binary") and not sys.platform.startswith("win"):
                    os.chmod(item["target"], 0o755)
        binary = installed_binary(*build)
        if binary is None:
            raise KoboldPullError("KoboldCpp is not installed.")
        wanted = {"model": need["model"], "companion": need["companion"]}
        if build:
            wanted["build"] = str(binary)
        config = dict(_server.get("config") or {})
        if _alive() and config.get(kind) == wanted:
            return base_url()
        if _server.get("binary") not in (None, str(binary)):
            config = {}   # another build: it serves only this model, the others load again when they are needed
        config[kind] = wanted
        _start(binary, config, report, should_stop)
        return base_url()


# ---------------------------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------------------------

def _language(text: str) -> str:
    """The language code KoboldCpp passes to the voice model, from the script of ``text``."""
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    if re.search(r"[가-힯ᄀ-ᇿ]", text):
        return "ko"
    if re.search(r"[一-鿿]", text):
        return "zh"
    return "en"


def speech(model: str, text: str, output_path: str, *, voice: str = "", instructions: str = "",
           progress: Optional[Callable[[str], None]] = None,
           should_stop: Optional[Callable[[], bool]] = None, timeout: Optional[float] = 600) -> str:
    """Speak ``text`` with the ``koboldpull/`` voice model into ``output_path`` (WAV). ``voice``: a KoboldCpp voice
    name (a clip in the voice folder such as ``halgakos``, or a model's own speaker); ``instructions``: the
    speaking-style text models with style control take (Qwen3-TTS VoiceDesign / CustomVoice)."""
    import requests
    url = ensure_ready(model, "tts", progress=progress, should_stop=should_stop)
    if not voice and _voice_dir() and re.search(r"qwen3[-_]?tts.*base", model, re.I):
        voice = "halgakos.wav"   # the clip in the --ttsdir folder: a cloning model speaks in the Halgakos voice
    # other models (Kokoro, OuteTTS ...): '' is KoboldCpp's first built-in voice, not a random hashed one
    payload = {"input": text, "voice": voice, "response_format": "wav", "language": _language(text)}
    if instructions:
        payload["instructions"] = instructions
    response = requests.post(f"{url}/v1/audio/speech", json=payload, timeout=(10, timeout))
    if not response.ok:
        raise KoboldPullError(f"KoboldCpp speech failed: HTTP {response.status_code} {response.text[:300]}")
    if not response.content:
        raise KoboldPullError("KoboldCpp returned no audio.")
    path = output_path if output_path.lower().endswith(".wav") else os.path.splitext(output_path)[0] + ".wav"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(response.content)
    return path


@contextmanager
def transcription_turn(should_stop: Optional[Callable[[], bool]] = None):
    """Wait until KoboldCpp is free: it takes one transcription at a time and refuses a long queue."""
    while not _stt_turn.acquire(timeout=0.2):
        if should_stop and should_stop():
            raise KoboldPullCancelled("KoboldCpp: transcription stopped.")
    try:
        yield
    finally:
        _stt_turn.release()


def status() -> dict[str, Any]:
    """``{'installed', 'binary', 'running', 'port', 'config'}`` for settings screens (no network)."""
    binary = installed_binary()
    return {"installed": binary is not None, "binary": str(binary or ""), "running": _alive(),
            "port": _server.get("port") or 0, "config": json.loads(json.dumps(_server.get("config") or {}))}
