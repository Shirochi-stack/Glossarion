"""Read-aloud quick setup: what the readers offer when a chapter has no audio of its own and no TTS model is set.

GUI-free; the PySide6 EPUB reader (reader_tts_ui) and the Flet reader (ui/reader/tts_view) build their popups from it.

The popup's three choices:

1. **The Halgakos voice on Inworld** (every build, phones and the lite PySide6 builds included): the shared Inworld
   community voice "Hana" (``community-5fwhmdpiq45g``), with the reader's own Inworld API key and credits. The key is
   added to the Audio / TTS key pool as an enabled entry (stored like every other pool key: the config save encrypts
   it). The owner's private workspace voice is never offered.
2. **The local Halgakos voice** (only where PyTorch is bundled: the NoCuda PySide6 builds and a Flet / source run
   with torch; never on phones or the lite builds): Qwen3-TTS cloning the bundled reference clip
   ``local_voice/halgakos.wav``, downloaded from Hugging Face on request. The clip doubles as the build flag: the
   specs that may offer the local voice ship it, the others do not. The engine is ``halgakos_local_voice`` (loaded
   with importlib so the phone bundle never pulls torch in).
3. **Another TTS model**: the Audio / TTS key pool.
"""
from __future__ import annotations

import base64
import importlib
import importlib.util
import os
import sys

# ---- the Halgakos voice on Inworld ---------------------------------------------------------------------------

INWORLD_SIGNUP_URL = "https://platform.inworld.ai"
#: "Hana", in Inworld's shared community library: any Inworld account can use it with its own key and credits
INWORLD_VOICE_ID = "community-5fwhmdpiq45g"
INWORLD_VOICE_NAME = "Hana"
INWORLD_MODEL = "inworld-tts-2"
INWORLD_PROVIDER = "inworld"
INWORLD_STEPS = (
    f"Sign up (or sign in) at {INWORLD_SIGNUP_URL}.",
    "Open API Keys and create a key.",
    "Copy the key (the Base64 \"Basic\" credential) and paste it below.",
)
INWORLD_NOTE = ("The voice is Hana, a shared voice in Inworld's community library. Reading uses your own Inworld "
                "account and its credits.")

# ---- the local Halgakos voice ----------------------------------------------------------------------------------

LOCAL_PROVIDER = "halgakos_local"
LOCAL_PROVIDERS = ("halgakos_local", "halgakos-local")
LOCAL_VOICE = "halgakos"
LOCAL_ENGINE_PACKAGE = "faster-qwen3-tts==0.5.4"
#: "Install and read" downloads Qwen's own Qwen3-TTS package (the CPU engine) and the packages its modules import
#: into an external folder (:func:`engine_dir`), only those the app cannot import already: (distribution, version,
#: import name). qwen-tts's exact pins (transformers==4.57.3, accelerate==1.12.0, gradio for its demo page) are not
#: followed: the app's transformers runs it. scikit-learn, a librosa requirement, is never imported on this path.
LOCAL_ENGINE_WHEELS = (
    ("qwen-tts", "0.1.1", "qwen_tts"),
    ("librosa", "1.0.1", "librosa"),
    ("numba", "0.68.1", "numba"),
    ("llvmlite", "0.50.0", "llvmlite"),
    ("soxr", "1.2.0", "soxr"),
    ("sox", "1.5.0", "sox"),
    ("pooch", "1.9.0", "pooch"),
    ("platformdirs", "4.3.8", "platformdirs"),
    ("lazy_loader", "0.4", "lazy_loader"),
    ("decorator", "5.2.1", "decorator"),
    ("joblib", "1.5.3", "joblib"),
    ("msgpack", "1.1.1", "msgpack"),
    ("einops", "0.8.1", "einops"),
    ("soundfile", "0.13.1", "soundfile"),
    ("scipy", "1.17.1", "scipy"),
    ("onnxruntime", "1.24.4", "onnxruntime"),
)
LOCAL_ENGINE_DIRNAME = "voice_engine"
LOCAL_ENGINE_MODULE = "halgakos_local_voice"
#: (Hugging Face model id, label, download size in GB). The 1.7B model is the Halgakos AI default.
LOCAL_MODELS = (
    ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen3-TTS 1.7B (best quality)", 4.3),
    ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "Qwen3-TTS 0.6B (lighter, faster on a CPU)", 2.5),
)
LOCAL_DEFAULT_MODEL = LOCAL_MODELS[0][0]
LOCAL_NOTE = ("Runs on this computer, free and offline after a one-time download from Hugging Face. Without a CUDA "
              "graphics card it runs on the processor and each paragraph takes a while (the 0.6B model is quicker).")
#: the Halgakos AI voice settings (Halgakos-AI config.toml [tts]): timbre-only cloning, 12 steps per chunk
LOCAL_CLONE_MODE = "xvec"
LOCAL_CHUNK_STEPS = 12
LOCAL_ASSET_DIR = "local_voice"
LOCAL_REFERENCE = "halgakos.wav"
LOCAL_REFERENCE_TEXT = "halgakos.txt"
#: set to 0 to never offer the local voice (e.g. a source run with torch that should not)
LOCAL_DISABLE_ENV = "GLOSSARION_LOCAL_VOICE"


def is_local_provider(value) -> bool:
    return str(value or "").strip().lower() in LOCAL_PROVIDERS


def local_model_size_gb(model_id) -> float:
    for mid, _label, size in LOCAL_MODELS:
        if mid == model_id:
            return size
    return 0.0


# ---- when the popup is shown -------------------------------------------------------------------------------------

def _enabled_pool_entries(config):
    if not isinstance(config, dict) or not config.get("use_tts_keys"):
        return []
    return [k for k in (config.get("tts_keys") or []) if isinstance(k, dict) and k.get("enabled", True)]


def tts_setup_needed(config) -> bool:
    """No TTS model is configured: no enabled Audio / TTS pool entry, no TTS model and no TTS endpoint.

    (Reading would otherwise fall back to the main translation key, which is rarely a voice key.)"""
    config = config or {}
    if _enabled_pool_entries(config):
        return False
    return not (str(config.get("tts_model") or "").strip() or str(config.get("openai_tts_endpoint") or "").strip())


# ---- pool entries ----------------------------------------------------------------------------------------------

def looks_like_inworld_key(api_key) -> bool:
    """An Inworld portal key: Base64 of ``id:secret`` (optionally with a ``Basic`` prefix)."""
    text = str(api_key or "").strip()
    if text.lower().startswith("basic "):
        text = text[6:].strip()
    if not text:
        return False
    try:
        decoded = base64.b64decode(text, validate=True)
    except Exception:
        return False
    return b":" in decoded


def inworld_key_error(api_key) -> str:
    """'' when ``api_key`` looks like an Inworld key, else what to tell the reader."""
    text = str(api_key or "").strip()
    if not text:
        return "Paste your Inworld API key."
    if not looks_like_inworld_key(text):
        return ("That does not look like an Inworld API key: copy the Base64 key from the API Keys page of "
                f"{INWORLD_SIGNUP_URL}.")
    return ""


def _new_entry(api_key, model, provider, voice):
    try:
        from key_pool_service import new_key_entry
    except Exception:  # pragma: no cover - key_pool_service ships with every build
        entry = {"api_key": api_key, "model": model, "enabled": True, "times_used": 0, "api_call_delay": 0.0,
                 "use_individual_endpoint": False}
        entry.update(tts_provider=provider, tts_voice=voice)
        return entry
    return new_key_entry(api_key, model, tts_provider=provider, tts_voice=voice)


def inworld_entry(api_key) -> dict:
    """The Audio / TTS pool entry of the Halgakos voice on Inworld with the reader's own key."""
    return _new_entry(str(api_key or "").strip(), INWORLD_MODEL, INWORLD_PROVIDER, INWORLD_VOICE_ID)


def local_voice_entry(model_id=LOCAL_DEFAULT_MODEL) -> dict:
    """The Audio / TTS pool entry of the local Halgakos voice (no API key: it runs on this computer)."""
    return _new_entry("", str(model_id or LOCAL_DEFAULT_MODEL), LOCAL_PROVIDER, LOCAL_VOICE)


def _same_voice(a, b) -> bool:
    keys = ("api_key", "model", "tts_provider", "tts_voice")
    return all(str(a.get(k) or "").strip() == str(b.get(k) or "").strip() for k in keys)


def add_tts_pool_entry(config, entry):
    """``(tts_keys, index)``: the Audio / TTS pool with ``entry`` added (or the same voice already there enabled) and
    first among the enabled entries, so reading uses it. ``config['tts_keys']`` and ``config['use_tts_keys']`` are
    updated in place; the caller saves the config (the save encrypts the key like every pool key)."""
    keys = [dict(k) for k in (config.get("tts_keys") or []) if isinstance(k, dict)]
    index = next((i for i, k in enumerate(keys) if _same_voice(k, entry)), None)
    if index is None:
        new = dict(entry)
    else:
        new = keys.pop(index)
    new["enabled"] = True
    keys.insert(0, new)
    config["tts_keys"] = keys
    config["use_tts_keys"] = True
    return keys, 0


# ---- the local voice: may it be offered here? ------------------------------------------------------------------

def _is_phone() -> bool:
    try:
        import mobile_runtime
        if mobile_runtime.is_mobile():
            return True
    except Exception:
        pass
    platform = str(os.environ.get("FLET_PLATFORM") or "").lower()
    return platform in ("android", "ios") or sys.platform in ("android", "ios")


def _asset_roots():
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(meipass)
    roots.append(os.path.dirname(os.path.abspath(__file__)))
    if getattr(sys, "frozen", False):
        roots.append(os.path.dirname(os.path.abspath(sys.executable)))
    return roots


def local_voice_assets():
    """``(reference.wav, reference.txt)`` of the bundled Halgakos voice, or None when this build does not ship it."""
    for root in _asset_roots():
        wav = os.path.join(root, LOCAL_ASSET_DIR, LOCAL_REFERENCE)
        if os.path.isfile(wav):
            txt = os.path.join(root, LOCAL_ASSET_DIR, LOCAL_REFERENCE_TEXT)
            return wav, (txt if os.path.isfile(txt) else "")
    return None


def _has_module(name) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def engine_dir() -> str:
    """The external speech-engine folder, beside the manga models (RT-DETR's ``models`` folder; on phones
    ``<data>/models``): ``<models>/voice_engine/<python tag>-<platform>``. Nothing in it ships with a build."""
    try:
        import manga_models
        root = manga_models.cache_dir("BUBBLE_CACHE_DIR")
    except Exception:
        root = "models"
    tag = f"cp{sys.version_info[0]}{sys.version_info[1]}-{sys.platform}-{_machine()}"
    return os.path.join(os.path.abspath(os.path.expanduser(root)), LOCAL_ENGINE_DIRNAME, tag)


def _machine() -> str:
    import platform
    return (platform.machine() or "unknown").lower()


def use_engine_dir() -> str:
    """Put the external engine folder on ``sys.path`` (after the app's own packages, which keep priority)."""
    folder = engine_dir()
    if os.path.isdir(folder) and folder not in sys.path:
        sys.path.append(folder)
        importlib.invalidate_caches()
    return folder


def engine_installable() -> bool:
    """"Install and read" can fetch the speech engine here: ``packaging`` picks the wheels (every desktop build and
    source run has it through transformers)."""
    return _has_module("packaging")


def local_voice_status() -> dict:
    """``{'offered', 'ready', 'installable', 'engine', 'reason'}``.

    ``offered``: the popup shows the choice (not a phone, the build ships the voice clip, torch is importable).
    ``ready``: a speech engine is importable too (faster-qwen3-tts, or the qwen-tts package it is built on).
    ``installable``: no engine yet, but "Install and read" installs it first (:func:`install_local_engine`).
    ``reason`` says what happens or what is missing. Nothing heavy is imported here (``find_spec`` only)."""
    status = {"offered": False, "ready": False, "installable": False, "engine": "", "reason": ""}
    if str(os.environ.get(LOCAL_DISABLE_ENV, "1")).strip().lower() in ("0", "false", "no", "off"):
        status["reason"] = "turned off"
        return status
    if _is_phone():
        status["reason"] = "not on phones"
        return status
    if local_voice_assets() is None:
        status["reason"] = "this build does not include the local voice"
        return status
    if not _has_module("torch"):
        status["reason"] = "this build does not include PyTorch"
        return status
    status["offered"] = True
    use_engine_dir()
    if _has_module("faster_qwen3_tts"):
        status.update(ready=True, engine="faster_qwen3_tts")
    elif _has_module("qwen_tts"):
        status.update(ready=True, engine="qwen_tts")
    elif engine_installable():
        status.update(installable=True, reason=(
            "Install and read downloads the speech engine first (Qwen's qwen-tts and its audio packages, about "
            "150 MB, into a separate folder beside the manga models; nothing else changes)."))
    else:
        status["reason"] = "The speech engine (qwen-tts) cannot be downloaded here: this build lacks 'packaging'."
    return status


def local_voice_module():
    """The local engine (``halgakos_local_voice``); imported by name so the phone bundle never collects torch."""
    return importlib.import_module(LOCAL_ENGINE_MODULE)


def interrupt_local_voice(reason="Read-aloud stopped: a translation started.") -> bool:
    """A translation / glossary run takes the computer back from the local voice: the clip it is generating stops
    and read-aloud ends with ``reason``. Nothing happens (and nothing is imported) when the voice never ran."""
    module = sys.modules.get(LOCAL_ENGINE_MODULE)
    if module is None or not getattr(module, "_VOICES", None):
        return False
    try:
        module.cancel(reason)
        return True
    except Exception:
        return False


def _torch_version() -> str:
    try:
        import importlib.metadata as metadata
        return metadata.version("torch")
    except Exception:
        import torch   # a compiled build may carry no metadata for it
        return str(torch.__version__)


def _http_get(url, timeout=60, method="GET"):
    import urllib.request
    request = urllib.request.Request(url, headers={"User-Agent": "Glossarion"}, method=method)
    return urllib.request.urlopen(request, timeout=timeout)


def _pypi_files(name, version):
    """``[(filename, url, sha256)]`` of one PyPI release (wheels and the sdist)."""
    import json
    with _http_get(f"https://pypi.org/pypi/{name}/{version}/json") as response:
        data = json.load(response)
    return [(f["filename"], f["url"], (f.get("digests") or {}).get("sha256", "")) for f in data.get("urls", [])]


def _pytorch_cpu_files(name, version):
    """``[(filename, url, '')]`` from PyTorch's CPU index (Linux CPU torch needs the CPU torchaudio build)."""
    import re
    base = "https://download.pytorch.org"
    with _http_get(f"{base}/whl/cpu/{name}/") as response:
        page = response.read().decode("utf-8", "replace")
    files = []
    for href in re.findall(r'href="([^"]+)"', page):
        href = href.replace("&amp;", "&")
        filename = href.split("/")[-1].split("#")[0]
        if filename.startswith(f"{name}-{version}+cpu-"):
            url = href if href.startswith("http") else base + href
            sha = href.split("#sha256=")[-1] if "#sha256=" in href else ""
            files.append((filename.replace("%2B", "+"), url.split("#")[0], sha))
    return files


def _pick_wheel(files):
    """The release file for this interpreter: the best-matching wheel (``packaging.tags.sys_tags`` order), else the
    sdist (pure-Python packages without a wheel)."""
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    rank = {str(tag): i for i, tag in enumerate(sys_tags())}
    best = None
    for filename, url, sha in files:
        if not filename.endswith(".whl"):
            continue
        try:
            tags = parse_wheel_filename(filename.replace("%2B", "+"))[3]
        except Exception:
            continue
        score = min((rank[str(tag)] for tag in tags if str(tag) in rank), default=None)
        if score is not None and (best is None or score < best[0]):
            best = (score, filename, url, sha)
    if best:
        return best[1:]
    sdists = [f for f in files if f[0].endswith((".tar.gz", ".zip"))]
    return sdists[0] if sdists else None


def _engine_wheels():
    """``[(distribution, version, import name)]`` still missing here (each is fetched only when its module cannot be
    imported from the app or the engine folder); torchaudio follows the installed torch."""
    wanted = list(LOCAL_ENGINE_WHEELS) + [("torchaudio", _torch_version().split("+")[0], "torchaudio")]
    return [item for item in wanted if not _has_module(item[2])]


def _download(url, target, sha256, on_bytes):
    import hashlib
    digest = hashlib.sha256()
    with _http_get(url, timeout=120) as response, open(target, "wb") as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
            digest.update(block)
            on_bytes(len(block))
    if sha256 and digest.hexdigest() != sha256.lower():
        raise RuntimeError(f"{os.path.basename(target)} did not match its published checksum.")


def _unpack(archive, folder, import_name):
    """A wheel unpacks as is; an sdist contributes only its top-level ``import_name`` package."""
    if archive.endswith(".whl"):
        import zipfile
        with zipfile.ZipFile(archive) as wheel:
            wheel.extractall(folder)
        return
    import tarfile
    with tarfile.open(archive) as sdist:
        for member in sdist.getmembers():
            parts = member.name.split("/")
            if len(parts) > 2 and parts[1] == import_name and member.isfile() and ".." not in parts:
                member.name = "/".join(parts[1:])
                if hasattr(tarfile, "data_filter"):
                    sdist.extract(member, folder, filter="data")
                else:   # Python 3.10 without the 3.12 extraction filters
                    sdist.extract(member, folder)


def install_local_engine(progress=None, log=None) -> str:
    """Download qwen-tts and the packages it imports that this app lacks into :func:`engine_dir` (no pip: compiled
    builds have none, and the app's own packages are never touched). ``progress(done_bytes, total_bytes)``."""
    import tempfile
    if not engine_installable():
        raise RuntimeError("The speech engine cannot be downloaded here: this build lacks 'packaging'.")
    folder = engine_dir()
    os.makedirs(folder, exist_ok=True)
    use_engine_dir()
    torch_version = _torch_version()
    plan = []
    for name, version, import_name in _engine_wheels():
        if name == "torchaudio" and "+cpu" in torch_version and sys.platform.startswith("linux"):
            files = _pytorch_cpu_files(name, version)
        else:
            files = _pypi_files(name, version)
        picked = _pick_wheel(files)
        if picked is None:
            raise RuntimeError(f"No {name} {version} download fits this computer.")
        plan.append((name, import_name, picked))
    sizes = {}
    for name, _import_name, (filename, url, _sha) in plan:
        try:
            with _http_get(url, method="HEAD") as response:
                sizes[name] = int(response.headers.get("Content-Length") or 0)
        except Exception:
            sizes[name] = 0
    total = max(1, sum(sizes.values()))
    done = [0]

    def on_bytes(count):
        done[0] += count
        if progress is not None:
            progress(done[0], -total)   # negative total: the engine download (the model download comes next)

    with tempfile.TemporaryDirectory(prefix="glossarion-voice-") as scratch:
        for name, import_name, (filename, url, sha) in plan:
            if log:
                log(f"Downloading {filename}")
            target = os.path.join(scratch, filename)
            _download(url, target, sha, on_bytes)
            _unpack(target, folder, import_name)
    importlib.invalidate_caches()
    if not _has_module("qwen_tts"):
        raise RuntimeError(f"The speech engine was downloaded to {folder} but qwen_tts still cannot be imported.")
    return "qwen_tts"


def install_local_voice(model_id=LOCAL_DEFAULT_MODEL, progress=None, log=None):
    """Everything "Install and read" needs: the speech engine when it is missing (``progress(done, -total)``: the
    engine's bytes), then the model download (``halgakos_local_voice.install``, ``progress(done, total)``)."""
    if not local_voice_status().get("ready"):
        install_local_engine(progress, log)
    return local_voice_module().install(model_id, progress=progress)
