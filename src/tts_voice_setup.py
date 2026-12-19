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
#: With an NVIDIA graphics card (Windows) "Install and read" also downloads the GPU engine into its own folder
#: (:func:`gpu_dir`): CUDA PyTorch and faster-qwen3-tts, the Halgakos AI engine (CUDA graphs: ~3.5x faster than real
#: time on an RTX 4090, against ~4.5x slower than real time on an 8-core CPU). It needs transformers 5, which cannot
#: share a process with the app's transformers 4 (manga OCR pins), so it runs in a voice process of its own
#: (``halgakos_voice_worker``) that loads these packages ahead of the app's. The app's own PyTorch is never replaced.
GPU_CUDA = "cu128"
GPU_TORCH = "2.11.0"
#: always fetched into the GPU folder (they replace the app's copies in the voice process): (distribution, version,
#: import name); transformers 5.15.1 is the faster-qwen3-tts minimum (5.24 broke qwen-tts's tokenizer: 'upsample').
GPU_WHEELS = (
    ("faster-qwen3-tts", "0.5.4", "faster_qwen3_tts"),
    ("qwen-tts-hf", "0.1.1.post1", "qwen_tts"),
    ("transformers", "5.15.1", "transformers"),
    ("huggingface-hub", "1.33.0", "huggingface_hub"),
    ("tokenizers", "0.22.2", "tokenizers"),
    ("safetensors", "0.8.0", "safetensors"),
    ("hf-xet", "1.8.0", "hf_xet"),
    # a compiled build bundles only the jinja2 modules the app uses; transformers 5 imports jinja2.meta as well
    ("jinja2", "3.1.6", "jinja2"),
    ("markupsafe", "3.0.3", "markupsafe"),
)
#: fetched into the GPU folder only when the app cannot import them (huggingface-hub 1.x / transformers 5 needs)
GPU_EXTRA_WHEELS = (
    ("httpx", "0.28.1", "httpx"),
    ("httpcore", "1.0.9", "httpcore"),
    ("h11", "0.16.0", "h11"),
    ("anyio", "4.16.0", "anyio"),
    ("idna", "3.21", "idna"),
    ("certifi", "2026.11.20", "certifi"),
    ("filelock", "3.20.0", "filelock"),
    ("fsspec", "2026.9.0", "fsspec"),
    ("pyyaml", "6.0.4", "yaml"),
    ("regex", "2026.12.6", "regex"),
    ("tqdm", "4.70.1", "tqdm"),
    ("typing-extensions", "4.16.0", "typing_extensions"),
    ("click", "8.2.1", "click"),
    ("packaging", "26.4", "packaging"),
)
#: the modules the voice process takes from the GPU folder, never from the app (torch's own companions included)
GPU_PREFERRED = ("torch", "torchaudio", "torchgen", "functorch") + tuple(w[2] for w in GPU_WHEELS)
#: about what the GPU download weighs (CUDA PyTorch is ~2.6 GB of it)
GPU_DOWNLOAD_GB = 2.8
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

#: why the local voice is not offered (the Packages tab shows these as they are)
LOCAL_REASON_OFF = "The local voice is turned off (GLOSSARION_LOCAL_VOICE=0)."
LOCAL_REASON_PHONE = "The local voice runs on computers only, not on phones."
LOCAL_REASON_NOT_IN_BUILD = ("This app does not include the Halgakos voice clip and speech engine the local voice "
                             "reads with, so it cannot run here.")
LOCAL_REASON_NO_TORCH = "This app does not include PyTorch; the local voice comes with it."


def _is_phone() -> bool:
    """Android or iOS (``runtime_packages.on_phone``). Not ``mobile_runtime.is_mobile()``: every Flet run sets
    ``GLOSSARION_MOBILE``, Flet Mini on a computer too."""
    try:
        import runtime_packages
        return runtime_packages.on_phone()
    except Exception:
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
        status["reason"] = LOCAL_REASON_OFF
        return status
    if _is_phone():
        status["reason"] = LOCAL_REASON_PHONE
        return status
    if local_voice_assets() is None:
        status["reason"] = LOCAL_REASON_NOT_IN_BUILD
        return status
    if not _has_module("torch"):
        status["reason"] = LOCAL_REASON_NO_TORCH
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
            "150 MB, into a separate folder beside the manga models; nothing else changes)."
            + (f" With your {nvidia_gpu()} it also downloads the GPU engine (CUDA PyTorch and faster-qwen3-tts, "
               f"about {GPU_DOWNLOAD_GB:g} GB) so speech runs faster than real time."
               if gpu_wanted() and not gpu_ready() else "")))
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


def progress_log(label, log=None, step=10):
    """``report(done_bytes, total_bytes)`` that logs ``label`` every ``step`` percent: MB of total, percent, speed and
    time left (the console / log shows the whole local-voice download, not only the dialog's bar)."""
    import time
    log = log or print
    state = {"next": 0, "start": None}

    def report(done, total):
        total = abs(total)
        if not total:
            return
        now = time.time()
        if state["start"] is None:
            state["start"] = (now, done)
        percent = min(100, int(done * 100 / total))
        if percent < state["next"] and done < total:
            return
        state["next"] = percent - percent % step + step
        began, at_start = state["start"]
        speed = (done - at_start) / max(0.001, now - began)
        left = f", about {max(0, total - done) / speed:,.0f} s left" if speed > 0 and done < total else ""
        digits = 0 if total >= 100 * 1048576 else 1
        try:
            log(f"🔊 Local Halgakos voice: {label}: {done / 1048576:,.{digits}f} of {total / 1048576:,.{digits}f} MB "
                f"({percent}%, {speed / 1048576:.1f} MB/s{left})")
        except Exception:
            pass

    return report


def download_plan(model_id=LOCAL_DEFAULT_MODEL):
    """``[(what, size in GB, folder)]`` "Install and read" would download for ``model_id`` (only what is missing)."""
    plan = []
    use_engine_dir()
    missing = [name for name, _version, _import in _engine_wheels()]
    if missing:
        plan.append((f"the speech engine ({', '.join(missing[:6])}{'...' if len(missing) > 6 else ''})",
                     0.15 if "qwen-tts" in missing else 0.05, engine_dir()))
    if gpu_wanted() and not gpu_ready():
        plan.append((f"the GPU speech engine for your {nvidia_gpu()} (CUDA PyTorch, faster-qwen3-tts)",
                     GPU_DOWNLOAD_GB, gpu_dir()))
    try:
        voice = local_voice_module()
        if not voice.model_installed(model_id):
            try:
                from huggingface_hub.constants import HF_HUB_CACHE as cache
            except Exception:
                cache = "the Hugging Face cache"
            plan.append((f"the voice model {model_id}", local_model_size_gb(model_id), cache))
    except Exception:
        pass
    return plan


def download_question(plan) -> str:
    """The reader's question before a download: every part with its size and folder, and the total."""
    lines = [f"• {what}: about {size:g} GB, into {folder}" for what, size, folder in plan]
    total = sum(size for _what, size, _folder in plan)
    return (f"This downloads about {total:.1f} GB:\n\n" + "\n".join(lines)
            + "\n\nIt is downloaded once; the voice then runs offline. Download now?")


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
    logged = progress_log("speech engine", log)

    def on_bytes(count):
        done[0] += count
        logged(done[0], total)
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
    engine's bytes), the GPU engine when an NVIDIA card is here (the same), then the model download
    (``halgakos_local_voice.install``, ``progress(done, total)``)."""
    use_engine_dir()
    if _engine_wheels():   # missing, or a piece missing (the GPU voice imports sox, librosa... from that folder too)
        install_local_engine(progress, log)
    if gpu_wanted() and not gpu_ready():
        install_gpu_engine(progress, log)
    return local_voice_module().install(model_id, progress=progress)


# ---- the GPU engine (NVIDIA, Windows) ------------------------------------------------------------------------------

def nvidia_gpu() -> str:
    """The first NVIDIA graphics card's name, from the driver itself (``nvcuda.dll``), or '' (no card, no driver, not
    Windows). Nothing is imported and no program runs."""
    if not sys.platform.startswith("win"):
        return ""
    try:
        import ctypes
        cuda = ctypes.WinDLL("nvcuda.dll")
        count = ctypes.c_int(0)
        if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value < 1:
            return ""
        device = ctypes.c_int(0)
        if cuda.cuDeviceGet(ctypes.byref(device), 0) != 0:
            return "NVIDIA GPU"
        name = ctypes.create_string_buffer(256)
        cuda.cuDeviceGetName(name, 256, device)
        return name.value.decode("utf-8", "replace").strip() or "NVIDIA GPU"
    except Exception:
        return ""


def gpu_dir() -> str:
    """The GPU engine's folder, beside :func:`engine_dir` (never on the app's ``sys.path``)."""
    return f"{engine_dir()}-{GPU_CUDA}"


def gpu_wanted() -> bool:
    return bool(engine_installable() and nvidia_gpu())


#: written into :func:`gpu_dir` when a download finished; it names what was downloaded, so a download cut off (the
#: app closed half-way) or one made before a package was added is not taken as ready
GPU_MARKER = ".glossarion-gpu-engine"


def _gpu_fingerprint() -> str:
    return " ".join([GPU_CUDA, f"torch=={GPU_TORCH}"] + [f"{name}=={version}" for name, version, _i in GPU_WHEELS])


def gpu_ready() -> bool:
    """The GPU engine is downloaded completely (:data:`GPU_MARKER` names the current packages)."""
    try:
        with open(os.path.join(gpu_dir(), GPU_MARKER), encoding="utf-8") as marker:
            return marker.read().strip() == _gpu_fingerprint()
    except OSError:
        return False


def gpu_downloading() -> bool:
    """A GPU engine download started by :func:`install_gpu_engine_in_background` is running in this app."""
    return any(thread.is_alive() for thread in _GPU_BACKGROUND)


def gpu_offer() -> str:
    """What the reader asks before reading with the local voice when the card is here and the GPU engine is not
    (and no download is running); '' otherwise."""
    if gpu_downloading() or not gpu_wanted():
        return ""
    plan = [part for part in download_plan() if not part[0].startswith("the voice model")]
    if not plan:
        return ""
    return (f"Your {nvidia_gpu()} can speak the local Halgakos voice faster than real time. "
            + download_question(plan).replace(
                "Download now?", "Until it is done the processor reads, and each paragraph takes a while. "
                                 "Download now?"))


def _pytorch_cuda_files(name, version):
    """``[(filename, url, sha256)]`` of ``name`` ``version``+:data:`GPU_CUDA` on PyTorch's CUDA index."""
    import re
    base = "https://download.pytorch.org"
    with _http_get(f"{base}/whl/{GPU_CUDA}/{name}/") as response:
        page = response.read().decode("utf-8", "replace")
    files = []
    for href in re.findall(r'href="([^"]+)"', page):
        href = href.replace("&amp;", "&")
        filename = href.split("/")[-1].split("#")[0].replace("%2B", "+")
        if filename.startswith(f"{name}-{version}+{GPU_CUDA}-"):
            url = href if href.startswith("http") else base + href
            sha = href.split("#sha256=")[-1] if "#sha256=" in href else ""
            files.append((filename, url.split("#")[0], sha))
    return files


def _gpu_plan():
    """``[(name, import name, (filename, url, sha256))]`` the GPU folder still lacks."""
    folder = gpu_dir()

    def present(import_name):
        return (os.path.isfile(os.path.join(folder, import_name, "__init__.py"))
                or os.path.isfile(os.path.join(folder, f"{import_name}.py")))

    wanted = [("torch", GPU_TORCH, "torch", True), ("torchaudio", GPU_TORCH, "torchaudio", True)]
    wanted += [(n, v, i, False) for n, v, i in GPU_WHEELS]
    wanted += [(n, v, i, False) for n, v, i in GPU_EXTRA_WHEELS if not _has_module(i)]
    plan = []
    for name, version, import_name, cuda in wanted:
        if present(import_name):
            continue
        picked = _pick_wheel(_pytorch_cuda_files(name, version) if cuda else _pypi_files(name, version))
        if picked is None or not picked[0].endswith(".whl"):
            raise RuntimeError(f"No {name} {version} download fits this computer.")
        plan.append((name, import_name, picked))
    return plan


def install_gpu_engine(progress=None, log=None) -> str:
    """Download the GPU engine into :func:`gpu_dir` (about :data:`GPU_DOWNLOAD_GB` GB the first time; files already
    there are kept). ``progress(done_bytes, -total_bytes)`` like :func:`install_local_engine`."""
    import shutil
    import tempfile
    import time
    if not gpu_wanted():
        raise RuntimeError("The GPU speech engine needs an NVIDIA graphics card on Windows.")
    folder = gpu_dir()
    os.makedirs(folder, exist_ok=True)
    parent = os.path.dirname(folder)
    for entry in os.listdir(parent):   # the scratch folder of a download the app was closed in the middle of
        stale = os.path.join(parent, entry)
        if entry.startswith("glossarion-gpu-") and time.time() - os.path.getmtime(stale) > 600:
            shutil.rmtree(stale, ignore_errors=True)
    try:
        os.remove(os.path.join(folder, GPU_MARKER))
    except OSError:
        pass
    plan = _gpu_plan()
    sizes = []
    for _name, _import_name, (_filename, url, _sha) in plan:
        try:
            with _http_get(url, method="HEAD") as response:
                sizes.append(int(response.headers.get("Content-Length") or 0))
        except Exception:
            sizes.append(0)
    total = max(1, sum(sizes))
    done = [0]
    logged = progress_log("GPU speech engine", log)
    if log:
        log(f"🔊 Local Halgakos voice: GPU speech engine: {len(plan)} packages, {total / 1048576:,.0f} MB, into {folder}")

    def on_bytes(count):
        done[0] += count
        logged(done[0], total)
        if progress is not None:
            progress(done[0], -total)

    # unpacked beside the folder, then moved in: a cut-off download never leaves a half torch that looks ready
    with tempfile.TemporaryDirectory(prefix="glossarion-gpu-", dir=os.path.dirname(folder)) as scratch:
        for name, import_name, (filename, url, sha) in plan:
            if log:
                log(f"Downloading {filename}")
            target = os.path.join(scratch, filename)
            _download(url, target, sha, on_bytes)
            staging = os.path.join(scratch, f"unpacked-{name}")
            _unpack(target, staging, import_name)
            os.remove(target)
            for entry in os.listdir(staging):
                destination = os.path.join(folder, entry)
                if os.path.exists(destination):
                    continue
                os.replace(os.path.join(staging, entry), destination)
    if not all(os.path.isfile(os.path.join(folder, name, "__init__.py")) for name in ("torch", "faster_qwen3_tts")):
        raise RuntimeError(f"The GPU speech engine was downloaded to {folder} but is incomplete.")
    with open(os.path.join(folder, GPU_MARKER), "w", encoding="utf-8") as marker:
        marker.write(_gpu_fingerprint())
    return folder


_GPU_BACKGROUND = []   # the background GPU download thread (one per run)


def install_gpu_engine_in_background(log=print, on_progress=None, on_done=None) -> bool:
    """Start :func:`install_gpu_engine` on a thread (the reader's "Download" answer to :func:`gpu_offer`). Reading
    goes on with the processor meanwhile. ``on_progress(done_bytes, total_bytes)`` / ``on_done(error or '')`` are
    called on that thread. True when a download started."""
    if gpu_downloading() or not gpu_wanted():
        return False
    use_engine_dir()
    if gpu_ready() and not _engine_wheels():
        return False
    import threading

    def report(done, total):
        if on_progress is not None:
            on_progress(done, abs(total))

    def run():
        error = ""
        try:
            use_engine_dir()
            if engine_installable() and _engine_wheels():   # the GPU voice takes sox, librosa... from that folder
                install_local_engine(report, log)
            install_gpu_engine(report, log)
            log("🔊 Local Halgakos voice: the GPU speech engine is ready; the next clips are spoken on the graphics card.")
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            log(f"🔊 Local Halgakos voice: the GPU speech engine could not be downloaded ({error}); the processor reads.")
        if on_done is not None:
            on_done(error)

    thread = threading.Thread(target=run, name="local-voice-gpu-download", daemon=True)
    del _GPU_BACKGROUND[:]
    _GPU_BACKGROUND.append(thread)
    log(f"🔊 Local Halgakos voice: {nvidia_gpu()} found; downloading the GPU speech engine (about "
        f"{GPU_DOWNLOAD_GB:g} GB) into {gpu_dir()}. Reading uses the processor until it is done.")
    thread.start()
    return True
