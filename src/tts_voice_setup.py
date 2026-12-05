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


def local_voice_status() -> dict:
    """``{'offered', 'ready', 'engine', 'reason'}``.

    ``offered``: the popup shows the choice (not a phone, the build ships the voice clip, torch is importable).
    ``ready``: a speech engine is importable too (faster-qwen3-tts, or the qwen-tts package it is built on);
    otherwise ``reason`` says what is missing. Nothing heavy is imported here (``find_spec`` only)."""
    status = {"offered": False, "ready": False, "engine": "", "reason": ""}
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
    if _has_module("faster_qwen3_tts"):
        status.update(ready=True, engine="faster_qwen3_tts")
    elif _has_module("qwen_tts"):
        status.update(ready=True, engine="qwen_tts")
    else:
        status["reason"] = (f"The speech engine is not installed in this Python: run  pip install "
                            f"{LOCAL_ENGINE_PACKAGE}  and start Glossarion again.")
    return status


def local_voice_module():
    """The local engine (``halgakos_local_voice``); imported by name so the phone bundle never collects torch."""
    return importlib.import_module(LOCAL_ENGINE_MODULE)
