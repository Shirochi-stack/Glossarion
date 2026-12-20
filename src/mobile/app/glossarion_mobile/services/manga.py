"""MangaService: the UI-free side of Tools › Manga (UI_SPEC §4.6) and of the manga job adapters.

A binding layer only. Every desktop rule comes from the U8 shared cores, imported lazily
(``core(name)``), so the app starts without them and a missing core turns into a disabled
action with a reason (``MISSING_CORE``) instead of an ImportError:

* ``manga_files_core`` — the Files tab model moved verbatim out of ``MangaTranslationTab``
  (natural sort, skip keys, image range, process groups, CBZ extract / create, the
  ``manga_selected_files`` / ``manga_skipped_processing_files`` / ``manga_selected_folder_roots``
  persistence). Its methods take the tab as ``self``; ``MangaFileList`` is that ``self`` on
  mobile (the attributes the moved methods read, no-op GUI hooks);
* ``manga_settings_defaults`` — canonical ``manga_settings`` + top-level ``manga_*`` defaults
  (``merge_manga_settings(config)``);
* ``manga_models`` — the on-demand ONNX model registry / downloader (RT-DETR, AOT / anime /
  LaMa ONNX inpainting) into ``BUBBLE_CACHE_DIR`` / ``ONNX_CACHE_DIR`` / ``MODEL_CACHE_DIR``;
* ``manga_editor_core`` — the editor pipeline (detect / clean / recognize / translate / render)
  and the per-image state (``ImageStateManager`` without its worker process on mobile);
* ``manga_ocr_io`` — the portable ``glossarion-manga-ocr`` JSON (import / export);
* ``settings_schema`` — mobile availability of the manga combo values (torch-only OCR
  providers, detectors and inpainters show disabled with the reason).

The status chips (OCR provider, inpainting method) restate the desktop status labels of
``MangaTranslationTab._check_provider_status`` / the inpainting group (which keys must be set,
which file must exist); they are display only. Runs never read them: the job builds its
OCR config and environment from the config snapshot with ``manga_env`` on the job thread.

What a mobile run starts from (``prepare_run``, called by the MANGA / MANGA_STEP adapters on the
job's config snapshot, never written back): the phone defaults Settings shows
(``apply_phone_defaults``), the Azure credential mitigation of desktop bug 1 in
tests/parity/DISCREPANCIES.md "U8 Manga run env" (``borrow_azure_credentials``), and no output
override: the mobile env contract's ``OUTPUT_DIRECTORY`` is the platform's output root, not a
folder the user chose, so the manga code writes each page next to its source copy in app storage
(``<page>_translated/``), exactly like a desktop user without an output folder. Pages with the
same name in different chapter folders therefore never overwrite each other. The Files tab
computes its paths (translated pages, OCR Text folder, Create CBZ) and the selection's glossary
auto-load (``<source>/Glossary``) with the same view (``manga_output_view``); a lookup a running
job refused raises ``MangaBusy`` and the tabs retry it once the job is over.

Pure Python (no Flet), Python 3.10 compatible.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import json
import logging
import os
import re
import threading
import time
import zipfile
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

__all__ = [
    "AZURE_ENDPOINT_PLACEHOLDER",
    "BOX_STEPS",
    "DETECTORS",
    "FileGroup",
    "IMAGE_EXTENSIONS",
    "INPAINT_METHODS",
    "KIND_BATCH",
    "KIND_STEP",
    "K_AZURE_ENDPOINT",
    "K_AZURE_KEY",
    "K_CONSOLIDATE",
    "K_CREATE_CBZ",
    "K_DOCINTEL_ENDPOINT",
    "K_DOCINTEL_KEY",
    "K_EDIT_ENDPOINT",
    "K_FOLDER_ROOTS",
    "K_GOOGLE_CLOUD_CREDS",
    "K_GOOGLE_CREDS",
    "K_INPAINT_METHOD",
    "K_LOCAL_MODEL",
    "K_PROVIDER",
    "K_REPLICATE_KEY",
    "K_SELECTED",
    "K_SKIPPED",
    "K_SKIP_INPAINT",
    "K_SPLIT_SUBFOLDERS",
    "K_USE_EDIT_ENDPOINT",
    "LOCAL_INPAINT_MODELS",
    "MISSING_CORE",
    "MangaBusy",
    "MangaFileList",
    "ModelEntry",
    "ModelManager",
    "NOT_IN_BUILD",
    "OCR_PROVIDERS",
    "ONNX_INPAINT_MODELS",
    "OptionRow",
    "PARAM_API_KEY",
    "PREFS_CBZ_JOBS",
    "PREF_API_KEY",
    "PREF_MODEL",
    "PresetsBusy",
    "P_BUBBLE_DETECTION",
    "P_DETECTOR",
    "P_INPAINT_METHOD",
    "P_LOCAL_METHOD",
    "P_RTDETR_VARIANT",
    "STEPS",
    "STEP_LABELS",
    "TOOL_ROUTE",
    "apply_phone_defaults",
    "apply_translation_key",
    "azure_docintel_backend",
    "batch_spec",
    "borrow_azure_credentials",
    "cached_font_preset_updates",
    "cached_rendering_reset_updates",
    "chip_text",
    "core",
    "core_attr",
    "current_inpaint_choice",
    "default_manga_settings",
    "detector_rows",
    "display_copy",
    "editor_session",
    "effective_setting",
    "ensure_run_models",
    "font_preset_updates",
    "google_backend",
    "hide_output_override",
    "importable",
    "inpaint_choice_updates",
    "inpaint_method_rows",
    "inpaint_migration_updates",
    "inpaint_status",
    "list_ocr_files",
    "local_model_rows",
    "manga_output_view",
    "mask_preset_rows",
    "mask_preset_updates",
    "model_choice_updates",
    "model_info_text",
    "merged_manga_settings",
    "phone_local_model",
    "run_model_view",
    "natural_sort_key",
    "new_editor_session",
    "now_stamp",
    "ocr_model_ids",
    "ocr_provider_rows",
    "prepare_run",
    "presets_available",
    "rapidocr_reason",
    "register_editor_session",
    "rendering_reset_available",
    "rendering_reset_updates",
    "run_ocr_provider",
    "save_translation_api_key",
    "save_translation_model",
    "step_spec",
    "test_image_edit_endpoint",
    "top_level_defaults",
    "translation_api_key",
    "translation_key_token",
    "translation_model",
    "translation_params",
    "value_reason",
    "zip_images",
]

log = logging.getLogger("glossarion.manga")

KIND_BATCH = "manga"
KIND_STEP = "manga_step"
TOOL_ROUTE = "tools.manga"

#: Desktop "Select Manga Images or CBZ" filter (``_add_files``) and the CBZ / ZIP archives.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp")

MISSING_CORE = "The shared manga module is not in this build"
NOT_IN_BUILD = "Not in this build"

# ---------------------------------------------------------------------------
# Shared cores
# ---------------------------------------------------------------------------


def core(name: str) -> Any:
    """The shared module ``name`` or None (never raises; a broken import is logged once)."""
    try:
        return importlib.import_module(name)
    except Exception as exc:  # ImportError, or a core that fails at import on this platform
        _note_missing(name, exc)
        return None


_MISSING_LOGGED: set = set()


def _note_missing(name: str, exc: BaseException) -> None:
    if name not in _MISSING_LOGGED:
        _MISSING_LOGGED.add(name)
        log.info("shared module %s unavailable: %s", name, exc)


def core_attr(module_name: str, *names: str) -> Any:
    """The first attribute of ``names`` the shared module defines (None when absent)."""
    module = core(module_name)
    if module is None:
        return None
    for name in names:
        value = getattr(module, name, None)
        if value is not None:
            return value
    return None


def importable(name: str) -> bool:
    """Whether ``import name`` works (a ``sys.modules[name] = None`` block counts as missing)."""
    import sys

    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        import importlib.util

        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _is_mobile() -> bool:
    runtime = core("mobile_runtime")
    try:
        return bool(runtime.is_mobile()) if runtime is not None else False
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Settings access (config snapshot + canonical defaults)
# ---------------------------------------------------------------------------

#: Config keys (desktop names; the Settings tab writes them like ``_save_rendering_settings``).
K_PROVIDER = "manga_ocr_provider"
K_GOOGLE_CREDS = "google_vision_credentials"
K_GOOGLE_CLOUD_CREDS = "google_cloud_credentials"
K_AZURE_KEY = "azure_vision_key"
K_AZURE_ENDPOINT = "azure_vision_endpoint"
K_DOCINTEL_KEY = "azure_document_intelligence_key"
K_DOCINTEL_ENDPOINT = "azure_document_intelligence_endpoint"
K_INPAINT_METHOD = "manga_inpaint_method"
K_LOCAL_MODEL = "manga_local_inpaint_model"
K_SKIP_INPAINT = "manga_skip_inpainting"
K_REPLICATE_KEY = "replicate_api_key"
K_EDIT_ENDPOINT = "custom_image_edit_endpoint"
K_USE_EDIT_ENDPOINT = "use_custom_image_edit_endpoint"
K_SELECTED = "manga_selected_files"
K_SKIPPED = "manga_skipped_processing_files"
K_FOLDER_ROOTS = "manga_selected_folder_roots"
K_SPLIT_SUBFOLDERS = "manga_split_first_level_subfolders"
K_CREATE_CBZ = "manga_create_cbz_at_end"
K_CONSOLIDATE = "manga_auto_consolidate_images"
P_DETECTOR = ("manga_settings", "ocr", "detector_type")
P_RTDETR_VARIANT = ("manga_settings", "ocr", "rtdetr_onnx_variant")
P_BUBBLE_DETECTION = ("manga_settings", "ocr", "bubble_detection_enabled")
P_INPAINT_METHOD = ("manga_settings", "inpainting", "method")
P_LOCAL_METHOD = ("manga_settings", "inpainting", "local_method")


def _lookup(config: Mapping[str, Any], path: Sequence[str]) -> Any:
    node: Any = config
    for part in path:
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


class _MissingType:
    def __repr__(self) -> str:
        return "MISSING"

    def __bool__(self) -> bool:
        return False


_MISSING: Any = _MissingType()


def default_manga_settings() -> dict:
    """The canonical ``manga_settings`` defaults (``manga_settings_defaults``) with the phone
    defaults of ``manga_models`` layered on when the app runs on mobile (desktop: unchanged)."""
    defaults_fn = core_attr("manga_settings_defaults", "default_manga_settings")
    defaults = defaults_fn() if callable(defaults_fn) else {}
    apply_mobile = core_attr("manga_models", "apply_mobile_defaults")
    if callable(apply_mobile):
        try:
            defaults = apply_mobile(defaults)
        except Exception:
            log.debug("apply_mobile_defaults failed", exc_info=True)
    return dict(defaults or {})


def top_level_defaults() -> dict:
    """The top-level ``manga_*`` defaults the manga tab runs with (+ the phone defaults)."""
    defaults = core_attr("manga_settings_defaults", "MANGA_TOP_LEVEL_DEFAULTS")
    defaults = copy.deepcopy(dict(defaults)) if isinstance(defaults, Mapping) else {}
    apply_mobile = core_attr("manga_models", "apply_mobile_top_level_defaults")
    if callable(apply_mobile):
        try:
            defaults = dict(apply_mobile(defaults))
        except Exception:
            log.debug("apply_mobile_top_level_defaults failed", exc_info=True)
    return defaults


def _deep_merge(base: dict, update: Mapping) -> dict:
    deep_merge = core_attr("manga_settings_defaults", "deep_merge")
    if callable(deep_merge):
        return deep_merge(base, copy.deepcopy(dict(update)))
    for key, value in update.items():  # pragma: no cover - without the shared module
        if isinstance(base.get(key), dict) and isinstance(value, Mapping):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def merged_manga_settings(config: Mapping[str, Any]) -> dict:
    """``config['manga_settings']`` over ``default_manga_settings()`` (``merge_manga_settings`` order)."""
    stored = (config or {}).get("manga_settings")
    return _deep_merge(default_manga_settings(), stored if isinstance(stored, Mapping) else {})


def effective_setting(config: Mapping[str, Any], key: Any, default: Any = None) -> Any:
    """A stored value, else the canonical manga default, else ``default``.

    ``key`` is a top-level key or a path tuple (``("manga_settings", "ocr", "detector_type")``).
    """
    path = tuple(key) if isinstance(key, (tuple, list)) else (str(key),)
    value = _lookup(config or {}, path)
    if value is not _MISSING:
        return value
    if path[0] == "manga_settings" and len(path) > 1:
        value = _lookup(merged_manga_settings(config or {}), path[1:])
        if value is not _MISSING:
            return value
    if len(path) == 1:
        defaults = top_level_defaults()
        if path[0] in defaults and defaults[path[0]] is not None:
            return copy.deepcopy(defaults[path[0]])
    return default


# ---------------------------------------------------------------------------
# Option catalogs (desktop combo values and labels) and their mobile availability
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptionRow:
    value: str
    label: str
    status: str = "ready"  # ready | needs_key | not_downloaded | downloading | unavailable | off
    chip: str = ""  # status chip text ("Ready", "Needs key", "Not in this build", ...)
    reason: Optional[str] = None  # set when the row is disabled (ReasonChip)
    detail: str = ""  # sub-line (backend, what is missing)
    progress: Optional[float] = None

    @property
    def disabled(self) -> bool:
        return self.reason is not None


#: ``MangaTranslationTab`` OCR provider combo (value, label) in desktop order; PaddleOCR is
#: commented out on desktop and listed here (UI_SPEC §4.6: listed, never hidden).
OCR_PROVIDERS = (
    ("custom-api", "Your Own key"),
    ("google", "Google Cloud Vision"),
    ("azure", "Azure Computer Vision"),
    ("azure-document-intelligence", "📋 Azure Document Intelligence (successor to Azure AI Vision)"),
    ("rapidocr", "⚡ RapidOCR (Fast & Local)"),
    ("manga-ocr", "🇯🇵 Manga OCR (Japanese)"),
    ("hayai-ocr", "🌏 Hayai OCR (CJK, Local)"),
    ("qota-ocr", "Qota-OCR (Korean + CJK, about 27 MB)"),
    ("ppocrv5-korean", "PP-OCRv5 Korean (about 13 MB)"),
    ("paddleocr-vl", "PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)"),
    ("Qwen2-VL", "🇰🇷 Qwen2-VL (Korean)"),
    ("easyocr", "🌏 EasyOCR (Multi-lang)"),
    ("paddleocr", "🐼 PaddleOCR"),
    ("doctr", "📄 DocTR"),
)

#: Inpainting method radio buttons in desktop order (+ the Skip Inpainter toggle shown as the first
#: choice). 'api' is the custom image edit endpoint (the desktop local model 'custom-image-edit').
INPAINT_METHODS = (
    ("skip", "Skip"),
    ("cloud", "Replicate (Bad)"),
    ("local", "Local (Light-weight)"),
    ("api", "API (Recommended)"),
    ("hybrid", "Hybrid (Trash)"),
)
#: The local model of the API method (``manga_local_inpaint_model``), not listed under Local.
IMAGE_EDIT_MODEL = "custom-image-edit"
IMAGE_EDIT_LABEL = "Custom image edit endpoint"
#: Local model combo (desktop order).
LOCAL_INPAINT_MODELS = (
    ("aot", "AOT (Torch JIT)"),
    ("aot_onnx", "AOT ONNX (Optimized)"),
    ("lama", "LaMa (Torch JIT)"),
    ("lama_onnx", "LaMa ONNX"),
    ("anime", "Anime (Torch JIT)"),
    ("anime_onnx", "Anime ONNX"),
    ("mat", "MAT (Torch JIT)"),
    ("ollama", "Ollama"),
    ("sd_local", "Stable Diffusion (local)"),
)
ONNX_INPAINT_MODELS = frozenset({"aot_onnx", "lama_onnx", "anime_onnx"})

#: MangaSettingsDialog detector types (``manga_settings.ocr.detector_type``).
DETECTORS = (
    ("rtdetr_onnx", "RT-DETR (ONNX)"),
    ("rtdetr", "RT-DETR (PyTorch)"),
    ("yolo", "YOLOv8"),
    ("custom", "Custom Model"),
)

#: Short chips for the reasons ``settings_schema`` gives torch-only / non-functional values (their full
#: sentence stays the ReasonChip detail): matched on the reason text, case-insensitively.
REASON_CHIPS = (("pytorch", "Needs PyTorch"), ("torch", "Needs PyTorch"), ("ensemble", "Needs PyTorch"),
                ("not functional", "Not functional"))


def chip_text(reason: Optional[str], label: Optional[str] = None) -> str:
    """The short ReasonChip text of a reason ("Needs PyTorch · not available on mobile." -> "Needs PyTorch").

    A known reason gets its fixed chip (``REASON_CHIPS``); otherwise the first clause, unless that
    only repeats the row's ``label`` ("RT-DETR (PyTorch)" -> "RT-DETR"), and never cut mid-word."""
    full = str(reason or "").strip()
    lowered = full.lower()
    for needle, chip in REASON_CHIPS:
        if needle in lowered:
            return chip
    text = full
    for sep in (" · ", " (", ". ", "; "):
        if sep in text:
            text = text.split(sep, 1)[0]
    text = text.rstrip(".")
    if label and text and str(label).lower().startswith(text.lower()):
        text = "Not available on mobile"
    if len(text) <= 32:
        return text
    cut = text[:31].rsplit(" ", 1)[0].rstrip(" ,;:")
    return (cut or text[:30]) + "…"


def value_reason(key: str, value: Any, *, mobile: Optional[bool] = None) -> Optional[str]:
    """Why ``value`` of the combo ``key`` cannot run here (None when it can).

    The rules are ``settings_schema``'s (``is_value_available``: torch-only OCR providers,
    detectors and inpainters, the non-functional ollama / sd_local, Hybrid); the desktop never
    disables anything. The value stays listed (disabled, with the reason) and a stored value
    round-trips untouched.
    """
    if mobile is None:
        mobile = _is_mobile()
    if not mobile:
        return None
    check = core_attr("settings_schema", "is_value_available")
    if not callable(check):
        return None
    try:
        ok, reason = check(key, value, "mobile")
    except Exception:
        log.debug("settings_schema.is_value_available failed", exc_info=True)
        return None
    return None if ok else (str(reason or "") or "Not available on mobile")


def _kept_note(reason: str) -> str:
    return f"{reason}\n\nYour saved choice is kept for the desktop app."


# ---------------------------------------------------------------------------
# OCR provider status (desktop _check_provider_status rules; display only)
# ---------------------------------------------------------------------------


def _google_credentials_problem(path: str) -> Optional[str]:
    """``_validate_google_credentials``: a service-account JSON file."""
    if not path:
        return "Credentials needed"
    if not os.path.exists(path):
        return "Credentials file not found"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return "Invalid credentials JSON"
    if not isinstance(data, Mapping):
        return "Invalid credentials JSON"
    if any(k not in data for k in ("type", "project_id", "private_key", "client_email")):
        return "Invalid credentials JSON"
    if str(data.get("type", "")).lower() != "service_account":
        return "Invalid credentials JSON"
    return None


def google_backend() -> Optional[str]:
    """``"SDK"`` (google-cloud-vision), ``"REST"`` (google_vision_rest) or None."""
    if importable("google.cloud.vision"):
        return "SDK"
    if core("google_vision_rest") is not None:
        return "REST"
    return None


def azure_docintel_backend() -> Optional[str]:
    """``"SDK"`` (azure-ai-formrecognizer, what ``ocr_manager`` imports), ``"REST"``
    (``azure_document_intelligence_rest``, mobile) or None."""
    if importable("azure.ai.formrecognizer"):
        return "SDK"
    if core("azure_document_intelligence_rest") is not None:
        return "REST"
    return None


def rapidocr_reason() -> Optional[str]:
    missing = [name for name in ("rapidocr_onnxruntime", "pyclipper", "shapely") if not importable(name)]
    if missing:
        return f"{NOT_IN_BUILD} (no Android / iOS wheels: {', '.join(missing)})"
    return None


def ocr_provider_rows(config: Mapping[str, Any], *, mobile: Optional[bool] = None,
                      model_status: Optional[Callable[[str], Any]] = None) -> list:
    """One ``OptionRow`` per desktop OCR provider with its status chip (UI_SPEC §4.6)."""
    if mobile is None:
        mobile = _is_mobile()
    cfg = config or {}
    rows: list = []
    for value, label in OCR_PROVIDERS:
        if value_reason(K_PROVIDER, value, mobile=mobile):
            continue  # U12 item 1: never listed on mobile (PyTorch-only / not functional here)
        if value == "custom-api":
            detection = effective_setting(cfg, P_BUBBLE_DETECTION, True)
            detail = "Uses the translation model, its API key and the Vision key pool"
            if not detection:
                rows.append(OptionRow(value, label, "ready", "Ready", None,
                                      "Enable AI bubble detection for best results"))
            else:
                rows.append(OptionRow(value, label, "ready", "Ready", None, detail))
        elif value == "google":
            backend = google_backend()
            if backend is None:
                continue  # not in this build: not listed (U12 item 1)
            problem = _google_credentials_problem(str(cfg.get(K_GOOGLE_CREDS) or cfg.get(K_GOOGLE_CLOUD_CREDS) or ""))
            detail = f"Google Vision {backend}"
            rows.append(OptionRow(value, label, "needs_key" if problem else "ready",
                                  "Needs key" if problem else "Ready", None,
                                  f"{detail} · {problem}" if problem else detail))
        elif value == "azure":
            if not importable("azure.ai.vision.imageanalysis"):
                continue  # not in this build: not listed (U12 item 1)
            ok = bool(str(cfg.get(K_AZURE_KEY) or "").strip())
            rows.append(OptionRow(value, label, "ready" if ok else "needs_key", "Ready" if ok else "Needs key", None,
                                  "Azure AI Vision SDK" if ok else "Key needed"))
        elif value == "azure-document-intelligence":
            backend = azure_docintel_backend()
            if backend is None:
                continue  # not in this build: not listed (U12 item 1)
            key = str(cfg.get(K_AZURE_KEY) or cfg.get(K_DOCINTEL_KEY) or "").strip()
            endpoint = str(cfg.get(K_AZURE_ENDPOINT) or cfg.get(K_DOCINTEL_ENDPOINT) or "").strip()
            if key and endpoint:
                rows.append(OptionRow(value, label, "ready", "Ready", None, f"Document Intelligence {backend}"))
            else:
                rows.append(OptionRow(value, label, "needs_key", "Needs key", None,
                                      "Endpoint needed" if key else "Key & Endpoint needed"))
        elif value == "rapidocr":
            missing = rapidocr_reason()
            if missing:
                continue  # not in this build: not listed (U12 item 1)
            status = model_status("rapidocr") if model_status is not None else None
            rows.append(_model_backed_row(value, label, status, "RapidOCR ONNX models"))
        elif value == "hayai-ocr":
            if not importable("onnxruntime") or not ocr_model_ids(value):
                continue  # not in this build: not listed (U12 item 1)
            status = (_combined_model_status([model_status(i) for i in ocr_model_ids(value)])
                      if model_status is not None else None)
            what = ("Reads each detected bubble on this device · Japanese, Chinese, Korean, English"
                    if effective_setting(cfg, P_BUBBLE_DETECTION, True)
                    else "Enable AI bubble detection: Hayai OCR reads bubble crops")
            rows.append(_model_backed_row(value, label, status, what))
        elif value in ("qota-ocr", "ppocrv5-korean", "paddleocr-vl"):
            # the kpage novel OCR models, reading each detected bubble crop (desktop ocr_manager)
            if value == "paddleocr-vl":
                # a llama-server on desktop, the app's own llama.cpp engine here (paddleocr_vl)
                available = core_attr("paddleocr_vl", "available")
                reason = available() if callable(available) else "Not in this build"
                if reason and mobile:
                    continue  # not in this build: not listed (U12 item 1)
                if reason:
                    rows.append(OptionRow(value, label, "unavailable", "Not on this machine", reason))
                    continue
            elif rapidocr_reason() or not ocr_model_ids(value):
                continue  # not in this build: not listed (U12 item 1)
            status = (_combined_model_status([model_status(i) for i in ocr_model_ids(value)])
                      if model_status is not None else None)
            what = (LOCAL_MODEL_OCR_WHAT[value] if effective_setting(cfg, P_BUBBLE_DETECTION, True)
                    else "Enable AI bubble detection: this model reads bubble crops")
            rows.append(_model_backed_row(value, label, status, what))
        else:
            rows.append(OptionRow(value, label, "ready", "Ready"))
    return rows


#: The sub-line of the kpage OCR model rows (what the model reads; it downloads on first use).
LOCAL_MODEL_OCR_WHAT = {
    "qota-ocr": "Reads each detected bubble on this device · Korean mixed with Japanese, Chinese, English",
    "ppocrv5-korean": "Reads each detected bubble on this device · Korean",
    "paddleocr-vl": "Reads each detected bubble with PaddleOCR-VL on llama.cpp · slow without a GPU",
}


def ocr_model_ids(provider: str) -> list:
    """The registry keys of the model files an OCR provider loads (``manga_models.specs_for_ocr_provider``;
    Hayai OCR: vision encoder, decoder, tokenizer), [] for the others."""
    finder = core_attr("manga_models", "specs_for_ocr_provider")
    try:
        return [spec.key for spec in finder(provider)] if callable(finder) else []
    except Exception:
        return []


def _combined_model_status(entries: Sequence[Any]) -> Any:
    """One status for a provider's model files: downloading (byte-weighted progress) > missing /
    error > ready; None when a file has no status (no model manager)."""
    if not entries or any(e is None for e in entries):
        return None
    states = [getattr(e, "status", "ready") for e in entries]
    for e in entries:
        if getattr(e, "status", "") == "unavailable":
            return e
    if "downloading" in states:
        sizes = [float(getattr(e, "size", 0) or 0) for e in entries]
        total = sum(sizes) or 1.0
        done = sum(size * (1.0 if getattr(e, "status", "") in ("ready", "loaded")
                           else float(getattr(e, "progress", 0.0) or 0.0) if getattr(e, "status", "") == "downloading"
                           else 0.0) for e, size in zip(entries, sizes))
        return ModelEntry("ocr", "ocr", kind="ocr", status="downloading", progress=min(1.0, done / total))
    for e in entries:
        if getattr(e, "status", "") in ("missing", "error"):
            return e
    return entries[0]


def _model_backed_row(value: str, label: str, status: Any, what: str) -> "OptionRow":
    if status is None:
        return OptionRow(value, label, "ready", "Ready", None, what)
    state = getattr(status, "status", "ready")
    if state == "downloading":
        pct = int(round(float(getattr(status, "progress", 0.0) or 0.0) * 100))
        return OptionRow(value, label, "downloading", f"Downloading {pct}%", None, what,
                         progress=getattr(status, "progress", None))
    if state in ("missing", "error"):
        return OptionRow(value, label, "not_downloaded", "Model not downloaded", None, what)
    if state == "unavailable":
        reason = getattr(status, "reason", None) or NOT_IN_BUILD
        return OptionRow(value, label, "unavailable", NOT_IN_BUILD, reason)
    return OptionRow(value, label, "ready", "Ready", None, what)


def detector_rows(*, mobile: Optional[bool] = None) -> list:
    key = ".".join(P_DETECTOR)
    rows = []
    for value, label in DETECTORS:
        if value_reason(key, value, mobile=mobile):
            continue  # U12 item 1: never listed on mobile
        rows.append(OptionRow(value, label, "ready", chip_text(None, label), None))
    return rows


def inpaint_method_rows(*, mobile: Optional[bool] = None) -> list:
    rows = []
    for value, label in INPAINT_METHODS:
        if value != "skip" and value_reason(K_INPAINT_METHOD, value, mobile=mobile):
            continue  # U12 item 1: never listed on mobile
        rows.append(OptionRow(value, label, "ready", chip_text(None, label), None))
    return rows


def local_model_rows(*, mobile: Optional[bool] = None) -> list:
    rows = []
    for value, label in LOCAL_INPAINT_MODELS:
        if value_reason(K_LOCAL_MODEL, value, mobile=mobile):
            continue  # U12 item 1: never listed on mobile
        rows.append(OptionRow(value, label, "ready", chip_text(None), None, ""))
    return rows


def _stored_inpaint_choice(config: Mapping[str, Any]) -> tuple:
    """(stored method, local model), Skip aside. The old 'local' + 'custom-image-edit' pair reads as
    the API method (desktop ``manga_models.migrate_inpaint_method``), whose local model is always
    'custom-image-edit'. On a phone the local model is the one a run loads (``run_model_view``)."""
    cfg = run_model_view(config) if _is_mobile() else (config or {})
    # the tab reads manga_local_inpaint_model (default 'anime_onnx'; the phone default on mobile)
    local = str(effective_setting(cfg, K_LOCAL_MODEL, "anime_onnx") or "anime_onnx")
    if local == "qwen_image_edit":  # desktop migration: qwen_image_edit became custom-image-edit
        local = IMAGE_EDIT_MODEL
    method = str(cfg.get(K_INPAINT_METHOD) or effective_setting(cfg, P_INPAINT_METHOD, "local") or "local")
    if method == "api" or (method == "local" and local == IMAGE_EDIT_MODEL):
        method, local = "api", IMAGE_EDIT_MODEL
    return method, local


def current_inpaint_choice(config: Mapping[str, Any]) -> tuple:
    """(method, local model) as the inpainting group shows them: Skip wins (``manga_skip_inpainting``)."""
    method, local = _stored_inpaint_choice(config)
    if bool(effective_setting(config or {}, K_SKIP_INPAINT, False)):
        method = "skip"
    return method, local


def inpaint_migration_updates(config: Mapping[str, Any]) -> dict:
    """The writes that move an old 'local' + 'custom-image-edit' config to the API method (both
    copies of the method and the model; the Skip toggle is left alone); {} when nothing changes."""
    cfg = config or {}
    if _stored_inpaint_choice(cfg)[0] != "api":
        return {}
    wanted = {K_INPAINT_METHOD: "api", P_INPAINT_METHOD: "api", K_LOCAL_MODEL: IMAGE_EDIT_MODEL,
              P_LOCAL_METHOD: IMAGE_EDIT_MODEL}
    return {key: value for key, value in wanted.items()
            if (cfg.get(key) if isinstance(key, str) else _lookup(cfg, key)) != value}


def inpaint_choice_updates(method: str, local: Optional[str] = None) -> dict:
    """The config writes of picking ``method`` (and ``local``) — the keys ``_save_rendering_settings``
    writes for the inpainting group (nested + top-level copies, the Skip toggle)."""
    updates: dict = {}
    if method == "skip":
        updates[K_SKIP_INPAINT] = True
        return updates
    updates[K_SKIP_INPAINT] = False
    if method == "api":  # the API method is the custom-image-edit inpainter
        local = IMAGE_EDIT_MODEL
    updates[K_INPAINT_METHOD] = method
    updates[P_INPAINT_METHOD] = method
    if local:
        updates[K_LOCAL_MODEL] = local
        updates[P_LOCAL_METHOD] = local
    return updates


def inpaint_status(config: Mapping[str, Any], *, model_status: Optional[Callable[[str], Any]] = None,
                   mobile: Optional[bool] = None) -> OptionRow:
    """The inpainting method row's chip: Preloaded · Loading · Not downloaded · Needs key."""
    method, local = current_inpaint_choice(config)
    cfg = config or {}
    if method == "skip":
        return OptionRow("skip", "Skip", "off", "Off", None, "Text is drawn over the original image")
    reason = value_reason(K_INPAINT_METHOD, method, mobile=mobile)
    if reason:
        return OptionRow(method, dict(INPAINT_METHODS).get(method, method), "unavailable",
                         chip_text(reason), reason)
    if method == "cloud":
        ok = bool(str(cfg.get(K_REPLICATE_KEY) or "").strip())
        return OptionRow("cloud", "Replicate API", "ready" if ok else "needs_key", "Ready" if ok else "Needs key",
                         None, "Cloud API configured" if ok else "Cloud API not configured")
    if method == "api":
        endpoint = str(cfg.get(K_EDIT_ENDPOINT) or cfg.get("manga_custom-image-edit_model_path") or "").strip()
        return OptionRow(local, IMAGE_EDIT_LABEL, "ready" if endpoint else "needs_key",
                         "Ready" if endpoint else "Needs key", None, endpoint or "Endpoint URL needed")
    reason = value_reason(K_LOCAL_MODEL, local, mobile=mobile)
    label = dict(LOCAL_INPAINT_MODELS).get(local, local)
    if reason:
        return OptionRow(local, label, "unavailable", chip_text(reason), reason)
    status = model_status(local) if model_status is not None else None
    if status is None:
        return OptionRow(local, label, "ready", "Ready")
    state = getattr(status, "status", "ready")
    if state == "loaded":
        return OptionRow(local, label, "ready", "Preloaded", None, getattr(status, "path", "") or "")
    if state == "loading":
        return OptionRow(local, label, "downloading", "Loading", None)
    if state == "downloading":
        pct = int(round(float(getattr(status, "progress", 0.0) or 0.0) * 100))
        return OptionRow(local, label, "downloading", f"Downloading {pct}%", None,
                         progress=getattr(status, "progress", None))
    if state in ("missing", "error"):
        return OptionRow(local, label, "not_downloaded", "Not downloaded", None,
                         getattr(status, "error", "") or "Download the model in Settings › Inpainting")
    if state == "unavailable":
        return OptionRow(local, label, "unavailable", NOT_IN_BUILD, getattr(status, "reason", None) or NOT_IN_BUILD)
    return OptionRow(local, label, "ready", "Ready", None, getattr(status, "path", "") or "")


# ---------------------------------------------------------------------------
# Rendering presets / reset / image-edit endpoint test (shared helpers only)
# ---------------------------------------------------------------------------


def _config_updates(value: Any) -> dict:
    """``{key or path tuple: value}`` from a shared helper's result (dotted keys become paths)."""
    out: dict = {}
    for key, item in dict(value or {}).items():
        if isinstance(key, str) and key.startswith("manga_settings."):
            out[tuple(key.split("."))] = item
        else:
            out[tuple(key) if isinstance(key, list) else key] = item
    return out


#: preset -> its config writes. The desktop presets set constants (``_set_font_preset``), so the
#: measured writes do not depend on the config and are computed once per session.
_PRESET_CACHE: dict = {}
_PRESET_LOCK = threading.Lock()


class PresetsBusy(RuntimeError):
    """The presets are measured on scratch manga tabs, which write ``os.environ``: that waits
    for the running job (it owns the process state, ``job_runner.JOB_LOCK``)."""


def presets_available() -> bool:
    """Whether this build has the shared presets (cheap: manga_settings_defaults is stdlib only)."""
    if callable(core_attr("manga_settings_defaults", "font_preset_updates", "font_preset_config_updates")):
        return True
    return isinstance(core_attr("manga_settings_defaults", "FONT_PRESET_UPDATES", "FONT_PRESETS"), Mapping)


def cached_font_preset_updates(preset: str) -> Optional[dict]:
    """The preset's config writes when already measured in this session (UI loop safe), else None."""
    with _PRESET_LOCK:
        cached = _PRESET_CACHE.get(preset)
    return copy.deepcopy(cached) if cached is not None else None


def font_preset_updates(preset: str) -> dict:
    """Blocking (io pool): config writes of the Manga / Manhwa / Large Text presets (desktop
    ``_set_font_preset`` + ``_save_rendering_settings``), from ``manga_settings_defaults``;
    empty without it. The shared helper runs the moved desktop method on scratch headless tabs
    whose set-up writes ``os.environ`` (and puts it back), so it runs under
    ``job_runner.JOB_LOCK`` like anything else that builds an owner, never while a job owns the
    process state (``PresetsBusy``); the result is cached for the session."""
    cached = cached_font_preset_updates(preset)
    if cached is not None:
        return cached
    func = core_attr("manga_settings_defaults", "font_preset_updates", "font_preset_config_updates")
    if callable(func):
        job_lock = core_attr("job_runner", "JOB_LOCK")
        if job_lock is not None and not job_lock.acquire(blocking=False):
            raise PresetsBusy("Presets can be applied once the running job has finished")
        try:
            updates = _config_updates(func(preset))
        except Exception:
            log.exception("font_preset_updates(%s) failed", preset)
            return {}
        finally:
            if job_lock is not None:
                job_lock.release()
        if updates:
            with _PRESET_LOCK:
                _PRESET_CACHE[preset] = copy.deepcopy(updates)
        return updates
    presets = core_attr("manga_settings_defaults", "FONT_PRESET_UPDATES", "FONT_PRESETS")
    if isinstance(presets, Mapping) and isinstance(presets.get(preset), Mapping):
        return _config_updates(presets[preset])
    return {}


_RESET_KEY = "__rendering_reset__"


def rendering_reset_available() -> bool:
    """Whether this build has the shared Rendering › Reset values (cheap: manga_settings_defaults)."""
    if callable(core_attr("manga_settings_defaults", "rendering_reset_updates")):
        return True
    return isinstance(core_attr("manga_settings_defaults", "RENDERING_RESET_UPDATES", "RENDERING_RESET_DEFAULTS"),
                      Mapping)


def cached_rendering_reset_updates() -> Optional[dict]:
    """The reset's config writes when already measured in this session (UI loop safe), else None."""
    with _PRESET_LOCK:
        cached = _PRESET_CACHE.get(_RESET_KEY)
    return copy.deepcopy(cached) if cached is not None else None


def rendering_reset_updates() -> dict:
    """Blocking (io pool): config writes of Rendering › Reset to Defaults (desktop
    ``_reset_rendering_to_defaults``: ``manga_settings_defaults.RENDERING_RESET_VALUES`` saved through
    ``_save_rendering_settings``). Measured on scratch headless tabs like the font presets, so it runs
    under ``job_runner.JOB_LOCK`` (``PresetsBusy`` while a job owns the process state); cached for the
    session (the values do not depend on the config)."""
    cached = cached_rendering_reset_updates()
    if cached is not None:
        return cached
    func = core_attr("manga_settings_defaults", "rendering_reset_updates")
    if callable(func):
        job_lock = core_attr("job_runner", "JOB_LOCK")
        if job_lock is not None and not job_lock.acquire(blocking=False):
            raise PresetsBusy("Reset can be applied once the running job has finished")
        try:
            updates = _config_updates(func({}))
        except Exception:
            log.exception("rendering_reset_updates failed")
            return {}
        finally:
            if job_lock is not None:
                job_lock.release()
        if updates:
            with _PRESET_LOCK:
                _PRESET_CACHE[_RESET_KEY] = copy.deepcopy(updates)
        return updates
    value = core_attr("manga_settings_defaults", "RENDERING_RESET_UPDATES", "RENDERING_RESET_DEFAULTS")
    return _config_updates(value) if isinstance(value, Mapping) else {}


def mask_preset_rows() -> list:
    """``[(preset id, button text)]`` of the manga settings dialog's mask quick presets (shared
    ``manga_settings_defaults.MASK_PRESETS``); empty without it."""
    presets = core_attr("manga_settings_defaults", "MASK_PRESETS")
    if not isinstance(presets, Mapping):
        return []
    return [(str(pid), str(entry[0])) for pid, entry in presets.items()
            if isinstance(entry, (tuple, list)) and entry]


def mask_preset_updates(preset: str) -> dict:
    """Config writes of a mask preset (desktop ``_set_mask_preset`` + Save), shared helper."""
    func = core_attr("manga_settings_defaults", "mask_preset_updates")
    if not callable(func):
        return {}
    try:
        return _config_updates(func(preset))
    except Exception:
        log.exception("mask_preset_updates(%s) failed", preset)
        return {}


def model_info_text(model_type: str) -> str:
    """The desktop Model Information text of a local inpainting model (``manga_models.model_info``)."""
    func = core_attr("manga_models", "model_info")
    if callable(func):
        try:
            return str(func(model_type) or "")
        except Exception:
            log.exception("model_info(%s) failed", model_type)
    return ""


def test_image_edit_endpoint(config: Mapping[str, Any]) -> str:
    """Blocking: the custom image-edit endpoint check (desktop ``_test_custom_image_edit_endpoint``,
    shared helper); returns the message the desktop shows."""
    func = core_attr("manga_env", "test_custom_image_edit_endpoint", "check_custom_image_edit_endpoint")
    if not callable(func):
        raise RuntimeError("The endpoint test needs the shared manga module (manga_env)")
    result = func(dict(config or {}))
    if isinstance(result, tuple):
        # (ok, status label, message box text): the desktop shows both
        parts = [str(part) for part in result[1:] if str(part or "").strip()]
        return "\n".join(dict.fromkeys(parts))
    return str(result or "")


# ---------------------------------------------------------------------------
# Files tab model (manga_files_core)
# ---------------------------------------------------------------------------


class _MainGuiConfig:
    """``main_gui`` for the moved Files methods: ``config`` + ``save_config`` (sparse writes back)."""

    def __init__(self, config: dict, on_save: Optional[Callable[[dict], Any]] = None) -> None:
        self.config = config
        self._on_save = on_save
        self.saves = 0

    def save_config(self, *args: Any, **kwargs: Any) -> None:
        self.saves += 1
        if self._on_save is not None:
            self._on_save(self.config)


class _HostLog:
    """First in the host's MRO: the moved code's log lines go to the Files tab (not stdout)."""

    def _log(self, message: Any = "", level: str = "info", *args: Any, **kwargs: Any) -> None:
        self.logs.append((str(message), level))
        if self._log_fn is not None:
            try:
                self._log_fn(str(message))
            except Exception:
                pass


class _MobileFilesHost:
    """Before the moved mixins in the host's MRO: two moved methods run unchanged (``super()``) in
    the setting a mobile manga job uses.

    * ``_refresh_manga_selection_status``: the glossary auto-load every selection change triggers
      (``_persist_selected_files`` / ``_load_persisted_files``) looks where a mobile manga job writes
      the generated glossary: ``<source>/Glossary`` and ``<GLOSSARION_DATA_DIR>/MangaGlossary_Backup``,
      i.e. without an output override (``manga_output_view``). While another job owns the process
      state it runs as before and marks the glossary state stale (``glossary_stale``;
      ``MangaFileList.refresh_glossary`` once the job is over).
    * ``_add_cbz_archive_images``: every CBZ (added directly, found in a picked folder or in an
      extracted ZIP) is extracted under ``<cbz root>/<archive id>/<name>`` (``_archive_key``), so two
      archives with the same name never share an extraction folder (the app's CBZ root outlives the
      session, unlike the desktop's per-session ``mkdtemp``).
    """

    glossary_stale = False

    def _refresh_manga_selection_status(self, *, allow_autoload: bool = True) -> None:
        refresh = super()._refresh_manga_selection_status  # type: ignore[misc]
        config = self.main_gui.config  # type: ignore[attr-defined]
        with manga_output_view(busy_ok=True) as active:
            if not active:
                if allow_autoload:
                    self.glossary_stale = True
                return refresh(allow_autoload=allow_autoload)
            hidden = config.pop("output_directory", _NOT_SET) if _is_mobile() else _NOT_SET
            try:
                return refresh(allow_autoload=allow_autoload)
            finally:
                if hidden is not _NOT_SET:
                    config["output_directory"] = hidden

    def _add_cbz_archive_images(self, path: str, image_extensions: set) -> int:
        add = super()._add_cbz_archive_images  # type: ignore[misc]
        root = self._ensure_cbz_temp_root()  # type: ignore[attr-defined]
        if not root:
            return add(path, image_extensions)
        self.cbz_temp_root = os.path.join(root, _archive_key(path))
        try:
            return add(path, image_extensions)
        finally:
            self.cbz_temp_root = root


_NOT_SET = object()


class _FilesHostBase:
    """The ``MangaTranslationTab`` attributes the moved Files / glossary methods read."""

    def __init__(self, config: Optional[dict] = None, *, on_save: Optional[Callable[[dict], Any]] = None,
                 temp_root: Optional[str] = None, log_fn: Optional[Callable[[str], Any]] = None) -> None:
        self.main_gui = _MainGuiConfig(dict(config or {}), on_save)
        self.selected_files: list = []
        self.skipped_processing_files: set = set()
        self.manga_image_range_value = ""
        self.manga_selected_folder_roots: list = []
        self.manga_split_first_level_subfolders_value = bool((config or {}).get(K_SPLIT_SUBFOLDERS, False))
        self.cbz_jobs: dict = {}
        self.cbz_image_to_job: dict = {}
        self.cbz_temp_root = temp_root
        self.manga_process_group_index = 0
        self._manga_processing_files = None
        self._current_image_path = None
        self.logs: list = []
        self._log_fn = log_fn
        files_core = core("manga_files_core")
        shim = getattr(files_core, "FileListShim", None) if files_core is not None else None
        self.file_listbox = shim(self) if shim is not None else None
        self.sync_config(self.main_gui.config)

    def sync_config(self, config: Mapping[str, Any]) -> None:
        """Take the current config (the store is the source of truth; the tab keeps copies)."""
        self.main_gui.config = dict(config or {})
        cfg = self.main_gui.config
        self.manga_custom_glossary_path = str(cfg.get("manga_custom_glossary_path") or "")
        self.manga_generated_glossary_path = str(cfg.get("manga_generated_glossary_path") or "")
        self.manga_glossary_auto_load_suppressed = bool(cfg.get("manga_glossary_auto_load_suppressed", False))
        self.manga_glossary_auto_load_suppressed_root = str(cfg.get("manga_glossary_auto_load_suppressed_root") or "")


_HOST_CLASS: dict = {}


def _files_mixins() -> tuple:
    """``MangaOcrSessionMixin`` (OCR export folder / names) + ``MangaEnvMixin`` (the glossary
    auto-load the selection triggers) + ``MangaFilesMixin`` + ``MangaHooksMixin``: the classes
    ``MangaTranslationTab`` inherits the moved methods from."""
    files_core = core("manga_files_core")
    if files_core is None:
        return ()
    found = []
    env = core("manga_env")
    for name in ("MangaOcrSessionMixin", "MangaEnvMixin"):
        cls = getattr(env, name, None) if env is not None else None
        if cls is not None:
            found.append(cls)
    for name in ("MangaFilesMixin", "MangaHooksMixin"):
        cls = getattr(files_core, name, None)
        if cls is not None:
            found.append(cls)
    return tuple(found)


def _files_host_class() -> type:
    mixins = _files_mixins()
    key = tuple(id(m) for m in mixins)
    cls = _HOST_CLASS.get(key)
    if cls is None:
        cls = type("MangaFilesHost", (_HostLog, _MobileFilesHost, *mixins, _FilesHostBase), {})
        _HOST_CLASS.clear()
        _HOST_CLASS[key] = cls
    return cls


def natural_sort_key(text: str) -> Any:
    func = core_attr("manga_files_core", "_natural_sort_key")
    if callable(func):
        return func(text)
    return str(text).lower()


@dataclass(frozen=True)
class FileGroup:
    root: str
    name: str
    files: tuple


#: Config keys the moved Files / glossary code writes on ``main_gui.config`` (written back).
_HOST_SAVED_KEYS = (K_SELECTED, K_SKIPPED, K_FOLDER_ROOTS, "manga_generated_glossary_path",
                    "manga_glossary_auto_load_suppressed", "manga_glossary_auto_load_suppressed_root")
_SKIPPED_FOLDERS = ("glossary", "ocr text", "mangaglossary_backup", "__macosx")


def _safe_extract(archive: str, target: str) -> str:
    """Extract a ZIP into ``target`` (no member may escape it): into ``<target>.part`` first,
    renamed into place when complete, so an interrupted extraction is never reused."""
    partial = target + ".part"
    if os.path.isdir(partial):
        import shutil

        shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial, exist_ok=True)
    root = os.path.realpath(partial)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            dest = os.path.realpath(os.path.join(partial, member.filename))
            if dest != root and not dest.startswith(root + os.sep):
                raise ValueError(f"Unsafe path in the archive: {member.filename}")
        zf.extractall(partial)
    os.replace(partial, target)
    return target


def _archive_key(path: str) -> str:
    """A short id of an archive file (path, size, modification time). A ZIP / CBZ is extracted
    under ``<root>/<id>/<name>``: a different archive that reuses a name (the Inbox reuses a deleted
    copy's name; a re-exported archive) gets a fresh folder, the same archive added again reuses
    its extraction, and the folder the user sees keeps the archive's name."""
    try:
        stat = os.stat(path)
        identity = f"{os.path.normcase(os.path.abspath(path))}|{stat.st_size}|{stat.st_mtime_ns}"
    except OSError:
        identity = os.path.normcase(os.path.abspath(path))
    return hashlib.sha1(identity.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def _under(path: str, folder: str) -> bool:
    try:
        folder = os.path.normcase(os.path.abspath(folder))
        return os.path.commonpath([folder, os.path.normcase(os.path.abspath(path))]) == folder
    except ValueError:
        return False


#: Prefs key (mobile_state.json, mobile-only state) of the CBZ archives in the Files selection:
#: ``{archive: {"extract_dir", "out_dir"}}`` (the desktop tab keeps ``cbz_jobs`` in memory only;
#: phones restart the app often, and the extracted pages must still be packed back after that).
PREFS_CBZ_JOBS = "manga_cbz_jobs"


class MangaFileList:
    """The Files tab state (UI_SPEC §4.6 Files) over the moved ``MangaFilesMixin`` methods.

    ``host`` carries the ``MangaTranslationTab`` attributes (selected files in visible order,
    skip keys, image range, folder roots, CBZ jobs) and runs the desktop methods unchanged:
    ``_add_dropped_manga_paths`` (images, CBZ archives, folders), ``_sort_files``,
    ``_toggle_skip_processing_for_path``, ``_parse_manga_image_range``,
    ``_manga_range_filtered_files``, ``_manga_process_groups_for_paths``,
    ``_persist_selected_files`` / ``_load_persisted_files`` (the desktop keys, written back
    through ``save(updates)``), ``_finalize_cbz_jobs`` and ``_create_cbz_from_isolated_folders``.
    Every mutation holds a lock (the tab runs them on the io pool). The CBZ jobs of the
    selection persist in ``prefs`` (``PREFS_CBZ_JOBS``). Output lookups and the glossary
    auto-load see the folders as a mobile manga job does (``_output_view``, ``_MobileFilesHost``).
    """

    SORTS = ("name", "numeric", "date", "reverse")

    def __init__(self, config: Optional[Mapping[str, Any]] = None, *,
                 save: Optional[Callable[[dict], Any]] = None, temp_root: Optional[str] = None,
                 log_fn: Optional[Callable[[str], Any]] = None,
                 config_source: Optional[Callable[[], Mapping[str, Any]]] = None,
                 folders_root: Optional[str] = None, prefs: Any = None) -> None:
        self._save = save
        self._config_source = config_source
        self.prefs = prefs
        self.cbz_root = temp_root or ""
        self.folders_root = folders_root or (os.path.join(os.path.dirname(temp_root), "folders") if temp_root else "")
        self.lock = threading.RLock()
        self._ocr_dir_cache = ""
        cls = _files_host_class()
        self.host = cls(dict(config or {}), on_save=self._on_host_save, temp_root=temp_root, log_fn=log_fn)

    @property
    def available(self) -> bool:
        return bool(_files_mixins())

    def _require(self) -> None:
        if not self.available:
            raise RuntimeError(MISSING_CORE + " (manga_files_core)")

    def _sync(self) -> None:
        if self._config_source is not None:
            try:
                self.host.sync_config(self._config_source())
            except Exception:
                log.debug("reading the config for the manga files failed", exc_info=True)

    @contextlib.contextmanager
    def _output_view(self) -> Iterator[None]:
        """Run moved methods that locate outputs as a mobile manga job sees them: the current
        config without a desktop ``output_directory`` and no ``OUTPUT_DIRECTORY``
        (``manga_output_view``; ``MangaBusy`` while a job owns the process state)."""
        with self.lock:
            self._sync()
            if _is_mobile():
                self.host.main_gui.config.pop("output_directory", None)
            with manga_output_view():
                yield

    # ---- state -------------------------------------------------------------------------------

    @property
    def files(self) -> list:
        return list(self.host.selected_files)

    @property
    def image_range(self) -> str:
        return str(self.host.manga_image_range_value or "")

    @property
    def split_first_level(self) -> bool:
        return bool(self.host.manga_split_first_level_subfolders_value)

    @property
    def folder_roots(self) -> list:
        return list(self.host.manga_selected_folder_roots or [])

    @property
    def cbz_jobs(self) -> dict:
        return dict(getattr(self.host, "cbz_jobs", {}) or {})

    @property
    def cbz_image_to_job(self) -> dict:
        return dict(getattr(self.host, "cbz_image_to_job", {}) or {})

    def skip_key(self, path: str) -> str:
        method = getattr(self.host, "_skip_key_for_path", None)
        if callable(method):
            return method(path)
        return os.path.normcase(os.path.abspath(os.path.normpath(path)))

    def is_skipped(self, path: str) -> bool:
        method = getattr(self.host, "_is_manually_skipped_processing_file", None)
        if callable(method):
            return bool(method(path))
        return False

    def range_skipped(self, path: str) -> bool:
        """Outside the image range (shown dimmed; not processed)."""
        method = getattr(self.host, "_visible_range_skipped_keys", None)
        if not callable(method):
            return False
        try:
            return self.skip_key(path) in method()
        except Exception:
            return False

    def parse_range(self) -> tuple:
        """(indices or None, error) of the image range, 1-based visible rows (desktop rule)."""
        method = getattr(self.host, "_parse_manga_image_range", None)
        if not callable(method):
            return None, (MISSING_CORE if self.image_range else None)
        return method(len(self.host.selected_files))

    def range_status(self) -> str:
        """The line under the range field: "All images" / "N in range · R of T will run" / the error."""
        indices, error = self.parse_range()
        total = len(self.host.selected_files)
        if error:
            return str(error)
        run = len(self.run_files()[0])
        if indices is None:
            return "All images" if not total else f"All images · {run} of {total} will run"
        return f"{len(indices)} in range · {run} of {total} will run"

    def run_files(self) -> tuple:
        """(files the run processes, error): the range and the per-file skips (``_manga_range_filtered_files``)."""
        method = getattr(self.host, "_manga_range_filtered_files", None)
        if callable(method):
            return method()
        return list(self.host.selected_files), None

    def groups(self) -> list:
        """Process groups (first-level subfolders when "split" is on): ``_manga_process_groups_for_paths``."""
        method = getattr(self.host, "_manga_process_groups_for_paths", None)
        files = self.files
        if not callable(method) or not files:
            return [FileGroup(root="", name="All images", files=tuple(files))] if files else []
        return [FileGroup(root=str(g.get("root") or ""), name=str(g.get("name") or ""),
                          files=tuple(g.get("files") or ())) for g in method(files) or []]

    def _output_path(self, path: str) -> str:
        method = getattr(self.host, "_get_manga_output_path_for_file", None)
        if not callable(method):
            return ""
        try:
            output = str(method(path))
        except Exception:
            return ""
        folder = os.path.dirname(output)
        try:
            if folder and os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)
        except OSError:
            pass
        return output

    def output_path_for(self, path: str) -> str:
        """Where the run writes ``path``'s translated page (``_get_manga_output_path_for_file``,
        as a mobile job sees the output root: ``_output_view``). Raises ``MangaBusy`` while a job
        owns the process state (the caller retries once the job is over: "not known yet" is not
        "not translated").

        The desktop method creates the page's output folder; a folder it had to create for this
        lookup only (still empty) is removed again, so viewing pages leaves no empty folders."""
        with self._output_view():
            return self._output_path(path)

    def existing_outputs(self, paths: Optional[Sequence[str]] = None) -> list:
        """Translated pages already on disk for ``paths`` (default: the run files). Raises
        ``MangaBusy`` while a job owns the process state."""
        found: list = []
        with self._output_view():
            for path in (paths if paths is not None else self.run_files()[0]):
                output = self._output_path(path)
                if output and os.path.isfile(output) and output not in found:
                    found.append(output)
        return found

    # ---- edits ---------------------------------------------------------------------------------

    def add_paths(self, paths: Iterable[str]) -> int:
        """Images, CBZ archives and folders (``_add_dropped_manga_paths``); a ``.zip`` is a folder
        that could not be picked directly (Android): it is extracted under the session, then added
        as that folder, so its subfolders keep the process grouping.

        Archives are extracted under ``<root>/<archive id>/<name>`` (``_archive_key``): a different
        archive that reuses a name never shows the previous one's pages. Every CBZ, added directly or
        found in a folder or ZIP, goes through the desktop's own extraction
        (``_add_cbz_archive_images``) under its own archive id (the host's override)."""
        self._require()
        wanted: list = []
        for raw in paths:
            path = os.path.abspath(os.fspath(raw))
            if path.lower().endswith(".zip") and os.path.isfile(path):
                stem = os.path.splitext(os.path.basename(path))[0]
                target = os.path.join(self.folders_root or os.path.dirname(path), _archive_key(path), stem)
                if not os.path.isdir(target):
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    _safe_extract(path, target)
                wanted.append(target)
            else:
                wanted.append(path)
        with self.lock:
            self._sync()
            before = len(self.host.selected_files)
            self.host._add_dropped_manga_paths(wanted)
            return len(self.host.selected_files) - before

    def remove(self, paths: Iterable[str]) -> int:
        self._require()
        drop = {self.skip_key(p) for p in paths}
        with self.lock:
            self._sync()
            before = len(self.host.selected_files)
            self.host.selected_files = [p for p in self.host.selected_files if self.skip_key(p) not in drop]
            self.host._prune_skipped_processing_files()
            self.host._persist_selected_files()
            return before - len(self.host.selected_files)

    def clear(self) -> None:
        self._require()
        with self.lock:
            self._sync()
            self.host.selected_files = []
            self.host.skipped_processing_files = set()
            self.host.manga_selected_folder_roots = []
            self.host.cbz_jobs = {}
            self.host.cbz_image_to_job = {}
            self.host.manga_image_range_value = ""
            self.host._persist_selected_files()

    def move(self, old_index: int, new_index: int) -> bool:
        """Drag reorder (desktop ``_on_files_reordered``: the new order, no active sort, persisted)."""
        self._require()
        with self.lock:
            files = self.host.selected_files
            if not (0 <= old_index < len(files)) or not (0 <= new_index < len(files)) or old_index == new_index:
                return False
            self._sync()
            item = files.pop(old_index)
            files.insert(new_index, item)
            self.host._manga_file_sort = None
            self.host._persist_selected_files()
            return True

    def sort(self, sort_type: str, reverse: bool = False) -> None:
        """Name / Number (natural) / Date / Reverse (``_sort_files``)."""
        self._require()
        if sort_type not in self.SORTS:
            raise ValueError(sort_type)
        with self.lock:
            self._sync()
            self.host._sort_files(sort_type, reverse)

    def toggle_skip(self, path: str) -> bool:
        """Per-file "Process this image" (``_toggle_skip_processing_for_path``); True when now skipped."""
        self._require()
        with self.lock:
            self._sync()
            self.host._toggle_skip_processing_for_path(path)
            return self.is_skipped(path)

    def set_range(self, text: str) -> None:
        self.host.manga_image_range_value = str(text or "").strip()

    def set_split_first_level(self, on: bool) -> None:
        self.host.manga_split_first_level_subfolders_value = bool(on)
        if self._save is not None:
            self._save({K_SPLIT_SUBFOLDERS: bool(on)})

    # ---- persistence ---------------------------------------------------------------------------

    def _on_host_save(self, config: Mapping[str, Any]) -> None:
        self._persist_cbz_jobs()
        if self._save is None:
            return
        updates = {key: copy.deepcopy(config[key]) for key in _HOST_SAVED_KEYS if key in config}
        if updates:
            self._save(updates)

    def _persist_cbz_jobs(self) -> None:
        """The CBZ jobs that still have pages in the selection -> ``prefs[PREFS_CBZ_JOBS]``."""
        if self.prefs is None:
            return
        mapping = getattr(self.host, "cbz_image_to_job", {}) or {}
        selected = set(self.host.selected_files)
        wanted = {mapping[p] for p in selected if p in mapping}
        jobs = {}
        for archive, job in (getattr(self.host, "cbz_jobs", {}) or {}).items():
            if archive in wanted and isinstance(job, Mapping):
                jobs[str(archive)] = {"extract_dir": str(job.get("extract_dir") or ""),
                                      "out_dir": str(job.get("out_dir") or "")}
        try:
            if (self.prefs.get(PREFS_CBZ_JOBS) or {}) != jobs:
                self.prefs.set(PREFS_CBZ_JOBS, jobs)
        except Exception:
            log.debug("saving the manga CBZ jobs failed", exc_info=True)

    def _restore_cbz_jobs(self) -> int:
        """Re-attach the restored pages of an imported CBZ to their archive (``cbz_jobs`` /
        ``cbz_image_to_job``), so a run after an app restart still writes them to the archive's
        output folder and packs them back. Returns the number of archives restored."""
        if self.prefs is None:
            return 0
        try:
            stored = self.prefs.get(PREFS_CBZ_JOBS) or {}
        except Exception:
            return 0
        if not isinstance(stored, Mapping):
            return 0
        restored = 0
        for archive, job in stored.items():
            if not isinstance(job, Mapping):
                continue
            extract_dir = str(job.get("extract_dir") or "")
            if not extract_dir or not os.path.isdir(extract_dir):
                continue
            pages = [p for p in self.host.selected_files if _under(p, extract_dir)]
            if not pages:
                continue
            self.host.cbz_jobs[str(archive)] = {"extract_dir": extract_dir, "out_dir": str(job.get("out_dir") or "")}
            for page in pages:
                self.host.cbz_image_to_job[page] = str(archive)
            restored += 1
        return restored

    def load(self, config: Mapping[str, Any]) -> int:
        """Restore the persisted selection (``_load_persisted_files``; missing files dropped) and
        the CBZ archives its pages came from (``PREFS_CBZ_JOBS``)."""
        if not self.available:
            return 0
        with self.lock:
            self.host.sync_config(config or {})
            self.host.selected_files = []
            self.host.cbz_jobs = {}
            self.host.cbz_image_to_job = {}
            self.host._load_persisted_files()
            self._restore_cbz_jobs()
            return len(self.host.selected_files)

    @property
    def glossary_stale(self) -> bool:
        """A selection change ran its glossary auto-load while another job owned the process
        state, so it could not look where a mobile job writes the glossary (``refresh_glossary``)."""
        return bool(getattr(self.host, "glossary_stale", False))

    def refresh_glossary(self) -> bool:
        """The selection's glossary auto-load again, persisted (``_persist_selected_files``: the
        desktop keys, ``manga_generated_glossary_path``), as a mobile manga job sees the folders. For
        the end of a MANGA job (its glossary pass wrote ``<source>/Glossary/<name>_manga_glossary.*``,
        which only the job's own config snapshot knew) and after a stale selection change. False,
        without touching anything, while a job owns the process state (the state stays stale)."""
        if not self.available:
            return False
        with self.lock:
            self._sync()
            with manga_output_view(busy_ok=True) as active:
                if not active:
                    self.host.glossary_stale = True
                    return False
                self.host.glossary_stale = False
                self.host._persist_selected_files()
                return not self.host.glossary_stale

    # ---- CBZ / output ---------------------------------------------------------------------------

    def cbz_job_for(self, path: str) -> Optional[str]:
        return (getattr(self.host, "cbz_image_to_job", {}) or {}).get(path)

    def existing_cbz(self) -> list:
        """Archives already packed for the selection, as a mobile job sees the folders:
        ``<name>_translated.cbz`` next to each imported CBZ (``_finalize_cbz_jobs``) and the archive
        of the run files' folder ("Create CBZ at end" / Create CBZ, ``_create_cbz_from_isolated_folders``;
        the rule of ``HeadlessMangaRunner.cbz_paths``). Raises ``MangaBusy`` while a job owns the
        process state."""
        found: list = []
        with self._output_view():
            for archive in self.cbz_jobs:
                base = os.path.splitext(os.path.basename(archive))[0]
                packed = os.path.join(os.path.dirname(archive), f"{base}_translated.cbz")
                if os.path.isfile(packed) and packed not in found:
                    found.append(packed)
            run = list(self.run_files()[0])
            mapping = self.cbz_image_to_job
            plain = [p for p in run if p not in mapping]
            for selection in (run, plain):
                if selection:
                    packed = self.host._manga_batch_cbz_path(selection)
                    if os.path.isfile(packed) and packed not in found:
                        found.append(packed)
        return found

    def create_cbz(self, files: Optional[Sequence[str]] = None) -> list:
        """Create CBZ (desktop button) over the run files; returns the archives written.

        Pages of an imported CBZ are packed back into ``<name>_translated.cbz`` next to that
        archive (``_finalize_cbz_jobs``, what a run does at its end: their outputs are in the
        archive's own ``<name>_translated`` folder); every other page goes through
        ``_create_cbz_from_isolated_folders`` (``<folder>/<folder name>_translated.cbz``). Raises the
        desktop's FileNotFoundError when nothing is translated yet, MangaBusy while a job runs."""
        self._require()
        archives: list = []
        error: Optional[BaseException] = None
        with self._output_view():
            run = list(files) if files is not None else self.run_files()[0]
            mapping = dict(getattr(self.host, "cbz_image_to_job", {}) or {})
            from_cbz = [p for p in run if p in mapping]
            plain = [p for p in run if p not in mapping]
            if from_cbz:
                self.host._manga_processing_files = from_cbz
                try:
                    self.host._finalize_cbz_jobs()
                finally:
                    self.host._manga_processing_files = None
                for archive in dict.fromkeys(mapping[p] for p in from_cbz):
                    base = os.path.splitext(os.path.basename(archive))[0]
                    packed = os.path.join(os.path.dirname(archive), f"{base}_translated.cbz")
                    if os.path.isfile(packed):
                        archives.append(packed)
            if plain:
                self.host._manga_processing_files = plain
                try:
                    archives.append(self.host._create_cbz_from_isolated_folders())
                except FileNotFoundError as exc:
                    error = exc
                finally:
                    self.host._manga_processing_files = None
        if not archives:
            raise error if error is not None else FileNotFoundError(
                "No translated images found. Please translate some images first.")
        return archives

    def ocr_dir(self) -> str:
        """The OCR Text folder of the active output root (``_manga_ocr_output_dir``, as a mobile
        job sees it). While a job owns the process state: the last folder computed, ``MangaBusy``
        when there is none yet."""
        method = getattr(self.host, "_manga_ocr_output_dir", None)
        if not callable(method):
            return ""
        try:
            with self._output_view():
                folder = str(method())
        except MangaBusy:
            if self._ocr_dir_cache:
                return self._ocr_dir_cache
            raise
        self._ocr_dir_cache = folder
        return folder

    def ocr_export_path(self) -> str:
        """A timestamped export file in the OCR folder (``_manga_ocr_timestamped_export_filename``);
        "" when the folder is not known (the caller exports elsewhere)."""
        try:
            folder = self.ocr_dir()
        except MangaBusy:
            return ""
        method = getattr(self.host, "_manga_ocr_timestamped_export_filename", None)
        if not folder or not callable(method):
            return ""
        with self.lock:
            return os.path.join(folder, str(method()))

    def run_params(self) -> dict:
        """What ``manga_runner.HeadlessMangaRunner`` rebuilds the selection from (JSON-safe): every
        file in visible order + the range and skips it applies itself."""
        run_files, error = self.run_files()
        return {
            "files": self.files,
            "run_files": list(run_files),
            "range_error": error,
            "folder_roots": self.folder_roots,
            "split_first_level": self.split_first_level,
            "image_range": self.image_range,
            "skipped": sorted(self.skip_key(p) for p in self.host.skipped_processing_files if p),
            "cbz_jobs": {src: dict(job) for src, job in self.cbz_jobs.items()},
            "cbz_image_to_job": self.cbz_image_to_job,
        }


def zip_images(paths: Sequence[str], archive_path: str) -> str:
    """"Download images": the translated images as one ZIP for Save / Share (the system pickers
    save one file at a time)."""
    os.makedirs(os.path.dirname(os.path.abspath(archive_path)) or ".", exist_ok=True)
    tmp = archive_path + ".part"
    used: set = set()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in paths:
            name = os.path.basename(path)
            stem, ext = os.path.splitext(name)
            n = 2
            while name.lower() in used:
                name = f"{stem} ({n}){ext}"
                n += 1
            used.add(name.lower())
            zf.write(path, name)
    os.replace(tmp, archive_path)
    return archive_path


# ---------------------------------------------------------------------------
# Models (manga_models)
# ---------------------------------------------------------------------------


@dataclass
class ModelEntry:
    id: str
    label: str
    kind: str = "inpaint"  # detector | inpaint | ocr
    size: Optional[int] = None  # bytes
    status: str = "missing"  # missing | downloading | ready | loading | loaded | error | unavailable
    progress: Optional[float] = None
    path: str = ""
    error: str = ""
    reason: Optional[str] = None

    @property
    def size_label(self) -> str:
        if not self.size:
            return ""
        fmt = core_attr("manga_models", "format_size")
        if callable(fmt):
            return str(fmt(self.size))
        size = float(self.size)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
            size /= 1024.0
        return ""

    @property
    def chip(self) -> str:
        if self.status == "downloading":
            return f"Downloading {int(round((self.progress or 0.0) * 100))}%"
        return {"missing": "Not downloaded", "ready": "Downloaded", "loading": "Loading", "loaded": "Loaded",
                "error": "Failed", "unavailable": NOT_IN_BUILD}.get(self.status, self.status)


class ModelManager:
    """``manga_models`` for the screens: registry rows, download (resume + sha256 in the core)
    with progress, cancel, delete, disk usage and Load / Unload (detectors). Blocking calls run
    on the io pool; progress callbacks arrive on the download thread (the screen posts them to
    the UI loop)."""

    def __init__(self, module: Any = None) -> None:
        self._module = module
        self._lock = threading.Lock()
        self._errors: dict = {}
        self._loading: set = set()

    @property
    def module(self) -> Any:
        return self._module if self._module is not None else core("manga_models")

    @property
    def available(self) -> bool:
        return self.module is not None

    def _spec(self, model_id: str) -> Any:
        module = self.module
        if module is None:
            return None
        try:
            return module.get_spec(model_id)
        except Exception:
            return None

    def entries(self, kind: Optional[str] = None) -> list:
        module = self.module
        if module is None:
            return []
        return [self.status(spec.key) for spec in module.specs(kind)]

    def status(self, model_id: str) -> ModelEntry:
        module = self.module
        spec = self._spec(model_id)
        if spec is None:
            return ModelEntry(model_id, model_id, status="unavailable",
                              reason=MISSING_CORE + " (manga_models)" if module is None
                              else f"No model '{model_id}' in the registry")
        entry = ModelEntry(spec.key, spec.title, kind=spec.kind, size=int(spec.size or 0) or None)
        try:
            state = module.status(spec.key)
        except Exception as exc:
            entry.status, entry.error = "error", str(exc)
            return entry
        entry.path = str(state.path or "")
        with self._lock:
            error = self._errors.get(spec.key)
            loading = spec.key in self._loading
        loaded = spec.key in set(getattr(module, "loaded", lambda: [])() or ())
        if state.downloading is not None:
            entry.status, entry.progress = "downloading", float(state.downloading.fraction)
        elif loading:
            entry.status = "loading"
        elif state.installed:
            entry.status = "loaded" if loaded else "ready"
        elif error:
            entry.status, entry.error = "error", error
        else:
            entry.status = "missing"
            if state.partial_bytes and spec.size:
                entry.progress = min(1.0, float(state.partial_bytes) / float(spec.size))
                entry.error = f"Paused at {int(entry.progress * 100)}% · Download resumes"
        return entry

    def download(self, model_id: str, on_progress: Optional[Callable[[ModelEntry], Any]] = None) -> ModelEntry:
        """Blocking download (io pool): ``manga_models.download`` (resume, size + sha256, atomic)."""
        module = self.module
        if module is None:
            return ModelEntry(model_id, model_id, status="unavailable", reason=MISSING_CORE + " (manga_models)")
        with self._lock:
            self._errors.pop(model_id, None)

        def progress(report: Any) -> None:
            if on_progress is None:
                return
            entry = self.status(model_id)
            fraction = getattr(report, "fraction", None)
            if fraction is not None and getattr(report, "phase", "download") != "done":
                entry.status, entry.progress = "downloading", float(fraction)
            try:
                on_progress(entry)
            except Exception:
                log.debug("model progress callback failed", exc_info=True)

        try:
            module.download(model_id, progress=progress)
        except Exception as exc:
            cancelled = type(exc).__name__ == "DownloadCancelled"
            with self._lock:
                self._errors[model_id] = "Cancelled · Download resumes" if cancelled else (str(exc) or
                                                                                           type(exc).__name__)
            log.info("model %s download stopped: %s", model_id, exc)
        return self.status(model_id)

    def cancel(self, model_id: str) -> bool:
        module = self.module
        try:
            return bool(module.cancel(model_id)) if module is not None else False
        except Exception:
            return False

    def delete(self, model_id: str) -> ModelEntry:
        module = self.module
        if module is not None:
            try:
                self.unload(model_id)
                module.delete(model_id)
                with self._lock:
                    self._errors.pop(model_id, None)
            except Exception as exc:
                with self._lock:
                    self._errors[model_id] = str(exc)
        return self.status(model_id)

    def can_load(self, model_id: Optional[str] = None) -> bool:
        """Load warms the RT-DETR detector session (inpainters load when a run starts)."""
        module = self.module
        if module is None or not callable(getattr(module, "load", None)):
            return False
        if model_id is None:
            return True
        spec = self._spec(model_id)
        return spec is not None and spec.kind == getattr(module, "KIND_DETECTOR", "detector")

    def load(self, model_id: str) -> ModelEntry:
        module = self.module
        with self._lock:
            self._loading.add(model_id)
        try:
            module.load(model_id)
            with self._lock:
                self._errors.pop(model_id, None)
        except Exception as exc:
            with self._lock:
                self._errors[model_id] = str(exc) or type(exc).__name__
        finally:
            with self._lock:
                self._loading.discard(model_id)
        entry = self.status(model_id)
        with self._lock:
            error = self._errors.get(model_id)
        if error and entry.status in ("ready", "loaded"):
            entry.error = error
        return entry

    def unload(self, model_id: str) -> ModelEntry:
        module = self.module
        try:
            if module is not None and callable(getattr(module, "unload", None)):
                module.unload(model_id)
        except Exception:
            log.debug("unloading %s failed", model_id, exc_info=True)
        return self.status(model_id)

    def disk_usage(self) -> int:
        module = self.module
        try:
            usage = module.disk_usage() if module is not None else {}
            return int((usage or {}).get("total_bytes") or 0)
        except Exception:
            return 0

    def for_local_method(self, method: str) -> Optional[str]:
        """The registry key of a local inpainting method (``anime_onnx`` -> ``anime_onnx``)."""
        finder = getattr(self.module, "spec_for_inpaint_method", None) if self.module is not None else None
        spec = finder(method) if callable(finder) else None
        return spec.key if spec is not None else None

    def detector_id(self, config: Mapping[str, Any]) -> Optional[str]:
        """The registry key of the configured RT-DETR ONNX variant (``rtdetr_onnx_variant``; the
        phone default on mobile when unset)."""
        module = self.module
        if module is None:
            return None
        variant = str(effective_setting(run_model_view(config), P_RTDETR_VARIANT, "") or "")
        try:
            spec = module.spec_for_detector_variant(variant) if variant else None
            if spec is None:
                spec = (module.get_spec(getattr(module, "MOBILE_DETECTOR_KEY", "rtdetr_v4_s_int8")) if _is_mobile()
                        else module.spec_for_detector_variant("detector.onnx"))
        except (KeyError, AttributeError):
            return None
        return spec.key if spec is not None else None

    def detector_variants(self) -> list:
        """``(selector, title, description, size label)`` of the registry's RT-DETR ONNX exports: the
        values of the desktop dialog's "ONNX Export" combo (``manga_settings.ocr.rtdetr_onnx_variant``)."""
        module = self.module
        if module is None:
            return []
        try:
            found = module.specs(getattr(module, "KIND_DETECTOR", "detector"))
        except Exception:
            return []
        out = []
        for spec in found:
            size = ModelEntry(spec.key, spec.title, size=int(spec.size or 0) or None).size_label
            out.append((str(spec.selector), str(spec.title), str(getattr(spec, "description", "") or ""), size))
        return out

    def rapidocr_ids(self, config: Mapping[str, Any]) -> list:
        """Registry keys of the models RapidOCR reads with for ``config`` (``rapidocr_language``;
        none for the package's built-in models)."""
        finder = getattr(self.module, "rapidocr_model_keys", None) if self.module is not None else None
        try:
            return list(finder({**dict(config or {}), "manga_ocr_provider": "rapidocr"})) if callable(finder) else []
        except Exception:
            return []

    def combined_status(self, model_ids: Sequence[str]) -> Optional[ModelEntry]:
        """One status for several models (an OCR provider's): a download running, else one not on the
        device, else the first ready one. None without models."""
        entries = [self.status(model_id) for model_id in model_ids]
        for states in (("downloading",), ("missing", "error")):
            for entry in entries:
                if entry.status in states:
                    return entry
        return entries[0] if entries else None

    def required(self, config: Mapping[str, Any]) -> list:
        """The models a run with ``config`` needs that are not downloaded yet (``missing_models``)."""
        module = self.module
        try:
            return [spec.key for spec in module.missing_models(dict(config or {}))] if module is not None else []
        except Exception:
            return []


# ---------------------------------------------------------------------------
# Editor (manga_editor_core.MangaEditorSession) and its jobs
# ---------------------------------------------------------------------------

#: Editor steps that run as MANGA_STEP jobs (the session method each one calls on the job thread).
STEPS = ("detect", "clean", "recognize", "translate", "translate_all", "render", "ocr_box", "translate_box",
         "clean_box", "import_ocr", "rerender_boxes")
STEP_LABELS = {
    "detect": "Detect",
    "clean": "Clean",
    "recognize": "Recognize",
    "translate": "Translate",
    "translate_all": "Translate all",
    "render": "Save & Update Overlay",
    "ocr_box": "OCR this text",
    "translate_box": "Translate this text",
    "clean_box": "Clean this box",
    "import_ocr": "Import OCR",
    # the desktop's rectangle-moved auto save (params ``boxes``: the moved boxes; none: a box was deleted)
    "rerender_boxes": "Update overlay",
}
BOX_STEPS = frozenset({"ocr_box", "translate_box", "clean_box"})

_EDITOR_SESSIONS: dict = {}
_EDITOR_LOCK = threading.Lock()


def new_editor_session(*, image_paths: Sequence[str] = (), state_file: Optional[str] = None,
                       log_callback: Optional[Callable[..., Any]] = None,
                       event_callback: Optional[Callable[..., Any]] = None) -> Any:
    """Blocking: ``manga_editor_core.MangaEditorSession`` for the Files pages (its state file is the
    desktop ``image_state.json`` layout under the app data folder; no worker process on mobile).
    The session lives as long as the app; jobs hand it their HeadlessOwner (``owner=``)."""
    module = core("manga_editor_core")
    cls = getattr(module, "MangaEditorSession", None) if module is not None else None
    if cls is None:
        raise RuntimeError(MISSING_CORE + " (manga_editor_core)")
    if not state_file:
        default = getattr(module, "default_state_file", None)
        state_file = default() if callable(default) else None
    return cls(None, state_file=state_file, image_paths=list(image_paths or ()), log_callback=log_callback,
               event_callback=event_callback)


def register_editor_session(session: Any) -> str:
    """An opaque token for ``session`` (job params must stay JSON: the step finds it again)."""
    token = f"es{id(session):x}"
    with _EDITOR_LOCK:
        _EDITOR_SESSIONS[token] = session
    return token


def editor_session(token: Optional[str]) -> Any:
    with _EDITOR_LOCK:
        return _EDITOR_SESSIONS.get(str(token or ""))


def display_copy(path: Optional[str], revision: int, cache_dir: str, *, keep_paths: tuple = ()) -> str:
    """A versioned copy of a rendered page for display (``page_<id>_v3.png``): the editor rewrites
    the same output file on every render, and Flet's ``Image`` cache would keep showing the first
    one. Older copies of the same page are removed. Blocking (io pool)."""
    if not path or not os.path.isfile(path) or not cache_dir:
        return path or ""
    import hashlib

    stem, ext = os.path.splitext(os.path.basename(path))
    key = hashlib.sha1(os.path.abspath(path).encode("utf-8", "surrogatepass")).hexdigest()[:8]
    try:
        stamp = int(os.path.getmtime(path))
    except OSError:
        stamp = 0
    target = os.path.join(cache_dir, f"{stem}_{key}_v{int(revision)}_{stamp}{ext or '.png'}")
    if os.path.isfile(target):
        return target
    os.makedirs(cache_dir, exist_ok=True)
    tmp = target + ".part"
    import shutil

    shutil.copyfile(path, tmp)
    os.replace(tmp, target)
    prefix = f"{stem}_{key}_v"
    for name in os.listdir(cache_dir):
        full = os.path.join(cache_dir, name)
        if name.startswith(prefix) and full != target and full not in keep_paths:
            try:
                os.remove(full)
            except OSError:
                pass
    return target


def list_ocr_files(folder: str) -> list:
    """Auto-saved OCR JSON files in ``folder`` (newest first)."""
    if not folder or not os.path.isdir(folder):
        return []
    found = []
    for name in os.listdir(folder):
        if name.lower().endswith(".json"):
            full = os.path.join(folder, name)
            try:
                found.append((os.path.getmtime(full), full))
            except OSError:
                continue
    return [path for _mtime, path in sorted(found, reverse=True)]


# ---------------------------------------------------------------------------
# Runs: what a mobile MANGA / MANGA_STEP job starts from
# ---------------------------------------------------------------------------

#: The Azure Computer Vision endpoint the desktop entry shows when none is saved (manga_env).
AZURE_ENDPOINT_PLACEHOLDER = "https://YOUR-RESOURCE.cognitiveservices.azure.com/"


class MangaBusy(RuntimeError):
    """A Files action that needs the manga code's view of the process environment (no output
    override) while another job owns ``os.environ`` (``job_runner.JOB_LOCK``)."""


@contextlib.contextmanager
def manga_output_view(*, busy_ok: bool = False) -> Iterator[bool]:
    """The environment a mobile manga job runs the manga code with: no ``OUTPUT_DIRECTORY``
    (``hide_output_override``), so translated pages, the OCR Text folder, Create CBZ and the
    generated glossary resolve like a desktop without an output folder. For the Files tab's moved
    methods that read it outside a job: taken under ``job_runner.JOB_LOCK`` (a running job owns
    ``os.environ``) and put back on exit; ``MangaBusy`` while a job runs, or with ``busy_ok`` the
    body runs with the environment untouched and the view yields False. Not mobile: a no-op (True)."""
    if not _is_mobile():
        yield True
        return
    lock = core_attr("job_runner", "JOB_LOCK")
    if lock is not None and not lock.acquire(blocking=False):
        if not busy_ok:
            raise MangaBusy("Wait for the running job to finish")
        yield False
        return
    try:
        saved = os.environ.pop("OUTPUT_DIRECTORY", None)
        try:
            yield True
        finally:
            if saved is not None:
                os.environ["OUTPUT_DIRECTORY"] = saved
    finally:
        if lock is not None:
            lock.release()


def hide_output_override() -> bool:
    """Inside a mobile manga job (``job_runner.job_process_state`` puts the environment back when
    the job ends): drop ``OUTPUT_DIRECTORY``, the mobile env contract's output root, which the
    manga code would otherwise treat as a user's output override and write every page to
    ``<root>/<page name>_translated/`` (chapter folders with the same page names overwrite each
    other; every series shares one folder). Pages go next to their source copy in app storage
    instead, like the desktop default. True when hidden (mobile)."""
    if not _is_mobile():
        return False
    os.environ.pop("OUTPUT_DIRECTORY", None)
    return True


def apply_phone_defaults(config: dict) -> dict:
    """The phone defaults into a run's config (``manga_models.apply_mobile_run_defaults``: every
    phone default the config does not store, a stored value wins; mobile only), so the run loads
    the detector / inpainter and uses the limits Settings shows."""
    func = core_attr("manga_models", "apply_mobile_run_defaults")
    if callable(func) and isinstance(config, dict):
        func(config)
    return config


#: The desktop's export of the RT-DETR ONNX variant (app.py's manga env: ``RTDETR_ONNX_FILENAME``
#: from ``manga_settings.ocr.rtdetr_onnx_variant``). ``BubbleDetector.normalize_rtdetr_onnx_filename``
#: falls back to it when a caller passes no file name, as the editor's Detect does
#: (``manga_editor_core._run_detect_background`` / ``_run_detection_sync``:
#: ``load_rtdetr_onnx_model(model_source)``); without it every editor Detect on the phone loaded
#: and downloaded the 161 MB ``detector.onnx`` whatever Settings showed.
RTDETR_ENV = "RTDETR_ONNX_FILENAME"


def export_detector_variant(config: Mapping[str, Any]) -> str:
    """In a job (``job_runner.job_process_state`` puts the environment back when it ends): the
    run's RT-DETR ONNX export into ``RTDETR_ONNX_FILENAME``, like the desktop. Returns it ('' when
    the config has none)."""
    variant = str(effective_setting(config or {}, P_RTDETR_VARIANT, "") or "").strip()
    if variant:
        os.environ[RTDETR_ENV] = os.path.basename(variant)
    return variant


def run_model_view(config: Mapping[str, Any]) -> dict:
    """A copy of ``config`` with the detector export / local inpainting model a phone run loads
    (``manga_models.mobile_model_guard``; mobile only), so Settings shows the model the run uses."""
    view = copy.deepcopy(dict(config or {}))
    guard = core_attr("manga_models", "mobile_model_guard")
    if callable(guard) and _is_mobile():
        guard(view)
    return view


def model_choice_updates(kind: str, value: Any) -> dict:
    """The config write recording a model picked in the phone's Settings (``kind``: "detector" /
    "inpaint"), so ``mobile_model_guard`` keeps a larger model the user chose here."""
    key = core_attr("manga_models", "MOBILE_MODEL_CHOICE_KEY") or "manga_mobile_model_choice"
    return {(key, kind): str(value or "")}


def phone_local_model() -> str:
    """The phone's default local inpainting model (``aot_onnx``)."""
    overrides = core_attr("manga_models", "MOBILE_TOP_LEVEL_OVERRIDES") or {}
    return str(overrides.get(K_LOCAL_MODEL) or "aot_onnx")


def run_ocr_provider(config: Mapping[str, Any]) -> str:
    """The OCR provider a run starts with (the desktop tab's chain, ``manga_env.STARTUP_WIDGET_SOURCES``)."""
    return str((config or {}).get(K_PROVIDER) or (config or {}).get("ocr_provider") or "custom-api")


def borrow_azure_credentials(config: dict, *, mobile: Optional[bool] = None) -> list:
    """Mobile mitigation, on a run's config snapshot (never saved), of desktop bug 1 in
    tests/parity/DISCREPANCIES.md "U8 Manga run env" (the Document Intelligence start check).

    The desktop start check of an Azure Document Intelligence run requires the Azure Computer
    Vision key / endpoint (and puts them in the OCR config), while the translator loads the
    provider with the Document Intelligence ones; its status label counts either pair ("uses
    the same config as Azure CV"). The phone's Settings offer the Document Intelligence fields
    only, so the job fills the empty (or placeholder) member of each pair from the other one.
    Returns the keys it filled."""
    if mobile is None:
        mobile = _is_mobile()
    if not mobile or not isinstance(config, dict) or run_ocr_provider(config) != "azure-document-intelligence":
        return []

    def text(key: str) -> str:
        return str(config.get(key) or "").strip()

    filled: list = []
    for cv_key, di_key in ((K_AZURE_KEY, K_DOCINTEL_KEY), (K_AZURE_ENDPOINT, K_DOCINTEL_ENDPOINT)):
        cv, di = text(cv_key), text(di_key)
        cv_unset = not cv or (cv_key == K_AZURE_ENDPOINT and cv == AZURE_ENDPOINT_PLACEHOLDER)
        if cv_unset and di:
            config[cv_key] = di
            filled.append(cv_key)
        elif not di and not cv_unset:
            config[di_key] = cv
            filled.append(di_key)
    return filled


#: FEATURE_MAP manga #52 / #65 "capped for phones": the most parallel panels / workers a mobile manga job runs
#: (each panel loads its own detector / inpainter instances). A higher stored value (an imported desktop
#: config, a typed number) is lowered in the job's config copy only and kept in config.json.
MOBILE_MANGA_MAX_WORKERS = 2
_WORKER_KEYS = ("panel_max_workers", "max_workers")


def cap_workers(config: dict, cap: int = MOBILE_MANGA_MAX_WORKERS) -> list:
    """Lower ``manga_settings.advanced.panel_max_workers`` / ``max_workers`` above ``cap`` (in place);
    returns the job-log lines for the values it lowered."""
    settings = config.get("manga_settings") if isinstance(config, dict) else None
    advanced = settings.get("advanced") if isinstance(settings, dict) else None
    if not isinstance(advanced, dict):
        return []
    notes: list = []
    for key in _WORKER_KEYS:
        try:
            value = int(advanced.get(key))
        except (TypeError, ValueError):
            continue
        if value > cap:
            advanced[key] = cap
            notes.append(f"ℹ️ {key} {value} → {cap} on this phone (each panel loads its own models; "
                         "the stored value is kept)")
    return notes


def prepare_run(config: dict) -> list:
    """What a mobile MANGA / MANGA_STEP job does to its config snapshot (the HeadlessOwner's
    config) before any manga code reads it: the phone defaults (``apply_phone_defaults``), no
    desktop ``output_directory`` (see ``hide_output_override``) and the Azure credential
    mitigation (``borrow_azure_credentials``). Returns lines for the job log. Not mobile: nothing."""
    notes: list = []
    if not isinstance(config, dict) or not _is_mobile():
        return notes
    guard = core_attr("manga_models", "mobile_model_guard")
    for kind, old, new in (guard(config) if callable(guard) else ()):
        what = "Detector" if kind == "detector" else "Inpainting model"
        notes.append(f"ℹ️ {what} {old} → {new} on this phone (pick the larger model in Manga › Settings "
                     "to use it here)")
    apply_phone_defaults(config)
    export_detector_variant(config)
    notes.extend(cap_workers(config))
    config.pop("output_directory", None)
    filled = borrow_azure_credentials(config, mobile=True)
    if filled:
        notes.append("ℹ️ Azure Document Intelligence: using the same key and endpoint for the start check and "
                     f"the provider ({', '.join(filled)} filled for this run)")
    return notes


def ensure_run_models(config: Mapping[str, Any], *, kinds: Optional[Sequence[str]] = None, cancel: Any = None,
                      on_progress: Optional[Callable[[str, int], Any]] = None,
                      log_fn: Optional[Callable[[str], Any]] = None) -> list:
    """Blocking (job thread): download the registered models a run with ``config`` loads that are
    not on the device yet (``manga_models.missing_models``, limited to ``kinds``: "detector",
    "inpaint", "ocr") through the download manager: pinned revision, resumable ``.partial``, size + sha256
    verified, into the cache folders the backend reads. ``cancel`` (the job's stop check) raises
    ``manga_models.DownloadCancelled`` and keeps the partial file for the next run;
    ``on_progress(title, percent)``. Returns the model paths."""
    models = core("manga_models")
    if models is None:
        return []
    wanted = set(kinds) if kinds is not None else None
    missing = [spec for spec in models.missing_models(dict(config or {})) if wanted is None or spec.kind in wanted]
    paths: list = []
    for spec in missing:
        title = spec.title
        if log_fn is not None:
            log_fn(f"📥 Downloading {title} ({models.format_size(spec.size)}), needed by this run")
        last = [-1]

        def report(progress: Any, title: str = title, last: list = last) -> None:
            percent = int(getattr(progress, "percent", 0) or 0)
            if percent != last[0] and on_progress is not None:
                last[0] = percent
                on_progress(title, percent)

        paths.append(models.download(spec, progress=report, cancel=cancel))
        if log_fn is not None:
            log_fn(f"✅ {title} downloaded")
    return paths


# ---------------------------------------------------------------------------
# The manga translator's own model + API key (mobile only: Prefs, never config.json)
# ---------------------------------------------------------------------------

#: Prefs (mobile_state.json) keys of the manga translator's model and API key. The desktop manga tab
#: has no model / key of its own (it reads the main GUI's); on the phone the tool keeps its own,
#: remembered between runs, like a chat keeps its own model. Empty = the main model / key.
PREF_MODEL = "manga_translation_model"
PREF_API_KEY = "manga_translation_api_key"  # ``ENC:`` only (SecretBox), never plain text
#: Job param carrying the ``ENC:`` key (job params are written to active.state: never the plain key).
PARAM_API_KEY = "manga_api_key"


_BOX: Any = None


def _secret_box() -> Any:
    """The app's ``ENC:`` codec (SecureStorage key), kept: the key field saves on every keystroke and
    a SecretBox probes the handler once."""
    global _BOX
    if _BOX is None:
        from glossarion_mobile.services.share_links import SecretBox

        _BOX = SecretBox()
    return _BOX


def translation_model(prefs: Any) -> str:
    """The manga translator's saved model ('' = the main model)."""
    try:
        return str(prefs.get(PREF_MODEL, "") or "").strip() if prefs is not None else ""
    except Exception:
        return ""


def translation_key_token(prefs: Any) -> str:
    """The saved ``ENC:`` API key of the manga translator ('' = the main API key)."""
    try:
        token = str(prefs.get(PREF_API_KEY, "") or "") if prefs is not None else ""
    except Exception:
        return ""
    return token if token.startswith("ENC:") else ""


def translation_api_key(prefs: Any) -> str:
    """Blocking-light: the saved API key in plain text ('' when none or not decryptable)."""
    token = translation_key_token(prefs)
    if not token:
        return ""
    try:
        return _secret_box().open(token)
    except Exception:
        return ""


def save_translation_model(prefs: Any, model: Any) -> str:
    value = str(model or "").strip()
    if prefs is not None:
        prefs.set(PREF_MODEL, value)
    return value


def save_translation_api_key(prefs: Any, value: Any) -> bool:
    """Store the key ``ENC:`` (empty: forget it, the main key is used). Raises ``ShareError`` when
    this phone cannot encrypt (nothing is stored in plain text)."""
    plain = str(value or "").strip()
    if prefs is None:
        return False
    prefs.set(PREF_API_KEY, _secret_box().seal(plain) if plain else "")
    return bool(plain)


def translation_params(prefs: Any) -> dict:
    """Job params for the manga translator's model / key: ``config_overrides`` {model} (the job's
    HeadlessOwner is built with it, like a chat's own model) and the ``ENC:`` key (decrypted on the
    job thread by :func:`apply_translation_key`)."""
    params: dict = {}
    model = translation_model(prefs)
    if model:
        params["config_overrides"] = {"model": model}
    token = translation_key_token(prefs)
    if token:
        params[PARAM_API_KEY] = token
    return params


def apply_translation_key(owner: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Job thread: put the manga translator's own API key (``params[PARAM_API_KEY]``) on the job's
    owner, where the manga code looks it up (``main_gui.api_key_entry``, then ``config['api_key']``).
    Returns a job-log line, or None when the main key is used."""
    token = str((params or {}).get(PARAM_API_KEY) or "")
    if not token or owner is None:
        return None
    try:
        plain = _secret_box().open(token)
    except Exception as exc:
        return f"⚠️ The manga translator's API key could not be decrypted ({exc}); using the main API key"
    if not plain:
        return None
    config = getattr(owner, "config", None)
    if isinstance(config, dict):
        config["api_key"] = plain
    entry = getattr(owner, "api_key_entry", None)
    setter = getattr(entry, "setText", None)
    if callable(setter):
        setter(plain)
    return "🔑 Using the manga translator's own API key"


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def batch_spec(files: MangaFileList, *, title: str = "", output_root: str = "", glossary_only: bool = False,
               editor_session: str = "", imported_ocr: str = "", model_kinds: Optional[Sequence[str]] = None,
               translation: Optional[Mapping[str, Any]] = None, imported_ocr_merge: bool = False) -> Any:
    """The MANGA job for the current Files selection (Start / Generate glossary): every file in
    visible order with the range, skips, folder roots and CBZ jobs (the runner applies them like
    the desktop Start; all process groups run). ``imported_ocr``: the last imported OCR JSON, which
    the run reuses like the desktop's (``manga_env.import_ocr_session`` before Start);
    ``imported_ocr_merge``: its merge option (the pages are still detected, the imported regions join).
    ``model_kinds``: the downloadable models the job fetches before it starts
    (``ensure_run_models``; default: every model the run loads, the detector only for a
    glossary pass). ``translation``: the tool's own model / key (:func:`translation_params`)."""
    from glossarion_mobile.services.jobs import JobSpec

    params = files.run_params()
    if params.get("range_error"):
        raise ValueError(params["range_error"])
    run_files = list(params["run_files"])
    if not run_files:
        raise ValueError("No images to process (all skipped or outside the image range)")
    params["output_root"] = output_root
    params["glossary_only"] = bool(glossary_only)
    if model_kinds is not None:
        params["model_kinds"] = list(model_kinds)
    params["editor_session"] = editor_session  # the runner updates that session's page state
    params["imported_ocr"] = str(imported_ocr or "")
    params["imported_ocr_merge"] = bool(imported_ocr and imported_ocr_merge)
    if translation:  # the tool's own model / key (translation_params)
        params.update(dict(translation))
    groups = files.groups()
    name = title or (groups[0].name if len(groups) == 1 and groups[0].name else "") or (
        os.path.basename(os.path.dirname(run_files[0])) if len(run_files) > 1 else os.path.basename(run_files[0]))
    verb = "Glossary · " if glossary_only else ""
    return JobSpec(kind=KIND_BATCH,
                   title=f"{verb}{name} · {len(run_files)} image{'s' if len(run_files) != 1 else ''}",
                   inputs=tuple(run_files), params=params,
                   origin={"type": "tool", "route": TOOL_ROUTE, "label": "Tools · Manga"}, resumable=False)


def step_spec(step: str, session_token: str, image_path: str, *, images: Optional[Sequence[str]] = None,
              index: Optional[int] = None, extra: Optional[Mapping] = None) -> Any:
    """A MANGA_STEP job (editor workflow button / per-box action) on the editor session ``session_token``
    for ``image_path`` (``images``: Translate all / Import OCR; ``index``: the box of a per-box step)."""
    from glossarion_mobile.services.jobs import JobSpec

    if step not in STEPS:
        raise ValueError(step)
    if step in BOX_STEPS and index is None:
        raise ValueError(f"{step} needs a box")
    params: dict = {"step": step, "session": session_token, "image": os.path.abspath(image_path)}
    if images:
        params["images"] = [os.path.abspath(p) for p in images]
    if index is not None:
        params["index"] = int(index)
    if extra:
        params.update(dict(extra))
    inputs = tuple(params.get("images") or (params["image"],))
    label = STEP_LABELS[step]
    if step == "translate_all":
        title = f"{label} · {len(inputs)} pages"
    elif step in BOX_STEPS:
        title = f"{label} · box {int(index) + 1} · {os.path.basename(image_path)}"
    else:
        title = f"{label} · {os.path.basename(image_path)}"
    return JobSpec(kind=KIND_STEP, title=title, inputs=inputs, params=params,
                   origin={"type": "tool", "route": TOOL_ROUTE, "label": "Tools · Manga editor"}, resumable=False)


def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")
