"""On-demand ONNX model manager for manga translation (desktop and Glossarion Mobile).

The manga pipeline runs local ONNX models: the RT-DETR comic bubble/text
detector (bubble_detector.BubbleDetector), the AOT / LaMa inpainters
(local_inpainter.LocalInpainter), the PP-OCR models RapidOCR reads manga / Korean
text with (ocr_manager.RapidOCRProvider, ``rapidocr_language``) and the Hayai OCR
recognizer (hayai_ocr, the 'hayai-ocr' OCR provider; kind "ocr", files under
ONNX_CACHE_DIR). None of them is bundled with the app; they are downloaded from Hugging Face the first time
they are needed.

This module is the registry and download manager for those files:

* ``REGISTRY``: every model with its pinned Hugging Face revision, file name,
  sha256 and size. The pins are the LFS object ids Hugging Face reports
  (``X-Linked-ETag``), so a download is verified byte for byte.
* ``download()``: resumable (HTTP ``Range``) download into ``<file>.partial``,
  size + sha256 verification, then an atomic ``os.replace`` into place. It
  reports progress, can be cancelled (the partial file is kept for resuming),
  retries transient network errors and checks free space first.
* ``status()`` / ``statuses()`` / ``disk_usage()`` / ``delete()`` / ``cancel()`` for
  the model manager UI, and ``load()`` / ``unload()`` to keep a downloaded RT-DETR
  detector's session warm (the settings "Load" action).
* ``required_models(config)`` / ``missing_models(config)``: the models a run with that
  config loads, so a job can download them (with progress) before it starts.
* Paths: a model lands exactly where the backend modules look for it, i.e.
  ``<BUBBLE_CACHE_DIR>/<file>`` for detectors (bubble_detector) and
  ``<MODEL_CACHE_DIR>/<file>`` for inpainters (local_inpainter.download_model).
  Desktop defaults are unchanged ('models', '~/.cache/inpainting'). On mobile
  the bootstrap points the three cache variables at ``<data>/models/...``
  (``cache_env()``), and ``default_cache_dir()`` gives the same answer when
  the variables are unset.
* Phone defaults: ``MOBILE_MANGA_SETTINGS_OVERRIDES`` / ``MOBILE_TOP_LEVEL_OVERRIDES``
  (small INT8 detector, AOT inpainting, a lower HD resize limit, one worker),
  applied only when ``mobile_runtime.is_mobile()``: to the defaults the settings UI shows
  (``apply_mobile_defaults()``) and to the config a run starts from
  (``apply_mobile_run_defaults()``, so the run uses what Settings shows). Desktop
  defaults are never changed.

Stdlib only (plus mobile_runtime); importable on Python 3.10 without the
manga stack (no numpy / cv2 / onnxruntime), so the settings UI can show model
status cheaply.
"""

from __future__ import annotations

import copy
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

import mobile_runtime
import verified_download as _vd
from verified_download import (  # moved there so every build can download verified files; names kept here
    ChecksumMismatch, DownloadCancelled, DownloadProgress, InsufficientSpace, ModelDownloadError, format_size)

_size = _vd.file_size
_sha256_file = _vd.sha256_file
_cancelled = _vd.cancelled
_wait = _vd.wait
_parse_content_range = _vd.parse_content_range
_remove = _vd.remove
_retryable_http = _vd.retryable_http
_check_space = _vd.check_space

__all__ = [
    "KIND_DETECTOR",
    "KIND_INPAINTER",
    "KIND_OCR",
    "KIND_SUBTITLE_OCR",
    "SUBTITLE_OCR_DETECTOR",
    "subtitle_ocr_spec",
    "RAPIDOCR_MODELS",
    "rapidocr_model_sets",
    "rapidocr_model_keys",
    "ModelSpec",
    "ModelStatus",
    "DownloadProgress",
    "ModelDownloadError",
    "ChecksumMismatch",
    "DownloadCancelled",
    "InsufficientSpace",
    "REGISTRY",
    "CACHE_ENV_SUBDIRS",
    "DESKTOP_CACHE_DEFAULTS",
    "MOBILE_DETECTOR_KEY",
    "MOBILE_INPAINTER_KEY",
    "MOBILE_MODEL_CHOICE_KEY",
    "MOBILE_MANGA_SETTINGS_OVERRIDES",
    "MOBILE_TOP_LEVEL_OVERRIDES",
    "get_spec",
    "specs",
    "find_spec",
    "spec_for_detector_variant",
    "spec_for_inpaint_method",
    "INPAINT_METHOD_API",
    "CUSTOM_IMAGE_EDIT_INPAINTER",
    "LOCAL_PIPELINE_INPAINT_METHODS",
    "normalize_inpaint_method",
    "effective_inpaint_model",
    "migrate_inpaint_method",
    "specs_for_ocr_provider",
    "CROP_OCR_PROVIDERS",
    "LINE_OCR_PROVIDERS",
    "LOCAL_MODEL_OCR_PROVIDERS",
    "QOTA_OCR_PROVIDER",
    "PPOCRV5_KOREAN_PROVIDER",
    "PADDLEOCR_VL_PROVIDER",
    "LLAMA_CPP_BUILD",
    "current_machine",
    "required_models",
    "missing_models",
    "mobile_models_root",
    "cache_env",
    "default_cache_dir",
    "cache_dir",
    "model_path",
    "partial_path",
    "is_installed",
    "verify",
    "status",
    "statuses",
    "active_downloads",
    "download",
    "ensure",
    "cancel",
    "delete",
    "disk_usage",
    "DiskUsage",
    "load",
    "unload",
    "loaded",
    "legacy_progress",
    "format_size",
    "mobile_default_overrides",
    "apply_mobile_defaults",
    "apply_mobile_top_level_defaults",
    "apply_mobile_run_defaults",
    "mobile_model_guard",
    "MOBILE_DEFAULT_FONTS",
    "MOBILE_CJK_FONTS",
    "mobile_default_font",
]

KIND_DETECTOR = "detector"
KIND_INPAINTER = "inpaint"
KIND_OCR = "ocr"
#: The English named-entity model the glossary name check (glossary_name_check / ner_names) runs on
#: translated chapters; not a manga model, so the manga screens (which list per kind) never show it.
KIND_NER = "ner"
#: The recognizers and the detector that read picture subtitles (subtitle_ocr); not manga models either.
KIND_SUBTITLE_OCR = "subtitle_ocr"

HF_ENDPOINT_DEFAULT = "https://huggingface.co"
USER_AGENT = "Glossarion"
PARTIAL_SUFFIX = ".partial"

# Env variable -> sub-directory of ``<data>/models`` on mobile. bubble_detector reads
# BUBBLE_CACHE_DIR (RT-DETR downloads), local_inpainter reads MODEL_CACHE_DIR
# (inpainting model downloads) and ONNX_CACHE_DIR (ONNX conversions / path fixes),
# all three when they are imported. runtime_bootstrap sets them from cache_env().
CACHE_ENV_SUBDIRS = {
    "BUBBLE_CACHE_DIR": "detector",
    "MODEL_CACHE_DIR": "inpainting",
    "ONNX_CACHE_DIR": "onnx",
}
# The defaults bubble_detector.py / local_inpainter.py use when the variable is unset
# (desktop; expanduser applied at use).
DESKTOP_CACHE_DEFAULTS = {
    "BUBBLE_CACHE_DIR": "models",
    "MODEL_CACHE_DIR": "~/.cache/inpainting",
    "ONNX_CACHE_DIR": "models",
}
MODELS_DIRNAME = "models"


# =========================================================================== registry
@dataclass(frozen=True)
class ModelSpec:
    """One downloadable model file.

    ``selector`` is the settings value that picks the model: the RT-DETR ONNX file
    name (``manga_settings.ocr.rtdetr_onnx_variant``) for detectors, the local
    inpainting method (``manga_local_inpaint_model``) for inpainters, the OCR provider
    (``manga_ocr_provider``) for OCR models (a provider may need several files; RapidOCR's
    follow ``rapidocr_language`` instead, ``rapidocr_model_keys``).

    ``local_name``: the path under the cache dir when it is not ``filename`` (two repos
    both name their file ``inference.onnx``). ``companions``: registry keys of small
    files the model needs (a recognizer's character dict); they download with it, count
    for ``is_installed`` and are deleted with it, and ``specs()`` does not list them.
    """

    key: str
    kind: str
    title: str
    repo_id: str
    filename: str
    revision: str
    sha256: str
    size: int
    cache_env: str
    selector: str
    description: str = ""
    phone_default: bool = False
    local_name: str = ""
    companions: tuple = ()
    # A file that is not on Hugging Face (the llama.cpp build PaddleOCR-VL runs on): its own URL.
    source_url: str = ""
    # "<system>-<arch>" (current_machine()) when the file is for one machine only; "" = any.
    machine: str = ""

    @property
    def size_mb(self) -> float:
        return self.size / (1024 * 1024)

    def url(self, endpoint: Optional[str] = None) -> str:
        """``{HF_ENDPOINT}/{repo}/resolve/{revision}/{filename}`` (HF_ENDPOINT honoured like
        bubble_detector.hf_urllib_download), or ``source_url`` when the file has one."""
        if self.source_url:
            return self.source_url
        base = endpoint
        if base is None:
            base = os.environ.get("HF_ENDPOINT", "").strip() or HF_ENDPOINT_DEFAULT
        return "{}/{}/resolve/{}/{}".format(
            base.rstrip("/"),
            urllib.parse.quote(self.repo_id, safe="/"),
            urllib.parse.quote(self.revision, safe=""),
            urllib.parse.quote(self.filename, safe="/"),
        )


_RTDETR_REPO = "ogkalu/comic-text-and-bubble-detector"
_RTDETR_REVISION = "16e8a622f91fabc6b5b65c96d32d1183f8843546"
_PPOCR_MANGA_REPO = "Kellenok/PP-OCRv6_manga"
# The repository was rewritten and old revisions are gone. The reader and its characters are the
# same v0.2 files at a revision that exists; the detector has its own (det/manga_det.onnx there).
_PPOCR_MANGA_REVISION = "de0e793da4e213f4b13c738204fe2a832f16d57c"
_PPOCR_MANGA_DET_REVISION = "d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a"
_PPOCR_KOREAN_REPO = "PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx"
_PPOCR_KOREAN_REVISION = "5c6f574b8e2230adf4287b33e736d71b9fabd28e"
_HAYAI_REPO = "bixii/hayai-ocr-v2.5-nova-onnx"
_HAYAI_REVISION = "23653e3c09c6e07b9172668cf7fa238f6411ab14"
_NER_REPO = "Xenova/bert-base-NER"  # dslim/bert-base-NER (CoNLL-2003, cased), int8 ONNX export
_NER_REVISION = "8e892123e8b7c2c0c2bd1dcb598b7d244c4e53aa"
NER_MODEL_KEY = "bert_base_ner_int8"
#: The OCR provider value (``manga_ocr_provider``) whose models are the KIND_OCR specs below.
HAYAI_OCR_PROVIDER = "hayai-ocr"
_QOTA_REPO = "atonlee/Qota-OCR"
_QOTA_REVISION = "b3e644a61b307b55d82839016576cbee03670d58"
_PADDLEOCR_VL_REPO = "PaddlePaddle/PaddleOCR-VL-1.8-GGUF"
_PADDLEOCR_VL_REVISION = "160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2"
#: The llama.cpp CPU build whose llama-server runs PaddleOCR-VL (GitHub release assets).
LLAMA_CPP_BUILD = "b13526"
_LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/" + LLAMA_CPP_BUILD + "/{}"

#: The local OCR models also offered for page-image novels (kpage), as manga OCR providers:
#: (``manga_ocr_provider`` value, dropdown label). Qota-OCR and PP-OCRv5 Korean are line
#: recognizers run on RapidOCR's engine behind the PP-OCRv6 manga text detector
#: (``LINE_OCR_PROVIDERS``); PaddleOCR-VL is a vision-language model served by llama.cpp.
#: All three read each detected bubble crop, like Hayai OCR.
QOTA_OCR_PROVIDER = "qota-ocr"
PPOCRV5_KOREAN_PROVIDER = "ppocrv5-korean"
PADDLEOCR_VL_PROVIDER = "paddleocr-vl"
LOCAL_MODEL_OCR_PROVIDERS = (
    (QOTA_OCR_PROVIDER, "Qota-OCR (Korean + CJK, about 27 MB)"),
    (PPOCRV5_KOREAN_PROVIDER, "PP-OCRv5 Korean (about 13 MB)"),
    (PADDLEOCR_VL_PROVIDER, "PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)"),
)
#: OCR providers that read a bubble crop each (the run and the editor crop RT-DETR regions for them).
CROP_OCR_PROVIDERS = ("manga-ocr", HAYAI_OCR_PROVIDER, QOTA_OCR_PROVIDER, PPOCRV5_KOREAN_PROVIDER,
                      PADDLEOCR_VL_PROVIDER)

# Sizes and sha256 are the Hugging Face LFS metadata (api/models/<repo>/tree/<revision>)
# of the pinned revisions (the small non-LFS dict / yml files: sha256 of the file at that
# revision); the repo ids and file names match
# BubbleDetector.RTDETR_ONNX_FILENAMES / rtdetr_onnx_repo and local_inpainter.LAMA_JIT_MODELS.
_SPECS = (
    ModelSpec(
        key="rtdetr_v4_s_int8",
        kind=KIND_DETECTOR,
        title="RT-DETR v4-S INT8",
        repo_id=_RTDETR_REPO,
        filename="detector-v4-s_int8.onnx",
        revision=_RTDETR_REVISION,
        sha256="5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79",
        size=11120765,
        cache_env="BUBBLE_CACHE_DIR",
        selector="detector-v4-s_int8.onnx",
        description="Small quantized bubble/text detector. Recommended for phones.",
        phone_default=True,
    ),
    ModelSpec(
        key="rtdetr_int8",
        kind=KIND_DETECTOR,
        title="RT-DETR INT8",
        repo_id=_RTDETR_REPO,
        filename="detector_int8.onnx",
        revision=_RTDETR_REVISION,
        sha256="b5022ad46416b6fe4f88b0cc082cfd2ff5b1cfc624088c2f19879485493f5913",
        size=43838857,
        cache_env="BUBBLE_CACHE_DIR",
        selector="detector_int8.onnx",
        description="Quantized full-size detector.",
    ),
    ModelSpec(
        key="rtdetr",
        kind=KIND_DETECTOR,
        title="RT-DETR (full precision)",
        repo_id=_RTDETR_REPO,
        filename="detector.onnx",
        revision=_RTDETR_REVISION,
        sha256="065744e91c0594ad8663aa8b870ce3fb27222942eded5a3cc388ce23421bd195",
        size=168481531,
        cache_env="BUBBLE_CACHE_DIR",
        selector="detector.onnx",
        description="Full-precision detector (desktop default). Large and slower on phones.",
    ),
    ModelSpec(
        key="aot_onnx",
        kind=KIND_INPAINTER,
        title="AOT ONNX",
        repo_id="ogkalu/aot-inpainting",
        filename="aot.onnx",
        revision="42ffc84ff1bd46dd95f1c5a41e83ee7e98f39189",
        sha256="ffd39ed8e2a275869d3b49180d030f0d8b8b9c2c20ed0e099ecd207201f0eada",
        size=23068213,
        cache_env="MODEL_CACHE_DIR",
        selector="aot_onnx",
        description="Fast, light inpainting model. Recommended for phones.",
        phone_default=True,
    ),
    ModelSpec(
        key="anime_onnx",
        kind=KIND_INPAINTER,
        title="Anime/Manga LaMa ONNX",
        repo_id="ogkalu/lama-manga-onnx-dynamic",
        filename="lama-manga-dynamic.onnx",
        revision="ee4ed4a8447b6730fc41d34f90876b6c48af925a",
        sha256="de31ffa5ba26916b8ea35319f6c12151ff9654d4261bccf0583a69bb095315f9",
        size=206291843,
        cache_env="MODEL_CACHE_DIR",
        selector="anime_onnx",
        description="LaMa tuned for manga (desktop default). Large; needs much more memory than AOT.",
    ),
    ModelSpec(
        key="lama_onnx",
        kind=KIND_INPAINTER,
        title="LaMa ONNX (Carve)",
        repo_id="Carve/LaMa-ONNX",
        filename="lama_fp32.onnx",
        revision="c3c0c9e468934d62e79c329e35d82dd09ff8c444",
        sha256="1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        size=208044816,
        cache_env="MODEL_CACHE_DIR",
        selector="lama_onnx",
        description="General LaMa inpainting model. Large; needs much more memory than AOT.",
    ),
    # RapidOCR models it does not ship (ocr_manager.RapidOCRProvider; rapidocr_language picks
    # them). They live under <ONNX_CACHE_DIR>/rapidocr/<repo>/...
    ModelSpec(
        key="ppocr_manga_det",
        kind=KIND_OCR,
        title="Manga text detector (PP-OCRv6)",
        repo_id=_PPOCR_MANGA_REPO,
        filename="det/manga_det.onnx",
        revision=_PPOCR_MANGA_DET_REVISION,
        sha256="97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172",
        size=1816958,
        cache_env="ONNX_CACHE_DIR",
        selector="rapidocr",
        description="Finds the text lines for RapidOCR's Japanese, Chinese and Korean readers.",
        local_name="rapidocr/PP-OCRv6_manga/det/manga_det.onnx",
    ),
    ModelSpec(
        key="ppocr_manga_rec",
        kind=KIND_OCR,
        title="Japanese / Chinese manga reader (PP-OCRv6)",
        repo_id=_PPOCR_MANGA_REPO,
        filename="rec/manga_rec_v0.2.onnx",
        revision=_PPOCR_MANGA_REVISION,
        sha256="de12c84c63e62c80339e882e675983d886670dcb6f0147e1ed041afd6fa81888",
        size=21167540,
        cache_env="ONNX_CACHE_DIR",
        selector="rapidocr",
        description="RapidOCR text recognition tuned on manga: Japanese (vertical and horizontal) and Chinese.",
        local_name="rapidocr/PP-OCRv6_manga/rec/manga_rec_v0.2.onnx",
        companions=("ppocr_manga_dict",),
    ),
    ModelSpec(
        key="ppocr_manga_dict",
        kind=KIND_OCR,
        title="Japanese / Chinese reader characters",
        repo_id=_PPOCR_MANGA_REPO,
        filename="ppocrv6_dict.txt",
        revision=_PPOCR_MANGA_REVISION,
        sha256="b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d",
        size=74947,
        cache_env="ONNX_CACHE_DIR",
        selector="rapidocr",
        local_name="rapidocr/PP-OCRv6_manga/ppocrv6_dict.txt",
    ),
    ModelSpec(
        key="ppocr_korean_rec",
        kind=KIND_OCR,
        title="Korean reader (PP-OCRv5)",
        repo_id=_PPOCR_KOREAN_REPO,
        filename="inference.onnx",
        revision=_PPOCR_KOREAN_REVISION,
        sha256="92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08",
        size=13418787,
        cache_env="ONNX_CACHE_DIR",
        selector="rapidocr",
        description="RapidOCR text recognition for Korean (Hangul).",
        local_name="rapidocr/korean_PP-OCRv5_mobile_rec/inference.onnx",
        companions=("ppocr_korean_dict",),
    ),
    ModelSpec(
        key="ppocr_korean_dict",
        kind=KIND_OCR,
        title="Korean reader characters",
        repo_id=_PPOCR_KOREAN_REPO,
        filename="inference.yml",
        revision=_PPOCR_KOREAN_REVISION,
        sha256="f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998",
        size=96039,
        cache_env="ONNX_CACHE_DIR",
        selector="rapidocr",
        local_name="rapidocr/korean_PP-OCRv5_mobile_rec/inference.yml",
    ),
    # Hayai OCR v2.5 Nova (the 'hayai-ocr' OCR provider, hayai_ocr.py): the fp32 ONNX export of
    # JustANormalTinkerer/hayai-ocr-v2.5-nova by bixii (vision encoder + KV-cache decoder) and its
    # byte-level BPE tokenizer. Three files, all needed; the sha256 of the tokenizer (a plain git
    # file, no LFS id) is the one the export's model card lists.
    ModelSpec(
        key="hayai_ocr_vision",
        kind=KIND_OCR,
        title="Hayai OCR · vision encoder",
        repo_id=_HAYAI_REPO,
        filename="hayai-ocr-vision.onnx",
        revision=_HAYAI_REVISION,
        sha256="379ec20e7d5b134e6bd0e7c5cf0a4e705318129bfb710e25e69c6ca027b84021",
        size=343538300,
        cache_env="ONNX_CACHE_DIR",
        selector=HAYAI_OCR_PROVIDER,
        description="Hayai OCR (Japanese, Chinese, Korean, English bubble text): SigLIP2 vision encoder.",
    ),
    ModelSpec(
        key="hayai_ocr_decoder",
        kind=KIND_OCR,
        title="Hayai OCR · text decoder",
        repo_id=_HAYAI_REPO,
        filename="hayai-ocr-decoder.onnx",
        revision=_HAYAI_REVISION,
        sha256="23342ad16efee65486347b7ac15c98d5f78412eb4c4bee3236d03d8478cb0e20",
        size=255717567,
        cache_env="ONNX_CACHE_DIR",
        selector=HAYAI_OCR_PROVIDER,
        description="Hayai OCR (Japanese, Chinese, Korean, English bubble text): 12-layer text decoder.",
    ),
    ModelSpec(
        key="hayai_ocr_tokenizer",
        kind=KIND_OCR,
        title="Hayai OCR · tokenizer",
        repo_id=_HAYAI_REPO,
        filename="hayai-ocr-tokenizer.json",
        revision=_HAYAI_REVISION,
        sha256="f8a0a909c628a684fe463094614e236a8b1d3609e7770f77e7beafaf1056bf13",
        size=1247253,
        cache_env="ONNX_CACHE_DIR",
        selector=HAYAI_OCR_PROVIDER,
        description="Hayai OCR (Japanese, Chinese, Korean, English bubble text): tokenizer.",
    ),
    # Qota-OCR (the 'qota-ocr' OCR provider): a PP-OCRv6_small_rec line recognizer with Korean
    # added (Korean, Japanese, Chinese, English; Korean vertical text too), read behind the
    # PP-OCRv6 manga detector. Its characters are preprocessor_config.json's character_list.
    ModelSpec(
        key="qota_ocr_rec",
        kind=KIND_OCR,
        title="Qota-OCR reader",
        repo_id=_QOTA_REPO,
        filename="onnx/model.onnx",
        revision=_QOTA_REVISION,
        sha256="27ccd15d20a753652273a49e36b75530477687738dd503edce5f4e2b819a4d36",
        size=26743431,
        cache_env="ONNX_CACHE_DIR",
        selector=QOTA_OCR_PROVIDER,
        description="Qota-OCR text recognition: Korean mixed with Japanese, Chinese and English.",
        local_name="rapidocr/Qota-OCR/model.onnx",
        companions=("qota_ocr_characters",),
    ),
    ModelSpec(
        key="qota_ocr_characters",
        kind=KIND_OCR,
        title="Qota-OCR characters",
        repo_id=_QOTA_REPO,
        filename="preprocessor_config.json",
        revision=_QOTA_REVISION,
        sha256="fffcd60e1d556f2529efeb026797bbea269951c0f633812852c2aa33aa42e460",
        size=333099,
        cache_env="ONNX_CACHE_DIR",
        selector=QOTA_OCR_PROVIDER,
        local_name="rapidocr/Qota-OCR/preprocessor_config.json",
    ),
    # PaddleOCR-VL 1.8 (the 'paddleocr-vl' OCR provider, paddleocr_vl.py): the 0.9B model and
    # its vision projector as GGUF, run by llama.cpp's llama-server (CPU build, one per machine).
    ModelSpec(
        key="paddleocr_vl_model",
        kind=KIND_OCR,
        title="PaddleOCR-VL 1.8 · model",
        repo_id=_PADDLEOCR_VL_REPO,
        filename="PaddleOCR-VL-1.8-GGUF.gguf",
        revision=_PADDLEOCR_VL_REVISION,
        sha256="01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac",
        size=935768736,
        cache_env="ONNX_CACHE_DIR",
        selector=PADDLEOCR_VL_PROVIDER,
        description="PaddleOCR-VL 1.8 vision-language OCR model (GGUF).",
        local_name="paddleocr-vl/PaddleOCR-VL-1.8-GGUF.gguf",
    ),
    ModelSpec(
        key="paddleocr_vl_mmproj",
        kind=KIND_OCR,
        title="PaddleOCR-VL 1.8 · vision projector",
        repo_id=_PADDLEOCR_VL_REPO,
        filename="PaddleOCR-VL-1.8-GGUF-mmproj.gguf",
        revision=_PADDLEOCR_VL_REVISION,
        sha256="7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567",
        size=881770560,
        cache_env="ONNX_CACHE_DIR",
        selector=PADDLEOCR_VL_PROVIDER,
        description="PaddleOCR-VL 1.8 vision projector (GGUF mmproj).",
        local_name="paddleocr-vl/PaddleOCR-VL-1.8-GGUF-mmproj.gguf",
    ),
    *(ModelSpec(
        key=f"llama_cpp_{machine.lower().replace('-', '_')}",
        kind=KIND_OCR,
        title=f"llama.cpp {LLAMA_CPP_BUILD} (runs PaddleOCR-VL)",
        repo_id="ggml-org/llama.cpp",
        filename=name,
        revision=LLAMA_CPP_BUILD,
        sha256=sha256,
        size=size,
        cache_env="ONNX_CACHE_DIR",
        selector=PADDLEOCR_VL_PROVIDER,
        description="llama.cpp's llama-server (CPU build), which serves PaddleOCR-VL.",
        local_name=f"paddleocr-vl/{name}",
        source_url=_LLAMA_CPP_URL.format(name),
        machine=machine,
    ) for machine, name, size, sha256 in (
        ("Windows-x64", "llama-b13526-bin-win-cpu-x64.zip", 27726376,
         "143ba3c139075cff930f65b2a8a042e4fdfbb1494df7d594e785d2d8a5477be2"),
        ("Darwin-arm64", "llama-b13526-bin-macos-arm64.tar.gz", 17859127,
         "4e5908c1dcbea76e7465485be630e2799a56dab5015f1fbed447546a7f7c40d5"),
        ("Linux-x64", "llama-b13526-bin-ubuntu-x64.tar.gz", 24795142,
         "517848f4ca9a4cee721bbfda48c410cc899716a2832d7dfb4edb7f57fdddde96"),
        ("Linux-arm64", "llama-b13526-bin-ubuntu-arm64.tar.gz", 20202897,
         "1c2bbfd50c50816ebc8e88f0639c0c8e45bf71399c29a9ffbb97a41476ef0bbb"),
    )),
    ModelSpec(
        key=NER_MODEL_KEY,
        kind=KIND_NER,
        title="English named-entity model (NER)",
        repo_id=_NER_REPO,
        filename="onnx/model_quantized.onnx",
        revision=_NER_REVISION,
        sha256="caaee70a5518ec7f9e46e5308fcc9263a8c227703a9ce46cf61c69a552349648",
        size=108952255,
        cache_env="ONNX_CACHE_DIR",
        selector="ner",
        local_name="ner/bert-base-NER/model_quantized.onnx",
        description="Finds person / place / organization names in translated chapters for the glossary name check.",
        companions=("bert_base_ner_vocab", "bert_base_ner_config"),
    ),
    ModelSpec(
        key="bert_base_ner_vocab",
        kind=KIND_NER,
        title="English named-entity model vocabulary",
        repo_id=_NER_REPO,
        filename="vocab.txt",
        revision=_NER_REVISION,
        sha256="eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02",
        size=213450,
        cache_env="ONNX_CACHE_DIR",
        selector="ner",
        local_name="ner/bert-base-NER/vocab.txt",
    ),
    ModelSpec(
        key="bert_base_ner_config",
        kind=KIND_NER,
        title="English named-entity model labels",
        repo_id=_NER_REPO,
        filename="config.json",
        revision=_NER_REVISION,
        sha256="a73a2eccc921bbdea95a94b49a157d3694b5c2abbae7a6f3000e14404a9c31a8",
        size=999,
        cache_env="ONNX_CACHE_DIR",
        selector="ner",
        local_name="ner/bert-base-NER/config.json",
    ),
)

# Picture subtitles (subtitle_ocr): the models of the owner's ocrrr project (ocrrr-models/registry.rs).
_MONKT = ("monkt/paddleocr-onnx", "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65")
_OPTICSWOLF = ("opticsWolf/rapidocr-ppocrv5-onnx", "d19f569c677b3b883276a901a2cefe1aaf0e36a6")
_QOTA = ("atonlee/Qota-OCR", "b3e644a61b307b55d82839016576cbee03670d58")
_JAPAN_V4 = ("cycloneboy/japan_PP-OCRv4_rec_infer", "8b74c9c49566cda5dee25c719bb85890363f1d49")
#: (video_ocr_model value, title, repo, recognizer (file, sha256, size), characters (file, sha256, size))
_SUBTITLE_OCR_ROWS = (
    ("qota", "Qota-OCR: Korean + Chinese/Japanese/English", _QOTA,
     ("onnx/model.onnx", "27ccd15d20a753652273a49e36b75530477687738dd503edce5f4e2b819a4d36", 26743431),
     ("preprocessor_config.json", "fffcd60e1d556f2529efeb026797bbea269951c0f633812852c2aa33aa42e460", 333099)),
    ("ppocrv5-korean", "PP-OCRv5 Korean", _MONKT,
     ("languages/korean/rec.onnx", "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa", 13401252),
     ("languages/korean/dict.txt", "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7", 47451)),
    ("ppocrv5-chinese", "PP-OCRv5 Chinese + Japanese + English", _MONKT,
     ("languages/chinese/rec.onnx", "26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a", 84468836),
     ("languages/chinese/dict.txt", "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b", 74012)),
    ("ppocrv5-chinese-mobile", "PP-OCRv5 mobile Chinese + Japanese + English", _OPTICSWOLF,
     ("ppocrv5_rec_infer.onnx", "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092", 16534782),
     ("ppocrv5_dict.txt", "1ea29636956177e400af712d9782e7693f3fb25f98617bed10479d2965a836fd", 92395)),
    ("ppocrv4-japan", "PP-OCRv4 Japanese", _JAPAN_V4,
     ("model.onnx", "bb0f23444c059d27a615c1a426414240bbd02d3658900d0455e007dc47d3e4a4", 9735983),
     ("japan_dict.txt", "2a0842e81ef31d6a99d811a36fc12c33e37aa9406667ef1bd9b468f9108a66bf", 21731)),
    ("ppocrv5-english", "PP-OCRv5 English", _MONKT,
     ("languages/english/rec.onnx", "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7", 7830888),
     ("languages/english/dict.txt", "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6", 1416)),
    ("ppocrv5-latin", "PP-OCRv5 Latin: French, German, Spanish...", _MONKT,
     ("languages/latin/rec.onnx", "614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409", 7862832),
     ("languages/latin/dict.txt", "3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff", 1634)),
    ("ppocrv5-cyrillic", "PP-OCRv5 Cyrillic: Russian, Ukrainian...", _MONKT,
     ("languages/eslav/rec.onnx", "dc6bf0e855247decce214ba6dae5bc135fa0ad725a5918a7fcfb59fad6c9cdee", 7870092),
     ("languages/eslav/dict.txt", "3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb", 1663)),
    ("ppocrv5-arabic", "PP-OCRv5 Arabic", _MONKT,
     ("languages/arabic/rec.onnx", "7982d371612785238fd99080cff36354deaec84fdc6ff7da9c82af4243fa0c9a", 8978664),
     ("languages/arabic/dict.txt", "637c27c88512c22089bef927b34ada08f748dc132ac70facd68d8202384c2726", 405)),
    ("ppocrv5-greek", "PP-OCRv5 Greek", _MONKT,
     ("languages/greek/rec.onnx", "13373f736dbb229e96945fc41c2573403d91503b0775c7b7294839e0c5f3a7a3", 7791200),
     ("languages/greek/dict.txt", "31defc62c0c3ad3674a82da6192226a2ba98ef4ff014a7045cb88d59f9c3de31", 1103)),
    ("ppocrv5-thai", "PP-OCRv5 Thai", _MONKT,
     ("languages/thai/rec.onnx", "2b6e56b1872200349e227574c25aeb0e0f9af9b8356e9ff5f75ac543a535669a", 7873480),
     ("languages/thai/dict.txt", "57f5406f94bb6688fb7077f7be65f08bbd71cecf48c01ea26c522cb5c4836b7a", 1767)),
    ("ppocrv5-devanagari", "PP-OCRv5 Devanagari: Hindi, Marathi...", _MONKT,
     ("languages/hindi/rec.onnx", "43df175fa3c877fbf7bcc4e5bd1e203e24ec450cd3ea96c9e802c86e39a4d4cf", 8980224),
     ("languages/hindi/dict.txt", "b5f1be6d8bbff1a19fb96c5d4ca96a423380234bb7d2ce0e07b5838adb4d18ea", 508)),
    ("ppocrv5-tamil", "PP-OCRv5 Tamil", _MONKT,
     ("languages/tamil/rec.onnx", "fba9a00af746c8f3ef4f091cf966880222cd7245a60f6a953670593630c0ca4f", 8970084),
     ("languages/tamil/dict.txt", "e93e694814afd9ff1e918b6f4bb4267fb4c65a9344ee5d7464f9135b90c0a270", 352)),
    ("ppocrv5-telugu", "PP-OCRv5 Telugu", _MONKT,
     ("languages/telugu/rec.onnx", "669946d9ad4de93e8d1b13f7e72c59cc2cc2de91bb24e22aad7503a6cc5757ee", 8976064),
     ("languages/telugu/dict.txt", "ee9946a60d7701977474e89883694a4ca20eaa3868a23334bf7940dcd008f0f9", 429)),
)
#: The text detector they share: PP-OCRv5's small one. ocrrr's default is the 88 MB server detector, which is made for
#: whole pages; on subtitle pictures the small one reads better and faster.
SUBTITLE_OCR_DETECTOR = "subocr_detector"


def _subtitle_ocr_specs():
    def spec(key, title, repo, file, local_name, selector, companions=()):
        return ModelSpec(key=key, kind=KIND_SUBTITLE_OCR, title=title, repo_id=repo[0], revision=repo[1],
                         filename=file[0], sha256=file[1], size=file[2], cache_env="ONNX_CACHE_DIR",
                         selector=selector, local_name=local_name, companions=companions,
                         description="Reads picture subtitles (Settings > Subtitles).")

    out = [spec(SUBTITLE_OCR_DETECTOR, "PP-OCRv5 text detector for subtitles", _OPTICSWOLF,
                ("ppocrv5_det_infer.onnx", "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d", 4826518),
                "subtitle_ocr/ppocrv5_mobile_det.onnx", "detector")]
    for value, title, repo, model, characters in _SUBTITLE_OCR_ROWS:
        folder = "rapidocr/Qota-OCR" if value == "qota" else f"subtitle_ocr/{value}"
        name = "model.onnx" if value == "qota" else "rec.onnx"
        text = characters[0] if value == "qota" else "dict.txt"
        out.append(spec(f"subocr_{value}", title, repo, model, f"{folder}/{name}", value,
                        (f"subocr_{value}_characters",)))
        out.append(spec(f"subocr_{value}_characters", f"{title} · characters", repo, characters, f"{folder}/{text}",
                        value))
    return tuple(out)


_SPECS += _subtitle_ocr_specs()


def subtitle_ocr_spec(value: str) -> Optional[ModelSpec]:
    """The recognizer a ``video_ocr_model`` value names (``ppocrv5-korean``), or None."""
    return REGISTRY.get(f"subocr_{value}") if value != "detector" else None


REGISTRY: Dict[str, ModelSpec] = {spec.key: spec for spec in _SPECS}
_COMPANION_KEYS = frozenset(key for spec in _SPECS for key in spec.companions)

#: rapidocr_language value -> the registered models RapidOCR loads for it (detector, recognizer).
#: "builtin" (and detection-only runs) use the models the rapidocr_onnxruntime package ships.
RAPIDOCR_MODELS: Dict[str, tuple] = {
    "manga": ("ppocr_manga_det", "ppocr_manga_rec"),
    "korean": ("ppocr_manga_det", "ppocr_korean_rec"),
    "qota": ("ppocr_manga_det", "qota_ocr_rec"),
}
RAPIDOCR_BUILTIN = "builtin"
#: The line-recognizer OCR providers -> their RAPIDOCR_MODELS set (detector, recognizer).
LINE_OCR_PROVIDERS: Dict[str, str] = {QOTA_OCR_PROVIDER: "qota", PPOCRV5_KOREAN_PROVIDER: "korean"}

MOBILE_DETECTOR_KEY = "rtdetr_v4_s_int8"
MOBILE_INPAINTER_KEY = "aot_onnx"

ModelRef = Union[str, ModelSpec]


# The Model Information texts of the manga tab's local inpainting models (moved verbatim from
# MangaTranslationTab._show_model_info in U9; the mobile Model manager's ⓘ shows the same text).
MODEL_INFO = {
    'aot': "AOT GAN Model:\n\n"
           "• Auto-downloads from HuggingFace\n"
           "• Traced PyTorch JIT model\n"
           "• Good for general inpainting\n"
           "• Fast processing speed\n"
           "• File size: ~100MB",

    'aot_onnx': "AOT ONNX Model:\n\n"
                "• Optimized ONNX version\n"
                "• Auto-downloads from HuggingFace\n"
                "• 2-3x faster than PyTorch version\n"
                "• Great for batch processing\n"
                "• Lower memory usage\n"
                "• File size: ~100MB",

    'lama': "LaMa Model:\n\n"
            "• Auto-downloads anime-optimized version\n"
            "• Best quality for manga/anime\n"
            "• Large model (~200MB)\n"
            "• Excellent at removing text from bubbles\n"
            "• Preserves art style well",

    'anime': "Anime-Specific Model:\n\n"
             "• Same as LaMa anime version\n"
             "• Optimized for manga/anime art\n"
             "• Auto-downloads from GitHub\n"
             "• Recommended for manga translation\n"
             "• Preserves screen tones and patterns",

    'anime_onnx': "Anime ONNX Model:\n\n"
                  "• Optimized ONNX version for speed\n"
                  "• Auto-downloads from HuggingFace\n"
                  "• 2-3x faster than PyTorch version\n"
                  "• Perfect for batch processing\n"
                  "• Same quality as anime model\n"
                  "• File size: ~190MB\n"
                  "• DEFAULT for inpainting",

    'custom-image-edit': "Custom Image Edit Endpoint:\n\n"
                         "- Select a local .gguf model file\n"
                         "- Sends masked manga cleanup requests to the Custom Image Edit Endpoint\n"
                         "- Uses the OpenAI-compatible /images/edits API\n"
                         "- Text requests keep using your normal LLM endpoint\n"
                         "- Best for running a local image-edit model beside a separate cloud/text LLM",

    'mat': "MAT Model:\n\n"
           "• Manual download required\n"
           "• Get from: github.com/fenglinglwb/MAT\n"
           "• Good for high-resolution images\n"
           "• Slower but high quality\n"
           "• File size: ~500MB",

    'ollama': "Ollama:\n\n"
              "• Uses local Ollama server\n"
              "• No model download needed here\n"
              "• Run: ollama pull llava\n"
              "• Context-aware inpainting\n"
              "• Requires Ollama running locally",

    'sd_local': "Stable Diffusion:\n\n"
                "• Manual download required\n"
                "• Get from HuggingFace\n"
                "• Requires significant VRAM (4-8GB)\n"
                "• Best quality but slowest\n"
                "• Can use custom prompts"
}


def model_info(model_type: str) -> str:
    """The ⓘ text of a local inpainting model type (the desktop fallback for unknown types)."""
    return MODEL_INFO.get(model_type, "Please select a model type first")


def get_spec(model: ModelRef) -> ModelSpec:
    """The ModelSpec for a registry key (or the spec itself). KeyError when unknown."""
    if isinstance(model, ModelSpec):
        return model
    try:
        return REGISTRY[str(model)]
    except KeyError:
        raise KeyError(f"unknown manga model {model!r}") from None


def specs(kind: Optional[str] = None) -> List[ModelSpec]:
    """Registered models in display order, optionally only one kind (companion files are
    part of the model that lists them; a file for another machine, ``ModelSpec.machine``, is not
    listed)."""
    machine = current_machine()
    return [spec for spec in _SPECS if (kind is None or spec.kind == kind) and spec.key not in _COMPANION_KEYS
            and spec.machine in ("", machine)]


def find_spec(repo_id: str, filename: str) -> Optional[ModelSpec]:
    """The registered model for a Hugging Face (repo, file) pair, or None."""
    repo = str(repo_id or "").strip()
    name = str(filename or "").strip()
    for spec in _SPECS:
        if spec.repo_id == repo and spec.filename == name:
            return spec
    return None


def spec_for_detector_variant(onnx_filename: str) -> Optional[ModelSpec]:
    """The detector for an ``rtdetr_onnx_variant`` value (a file name), or None."""
    name = os.path.basename(str(onnx_filename or "").strip())
    for spec in specs(KIND_DETECTOR):
        if spec.selector == name:
            return spec
    return None


def rapidocr_model_sets(language: Any = "auto", language_hints: Optional[Iterable[str]] = None) -> List[str]:
    """The RAPIDOCR_MODELS sets a RapidOCR run uses for ``rapidocr_language``: "manga" /
    "korean" as picked, none for "builtin", and for "auto" (or any other value) the sets
    the OCR language hints (``manga_settings.ocr.language_hints``, default ja / ko / zh) ask
    for: Korean only -> korean; ja/zh only -> manga; both -> manga, with the Korean reader
    for the lines it reads better (ocr_manager.RapidOCRProvider)."""
    value = str(language or "auto").strip().lower()
    if value == RAPIDOCR_BUILTIN:
        return []
    if value in RAPIDOCR_MODELS:
        return [value]
    hints = {str(h or "").strip().lower()[:2] for h in (language_hints if language_hints is not None
                                                         else ("ja", "ko", "zh"))}
    korean = "ko" in hints
    other = bool(hints - {"ko"}) or not korean
    return (["manga"] if other else []) + (["korean"] if korean else [])


def rapidocr_model_keys(config: Optional[Dict[str, Any]]) -> List[str]:
    """Registry keys (no companions) of the models a RapidOCR run with ``config`` loads (none
    when the OCR provider is not RapidOCR)."""
    config = config if isinstance(config, dict) else {}
    provider = config.get("manga_ocr_provider") or config.get("ocr_provider")
    if str(provider or "") != "rapidocr":
        return []
    manga = config.get("manga_settings") if isinstance(config.get("manga_settings"), dict) else {}
    ocr = manga.get("ocr") if isinstance(manga.get("ocr"), dict) else {}
    keys: List[str] = []
    for name in rapidocr_model_sets(config.get("rapidocr_language", "auto"), ocr.get("language_hints")):
        keys += [key for key in RAPIDOCR_MODELS[name] if key not in keys]
    return keys


# =========================================================================== inpaint method
#: ``manga_inpaint_method`` (and ``manga_settings.inpainting.method``) values: 'cloud' (Replicate),
#: 'local' (a local inpainting model, ``manga_local_inpaint_model``), 'api' (the custom image edit
#: endpoint) and 'hybrid'. Before 'api' existed the image edit endpoint was the 'local' method with
#: the local model 'custom-image-edit'; such a config reads as 'api' (``normalize_inpaint_method``)
#: and ``migrate_inpaint_method`` rewrites it. An 'api' config stores 'custom-image-edit' as its
#: local model, so the run path (LocalInpainter) loads the image edit inpainter for both methods.
INPAINT_METHOD_API = "api"
CUSTOM_IMAGE_EDIT_INPAINTER = "custom-image-edit"
#: The methods that run through LocalInpainter (the local model, or the image edit endpoint).
LOCAL_PIPELINE_INPAINT_METHODS = ("local", INPAINT_METHOD_API)
_IMAGE_EDIT_LOCAL_MODELS = (CUSTOM_IMAGE_EDIT_INPAINTER, "qwen_image_edit")


def normalize_inpaint_method(method: Any, local_model: Any = None, default: str = "local") -> str:
    """The inpainting method a config means: 'api' for 'api' and for the old 'local' +
    'custom-image-edit' (or 'qwen_image_edit') pair, else the stored method ('local' when unset)."""
    name = str(method or "").strip().lower() or default
    if name == "local" and str(local_model or "").strip().lower() in _IMAGE_EDIT_LOCAL_MODELS:
        return INPAINT_METHOD_API
    return name


def effective_inpaint_model(method: Any, local_model: Any, default: str = "anime_onnx") -> str:
    """The model LocalInpainter loads for ``method``: 'custom-image-edit' for the API method,
    else the stored local model (``default`` when unset)."""
    if normalize_inpaint_method(method, local_model) == INPAINT_METHOD_API:
        return CUSTOM_IMAGE_EDIT_INPAINTER
    return str(local_model or "").strip() or default


def migrate_inpaint_method(config: Any) -> bool:
    """Move an old 'local' + 'custom-image-edit' config to the 'api' method (in place, top-level and
    nested copies); an 'api' config gets 'custom-image-edit' as its local model. A real local model,
    'cloud' and 'hybrid' are left alone. Returns whether anything changed."""
    if not isinstance(config, dict):
        return False
    manga = config.get("manga_settings")
    inpainting = manga.get("inpainting") if isinstance(manga, dict) else None
    if not isinstance(inpainting, dict):
        inpainting = None
    method = config.get("manga_inpaint_method")
    if _unset(method) and inpainting is not None:
        method = inpainting.get("method")
    model = config.get("manga_local_inpaint_model")
    if _unset(model) and inpainting is not None:
        model = inpainting.get("local_method")
    if normalize_inpaint_method(method, model) != INPAINT_METHOD_API:
        return False
    changed = False
    slots = [(config, "manga_inpaint_method", INPAINT_METHOD_API),
             (config, "manga_local_inpaint_model", CUSTOM_IMAGE_EDIT_INPAINTER)]
    if inpainting is not None:
        slots += [(inpainting, "method", INPAINT_METHOD_API),
                  (inpainting, "local_method", CUSTOM_IMAGE_EDIT_INPAINTER)]
    for holder, key, value in slots:
        if holder.get(key) != value:
            holder[key] = value
            changed = True
    return changed


def spec_for_inpaint_method(method: str) -> Optional[ModelSpec]:
    """The inpainter for a local inpainting method (aot_onnx / anime_onnx / lama_onnx), or None
    (torch JIT methods, custom-image-edit, ... have no downloadable ONNX file here)."""
    name = str(method or "").strip().lower()
    for spec in specs(KIND_INPAINTER):
        if spec.selector == name:
            return spec
    return None


def specs_for_ocr_provider(provider: str) -> List[ModelSpec]:
    """Every model file an OCR provider (``manga_ocr_provider`` value) loads; [] for providers
    with no registered model (cloud providers, PyTorch providers) and for RapidOCR, whose files
    follow ``rapidocr_language`` (``rapidocr_model_keys``), not the provider alone."""
    name = str(provider or "").strip().lower()
    if name == "rapidocr":
        return []
    if name in LINE_OCR_PROVIDERS:  # the manga detector and the provider's recognizer
        return [get_spec(key) for key in RAPIDOCR_MODELS[LINE_OCR_PROVIDERS[name]]]
    return [spec for spec in specs(KIND_OCR) if spec.selector == name]


def current_machine() -> str:
    """This machine as a ModelSpec.machine value: "<platform.system()>-<x64|arm64|...>"."""
    import platform
    arch = platform.machine().lower()
    arch = "arm64" if arch in ("arm64", "aarch64") else "x64" if arch in ("amd64", "x86_64") else arch
    if mobile_runtime.is_mobile():  # Android reports "Linux": no desktop build runs there
        return f"Mobile-{arch}"
    return f"{platform.system()}-{arch}"


# =========================================================================== phone defaults
# Applied on top of the canonical manga_settings defaults (manga_settings_dialog
# default_settings / manga_settings_defaults) only when mobile_runtime.is_mobile().
# A user's stored value always wins; these only replace *defaults*.
#  * detector: the 11 MB INT8 v4-S export instead of the 168 MB detector.onnx;
#  * inpainting: AOT ONNX (23 MB) instead of the 206 MB anime LaMa;
#  * HD resize limit 1024 (desktop 1536): bounds inpainting memory on 2-4 GB phones;
#  * single-worker concurrency for on-device compute (region workers, and panel workers even
#    when parallel panels are switched on; RT-DETR runs one page at a time then, since
#    bubble_detector ties its session semaphore to panel_max_workers or defaults it to 1),
#    and models unloaded after a batch to give the memory back.
#  * ocr.rtdetr_max_concurrency is deliberately NOT overridden: manga_translator uses it as
#    the number of parallel cloud OCR calls per page (Google Vision region OCR, default 12),
#    which is network-bound, so lowering it would only slow the phone's default (cloud) OCR.
MOBILE_MANGA_SETTINGS_OVERRIDES: Dict[str, Any] = {
    "ocr": {
        "rtdetr_onnx_variant": REGISTRY[MOBILE_DETECTOR_KEY].selector,
    },
    "advanced": {
        "hd_strategy_resize_limit": 1024,
        "max_workers": 1,
        "panel_max_workers": 1,
        "unload_models_after_translation": True,
    },
    "inpainting": {
        "local_method": REGISTRY[MOBILE_INPAINTER_KEY].selector,
    },
}
MOBILE_TOP_LEVEL_OVERRIDES: Dict[str, Any] = {
    "manga_local_inpaint_model": REGISTRY[MOBILE_INPAINTER_KEY].selector,
}


def _flatten(prefix: str, value: Any, out: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    else:
        out[prefix] = value


def mobile_default_overrides() -> Dict[str, Any]:
    """Every phone default as a dotted settings key -> value
    (``manga_settings.advanced.hd_strategy_resize_limit`` -> 1024, ``manga_local_inpaint_model`` -> 'aot_onnx')."""
    out: Dict[str, Any] = {}
    _flatten("manga_settings", MOBILE_MANGA_SETTINGS_OVERRIDES, out)
    out.update(MOBILE_TOP_LEVEL_OVERRIDES)
    return out


def _deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def apply_mobile_defaults(manga_settings_defaults: Dict[str, Any], *, force: bool = False) -> Dict[str, Any]:
    """A deep copy of a canonical ``manga_settings`` *defaults* dict with the phone
    defaults layered on, when ``mobile_runtime.is_mobile()`` (or ``force``). On desktop
    the copy is returned unchanged. Merge the user's stored settings over the result."""
    result = copy.deepcopy(dict(manga_settings_defaults or {}))
    if force or mobile_runtime.is_mobile():
        _deep_merge(result, MOBILE_MANGA_SETTINGS_OVERRIDES)
    return result


def apply_mobile_top_level_defaults(top_level_defaults: Dict[str, Any], *, force: bool = False) -> Dict[str, Any]:
    """Same as apply_mobile_defaults for the top-level ``manga_*`` defaults."""
    result = copy.deepcopy(dict(top_level_defaults or {}))
    if force or mobile_runtime.is_mobile():
        result.update(copy.deepcopy(MOBILE_TOP_LEVEL_OVERRIDES))
    return result


def _unset(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _fill_unset(target: Dict[str, Any], defaults: Dict[str, Any]) -> None:
    for key, value in defaults.items():
        if isinstance(value, dict):
            node = target.get(key)
            if not isinstance(node, dict):
                if not _unset(node):
                    continue  # a stored non-dict value is the user's; leave it alone
                node = target[key] = {}
            _fill_unset(node, value)
        elif _unset(target.get(key)):
            target[key] = copy.deepcopy(value)


#: Scalable system fonts a mobile manga run renders with when no font is selected (Rendering ›
#: Font "Default"): manga_translator._find_font only probes Windows / macOS / Linux paths, so on a
#: phone every render path fell back to ``ImageFont.load_default()`` (a fixed 10 px bitmap-sized
#: font without CJK glyphs; font size modes had no effect). First existing file wins.
MOBILE_DEFAULT_FONTS = (
    "/system/fonts/Roboto-Regular.ttf",                      # Android
    "/system/fonts/NotoSans-Regular.ttf",
    "/system/fonts/DroidSans.ttf",
    "/System/Library/Fonts/Core/Helvetica.ttc",              # iOS
    "/System/Library/Fonts/Core/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
)
#: Targets whose scripts Roboto lacks: the CJK system fonts first.
MOBILE_CJK_FONTS = (
    "/system/fonts/NotoSansCJK-Regular.ttc",                 # Android
    "/system/fonts/NotoSansSC-Regular.otf",
    "/system/fonts/DroidSansFallback.ttf",
    "/System/Library/Fonts/Core/PingFang.ttc",               # iOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Core/AppleSDGothicNeo.ttc",
)
_CJK_TARGETS = ("chinese", "japanese", "korean", "zh", "ja", "ko", "cantonese", "traditional", "simplified")


def mobile_default_font(target_language: Any = None, *, candidates: Optional[Iterable[str]] = None) -> Optional[str]:
    """The scalable system font a phone run renders with for ``target_language`` (None: none found)."""
    if candidates is None:
        target = str(target_language or "").strip().lower()
        cjk = any(word in target for word in _CJK_TARGETS)
        candidates = (MOBILE_CJK_FONTS + MOBILE_DEFAULT_FONTS) if cjk else (MOBILE_DEFAULT_FONTS + MOBILE_CJK_FONTS)
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def apply_mobile_run_defaults(config: Dict[str, Any], *, force: bool = False) -> Dict[str, Any]:
    """Put the phone defaults into the config a manga run starts from (in place; returns it).

    The run reads the config with the desktop's own fallbacks (``detector.onnx``,
    ``anime_onnx``, the 1536 px HD limit, desktop worker counts), so the phone defaults the
    settings UI shows (``apply_mobile_defaults``) only take effect when they are in the config.
    Every key of ``MOBILE_MANGA_SETTINGS_OVERRIDES`` / ``MOBILE_TOP_LEVEL_OVERRIDES`` that the
    config does not store (absent, None or blank) is filled; a stored value always wins.

    The local inpainting model is stored twice: ``manga_local_inpaint_model`` (what the
    Settings tab shows and writes, and what ``required_models`` reads; the desktop calls it
    "more up-to-date than nested inpainting") and ``manga_settings.inpainting.local_method``
    (what the run's tab state reads). The run gets the top-level value in both when it is set,
    else the nested one in both, so it loads the model Settings shows; the phone default fills
    them only when neither is set.

    Mobile only (or ``force``): on desktop the config is returned untouched.
    """
    if not isinstance(config, dict) or not (force or mobile_runtime.is_mobile()):
        return config
    manga = config.get("manga_settings")
    if not isinstance(manga, dict):
        manga = config["manga_settings"] = {}
    inpainting = manga.get("inpainting")
    if not isinstance(inpainting, dict):
        inpainting = manga["inpainting"] = {}
    top_key = "manga_local_inpaint_model"
    top, nested = config.get(top_key), inpainting.get("local_method")
    if not _unset(top):
        inpainting["local_method"] = top
    elif not _unset(nested):
        config[top_key] = nested
    mobile_model_guard(config, force=True)
    _fill_unset(manga, MOBILE_MANGA_SETTINGS_OVERRIDES)
    _fill_unset(config, MOBILE_TOP_LEVEL_OVERRIDES)
    if _unset(config.get("manga_font_path")):  # Rendering › Font "Default": a scalable system font
        font = mobile_default_font(config.get("output_language"))
        if font:
            config["manga_font_path"] = font
    return config


#: Mobile only: the RT-DETR export / local inpainting model the user picked in the phone's manga
#: Settings, ``{"detector": <rtdetr_onnx_variant>, "inpaint": <local method>}`` (written by the
#: mobile settings next to the desktop keys). A config imported from (or synced with) the desktop
#: stores the desktop defaults ``detector.onnx`` (161 MB) / ``anime_onnx`` (197 MB); a phone run
#: used them as "stored values" and downloaded the heavy models. ``mobile_model_guard`` keeps a
#: heavy registered model only when it is the one recorded here.
MOBILE_MODEL_CHOICE_KEY = "manga_mobile_model_choice"


def _mobile_choice(config: Dict[str, Any], kind: str) -> str:
    choice = config.get(MOBILE_MODEL_CHOICE_KEY)
    return str(choice.get(kind) or "").strip() if isinstance(choice, dict) else ""


def mobile_model_guard(config: Dict[str, Any], *, force: bool = False) -> List[tuple]:
    """On a phone run's config (in place; mobile only, or ``force``): a stored detector export or
    local inpainting model that is a registered non-phone-default (heavy) model, or a detector
    export bubble_detector does not know (it would fall back to ``detector.onnx``), becomes the
    phone default unless the user picked exactly that model in the mobile Settings
    (``MOBILE_MODEL_CHOICE_KEY``). A local inpainting model with an existing file of the user's own
    (``manga_<method>_model_path``) is kept. Returns ``(kind, old, new)`` for every replacement."""
    if not isinstance(config, dict) or not (force or mobile_runtime.is_mobile()):
        return []
    changes: List[tuple] = []
    manga = config.get("manga_settings") if isinstance(config.get("manga_settings"), dict) else {}
    ocr = manga.get("ocr") if isinstance(manga.get("ocr"), dict) else None
    if ocr is not None and not _unset(ocr.get("rtdetr_onnx_variant")):
        variant = str(ocr.get("rtdetr_onnx_variant"))
        spec = spec_for_detector_variant(variant)
        if spec is None or (not spec.phone_default and _mobile_choice(config, KIND_DETECTOR) != spec.selector):
            new = REGISTRY[MOBILE_DETECTOR_KEY].selector
            ocr["rtdetr_onnx_variant"] = new
            changes.append((KIND_DETECTOR, variant, new))
    inpainting = manga.get("inpainting") if isinstance(manga.get("inpainting"), dict) else None
    slots = [(config, "manga_local_inpaint_model")]
    if inpainting is not None:
        slots.append((inpainting, "local_method"))
    new = REGISTRY[MOBILE_INPAINTER_KEY].selector
    for holder, key in slots:
        value = holder.get(key)
        spec = spec_for_inpaint_method(value) if not _unset(value) else None
        if spec is None or spec.phone_default or _mobile_choice(config, KIND_INPAINTER) == spec.selector:
            continue
        custom = str(config.get(f"manga_{spec.selector}_model_path") or config.get(f"{spec.selector}_model_path") or "")
        if custom and os.path.isfile(custom):
            continue
        holder[key] = new
        if not any(c[0] == KIND_INPAINTER and c[1] == value for c in changes):
            changes.append((KIND_INPAINTER, str(value), new))
    return changes


def _default_for(path: tuple, desktop_default: Any) -> Any:
    if mobile_runtime.is_mobile():
        node: Any = MOBILE_MANGA_SETTINGS_OVERRIDES
        for part in path:
            if not isinstance(node, dict) or part not in node:
                return desktop_default
            node = node[part]
        return node
    return desktop_default


def required_models(config: Optional[Dict[str, Any]]) -> List[ModelSpec]:
    """The registered models a manga run with ``config`` loads.

    Mirrors the lookups of the run path: the RT-DETR ONNX detector when bubble
    detection is on with ``detector_type`` 'rtdetr_onnx'; the local ONNX inpainter
    when inpainting is not skipped, the method is 'local' and no model file of the
    user's own is configured (``manga_<method>_model_path``); the RapidOCR models of
    ``rapidocr_language`` when RapidOCR is the OCR provider (``rapidocr_model_keys``), the
    other OCR providers' model files (``specs_for_ocr_provider``, e.g. Hayai OCR).
    Missing values take the desktop GUI's defaults, or the phone defaults on mobile.
    """
    config = config if isinstance(config, dict) else {}
    if mobile_runtime.is_mobile():  # what a phone run loads (apply_mobile_run_defaults' guard)
        config = copy.deepcopy(config)
        mobile_model_guard(config)
    manga = config.get("manga_settings") if isinstance(config.get("manga_settings"), dict) else {}
    out: List[ModelSpec] = []

    ocr = manga.get("ocr") if isinstance(manga.get("ocr"), dict) else {}
    detection_on = ocr.get("bubble_detection_enabled", True)
    detector_type = ocr.get("detector_type", _default_for(("ocr", "detector_type"), "rtdetr_onnx"))
    if detection_on and str(detector_type or "") == "rtdetr_onnx":
        variant = ocr.get("rtdetr_onnx_variant") or _default_for(("ocr", "rtdetr_onnx_variant"), "detector.onnx")
        spec = spec_for_detector_variant(variant)
        if spec is not None:
            out.append(spec)

    if not config.get("manga_skip_inpainting", False):
        inpainting = manga.get("inpainting") if isinstance(manga.get("inpainting"), dict) else {}
        method = config.get("manga_inpaint_method") or inpainting.get("method") or "local"
        if str(method) == "local":
            default_local = (MOBILE_TOP_LEVEL_OVERRIDES["manga_local_inpaint_model"]
                             if mobile_runtime.is_mobile() else "anime_onnx")
            local = config.get("manga_local_inpaint_model") or inpainting.get("local_method") or default_local
            spec = spec_for_inpaint_method(local)
            custom = str(config.get(f"manga_{local}_model_path") or config.get(f"{local}_model_path") or "")
            if spec is not None and not (custom and os.path.isfile(custom)):
                out.append(spec)

    out += [REGISTRY[key] for key in rapidocr_model_keys(config)]
    provider = config.get("manga_ocr_provider") or config.get("ocr_provider") or ""
    out.extend(specs_for_ocr_provider(provider))
    return out


def missing_models(config: Optional[Dict[str, Any]]) -> List[ModelSpec]:
    """required_models(config) that are not downloaded yet."""
    return [spec for spec in required_models(config) if not is_installed(spec)]


# =========================================================================== paths
def mobile_models_root(data_dir: Optional[str] = None) -> Optional[str]:
    """``<data>/models`` (data = ``data_dir`` or GLOSSARION_DATA_DIR), or None without a data dir."""
    data = str(data_dir if data_dir is not None else os.environ.get("GLOSSARION_DATA_DIR", "")).strip()
    return os.path.join(data, MODELS_DIRNAME) if data else None


def cache_env(models_root: Union[str, "os.PathLike[str]"]) -> Dict[str, str]:
    """BUBBLE_CACHE_DIR / MODEL_CACHE_DIR / ONNX_CACHE_DIR under ``models_root`` (the mobile
    bootstrap sets these before any manga module is imported)."""
    root = os.fspath(models_root)
    return {name: os.path.join(root, sub) for name, sub in CACHE_ENV_SUBDIRS.items()}


def default_cache_dir(env_name: str, desktop_default: Optional[str] = None) -> str:
    """The directory a backend module uses for ``env_name`` when the variable is unset.

    Desktop: ``desktop_default`` (or DESKTOP_CACHE_DEFAULTS), unchanged. Mobile with a
    data dir: ``<data>/models/<sub>`` so a model never lands in the process cwd.
    """
    if env_name not in CACHE_ENV_SUBDIRS:
        raise KeyError(f"not a model cache variable: {env_name!r}")
    if desktop_default is None:
        desktop_default = os.path.expanduser(DESKTOP_CACHE_DEFAULTS[env_name])
    if mobile_runtime.is_mobile():
        root = mobile_models_root()
        if root:
            return os.path.join(root, CACHE_ENV_SUBDIRS[env_name])
    return desktop_default


def cache_dir(env_name: str) -> str:
    """The cache directory in effect: ``os.environ.get(env_name, default_cache_dir(env_name))``,
    the same expression bubble_detector / local_inpainter evaluate."""
    return os.environ.get(env_name, default_cache_dir(env_name))


def model_path(model: ModelRef, dest_dir: Optional[str] = None) -> str:
    """Where the model file lives (and where the backend module looks for it)."""
    spec = get_spec(model)
    base = dest_dir if dest_dir else cache_dir(spec.cache_env)
    return os.path.join(base, *(spec.local_name or spec.filename).split("/"))


def partial_path(model: ModelRef, dest_dir: Optional[str] = None) -> str:
    """The resumable partial download next to ``model_path`` (``<file>.partial``)."""
    return model_path(model, dest_dir) + PARTIAL_SUFFIX


def is_installed(model: ModelRef, dest_dir: Optional[str] = None, *, verify_hash: bool = False) -> bool:
    """True when the model file (and its companions) exists with the expected size (and sha256
    when ``verify_hash``)."""
    spec = get_spec(model)
    if not _file_installed(spec, dest_dir) or (verify_hash and not verify(spec, dest_dir)):
        return False
    return all(is_installed(key, dest_dir, verify_hash=verify_hash) for key in spec.companions)


def _file_installed(spec: ModelSpec, dest_dir: Optional[str] = None) -> bool:
    path = model_path(spec, dest_dir)
    return os.path.isfile(path) and _size(path) == spec.size


def verify(model: ModelRef, dest_dir: Optional[str] = None) -> bool:
    """Full sha256 check of the installed file (False when missing or different)."""
    spec = get_spec(model)
    path = model_path(spec, dest_dir)
    if not os.path.isfile(path) or _size(path) != spec.size:
        return False
    try:
        return _sha256_file(path) == spec.sha256
    except OSError:
        return False


# =========================================================================== status
@dataclass(frozen=True)
class ModelStatus:
    key: str
    kind: str
    title: str
    path: str
    size: int                     # expected size in bytes
    installed: bool
    bytes_on_disk: int            # installed file + partial download
    partial_bytes: int
    downloading: Optional[DownloadProgress] = None
    phone_default: bool = False

    @property
    def state(self) -> str:
        """'downloading', 'installed', 'partial' (resumable) or 'missing'."""
        if self.downloading is not None:
            return "downloading"
        if self.installed:
            return "installed"
        if self.partial_bytes:
            return "partial"
        return "missing"


_STATE_LOCK = threading.Lock()
_PATH_LOCKS: Dict[str, threading.Lock] = {}
_ACTIVE: Dict[str, DownloadProgress] = {}
# key -> the cancel events of every download() call for that model (a second call waits on the
# path lock while the first downloads; cancel(key) stops both)
_CANCELS: Dict[str, List[threading.Event]] = {}
_LOADED: Dict[str, Any] = {}


def _path_lock(path: str) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(path))
    with _STATE_LOCK:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = _PATH_LOCKS[key] = threading.Lock()
        return lock


def _set_active(key: str, progress: Optional[DownloadProgress]) -> None:
    with _STATE_LOCK:
        if progress is None:
            _ACTIVE.pop(key, None)
        else:
            _ACTIVE[key] = progress


def active_downloads() -> Dict[str, DownloadProgress]:
    """Downloads running in this process: key -> latest progress."""
    with _STATE_LOCK:
        return dict(_ACTIVE)


def status(model: ModelRef, dest_dir: Optional[str] = None) -> ModelStatus:
    spec = get_spec(model)
    path = model_path(spec, dest_dir)
    installed = is_installed(spec, dest_dir)
    partial = _size(path + PARTIAL_SUFFIX)
    with _STATE_LOCK:
        running = _ACTIVE.get(spec.key)
    return ModelStatus(
        key=spec.key,
        kind=spec.kind,
        title=spec.title,
        path=path,
        size=spec.size,
        installed=installed,
        bytes_on_disk=(_size(path) if os.path.isfile(path) else 0) + partial,
        partial_bytes=partial,
        downloading=running,
        phone_default=spec.phone_default,
    )


def statuses(kind: Optional[str] = None) -> List[ModelStatus]:
    return [status(spec) for spec in specs(kind)]


# =========================================================================== download
def _report(progress: Optional[Callable[[DownloadProgress], Any]], report: DownloadProgress) -> None:
    _set_active(report.key, report)
    if progress is None:
        return
    try:
        progress(report)
    except Exception:
        pass


def _fetch(spec: ModelSpec, partial: str, url: str, progress, cancel, timeout: float,
           chunk_size: int, throttle: float) -> None:
    """One HTTP attempt: resume ``partial`` with Range when it has bytes, else start over."""
    _vd.fetch(spec.filename, spec.key, spec.size, partial, url, lambda report: _report(progress, report),
              cancel, timeout, chunk_size, throttle)


def download(
    model: ModelRef,
    *,
    dest_dir: Optional[str] = None,
    progress: Optional[Callable[[DownloadProgress], Any]] = None,
    cancel: Any = None,
    url: Optional[str] = None,
    timeout: float = 60.0,
    retries: int = 3,
    chunk_size: int = 256 * 1024,
    throttle: float = 0.1,
    backoff: float = 1.0,
) -> str:
    """Download (or resume) a model and return its verified path.

    An installed file of the right size is returned without network access. Bytes go
    to ``<file>.partial``; an interrupted or cancelled download keeps it and the next
    call resumes with ``Range``. After the last byte the size and sha256 are checked
    and the file is renamed into place atomically. ``cancel`` is a threading.Event or
    a callable; ``progress`` receives DownloadProgress reports (throttled).

    Raises DownloadCancelled (partial kept), ChecksumMismatch (partial deleted),
    InsufficientSpace, or ModelDownloadError (network/HTTP after ``retries`` consecutive
    failed attempts; an attempt that received bytes before the connection dropped resets
    the count, so a slow, flaky phone connection still finishes a large model).
    """
    spec = get_spec(model)
    target = model_path(spec, dest_dir)
    partial = target + PARTIAL_SUFFIX
    source = url or spec.url()
    own_cancel = threading.Event()  # cancel(key) from another thread (e.g. a job's Stop)

    def stop_requested() -> bool:
        return own_cancel.is_set() or _cancelled(cancel)

    with _STATE_LOCK:
        _CANCELS.setdefault(spec.key, []).append(own_cancel)
    try:
        for key in spec.companions:  # small files the model needs (a dict): fetched first
            download(key, dest_dir=dest_dir, cancel=stop_requested, timeout=timeout, retries=retries,
                     chunk_size=chunk_size, backoff=backoff)
        with _path_lock(target):
            if _file_installed(spec, dest_dir):
                _report(progress, DownloadProgress(spec.key, spec.size, spec.size, 0.0, spec.size, "done"))
                return target
            return _download_locked(spec, target, partial, source, progress, stop_requested, timeout,
                                    retries, chunk_size, throttle, backoff)
    finally:
        with _STATE_LOCK:
            events = _CANCELS.get(spec.key)
            if events is not None and own_cancel in events:
                events.remove(own_cancel)
                if not events:
                    del _CANCELS[spec.key]
            _ACTIVE.pop(spec.key, None)


def _download_locked(spec: ModelSpec, target: str, partial: str, source: str, progress, cancel,
                     timeout: float, retries: int, chunk_size: int, throttle: float, backoff: float) -> str:
    """download() body; the caller holds the path lock."""
    return _vd.download_file(spec.filename, spec.key, spec.size, spec.sha256, target, source,
                             report=lambda report: _report(progress, report), cancel=cancel, timeout=timeout,
                             retries=retries, chunk_size=chunk_size, throttle=throttle, backoff=backoff)


def cancel(model: ModelRef) -> bool:
    """Cancel every download() call for ``model`` in this process, running or waiting for
    the running one (the partial file is kept). Returns False when none is running."""
    spec = get_spec(model)
    with _STATE_LOCK:
        events = list(_CANCELS.get(spec.key) or ())
    for event in events:
        event.set()
    return bool(events)


def ensure(models: Iterable[ModelRef], **kwargs: Any) -> List[str]:
    """download() every model that is not installed yet; returns their paths in order."""
    return [download(model, **kwargs) for model in models]


def legacy_progress(callback: Optional[Callable[..., Any]]) -> Optional[Callable[[DownloadProgress], None]]:
    """Adapt a ``callback(percent, downloaded_mb, total_mb, speed_mb)`` (local_inpainter /
    bubble_detector download signature) to download()'s progress reports."""
    if callback is None:
        return None
    mb = 1024 * 1024

    def adapter(report: DownloadProgress) -> None:
        callback(report.percent, report.downloaded / mb, report.total / mb, report.bytes_per_sec / mb)

    return adapter


# =========================================================================== delete / disk usage
def delete(model: ModelRef, dest_dir: Optional[str] = None, *, include_partial: bool = True) -> int:
    """Remove a downloaded model (and its partial download); returns the bytes freed.
    Refuses while the model is downloading in this process."""
    spec = get_spec(model)
    with _STATE_LOCK:
        if spec.key in _ACTIVE:
            raise ModelDownloadError(f"{spec.title} is downloading; cancel the download first")
    target = model_path(spec, dest_dir)
    freed = 0
    paths = [target] + ([target + PARTIAL_SUFFIX] if include_partial else [])
    with _path_lock(target):
        for path in paths:
            if os.path.isfile(path):
                size = _size(path)
                try:
                    os.remove(path)
                except OSError as exc:
                    raise ModelDownloadError(f"Could not delete {os.path.basename(path)}: {exc}") from exc
                freed += size
    for key in spec.companions:
        freed += delete(key, dest_dir, include_partial=include_partial)
    return freed


def _tree_size(path: str) -> int:
    total = 0
    if os.path.isfile(path):
        return _size(path)
    for root, _dirs, files in os.walk(path):
        for name in files:
            total += _size(os.path.join(root, name))
    return total


class DiskUsage(dict):
    """disk_usage() result: a dict that also converts to its ``total_bytes`` with int()."""

    def __int__(self) -> int:
        return int(self.get("total_bytes") or 0)


def disk_usage() -> "DiskUsage":
    """Storage used by the model caches.

    ``{"total_bytes": n, "models": {key: bytes}, "dirs": {ENV: {"path": p, "bytes": n}}}``
    (``int(disk_usage())`` is the total); ``dirs`` counts every file in each cache dir
    (conversions, config.json, partials), and ``total_bytes`` counts a directory shared by
    two variables once.
    """
    models = {spec.key: status(spec).bytes_on_disk for spec in _SPECS}
    dirs: Dict[str, Dict[str, Any]] = {}
    seen: Dict[str, int] = {}
    for env_name in CACHE_ENV_SUBDIRS:
        path = cache_dir(env_name)
        real = os.path.normcase(os.path.realpath(path))
        if real not in seen:
            seen[real] = _tree_size(path) if os.path.isdir(path) else 0
        dirs[env_name] = {"path": path, "bytes": seen[real]}
    # a cache dir nested in another (e.g. 'models' and 'models/x') is counted once
    roots = sorted(seen)
    total = 0
    for index, real in enumerate(roots):
        if any(real.startswith(other.rstrip(os.sep) + os.sep) for other in roots[:index]):
            continue
        total += seen[real]
    return DiskUsage(total_bytes=total, models=models, dirs=dirs)


# =========================================================================== load / unload (detectors)
def load(model: ModelRef, *, config_path: Optional[str] = None) -> bool:
    """Warm up a downloaded RT-DETR detector (the settings "Load" action).

    Opens its onnxruntime session through bubble_detector.BubbleDetector, whose
    class-level shared session the next run reuses (C++ backend on desktop, Python
    onnxruntime on mobile). Inpainting models are loaded by the run's inpainter pool,
    so they cannot be preloaded here. Raises ModelDownloadError when the model is not
    downloaded or fails to load.
    """
    spec = get_spec(model)
    if spec.kind != KIND_DETECTOR:
        raise ModelDownloadError(f"{spec.title} is loaded by the inpainter when a run starts")
    if not is_installed(spec):
        raise ModelDownloadError(f"{spec.title} is not downloaded")
    import bubble_detector  # heavy (numpy / cv2 / onnxruntime): only when asked

    detector = bubble_detector.BubbleDetector(config_path=config_path or os.environ.get("CONFIG_FILE") or "config.json")
    if not detector.load_rtdetr_onnx_model(model_id=spec.repo_id, onnx_filename=spec.filename):
        raise ModelDownloadError(f"{spec.title} could not be loaded")
    with _STATE_LOCK:
        _LOADED[spec.key] = detector
    return True


def unload(model: ModelRef) -> bool:
    """Release a detector loaded by load() (its shared session included). False when not loaded."""
    spec = get_spec(model)
    with _STATE_LOCK:
        detector = _LOADED.pop(spec.key, None)
    if detector is None:
        return False
    try:
        detector.unload(release_shared=True)
    except Exception:
        pass
    return True


def loaded() -> List[str]:
    """Keys of the detectors load() keeps warm."""
    with _STATE_LOCK:
        return list(_LOADED)
