"""Halgakos webtoon test panels (tests/fixtures/ocr_panels) read by the kpage OCR providers.

The panels are Codex gpt-6.3-astra art without text, lettered by code (webtoon-production
letter.py), so ``expected.json`` holds the exact text of every region. The fixture checks always run.

The real reads run the manga translator's own OCR step, ``MangaTranslator.detect_text_regions``
(RT-DETR bubble detection, then the provider on each crop), the step PySide6's Manga tab and the
Flet app's manga job (``manga_runner.HeadlessMangaRunner``) both use. They are opt-in because the
models are large: set ``GLOSSARION_TEST_OCR_PANELS_CACHE`` to an ``ONNX_CACHE_DIR`` that already
holds the provider's files (the RT-DETR detector downloads from Hugging Face if missing). Flet mode
runs with the app's environment (``GLOSSARION_MOBILE`` and ``GLOSSARION_NO_PROCESSES``), where
PaddleOCR-VL reads in-process through the app's llama.cpp engine (``llama_cpp`` must be importable).
"""
import importlib.util
import json
import os
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _path in (SRC, ROOT / "tests", SRC / "mobile" / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

PANELS = ROOT / "tests" / "fixtures" / "ocr_panels"
EXPECTED = json.loads((PANELS / "expected.json").read_text(encoding="utf-8"))
CACHE_ENV = "GLOSSARION_TEST_OCR_PANELS_CACHE"
LOGS = []

#: Languages each provider is expected to read exactly (bubbles and narration boxes).
READS = {"qota-ocr": {"ko", "ja"}, "ppocrv5-korean": {"ko"}, "paddleocr-vl": {"ko", "ja"}}


def _norm(text):
    return "".join(unicodedata.normalize("NFKC", text or "").split())


# ------------------------------------------------------------------------------- fixture checks
def test_every_panel_and_region_in_expected_json_is_there():
    from PIL import Image

    files = sorted(p.name for p in PANELS.glob("*.webp"))
    assert files == sorted(panel["file"] for panel in EXPECTED["panels"]) and len(files) == 4
    langs = set()
    for panel in EXPECTED["panels"]:
        with Image.open(PANELS / panel["file"]) as image:
            assert list(image.size) == panel["size"]
        width, height = panel["size"]
        for region in panel["regions"]:
            x, y, w, h = region["text_box"]
            assert region["text"].strip() and 0 <= x and 0 <= y and x + w <= width and y + h <= height
            if region["bubble_box"]:  # sound effects have none
                bx, by, bw, bh = region["bubble_box"]
                assert bx <= x and by <= y and x + w <= bx + bw and y + h <= by + bh
            else:
                assert region["kind"] == "sfx"
            assert _norm(region["text"]) == _norm("".join(region["lines"]))
            langs.add(region["lang"])
    assert langs == {"ko", "ja", "en"}


# ---------------------------------------------------------------------------------- real reads
def _skip_reason(monkeypatch, provider, mode):
    cache = os.environ.get(CACHE_ENV, "")
    if not cache or not os.path.isdir(cache):
        return f"{CACHE_ENV} is not set to a model cache folder"
    for module in ("onnxruntime", "cv2"):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed"
    monkeypatch.setenv("ONNX_CACHE_DIR", cache)
    import manga_models

    missing = [spec.key for spec in manga_models.specs_for_ocr_provider(provider) if not manga_models.is_installed(spec)]
    if missing:
        return f"{provider} files are not in {cache}: {', '.join(missing)}"
    if provider == "paddleocr-vl" and mode == "flet":
        if importlib.util.find_spec("llama_cpp") is None:
            return "llama_cpp (the Flet app's llama.cpp engine) is not importable"
    return None


def _read_panels(tmp_path, monkeypatch, provider, mode):
    import manga_translator
    from _headless_env import headless_owner

    outer = dict(os.environ)
    config = {"manga_skip_inpainting": True,
              "manga_settings": {"ocr": {"bubble_detection_enabled": True, "detector_type": "rtdetr_onnx",
                                         "rtdetr_model_url": "ogkalu/comic-text-and-bubble-detector"}}}
    found = {}
    with headless_owner(tmp_path / "owner", monkeypatch, config) as owner:
        for name in ("ONNX_CACHE_DIR", "HF_HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA"):
            if outer.get(name):
                os.environ[name] = outer[name]  # reuse the downloaded models (restored on exit)
        os.environ["GLOSSARION_HTTP_LOG"] = "0"
        if mode == "flet":
            os.environ["GLOSSARION_MOBILE"] = "1"
            os.environ["GLOSSARION_NO_PROCESSES"] = "1"
        translator = manga_translator.MangaTranslator({"provider": provider}, None, owner,
                                                      log_callback=lambda m, *_a, **_k: LOGS.append(str(m)), skip_inpainter_init=True)
        try:
            for panel in EXPECTED["panels"]:
                try:
                    found[panel["file"]] = [(tuple(int(v) for v in r.bounding_box), r.text)
                                            for r in translator.detect_text_regions(str(PANELS / panel["file"]))]
                finally:
                    translator._return_bubble_detector_to_pool()  # as manga_runner does after every image
        finally:
            translator.ocr_manager.shutdown()
    return found


def _match(region, regions):
    x, y, w, h = region["text_box"]
    cx, cy = x + w / 2, y + h / 2
    for (bx, by, bw, bh), text in regions:
        if bx <= cx <= bx + bw and by <= cy <= by + bh:
            return text
    return None


@pytest.mark.parametrize("mode", ["desktop", "flet"])
@pytest.mark.parametrize("provider", sorted(READS))
def test_provider_reads_the_halgakos_panels(tmp_path, monkeypatch, provider, mode):
    reason = _skip_reason(monkeypatch, provider, mode)
    if reason:
        pytest.skip(reason)
    LOGS.clear()
    found = _read_panels(tmp_path, monkeypatch, provider, mode)
    rows, wrong = [], []
    for panel in EXPECTED["panels"]:
        for region in panel["regions"]:
            text = _match(region, found[panel["file"]])
            ok = text is not None and _norm(text) == _norm(region["text"])
            rows.append(f"{'OK ' if ok else '-- '}{region['id']:5} {region['lang']} {region['kind']:13} "
                        f"expected {region['text']!r} found {text!r}")
            if region["lang"] in READS[provider] and region["kind"] != "sfx" and not ok:
                wrong.append(region["id"])
    print(f"\n{provider} ({mode}):\n" + "\n".join(rows))
    assert not wrong, f"{provider} misread {wrong}:\n" + "\n".join(rows + ["runner log:"] + LOGS[-25:])
