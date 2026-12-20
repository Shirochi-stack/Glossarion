"""Host tests: the kpage novel OCR models in Tools › Manga (Qota-OCR, PP-OCRv5 Korean, PaddleOCR-VL).

* the provider rows carry the kpage labels; the two line readers (RapidOCR's engine, ONNX) are
  listed on phones with their combined model status; PaddleOCR-VL is listed where it can run (the
  app's own llama.cpp engine with vision; a llama-server on desktop) and says why when it cannot;
* a run with a line reader downloads the manga detector and the reader first;
* the Settings tab shows the provider's download rows.

Run from src/mobile with the mobile venv:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_kpage_ocr_mobile.py
"""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import test_manga_ui as mu  # noqa: E402  (its path setup, helpers and the autouse ``iso`` fixture)
from test_manga_ui import iso  # noqa: E402,F401

from glossarion_mobile.services import manga as svc  # noqa: E402

LABELS = {
    "qota-ocr": "Qota-OCR (Korean + CJK, about 27 MB)",
    "ppocrv5-korean": "PP-OCRv5 Korean (about 13 MB)",
    "paddleocr-vl": "PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)",
}
QOTA = ["ppocr_manga_det", "qota_ocr_rec"]
needs_models = pytest.mark.skipif(not mu._has("manga_models"), reason="manga_models not importable")


def _entry(key, status, size, progress=None):
    return svc.ModelEntry(key, key, kind="ocr", size=size, status=status, progress=progress)


def test_providers_are_listed_with_the_kpage_labels():
    listed = dict(svc.OCR_PROVIDERS)
    assert {value: listed[value] for value in LABELS} == LABELS
    values = [value for value, _label in svc.OCR_PROVIDERS]
    assert values.index("hayai-ocr") + 1 == values.index("qota-ocr")


@needs_models
def test_line_readers_are_listed_on_phones_with_their_model_status(monkeypatch):
    monkeypatch.setattr(svc, "rapidocr_reason", lambda: None)
    assert svc.ocr_model_ids("qota-ocr") == QOTA
    assert svc.ocr_model_ids("ppocrv5-korean") == ["ppocr_manga_det", "ppocr_korean_rec"]
    states = {"ppocr_manga_det": _entry("ppocr_manga_det", "ready", 2),
              "qota_ocr_rec": _entry("qota_ocr_rec", "missing", 27)}
    rows = {r.value: r for r in svc.ocr_provider_rows({}, mobile=True, model_status=states.get)}
    assert (rows["qota-ocr"].status, rows["qota-ocr"].label) == ("not_downloaded", LABELS["qota-ocr"])
    assert "Korean" in rows["qota-ocr"].detail and not rows["qota-ocr"].disabled
    assert svc.value_reason(svc.K_PROVIDER, "paddleocr-vl", mobile=True) is None
    states["qota_ocr_rec"] = _entry("qota_ocr_rec", "ready", 27)
    assert {r.value: r for r in svc.ocr_provider_rows({}, mobile=True, model_status=states.get)}[
        "qota-ocr"].status == "ready"
    monkeypatch.setattr(svc, "rapidocr_reason", lambda: "no rapidocr")
    assert not {"qota-ocr", "ppocrv5-korean"} & {r.value for r in svc.ocr_provider_rows({}, mobile=True)}


@needs_models
def test_paddleocr_vl_is_listed_where_the_on_device_engine_has_vision(monkeypatch):
    import paddleocr_vl

    monkeypatch.setattr(paddleocr_vl, "available", lambda: "no libmtmd")
    assert "paddleocr-vl" not in {r.value for r in svc.ocr_provider_rows({}, mobile=True)}
    monkeypatch.setattr(paddleocr_vl, "available", lambda: None)
    assert "paddleocr-vl" in {r.value for r in svc.ocr_provider_rows({}, mobile=True)}
    row = {r.value: r for r in svc.ocr_provider_rows({}, mobile=False)}["paddleocr-vl"]
    assert row.label == LABELS["paddleocr-vl"] and not row.disabled and "llama.cpp" in row.detail
    monkeypatch.setattr(paddleocr_vl, "available", lambda: paddleocr_vl.NO_BUILD)
    row = {r.value: r for r in svc.ocr_provider_rows({}, mobile=False)}["paddleocr-vl"]
    assert row.disabled and row.reason == paddleocr_vl.NO_BUILD


@needs_models
def test_a_run_with_qota_downloads_the_detector_and_reader_first(monkeypatch):
    import manga_models

    monkeypatch.setenv("GLOSSARION_MOBILE", "1")
    downloaded = []

    def fake_download(spec, progress=None, cancel=None):
        downloaded.append(spec.key)
        progress(types.SimpleNamespace(percent=100))
        return f"/m/{spec.filename}"

    monkeypatch.setattr(manga_models, "download", fake_download)
    svc.ensure_run_models({"manga_ocr_provider": "qota-ocr"}, kinds=("ocr",))
    assert downloaded == QOTA


class _KpageFakeModels(mu.FakeModels):
    """The registry fake of test_manga_ui plus the Qota-OCR files."""

    def __init__(self):
        super().__init__()
        self.specs_list = self.specs_list + [
            types.SimpleNamespace(key=key, kind="ocr", title=key, size=1024 * 1024, selector="qota-ocr")
            for key in QOTA]

    def specs_for_ocr_provider(self, provider):
        return [s for s in self.specs_list if s.kind == "ocr" and s.selector == provider]


@mu.needs_flet
@pytest.mark.skipif(not mu._has("settings_schema"), reason="settings_schema not importable")
def test_settings_tab_shows_the_download_rows_of_qota(tmp_path, monkeypatch):
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.settings.context import SettingsContext
    from glossarion_mobile.ui.tools.manga.screen import MangaScreen

    monkeypatch.setenv("GLOSSARION_MOBILE", "1")
    monkeypatch.setitem(sys.modules, "manga_models", _KpageFakeModels())
    monkeypatch.setattr(svc, "rapidocr_reason", lambda: None)
    store, schema = mu._settings_store(tmp_path)

    async def scenario():
        _conn, session = mu._tb()._fake_session("android")
        page = session.page
        settings = SettingsContext(page=page, store=store, schema=schema)
        ctx = mu._ctx(page, store, settings=settings, output_root=str(tmp_path / "Output"))
        screen = MangaScreen(parse_route("/tools/manga?tab=settings"), ctx, session=mu._session(tmp_path, {}))
        mu._mount(page, screen.get_body())
        tab = screen.settings_tab
        tab.did_show()
        assert "qota-ocr" in tab.provider_tiles
        assert tab.select_provider("qota-ocr")
        assert store.get("manga_ocr_provider") == "qota-ocr"
        assert {slot: row.model_id for slot, row in tab.model_rows.items() if slot.startswith("ocr-")} == {
            f"ocr-{key}": key for key in QOTA}
        screen.dispose()

    asyncio.run(scenario())


@pytest.mark.skipif(not mu._has("paddleocr_vl"), reason="paddleocr_vl not importable")
def test_in_process_reader_sends_the_crop_and_prompt_to_the_engine(monkeypatch):
    from glossarion_mobile.services.local_llm import engine, ocr_reader

    fake = engine.FakeEngine(reply=lambda messages: "  大丈夫だよ\n まかせて ")
    monkeypatch.setattr(engine, "LlamaEngine", lambda: fake)
    reader = ocr_reader.Reader("m.gguf", "p.gguf")
    assert reader.alive() and (fake.path, fake.mmproj) == ("m.gguf", "p.gguf")
    assert reader.read_png(b"\x89PNG") == "大丈夫だよ まかせて"
    call = fake.calls[-1]
    assert call["params"] == {"temperature": 0, "max_tokens": 512}
    parts = call["messages"][0]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and parts[1]["text"] == "OCR:"
    reader.close()
    assert not reader.alive()
    monkeypatch.setattr(engine, "engine_status", lambda: (False, "no llama_cpp"))
    assert ocr_reader.status() == "no llama_cpp"
    monkeypatch.setattr(engine, "engine_status", lambda: (True, None))
    monkeypatch.setattr(engine, "vision_status", lambda: (True, None))
    assert ocr_reader.status() is None
