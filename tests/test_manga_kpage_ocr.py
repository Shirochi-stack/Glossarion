"""The kpage novel OCR models as manga OCR providers: Qota-OCR ('qota-ocr'), PP-OCRv5 Korean
('ppocrv5-korean') and PaddleOCR-VL 1.8 ('paddleocr-vl').

* manga_models registers their files (pinned, sized, sha256) and lists them per provider; the
  llama.cpp build PaddleOCR-VL runs on is one file per machine, none on phones;
* ocr_manager reads a bubble crop with each: the line readers join RapidOCR lines in reading order,
  PaddleOCR-VL sends the crop to its llama.cpp server (fakes here: no model runs, no download);
* the run, the editor and the PySide6 tab route the three like the other crop recognizers.
"""

from __future__ import annotations

import io
import json
import os
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import manga_models  # noqa: E402
import ocr_manager  # noqa: E402
import paddleocr_vl  # noqa: E402

PROVIDERS = ("qota-ocr", "ppocrv5-korean", "paddleocr-vl")
LABELS = {
    "qota-ocr": "Qota-OCR (Korean + CJK, about 27 MB)",
    "ppocrv5-korean": "PP-OCRv5 Korean (about 13 MB)",
    "paddleocr-vl": "PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)",
}


def _src(name: str) -> str:
    return (SRC / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------- registry
def test_providers_and_labels_match_the_kpage_dropdown():
    assert dict(manga_models.LOCAL_MODEL_OCR_PROVIDERS) == LABELS
    assert set(PROVIDERS) <= set(manga_models.CROP_OCR_PROVIDERS)
    assert manga_models.LINE_OCR_PROVIDERS == {"qota-ocr": "qota", "ppocrv5-korean": "korean"}


def test_line_readers_use_the_manga_detector_and_their_recognizer():
    assert [s.key for s in manga_models.specs_for_ocr_provider("qota-ocr")] == ["ppocr_manga_det", "qota_ocr_rec"]
    assert [s.key for s in manga_models.specs_for_ocr_provider("ppocrv5-korean")] == [
        "ppocr_manga_det", "ppocr_korean_rec"]  # the RapidOCR Korean reader, not a second copy
    qota = manga_models.get_spec("qota_ocr_rec")
    assert (qota.repo_id, qota.revision, qota.filename, qota.size) == (
        "atonlee/Qota-OCR", "b3e644a61b307b55d82839016576cbee03670d58", "onnx/model.onnx", 26743431)
    assert qota.sha256 == "27ccd15d20a753652273a49e36b75530477687738dd503edce5f4e2b819a4d36"
    assert qota.companions == ("qota_ocr_characters",)
    assert manga_models.get_spec("qota_ocr_characters").filename == "preprocessor_config.json"
    assert qota.url() == ("https://huggingface.co/atonlee/Qota-OCR/resolve/"
                          "b3e644a61b307b55d82839016576cbee03670d58/onnx/model.onnx")


def test_manga_detector_is_pinned_to_a_revision_that_exists():
    det = manga_models.get_spec("ppocr_manga_det")
    assert (det.revision, det.filename, det.size) == (
        "d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a", "det/manga_det.onnx", 1816958)
    assert det.sha256 == "97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172"


def test_manga_reader_is_pinned_to_a_revision_that_exists():
    rec, chars = manga_models.get_spec("ppocr_manga_rec"), manga_models.get_spec("ppocr_manga_dict")
    revision = "de0e793da4e213f4b13c738204fe2a832f16d57c"
    assert (rec.revision, rec.filename, rec.size) == (revision, "rec/manga_rec_v0.2.onnx", 21167540)
    assert rec.sha256 == "de12c84c63e62c80339e882e675983d886670dcb6f0147e1ed041afd6fa81888"
    assert (chars.revision, chars.filename, chars.size) == (revision, "ppocrv6_dict.txt", 74947)
    assert chars.sha256 == "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d"


@pytest.mark.parametrize("system,machine,expected", [
    ("Windows", "AMD64", "llama_cpp_windows_x64"),
    ("Darwin", "arm64", "llama_cpp_darwin_arm64"),
    ("Linux", "x86_64", "llama_cpp_linux_x64"),
    ("Linux", "aarch64", "llama_cpp_linux_arm64"),
    ("Darwin", "x86_64", None),  # Intel Mac: llama.cpp has no CPU build
])
def test_paddleocr_vl_gets_the_llama_cpp_build_of_this_machine(monkeypatch, system, machine, expected):
    import platform
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(manga_models.mobile_runtime, "is_mobile", lambda: False)
    keys = [s.key for s in manga_models.specs_for_ocr_provider("paddleocr-vl")]
    assert keys[:2] == ["paddleocr_vl_model", "paddleocr_vl_mmproj"]
    assert keys[2:] == ([expected] if expected else [])
    assert [s.key for s in manga_models.specs("ocr") if s.key.startswith("llama_cpp")] == keys[2:]
    if expected:
        spec = manga_models.get_spec(expected)
        assert spec.url().startswith("https://github.com/ggml-org/llama.cpp/releases/download/b13526/llama-b13526-bin-")
        assert paddleocr_vl.llama_spec() is spec and paddleocr_vl.available() is None
    else:
        assert paddleocr_vl.llama_spec() is None and "Intel Macs" in paddleocr_vl.available()


def test_the_flet_app_reads_in_process_without_a_llama_cpp_download(monkeypatch):
    monkeypatch.setattr(manga_models.mobile_runtime, "is_mobile", lambda: True)
    monkeypatch.setattr(manga_models.mobile_runtime, "subprocesses_available", lambda: False)
    assert manga_models.current_machine().startswith("Mobile-")
    assert [s.key for s in manga_models.specs_for_ocr_provider("paddleocr-vl")] == [
        "paddleocr_vl_model", "paddleocr_vl_mmproj"]
    monkeypatch.setattr(paddleocr_vl, "_inprocess", lambda: None)  # the desktop app: no engine module
    assert paddleocr_vl.available() == paddleocr_vl.NO_ENGINE
    made = []

    class Reader:
        def __init__(self, model, mmproj, log=None, stop=None):
            made.append((model, mmproj))

        def alive(self):
            return True

    engine = types.SimpleNamespace(status=lambda: None, Reader=Reader)
    monkeypatch.setattr(paddleocr_vl, "_inprocess", lambda: engine)
    monkeypatch.setattr(paddleocr_vl, "_shared", None)
    assert paddleocr_vl.available() is None
    reader = paddleocr_vl.shared({"paddleocr_vl_model": "m.gguf", "paddleocr_vl_mmproj": "p.gguf"})
    assert isinstance(reader, Reader) and made == [("m.gguf", "p.gguf")]
    monkeypatch.setattr(paddleocr_vl, "_shared", None)
    engine.status = lambda: "no libmtmd"
    assert paddleocr_vl.available() == "no libmtmd"
    with pytest.raises(paddleocr_vl.Unavailable):
        paddleocr_vl.shared({"paddleocr_vl_model": "m", "paddleocr_vl_mmproj": "p"})


def test_a_run_with_a_provider_downloads_its_files():
    config = {"manga_ocr_provider": "qota-ocr", "manga_skip_inpainting": True,
              "manga_settings": {"ocr": {"bubble_detection_enabled": False}}}
    assert [s.key for s in manga_models.required_models(config)] == ["ppocr_manga_det", "qota_ocr_rec"]


# ---------------------------------------------------------------------------------- line readers
def test_qota_characters_come_from_the_preprocessor_config(tmp_path):
    path = tmp_path / "preprocessor_config.json"
    path.write_text(json.dumps({"character_list": ["blank", "가", "あ", "A", " "]}), encoding="utf-8")
    assert ocr_manager._rapidocr_characters(str(path)) == ["가", "あ", "A"]


def _line(x0, y0, x1, y1, text, score=0.9):
    return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, score]


def test_horizontal_lines_join_top_to_bottom_with_spaces_between_korean_words():
    text, score = ocr_manager.join_crop_lines([
        _line(0, 40, 90, 60, "걱정하지 마!", 0.8), _line(0, 0, 100, 20, "그건 내가 할게.", 1.0),
        _line(0, 80, 50, 95, "noise", 0.3)])  # below the score floor
    assert text == "그건 내가 할게. 걱정하지 마!" and score == pytest.approx(0.9)


def test_a_line_split_into_boxes_a_few_pixels_apart_reads_left_to_right():
    # Qota-OCR on a tight crop of "조용한 오후의 도서관": "용" came back 4 px lower than the rest
    text, _ = ocr_manager.join_crop_lines([
        [[[60, 8], [290, 6], [290, 32], [60, 34]], "한 오후의 도서관", 0.97],
        [[[38, 13], [69, 10], [70, 28], [39, 32]], "용", 0.99]])
    assert text == "용 한 오후의 도서관"
    two_rows, _ = ocr_manager.join_crop_lines([_line(50, 0, 90, 20, "B"), _line(0, 30, 40, 50, "C"), _line(0, 2, 40, 22, "A")])
    assert two_rows == "A B C"


def test_vertical_lines_join_right_to_left_without_spaces():
    text, _ = ocr_manager.join_crop_lines([_line(10, 0, 30, 100, "まかせて"), _line(50, 0, 70, 120, "大丈夫だよ")])
    assert text == "大丈夫だよまかせて"


def test_spaces_only_where_a_side_is_latin_digit_or_hangul():
    join = ocr_manager._joins_with_space
    assert join("OK", "では") and join("では", "3") and join("한", "글") and not join("大丈夫", "だよ")
    assert ocr_manager.join_crop_lines([]) == ("", 0.0)


class _FakeEngine:
    def __init__(self, lines):
        self.lines = lines
        self.seen = None

    def __call__(self, image):
        self.seen = image
        return self.lines, None


@pytest.mark.parametrize("provider,model_set", [("qota-ocr", "qota"), ("ppocrv5-korean", "korean")])
def test_line_provider_reads_a_crop_into_one_result(monkeypatch, provider, model_set):
    manager = ocr_manager.OCRManager()
    reader = manager.get_provider(provider)
    assert isinstance(reader, ocr_manager.LineOCRProvider) and reader._model_sets({}) == [model_set]
    engine = _FakeEngine([_line(0, 30, 80, 50, "마!"), _line(0, 0, 80, 20, "걱정하지")])
    built = []
    monkeypatch.setattr(reader, "_engine", lambda name: built.append(name) or engine)
    monkeypatch.setattr(ocr_manager, "_rapidocr_scores", lambda engine, lines: None)
    reader.is_loaded, reader.model = True, engine
    crop = np.full((60, 90), 255, dtype=np.uint8)  # grey crops become BGR for the PP-OCR models
    results = manager.detect_text(crop, provider)
    # grey becomes BGR, and a 9 px margin (15% of the short side, at least 8) goes round the crop
    assert built == [model_set] and engine.seen.shape == (78, 108, 3)
    assert [(r.text, r.bbox, r.confidence) for r in results] == [("걱정하지 마!", (0, 0, 90, 60), 0.9)]
    assert results[0].confidence_scored is True


def test_line_provider_downloads_its_files_before_loading(monkeypatch):
    reader = ocr_manager.OCRManager().get_provider("qota-ocr")
    downloaded = []
    monkeypatch.setattr(manga_models, "is_installed", lambda spec, *a, **k: False)
    monkeypatch.setattr(manga_models, "download", lambda spec, **kw: downloaded.append(spec.key) or "/m/x")
    monkeypatch.setattr(ocr_manager.RapidOCRProvider, "load_model", lambda self, **kw: True)
    reader.is_installed = True
    assert reader.load_model() and downloaded == ["ppocr_manga_det", "qota_ocr_rec"]
    assert not reader.models_downloaded()


# ---------------------------------------------------------------------------------- PaddleOCR-VL
def test_vl_request_and_reply():
    body = paddleocr_vl.request_body(b"\x89PNG")
    content = body["messages"][0]["content"]
    assert content[0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="
    assert content[1] == {"type": "text", "text": "OCR:"}
    assert (body["temperature"], body["max_tokens"]) == (0, 512)
    assert paddleocr_vl.reply_text({"choices": [{"message": {"content": " 大丈夫だよ\n まかせて "}}]}) == \
        "大丈夫だよ まかせて"
    assert paddleocr_vl.reply_text({}) == ""
    assert paddleocr_vl.server_command("srv", "m.gguf", "p.gguf", 8080) == [
        "srv", "--model", "m.gguf", "--mmproj", "p.gguf", "--host", "127.0.0.1", "--port", "8080",
        "--ctx-size", "4096", "--parallel", "1", "--temp", "0"]


def test_llama_server_is_unpacked_once_from_the_archive(tmp_path):
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    archive = tmp_path / "llama-b13526-bin-win-cpu-x64.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(f"build/bin/{exe}", b"binary")
    found = paddleocr_vl.server_path(str(archive))
    assert Path(found) == tmp_path / "llama.cpp-b13526" / "build" / "bin" / exe
    archive.unlink()  # already unpacked: the archive is not read again
    assert paddleocr_vl.server_path(str(archive)) == found


def test_vl_provider_reads_a_crop_with_the_server(monkeypatch):
    import cv2

    manager = ocr_manager.OCRManager()
    reader = manager.get_provider("paddleocr-vl")
    sent = []

    class FakeServer:
        def alive(self):
            return True

        def read_png(self, png):
            sent.append(png)
            return "그건 내가 할게."

    monkeypatch.setattr(paddleocr_vl, "available", lambda: None)
    monkeypatch.setattr(reader, "_download_models", lambda kwargs: {"paddleocr_vl_model": "m"})
    monkeypatch.setattr(paddleocr_vl, "shared", lambda paths, log=None, stop=None: FakeServer())
    crop = np.zeros((40, 70, 3), dtype=np.uint8)
    results = manager.detect_text(crop, "paddleocr-vl")
    assert [(r.text, r.bbox, r.confidence) for r in results] == [("그건 내가 할게.", (0, 0, 70, 40), 1.0)]
    assert cv2.imdecode(np.frombuffer(sent[0], np.uint8), cv2.IMREAD_COLOR).shape == (40, 70, 3)


def test_vl_provider_says_why_it_cannot_run(monkeypatch):
    reader = ocr_manager.OCRManager().get_provider("paddleocr-vl")
    monkeypatch.setattr(paddleocr_vl, "available", lambda: paddleocr_vl.NO_BUILD)
    assert not reader.check_installation() and reader.last_error == paddleocr_vl.NO_BUILD
    assert not reader.load_model()


def test_shutdown_stops_the_vl_server(monkeypatch):
    stopped = []
    monkeypatch.setattr(paddleocr_vl, "release", lambda: stopped.append(True))
    ocr_manager.OCRManager().shutdown()
    assert stopped == [True]


def test_server_refuses_to_start_without_subprocesses(monkeypatch):
    monkeypatch.setattr(paddleocr_vl.mobile_runtime, "subprocesses_available", lambda: False)
    with pytest.raises(paddleocr_vl.Unavailable):
        paddleocr_vl.Server("srv", "m", "p")


# ---------------------------------------------------------------------------------- wiring
def test_run_editor_and_tab_route_the_providers_as_crop_recognizers():
    crop_tuple = "('manga-ocr', 'hayai-ocr', 'qota-ocr', 'ppocrv5-korean', 'paddleocr-vl')"
    assert f"if self.ocr_provider in {crop_tuple}:" in _src("manga_translator.py")
    assert f"elif provider in {crop_tuple}:" in _src("manga_editor_core.py")
    tab = _src("manga_integration.py")
    for value, label in LABELS.items():
        assert f"('{value}', '{label}')," in tab
    assert "setItemData(index, description, Qt.ToolTipRole)" in tab
    assert "elif provider in ('hayai-ocr', 'qota-ocr', 'ppocrv5-korean', 'paddleocr-vl'):" in tab


def test_the_providers_are_allowed_on_mobile():
    import settings_schema

    for value in PROVIDERS:  # PaddleOCR-VL runs on the app's own llama.cpp engine there
        assert settings_schema.is_value_available("manga_ocr_provider", value, "mobile")[0]
