"""subtitle_ocr: the cases shared with Rust (fixtures/subtitle_ocr_cases.json), the pictures, the Vision OCR Keys pool,
and with GLOSSARION_OCR_E2E=1 the real models."""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import key_pool_service as kps  # noqa: E402
import manga_models as mm  # noqa: E402
import model_options  # noqa: E402
import subtitle_ocr as so  # noqa: E402
import video_media as vm  # noqa: E402

CASES = json.loads((ROOT / "tests/fixtures/subtitle_ocr_cases.json").read_text("utf-8"))
REAL_MODELS = os.environ.get("GLOSSARION_OCR_E2E") == "1"   # read at import: other test files clear the variables


def attempt(call, *args):
    try:
        return call(*args)
    except so.OcrError as exc:
        return {"error": str(exc)}


def plain(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


# ---- the shared cases ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, call", [
    ("track_languages", so.track_language), ("language_of", so.language_of), ("vision_entries", so.vision_entries),
    ("clean", so.clean_text), ("pinyin", so.is_pinyin_line), ("romanization", so.is_romanization_line),
    ("bands", so.text_bands), ("scripts", so.script_language), ("custom_ids", so.custom_choice),
    ("custom_files", so.pick_custom_files), ("refusal", so.vision_refusal),
    ("answers", lambda content, reason: so.answer((content, reason))),
    ("sample", lambda count: so.sample([str(n) for n in range(count)]))])
def test_shared_cases(name, call):
    for *inputs, wanted in CASES[name]:
        assert plain(attempt(call, *inputs)) == wanted, inputs


def test_texts_prompts_and_choices():
    assert CASES["prompts"] == {"system": so.DEFAULT_SYSTEM_PROMPT, "user": so.DEFAULT_USER_PROMPT}
    assert {name: getattr(so, name) for name in CASES["texts"]} == CASES["texts"]
    assert plain(so.LANGUAGES) == CASES["languages"] and so.AUTO_MODELS == CASES["auto_models"]
    for case in CASES["choices"]:
        assert plain(so.model_choices(case["config"])) == case["rows"]


def test_the_models():
    def file(spec):
        return [spec.repo_id, spec.revision, spec.filename, spec.sha256, spec.size]

    assert dict(so.local_models()) == {row["value"]: row["title"] for row in CASES["models"]}
    for row in CASES["models"]:
        spec = mm.subtitle_ocr_spec(row["value"])
        assert file(spec) == row["model"] and file(mm.get_spec(spec.companions[0])) == row["characters"]
    assert file(mm.get_spec(mm.SUBTITLE_OCR_DETECTOR)) == CASES["detector"]
    assert set(so.AUTO_MODELS.values()) <= set(dict(so.local_models()))
    assert mm.subtitle_ocr_spec("detector") is mm.subtitle_ocr_spec("nope") is None


@pytest.mark.parametrize("case", CASES["settings"], ids=range(len(CASES["settings"])))
def test_settings(case):
    settings = so.load(case["config"])
    assert {key: getattr(settings, key) for key in case["settings"]} == case["settings"]
    assert (settings.system_prompt == so.DEFAULT_SYSTEM_PROMPT) == case["system_is_default"]
    assert (settings.user_prompt, settings.uses_keys, settings.key_model) == (case["user"], case["uses_keys"], case["key_model"])
    assert settings.fingerprint("ja") == case["fingerprint"]
    if case["messages"] is not None:
        assert so.messages(settings.system_prompt, settings.user_prompt) == case["messages"]


def test_vision_models_only():
    assert [model for model in CASES["vision"] if so.vision_refusal(model)] == []
    assert [model for model in CASES["not_vision"] if not so.vision_refusal(model)] == []
    for model in (f"ollamapull/{tag}" for tag in model_options.LOCAL_VISION_MODEL_TAGS):
        assert so.vision_refusal(model) == "" and model in model_options.get_model_options()


def test_line_boxes_and_the_language_of_the_pictures():
    for case in CASES["line_boxes"]:
        lines = so.line_boxes(so.Box(*row) for row in case["boxes"])
        assert [[b.left, b.top, b.right, b.bottom] for b in lines] == case["lines"]
    for case in CASES["detect"]:
        assert so.detect_language(lambda model: [tuple(row) for row in case["reads"].get(model, [])]) == case["language"]


def test_the_schema_has_the_texts_of_the_settings():
    import settings_schema
    specs = {key: settings_schema.spec(f"video_ocr_{key}") for key in (
        "model", "language", "use_detector", "flatten_to_white", "skip_pinyin_lines", "skip_romanization_lines",
        "system_prompt", "user_prompt", "workers", "api_delay")}
    assert {spec.section for spec in specs.values()} == {"other.subtitles"}
    texts = {"model": (so.MODEL_LABEL, so.MODEL_TIP), "language": (so.LANGUAGE_LABEL, so.LANGUAGE_TIP),
             "use_detector": (so.DETECTOR_LABEL, so.DETECTOR_TIP), "flatten_to_white": (so.FLATTEN_LABEL, so.FLATTEN_TIP),
             "skip_pinyin_lines": (so.PINYIN_LABEL, so.READINGS_TIP),
             "skip_romanization_lines": (so.ROMANIZATION_LABEL, so.READINGS_TIP),
             "system_prompt": (so.SYSTEM_PROMPT_LABEL, so.PROMPTS_TIP), "user_prompt": (so.USER_PROMPT_LABEL, so.PROMPTS_TIP),
             "workers": (so.WORKERS_LABEL, so.WORKERS_TIP), "api_delay": (so.DELAY_LABEL, "")}
    assert {key: (spec.label, spec.tooltip) for key, spec in specs.items()} == {
        key: (label.rstrip(":"), tip) for key, (label, tip) in texts.items()}
    assert specs["language"].choices == so.LANGUAGES
    assert so.load({key: settings_schema.effective_default(key) for key in (f"video_ocr_{name}" for name in specs)}) \
        == so.OcrSettings()
    assert settings_schema.section_of(so.KEYS).id == settings_schema.section_of(so.TOGGLE).id == "keys.pools"


# ---- the picture --------------------------------------------------------------------------------------------------

def test_the_picture_becomes_dark_text_on_white(tmp_path):
    from PIL import Image
    white, black = (235, 235, 235, 255), (16, 16, 16, 255)

    def save(name, letter, outline):
        image = Image.new("RGBA", (60, 30), (0, 0, 0, 0))
        if outline:
            image.paste(outline, (8, 8, 52, 22))
        image.paste(letter, (10, 10, 50, 20))
        image.save(tmp_path / name)
        return str(tmp_path / name)

    def look(path, flatten=True):
        picture = so.load_picture(path, flatten).convert("L")
        middle = so._MARGIN + 30, so._MARGIN + 15
        return picture.getpixel((2, 2)), picture.getpixel((so._MARGIN + 9, so._MARGIN + 9)), picture.getpixel(middle)

    for name, letter, outline in (("light.png", white, black), ("dark.png", black, white), ("plain.png", white, None),
                                  ("yellow.png", (230, 220, 40, 255), black)):
        background, edge, middle = look(save(name, letter, outline))
        assert background == 255 and edge >= 235 and middle <= 70, name   # the outline is part of the background
    assert look(str(tmp_path / "light.png"), flatten=False) == (0, 16, 235)
    assert so.picture_bytes(str(tmp_path / "light.png"), False) == (tmp_path / "light.png").read_bytes()
    assert so.picture_bytes(str(tmp_path / "light.png")).startswith(b"\x89PNG")


# ---- a model from Hugging Face ------------------------------------------------------------------------------------

def test_a_model_from_hugging_face(tmp_path, monkeypatch):
    import hashlib
    model, characters = b"onnx" * 100, "a\nb\n".encode()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            blob = hashlib.sha1(b"blob %d\0" % len(characters) + characters).hexdigest()
            data = {"/api/models/me/ocr?blobs=true": json.dumps({"sha": "abc", "siblings": [
                {"rfilename": "ja/rec.onnx", "size": len(model), "lfs": {"sha256": hashlib.sha256(model).hexdigest()}},
                {"rfilename": "ja/dict.txt", "size": len(characters), "blobId": blob}, {"rfilename": "README.md"}]}).encode(),
                "/me/ocr/resolve/abc/ja/rec.onnx": model, "/me/ocr/resolve/abc/ja/dict.txt": characters}[self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ONNX_CACHE_DIR", str(tmp_path))
    try:
        files = so._model_files("hf:me/ocr/ja", lambda line: None, None)
        assert [Path(path).read_bytes() for path in files] == [model, characters]
        calls.clear()
        assert so._model_files("hf:me/ocr/ja", lambda line: None, None) == files and calls == []
        with pytest.raises(so.OcrError, match="me/ocr has no PP-OCR text recognizer"):
            so._model_files("hf:me/ocr/ko", lambda line: None, None)
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(so.OcrError, match="gone is not a subtitle OCR model"):
        so._model_files("gone", lambda line: None, None)


# ---- Vision OCR Keys ----------------------------------------------------------------------------------------------

def test_the_pool_takes_vision_models_only():
    spec = kps.pool_spec("vision_ocr")
    assert (spec["title"], spec["config_key"], spec["toggle_key"]) == ("Vision OCR Keys", so.KEYS, so.TOGGLE)
    entry, error = kps.validate_entry({"api_key": "k", "model": "deepseek-chat"}, "vision_ocr")
    assert entry is None and error == so.vision_refusal("deepseek-chat")
    assert kps.validate_entry({"api_key": "k", "model": "deepseek-chat"}, "tts")[1] is None
    assert kps.validate_entry({"api_key": "", "model": "ollamapull/qwen2.5vl"}, "vision_ocr")[1] is None
    plan, skipped, _unknown = kps.plan_pool_aware_import({"vision_ocr": {"keys": [
        {"api_key": "k", "model": "deepseek-chat"}, {"api_key": "k", "model": "gpt-4o"}], "enabled": True}}, kps.POOL_IDS)
    assert [key["model"] for key in plan[0][1]] == ["gpt-4o"] and skipped == 1


@pytest.fixture
def client(monkeypatch, tmp_path):
    from unified_api_client import UnifiedClient
    for name in ("USE_VISION_OCR_KEYS", "VISION_OCR_API_KEYS", "USE_CUSTOM_OPENAI_ENDPOINT", "OPENAI_CUSTOM_BASE_URL",
                 "GRACEFUL_STOP", "TRANSLATION_CANCELLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SEND_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("GLOSSARION_HTTP_LOG", "0")
    monkeypatch.setenv("ENABLE_STREAMING", "0")
    monkeypatch.chdir(tmp_path)
    answers, seen = {}, []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(request)
            content, reason = answers[request["model"]]
            data = json.dumps({"error": {"message": "Invalid API key", "code": "invalid_api_key"}} if not reason else {"id": "x", "object": "chat.completion", "model": "m", "created": 1, "choices": [
                {"index": 0, "finish_reason": reason, "message": {"role": "assistant", "content": content}}]}).encode()
            self.send_response(200 if reason else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"

    def entries(*models):
        return [{"api_key": "sk-v", "model": model, "enabled": True, "use_individual_endpoint": True,
                 "azure_endpoint": url} for model in models]

    client = UnifiedClient(model="deepseek-chat", api_key="sk-main", output_dir=str(tmp_path))
    yield client, answers, seen, entries
    UnifiedClient.clear_in_memory_vision_ocr_keys()
    server.shutdown()
    server.server_close()


def test_a_picture_goes_to_the_next_entry_after_a_failure(client):
    client, answers, seen, entries = client
    config = {so.TOGGLE: True, so.KEYS: entries("deepseek-r1", "cut-vl", "silent-vl", "good-vl"), "video_ocr_model": "pool"}
    so.configure_key_pool(config, so.load(config))
    answers.update({"cut-vl": ("half", "length"), "silent-vl": ("", "stop"), "good-vl": ("안녕", "stop")})
    assert client.read_subtitle_picture(b"\x89PNG picture", "System.", "User.") == "안녕"
    assert [request["model"] for request in seen] == ["cut-vl", "silent-vl", "good-vl"]
    assert [message["role"] for message in seen[-1]["messages"]] == ["system", "user"]
    # one model of the pool, chosen in the settings (the pool's own switch doesn't matter then)
    config.update({"video_ocr_model": "pool:cut-vl", so.TOGGLE: False})
    so.configure_key_pool(config, so.load(config))
    seen.clear()
    with pytest.raises(Exception, match="The picture was not read: the answer was cut off"):
        client.read_subtitle_picture(b"\x89PNG picture", "System.", "User.")
    assert {request["model"] for request in seen} == {"cut-vl"}


def test_a_picture_without_text(client, monkeypatch):
    """An empty answer is "no text here" when every entry that answered says so; one that was cut off or refused the
    picture is not outvoted."""
    client, answers, seen, entries = client
    answers.update({"a-vl": ("", "stop"), "b-vl": ("", "end_turn"), "cut-vl": ("", "length"),
                    "no-vl": ("", "content_filter"), "dead-vl": ("", None), "good-vl": ("안녕", "stop")})
    for models, wanted in ((("a-vl",), ""), (("a-vl", "b-vl"), ""), (("a-vl", "dead-vl"), ""), (("a-vl", "good-vl"), "안녕"),
                           (("a-vl", "cut-vl"), "cut off"), (("no-vl", "a-vl"), "refused")):
        config = {so.KEYS: entries(*models), "video_ocr_model": "pool"}
        so.configure_key_pool(config, so.load(config))
        seen.clear()
        if wanted in ("", "안녕"):
            assert client.read_subtitle_picture(b"\x89PNG picture", "System.", "User.") == wanted, models
            assert list(dict.fromkeys(request["model"] for request in seen)) == list(models)
        else:
            with pytest.raises(Exception, match=wanted):
                client.read_subtitle_picture(b"\x89PNG picture", "System.", "User.")
    # the main model, while the pool is off and empty: asked once
    from unified_api_client import UnifiedClient
    monkeypatch.setenv("USE_CUSTOM_OPENAI_ENDPOINT", "1")
    monkeypatch.setenv("OPENAI_CUSTOM_BASE_URL", entries("x")[0]["azure_endpoint"])
    lines = []
    so.configure_key_pool({"video_ocr_model": "pool"}, so.load({"video_ocr_model": "pool"}), lines.append, "a-vl")
    assert lines == [so.MAIN_MODEL_READS.format(model="a-vl")]
    seen.clear()
    main = UnifiedClient(model="a-vl", api_key="sk-main", output_dir=client.output_dir)
    assert main.read_subtitle_picture(b"\x89PNG picture", "System.", "User.") == "" and len(seen) == 1
    # "Empty response = safety filter" is the user's own rule and stays
    monkeypatch.setenv("DISABLE_EMPTY_SAFETY_HEURISTIC", "0")
    with pytest.raises(Exception, match="not read"):
        main.read_subtitle_picture(b"\x89PNG picture", "System.", "User.")


def test_the_chosen_keys_are_used_while_the_pool_is_off(client):
    client, answers, seen, entries = client
    answers["good-vl"] = ("안녕", "stop")
    config, lines = {so.TOGGLE: False, so.KEYS: entries("good-vl"), "video_ocr_model": "pool"}, []
    so.configure_key_pool(config, so.load(config), lines.append, "deepseek-chat")
    assert client.read_subtitle_picture(b"\x89PNG picture", "System.", "User.") == "안녕"
    assert [request["model"] for request in seen] == ["good-vl"] and lines == ["👁️ Vision OCR Keys: 1 entries"]
    # every entry turned off: like an empty pool
    config[so.KEYS][0]["enabled"] = False
    config.update(use_multi_api_keys=True, multi_api_keys=[{"api_key": "k", "model": "m"}])
    so.configure_key_pool(config, so.load(config), lines.append, "deepseek-chat")
    assert lines[1:] == [so.MAIN_KEYS_READ] and os.environ["USE_VISION_OCR_KEYS"] == "0"


def test_what_the_pool_says_without_an_entry(client):
    client, _answers, seen, entries = client
    for config, message in (({so.TOGGLE: True, so.KEYS: entries("deepseek-chat")}, "no enabled entry. Add a vision model"),
                            ({so.TOGGLE: True}, "no enabled entry"),
                            ({so.KEYS: entries("a-vl"), "video_ocr_model": "pool:b-vl"}, "no enabled entry with the model b-vl")):
        config = {"video_ocr_model": "pool", **config}
        with pytest.raises(so.OcrError, match=message):
            so.configure_key_pool(config, so.load(config))
    # the pool is off: the main model reads, when it can
    config = {"video_ocr_model": "pool"}
    so.configure_key_pool(config, so.load(config))
    with pytest.raises(Exception, match="deepseek-chat can't read pictures"):
        client.read_subtitle_picture(b"\x89PNG picture", "System.", "User.")
    assert seen == []


# ---- the real models ----------------------------------------------------------------------------------------------

@pytest.mark.skipif(not REAL_MODELS, reason="set GLOSSARION_OCR_E2E=1 to download the models")
@pytest.mark.skipif(bool(so.runtime_missing()), reason="onnxruntime, cv2 or rapidocr is not installed")
@pytest.mark.parametrize("detector", [True, False])
def test_real_models(tmp_path, detector):
    import pgs_subtitles as pgs
    from PIL import Image, ImageFont
    font = next((path for path in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                                   "/System/Library/Fonts/Supplemental/Arial.ttf") if os.path.exists(path)), None)
    if font is None:
        pytest.skip("no font")
    ImageFont.truetype(font, 20)
    colours = {0: (0, 0, 0, 0), 1: (235, 235, 235, 255), 2: (16, 16, 16, 255), 3: (128, 128, 128, 128)}

    def picture(name, text):
        rows = pgs.text_rows(text, font)
        image = Image.new("RGBA", (len(rows[0]), len(rows)))
        image.putdata([colours[value] for row in rows for value in row])
        image.save(tmp_path / name)
        return str(tmp_path / name)

    english = picture("en.png", "Where are you going?\nI don't know!")
    russian = picture("ru.png", "Куда ты идёшь?\nЯ не знаю!")
    settings = so.load({"video_ocr_use_detector": detector})
    reader, language = so.open_local(settings, "", [english])
    assert language == "en" and reader.read(english) == "Where are you going?\nI don't know!"
    reader, language = so.open_local(settings, "", [russian])
    assert language == "" and reader.read(russian) == "Куда ты идёшь?\nЯ не знаю!"
