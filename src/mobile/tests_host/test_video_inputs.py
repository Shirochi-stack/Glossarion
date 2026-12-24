"""Video and audio inputs in the Flet app: the two questions a run asks, the file lists, what a run's card shows and the
video's page of the Progress manager. The run itself is shared (``tests/test_video_subtitle_job.py``).

Run from src/mobile:
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_video_inputs.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

_SPEC = importlib.util.spec_from_file_location("_glossarion_tlu_helpers_video", Path(__file__).with_name("test_library_ui.py"))
TLU = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(TLU)

import subtitle_settings as ss  # noqa: E402
import video_media as vm  # noqa: E402
import video_subtitle_job as vj  # noqa: E402
from glossarion_mobile.services import media_types, workspace_sync  # noqa: E402

needs_flet = TLU.needs_flet
SRT = "1\n00:00:01,000 --> 00:00:02,000\nHi\n"


def test_every_input_list_takes_the_same_videos_and_audio():
    from glossarion_mobile.job_kinds import image
    from glossarion_mobile.services import files
    from glossarion_mobile.ui.chat import chat_view, direct_text_rules, plan_model

    assert (media_types.VIDEO_EXTENSIONS, media_types.AUDIO_EXTENSIONS) == (vm.VIDEO_EXTENSIONS, vm.AUDIO_EXTENSIONS)
    for extension in vj.MEDIA_EXTENSIONS:
        assert extension[1:] in files.IMPORT_EXTENSIONS and extension[1:] in chat_view._ATTACH_EXTENSIONS
        assert extension in plan_model.BATCH_EXTENSIONS and extension in image.media_input_extensions()
        assert direct_text_rules.is_supported_attachment("x" + extension)
        assert direct_text_rules.attachment_icon(extension) == (
            "MOVIE" if extension in vm.VIDEO_EXTENSIONS else "AUDIOTRACK")


class Page:
    route = "/"

    def __init__(self):
        self.shown = []

    def show_dialog(self, dialog):
        dialog.open = True
        self.shown.append(dialog)

    def asked(self):
        return [dialog for dialog in self.shown if dialog.key == "video-question"]

    def update(self, *_a):
        pass


class Store:
    def __init__(self):
        self.values = {}

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set_many(self, values):
        self.values.update(values)


@needs_flet
def test_a_run_asks_both_questions_from_its_thread():
    import transcription_core
    from glossarion_mobile.services import video_questions
    from glossarion_mobile.ui.settings.context import SettingsContext

    info = vm.MediaInfo(path="C:/v/ep01.mkv", streams=[
        vm.Stream(index=0, position=0, kind="audio", codec="aac", language="ja", title="", flags=()),
        vm.Stream(index=1, position=0, kind="subtitle", codec="subrip", language="ja", title="", flags=()),
        vm.Stream(index=2, position=1, kind="subtitle", codec="hdmv_pgs_subtitle", language="en", title="", flags=())])

    async def scenario():
        page, store, loop = Page(), Store(), asyncio.get_running_loop()
        opened = []

        def keys_page():
            opened.append(page.shown[-1])
            page.route = "/settings/keys/transcription"
            store.values[transcription_core.KEYS] = [{"model": "groq/whisper-large-v3"}]
            loop.call_later(0.5, setattr, page, "route", "/")

        questions = video_questions.install(lambda: page, lambda: loop, store=store, open_keys=keys_page,
                                            ctx=SettingsContext(page=page, store=store, schema=None))
        questions.timeout = 10
        controls, answers = questions.controls, []

        async def next_dialog(count):
            while len(page.asked()) < count or not page.asked()[-1].open:
                await asyncio.sleep(0.01)
            return page.asked()[-1]

        try:
            worker = threading.Thread(target=lambda: answers.append(vj.ask({"output_language": "English"}, [(info, [])] * 2)))
            worker.start()
            dialog = await next_dialog(1)
            rows = controls["video-source"].content.controls
            assert dialog.title.value == ss.SOURCE_TITLE and [row.disabled for row in rows] == [False, False, False]
            assert rows[0].controls[1].content.value.startswith("Track 1")
            rows[2].controls[1].on_click()           # its text: transcribe this one; the other video has the same track
            assert controls["video-source"].value == "2"
            controls["video-others"].value = "ja"
            controls["proceed"]()
            await next_dialog(2)
            assert controls["api"].value.endswith(ss.NO_API_ENTRY)
            listing, backend = controls["languages"], controls["video-backend"]
            boxes = [row.controls[0].content for row in listing.controls]
            assert boxes[0].label == "English" and boxes[0].value and not boxes[1].value
            boxes[0].value = False
            controls["proceed"]()
            assert controls["warning"].value == ss.NO_LANGUAGE
            boxes[0].value = boxes[1].value = True
            listing.on_reorder(types.SimpleNamespace(old_index=1, new_index=0))
            assert listing.controls[0].controls[0].content is boxes[1]
            backend.value = "1"
            controls["proceed"]()
            assert controls["warning"].value == transcription_core.NO_API_KEYS and not answers
            controls["keys"].on_click()              # the keys page, then the same question again
            await next_dialog(3)
            assert len(opened) == 1 and controls["api"].value.endswith("groq/whisper-large-v3")
            controls["video-output"].value, controls["dont_ask"].value = "1", True
            editor = controls["style"].change()      # the style editor opens over the question
            editor.mode.value, editor.fields["size"].value = "custom", "72"
            editor.mode.on_select(None)
            assert editor.save() and controls["style"].text.value == "Arial 72, #FFFFFF, outline 3"
            controls["proceed"]()
            await asyncio.to_thread(worker.join, 5)
            settings, choices, changed = answers[0]
            assert choices == [ss.TRANSCRIBE, ss.SourceChoice("track", 1)]
            assert settings.languages == [boxes[1].label, "English"] and settings.backend == "api"
            assert changed["video_output_mode"] == "files" and changed["video_subtitle_ask_again"] is False
            assert settings.style_mode == "custom" and changed["video_subtitle_style"] == settings.style != ""
            vj._question[1](changed)
            await asyncio.sleep(0.05)
            assert store.values["video_output_languages"] == settings.languages
            worker = threading.Thread(target=lambda: answers.append(vj.ask({}, [(info, [])])))   # closed: no run
            worker.start()
            (await next_dialog(4)).actions[0].on_click()
            await asyncio.to_thread(worker.join, 5)
            assert answers[1] is None
            # one video: no row for the others, so the saved language stays
            worker = threading.Thread(target=lambda: answers.append(
                vj.ask({"video_subtitle_source_language": "ja"}, [(info, [])])))
            worker.start()
            await next_dialog(5)
            controls["video-source"].value = "2"
            controls["proceed"]()
            await next_dialog(6)
            assert controls["video-audio-language"].value == "ja"
            controls["proceed"]()
            await asyncio.to_thread(worker.join, 5)
            assert answers[2][2]["video_subtitle_source_language"] == "ja"
        finally:
            vj.set_question(None)

    asyncio.run(scenario())


def _settings_tests():
    spec = importlib.util.spec_from_file_location("_glossarion_settings_helpers_video",
                                                  Path(__file__).with_name("test_mobile_settings.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@needs_flet
def test_the_subtitles_section_and_its_style_editor(tmp_path, monkeypatch):
    import subtitle_style as st
    from glossarion_mobile.ui.settings import tiles
    from glossarion_mobile.ui.settings.model import FOLDED_KEYS
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess
    from glossarion_mobile.ui.settings.section_page import SectionPage

    helpers = _settings_tests()

    async def scenario():
        _conn, session = helpers._fake_session("android")
        schema = SchemaAccess()
        section = schema.section("other.subtitles")
        assert section.title == ss.SECTION_TITLE and section.group == "Translation"
        assert set(section.keys) == {f"video_subtitle_{name}" for name in (
            "ask_again", "source", "source_language", "output_format", "style", "style_mode", "override_styles",
            "font_file")} | {"video_output_mode", "video_output_container", "video_output_languages"} | {
            f"video_ocr_{name}" for name in ("model", "language", "use_detector", "flatten_to_white", "skip_pinyin_lines",
                                             "skip_romanization_lines", "system_prompt", "user_prompt", "workers",
                                             "api_delay")}
        store = helpers._memory_store(tmp_path, schema=schema)
        ctx = helpers._ctx(store, schema, session.page)
        screen = SectionPage(helpers._match("/settings/s/other.subtitles#video_subtitle_font_file"), ctx)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()
        assert screen.focus_target == "video_subtitle_style"   # the search finds the editor's settings on its tile
        assert screen.keys[0] == "video_subtitle_ask_again" and screen.keys[7:9] == ["video_subtitle_style", "video_ocr_model"]
        assert not set(screen.keys) & set(FOLDED_KEYS)
        shown = screen.tiles
        assert isinstance(shown["video_subtitle_ask_again"], tiles.SwitchTile)
        # the container: "Same as input" warns about MP4 and WebM while a video is made
        container = shown["video_output_container"]

        def warned():
            container.refresh()
            return any(getattr(badge, "key", "") == "container-style-warning" for badge in container.badges.controls)

        assert warned()
        container.apply("mkv")
        assert not warned()
        # the languages: the main one alone is not saved
        languages = shown["video_output_languages"]
        assert "English" in languages.value_text.value
        editor = languages.activate()
        editor.languages.boxes[1].value = True
        assert editor.save()
        assert store.get("video_output_languages") == [box.label for box in editor.languages.boxes[:2]]
        editor = languages.activate()
        editor.languages.boxes[1].value = False
        assert editor.save() and store.get("video_output_languages") == []
        editor = languages.activate()
        editor.languages.boxes[0].value = False      # none: it says so and stays open
        assert not editor.save() and not editor.closed and editor.error_text.value == ss.NO_LANGUAGE
        editor.close()
        # the style
        style = shown["video_subtitle_style"]
        assert style.value_text.value.startswith(st.KEEP_SUMMARY)
        store.set("video_subtitle_output_format", "srt")
        editor = style.activate()
        assert editor.fields["bold"].disabled      # "Keep the subtitles' own look"
        editor.mode.value = "custom"
        editor.mode.on_select(None)
        assert not editor.fields["bold"].disabled and editor.fields["size"].disabled and editor.override.disabled
        editor.close()
        store.set("video_subtitle_output_format", "ass")
        editor = style.activate()
        text = json.loads((SRC_DIR.parent / "tests/fixtures/subtitle_style_cases.json").read_text("utf-8"))
        path = tmp_path / "mine.ass"
        path.write_text(text["texts"]["ass"], "utf-8")
        await editor.use_style_file(str(path), "mine.ass")
        rows = editor.chooser.content.content.controls[1:]
        rows[1].on_click(None)
        line = st.load_styles(str(path))[1][1]
        assert editor.line == st.with_values(line, {}) and editor.mode.value == "custom"
        picker = editor.pick_color("color")
        picker.on_pick("#ff8800")
        await editor.use_font_file(str(path), "mine.ass")
        assert editor.error_text.value == st.ERR_FONT.format(name="mine.ass")
        monkeypatch.setattr(st, "font_family", lambda path, name="": "My Font")
        await editor.use_font_file(str(path), "mine.ttf")
        assert editor.fields["font"].value == "My Font"
        assert editor.save()
        # opened again: the preview draws with the saved font file
        session.page.fonts = None
        again = style.activate()
        for _ in range(200):
            if session.page.fonts:
                break
            await asyncio.sleep(0.01)
        assert session.page.fonts == {"My Font": str(path)} and again.font_file == str(path)
        again.close()
        saved = store.get("video_subtitle_style")
        assert st.editor_values(saved)["color"] == "#FF8800" and store.get("video_subtitle_style_mode") == "custom"
        assert style.value_text.value == ss.style_summary(ss.style_values(ss.load(store.snapshot())))
        assert style.reset() and not store.has("video_subtitle_style") and not store.has("video_subtitle_style_mode")
        store._saver.close()

    asyncio.run(scenario())


@needs_flet
def test_the_ocr_settings_say_this_device_on_a_phone(tmp_path, monkeypatch):
    import koboldpull
    import subtitle_ocr as so
    from glossarion_mobile.ui.settings import tiles
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess

    helpers = _settings_tests()
    schema = SchemaAccess()

    async def scenario():
        _conn, session = helpers._fake_session("android")
        ctx = helpers._ctx(helpers._memory_store(tmp_path, schema=schema), schema, session.page)
        model = tiles.make_tile(schema.spec("video_ocr_model"), ctx)
        return model.help, model.summary()

    assert all("this computer" in text for text in asyncio.run(scenario()))
    monkeypatch.setattr(koboldpull, "on_device", lambda: True)
    text = asyncio.run(scenario())
    assert all("this device" in part and "this computer" not in part for part in text), text
    assert text[1] == so.model_choices({})[0][1]


@needs_flet
def test_the_ocr_settings(tmp_path):
    import subtitle_ocr as so
    from glossarion_mobile.ui.settings import tiles
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess
    from glossarion_mobile.ui.settings.section_page import SECTION_POOL_KEYS, SectionPage

    helpers = _settings_tests()

    async def scenario():
        _conn, session = helpers._fake_session("android")
        schema = SchemaAccess()
        store = helpers._memory_store(tmp_path, schema=schema)
        store.set("qa_scan_keys", [{"api_key": "k", "model": "gpt-4o"}, {"api_key": "k", "model": "deepseek-chat"}])
        ctx = helpers._ctx(store, schema, session.page)
        screen = SectionPage(helpers._match("/settings/s/other.subtitles"), ctx)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()
        assert "qa_scan_keys" in SECTION_POOL_KEYS["other.subtitles"]
        config = store.snapshot
        names = [key for key in screen.keys if key.startswith("video_ocr_")]
        assert len(names) == 9 and "video_ocr_user_prompt" not in names   # both prompts have one tile
        # every one of them has a tile, whatever part of the page is shown
        shown = {key: tiles.make_tile(schema.spec(key), ctx) for key in names}
        assert [type(shown[f"video_ocr_{name}"]) for name in ("model", "language", "use_detector", "system_prompt")] == [
            tiles.SubtitleOcrModelTile, tiles.DropdownTile, tiles.SwitchTile, tiles.SubtitleOcrPromptsTile]

        def used():
            for tile in shown.values():
                tile.refresh(push=False)
            return {key[10:] for key, tile in shown.items() if not tile.hidden_reason}

        both = {"model", "flatten_to_white", "skip_pinyin_lines", "skip_romanization_lines", "system_prompt", "workers",
                "api_delay"}
        model = shown["video_ocr_model"]
        assert model.options() == so.model_choices(config()) + [("custom", so.CUSTOM_LABEL)]
        assert model.summary() == so.AUTO_LABEL and used() == both | {"language", "use_detector"}
        values = [value for value, _label in model.options()]
        assert model.choose(values.index("qota")) and store.get("video_ocr_model") == "qota"
        assert used() == both | {"use_detector"}
        assert model.choose(values.index("pool:gpt-4o")) and model.summary() == "Vision Keys: gpt-4o"
        assert used() == both
        # a model of the user's own
        assert not model.choose(len(values) - 1) and model.custom_field.visible
        assert store.get("video_ocr_model") == "pool:gpt-4o"
        model.custom_field.value = "just-a-name"
        assert not model.use_custom() and model.error == so.ERR_CUSTOM_ID and model.custom_field.visible
        model.custom_field.value = "me/ocr/ja"
        assert model.use_custom() and store.get("video_ocr_model") == "hf:me/ocr/ja" and model.error is None
        assert not model.custom_field.visible and model.summary() == "Hugging Face: me/ocr/ja"
        model.choose(len(model.options()) - 1)
        model.custom_field.value = " "
        assert not model.use_custom() and store.get("video_ocr_model") == "hf:me/ocr/ja" and not model.custom_field.visible
        # the prompts: the built-in text until the user saves another
        prompts = shown["video_ocr_system_prompt"]
        editor = prompts.activate()
        assert editor.collect() == (so.DEFAULT_SYSTEM_PROMPT, so.DEFAULT_USER_PROMPT) and not editor.dirty
        assert prompts.summary() == "Built-in" and not prompts.stored
        editor.second.value = "Read it."
        assert editor.dirty and editor.save()
        assert store.get("video_ocr_system_prompt") == so.DEFAULT_SYSTEM_PROMPT
        assert store.get("video_ocr_user_prompt") == "Read it." and prompts.summary() == "Changed"
        editor = prompts.activate()
        assert editor.collect()[1] == "Read it."
        editor._on_reset()
        assert editor.collect() == (so.DEFAULT_SYSTEM_PROMPT, so.DEFAULT_USER_PROMPT)
        editor.close()
        assert prompts.reset() and not store.has(("video_ocr_user_prompt",)) and prompts.summary() == "Built-in"
        store._saver.close()

    asyncio.run(scenario())


@pytest.fixture
def video(tmp_path):
    """A video translated into English, with Korean waiting and one failed audio part."""
    source = tmp_path / "Inbox" / "ep01.mkv"
    source.parent.mkdir()
    source.write_bytes(b"video")
    folder = tmp_path / "Output" / "ep01"
    vj.begin(str(folder), str(source), ss.TRANSCRIBE, ss.VideoSettings(languages=["English", "Korean"]))
    (folder / "source").mkdir()
    (folder / "en").mkdir()
    (folder / "source/ep01.srt").write_text(SRT, "utf-8")
    (folder / "ep01.en.srt").write_text(SRT, "utf-8")
    vj.change_record(str(folder), lambda r: (
        r["source"].update(state="transcribed", file="ep01.srt"),
        r.update(parts=[{"start": 0, "end": 60, "status": "done", "cues": [[1000, 2000, "Hi"]]},
                        {"start": 60, "end": 90, "status": "failed", "error": "HTTP 500"}]),
        r["languages"][0].update(status="done", file="ep01.en.srt")))
    return types.SimpleNamespace(source=str(source), folder=str(folder), root=str(tmp_path / "Output"))


def test_the_files_a_run_made(video):
    from direct_text_store import ChatStoreMixin
    from glossarion_mobile.job_kinds import compiled_outputs
    from glossarion_mobile.services.jobs import _OutputDirResolver
    from glossarion_mobile.ui.chat import chat_ops, integration

    english = os.path.join(video.folder, "ep01.en.srt")
    assert compiled_outputs([video.folder]) == [english]
    assert chat_ops.card_outputs(video.folder, video.source) == [(english, "subtitle")]
    assert ChatStoreMixin._video_result_files(video.root) == [english]
    movie = os.path.join(video.folder, "ep01.translated.mkv")
    Path(movie).write_bytes(b"video")
    vj.change_record(video.folder, lambda r: r["output"].update(status="muxed", file="ep01.translated.mkv"))
    assert chat_ops.export_outputs(video.folder, video.source) == [(movie, "video"), (english, "subtitle")]
    assert chat_ops.workspace_summary(video.folder) == "1 of 2 languages finished"
    assert integration._reader_workspace(video.root, video.source) == video.folder
    assert integration._has_translation_progress(video.folder) and not workspace_sync.is_video_folder(video.root)
    # a running job counts the batches of the language it is at
    resolver = _OutputDirResolver(types.SimpleNamespace(output_dir=video.folder, output_dirs={}, owner=None))
    assert resolver() == video.folder
    vj.change_record(video.folder, lambda r: r["languages"][1].update(status="in progress"))
    assert resolver() == os.path.join(video.folder, "ko")


@needs_flet
def test_the_progress_manager_page_of_a_video(video, tmp_path, monkeypatch):
    from glossarion_mobile.services.library import LibraryService
    from glossarion_mobile.ui.library import progress_model as pm
    from glossarion_mobile.ui.library.book_page import BookPageScreen
    from glossarion_mobile.ui.library.chapters_tab import ChaptersTab
    from glossarion_mobile.ui.library.video_tab import VideoTab
    from glossarion_mobile.ui.router import parse_route

    monkeypatch.setenv("OUTPUT_DIRECTORY", video.root)
    monkeypatch.setenv("GLOSSARION_LIBRARY_DIR", str(tmp_path / "Library"))
    paths = types.SimpleNamespace(library=tmp_path / "Library", output=Path(video.root), cache=tmp_path / "cache")
    service = LibraryService(paths=paths, config={}, prefs=TLU.FakePrefs())
    book = {"name": "ep01", "folder_name": "ep01", "path": video.folder, "output_folder": video.folder,
            "type": "in_progress", "is_in_progress": True, "in_library": False}
    assert service.raw_source(book) == video.source

    async def scenario():
        conn, session = TLU._TB._fake_session("android")
        page = session.page
        ctx = TLU._ctx(page, service)
        went, said = [], []
        ctx.go = lambda name, params=None, query=None, **kw: went.append((name, query))
        screen = BookPageScreen(parse_route(f"/library/book/{service.bid_for(book)}?tab=chapters"), ctx)
        screen.actions()
        TLU._mount(page, screen.get_body())
        await screen.reload_progress()
        tab = screen.chapters
        assert isinstance(tab, VideoTab)
        tab.show_message = lambda title, message: said.append(message)
        assert [(row.kind, row.status, row.label) for row in tab.rows] == [
            ("source", "completed", "Transcribed"), ("part", "completed", "Done"), ("part", "failed", "Failed"),
            ("language", "completed", "Done"), ("language", "pending", "Pending"), ("output", "pending", "Pending")]
        assert tab.total_text.value == "1 of 2 languages finished"
        assert tab.parts_button.disabled and tab.languages_button.disabled and not tab.output_button.disabled
        # a language is a page of its own, over its own workspace and the transcript; a run from there is the video's
        bid = tab.open_language(tab.rows[3])
        assert went == [("tools.progress", {"out": bid})]
        english = service.book_for_bid(bid)
        assert english["output_folder"] == os.path.join(video.folder, "en")
        assert service.raw_source(english) == os.path.join(video.folder, "source", "ep01.srt")
        assert pm.run_row(service, english)["output_folder"] == video.folder
        assert service.translate_spec([english]).inputs == (video.source,)
        assert type(BookPageScreen(parse_route(f"/library/book/{bid}?tab=chapters"), ctx).chapters) is ChaptersTab
        tab.toggle_select("part:0", True)
        assert not tab.parts_button.disabled and tab.languages_button.disabled
        assert await tab.transcribe_again()
        record = vj.load_record(video.folder)
        assert record["parts"][0] == {"start": 0, "end": 60, "status": "pending"}
        assert [entry["status"] for entry in record["languages"]] == ["pending", "pending"]
        assert tab.rows[1].status == "pending" and tab.output_button.disabled   # shown at once
        tab.toggle_select("language:en", True)
        assert await tab.retranslate_languages()
        assert not await tab.make_output() and said == [vj.ERR_NO_LANGUAGE_DONE]
        # picture subtitles: their own row and button in place of the audio parts
        assert tab.parts_button.visible and not tab.pictures_button.visible
        vj.change_record(video.folder, lambda r: (
            r["source"]["choice"].update(kind="ocr", index=1), r["languages"][0].update(status="done"),
            r.update(parts=[], pictures=[{"start": 0, "end": 9, "file": "0.png", "status": "done", "text": "Hi", "error": ""}])))
        await screen.reload_progress()
        assert [(row.kind, row.title) for row in tab.rows][1] == ("pictures", "Subtitle pictures")
        assert not tab.parts_button.visible and tab.pictures_button.visible and not tab.pictures_button.disabled
        assert await tab.read_pictures_again()
        record = vj.load_record(video.folder)
        assert record["pictures"][0]["status"] == record["languages"][0]["status"] == "pending"
        service.jobs = types.SimpleNamespace(any_busy=True)
        assert not await tab.make_output() and "running" in said[1].lower()

    asyncio.run(scenario())


def test_a_video_folder_moves_whole_and_is_never_joined(video, tmp_path):
    chat = tmp_path / "Chat" / "Attachments" / "ep01"
    chat.parent.mkdir(parents=True)
    os.rename(video.folder, chat)
    moved = workspace_sync.adopt_workspace(str(chat), video.root, video.source)
    assert moved["status"] == "moved" and vj.load_record(video.folder)["languages"][0]["status"] == "done"
    other = tmp_path / "Chat" / "Attachments" / "ep01"
    vj.begin(str(other), video.source, ss.TRANSCRIBE, ss.VideoSettings())
    kept = workspace_sync.adopt_workspace(str(other), video.root, video.source)
    assert kept["status"] == "kept" and os.path.isdir(other) and len(vj.load_record(video.folder)["languages"]) == 2