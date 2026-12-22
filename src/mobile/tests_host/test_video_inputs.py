"""Video and audio inputs in the Flet app: the two questions a run asks, the file lists, what a run's card shows and the
video's page of the Progress manager. The run itself is shared (``tests/test_video_subtitle_job.py``).

Run from src/mobile:
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_video_inputs.py
"""

from __future__ import annotations

import asyncio
import importlib.util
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

        questions = video_questions.install(lambda: page, lambda: loop, store=store, open_keys=keys_page)
        questions.timeout = 10
        controls, answers = questions.controls, []

        async def next_dialog(count):
            while len(page.shown) < count or not page.shown[-1].open:
                await asyncio.sleep(0.01)
            return page.shown[-1]

        try:
            worker = threading.Thread(target=lambda: answers.append(vj.ask({"output_language": "English"}, [(info, [])] * 2)))
            worker.start()
            dialog = await next_dialog(1)
            rows = controls["video-source"].content.controls
            assert dialog.title.value == ss.SOURCE_TITLE and [row.disabled for row in rows] == [False, True, False]
            controls["video-source"].value = "2"     # transcribe this one; the other video has the same track
            controls["video-others"].value = "ja"
            controls["proceed"]()
            await next_dialog(2)
            assert [row.label for row in controls["video-backend"].content.controls][1].endswith(ss.NO_API_ENTRY)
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
            assert len(opened) == 1 and controls["api"].label.endswith("groq/whisper-large-v3")
            controls["video-output"].value, controls["dont_ask"].value = "1", True
            controls["proceed"]()
            await asyncio.to_thread(worker.join, 5)
            settings, choices, changed = answers[0]
            assert choices == [ss.TRANSCRIBE, ss.SourceChoice("track", 1)]
            assert settings.languages == [boxes[1].label, "English"] and settings.backend == "api"
            assert changed["video_output_mode"] == "files" and changed["video_subtitle_ask_again"] is False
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