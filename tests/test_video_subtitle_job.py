"""Video and audio inputs: the questions and names (cases shared with Rust), the job's record and output, and whole runs
through ``_translation_worker`` with a fake media backend and a fake server for transcription and translation."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import subtitle_ocr  # noqa: E402
import subtitle_settings as ss  # noqa: E402
import transcription_core as tc  # noqa: E402
import video_media as vm  # noqa: E402
import video_subtitle_job as vj  # noqa: E402

CASES = json.loads((ROOT / "tests/fixtures/video_job_cases.json").read_text("utf-8"))


def info_of(case):
    counts, streams = {}, []
    for row in case["streams"]:
        position = counts[row["kind"]] = counts.get(row["kind"], -1) + 1
        streams.append(vm.Stream(index=row["index"], position=position, kind=row["kind"], codec=row["codec"],
                                 language=row["language"], title=row["title"], flags=tuple(row["flags"])))
    return vm.MediaInfo(path=case["path"], streams=streams)


def videos_of(case):
    return [(info_of(video), [vm.SubtitleSource(codec=row["codec"], language=row["language"], path=row["path"],
                                                default=row.get("default", False)) for row in video["sidecars"]])
            for video in case["videos"]]


# ---- the shared cases ---------------------------------------------------------------------------------------------

def test_tags_and_lyrics():
    assert [vj.language_tag(case["name"]) for case in CASES["tags"]] == [case["tag"] for case in CASES["tags"]]
    for case in CASES["lyrics"]:
        assert vj.lyrics_to_srt(case["text"], case["extension"]) == case["srt"]


def test_settings():
    for case in CASES["settings"]:
        assert {**ss.load(case["config"]).__dict__, "ocr": None} == {**case["settings"], "ocr": None}


@pytest.mark.parametrize("case", CASES["sources"], ids=range(len(CASES["sources"])))
def test_the_source_question(case):
    settings, videos = ss.load(case["config"]), videos_of(case)
    assert [ss.automatic_choice(info, files, settings).record() for info, files in videos] == case["automatic"]
    at, question = ss.source_question(videos, settings)
    assert at == case["at"] and (question is None) == ("question" not in case)
    if question is not None:
        wanted = case["question"]
        assert [{"label": row.label, "choice": row.choice and row.choice.record()} for row in question.rows] == wanted["rows"]
        assert question.selected.record() == wanted["selected"] and question.name == wanted["name"]
        assert (question.others, question.other_language) == (wanted["others"], wanted["other_language"])
        assert [list(row) for row in question.other_languages] == wanted["other_languages"]


def test_the_options_question_and_the_saved_answers():
    for case in CASES["options"]:
        question = ss.options_question(case["config"], ss.load(case["config"]), case["transcribe"])
        assert {"api_entry": question.api_entry, "backend": question.backend, "output_mode": question.output_mode,
                "audio_language": question.audio_language, "backends": [list(row) for row in question.backends],
                "ticked": [name for name, on in question.languages if on], "count": len(question.languages),
                "first": [name for name, _on in question.languages][:4]} == {
                    key: value for key, value in case.items() if key not in ("config", "transcribe")}
    for case in CASES["answers"]:
        source = case["source"] and ss.SourceAnswer(ss.SourceChoice.from_record(case["source"]["choice"]),
                                                    case["source"]["other_language"], case["source"]["dont_ask"])
        settings, changed = ss.answered(ss.load({}), source, ss.OptionsAnswer(**case["options"]), case["transcribe"])
        assert changed == case["changed"]
        assert ss.load(changed) == ss.VideoSettings(**{**settings.__dict__, "backend": ss.load(changed).backend})


def test_asking():
    videos = videos_of(CASES["sources"][4])   # three videos; the second and third have subtitles
    asked = []

    def answer(question):
        asked.append(question)
        if isinstance(question, ss.SourceQuestion):
            return ss.SourceAnswer(ss.TRANSCRIBE, "en")
        return ss.OptionsAnswer("local", "ja", "files", ["Korean"], dont_ask=True)

    try:
        vj.set_question(answer)
        settings, choices, changed = vj.ask({}, videos)
        assert [type(q).__name__ for q in asked] == ["SourceQuestion", "OptionsQuestion"] and asked[1].transcribe
        assert [choice.kind for choice in choices] == ["transcribe", "transcribe", "track"]   # each by its own subtitles
        assert settings.languages == ["Korean"] and changed["video_subtitle_ask_again"] is False
        vj.set_question(lambda question: None)
        assert vj.ask({}, videos) is None
        assert vj.ask({"video_subtitle_ask_again": False}, videos)[1][1].kind == "file"   # not asked: the saved rule
    finally:
        vj.set_question(None)
    assert vj.ask({"video_subtitle_source": "transcribe"}, videos)[2] == {}


# ---- the record, transcription and output without a run -----------------------------------------------------------

class FakeMedia(vm.MediaBackend):
    """Reads the "video" as JSON (streams, seconds, silences) and writes the output as JSON (its tracks)."""

    def available(self):
        return True

    def probe(self, path, cancel=None):
        return info_of({"path": path, **json.loads(Path(path).read_text("utf-8"))})

    def extract_subtitle(self, path, stream, extension, out, cancel=None):
        Path(out).write_text("1\n00:00:01,000 --> 00:00:03,000\n안녕 친구\n", "utf-8")

    def extract_pictures(self, info, stream, folder, cancel=None):
        """One picture per ``pictures`` row of the "video": [start, end, width], 0 for an empty one."""
        from PIL import Image
        times = json.loads(Path(info.path).read_text("utf-8"))["pictures"]
        for start, _end, width in times:
            image = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
            image.paste((255, 255, 255, 255), (20, 40, 20 + width, 60))
            image.save(os.path.join(folder, f"{start}.png"))
        return [(start, end, start) for start, end, _width in times]

    def extract_audio(self, path, stream, out, cancel=None):
        with wave.open(out, "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(100)   # small files: only the length counts here
            target.writeframes(b"\0\0" * 100 * json.loads(Path(path).read_text("utf-8")).get("seconds", 20))

    def detect_silences(self, path, noise_db, min_seconds, cancel=None):
        return [(8.0, 9.0)]

    def mux(self, info, tracks, out, container="same", fonts=(), cancel=None):
        rows = [[track.language, Path(track.path).read_text("utf-8")] for track in tracks]
        Path(out).write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
        self.fonts = list(fonts)
        return []


VIDEO = {"streams": [{"index": 0, "kind": "video", "codec": "h264", "language": "", "title": "", "flags": []},
                     {"index": 1, "kind": "audio", "codec": "aac", "language": "ko", "title": "", "flags": []}]}
WITH_TRACK = {"streams": VIDEO["streams"] + [
    {"index": 2, "kind": "subtitle", "codec": "subrip", "language": "ko", "title": "", "flags": []}]}


WITH_PICTURES = {"pictures": [[1000, 2000, 30], [2050, 3000, 30], [4000, 5000, 60], [6000, 7000, 0], [8000, 9000, 90]],
                 "streams": VIDEO["streams"] + [{"index": 2, "kind": "subtitle", "codec": "hdmv_pgs_subtitle",
                                                 "language": "ko", "title": "", "flags": []}]}


@pytest.fixture
def media(monkeypatch):
    monkeypatch.setattr(vm, "BACKENDS", [FakeMedia()])
    monkeypatch.setattr(vm, "seconds_that_fit", lambda max_bytes: float(max_bytes))


def video(folder, name="ep01.mkv", content=VIDEO):
    path = folder / name
    path.write_text(json.dumps(content), "utf-8")
    return str(path)


def test_parts_are_kept_and_only_the_missing_ones_sent(media, tmp_path):
    path, folder = video(tmp_path), str(tmp_path / "out")
    settings = ss.VideoSettings(source_language="ko", languages=["English", "Korean"])
    info, sent, broken = vm.probe(path), [], [2]

    def send(wav, start):
        number = int(re.search(r"part_(\d+)", wav).group(1))
        assert start == vj.load_record(folder)["parts"][number - 1]["start"]
        sent.append(number)
        if number in broken:
            raise vm.MediaError("HTTP 500")
        return [tc.Cue(0, 1000, f"line {number}")]

    def prepare(max_seconds):
        vj.begin(folder, path, ss.TRANSCRIBE, settings)
        return vj.prepare_source(folder, info, [], None,
                                 lambda: vj.transcribe_video(folder, info, "ko", send, max_seconds, log=lambda line: None))

    with pytest.raises(vm.MediaError, match="1 of 2 audio parts could not be transcribed. Run again.*HTTP 500"):
        prepare(12)
    record = vj.load_record(folder)
    assert [part["status"] for part in record["parts"]] == ["done", "failed"] and record["source"]["state"] == "failed"
    assert [row["text"] for row in vj.stage_rows(folder, record)] == ["Failed", "Done", "Failed", "Pending", "Pending", "Pending"]
    assert [row["label"] for row in vj.stage_rows(folder, record)][1] == "Audio part 1 · 0:00 to 0:08"
    broken.clear()
    sent.clear()
    source = prepare(8)   # now with a service that takes shorter parts: the missing one is cut again
    assert sent == [2, 3] and Path(source).name == "ep01.srt"
    assert Path(source).read_text("utf-8").count("line") == 3
    assert (tmp_path / "out/ep01.original.srt").exists()   # ep01.ko.srt is the Korean translation
    assert not list((tmp_path / "out/source").glob("*.wav"))
    record = vj.load_record(folder)
    assert record["source"]["state"] == "transcribed" and record["source"]["language"] == "ko"
    sent.clear()
    assert prepare(8) == source and sent == []
    # another language of the audio is another transcript; the languages start again
    vj.change_record(folder, lambda r: r["languages"][0].update(status="done"))
    settings.source_language = "ja"
    vj.begin(folder, path, ss.TRANSCRIBE, settings)
    record = vj.load_record(folder)
    assert record["parts"] == [] and record["source"]["state"] == "pending"
    assert record["languages"][0]["status"] == "done"   # until the new transcript is there and differs
    settings.languages = ["Korean", "French"]
    assert [entry["tag"] for entry in vj.begin(folder, path, ss.TRANSCRIBE, settings)["languages"]] == ["ko", "fr"]


def test_no_speech_and_stopping(media, tmp_path):
    path, folder = video(tmp_path), str(tmp_path / "out")
    info = vm.probe(path)
    vj.begin(folder, path, ss.TRANSCRIBE, ss.VideoSettings())
    with pytest.raises(vm.MediaError, match="No speech was found in ep01.mkv"):
        vj.transcribe_video(folder, info, "auto", lambda wav, start: [], 100, log=lambda line: None)
    vj.change_record(folder, lambda record: record.update(parts=[]))
    stop = threading.Event()

    class Stopped(Exception):
        error_type = "cancelled"

    def send(wav, start):
        stop.set()
        raise Stopped("stopped")

    with pytest.raises(vm.MediaCancelled):
        vj.transcribe_video(folder, info, "auto", send, 12, cancel=stop, log=lambda line: None)
    assert {part["status"] for part in vj.load_record(folder)["parts"]} == {"pending"}


def test_pictures_are_kept_and_only_the_missing_ones_read(media, tmp_path):
    from PIL import Image
    path, folder = video(tmp_path, content=WITH_PICTURES), str(tmp_path / "out")
    info, read, broken, lines, opened = vm.probe(path), [], [60], [], []
    settings = ss.VideoSettings()

    def text_of(file):
        with Image.open(file) as picture:
            width = picture.width   # cut to what is drawn
            assert picture.height == 20 and picture.mode == "RGBA"
        read.append(width)
        if width in broken:
            raise vm.MediaError("the answer was cut off")
        return {30: "안녕", 60: "친구", 90: "안녕"}[width]

    def prepare(changes=()):
        settings.ocr = ss.load(dict(changes)).ocr
        vj.begin(folder, path, ss.SourceChoice("ocr", 2), settings)
        return vj.prepare_source(folder, info, [], None, None, lambda stream: vj.read_pictures(
            folder, info, stream, lambda files: opened.append(len(files)) or (text_of, 2, stream.language), log=lines.append))

    with pytest.raises(vm.MediaError, match="1 of 3 subtitle pictures could not be read. Run again.*was cut off"):
        prepare()   # the first two are one picture shown twice, the empty one is left out
    record = vj.load_record(folder)
    assert [(p["start"], p["end"], p["status"]) for p in record["pictures"]] == [
        (1000, 3000, "done"), (4000, 5000, "failed"), (8000, 9000, "done")]
    assert [(row["kind"], row["text"], row["detail"]) for row in vj.stage_rows(folder, record)][1] == (
        "pictures", "Failed", "2 of 3 read, 1 failed: the answer was cut off")
    broken.clear()
    read.clear()
    source = prepare()
    assert read == [60] and Path(source).read_text("utf-8") == (
        "1\n00:00:01,000 --> 00:00:03,000\n안녕\n\n2\n00:00:04,000 --> 00:00:05,000\n친구\n\n"
        "3\n00:00:08,000 --> 00:00:09,000\n안녕\n")
    record = vj.load_record(folder)
    assert (record["source"]["state"], record["source"]["language"]) == ("read", "ko")
    assert [row["text"] for row in vj.stage_rows(folder, record)][:2] == ["Read with OCR", "Done"]
    read.clear()
    assert prepare() == source and read == []
    # another OCR setting reads every picture again, from the files that are there
    vj.change_record(folder, lambda r: r["languages"][0].update(status="done"))
    files = {p.name: p.stat().st_mtime_ns for p in Path(folder, "source/pictures").iterdir()}
    prepare({"video_ocr_flatten_to_white": False})
    assert sorted(read) == [30, 60, 90] and len(files) == 3
    assert files == {p.name: p.stat().st_mtime_ns for p in Path(folder, "source/pictures").iterdir()}
    assert vj.load_record(folder)["languages"][0]["status"] == "done"   # the same text came out
    vj.reread_pictures(folder)
    record = vj.load_record(folder)
    assert {p["status"] for p in record["pictures"]} == {"pending"} and record["languages"][0]["status"] == "pending"
    assert record["source"]["state"] == "pending"


def test_pictures_without_text_and_stopping(media, tmp_path):
    path, folder = video(tmp_path, content=WITH_PICTURES), str(tmp_path / "out")
    info, stream = vm.probe(path), vm.probe(path).subtitles[0]
    vj.begin(folder, path, ss.SourceChoice("ocr", 2), ss.VideoSettings())
    with pytest.raises(vm.MediaError, match="No text was found in the subtitle pictures of ep01.mkv"):
        vj.read_pictures(folder, info, stream, lambda files: (lambda file: "", 1, "ko"), log=lambda line: None)
    vj.reread_pictures(folder)
    stop = threading.Event()

    def read(file):
        stop.set()
        raise RuntimeError("stopped")

    with pytest.raises(vm.MediaCancelled):
        vj.read_pictures(folder, info, stream, lambda files: (read, 1, "ko"), cancel=stop, log=lambda line: None)
    assert {picture["status"] for picture in vj.load_record(folder)["pictures"]} == {"pending"}

    class NoKeys(Exception):
        error_type = "no_keys"

    calls = []

    def refuse(file):
        calls.append(file)
        raise NoKeys("no entry")

    with pytest.raises(vm.MediaError, match="3 of 3 subtitle pictures.*no entry"):
        vj.read_pictures(folder, info, stream, lambda files: (refuse, 1, "ko"), log=lambda line: None)
    assert len(calls) == 1   # every other picture would get the same answer


def test_the_output_step(media, tmp_path):
    path, folder = video(tmp_path, content=WITH_TRACK), tmp_path / "out"
    settings = ss.VideoSettings(languages=["English", "Chinese (Simplified)"])
    vj.begin(str(folder), path, ss.SourceChoice("track", 2), settings)
    assert Path(vj.prepare_source(str(folder), vm.probe(path), [])).read_text("utf-8").endswith("안녕 친구\n")
    with pytest.raises(vm.MediaError, match="No language is finished"):
        vj.write_output(str(folder), log=lambda line: None)
    (folder / "ep01.en.lrc").write_text("[00:01.00]Hello", "utf-8")   # not a format a video holds
    vj.change_record(str(folder), lambda r: r["languages"][0].update(status="done", file="ep01.en.lrc"))
    written = vj.write_output(str(folder), log=lambda line: None)
    assert Path(written).name == "ep01.translated.mkv"
    assert json.loads(Path(written).read_text("utf-8")) == [["English", "1\n00:00:01,000 --> 00:00:08,000\nHello\n"]]
    assert vj.load_record(str(folder))["output"]["status"] == "muxed"
    assert sorted(p.name for p in (folder / "source").iterdir()) == ["ep01.srt"]
    settings.output_mode = "files"
    vj.begin(str(folder), path, ss.SourceChoice("track", 2), settings)
    assert vj.load_record(str(folder))["output"]["status"] == "pending"
    vj.write_output(str(folder), log=lambda line: None)
    assert vj.stage_rows(str(folder), vj.load_record(str(folder)))[-1]["text"] == "Files written"


def test_the_style_and_the_format_of_the_output(media, tmp_path):
    path, folder = video(tmp_path), tmp_path / "out"
    font, lines = tmp_path / "mine.ttf", []
    font.write_text("font")
    config = {"video_subtitle_style_mode": "custom", "video_subtitle_style": "Style: Mine,Arial,70",
              "video_subtitle_font_file": str(font)}
    vj.begin(str(folder), path, ss.TRANSCRIBE, ss.load({}))
    base = folder / "en/ep01.en.srt"
    base.parent.mkdir()
    base.write_text("1\n00:00:01,000 --> 00:00:03,000\nHello\n", "utf-8")
    vj.change_record(str(folder), lambda r: r["languages"][0].update(status="done", base="en/ep01.en.srt"))

    def write(changes):
        lines.clear()
        written = vj.write_output(str(folder), log=lines.append, config={**config, **changes})
        tracks = json.loads(Path(written).read_text("utf-8")) if Path(written).is_file() else []
        return sorted(p.name for p in folder.iterdir() if p.is_file() and p.stem.endswith(".en")), tracks

    names, tracks = write({"video_subtitle_style_mode": "keep"})
    assert names == ["ep01.en.srt"] and tracks[0][1] == base.read_text("utf-8") and vm.BACKENDS[0].fonts == []
    names, tracks = write({})
    assert names == ["ep01.en.ass"] and "Style: Default,Arial,70," in tracks[0][1]   # SRT holds no such style
    assert vm.BACKENDS[0].fonts == [str(font)]
    font.unlink()
    write({})
    assert vm.BACKENDS[0].fonts == [] and any("font file of the subtitle style is not there" in line for line in lines)
    # VTT: the file has the style; ffmpeg would lose it, so the video gets an ASS track made from the file
    names, tracks = write({"video_subtitle_output_format": "vtt", "video_subtitle_style": "Style: Mine,Impact,70"})
    assert names == ["ep01.en.vtt"] and 'font-family: "Impact"' in (folder / "ep01.en.vtt").read_text("utf-8")
    assert "Style: Default,Impact,60," in tracks[0][1]   # VTT has no size
    assert not (folder / "source").exists() or not list((folder / "source").glob("*.track.*"))
    names, tracks = write({"video_subtitle_output_format": "vtt", "video_subtitle_style_mode": "keep"})
    assert names == ["ep01.en.vtt"] and tracks[0][1].startswith("WEBVTT")
    # an edited file is kept until its text or the settings change
    write({"video_subtitle_output_format": "vtt"})
    edited = (folder / "ep01.en.vtt").read_text("utf-8").replace("Hello", "edited")
    (folder / "ep01.en.vtt").write_text(edited, "utf-8")
    assert write({"video_subtitle_output_format": "vtt"})[1][0][1].endswith(",,edited\n")
    # "Override styles" is for ASS files: turned on, another subtitle's file stays as it is
    write({"video_subtitle_output_format": "vtt", "video_subtitle_override_styles": True})
    assert (folder / "ep01.en.vtt").read_text("utf-8") == edited
    base.write_text("1\n00:00:01,000 --> 00:00:03,000\nBye\n", "utf-8")
    assert "Bye" in write({"video_subtitle_output_format": "vtt"})[1][0][1]
    names, _tracks = write({"video_output_mode": "files"})
    assert names == ["ep01.en.ass"] and vj.load_record(str(folder))["output"]["status"] == "files written"
    # a finished language only needs its own result: the file beside the video is made again from it
    (folder / "en/translation_progress.json").write_text('{"chapters": {"1": {"status": "completed"}}}', "utf-8")
    (folder / "ep01.en.ass").unlink()
    assert vj._language_finished(str(folder), vj.load_record(str(folder))["languages"][0])


def test_the_plain_style_over_the_styles_of_an_ass_file(media, tmp_path):
    path, folder = video(tmp_path), tmp_path / "out"
    vj.begin(str(folder), path, ss.TRANSCRIBE, ss.load({}))
    base = folder / "en/ep01.en.ass"
    base.parent.mkdir()
    base.write_text(json.loads((ROOT / "tests/fixtures/subtitle_style_cases.json").read_text("utf-8"))["texts"]["ass"], "utf-8")
    vj.change_record(str(folder), lambda r: r["languages"][0].update(status="done", base="en/ep01.en.ass"))

    def track(override):
        config = {"video_subtitle_style_mode": "custom", "video_subtitle_override_styles": override}
        return json.loads(Path(vj.write_output(str(folder), log=lambda line: None, config=config)).read_text("utf-8"))[0][1]

    assert track(False) == base.read_text("utf-8")
    assert "Impact" not in track(True) and "Style: Sign,Arial,40," in track(True)


@pytest.mark.parametrize("case", CASES["output_settings"], ids=range(len(CASES["output_settings"])))
def test_other_output_settings_are_another_output(media, tmp_path, case):
    path, folder = video(tmp_path), str(tmp_path / "out")
    vj.begin(folder, path, ss.TRANSCRIBE, ss.load({}))
    vj.change_record(folder, lambda r: r["output"].update(status="muxed", file="ep01.translated.mkv"))
    output = vj.begin(folder, path, ss.TRANSCRIBE, ss.load(case["config"]))["output"]
    assert (output["status"], output["file"]) == (case["status"], "ep01.translated.mkv")


def test_the_languages_of_the_settings():
    assert ss.languages_summary({"output_language": "Korean"}) == "the output language (Korean)"
    assert ss.languages_summary({"video_output_languages": ["Korean", "English"]}) == "Korean, English"
    assert ss.kept_languages({"output_language": "Korean"}, ["Korean"]) == []
    assert ss.kept_languages({}, ["Korean", "English"]) == ["Korean", "English"]
    assert ss.language_choices(["Korean"])[:2] == [("Korean", True), ("English", False)]


@pytest.mark.parametrize("case", CASES["output_again"], ids=range(len(CASES["output_again"])))
def test_other_tracks_or_another_order_is_another_output(media, tmp_path, case):
    path, folder = video(tmp_path), str(tmp_path / "out")

    def begin(names):
        return vj.begin(folder, path, ss.TRANSCRIBE, ss.VideoSettings(languages=names))

    begin(case["before"])
    vj.change_record(folder, lambda r: (r["output"].update(status="muxed", file="ep01.translated.mkv"),
                                        [entry.update(status="done") for entry in r["languages"]]))
    record = begin(case["after"])
    assert (record["output"]["status"], record["output"]["file"]) == (case["status"], "ep01.translated.mkv")
    kept = [entry["status"] for entry in record["languages"] if entry["name"] in case["before"]]
    assert kept and set(kept) == {"done"}


def test_an_edited_file_beside_the_video_is_a_new_source(media, tmp_path):
    path, folder = video(tmp_path), str(tmp_path / "out")
    beside = tmp_path / "ep01.ja.srt"
    choice = ss.SourceChoice("file", path=str(beside))
    settings = ss.VideoSettings(languages=["English"])

    def prepare(text):
        beside.write_text(f"1\n00:00:01,000 --> 00:00:03,000\n{text}\n", "utf-8")
        vj.begin(folder, path, choice, settings)
        source = vj.prepare_source(folder, vm.probe(path), vm.find_sidecars(path))
        return Path(source).read_text("utf-8").split("\n")[2], vj.load_record(folder)["languages"][0]["status"]

    assert prepare("old") == ("old", "pending")
    vj.change_record(folder, lambda r: r["languages"][0].update(status="done"))
    assert prepare("old") == ("old", "done")     # saved again without a change: nothing starts over
    assert prepare("new") == ("new", "pending")
    beside.unlink()
    vj.begin(folder, path, choice, settings)
    with pytest.raises(vm.MediaError, match="ep01.ja.srt is not beside the video any more"):
        vj.prepare_source(folder, vm.probe(path), [])


def test_the_glossary_is_in_the_first_language(tmp_path, monkeypatch):
    import large_env

    folder, source = tmp_path / "out", tmp_path / "out/source/ep01.srt"
    vj.begin(str(folder), video(tmp_path), ss.TRANSCRIBE, ss.VideoSettings(languages=["French", "Korean"]))
    owner = vj.VideoSubtitleMixin()
    owner._video_sources = {os.path.normcase(str(source)): {"folder": str(folder)}}
    # Balanced and Full make it before the translation (_extract_glossary_from_text_file)
    assert owner._video_glossary_language(str(source)) == "French" and owner._video_glossary_language("book.epub") == ""
    # the other modes with the first language's run
    values = {}
    monkeypatch.setattr(large_env, "update_env", values.update)
    glossary = tmp_path / "glossary.csv"
    for name, loaded, wanted in (("French", "", "French"), ("Korean", str(glossary), "French"), ("Korean", "", "Korean")):
        monkeypatch.setenv("MANUAL_GLOSSARY", loaded)
        monkeypatch.setenv("AUTO_GLOSSARY_MODE", "balanced" if loaded else "no_glossary")
        owner._video_language = {"name": name, "first": "French", "first_work": str(folder / "fr"), "source": str(source)}
        owner._apply_video_run_environment()
        assert (values["OUTPUT_LANGUAGE"], values["GLOSSARY_TARGET_LANGUAGE"]) == (name, wanted)


# ---- whole runs ---------------------------------------------------------------------------------------------------

class Server:
    """Transcribes every part to two lines and "translates" by putting the target language in front."""

    def __init__(self):
        self.audio, self.chats, self.refuse, self.pictures = 0, [], 0, []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                status = 200
                if self.path.endswith("/audio/transcriptions"):
                    test.audio += 1
                    if test.refuse:
                        test.refuse -= 1
                        status, data = 400, {"error": {"message": "bad audio"}}
                    else:
                        data = {"segments": [{"start": 1, "end": 2, "text": f"안녕 {test.audio}"},
                                             {"start": 3, "end": 4, "text": "친구"}]}
                elif b"image_url" in body:
                    request = json.loads(body)
                    test.pictures.append(request)
                    reason = "length" if request["model"] == "first-vl" else "stop"
                    url = next(part["image_url"]["url"] for part in request["messages"][-1]["content"] if "image_url" in part)
                    from PIL import Image
                    with Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))) as picture:
                        logo = picture.width == 60 + 2 * subtitle_ocr._MARGIN   # the second line's picture
                    if logo:
                        reason = "stop"   # no text in it, say both entries
                    data = {"id": "x", "object": "chat.completion", "model": "m", "created": 1,
                            "choices": [{"index": 0, "finish_reason": reason,
                                         "message": {"role": "assistant",
                                                     "content": "" if logo else "안녕\nannyeong haseyo"}}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                else:
                    messages = json.loads(body)["messages"]
                    texts = [m["content"] if isinstance(m["content"], str)
                             else "".join(p.get("text", "") for p in m["content"]) for m in messages]
                    language = "KO" if "Korean" in "".join(texts[:-1]) else "EN"
                    test.chats.append(texts)
                    found = re.search(r"\[\s*\{.*\}\s*\]", texts[-1], re.S)
                    rows = json.loads(found.group(0)) if found else []
                    text = json.dumps([{"id": row["id"], "target": f"{language} {row['source']}"} for row in rows],
                                      ensure_ascii=False) if found else (
                        "type,raw_name,translated_name,gender\ncharacter,친구,Chingu,Male")
                    data = {"id": "x", "object": "chat.completion", "model": "m", "created": 1,
                            "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": text}}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_port}/v1"


def _drive(work):
    """Child process: several runs of one selection, written to results.json."""
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    vm.BACKENDS = [FakeMedia()]
    vm.seconds_that_fit = lambda max_bytes: 12.0
    server = Server()
    os.environ.update({"GLOSSARION_HTTP_LOG": "0", "OUTPUT_DIRECTORY": str(work / "outputs"), "OPENAI_API_KEY": "sk-test",
                       "OPENAI_CUSTOM_BASE_URL": server.url, "USE_CUSTOM_OPENAI_ENDPOINT": "1"})
    from headless_owner import HeadlessOwner

    logs, results = [], []

    class Host:
        def log(self, message): logs.append(str(message))
        def emit(self, *args, **kwargs): pass
        def ask(self, *args, **kwargs): return None
        def stop_requested(self): return False

    glossary = work / "names_glossary.csv"
    glossary.write_text("type,raw_name,translated_name,gender\ncharacter,친구,Chingu,Male\n", "utf-8")
    config = {"batch_translation": True, "batch_size": 3, "delay": 0.0, "max_output_tokens": 65536, "output_mode": "vision",
              "output_directory": str(work / "outputs"), "use_custom_openai_endpoint": True, "openai_base_url": server.url,
              "auto_glossary_mode": "off", "enable_auto_glossary": False, "contextual": False, "retry_truncated": False,
              "enable_streaming": False, "output_language": "English",
              "video_subtitle_ask_again": False, "video_subtitle_source": "existing", "video_transcribe_backend": "api",
              "video_output_languages": ["English", "Korean"], "use_transcription_keys": True,
              "transcription_keys": [{"api_key": "sk-t", "model": "whisper", "use_individual_endpoint": True,
                                      "azure_endpoint": server.url, "enabled": True}]}
    owner = HeadlessOwner(config, host=Host(), api_key="sk-test", model="gpt-4o-mini")
    speech, track = video(work), video(work, "ep02.mp4", WITH_TRACK)
    (work / "ep03.txt").write_text("not a video", "utf-8")
    files = [speech, track]

    def run(name, stop_at="", names=str(glossary)):
        logs.clear()
        before = server.audio, len(server.chats)
        request = owner._prepare_translation_run(list(files))
        owner.batch_translation_var, owner.batch_size_var = True, 3
        owner.manual_glossary_path, owner.manual_glossary_manually_loaded = names, bool(names)
        process = owner._process_text_file

        def process_file(path):
            if owner._video_language["name"] == stop_at:
                owner.stop_requested = True
            return process(path)

        owner._process_text_file = process_file
        result = owner._translation_worker(request)
        del owner._process_text_file
        found = {}
        for path in sorted((work / "outputs").glob("*/*.*")):
            if path.suffix != ".json" and path.is_file():
                found[path.relative_to(work / "outputs").as_posix()] = path.read_text("utf-8")
        results.append({"name": name, "result": result, "audio": server.audio - before[0],
                        "chats": server.chats[before[1]:], "files": found, "selected": list(owner.selected_files),
                        "records": {n: vj.load_record(str(work / "outputs" / n)) for n in ("ep01", "ep02")},
                        "mode": owner._active_translation_output_mode(), "logs": list(logs)})

    server.refuse = 1
    run("a part fails")
    run("stopped before the second language", "Korean")
    run("finished")
    run("nothing left")
    vj.retranslate_language(str(work / "outputs/ep02"), "ko", owner.config)
    vj.retranscribe_parts(str(work / "outputs/ep01"), [1], owner.config)
    run("again")
    # only another language than the main one, and the glossary is made by the run
    files[:] = [video(work, "ep04.mkv", WITH_TRACK)]
    owner.config.update(video_output_languages=["French"], auto_glossary_mode="balanced", enable_auto_glossary=True,
                        glossary_target_language="English")
    owner.auto_glossary_mode_var = "balanced"
    run("a glossary for French", names=None)
    # the place of the German file is taken: the language failed, the run goes on
    owner.config.update(video_output_languages=["German", "French"])
    (work / "outputs/ep04/ep04.de.srt").mkdir()
    run("a file that cannot be written", names=None)
    results[-1]["records"] = vj.load_record(str(work / "outputs/ep04"))
    # picture subtitles, read by the third entry of Vision Keys (the first one's answers are cut off, the second
    # one's model can't read pictures)
    files[:] = [video(work, "ep05.mkv", WITH_PICTURES)]
    owner.config.update(video_output_languages=["English"], auto_glossary_mode="off", enable_auto_glossary=False,
                        video_ocr_model="pool", video_ocr_workers=2, video_ocr_system_prompt="Read the picture.",
                        video_ocr_user_prompt="Only the text.", use_qa_scan_keys=True, qa_scan_keys=[
                            {"api_key": "sk-v", "model": model, "use_individual_endpoint": True,
                             "azure_endpoint": server.url, "enabled": True} for model in ("first-vl", "deepseek-chat", "second-vl")])
    owner.auto_glossary_mode_var = "off"
    run("pictures", names=None)
    results[-1]["records"] = vj.load_record(str(work / "outputs/ep05"))
    results[-1]["pictures"] = server.pictures
    (work / "results.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    os._exit(0)


def test_whole_runs(tmp_path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "GLOSSARION_LIBRARY_DIR", "GLOSSARION_DATA_DIR"):
        env[name] = str(tmp_path)
    work = tmp_path / "work"
    done = subprocess.run([sys.executable, __file__, str(work)], env=env, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=600)
    assert (work / "results.json").exists(), (done.stdout + done.stderr)[-3000:]
    failed, stopped, finished, idle, again, french, blocked, pictures = json.loads(
        (work / "results.json").read_text("utf-8"))
    for run in (failed, stopped, finished, idle, again):   # the selection and the output mode are the user's again
        assert [Path(path).name for path in run["selected"]] == ["ep01.mkv", "ep02.mp4"] and run["mode"] == "vision"

    # one of two parts failed: that video waits, the other one is translated and written
    assert failed["result"] is True and failed["audio"] == 2
    assert [part["status"] for part in failed["records"]["ep01"]["parts"]].count("done") == 1
    assert json.loads(failed["files"]["ep02/ep02.translated.mp4"]) == [
        ["English", "1\n00:00:01,000 --> 00:00:03,000\nEN 안녕 친구\n"],
        ["Korean", "1\n00:00:01,000 --> 00:00:03,000\nKO 안녕 친구\n"]]
    assert all("Chingu" in "".join(chat) for chat in failed["chats"])   # both languages use the loaded glossary

    # only the missing part is sent; Stop at the second language keeps the first
    assert stopped["result"] is False and stopped["audio"] == 1
    assert [entry["status"] for entry in stopped["records"]["ep01"]["languages"]] == ["done", "pending"]
    assert "ep01/ep01.en.srt" in stopped["files"] and "ep01/ep01.translated.mkv" not in stopped["files"]

    assert finished["result"] is True and finished["audio"] == 0
    assert len(finished["chats"]) == 1 and "Korean" in finished["chats"][0][0]
    tracks = json.loads(finished["files"]["ep01/ep01.translated.mkv"])
    assert [language for language, _text in tracks] == ["English", "Korean"]
    assert tracks[0][1].count("EN 안녕") == 2 and "00:00:09,500 --> 00:00:10,500" in tracks[0][1]
    assert finished["files"]["ep01/ep01.original.srt"].count("친구") == 2

    assert idle["result"] is True and idle["audio"] == 0 and idle["chats"] == []

    assert again["result"] is True and again["audio"] == 1
    assert len(again["chats"]) == 3   # both languages of the changed transcript, one of the other video
    assert [entry["status"] for entry in again["records"]["ep01"]["languages"]] == ["done", "done"]

    assert french["result"] is True and "ep04/ep04.fr.srt" in french["files"]
    glossary, *_rest = french["chats"]
    assert "raw_name" in glossary[0] and "French" in glossary[0] and "English" not in glossary[0]

    german, french = blocked["records"]["languages"]
    assert blocked["result"] is False and (german["status"], french["status"]) == ("failed", "done")
    assert "ep04.de.srt" in german["error"] and any(line.startswith("❌ German: ") for line in blocked["logs"])

    assert pictures["result"] is True and pictures["records"]["source"]["state"] == "read", pictures["logs"]
    assert pictures["files"]["ep05/ep05.en.srt"].count("EN 안녕\n") == 2   # without the reading below it
    assert [(p["start"], p["status"], bool(p["text"])) for p in pictures["records"]["pictures"]] == [
        (1000, "done", True), (4000, "done", False), (8000, "done", True)]   # one without text is read too
    assert {request["model"] for request in pictures["pictures"]} == {"first-vl", "second-vl"}   # deepseek has no eyes
    for request in pictures["pictures"]:   # the two prompts of the settings and the picture, nothing else
        system, user = request["messages"]
        assert system == {"role": "system", "content": "Read the picture."}
        assert [part.get("text") for part in user["content"] if part["type"] == "text"] == ["Only the text."]
        assert [part["type"] for part in user["content"]].count("image_url") == 1


if __name__ == "__main__":
    _drive(Path(sys.argv[1]))