"""video_media and ffmpeg_deps: the cases shared with Rust (fixtures/video_media_cases.json), the pins, the ``ffmpeg``
runtime package, Stop, and both back ends (the real programs; PyAV, which phones use) on generated videos."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import ffmpeg_deps  # noqa: E402
import runtime_packages as rp  # noqa: E402
import video_media as vm  # noqa: E402

with open(os.path.join(ROOT, "tests", "fixtures", "video_media_cases.json"), encoding="utf-8") as _stream:
    CASES = json.load(_stream)
PROBES = {case["name"]: case for case in CASES["probes"]}
#: Read at import: other test files of a long pytest run clear the GLOSSARION_ variables.
DOWNLOAD_FFMPEG = os.environ.get("GLOSSARION_FFMPEG_E2E") == "1"


def named(cases):
    return [pytest.param(case, id=str(case.get("name") or case.get("video") or index))
            for index, case in enumerate(cases)]


# ---- shared cases -------------------------------------------------------------------------------------------------

def test_languages():
    assert [[row[0], row[1], row[2]] for row in vm.LANGUAGES] == CASES["languages"]
    for code, iso, name in CASES["languages"]:
        assert vm.language_code(code) == vm.language_code(iso) == vm.language_code(name) == code
        assert vm.iso639_2(name) == iso
    for value, code in CASES["language_codes"]:
        assert vm.language_code(value) == code, value
    assert vm.iso639_2("") == vm.iso639_2(None) == "und"


def test_every_target_language_has_a_code():
    from language_options import TARGET_LANGUAGES
    assert [name for name in TARGET_LANGUAGES if not vm.language_code(name)] == []


@pytest.mark.parametrize("case", named(CASES["probes"]))
def test_probe_and_preselection(case):
    info = vm.parse_probe(case["json"], case["name"])
    assert (info.duration, info.has_video) == (case["duration"], case["has_video"])
    assert [{"index": s.index, "kind": s.kind, "codec": s.codec, "position": s.position, "language": s.language,
             "title": s.title, "flags": list(s.flags), "filename": s.filename, "mimetype": s.mimetype,
             "sample_format": s.sample_format,
             "text": s.is_text, "picture": s.is_picture, "cover": s.is_cover} for s in info.streams] == case["streams"]
    for language, index in case["audio"].items():
        track = vm.pick_audio(info, language)
        assert (track.index if track else None) == index
    for language, index in case["subtitle"].items():
        picked = vm.pick_subtitle(vm.subtitle_sources(info), language)
        assert (picked.stream.index if picked else None) == index


@pytest.mark.parametrize("case", named(CASES["sidecars"]))
def test_sidecar_files(case, tmp_path):
    for name in case["files"]:
        (tmp_path / name).write_text("", encoding="utf-8")
    found = vm.find_sidecars(str(tmp_path / case["video"]))
    assert [{"file": os.path.basename(s.path), "codec": s.codec, "language": s.language, "title": s.title,
             "forced": s.forced, "default": s.default, "partial": s.partial} for s in found] == case["found"]
    for language, name in case["picked"].items():
        assert os.path.basename(vm.pick_subtitle(found, language).path) == name


@pytest.mark.parametrize("case", named(CASES["picture_times"]))
def test_when_a_picture_is_shown(case):
    assert [list(row) for row in vm.picture_times(case["frames"], case["start"], case["duration"])] == case["pictures"]


def test_silences_and_parts():
    for case in CASES["silences"]:
        assert [list(s) for s in vm.parse_silences(case["text"], case["duration"])] == case["expected"]
    for case in CASES["parts"]:
        parts = vm.plan_parts(case["duration"], case["silences"], case["max"])
        assert [[p.start, p.end] for p in parts] == case["expected"]
        assert all(p.end - p.start <= case["max"] for p in parts) and [p.index for p in parts] == list(range(len(parts)))
    for max_bytes, seconds in CASES["fits"]:
        assert vm.seconds_that_fit(max_bytes) == seconds


@pytest.mark.parametrize("case", named(CASES["mux"]))
def test_mux_command(case, tmp_path):
    at = lambda name: str(tmp_path / name)
    info = vm.parse_probe(PROBES[case["probe"]]["json"], at(case["file"]))
    tracks = [vm.MuxTrack(at(path), language, title) for path, language, title in case["tracks"]]
    command = vm.mux_command(info, tracks, at("out.partial"), case["container"], [at(f) for f in case["fonts"]],
                             at("covers"))
    assert command.args == [os.path.join(str(tmp_path), *a[2:].split("/")) if a.startswith("@/") else a
                            for a in case["args"]]
    assert [[stream.index, name] for stream, name in command.covers] == case["covers"]
    assert [stream.index for stream in command.dropped] == case["dropped"]
    assert vm.output_name(info, case["container"]) == case["output"]
    assert vm.style_warning(info, case["container"]) == (vm.STYLE_WARNING if case["warns"] else "")


# ---- the interface ------------------------------------------------------------------------------------------------

def write_wav(path, seconds, rate=vm.SAMPLE_RATE):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x01\x02" * int(seconds * rate))
    return str(path)


class FakeBackend(vm.MediaBackend):
    """What an in-process back end has to provide."""

    name = "fake"

    def __init__(self, fail=None):
        self.fail, self.calls = fail, []

    def available(self):
        return True

    def _write(self, what, out):
        self.calls.append(what)
        with open(out, "wb") as stream:
            stream.write(b"half")
        if self.fail:
            raise self.fail

    def probe(self, path, cancel=None):
        return vm.parse_probe(PROBES["mkv"]["json"], path)

    def extract_subtitle(self, path, stream, extension, out, cancel=None):
        self._write(("subtitle", stream.index, extension), out)

    def extract_pictures(self, info, stream, folder, cancel=None):
        self._write(("pictures", stream.index), os.path.join(folder, "track.mks"))
        return []

    def extract_audio(self, path, stream, out, cancel=None):
        self._write(("audio", stream.index), out)

    def detect_silences(self, path, noise_db, min_seconds, cancel=None):
        return [(2.0, 3.0), (5.0, 6.0)]

    def mux(self, info, tracks, out, container="same", fonts=(), cancel=None):
        self._write(("mux", container, len(tracks)), out)
        return vm.mux_command(info, tracks, out, container, fonts).dropped


@pytest.fixture
def fake(monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(vm, "BACKENDS", [backend])
    return backend


def test_operations_go_through_the_backend_and_write_whole_files(fake, tmp_path):
    (tmp_path / "ep01.mkv").write_bytes(b"video")
    (tmp_path / "en.srt").write_text("1", encoding="utf-8")
    info = vm.probe(str(tmp_path / "ep01.mkv"))
    out = tmp_path / "out" / "ep01"
    assert vm.extract_subtitle(info, info.subtitles[2], str(out)) == str(out) + ".ass"
    assert vm.extract_subtitle(info, info.subtitles[1], str(out)) == str(out) + ".srt"
    vm.extract_audio(info, str(out) + ".wav")
    lines = []
    vm.mux(info, [vm.MuxTrack(str(tmp_path / "en.srt"), "English")], str(out) + ".mkv", "mkv", log=lines.append)
    assert fake.calls == [("subtitle", 6, ".ass"), ("subtitle", 5, ".srt"), ("audio", 1), ("mux", "mkv", 1)]
    assert sorted(os.listdir(tmp_path / "out")) == ["ep01.ass", "ep01.mkv", "ep01.srt", "ep01.wav"]
    assert lines == ["Track 11 (attachment) cannot be kept in MKV, so it is left out."]


def test_a_picture_that_did_not_come_out_is_said(fake, tmp_path, monkeypatch):
    from PIL import Image

    def extract(info, stream, folder, cancel=None):
        Image.new("RGBA", (20, 10), (255, 255, 255, 255)).save(os.path.join(folder, "1000.png"))
        return [(1000, 2000, 1000), (3000, 4000, 3000)]

    monkeypatch.setattr(fake, "extract_pictures", extract)
    track, lines = vm.Stream(index=9, position=9, kind="subtitle", codec="dvd_subtitle"), []
    pictures = vm.extract_pictures(vm.MediaInfo("ep01.mkv"), track, str(tmp_path / "pictures"), log=lines.append)
    assert [(p.start, p.end) for p in pictures] == [(1000, 2000)]
    assert lines == ["⚠️ 1 of 2 subtitle pictures did not come out of ep01.mkv; their lines are missing."]


@pytest.mark.parametrize("error", [vm.MediaError("disk full"), vm.MediaCancelled(vm.ERR_STOPPED)])
def test_nothing_half_written_stays(fake, tmp_path, error):
    fake.fail = error
    (tmp_path / "ep01.mkv").write_bytes(b"video")
    (tmp_path / "keep.wav").write_bytes(b"old")
    info = vm.probe(str(tmp_path / "ep01.mkv"))
    track = vm.Stream(index=9, position=9, kind="subtitle", codec="dvd_subtitle")
    for call in (lambda: vm.extract_audio(info, str(tmp_path / "keep.wav")),
                 lambda: vm.extract_pictures(info, track, str(tmp_path / "pictures")),
                 lambda: vm.extract_subtitle(info, info.subtitles[1], str(tmp_path / "x")),
                 lambda: vm.mux(info, [], str(tmp_path / "y.mkv"))):
        with pytest.raises(type(error)):
            call()
    assert sorted(os.listdir(tmp_path)) == ["ep01.mkv", "keep.wav"]
    assert (tmp_path / "keep.wav").read_bytes() == b"old"


def test_refusals(fake, tmp_path):
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"video")
    info = vm.probe(str(video))
    with pytest.raises(vm.MediaError, match="would replace ep01.mkv"):
        vm.mux(info, [], str(video))
    with pytest.raises(vm.MediaError, match="use SRT, ASS or VTT"):
        vm.mux(info, [vm.MuxTrack("a.lrc")], str(tmp_path / "out.mkv"))
    with pytest.raises(vm.MediaError, match="no text to extract .hdmv_pgs_subtitle."):
        vm.extract_subtitle(info, info.subtitles[3], str(tmp_path / "x"))
    with pytest.raises(vm.MediaError, match="silent.mp4 has no audio track"):
        vm.extract_audio(vm.MediaInfo("silent.mp4"), str(tmp_path / "x.wav"))
    assert fake.calls == [] and video.read_bytes() == b"video"


def test_audio_is_cut_at_silences_into_parts_that_fit(fake, tmp_path):
    whole = write_wav(tmp_path / "audio.wav", 8)
    limit = vm.WAV_HEADER + 4 * vm.BYTES_PER_SECOND
    parts = vm.split_audio(whole, str(tmp_path / "parts"), limit)
    assert [(p.start, p.end, os.path.basename(path)) for p, path in parts] == [
        (0.0, 2.5, "part_001.wav"), (2.5, 5.5, "part_002.wav"), (5.5, 8.0, "part_003.wav")]
    assert [vm.wav_seconds(path) for _part, path in parts] == [2.5, 3.0, 2.5]
    assert all(os.path.getsize(path) <= limit for _part, path in parts)
    # one that fits is used as it is
    assert [path for _part, path in vm.split_audio(whole, str(tmp_path / "none"), 10**9)] == [whole]
    assert not (tmp_path / "none").exists()
    with pytest.raises(vm.MediaCancelled):
        vm.split_audio(whole, str(tmp_path / "stopped"), limit, cancel=lambda: True)


@pytest.mark.parametrize("limit", [25 * 1024 * 1024, 25_000_000, 20 * 1024 * 1024])
def test_no_part_is_over_the_upload_limit(fake, tmp_path, limit):
    """No silence near the limit, and a limit that is not a whole number of milliseconds."""
    whole = write_wav(tmp_path / "audio.wav", 900)
    parts = vm.split_audio(whole, str(tmp_path / "parts"), limit)
    sizes = [os.path.getsize(path) for _part, path in parts]
    assert len(sizes) == 2 and limit - 100 < sizes[0] <= limit
    assert sum(size - vm.WAV_HEADER for size in sizes) == os.path.getsize(whole) - vm.WAV_HEADER   # nothing lost


def flet_run(monkeypatch, platform):
    """The variables ``runtime_bootstrap.env_contract`` sets in every Flet run."""
    monkeypatch.setenv("GLOSSARION_MOBILE", "1")
    monkeypatch.setenv("GLOSSARION_NO_PROCESSES", "1")
    monkeypatch.setenv("GLOSSARION_PLATFORM", platform)


def test_without_a_backend_the_package_is_named(monkeypatch):
    monkeypatch.setattr(vm.FfmpegBackend, "tool", staticmethod(lambda name: ""))
    with pytest.raises(vm.MediaToolsMissing, match="Video subtitles"):
        vm.probe("ep01.mkv")


def test_flet_mini_on_a_computer_runs_ffmpeg_and_a_phone_does_not(monkeypatch):
    monkeypatch.setattr(vm.FfmpegBackend, "tool", staticmethod(lambda name: sys.executable))
    assert vm.FfmpegBackend().available()
    flet_run(monkeypatch, "desktop")
    assert vm.FfmpegBackend().available() and vm.backend().name == "ffmpeg"
    assert vm._run([sys.executable, "-c", "print(1)"])[:2] == (0, b"1" + os.linesep.encode())
    for phone in ("android", "ios"):   # whatever is on PATH
        flet_run(monkeypatch, phone)
        assert not vm.FfmpegBackend().available()
        with pytest.raises(vm.MediaToolsMissing):
            vm._run([sys.executable, "-c", "pass"])


def test_stop_kills_the_running_program(tmp_path):
    started, stop = tmp_path / "pid", threading.Event()
    code = f"import os, time; open({str(started)!r}, 'w').write(str(os.getpid())); time.sleep(60)"

    def press_stop():
        while not (started.exists() and started.read_text()):
            time.sleep(0.02)
        stop.set()

    threading.Thread(target=press_stop, daemon=True).start()
    begin = time.monotonic()
    with pytest.raises(vm.MediaCancelled):
        vm._run([sys.executable, "-c", code], stop)
    assert time.monotonic() - begin < 30
    pid = int(started.read_text())
    if os.name == "nt":
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        assert str(pid) not in listing
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    # a report longer than a pipe holds does not block the program
    exit_code, out, err = vm._run([sys.executable, "-c", "import sys; sys.stderr.write('x' * 300000); print('ok')"])
    assert (exit_code, out.strip(), len(err)) == (0, b"ok", 300000)


# ---- the pins and the package -------------------------------------------------------------------------------------

def test_python_and_rust_pin_the_same_programs():
    path = os.path.join(ROOT, "rust", "engine", "crates", "glossarion-translator", "src", "ffmpeg_deps.rs")
    with open(path, encoding="utf-8") as stream:
        source = stream.read()
    pattern = (r'FfmpegAsset \{\s*tool: "(\w+)",\s*os: "(\w+)",\s*arch: "(\w+)",\s*archive: "([\w.-]+)",\s*size: ([\d_]+),'
               r'\s*sha256: "(\w+)",\s*binary_size: ([\d_]+),\s*binary_sha256: "(\w+)",\s*\}')
    rust = {(t, o, a, f, int(s), h, int(bs), bh) for t, o, a, f, s, h, bs, bh in re.findall(pattern, source)}
    python = {(a.tool, a.os, a.arch, a.archive, a.size, a.sha256, a.binary_size, a.binary_sha256)
              for a in ffmpeg_deps.ASSETS}
    assert rust == python and len(python) == 10
    assert f'VERSION: &str = "{ffmpeg_deps.VERSION}"' in source
    assert f"{ffmpeg_deps.RELEASE_BASE}/{ffmpeg_deps.RELEASE_TAG}" in source


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A package folder and two small "programs" on a loopback server, pinned for this computer."""
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    served = tmp_path / "served"
    served.mkdir()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args):
            super().__init__(*args, directory=str(served))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    here = ffmpeg_deps.current_platform()
    assets = []
    for tool in ffmpeg_deps.TOOLS:
        program = tool.encode() * 1000
        archive = gzip.compress(program)
        (served / f"{tool}.gz").write_bytes(archive)
        assets.append(ffmpeg_deps.Asset(tool, *here, f"{tool}.gz", len(archive), hashlib.sha256(archive).hexdigest(),
                                        len(program), hashlib.sha256(program).hexdigest()))
    monkeypatch.setattr(ffmpeg_deps, "ASSETS", tuple(assets))
    monkeypatch.setattr(ffmpeg_deps, "RELEASE_BASE", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setattr(ffmpeg_deps, "RELEASE_TAG", ".")
    monkeypatch.setenv(rp.PACKAGES_DIR_ENV, str(tmp_path / "packages"))
    yield assets
    server.shutdown()
    server.server_close()


def test_the_package_installs_and_removes_like_the_others(package):
    before = rp.status("ffmpeg")
    assert (before.state, before.installable, before.size) == ("missing", True, sum(a.size for a in package))
    assert ffmpeg_deps.tool_path("ffmpeg") == ""
    result = rp.install(["ffmpeg"])   # no manifest: the pins are in the app
    assert result.installed == ["ffmpeg"] and not result.restart_required
    after = rp.status("ffmpeg")
    assert (after.state, after.removable, after.outdated) == ("installed", True, False)
    for tool in ffmpeg_deps.TOOLS:
        path = ffmpeg_deps.tool_path(tool)
        with open(path, "rb") as stream:
            assert stream.read() == tool.encode() * 1000
        assert os.name == "nt" or os.access(path, os.X_OK)
        assert vm.FfmpegBackend.tool(tool) == path   # before one on PATH
    folder = rp.package_dir("ffmpeg")
    assert folder not in sys.path and "ffmpeg" not in rp._ACTIVE
    rp.remove(["ffmpeg"])
    assert rp.status("ffmpeg").state == "missing" and not os.path.exists(folder)


def test_a_run_installs_the_package_by_itself(package, monkeypatch, tmp_path):
    monkeypatch.setattr(vm.shutil, "which", lambda name: None)
    lines = []
    with pytest.raises(vm.MediaCancelled):
        vm.install_tools(lines.append, lambda: True)
    assert not vm.FfmpegBackend().available()
    # another package download is waited for
    rp._BUSY.acquire()
    threading.Timer(0.3, rp._BUSY.release).start()
    lines.clear()
    vm.install_tools(lines.append)
    assert vm.FfmpegBackend().available() and "Video subtitles (ffmpeg)" in lines[0] and "installed" in lines[-1]
    lines.clear()
    vm.install_tools(lines.append)   # it is there now
    assert lines == []
    rp.remove(["ffmpeg"])
    monkeypatch.setattr(ffmpeg_deps, "RELEASE_BASE", "http://127.0.0.1:9")
    if os.path.isdir(os.path.join(rp.packages_dir(), rp.DOWNLOADS_DIRNAME)):
        shutil.rmtree(os.path.join(rp.packages_dir(), rp.DOWNLOADS_DIRNAME))
    with pytest.raises(vm.MediaToolsMissing, match="could not be installed"):
        vm.install_tools(lines.append)
    flet_run(monkeypatch, "android")   # nothing is downloaded on a phone
    lines.clear()
    vm.install_tools(lines.append)
    assert lines == []


def test_a_changed_program_is_not_installed(package, monkeypatch):
    wrong = ffmpeg_deps.Asset(**{**package[1].__dict__, "binary_sha256": "0" * 64})
    monkeypatch.setattr(ffmpeg_deps, "ASSETS", (package[0], wrong))
    with pytest.raises(rp.PackageError, match="ffprobe.gz"):
        rp.install(["ffmpeg"])
    assert rp.status("ffmpeg").state == "missing" and ffmpeg_deps.tool_path("ffmpeg") == ""


def test_a_new_pin_offers_an_update_and_no_build_means_not_available(package, monkeypatch):
    rp.install(["ffmpeg"])
    newer = [ffmpeg_deps.Asset(**{**a.__dict__, "sha256": "1" * 64}) for a in package]
    monkeypatch.setattr(ffmpeg_deps, "ASSETS", tuple(newer))
    assert rp.status("ffmpeg").outdated and rp.status("ffmpeg").installable
    rp.remove(["ffmpeg"])
    monkeypatch.setattr(ffmpeg_deps, "current_platform", lambda: ("windows", "aarch64"))
    assert rp.status("ffmpeg").state == "unavailable"
    with pytest.raises(rp.PackageUnavailable):
        rp.install(["ffmpeg"])


# ---- the real programs --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ff(tmp_path_factory):
    """The real back end: the programs already here, or (GLOSSARION_FFMPEG_E2E=1, as in CI) the package installed
    into a temporary folder."""
    backend = vm.FfmpegBackend()
    previous = os.environ.get(rp.PACKAGES_DIR_ENV)
    if not backend.available():
        if not DOWNLOAD_FFMPEG:
            pytest.skip("ffmpeg is not installed (set GLOSSARION_FFMPEG_E2E=1 to download it)")
        os.environ[rp.PACKAGES_DIR_ENV] = str(tmp_path_factory.mktemp("packages"))
        rp.install(["ffmpeg"])
    yield backend
    if previous is None:
        os.environ.pop(rp.PACKAGES_DIR_ENV, None)
    else:
        os.environ[rp.PACKAGES_DIR_ENV] = previous


@pytest.fixture(params=["ffmpeg", "PyAV"])
def engine(request, ff, monkeypatch):
    """The real tests run once per back end; PyAV (``pip install av``) stands in for the phones' build."""
    if request.param == "ffmpeg":
        monkeypatch.setattr(vm, "BACKENDS", [ff])
        return ff
    pytest.importorskip("av")
    backend = vm.AvBackend()
    monkeypatch.setattr(vm, "BACKENDS", [backend])
    monkeypatch.setattr(backend, "available", lambda: True)
    return backend


def needs_our_pyav(engine):
    """What only the phones' build can do (mobile/ci/wheels/recipes/av/patches/glossarion.patch)."""
    if engine.name == "PyAV":
        from av.subtitles.subtitle import BitmapSubtitle
        if not hasattr(BitmapSubtitle, "palette"):
            pytest.skip("this PyAV does not give the colours of picture subtitles")


SRT = "1\n00:00:00,500 --> 00:00:01,500\nHello <i>there</i>\n\n2\n00:00:02,000 --> 00:00:03,000\nBye\n"
ASS = ("[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, "
       "SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
       "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Fancy,Comic Test,30,"
       "&H0000FFFF,&H0,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,8,10,10,10,1\n\n[Events]\nFormat: Layer, Start, End, Style, "
       "Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:00.50,0:00:01.50,Fancy,,0,0,0,,Styled line\n")


@pytest.fixture(scope="module")
def media(ff, tmp_path_factory):
    """Generated files: an MKV (ASS + SRT tracks, font, cover, late audio), an MP4 (mov_text, chapters, timecode,
    cover), an AVI with B-frames and an MP3 with a cover."""
    folder = tmp_path_factory.mktemp("media")
    at = lambda name: str(folder / name)
    (folder / "a.srt").write_text(SRT, encoding="utf-8")
    (folder / "a.ass").write_text(ASS, encoding="utf-8")
    (folder / "Font.ttf").write_bytes(b"\x00\x01\x00\x00" + b"font" * 50)
    (folder / "chapters.txt").write_text(
        ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=2000\ntitle=One\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=2000\nEND=4000\ntitle=Two\n", encoding="utf-8")
    run = lambda *args: ff._ffmpeg(list(args), "test")
    picture = ["-f", "lavfi", "-i", "testsrc=duration=4:size=160x120:rate=24"]
    # 1.5 s of tone, 1 s of silence, 1.5 s of tone
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=4,volume='if(between(t,1.5,2.5),0,1)':eval=frame"]
    run("-f", "lavfi", "-i", "testsrc=duration=0.1:size=64x64:rate=24", "-frames:v", "1", "-update", "1", at("cover.jpg"))
    run(*picture, *tone, "-i", at("a.ass"), "-i", at("a.srt"), "-map", "0", "-map", "1", "-map", "2", "-map", "3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-c:s", "copy", "-metadata:s:a:0", "language=jpn",
        "-metadata:s:s:0", "language=jpn", "-disposition:s:0", "default", "-metadata:s:s:1", "language=eng",
        "-disposition:s:1", "forced", "-attach", at("cover.jpg"), "-metadata:s:t:0", "mimetype=image/jpeg",
        "-metadata:s:t:0", "filename=cover.jpg", "-attach", at("Font.ttf"), "-metadata:s:t:1",
        "mimetype=application/x-truetype-font", "-metadata:s:t:1", "filename=Old.ttf", at("in.mkv"))
    run("-i", at("in.mkv"), "-i", at("chapters.txt"), "-i", at("cover.jpg"), "-map", "0:v:0", "-map", "0:a", "-map",
        "0:s:1", "-map", "2", "-map_metadata", "1", "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
        "-disposition:v:1", "attached_pic", "-timecode", "01:00:00:00", at("in.mp4"))
    run(*picture, *tone, "-c:v", "mpeg4", "-bf", "2", "-c:a", "mp3", at("in.avi"))
    run(*tone, "-i", at("cover.jpg"), "-map", "0", "-map", "1", "-c:a", "mp3", "-c:v", "copy", "-disposition:v:0",
        "attached_pic", at("in.mp3"))
    run("-itsoffset", "1.5", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", *picture, "-map", "1", "-map", "0",
        "-c:v", "libx264", "-c:a", "aac", at("late.mkv"))
    return folder


def tracks_of(info):
    return [(s.kind, s.codec, s.language, "default" in s.flags) for s in info.streams]


def test_real_versions(ff, monkeypatch):
    lines = ff.versions()
    assert lines[0].startswith("ffmpeg ") and lines[1].startswith("ffprobe ")
    flet_run(monkeypatch, "desktop")   # the package's self-test in Flet Mini
    assert ff.versions() == lines


def test_real_mkv_keeps_everything_and_gets_the_new_tracks_first(engine, media, tmp_path):
    info = vm.probe(str(media / "in.mkv"))
    out = str(tmp_path / vm.output_name(info))
    vm.mux(info, [vm.MuxTrack(str(media / "a.ass"), "English"), vm.MuxTrack(str(media / "a.srt"), "Spanish")], out,
           fonts=[str(media / "Font.ttf")])
    made = vm.probe(out)
    assert [(s.codec, s.language, s.title, sorted(s.flags)) for s in made.subtitles] == [
        ("ass", "en", "English (Glossarion)", ["default"]), ("subrip", "es", "Spanish (Glossarion)", []),
        ("ass", "ja", "", []), ("subrip", "en", "", ["forced"])]
    assert [s.codec for s in made.of("video") + made.audio] == ["h264", "aac"]
    assert [(s.kind, s.filename) for s in made.streams if s.filename] == [
        ("attachment", "Old.ttf"), ("video", "cover.jpg"), ("attachment", "Font.ttf")]
    assert [s.is_cover for s in made.streams if s.filename == "cover.jpg"] == [True]
    assert abs(made.duration - info.duration) < 0.2
    assert os.listdir(tmp_path) == ["in.translated.mkv"]
    # the ASS track comes back with its style
    text = open(vm.extract_subtitle(made, made.subtitles[0], str(tmp_path / "back")), encoding="utf-8").read()
    assert "Style: Fancy,Comic Test,30" in text and "Styled line" in text


def test_real_mp4_same_container_and_mkv(engine, media, tmp_path):
    info = vm.probe(str(media / "in.mp4"))
    assert {"video", "audio", "subtitle", "data"} == {s.kind for s in info.streams}   # chapter / timecode data tracks
    new = [vm.MuxTrack(str(media / "a.ass"), "Korean")]
    same = str(tmp_path / vm.output_name(info, "same"))
    vm.mux(info, new, same, "same")
    made = vm.probe(same)
    assert [(s.codec, s.language, s.title, "default" in s.flags) for s in made.subtitles] == [
        ("mov_text", "ko", "Korean (Glossarion)", True), ("mov_text", "en", "", False)]
    assert [s.codec for s in made.streams if s.is_cover] == ["mjpeg"] and len(made.of("video")) == 1
    srt = open(vm.extract_subtitle(made, made.subtitles[1], str(tmp_path / "back")), encoding="utf-8").read()
    assert "Hello <i>there</i>" in srt
    mkv = str(tmp_path / vm.output_name(info, "mkv"))
    vm.mux(info, new, mkv, "mkv", fonts=[str(media / "Font.ttf")])
    made = vm.probe(mkv)
    assert [(s.codec, s.language) for s in made.subtitles] == [("ass", "ko"), ("subrip", "en")]
    assert [s.codec for s in made.streams if s.is_cover] == ["mjpeg"]


def test_real_styled_vtt(engine, media, tmp_path):
    """Some ffmpeg builds (6.1 on Windows) find no line in a VTT file with a STYLE block, newer ones do; no VTT track keeps
    the look. The ASS track made from it keeps both."""
    import subtitle_style as st

    style = "Style: Mine,Comic Test,70,&H0000FFFF,&H000000FF,&H00000000,&H80000000,-1"
    vtt = st.convert(SRT, ".srt", "vtt", style, False)[0]
    assert "Comic Test" in vtt
    (tmp_path / "a.vtt").write_text(vtt, encoding="utf-8")
    (tmp_path / "a.ass").write_text(st.video_track(vtt, style), encoding="utf-8")
    info = vm.probe(str(media / "in.mkv"))
    for name, codec, kept in (("a.vtt", "webvtt", False), ("a.ass", "ass", True)):
        made = vm.probe(vm.mux(info, [vm.MuxTrack(str(tmp_path / name), "English")], str(tmp_path / f"{codec}.mkv")))
        assert made.subtitles[0].codec == codec
        back = Path(vm.extract_subtitle(made, made.subtitles[0], str(tmp_path / f"{codec}_back"))).read_text("utf-8")
        assert ("Comic Test" in back) is kept
        assert "there" in back or not kept


def test_real_avi_and_audio_files(engine, media, tmp_path):
    new = [vm.MuxTrack(str(media / "a.srt"), "English")]
    avi = vm.probe(str(media / "in.avi"))
    vm.mux(avi, new, str(tmp_path / vm.output_name(avi)))
    assert tracks_of(vm.probe(str(tmp_path / "in.translated.mkv"))) == [
        ("video", "mpeg4", "", False), ("audio", "mp3", "", False), ("subtitle", "subrip", "en", True)]
    song = vm.probe(str(media / "in.mp3"))
    assert not song.has_video
    vm.mux(song, new, str(tmp_path / vm.output_name(song)))
    made = vm.probe(str(tmp_path / "in.translated.mka"))
    assert not made.has_video and [s.codec for s in made.streams] == ["mp3", "subrip", "mjpeg"]
    assert sorted(os.listdir(tmp_path)) == ["in.translated.mka", "in.translated.mkv"]


def test_real_tracks_the_output_cannot_hold(engine, ff, media, tmp_path):
    at = lambda name: str(tmp_path / name)
    new = [vm.MuxTrack(str(media / "a.srt"), "English")]
    # Blu-ray LPCM (16 and 24 bits) and AAC: Matroska gets the same samples as plain PCM, AAC as it is
    ff._ffmpeg(["-i", str(media / "in.mkv"), "-map", "0:v:0", "-map", "0:a", "-map", "0:a", "-map", "0:a", "-c", "copy",
                "-ac", "2", "-ar", "48000", "-c:a:0", "pcm_bluray", "-sample_fmt:a:0", "s16", "-c:a:1", "pcm_bluray",
                "-sample_fmt:a:1", "s32", "-c:a:2", "aac", at("bd.m2ts")], "test")
    disc = vm.probe(at("bd.m2ts"))
    assert [(s.codec, s.sample_format) for s in disc.audio] == [
        ("pcm_bluray", "s16"), ("pcm_bluray", "s32"), ("aac", "fltp")]
    lines = []
    out = vm.mux(disc, new, at(vm.output_name(disc)), log=lines.append)
    made = vm.probe(out)
    assert [s.codec for s in made.of("video") + made.audio + made.subtitles] == [
        "h264", "pcm_s16le", "pcm_s24le", "aac", "subrip"] and lines == []
    sums = []
    for number, path in enumerate((disc.path, out)):
        ff._ffmpeg(["-i", path, "-map", "0:a:0", "-map", "0:a:1", "-c", "pcm_s24le", "-f", "streamhash", at(f"{number}.md5")],
                   "test")
        sums.append((tmp_path / f"{number}.md5").read_text())
    assert sums[0] == sums[1] and sums[0].count("SHA256=") == 2
    # an MP4 from a camera with A-law sound (QuickTime writes it, the reader is the same)
    ff._ffmpeg(["-i", str(media / "in.mkv"), "-map", "0:v:0", "-map", "0:a", "-c:v", "copy", "-c:a", "pcm_alaw", "-f", "mov",
                at("door.mp4")], "test")
    door = vm.probe(at("door.mp4"))
    made = vm.probe(vm.mux(door, new, at(vm.output_name(door)), log=lines.append))
    assert [s.codec for s in made.streams] == ["h264", "pcm_s16le", "mov_text"] and lines == []
    # a WebM with an embedded cover: made as MKV, whose reader is the same
    ff._ffmpeg(["-i", str(media / "in.mkv"), "-map", "0:v:0", "-map", "0:a", "-c:v", "libvpx", "-c:a", "libopus", "-attach",
                str(media / "cover.jpg"), "-metadata:s:t:0", "mimetype=image/jpeg", "-metadata:s:t:0", "filename=cover.jpg",
                "-f", "matroska", at("clip.webm")], "test")
    clip = vm.probe(at("clip.webm"))
    assert [s.codec for s in clip.streams if s.is_cover] == ["mjpeg"]
    made = vm.probe(vm.mux(clip, new, at(vm.output_name(clip)), log=lines.append))
    assert [s.codec for s in made.streams] == ["vp8", "opus", "webvtt"]
    assert lines == ["Track 2 (mjpeg) cannot be kept in WEBM, so it is left out."]


@pytest.mark.parametrize("name, codec", [("disc.mkv", "copy"), ("dvd.mkv", "dvdsub"), ("tv.ts", "dvbsub")])
def test_real_pictures(engine, ff, media, tmp_path, name, codec):
    """The same four pictures as PGS, VobSub and DVB; a TV recording's clock starts late."""
    needs_our_pyav(engine)
    import pgs_subtitles as pgs
    from PIL import Image
    sup, disc, path = tmp_path / "a.sup", tmp_path / "disc.mkv", tmp_path / name
    small, wide = pgs.box(200, 40, 1), pgs.box(700, 60, 1, border=2)
    pgs.write_sup(str(sup), [(1.0, 2.5, 860, 900, small), (3.25, 4.75, 600, 880, wide), (4.75, 6.0, 600, 880, wide),
                             (7.0, 8.5, 860, 100, small)])

    def run(*args):
        subprocess.run([ff.tool("ffmpeg"), "-v", "error", "-y", *args], check=True)

    # the video is cropped (1920x800); the pictures are placed on the full 1080 lines
    run("-f", "lavfi", "-i", "color=s=1920x800:d=10:r=5", "-copyts", "-i", str(sup), "-map", "0:v", "-map", "1:s",
        "-c:v", "mpeg2video", "-c:s", "copy", "-metadata:s:s:0", "language=jpn", str(disc))
    if codec != "copy":
        run("-fix_sub_duration", "-i", str(disc), "-map", "0", "-c", "copy", "-c:s", codec, str(path))
    info = vm.probe(str(path))
    stream = info.subtitles[0]
    assert stream.can_ocr and stream.language == "ja" and [s.stream for s in vm.picture_sources(info)] == [stream]
    folder = tmp_path / "pictures"
    pictures = vm.extract_pictures(info, stream, str(folder))
    shown = [(1000, 2500, (200, 40)), (3250, 6000, (700, 60)), (7000, 8500, (200, 40))]   # two of the four are one
    assert len(pictures) == len(shown) == len(os.listdir(folder))
    for picture, (start, end, size) in zip(pictures, shown):
        with Image.open(picture.path) as image:
            assert image.mode == "RGBA" and abs(image.width - size[0]) <= 2 and abs(image.height - size[1]) <= 2
        assert abs(picture.start - start) <= 60 and abs(picture.end - end) <= 60, (picture, start, end)
    assert not os.path.exists(str(folder) + ".partial")


def test_real_pictures_that_start_later_than_their_packets(engine, ff, tmp_path):
    """``fixtures/vobsub_late.mkv``: three VobSub pictures; the display start of the first two is 102 ms."""
    needs_our_pyav(engine)
    path, lines = shutil.copy(Path(ROOT, "tests/fixtures/vobsub_late.mkv"), tmp_path), []
    info = vm.probe(str(path))
    pictures = vm.extract_pictures(info, info.subtitles[0], str(tmp_path / "pictures"), log=lines.append)
    assert [(p.start, p.end) for p in pictures] == [(102, 1490), (2352, 3740), (6000, 7490)] and lines == []
    assert all(os.path.isfile(p.path) for p in pictures)


def damage(ff, path, kind, numbers, change):
    """Rewrites the packets ``numbers`` of an MKV's first ``kind`` track with ``change(payload)``."""
    _code, out, _err = vm._run([ff.tool("ffprobe"), "-v", "error", "-select_streams", f"{kind}:0", "-show_packets", "-of",
                                "json", str(path)])
    packets, data = json.loads(out)["packets"], bytearray(Path(path).read_bytes())
    for number in numbers:
        start, size = int(packets[number]["pos"]) + 4, int(packets[number]["size"])   # after the block's own header
        made = change(bytes(data[start:start + size]))
        assert len(made) == size
        data[start:start + size] = made
    Path(path).write_bytes(data)


@pytest.mark.parametrize("codec, args, place", [
    ("aac", ["aac"], None), ("ac3", ["ac3"], 4), ("eac3", ["eac3"], 3), ("dts", ["dca", "-strict", "-2"], 4)])
def test_real_damaged_audio_is_skipped(engine, ff, tmp_path, codec, args, place):
    """FFmpeg's decoders answer damaged packets with many codes (AAC: a bitstream error, AC3: a parser's, DTS: "not
    implemented"). The rest of the track is read; only a track without any sound in it is an error."""
    path = tmp_path / "in.mkv"
    ff._ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-ar", "48000", "-ac", "2", "-c:a", *args, str(path)],
               "test")

    def spoil(payload):
        return b"\xff" * len(payload) if place is None else payload[:place] + b"\x00" + payload[place + 1:]

    damage(ff, path, "a", range(20, 24), spoil)
    info = vm.probe(str(path))
    assert [s.codec for s in info.audio] == [codec]
    assert abs(vm.wav_seconds(vm.extract_audio(info, str(tmp_path / "a.wav"))) - 6) < 0.2


@pytest.mark.parametrize("codec, args, place, mask, bits", [
    ("ac3", ["ac3"], 6, 0x1F, 0x20), ("eac3", ["eac3"], 4, 0xF1, 0x02), ("mp3", ["libmp3lame"], 3, 0xFF, 0xC0)])
def test_real_damaged_audio_that_looks_like_another_format(engine, ff, tmp_path, codec, args, place, mask, bits):
    """A damaged header can say mono in a stereo track. What comes after it stays at its time in the file."""
    path = tmp_path / "in.mkv"
    ff._ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:duration=12,volume='if(between(t,9,10),0,1)':eval=frame",
                "-ar", "48000", "-ac", "2", "-c:a", *args, str(path)], "test")
    damage(ff, path, "a", (100, 160, 220), lambda data: data[:place] + bytes([data[place] & mask | bits]) + data[place + 1:])
    info = vm.probe(str(path))
    assert [s.codec for s in info.audio] == [codec]
    wav = vm.extract_audio(info, str(tmp_path / "a.wav"))
    assert abs(vm.wav_seconds(wav) - 12) < 0.1
    assert [(round(start), round(end)) for start, end in vm.detect_silences(wav)] == [(9, 10)]
    assert sorted(os.listdir(tmp_path)) == ["a.wav", "in.mkv"]


def test_real_track_that_is_all_damaged_is_an_error(engine, ff, tmp_path):
    path = tmp_path / "in.mkv"
    ff._ffmpeg(["-f", "lavfi", "-i", "sine=duration=2", "-c:a", "flac", str(path)], "test")
    count = len(json.loads(vm._run([ff.tool("ffprobe"), "-v", "error", "-show_packets", "-of", "json", str(path)])[1])[
        "packets"])
    damage(ff, path, "a", range(count), lambda payload: b"\x00" * len(payload))
    with pytest.raises(vm.MediaError, match="in.mkv"):
        vm.extract_audio(vm.probe(str(path)), str(tmp_path / "a.wav"))
    assert os.listdir(tmp_path) == ["in.mkv"]


def test_real_damaged_subtitles_are_skipped(engine, ff, tmp_path, monkeypatch):
    """One damaged packet in a DVB track and in an MP4's text track: the other pictures and lines come out."""
    import pgs_subtitles as pgs
    from PIL import Image
    if engine.name == "PyAV":
        from av.subtitles.subtitle import BitmapSubtitle
        if not hasattr(BitmapSubtitle, "palette"):   # PyAV as published: any picture will do here
            monkeypatch.setattr(vm, "_drawn", lambda rects: Image.new("RGBA", (9, 9), "red") if rects else None)
    at = lambda name: str(tmp_path / name)
    pgs.write_sup(at("a.sup"), [(1.0 + 2 * n, 2.0 + 2 * n, 860, 900, pgs.box(200 + 20 * n, 40, 1)) for n in range(4)])
    run = lambda *args: ff._ffmpeg(list(args), "test")
    run("-f", "lavfi", "-i", "color=s=1920x1080:d=10:r=5", "-copyts", "-i", at("a.sup"), "-map", "0:v", "-map", "1:s",
        "-c:v", "mpeg2video", "-c:s", "copy", at("disc.mkv"))
    run("-fix_sub_duration", "-i", at("disc.mkv"), "-map", "0", "-c", "copy", "-c:s", "dvbsub", at("tv.mkv"))
    damage(ff, at("tv.mkv"), "s", [2], lambda payload: b"\x00" * len(payload))   # shown, hidden, shown (this one), ...
    info = vm.probe(at("tv.mkv"))
    pictures = vm.extract_pictures(info, info.subtitles[0], at("pictures"))
    assert [round(picture.start / 1000) for picture in pictures] == [1, 5, 7]

    (tmp_path / "a.srt").write_text("".join(f"{n}\n00:00:0{n},000 --> 00:00:0{n},900\nLine {n}\n\n" for n in range(1, 5)))
    run("-f", "lavfi", "-i", "color=s=64x64:d=6:r=5", "-i", at("a.srt"), "-c:v", "mpeg4", "-c:s", "mov_text", at("in.mp4"))
    shown = json.loads(vm._run([ff.tool("ffprobe"), "-v", "error", "-select_streams", "s:0", "-show_packets", "-of", "json",
                                at("in.mp4")])[1])["packets"]
    sizes = b"".join(int(packet["size"]).to_bytes(4, "big") for packet in shown)
    line = next(number for number, packet in enumerate(shown) if int(packet["size"]) > 2)   # the others are pauses
    data = Path(at("in.mp4")).read_bytes()
    assert data.count(sizes) == 1
    cut = sizes[:4 * line] + (1).to_bytes(4, "big") + sizes[4 * line + 4:]   # one byte is no text sample
    Path(at("in.mp4")).write_bytes(data.replace(sizes, cut))
    info = vm.probe(at("in.mp4"))
    read = lambda info: Path(vm.extract_subtitle(info, info.subtitles[0], at("back"))).read_text("utf-8")
    assert re.findall(r"Line \d", read(info)) == ["Line 2", "Line 3", "Line 4"]
    made = vm.probe(vm.mux(info, [], at("out.mkv"), "mkv"))
    assert re.findall(r"Line \d", read(made)) == ["Line 2", "Line 3", "Line 4"]


def test_real_audio_and_silences(engine, media, tmp_path):
    info = vm.probe(str(media / "in.mkv"))
    wav = vm.extract_audio(info, str(tmp_path / "a.wav"))
    with wave.open(wav, "rb") as audio:
        assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (1, 16000, 2)
    ((start, end),) = vm.detect_silences(wav)
    assert abs(start - 1.5) < 0.1 and abs(end - 2.5) < 0.1
    parts = vm.split_audio(wav, str(tmp_path / "parts"), vm.WAV_HEADER + 3 * vm.BYTES_PER_SECOND)
    assert len(parts) == 2 and abs(parts[0][0].end - 2.0) < 0.1
    # audio that starts 1.5 s into the video: silence first, so times stay those of the video
    late = vm.extract_audio(vm.probe(str(media / "late.mkv")), str(tmp_path / "late.wav"))
    assert abs(vm.wav_seconds(late) - 3.5) < 0.1
    ((start, end),) = vm.detect_silences(late)
    assert start == 0 and abs(end - 1.5) < 0.1


def test_real_tv_recording(engine, ff, media, tmp_path):
    """A recording that starts in the middle of a scene, with a jump of its clock and a change to 5.1 sound; and an
    anamorphic video, whose shape the copy keeps."""
    at = lambda name: str(tmp_path / name)
    picture = ["-f", "lavfi", "-i", "testsrc=duration=6:size=720x480:rate=25", "-f", "lavfi", "-i",
               "sine=frequency=440:duration=6,volume='if(between(t,3,4),0,1)':eval=frame", "-c:v", "mpeg2video", "-g", "50"]
    ff._ffmpeg([*picture, "-c:a", "ac3", "-ac", "2", "-f", "mpegts", "-output_ts_offset", "900", at("one.ts")], "test")
    ff._ffmpeg([*picture, "-c:a", "ac3", "-ac", "6", "-f", "mpegts", at("two.ts")], "test")
    ff._ffmpeg([*picture, "-vf", "setsar=32/27", "-c:a", "ac3", at("wide.mkv")], "test")
    one, two = Path(at("one.ts")).read_bytes(), Path(at("two.ts")).read_bytes()
    cut = 188 * (len(one) // 188 // 6)
    Path(at("tv.ts")).write_bytes(one[:188 * 3] + one[cut:] + two)
    info = vm.probe(at("tv.ts"))
    assert info.start > 890 and [s.codec for s in info.streams] == ["mpeg2video", "ac3"]
    out = vm.mux(info, [vm.MuxTrack(str(media / "a.srt"), "English")], at("tv.mkv"))
    made = vm.probe(out)
    assert 10 < made.duration < 12.5 and [s.codec for s in made.streams] == ["mpeg2video", "ac3", "subrip"]
    wav = vm.extract_audio(info, at("tv.wav"))
    first, second = vm.detect_silences(wav)
    assert abs(vm.wav_seconds(wav) - made.duration) < 0.5 and abs(second[0] - first[0] - 6) < 0.3
    if engine.name == "PyAV":
        from av.subtitles.subtitle import BitmapSubtitle
        if not hasattr(BitmapSubtitle, "palette"):
            return   # so is the aspect ratio
    wide = vm.mux(vm.probe(at("wide.mkv")), [], at("wide_out.mkv"))
    _code, shown, _err = vm._run([ff.tool("ffprobe"), "-v", "error", "-select_streams", "v", "-show_entries",
                                  "stream=sample_aspect_ratio,avg_frame_rate", "-of", "csv=p=0", wide])
    assert shown.decode().strip().strip(",") == "32:27,25/1"


def test_real_errors_and_stop(engine, ff, media, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(vm.MediaError, match="broken.mp4"):
        vm.probe(str(broken))
    shutil.copy(media / "in.mkv", tmp_path / "in.mkv")
    info = vm.probe(str(tmp_path / "in.mkv"))
    with pytest.raises(vm.MediaError, match="in.mkv|missing.srt"):
        vm.mux(info, [vm.MuxTrack(str(tmp_path / "missing.srt"))], str(tmp_path / "out" / "x.mkv"))
    with pytest.raises(vm.MediaCancelled):
        vm.mux(info, [], str(tmp_path / "out" / "x.mkv"), cancel=lambda: True)
    assert os.listdir(tmp_path / "out") == []
