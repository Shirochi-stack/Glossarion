"""Video and audio files for the subtitle feature: read their tracks, find subtitle files beside them, take text
tracks and audio out, cut audio at silences, and write a copy with subtitle tracks added (no re-encode).

GUI-free; shared by PySide6 and Flet. Rust port: ``glossarion-translator/src/video_media.rs``. Both are checked
against ``tests/fixtures/video_media_cases.json``.

One interface, :class:`MediaBackend`, with one entry per operation. The module functions (:func:`probe`,
:func:`extract_subtitle`, :func:`extract_pictures`, :func:`extract_audio`, :func:`detect_silences`, :func:`mux`) pick
the first backend of
:data:`BACKENDS` that works here and own what every backend needs: whole files only (written beside the target and
renamed, removed on failure or Stop) and the same errors. Computers use :class:`FfmpegBackend` (the ``ffmpeg``
runtime package, else ffmpeg and ffprobe on PATH), every run a process killed on Stop: PySide6 and Flet Mini
alike. Phones cannot start programs: :class:`AvBackend` does the same with FFmpeg's libraries inside the app (PyAV).

What needs no media library is plain functions: :func:`parse_probe`, :func:`find_sidecars`, :func:`pick_subtitle`,
:func:`picture_times`, :func:`pick_audio`, :func:`plan_parts`, :func:`quiet_pieces`, :func:`cut_wav`,
:func:`mux_plan`, :func:`mux_command`.

``cancel`` everywhere is a ``threading.Event`` or a callable that returns True to stop (:class:`MediaCancelled`).
"""
from __future__ import annotations

import array
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import runtime_packages
from subtitle_processor import SUBTITLE_EXTENSIONS
from verified_download import cancelled

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".m2ts", ".mpg", ".mpeg", ".wmv", ".flv",
                    ".ogv", ".3gp")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mka", ".wma")

NOT_INSTALLED = "ffmpeg is not installed. Install \"Video subtitles (ffmpeg)\" under Packages in Settings."
INSTALLING = "📦 Installing {title} ({size}). It is only needed once..."
INSTALLED = "✅ {title} is installed"
INSTALL_FAILED = "{title} could not be installed: {error}"
NOT_IN_THIS_APP = "This version of the app cannot open video and audio files."
ERR_NO_AUDIO = "{name} has no audio track."
ERR_NOT_TEXT = "Track {track} of {name} has no text to extract ({codec})."
ERR_NOT_PICTURES = "Track {track} of {name} has no pictures to read ({codec})."
WARN_PICTURES = "⚠️ {missing} of {total} subtitle pictures did not come out of {name}; their lines are missing."
ERR_SAME_FILE = "The output would replace {name}."
ERR_STOPPED = "Stopped."

#: Shown beside the "Same as input" container choice and in the run log when the output is an MP4 / MOV / M4V or WebM.
STYLE_WARNING = ("MP4 and WebM keep plain text only: fonts, colours, outlines and positions from the style are ignored. "
                 "Choose MKV to keep them.")


class MediaError(Exception):
    """A media file could not be read or written; ``str(error)`` is the text to show."""


class MediaCancelled(MediaError):
    """Stop was pressed; nothing half-written is left."""


class MediaToolsMissing(MediaError):
    """No backend works here (ffmpeg is not installed)."""


# ---- languages ----------------------------------------------------------------------------------------------------

#: (code used in file names, ISO 639-2 code containers store, name, other codes and names)
LANGUAGES = (
    ("en", "eng", "English", ()),
    ("es", "spa", "Spanish", ()),
    ("fr", "fra", "French", ("fre",)),
    ("de", "deu", "German", ("ger",)),
    ("it", "ita", "Italian", ()),
    ("pt", "por", "Portuguese", ()),
    ("ru", "rus", "Russian", ()),
    ("ar", "ara", "Arabic", ()),
    ("hi", "hin", "Hindi", ()),
    ("bn", "ben", "Bengali", ()),
    ("ur", "urd", "Urdu", ()),
    ("mr", "mar", "Marathi", ()),
    ("pa", "pan", "Punjabi", ()),
    ("gu", "guj", "Gujarati", ()),
    ("ta", "tam", "Tamil", ()),
    ("te", "tel", "Telugu", ()),
    ("kn", "kan", "Kannada", ()),
    ("ml", "mal", "Malayalam", ()),
    ("ne", "nep", "Nepali", ()),
    ("si", "sin", "Sinhala", ()),
    ("zh", "zho", "Chinese", ("chi", "cmn", "cn", "tw", "chs", "cht", "sc", "tc", "mandarin")),
    ("ja", "jpn", "Japanese", ("jp",)),
    ("ko", "kor", "Korean", ("kr",)),
    ("tr", "tur", "Turkish", ()),
    ("az", "aze", "Azerbaijani", ()),
    ("kk", "kaz", "Kazakh", ()),
    ("uz", "uzb", "Uzbek", ()),
    ("vi", "vie", "Vietnamese", ()),
    ("id", "ind", "Indonesian", ("bahasa indonesia",)),
    ("ms", "msa", "Malay", ("may",)),
    ("fil", "fil", "Filipino", ("tl", "tgl", "tagalog")),
    ("th", "tha", "Thai", ()),
    ("my", "mya", "Burmese", ("bur",)),
    ("km", "khm", "Khmer", ()),
    ("lo", "lao", "Lao", ()),
    ("nl", "nld", "Dutch", ("dut",)),
    ("pl", "pol", "Polish", ()),
    ("uk", "ukr", "Ukrainian", ()),
    ("fa", "fas", "Persian", ("per", "farsi")),
    ("he", "heb", "Hebrew", ("iw",)),
    ("el", "ell", "Greek", ("gre",)),
    ("ro", "ron", "Romanian", ("rum",)),
    ("sv", "swe", "Swedish", ()),
    ("cs", "ces", "Czech", ("cze",)),
    ("ca", "cat", "Catalan", ()),
    ("bg", "bul", "Bulgarian", ()),
    ("hr", "hrv", "Croatian", ()),
    ("sr", "srp", "Serbian", ()),
    ("sk", "slk", "Slovak", ("slo",)),
    ("sl", "slv", "Slovenian", ()),
    ("hu", "hun", "Hungarian", ()),
    ("da", "dan", "Danish", ()),
    ("fi", "fin", "Finnish", ()),
    ("no", "nor", "Norwegian", ("nb", "nob", "nn", "nno")),
    ("sw", "swa", "Swahili", ()),
    ("af", "afr", "Afrikaans", ()),
    ("am", "amh", "Amharic", ()),
    ("ha", "hau", "Hausa", ()),
    ("yo", "yor", "Yoruba", ()),
    ("zu", "zul", "Zulu", ()),
    ("is", "isl", "Icelandic", ("ice",)),
    ("et", "est", "Estonian", ()),
    ("lv", "lav", "Latvian", ()),
    ("lt", "lit", "Lithuanian", ()),
    ("ka", "kat", "Georgian", ("geo",)),
    ("hy", "hye", "Armenian", ("arm",)),
    ("mn", "mon", "Mongolian", ()),
    ("mk", "mkd", "Macedonian", ("mac",)),
    ("sq", "sqi", "Albanian", ("alb",)),
    ("bs", "bos", "Bosnian", ()),
    ("ga", "gle", "Irish", ()),
    ("cy", "cym", "Welsh", ("wel",)),
    ("eu", "eus", "Basque", ("baq",)),
    ("gl", "glg", "Galician", ()),
    ("la", "lat", "Latin", ()),
)
_BY_CODE = {row[0]: row for row in LANGUAGES}
_NAMES = {row[2].lower(): row[0] for row in LANGUAGES}
_NAMES.update({alias: row[0] for row in LANGUAGES for alias in row[3] if len(alias) > 3})
_CODES = {code: row[0] for row in LANGUAGES for code in (row[0], row[1], *row[3]) if len(code) <= 3}


def _language_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", "-").split())


def language_code(value: Any) -> str:
    """``"ja"`` for ``"jpn"``, ``"ja-JP"``, ``"Japanese"``...; ``"zh"`` for ``"Chinese (Simplified)"``; ``""`` for
    an unknown language (``und``, ``auto``, a title)."""
    text = _language_text(value)
    if text in _NAMES:
        return _NAMES[text]
    if text in _CODES:
        return _CODES[text]
    tag = re.fullmatch(r"([a-z]{2,3})(?:-[a-z0-9]{2,8})+", text)
    if tag:
        return _CODES.get(tag.group(1), "")
    words = re.findall(r"[a-z]+", text)
    for word in words[:1] + words[-1:]:   # "Chinese (Simplified)", "Brazilian Portuguese"
        if word in _NAMES:
            return _NAMES[word]
    return ""


def _only_language(value: str) -> bool:
    """A language and nothing more: ``ja``, ``Japanese``, ``pt-BR``, ``zh-Hans``; not ``English Signs`` or
    ``en-forced``."""
    text = _language_text(value)
    return text in _NAMES or bool(re.fullmatch(r"[a-z]{2,3}(-([a-z]{2}|[0-9]{3}|hans|hant|latn|cyrl))*", text))


def iso639_2(value: Any) -> str:
    """The three-letter code a container stores (``"jpn"``), ``"und"`` for an unknown language."""
    row = _BY_CODE.get(language_code(value))
    return row[1] if row else "und"


# ---- what is in a file --------------------------------------------------------------------------------------------

#: Subtitle codecs ffmpeg can turn into text files / codecs that are pictures.
TEXT_CODECS = ("subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text")
PICTURE_CODECS = ("hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub")
#: Pictures that can be taken out and read with OCR (Matroska, which holds the track on the way, has no xsub).
OCR_CODECS = PICTURE_CODECS[:3]
_ASS_CODECS = ("ass", "ssa")


@dataclass(frozen=True)
class Stream:
    """One track. ``index``: its number in the file; ``position``: its number among the tracks of its ``kind``
    ("video", "audio", "subtitle", "attachment", "data"). ``language``: :func:`language_code` of its tag.
    ``flags``: its dispositions that are set ("default", "forced", "attached_pic"...). ``sample_format``: what an
    audio track decodes to ("s16", "s32", "fltp"...). ``width`` / ``height``: of a picture (0: the file doesn't say)."""

    index: int
    kind: str
    codec: str
    position: int
    language: str = ""
    title: str = ""
    flags: Tuple[str, ...] = ()
    filename: str = ""
    mimetype: str = ""
    sample_format: str = ""
    width: int = 0
    height: int = 0

    @property
    def is_text(self) -> bool:
        return self.kind == "subtitle" and self.codec in TEXT_CODECS

    @property
    def is_picture(self) -> bool:
        return self.kind == "subtitle" and self.codec in PICTURE_CODECS

    @property
    def can_ocr(self) -> bool:
        return self.kind == "subtitle" and self.codec in OCR_CODECS

    @property
    def is_cover(self) -> bool:
        return self.kind == "video" and "attached_pic" in self.flags


@dataclass(frozen=True)
class MediaInfo:
    """``duration`` in seconds (0 when the file does not say); ``start``: the timestamp the file begins with (a TV
    recording's isn't 0; players and ffmpeg count from it)."""

    path: str
    duration: float = 0.0
    streams: Tuple[Stream, ...] = ()
    start: float = 0.0

    def of(self, kind: str) -> List[Stream]:
        return [s for s in self.streams if s.kind == kind and not s.is_cover]

    @property
    def subtitles(self) -> List[Stream]:
        return self.of("subtitle")

    @property
    def audio(self) -> List[Stream]:
        return self.of("audio")

    @property
    def has_video(self) -> bool:
        return bool(self.of("video"))


def _number(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def parse_probe(data: Any, path: str = "") -> MediaInfo:
    """A :class:`MediaInfo` from ffprobe's ``-show_format -show_streams`` JSON."""
    data = data if isinstance(data, dict) else {}
    streams, counts = [], {}  # type: ignore[var-annotated]
    for raw in data.get("streams") or []:
        kind = str(raw.get("codec_type") or "data")
        tags = {str(k).lower(): str(v) for k, v in (raw.get("tags") or {}).items()}
        title = tags.get("title", "").strip()
        if not title:   # MP4 keeps the name in handler_name, where muxers write their own names too
            handler = tags.get("handler_name", "").strip()
            title = "" if re.search(r"handler|media|gpac|^\W*$", handler, re.IGNORECASE) else handler
        position = counts.get(kind, 0)
        counts[kind] = position + 1
        streams.append(Stream(
            index=int(raw.get("index", len(streams))), kind=kind, codec=str(raw.get("codec_name") or "").lower(),
            position=position, language=language_code(tags.get("language")), title=title,
            flags=tuple(k for k, v in (raw.get("disposition") or {}).items() if v),
            filename=tags.get("filename", ""), mimetype=tags.get("mimetype", ""),
            sample_format=str(raw.get("sample_fmt") or ""), width=int(_number(raw.get("width"))),
            height=int(_number(raw.get("height")))))
    container = data.get("format") or {}
    return MediaInfo(path=path, duration=max(0.0, _number(container.get("duration"))), streams=tuple(streams),
                     start=_number(container.get("start_time")))


def pick_audio(info: MediaInfo, language: Any = "") -> Optional[Stream]:
    """The audio track to transcribe: the one in the source language, then the default one, then the first;
    commentary only when there is nothing else."""
    want = language_code(language)
    tracks = sorted(info.audio, key=lambda s: (
        "comment" in s.flags or "commentary" in s.title.lower(), not (want and s.language == want),
        "default" not in s.flags, s.position))
    return tracks[0] if tracks else None


# ---- subtitle files beside the video ------------------------------------------------------------------------------

@dataclass(frozen=True)
class SubtitleSource:
    """Subtitles that can be translated as they are: a text track of the file (``stream``) or a file beside it
    (``path``)."""

    codec: str
    language: str = ""
    title: str = ""
    default: bool = False
    forced: bool = False
    stream: Optional[Stream] = None
    path: str = ""

    @property
    def partial(self) -> bool:
        """Only part of the dialogue: forced lines, or signs and songs."""
        if self.forced:
            return True
        words = set(re.findall(r"[a-z]+", self.title.lower()))
        return bool(words & {"sign", "signs", "song", "songs", "karaoke", "forced"}) \
            and not words & {"full", "dialog", "dialogs", "dialogue", "dialogues"}


def find_sidecars(video_path: str) -> List[SubtitleSource]:
    """The subtitle files in the video's folder that carry its name, alone or with more parts between dots:
    ``ep01.srt``, ``ep01.ja.ass``, ``ep01.Japanese.vtt``, ``ep01.Signs.en.forced.srt``. A part that says more than
    the language (``ep01.English Signs.ass``) is also the title. A file that belongs to another video with a longer
    name (``ep01.5.srt`` beside ``ep01.5.mkv``) is left to that one."""
    folder, name = os.path.split(os.path.abspath(video_path))
    try:
        names = sorted(os.listdir(folder), key=lambda n: (n.lower(), n))
    except OSError:
        return []
    stem = os.path.splitext(name)[0].lower()
    longer = [os.path.splitext(n)[0].lower() for n in names
              if n.lower().endswith(VIDEO_EXTENSIONS + AUDIO_EXTENSIONS)]
    longer = [s for s in longer if s.startswith(stem + ".")]
    found = []
    for entry in names:
        base, extension = os.path.splitext(entry)
        lower, extension = base.lower(), extension.lower()
        if extension not in SUBTITLE_EXTENSIONS or not (lower == stem or lower.startswith(stem + ".")):
            continue
        if any(lower == s or lower.startswith(s + ".") for s in longer):
            continue
        if not os.path.isfile(os.path.join(folder, entry)):
            continue
        language, forced, title = "", False, []
        for part in (p for p in base[len(stem) + 1:].split(".") if p.strip()):
            forced = forced or "forced" in re.findall(r"[a-z]+", part.lower())
            if part.lower() == "forced":
                continue
            code = "" if language else language_code(part)
            language = language or code
            if not (code and _only_language(part)):
                title.append(part)
        found.append(SubtitleSource(codec=extension[1:], language=language, title=" ".join(title), forced=forced,
                                    default=lower == stem, path=os.path.join(folder, entry)))
    return found


def subtitle_sources(info: MediaInfo, sidecars: Iterable[SubtitleSource] = ()) -> List[SubtitleSource]:
    """What can be translated without transcribing: the file's text tracks, then the files beside it."""
    tracks = [SubtitleSource(codec=s.codec, language=s.language, title=s.title, default="default" in s.flags,
                             forced="forced" in s.flags, stream=s) for s in info.subtitles if s.is_text]
    return tracks + list(sidecars)


def picture_sources(info: MediaInfo) -> List[SubtitleSource]:
    """The tracks that are pictures and can be read with OCR."""
    return [SubtitleSource(codec=s.codec, language=s.language, title=s.title, default="default" in s.flags,
                           forced="forced" in s.flags, stream=s) for s in info.subtitles if s.can_ocr]


def pick_subtitle(sources: Sequence[SubtitleSource], language: Any = "") -> Optional[SubtitleSource]:
    """The pre-selected choice: the source language first, then the default one, then the first; never forced or
    signs-and-songs subtitles. Of the same language, ASS before the others (it keeps the styling). None when
    nothing covers the whole dialogue."""
    whole = [s for s in sources if not s.partial]
    if not whole:
        return None
    want = language_code(language)
    best = min(whole, key=lambda s: (not (want and s.language == want), not s.default))
    if best.codec in _ASS_CODECS:
        return best
    return next((s for s in whole if s.codec in _ASS_CODECS and s.language == best.language), best)


# ---- picture subtitles ----------------------------------------------------------------------------------------------

#: A picture nothing takes away again is shown this long at most.
PICTURE_SECONDS = 7.0
_FOREVER = 0xFFFFFFFF


@dataclass(frozen=True)
class Picture:
    """One picture of a subtitle track, shown from ``start`` to ``end`` (milliseconds from the start of the file)."""

    start: int
    end: int
    path: str = ""


def picture_times(frames: Iterable[Any], start: float = 0.0, duration: float = 0.0) -> List[Tuple[int, int, int]]:
    """``(start, end, timestamp)`` in milliseconds of every picture, from ffprobe's ``-show_frames`` of the track.
    ``start``: :attr:`MediaInfo.start`; ``timestamp`` still counts it: ffmpeg names the picture's file after it. A
    picture stays until its own end or the next event, whichever is first."""
    events = {}
    for frame in frames or ():
        try:
            at = float(frame["pts_time"])
        except (KeyError, TypeError, ValueError):
            continue
        events[int(at * 1000 + 0.5) if at >= 0 else 0] = frame   # of two at the same time the later one counts
    times, pictures = sorted(events), []
    offset = int(start * 1000 + 0.5) if start > 0 else 0
    for number, at in enumerate(times):
        frame = events[at]
        if not int(_number(frame.get("num_rects"))):
            continue
        shown, hidden = int(_number(frame.get("start_display_time"))), int(_number(frame.get("end_display_time")))
        end = at + hidden if shown < hidden < _FOREVER else None
        if number + 1 < len(times):
            end = min(end, times[number + 1]) if end is not None else times[number + 1]
        elif end is None:
            end = at + int(PICTURE_SECONDS * 1000)
            if duration > 0:
                end = min(end, max(at + 1, offset + int(duration * 1000)))
        drawn = at + (shown if shown < _FOREVER else 0)   # a VobSub picture can start later than its packet
        begin = max(0, drawn - offset)
        if end - offset > begin:
            pictures.append((begin, end - offset, drawn))
    return pictures


def picture_canvas(info: MediaInfo, stream: Stream) -> Tuple[int, int]:
    """The size pictures are drawn on: a cropped video can carry the disc's full-height pictures, which would be cut
    off at the video's size."""
    sizes = [(s.width, s.height) for s in (stream, *info.of("video"))]
    return max(1920, *(w for w, _h in sizes)), max(1080, *(h for _w, h in sizes))


# ---- cutting audio ------------------------------------------------------------------------------------------------

#: The audio sent to a transcription service: 16 kHz mono 16-bit WAV.
SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
WAV_HEADER = 44
SILENCE_DB = -35.0
SILENCE_SECONDS = 0.3


@dataclass(frozen=True)
class AudioPart:
    """``start`` / ``end`` in seconds of the whole audio: what is added to the part's own times."""

    index: int
    start: float
    end: float


def seconds_that_fit(max_bytes: int) -> float:
    """How long a part may be for an upload limit."""
    return max(1.0, (max_bytes - WAV_HEADER) / BYTES_PER_SECOND)


def parse_silences(text: str, duration: float) -> List[Tuple[float, float]]:
    """``(start, end)`` pairs from ffmpeg's ``silencedetect`` report; a silence still running at the end of the file
    ends with it. ffmpeg writes a start in the first samples as ``6.25e-05``."""
    silences, start = [], None
    for kind, value in re.findall(r"silence_(start|end):\s*(-?[\d.]+(?:e[-+]?\d+)?)", text):
        if kind == "start":
            start = max(0.0, float(value))
        elif start is not None:
            if float(value) > start:
                silences.append((start, float(value)))
            start = None
    if start is not None and duration > start:
        silences.append((start, duration))
    return silences


def plan_parts(duration: float, silences: Sequence[Tuple[float, float]], max_seconds: float) -> List[AudioPart]:
    """Cut ``duration`` into parts of at most ``max_seconds``, each cut in the middle of the last silence that keeps
    the part within the limit; without a silence there, at the limit."""
    middles = sorted((a + b) / 2 for a, b in silences)
    parts: List[AudioPart] = []
    start = 0.0
    while duration - start > max_seconds:
        limit = start + max_seconds
        # not right after the last cut: a run of short silences would give a run of tiny parts
        fits = [m for m in middles if start + max_seconds * 0.1 < m <= limit]
        cut = math.floor((fits[-1] if fits else limit) * 1000) / 1000   # down: rounded up, the part is over the limit
        parts.append(AudioPart(len(parts), start, cut))
        start = cut
    if duration > start:
        parts.append(AudioPart(len(parts), start, duration))
    return parts


def wav_seconds(path: str) -> float:
    with wave.open(path, "rb") as source:
        return source.getnframes() / float(source.getframerate())


def cut_wav(path: str, part: AudioPart, out: str) -> str:
    """Write one part of an extracted WAV as its own file."""
    with wave.open(path, "rb") as source:
        rate = source.getframerate()
        first = min(int(round(part.start * rate)), source.getnframes())
        source.setpos(first)
        frames = source.readframes(max(0, int(round(part.end * rate)) - first))
        params = source.getparams()
    with _whole_file(out) as partial, wave.open(partial, "wb") as target:
        target.setnchannels(params.nchannels)
        target.setsampwidth(params.sampwidth)
        target.setframerate(rate)
        target.writeframes(frames)
    return out


#: A long part goes to Whisper on this computer in pieces of this many seconds while its lines are shown live.
PIECE_SECONDS = (30, 60)
_FRAMES = 50        # loudness is compared in frames of 1/50 second,
_QUIET_FRAMES = 20  # 0.4 seconds together


def quiet_pieces(samples: Sequence[int], rate: int) -> List[Tuple[int, int]]:
    """``(first, last)`` sample of each piece: cut at the quietest 0.4 seconds between its 30th and 60th second."""
    frame, start, pieces = rate // _FRAMES, 0, []
    shortest, longest = (seconds * rate for seconds in PIECE_SECONDS)
    while len(samples) - start > longest:
        first = start + shortest
        levels = [sum(map(abs, samples[at:at + frame:8]))
                  for at in range(first, start + longest - frame + 1, frame)]
        level = lowest = sum(levels[:_QUIET_FRAMES])
        quiet = 0
        for number in range(_QUIET_FRAMES, len(levels)):
            level += levels[number] - levels[number - _QUIET_FRAMES]
            if level <= lowest:
                lowest, quiet = level, number - _QUIET_FRAMES + 1
        cut = first + (quiet + _QUIET_FRAMES // 2) * frame
        pieces.append((start, cut))
        start = cut
    return pieces + [(start, len(samples))]


def wav_pieces(path: str) -> List[Tuple[float, float, bytes]]:
    """The extracted WAV as ``(start, end, WAV file)`` pieces (:func:`quiet_pieces`); a short one is one piece."""
    with wave.open(path, "rb") as source:
        rate, params = source.getframerate(), source.getparams()
        samples = array.array("h", source.readframes(source.getnframes()))
    if sys.byteorder == "big":
        samples.byteswap()
    pieces = []
    for first, last in quiet_pieces(samples, rate):
        part, held = samples[first:last], io.BytesIO()
        if sys.byteorder == "big":
            part.byteswap()
        with wave.open(held, "wb") as target:
            target.setnchannels(params.nchannels)
            target.setsampwidth(params.sampwidth)
            target.setframerate(rate)
            target.writeframes(part.tobytes())
        pieces.append((first / rate, last / rate, held.getvalue()))
    return pieces


# ---- the copy with subtitles --------------------------------------------------------------------------------------

CONTAINERS = ("same", "mkv")
_MP4_FAMILY = {".mp4": "mp4", ".m4v": "mp4", ".mov": "mov"}
#: What each container keeps of the original subtitle tracks unchanged.
_KEPT_SUBTITLES = {
    "matroska": ("subrip", "ass", "ssa", "webvtt", "hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"),
    "mp4": ("mov_text", "dvd_subtitle"),
    "mov": ("mov_text", "eia_608"),
    "webm": ("webvtt",),
}
#: What a text track becomes where it cannot be kept as it is.
_TEXT_ENCODER = {"matroska": "srt", "mp4": "mov_text", "mov": "mov_text", "webm": "webvtt"}
#: Audio a container has no place for (Blu-ray, DVD and broadcast PCM, old QuickTime, Flash and phone sound), and the
#: plain PCM that holds every bit of what it decodes to, by sample format ("s32" is 20 or 24 bits in these).
_REFUSED_AUDIO = {
    "matroska": ("pcm_bluray", "pcm_dvd", "s302m", "pcm_s8", "pcm_f32be", "pcm_f64be", "adpcm_ima_qt", "adpcm_swf",
                 "nellymoser"),
    "mp4": ("pcm_s8", "pcm_u8", "pcm_alaw", "pcm_mulaw", "adpcm_ima_qt", "adpcm_ima_wav", "adpcm_ms", "amr_nb", "amr_wb"),
}
_PCM = {"s32": "pcm_s24le", "flt": "pcm_f32le", "dbl": "pcm_f64le"}
_MUX_INPUTS = (".srt", ".ass", ".ssa", ".vtt")
_COVERS = {"mjpeg": (".jpg", "image/jpeg"), "png": (".png", "image/png")}
_FONT_MIMETYPES = {".otf": "application/vnd.ms-opentype"}


@dataclass(frozen=True)
class MuxTrack:
    """A subtitle file to add. ``language``: a name or a code; ``title``: the track's name in the player."""

    path: str
    language: str = ""
    title: str = ""


@dataclass
class MuxCommand:
    """ffmpeg's arguments, the pictures (embedded covers) that must be taken out first as ``(stream, file name)``,
    and the tracks the output format cannot hold (for the run log)."""

    args: List[str] = field(default_factory=list)
    covers: List[Tuple[Stream, str]] = field(default_factory=list)
    dropped: List[Stream] = field(default_factory=list)


def output_extension(info: MediaInfo, container: str = "same") -> str:
    """The copy's file extension: MKV when chosen, or when the input's format cannot hold subtitles (AVI, TS...);
    ``.mka`` for audio."""
    if not info.has_video:
        return ".mka"
    extension = os.path.splitext(info.path)[1].lower()
    if container == "same" and (extension in _MP4_FAMILY or extension == ".webm"):
        return extension
    return ".mkv"


def output_name(info: MediaInfo, container: str = "same") -> str:
    """``ep01.translated.mkv``."""
    return os.path.splitext(os.path.basename(info.path))[0] + ".translated" + output_extension(info, container)


def style_warning(info: MediaInfo, container: str = "same") -> str:
    """:data:`STYLE_WARNING` when the output drops the subtitles' styling, else ``""``."""
    return "" if _format_of(output_extension(info, container)) == "matroska" else STYLE_WARNING


def _format_of(extension: str) -> str:
    return _MP4_FAMILY.get(extension) or ("webm" if extension == ".webm" else "matroska")


@dataclass
class MuxPlan:
    """What the copy holds, for every backend. ``media``: the video and audio tracks with their encoder ("copy", or
    the PCM a refused one becomes); ``added``: the new tracks with encoder and title; ``originals``: the kept subtitle
    tracks with encoder and flags; ``cover_tracks``: covers that stay tracks (MP4); ``attachments``: kept as they are;
    ``cover_files``: covers that are attached, with name and MIME type; ``font_files``: path and MIME type."""

    fmt: str
    genpts: bool = False
    media: List[Tuple[Stream, str]] = field(default_factory=list)
    added: List[Tuple[MuxTrack, str, str]] = field(default_factory=list)
    originals: List[Tuple[Stream, str, Tuple[str, ...]]] = field(default_factory=list)
    cover_tracks: List[Stream] = field(default_factory=list)
    attachments: List[Stream] = field(default_factory=list)
    cover_files: List[Tuple[Stream, str, str]] = field(default_factory=list)
    font_files: List[Tuple[str, str]] = field(default_factory=list)
    dropped: List[Stream] = field(default_factory=list)


def mux_plan(info: MediaInfo, tracks: Sequence[MuxTrack], container: str = "same",
             fonts: Sequence[str] = ()) -> MuxPlan:
    """A copy of ``info`` with ``tracks`` added.

    Nothing is re-encoded; only audio the output cannot hold becomes plain PCM. The new tracks come before the
    original subtitle tracks, the first one is the default track and the originals keep their other flags. ``fonts``
    and the covers are attached (MKV / MKA only). MP4 keeps covers as tracks, WebM and MOV cannot hold them."""
    fmt = _format_of(output_extension(info, container))
    matroska = fmt == "matroska"
    # AVI stores no timestamps; MKV refuses packets without one
    plan = MuxPlan(fmt, genpts=matroska and os.path.splitext(info.path)[1].lower() not in (".mkv", ".mka"))
    covers = [s for s in info.streams if s.is_cover]
    for stream in info.subtitles:
        flags = tuple(f for f in stream.flags if f != "default") if tracks else stream.flags
        if stream.codec in _KEPT_SUBTITLES[fmt]:
            plan.originals.append((stream, "copy", flags))
        elif stream.is_text:
            plan.originals.append((stream, _TEXT_ENCODER[fmt], flags))
        else:
            plan.dropped.append(stream)
    for stream in info.streams:
        if stream.kind in ("video", "audio") and not stream.is_cover:
            if not stream.codec:
                plan.dropped.append(stream)
            elif stream.kind == "audio" and stream.codec in _REFUSED_AUDIO.get(fmt, ()):
                plan.media.append((stream, _PCM.get(stream.sample_format.rstrip("p"), "pcm_s16le")))
            else:
                plan.media.append((stream, "copy"))
    for track in tracks:
        title = track.title or (f"{track.language} (Glossarion)" if track.language else "Glossarion")
        plan.added.append((track, "copy" if matroska else _TEXT_ENCODER[fmt], title))
    if fmt == "mp4":
        plan.cover_tracks = covers
    elif not matroska:
        plan.dropped += covers
    for stream in info.streams:
        if stream.kind == "attachment":
            (plan.attachments if matroska and stream.filename and stream.mimetype else plan.dropped).append(stream)
    if matroska:
        for stream in covers:
            kind = _COVERS.get(stream.codec)
            if kind is None:
                plan.dropped.append(stream)
                continue
            number = len(plan.cover_files)
            plan.cover_files.append((stream, f"cover{number + 1 if number else ''}{kind[0]}", kind[1]))
        plan.font_files = [(os.path.abspath(f), _FONT_MIMETYPES.get(os.path.splitext(f)[1].lower(),
                                                                    "application/x-truetype-font")) for f in fonts]
    return plan


def mux_command(info: MediaInfo, tracks: Sequence[MuxTrack], out: str, container: str = "same",
                fonts: Sequence[str] = (), cover_folder: str = "") -> MuxCommand:
    """ffmpeg's arguments for :func:`mux_plan`, written to ``out``. Tracks are mapped one by one: a plain ``-map 0``
    fails on the timecode and chapter data tracks of MP4 files. The caller first writes ``covers`` into
    ``cover_folder``."""
    plan = mux_plan(info, tracks, container, fonts)
    fmt = plan.fmt
    command = MuxCommand(covers=[(stream, name) for stream, name, _mimetype in plan.cover_files], dropped=plan.dropped)
    args = command.args
    if plan.genpts:
        args += ["-fflags", "+genpts"]
    for path in (info.path, *(t.path for t in tracks)):
        args += ["-i", os.path.abspath(path)]

    for stream, _encoder in plan.media:
        args += ["-map", f"0:{stream.index}"]
    for number in range(len(plan.added)):
        args += ["-map", f"{number + 1}:0"]
    for stream in (*(s for s, _encoder, _flags in plan.originals), *plan.cover_tracks, *plan.attachments):
        args += ["-map", f"0:{stream.index}"]

    args += ["-c", "copy"]
    for number, encoder in enumerate(encoder for stream, encoder in plan.media if stream.kind == "audio"):
        if encoder != "copy":
            args += [f"-c:a:{number}", encoder]
    for number, (track, encoder, title) in enumerate(plan.added):
        if encoder != "copy":
            args += [f"-c:s:{number}", encoder]
        args += [f"-metadata:s:s:{number}", f"language={iso639_2(track.language)}",
                 f"-metadata:s:s:{number}", f"title={title}"]
        if fmt in ("mp4", "mov"):
            args += [f"-metadata:s:s:{number}", f"handler_name={title}"]   # MP4 players show this one
        args += [f"-disposition:s:{number}", "default" if number == 0 else "0"]
    for number, (_stream, encoder, flags) in enumerate(plan.originals, len(plan.added)):
        if encoder != "copy":
            args += [f"-c:s:{number}", encoder]
        args += [f"-disposition:s:{number}", "+".join(flags) or "0"]

    if fmt == "matroska":
        attached = [(os.path.join(cover_folder, name), mimetype) for _stream, name, mimetype in plan.cover_files]
        for number, (path, mimetype) in enumerate(attached + plan.font_files, len(plan.attachments)):
            # without a name of its own the attachment gets the whole path, the user's folder names included
            args += ["-attach", path, f"-metadata:s:t:{number}", f"mimetype={mimetype}",
                     f"-metadata:s:t:{number}", f"filename={os.path.basename(path)}"]
    else:
        args += ["-strict", "experimental"]   # an MP4 may already hold tracks ffmpeg calls experimental (TrueHD)
    args += ["-f", fmt, out]
    return command


# ---- backends -----------------------------------------------------------------------------------------------------

class MediaBackend(ABC):
    """What a media library must do. Paths are absolute. ``out`` is a temporary name without a usable extension
    (the format is given), and the caller removes it when a method raises. Every method checks ``cancel`` while it
    works and raises :class:`MediaCancelled`."""

    name = ""

    @abstractmethod
    def available(self) -> bool:
        """This backend works here."""

    @abstractmethod
    def probe(self, path: str, cancel: Any = None) -> MediaInfo:
        """The file's tracks."""

    @abstractmethod
    def extract_subtitle(self, path: str, stream: Stream, extension: str, out: str, cancel: Any = None) -> None:
        """Write a text track as ``extension`` (:func:`subtitle_extension`), times from the start of the file."""

    @abstractmethod
    def extract_pictures(self, info: MediaInfo, stream: Stream, folder: str,
                         cancel: Any = None) -> List[Tuple[int, int, int]]:
        """Write a picture track's pictures into ``folder`` as ``<timestamp>.png`` (transparent, any size) and return
        :func:`picture_times`. Files without an entry there are ignored."""

    @abstractmethod
    def extract_audio(self, path: str, stream: Stream, out: str, cancel: Any = None) -> None:
        """Write an audio track as 16 kHz mono 16-bit WAV. A track that starts later than the file, or has gaps, is
        filled with silence, so a time in the WAV is the time in the file."""

    @abstractmethod
    def detect_silences(self, path: str, noise_db: float, min_seconds: float,
                        cancel: Any = None) -> List[Tuple[float, float]]:
        """The silences of an extracted WAV, in seconds."""

    @abstractmethod
    def mux(self, info: MediaInfo, tracks: Sequence[MuxTrack], out: str, container: str = "same",
            fonts: Sequence[str] = (), cancel: Any = None) -> List[Stream]:
        """Write the copy :func:`mux_command` describes; returns the tracks it could not keep."""


def _run(command: Sequence[str], cancel: Any = None) -> Tuple[int, bytes, str]:
    """``(exit code, stdout, stderr)`` of a program; it is killed when ``cancel`` says so."""
    if runtime_packages.on_phone():
        raise MediaToolsMissing(NOT_INSTALLED)
    if cancelled(cancel):
        raise MediaCancelled(ERR_STOPPED)
    from shutdown_utils import popen_no_window
    # The static Linux build crashes on every MPEG-TS file on systems with a newer glibc: to read the station's name it
    # loads the system's character set modules, and their libc. With this variable set it does without them.
    environment = {**os.environ, "GCONV_PATH": "/nonexistent"} if sys.platform.startswith("linux") else None
    try:
        process = popen_no_window(list(command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=environment)
    except OSError as exc:
        raise MediaError(f"{os.path.basename(command[0])} could not start: {exc}") from exc
    output: Dict[str, bytes] = {}

    def read(name: str, stream: Any) -> None:
        output[name] = stream.read()

    readers = [threading.Thread(target=read, args=(name, stream), daemon=True)
               for name, stream in (("out", process.stdout), ("err", process.stderr))]
    try:
        for reader in readers:
            reader.start()
        while True:
            try:
                process.wait(timeout=0.05)
                break
            except subprocess.TimeoutExpired:
                if cancelled(cancel):
                    raise MediaCancelled(ERR_STOPPED) from None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for reader in readers:
            reader.join()
        process.stdout.close()
        process.stderr.close()
    return process.returncode, output["out"], output["err"].decode("utf-8", errors="replace")


class FfmpegBackend(MediaBackend):
    """The ffmpeg and ffprobe programs: the installed ``ffmpeg`` package, else the ones on PATH."""

    name = "ffmpeg"

    @staticmethod
    def tool(name: str) -> str:
        import ffmpeg_deps
        path = ffmpeg_deps.tool_path(name) or shutil.which(name) or ""
        return path if os.path.isabs(path) else ""   # never a program lying in the working folder

    def available(self) -> bool:
        # not mobile_runtime.subprocesses_available(): that is False in every Flet run, Flet Mini on a computer too
        return not runtime_packages.on_phone() and all(self.tool(n) for n in ("ffmpeg", "ffprobe"))

    def versions(self) -> List[str]:
        """``["ffmpeg 6.1.1...", "ffprobe 6.1.1..."]``: both programs start (the package's self-test)."""
        lines = []
        for name in ("ffmpeg", "ffprobe"):
            path = self.tool(name)
            if not path:
                raise MediaToolsMissing(NOT_INSTALLED)
            code, out, err = _run([path, "-version"])
            if code:
                raise MediaError(f"{name} did not start: {_last_line(err)}")
            lines.append(" ".join(out.decode("utf-8", errors="replace").split()[:3]).replace(" version", ""))
        return lines

    def _ffmpeg(self, args: Sequence[str], about: str, cancel: Any = None, loglevel: str = "error") -> str:
        code, _out, err = _run([self.tool("ffmpeg"), "-hide_banner", "-nostdin", "-nostats", "-y",
                                "-loglevel", loglevel, *args], cancel)
        if code:
            raise MediaError(f"{os.path.basename(about)}: {_last_line(err)}")
        return err

    def probe(self, path: str, cancel: Any = None) -> MediaInfo:
        code, out, err = _run([self.tool("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json",
                               path], cancel)
        try:
            data = json.loads(out.decode("utf-8", errors="replace"))
        except ValueError:
            data = {}
        if code or not data.get("streams"):
            raise MediaError(f"{os.path.basename(path)} could not be read: {_last_line(err)}")
        return parse_probe(data, path)

    def extract_subtitle(self, path: str, stream: Stream, extension: str, out: str, cancel: Any = None) -> None:
        self._ffmpeg(subtitle_args(path, stream, extension, out), path, cancel)

    def extract_pictures(self, info: MediaInfo, stream: Stream, folder: str,
                         cancel: Any = None) -> List[Tuple[int, int, int]]:
        track = os.path.join(folder, "track.mks")   # read the big file once, for the track alone
        self._ffmpeg(["-copyts", "-i", info.path, "-map", f"0:{stream.index}", "-c", "copy", "-f", "matroska", track],
                     info.path, cancel)
        code, out, err = _run([self.tool("ffprobe"), "-v", "error", "-show_frames", "-of", "json", track], cancel)
        try:
            frames = json.loads(out.decode("utf-8", errors="replace")).get("frames")
        except ValueError:
            frames = None
        if code or frames is None:
            raise MediaError(f"{os.path.basename(info.path)}: {_last_line(err)}")
        times = picture_times(frames, info.start, info.duration)
        if times:
            self._ffmpeg(picture_args(track, picture_canvas(info, stream), os.path.join(folder, "%d.png")), info.path,
                         cancel)
        return times

    def extract_audio(self, path: str, stream: Stream, out: str, cancel: Any = None) -> None:
        track = out + ".nut"
        try:
            self._ffmpeg(track_args(path, stream, track), path, cancel)
            self._ffmpeg(audio_args(track, out), path, cancel)
        finally:
            with suppress(OSError):
                os.remove(track)

    def detect_silences(self, path: str, noise_db: float, min_seconds: float,
                        cancel: Any = None) -> List[Tuple[float, float]]:
        report = self._ffmpeg(silence_args(path, noise_db, min_seconds), path, cancel, loglevel="info")
        return parse_silences(report, wav_seconds(path))

    def mux(self, info: MediaInfo, tracks: Sequence[MuxTrack], out: str, container: str = "same",
            fonts: Sequence[str] = (), cancel: Any = None) -> List[Stream]:
        folder = out + "_covers"
        command = mux_command(info, tracks, out, container, fonts, folder)
        try:
            for stream, name in command.covers:
                os.makedirs(folder, exist_ok=True)
                self._ffmpeg(["-i", info.path, "-map", f"0:{stream.index}", "-c", "copy", "-frames:v", "1",
                              "-f", "image2", "-update", "1", os.path.join(folder, name)], info.path, cancel)
            self._ffmpeg(command.args, info.path, cancel)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return command.dropped


class _AvDecoder:
    """Decodes the packets of a track and skips damaged ones, as the ffmpeg program does: None for such a packet.
    FFmpeg's decoders have many error codes for damaged data, not only "invalid data"."""

    def __init__(self, decode: Callable[[Any], Any]):
        self._decode, self._worked, self._error = decode, False, None

    def __call__(self, packet: Any) -> Any:
        import av
        try:
            made = self._decode(packet)
        except av.FFmpegError as exc:
            if isinstance(exc, (EOFError, BlockingIOError)):   # about the call, not about the data
                raise
            self._error = exc
            return None
        self._worked = self._worked or bool(made)
        return made

    def check(self) -> None:
        """At the end of the track: its last error when nothing at all could be decoded."""
        if self._error is not None and not self._worked:
            raise self._error


@dataclass
class _AvRoute:
    """Where the packets of an input track go: ``out`` is the output track; ``encode`` turns a packet into the
    packets to write (None: written as they are), with ``decoder``."""

    out: Any
    encode: Optional[Callable[[Any], Iterable[Any]]] = None
    decoder: Optional[_AvDecoder] = None
    last: Optional[int] = None
    started: bool = False


class AvBackend(MediaBackend):
    """FFmpeg's libraries inside the app, for phones: PyAV with the build in ``mobile/ci/wheels/recipes``. It follows
    what the ffmpeg program does with :func:`mux_command` and the other arguments here."""

    name = "PyAV"

    def available(self) -> bool:
        if not runtime_packages.on_phone():
            return False
        try:
            import av  # noqa: F401
        except ImportError:
            return False
        return True

    @contextmanager
    def _errors(self, about: str):
        """PyAV's errors as a :class:`MediaError` that names the file."""
        import av
        try:
            yield
        except (av.FFmpegError, OSError, ValueError) as exc:
            text = getattr(exc, "strerror", "") or str(exc) or type(exc).__name__
            raise MediaError(f"{os.path.basename(about)}: {text}") from exc

    @staticmethod
    def _open(path: str, **options: str):
        import av
        return av.open(path, options=options)

    @staticmethod
    def _flag(container: Any, name: str) -> bool:
        from av.format import Flags
        return bool(int(container.format.flags) & int(Flags[name].value))

    @staticmethod
    def _codec(stream: Any) -> str:
        """ffprobe's ``codec_name``; "" for one the build cannot decode, which PyAV cannot copy either."""
        context = stream.codec_context
        return context.codec.canonical_name if context is not None else ""

    def _track(self, source: Any, stream: Stream) -> Any:
        if stream.index >= len(source.streams) or source.streams[stream.index].codec_context is None:
            raise MediaError(f"track {stream.index} cannot be read ({stream.codec or 'unknown'})")
        return source.streams[stream.index]

    def probe(self, path: str, cancel: Any = None) -> MediaInfo:
        if cancelled(cancel):
            raise MediaCancelled(ERR_STOPPED)
        try:
            with self._errors(path), self._open(path) as source:
                streams = []
                for stream in source.streams:
                    raw = {"index": stream.index, "codec_type": stream.type, "codec_name": self._codec(stream),
                           "tags": stream.metadata, "disposition": {flag.name: 1 for flag in stream.disposition}}
                    if stream.type == "audio" and stream.codec_context is not None and stream.codec_context.format:
                        raw["sample_fmt"] = stream.codec_context.format.name
                    elif stream.type == "video" and stream.codec_context is not None:
                        raw.update(width=stream.codec_context.width, height=stream.codec_context.height)
                    streams.append(raw)
                data = {"streams": streams, "format": {"duration": (source.duration or 0) / 1e6,
                                                       "start_time": (source.start_time or 0) / 1e6}}
        except MediaError as exc:
            raise MediaError(f"{os.path.basename(path)} could not be read: {str(exc).partition(': ')[2]}") from exc
        if not streams:
            raise MediaError(f"{os.path.basename(path)} could not be read: it has no tracks")
        return parse_probe(data, path)

    @staticmethod
    def _packets(source: Any, streams: Sequence[Any], cancel: Any = None, as_stored: bool = False) -> Iterable[Any]:
        """The packets of ``streams``. Unless ``as_stored``, times count from the start of the file, a jump of the
        clock in a TV recording is taken out and a packet without a time gets the next one, as the ffmpeg program
        does it."""
        shift = -(source.start_time or 0)
        jumps = AvBackend._flag(source, "ts_discont")
        units, following, before, last = {}, {}, {}, None  # type: ignore[var-annotated]
        for stream in streams:
            base = stream.time_base
            units[stream.index] = (base.numerator * 1_000_000, base.denominator)
        for packet in source.demux(list(streams)):
            if cancelled(cancel):
                raise MediaCancelled(ERR_STOPPED)
            if not packet.size:   # the end of a track
                continue
            index = packet.stream_index
            if as_stored:
                yield packet
                continue
            up, down = units[index]
            media = packet.stream.type in ("video", "audio")
            dts, pts = packet.dts, packet.pts
            if index not in following:
                context, rate = packet.stream.codec_context, getattr(packet.stream, "average_rate", None)
                delay = int(getattr(context, "has_b_frames", 0) or 0) * 1_000_000 / rate if rate else 0
                first = (pts * up // down + shift if pts is not None else 0) - int(delay)
            else:
                first = following[index]
            if dts is None:
                now = first
            else:
                now = dts * up // down + shift
                expected = following.get(index, last)
                if jumps and media and expected is not None:
                    jump = now - expected
                    if abs(jump) > 10_000_000 or (index in before and now + 100_000 < before[index]):
                        shift -= jump
                        now -= jump
                last = now if media else last
            before[index] = now
            step = packet.duration or 0
            following[index] = now + step * up // down
            offset = (shift * down * 2 + up) // (up * 2)   # to the nearest tick
            packet.dts = dts + offset if dts is not None else now * down // up
            packet.pts = pts + offset if pts is not None else None
            yield packet

    # -- writing --

    def _copied(self, target: Any, stream: Any) -> _AvRoute:
        out = target.add_stream_from_template(stream, opaque=True)
        out.metadata.update(stream.metadata)
        out.disposition = stream.disposition
        return _AvRoute(out)

    def _text(self, target: Any, stream: Any, encoder: str) -> _AvRoute:
        """A text track in another format."""
        decoder = stream.codec_context
        decode = _AvDecoder(decoder.decode2)
        decoder.open(strict=False)
        out = target.add_stream(encoder)
        out.codec_context.subtitle_header = decoder.subtitle_header
        out.metadata.update({k: v for k, v in stream.metadata.items() if k.lower() != "encoder"})
        out.disposition = stream.disposition

        def encode(packet: Any) -> Iterable[Any]:
            lines = decode(packet)
            if not lines:
                return
            made = out.codec_context.encode_subtitle(lines)
            made.time_base = packet.time_base
            made.pts = made.dts = packet.pts
            made.duration = packet.duration or 0
            yield made

        return _AvRoute(out, encode, decode)

    def _pcm(self, target: Any, stream: Any, encoder: str) -> _AvRoute:
        decode = _AvDecoder(stream.codec_context.decode)
        out = target.add_stream(encoder, rate=stream.codec_context.sample_rate)
        out.codec_context.layout = stream.codec_context.layout
        out.metadata.update({k: v for k, v in stream.metadata.items() if k.lower() != "encoder"})
        out.disposition = stream.disposition

        def encode(packet: Any) -> Iterable[Any]:
            for frame in decode(packet) or ():
                yield from out.codec_context.encode(frame)

        return _AvRoute(out, encode, decode)

    @staticmethod
    def _check(*routes: _AvRoute) -> None:
        for route in routes:
            if route.decoder is not None:
                route.decoder.check()

    @staticmethod
    def _write(target: Any, route: _AvRoute, packet: Any) -> None:
        """One packet of an input track, with times the format accepts."""
        if route.encode is None and route.out.type == "video" and not route.started and not packet.is_keyframe:
            return   # a recording that starts in the middle of a scene: nothing can be shown before the first keyframe
        route.started = True
        for made in route.encode(packet) if route.encode else (packet,):
            made.stream = route.out
            made.rescale_ts(route.out.time_base)
            dts, pts = made.dts, made.pts
            if dts is not None and pts is not None and dts > pts:
                after = route.last + 1 if route.last is not None else min(dts, pts)
                dts = pts = sorted((dts, pts, after))[1]
            strict = 0 if AvBackend._flag(target, "ts_nonstrict") else 1
            if dts is not None and route.last is not None and dts < route.last + strict:
                pts = max(pts, route.last + strict) if pts is not None and pts >= dts else pts
                dts = route.last + strict
            route.last = dts if dts is not None else route.last
            made.dts, made.pts = dts, pts if pts is not None else dts
            target.mux_one(made)

    def extract_subtitle(self, path: str, stream: Stream, extension: str, out: str, cancel: Any = None) -> None:
        import av
        fmt = {".ass": "ass", ".vtt": "webvtt"}.get(extension, "srt")
        with self._errors(path), self._open(path) as source, av.open(out, "w", format=fmt) as target:
            track = self._track(source, stream)
            copy = stream.codec in ("subrip", "srt", "webvtt", *_ASS_CODECS)
            route = self._copied(target, track) if copy else self._text(target, track, "srt")
            target.start_encoding()
            for packet in self._packets(source, [track], cancel):
                self._write(target, route, packet)
            self._check(route)

    def extract_pictures(self, info: MediaInfo, stream: Stream, folder: str,
                         cancel: Any = None) -> List[Tuple[int, int, int]]:
        frames, images = [], {}
        with self._errors(info.path), self._open(info.path) as source:
            track = self._track(source, stream)
            decode, base = _AvDecoder(track.codec_context.decode2), track.time_base
            for packet in self._packets(source, [track], cancel, as_stored=True):
                shown = decode(packet)
                if shown is None:
                    continue
                # libavcodec gives microseconds; without a time in the packet there is none to use
                if packet.pts is None:
                    continue
                at = float(packet.pts * base)
                frames.append({"pts_time": at, "num_rects": len(shown), "start_display_time": shown.start_display_time,
                               "end_display_time": shown.end_display_time})
                image = _drawn([rect for rect in shown if rect.type == b"bitmap"])
                if image is not None:
                    late = shown.start_display_time
                    number = (int(at * 1000 + 0.5) if at >= 0 else 0) + (late if late < _FOREVER else 0)
                    image.save(os.path.join(folder, f"{number}.png"), compress_level=1)
            decode.check()
        return picture_times(frames, info.start, info.duration)

    def extract_audio(self, path: str, stream: Stream, out: str, cancel: Any = None) -> None:
        import av
        with self._errors(path), self._open(path) as source, wave.open(out, "wb") as target:
            track = self._track(source, stream)
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(SAMPLE_RATE)
            graph, shape, written, begun = None, None, 0, 0
            decode = _AvDecoder(track.codec_context.decode)

            def drain() -> None:
                nonlocal written
                while graph is not None:
                    try:
                        ready = graph.pull()
                    except (av.error.BlockingIOError, av.error.EOFError):
                        return
                    target.writeframesraw(bytes(ready.planes[0])[:ready.samples * 2])
                    written += ready.samples

            def frames() -> Iterable[Any]:
                for packet in self._packets(source, [track], cancel):
                    yield from decode(packet) or ()
                yield from decode(None) or ()
                decode.check()

            for frame in frames():
                now = (frame.format.name, frame.layout.name, frame.sample_rate, frame.time_base)
                if now != shape:   # a recording can go from stereo to 5.1 and back
                    if graph is not None:
                        graph.push(None)
                        drain()
                    shape, begun = now, written
                    graph = av.filter.Graph()
                    graph.link_nodes(
                        graph.add_abuffer(format=now[0], layout=now[1], sample_rate=now[2], time_base=now[3]),
                        graph.add("aresample", "async=1:first_pts=0"),
                        graph.add("aformat", f"sample_fmts=s16:sample_rates={SAMPLE_RATE}:channel_layouts=mono"),
                        graph.add("abuffersink")).configure()
                if begun and frame.pts is not None:   # this graph starts at the sample the last one ended with
                    frame.pts -= int(begun / SAMPLE_RATE / float(frame.time_base))
                graph.push(frame)
                drain()
            if graph is not None:
                graph.push(None)
                drain()

    def detect_silences(self, path: str, noise_db: float, min_seconds: float,
                        cancel: Any = None) -> List[Tuple[float, float]]:
        import av
        found = []
        with self._errors(path), self._open(path) as source:
            track, graph = source.streams.audio[0], av.filter.Graph()
            graph.link_nodes(graph.add_abuffer(template=track),
                             graph.add("silencedetect", f"noise={noise_db:g}dB:d={min_seconds:g}"),
                             graph.add("abuffersink")).configure()

            def drain() -> None:
                while True:
                    try:
                        tags = graph.pull().metadata
                    except (av.error.BlockingIOError, av.error.EOFError):
                        return
                    marks = [(float(tags[f"lavfi.silence_{kind}"]), kind) for kind in ("start", "end")
                             if f"lavfi.silence_{kind}" in tags]
                    found.extend(f"silence_{kind}: {at}" for at, kind in sorted(marks))

            for packet in self._packets(source, [track], cancel, as_stored=True):
                for frame in track.codec_context.decode(packet):
                    graph.push(frame)
                    drain()
            graph.push(None)
            drain()
        return parse_silences("\n".join(found), wav_seconds(path))

    def mux(self, info: MediaInfo, tracks: Sequence[MuxTrack], out: str, container: str = "same",
            fonts: Sequence[str] = (), cancel: Any = None) -> List[Stream]:
        import av
        plan = mux_plan(info, tracks, container, fonts)
        strict = {} if plan.fmt == "matroska" else {"strict": "experimental"}
        files = []
        with self._errors(info.path):
            covers = [(name, mimetype, self._cover(info.path, stream)) for stream, name, mimetype in plan.cover_files]
            with self._open(info.path, **({"fflags": "+genpts"} if plan.genpts else {})) as source, \
                    av.open(out, "w", format=plan.fmt, container_options=strict) as target:
                try:
                    routes, start = {}, source.start_time or 0
                    target.metadata.update({k: v for k, v in source.metadata.items() if k.lower() not in _NOT_COPIED})
                    target.set_chapters([self._chapter(c, start) for c in source.chapters()])
                    for stream, encoder in plan.media:
                        track = self._track(source, stream)
                        routes[stream.index] = self._copied(target, track) if encoder == "copy" \
                            else self._pcm(target, track, encoder)
                    for number, (track, encoder, title) in enumerate(plan.added):
                        with self._errors(track.path):
                            files.append((track.path, self._open(track.path)))
                            read = files[-1][1].streams.subtitles[0]
                            route = self._copied(target, read) if encoder == "copy" else self._text(target, read, encoder)
                        route.out.metadata.update(language=iso639_2(track.language), title=title)
                        if plan.fmt in ("mp4", "mov"):
                            route.out.metadata["handler_name"] = title   # MP4 players show this one
                        route.out.disposition = av.stream.Disposition.default if number == 0 else 0
                        files[-1] += (read, route)
                    for stream, encoder, flags in plan.originals:
                        track = self._track(source, stream)
                        route = self._copied(target, track) if encoder == "copy" else self._text(target, track, encoder)
                        route.out.disposition = sum(int(av.stream.Disposition[flag]) for flag in flags)
                        routes[stream.index] = route
                    for stream in plan.cover_tracks:
                        routes[stream.index] = self._copied(target, self._track(source, stream))
                    for stream in plan.attachments:
                        target.add_stream_from_template(source.streams[stream.index])
                    for name, mimetype, data in covers:
                        target.add_attachment(name, mimetype, data)
                    for path, mimetype in plan.font_files:
                        with open(path, "rb") as font:
                            target.add_attachment(os.path.basename(path), mimetype, font.read())
                    target.start_encoding()
                    # the new lines first: libavformat puts the packets of all tracks into order
                    for path, opened, read, route in files:
                        with self._errors(path):
                            for packet in self._packets(opened, [read], cancel):
                                self._write(target, route, packet)
                            self._check(route)
                    for packet in self._packets(source, [source.streams[i] for i in routes], cancel):
                        self._write(target, routes[packet.stream_index], packet)
                    self._check(*routes.values())
                finally:
                    for file in files:
                        file[1].close()
        return plan.dropped

    @staticmethod
    def _chapter(chapter: Dict[str, Any], start: int) -> Dict[str, Any]:
        shift = int(start / 1e6 / float(chapter["time_base"]))
        return {**chapter, "start": max(0, chapter["start"] - shift), "end": max(0, chapter["end"] - shift)}

    def _cover(self, path: str, stream: Stream) -> bytes:
        with self._open(path) as source:
            for packet in source.demux(self._track(source, stream)):
                if packet.size:
                    return bytes(packet)
        return b""


#: What ffmpeg leaves out when it copies a file's tags: they describe the old file.
_NOT_COPIED = ("creation_time", "company_name", "product_name", "product_version", "encoder")


def _drawn(rects: Sequence[Any]) -> Any:
    """The pictures of one moment as one transparent image, cut to where they are; None without any."""
    from PIL import Image
    rects = [r for r in rects if r.width > 0 and r.height > 0 and len(r.planes)]
    if not rects:
        return None
    left, top = min(r.x for r in rects), min(r.y for r in rects)
    image = Image.new("RGBA", (max(r.x + r.width for r in rects) - left, max(r.y + r.height for r in rects) - top))
    for rect in rects:
        argb = rect.palette   # words in this CPU's order: B, G, R, A on every phone
        colours = bytearray(len(argb))
        colours[0::4], colours[1::4], colours[2::4], colours[3::4] = argb[2::4], argb[1::4], argb[0::4], argb[3::4]
        part = Image.frombytes("P", (rect.width, rect.height), bytes(rect.planes[0]))
        part.putpalette(bytes(colours), "RGBA")
        image.paste(part.convert("RGBA"), (rect.x - left, rect.y - top))
    return image


def subtitle_extension(codec: str) -> str:
    """The file a text track is extracted to: ``.ass`` and ``.vtt`` as they are, everything else as ``.srt``."""
    return ".ass" if codec in _ASS_CODECS else ".vtt" if codec == "webvtt" else ".srt"


def subtitle_args(path: str, stream: Stream, extension: str, out: str) -> List[str]:
    encoder = "copy" if stream.codec in ("subrip", "srt", "webvtt", *_ASS_CODECS) else "srt"
    fmt = {".ass": "ass", ".vtt": "webvtt"}.get(extension, "srt")
    return ["-i", path, "-map", f"0:{stream.index}", "-c:s", encoder, "-f", fmt, out]


def picture_args(track: str, canvas: Tuple[int, int], out: str) -> List[str]:
    """Every picture of a track as ``<timestamp in milliseconds>.png``."""
    return ["-copyts", "-canvas_size", f"{canvas[0]}x{canvas[1]}", "-i", track,
            "-filter_complex", "[0:s:0]format=rgba,settb=1/1000", "-fps_mode", "passthrough",
            "-enc_time_base", "1:1000", "-c:v", "png", "-compression_level", "1", "-f", "image2", "-frame_pts", "1", out]


#: A temporary track starts at this second: its format has no times below 0, where an encoder's first samples can be.
_TRACK_START = 10


def track_args(path: str, stream: Stream, track: str) -> List[str]:
    """The audio in one format, each piece with its time. ffmpeg starts its filters again when the format changes
    (stereo to 5.1, or a damaged packet that looks like another format), so ``aresample=async`` can't run here: it
    would put the time so far into the track as silence, at every change."""
    return ["-i", path, "-map", f"0:{stream.index}", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
            "-output_ts_offset", str(_TRACK_START), "-f", "nut", track]


def audio_args(track: str, out: str) -> List[str]:
    """The WAV of such a track: silence before a late start and in gaps."""
    return ["-copyts", "-i", track, "-af", f"aresample=async=1:first_pts={_TRACK_START * SAMPLE_RATE}", "-c:a",
            "pcm_s16le", "-bitexact", "-f", "wav", out]


def silence_args(path: str, noise_db: float, min_seconds: float) -> List[str]:
    return ["-i", path, "-af", f"silencedetect=noise={noise_db:g}dB:d={min_seconds:g}", "-f", "null", "-"]


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "unknown error"


#: Tried in order; the first one that is available is used.
BACKENDS: List[MediaBackend] = [FfmpegBackend(), AvBackend()]


def backend() -> MediaBackend:
    for candidate in BACKENDS:
        if candidate.available():
            return candidate
    raise MediaToolsMissing(NOT_IN_THIS_APP if runtime_packages.on_phone() else NOT_INSTALLED)


def install_tools(log: Callable[[str], Any] = print, cancel: Any = None) -> None:
    """Installs the ``ffmpeg`` package when a run needs it and it is not here (never on phones: FFmpeg is in the
    app). Another package download that is going on is waited for."""
    if runtime_packages.on_phone() or any(candidate.available() for candidate in BACKENDS):
        return
    import ffmpeg_deps
    package = runtime_packages.get_package(ffmpeg_deps.PACKAGE_ID)
    size = sum(asset.size for asset in ffmpeg_deps.current_assets())
    log(INSTALLING.format(title=package.title, size=runtime_packages.format_size(size)))
    shown = 0

    def report(progress) -> None:
        nonlocal shown
        if progress.phase == "download" and progress.percent >= shown + 25:
            shown = progress.percent // 25 * 25
            log(f"📦 {progress.text}")

    while not any(candidate.available() for candidate in BACKENDS):
        if cancelled(cancel):
            raise MediaCancelled(ERR_STOPPED)
        try:
            runtime_packages.install([package.id], report, cancel)
            break
        except runtime_packages.PackageCancelled as exc:
            raise MediaCancelled(ERR_STOPPED) from exc
        except (runtime_packages.PackageError, OSError) as exc:
            if str(exc) != runtime_packages.ERR_BUSY:
                raise MediaToolsMissing(INSTALL_FAILED.format(title=package.title, error=exc)) from exc
            time.sleep(0.5)
    log(INSTALLED.format(title=package.title))


@contextmanager
def _whole_file(out: str):
    """Yields a temporary name beside ``out``; it becomes ``out`` when the block ends, and is removed when it
    raises (an error or Stop)."""
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    partial = out + ".partial"
    try:
        yield partial
        os.replace(partial, out)
    except BaseException:
        try:
            os.remove(partial)
        except OSError:
            pass
        raise


def probe(path: str, cancel: Any = None) -> MediaInfo:
    return backend().probe(os.path.abspath(path), cancel)


def extract_subtitle(info: MediaInfo, stream: Stream, out_stem: str, cancel: Any = None) -> str:
    """Write a text track to ``out_stem`` + its extension and return that path."""
    if not stream.is_text:
        raise MediaError(ERR_NOT_TEXT.format(track=stream.index, name=os.path.basename(info.path),
                                             codec=stream.codec or "unknown"))
    extension = subtitle_extension(stream.codec)
    with _whole_file(out_stem + extension) as partial:
        backend().extract_subtitle(info.path, stream, extension, partial, cancel)
    return out_stem + extension


def extract_pictures(info: MediaInfo, stream: Stream, folder: str, cancel: Any = None,
                     log: Callable[[str], Any] = print) -> List[Picture]:
    """Write a picture track's pictures into ``folder`` (emptied first), each cut to what is drawn. Empty ones are left
    out, and one shown twice in a row is one. ``log`` is told of a picture that did not come out."""
    if not stream.can_ocr:
        raise MediaError(ERR_NOT_PICTURES.format(track=stream.index, name=os.path.basename(info.path),
                                                 codec=stream.codec or "unknown"))
    from PIL import Image
    work = os.path.abspath(folder) + ".partial"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        times = backend().extract_pictures(info, stream, work, cancel)
        missing = sum(not os.path.isfile(os.path.join(work, f"{at}.png")) for _start, _end, at in times)
        if missing:
            log(WARN_PICTURES.format(missing=missing, total=len(times), name=os.path.basename(info.path)))

        def cut(at: int) -> str:
            """Its fingerprint; "" when nothing is drawn."""
            path = os.path.join(work, f"{at}.png")
            if cancelled(cancel) or not os.path.isfile(path):
                return ""
            with Image.open(path) as source:
                image = source.convert("RGBA")
            box = image.getchannel("A").getbbox()
            if box is None:
                return ""
            image = image.crop(box)
            image.save(os.path.join(work, f"cut{at}.png"), compress_level=4)
            return hashlib.sha256(repr(box).encode() + image.tobytes()).hexdigest()

        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
            marks = list(pool.map(cut, [at for _start, _end, at in times]))
        if cancelled(cancel):
            raise MediaCancelled(ERR_STOPPED)
        pictures, last = [], ""
        for (start, end, at), mark in zip(times, marks):
            if mark and mark == last and start - pictures[-1].end <= 100:
                pictures[-1] = Picture(pictures[-1].start, end, pictures[-1].path)
            elif mark:
                pictures.append(Picture(start, end, os.path.join(folder, f"{at}.png")))
            last = mark
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder, exist_ok=True)
        for picture in pictures:
            name = os.path.basename(picture.path)
            os.replace(os.path.join(work, "cut" + name), picture.path)
        return pictures
    finally:
        shutil.rmtree(work, ignore_errors=True)


def extract_audio(info: MediaInfo, out: str, stream: Optional[Stream] = None, cancel: Any = None) -> str:
    """Write ``stream`` (default: :func:`pick_audio`) as the WAV that is transcribed."""
    stream = stream or pick_audio(info)
    if stream is None:
        raise MediaError(ERR_NO_AUDIO.format(name=os.path.basename(info.path)))
    with _whole_file(out) as partial:
        backend().extract_audio(info.path, stream, partial, cancel)
    return out


def detect_silences(wav: str, cancel: Any = None, noise_db: float = SILENCE_DB,
                    min_seconds: float = SILENCE_SECONDS) -> List[Tuple[float, float]]:
    return backend().detect_silences(os.path.abspath(wav), noise_db, min_seconds, cancel)


def split_audio(wav: str, folder: str, max_bytes: int, cancel: Any = None) -> List[Tuple[AudioPart, str]]:
    """Cut an extracted WAV into parts under ``max_bytes`` in ``folder``; one that fits is used as it is."""
    duration, limit = wav_seconds(wav), seconds_that_fit(max_bytes)
    if duration <= limit:
        return [(AudioPart(0, 0.0, duration), wav)]
    parts = []
    for part in plan_parts(duration, detect_silences(wav, cancel), limit):
        if cancelled(cancel):
            raise MediaCancelled(ERR_STOPPED)
        parts.append((part, cut_wav(wav, part, os.path.join(folder, f"part_{part.index + 1:03d}.wav"))))
    return parts


def mux(info: MediaInfo, tracks: Sequence[MuxTrack], out: str, container: str = "same", fonts: Sequence[str] = (),
        cancel: Any = None, log: Optional[Callable[[str], Any]] = None) -> str:
    """Write a copy of ``info`` with ``tracks`` added to ``out`` (its folder and :func:`output_name`)."""
    if os.path.exists(out) and os.path.samefile(out, info.path):
        raise MediaError(ERR_SAME_FILE.format(name=os.path.basename(info.path)))
    for track in tracks:
        if os.path.splitext(track.path)[1].lower() not in _MUX_INPUTS:
            raise MediaError(f"{os.path.basename(track.path)} cannot be added to a video; use SRT, ASS or VTT.")
    with _whole_file(out) as partial:
        dropped = backend().mux(info, tracks, partial, container, fonts, cancel)
    if log:
        for stream in dropped:
            log(f"Track {stream.index} ({stream.codec or stream.kind}) cannot be kept in "
                f"{os.path.splitext(out)[1][1:].upper()}, so it is left out.")
    return out
