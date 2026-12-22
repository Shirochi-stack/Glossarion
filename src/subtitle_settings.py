"""The settings of video and audio inputs (``video_subtitle_*`` / ``video_output_*``): defaults, choices and the two
questions a run asks, "Subtitles found" and "Video translation".

GUI-free, shared by PySide6 and Flet: each app only draws :func:`source_question` and :func:`options_question` and
hands back the answers. Rust has the same questions in ``glossarion-translator/src/video_job.rs``, checked by the same
cases (``tests/fixtures/video_job_cases.json``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import subtitle_ocr
import subtitle_style
import video_media
from language_options import TARGET_LANGUAGES
from video_media import MediaInfo, SubtitleSource

SOURCES = (("ask", "Ask me"), ("existing", "Use the video's subtitles"), ("transcribe", "Transcribe the audio"))
OUTPUT_MODES = (("mux", "Video with translated subtitles added (no re-encode)"), ("files", "Subtitle files only"))
CONTAINERS = (("same", "Same as input"), ("mkv", "MKV"))

ASK_AGAIN_LABEL = "Ask how to translate videos when a run starts"
ASK_AGAIN_TIP = ("Off: a video uses the choices below without asking, and what \"Transcribe with\" in Transcription Keys "
                 "says.")

# ---- Settings > Subtitles -------------------------------------------------------------------------------------------

SECTION_TITLE = "Subtitles"
SECTION_ABOUT = ("Video and audio files: what is translated, who transcribes, what is made, how the subtitles look and "
                 "what reads picture subtitles. The questions of a run change these too.")
SOURCE_LABEL = "Translate:"
SOURCE_TIP = "What a video's translation starts from: the subtitles it already has, or its speech."
LANGUAGE_LABEL = "Video language:"
LANGUAGE_TIP = "The language spoken in the video, and the subtitle track to use when it has several."
MODE_LABEL = "Output:"
CONTAINER_LABEL = "Output container:"
OUTPUT_LANGUAGES_LABEL = "Translate into:"
OUTPUT_LANGUAGES_BUTTON = "Choose…"
MAIN_LANGUAGE = "the output language"
FORMAT_LABEL = "Subtitle format:"
FORMAT_TIP = "The format of the translated subtitles, inside the video and as files."


def languages_summary(config: dict) -> str:
    """The languages a video is translated into, in their order."""
    return ", ".join(_names(config.get('video_output_languages', []))) \
        or f"{MAIN_LANGUAGE} ({str(config.get('output_language') or 'English').strip()})"

# ---- what the questions say ---------------------------------------------------------------------------------------

DONT_ASK = "Don't ask again (change it in Settings > Subtitles)"
SOURCE_TITLE = "Subtitles found"
SOURCE_TEXT = "{name} already has subtitles. What should Glossarion translate?"
SOURCE_TRANSCRIBE = "Transcribe the audio instead"
READ_WITH_OCR = "Read with OCR"
OTHERS_BEFORE = "For the other videos: use the subtitle track in"
OTHERS_AFTER = "when there is one, otherwise transcribe."
ANY_LANGUAGE = "any language"

OPTIONS_TITLE = "Video translation"
BACKEND_TEXT = "How should the audio be transcribed?"
BACKEND_LOCAL = "On this computer: free (KoboldCpp + Whisper)"
BACKEND_API = "With an API key (Transcription Keys)"
NO_API_ENTRY = "no API entry yet"
KEYS_BUTTON = "🔑 Transcription Keys"
AUDIO_LANGUAGE = "Audio language:"
AUTO_DETECT = "Auto-detect"
OUTPUT_TEXT = "What should Glossarion make?"
LANGUAGES_TEXT = "Translate into:"
LANGUAGES_TIP = "Drag to change the order. The first one is the default track."
NO_LANGUAGE = "Tick at least one language."


@dataclass
class VideoSettings:
    """``source`` / ``backend`` may be "ask" (nothing picked yet); ``languages`` is never empty."""

    source: str = "ask"
    source_language: str = "auto"
    backend: str = "ask"
    output_mode: str = "mux"
    container: str = "same"
    languages: List[str] = field(default_factory=lambda: ["English"])
    ask_again: bool = True
    output_format: str = "same"
    style_mode: str = "keep"
    style: str = ""
    override_styles: bool = False
    font_file: str = ""
    ocr: subtitle_ocr.OcrSettings = subtitle_ocr.OcrSettings()

    def output(self) -> dict:
        """What decides how the output is made, as ``video_job.json`` keeps it."""
        return {"mode": self.output_mode, "container": self.container, "format": self.output_format,
                "style_mode": self.style_mode, "style": self.style, "override_styles": self.override_styles,
                "font_file": self.font_file}


def _choice(value: Any, choices: Sequence[Tuple[str, str]], default: str) -> str:
    value = str(value or "").strip().lower()
    return value if value in dict(choices) else default


def _names(value: Any) -> List[str]:
    names: List[str] = []
    for name in value if isinstance(value, (list, tuple)) else ():
        name = str(name or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def load(config: dict) -> VideoSettings:
    import transcription_core
    main = str(config.get('output_language') or "").strip() or "English"
    return VideoSettings(
        source=_choice(config.get('video_subtitle_source', 'ask'), SOURCES, "ask"),
        source_language=video_media.language_code(config.get('video_subtitle_source_language', 'auto')) or "auto",
        backend=transcription_core.saved_backend(config),
        output_mode=_choice(config.get('video_output_mode', 'mux'), OUTPUT_MODES, "mux"),
        container=_choice(config.get('video_output_container', 'same'), CONTAINERS, "same"),
        languages=_names(config.get('video_output_languages', [])) or [main],
        ask_again=bool(config.get('video_subtitle_ask_again', True)),
        output_format=_choice(config.get('video_subtitle_output_format', 'same'), subtitle_style.FORMATS, "same"),
        style_mode=_choice(config.get('video_subtitle_style_mode', 'keep'), subtitle_style.STYLE_MODES, "keep"),
        style=str(config.get('video_subtitle_style', '') or "").strip(),
        override_styles=bool(config.get('video_subtitle_override_styles', False)),
        font_file=str(config.get('video_subtitle_font_file', '') or "").strip(),
        ocr=subtitle_ocr.load(config))


def style_values(settings: VideoSettings) -> Dict[str, Any]:
    """The config keys the style editor changes, with their values now."""
    return {'video_subtitle_style_mode': settings.style_mode, 'video_subtitle_style': settings.style,
            'video_subtitle_override_styles': settings.override_styles, 'video_subtitle_font_file': settings.font_file}


def style_summary(values: Dict[str, Any]) -> str:
    return subtitle_style.summary(values.get('video_subtitle_style_mode'), values.get('video_subtitle_style'))


def language_choices(ticked: Sequence[str]) -> List[Tuple[str, bool]]:
    """Every output language as ``(name, ticked)``: the ticked ones first, in their order."""
    return [(name, True) for name in ticked] + [(name, False) for name in TARGET_LANGUAGES if name not in ticked]


def kept_languages(config: dict, ticked: Sequence[str]) -> List[str]:
    """What Settings saves: nothing when only the main output language is ticked, so a video follows it."""
    main = str(config.get('output_language') or "").strip() or "English"
    return [] if list(ticked) == [main] else list(ticked)


# ---- question A: "Subtitles found" --------------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceChoice:
    """What is translated. ``kind``: ``track`` (``index``: the stream's number in the file) | ``ocr`` (a picture track,
    ``index`` too) | ``file`` (``path``) | ``transcribe``."""

    kind: str
    index: int = -1
    path: str = ""

    def record(self) -> dict:
        return {"kind": self.kind, "index": self.index, "path": self.path}

    @classmethod
    def from_record(cls, data: Any) -> "SourceChoice":
        data = data if isinstance(data, dict) else {}
        return cls(str(data.get("kind") or "transcribe"), int(data.get("index", -1)), str(data.get("path") or ""))


TRANSCRIBE = SourceChoice("transcribe")


def choice_of(source: Optional[SubtitleSource]) -> SourceChoice:
    if source is None:
        return TRANSCRIBE
    if source.stream is None:
        return SourceChoice("file", path=source.path)
    return SourceChoice("ocr" if source.stream.can_ocr else "track", source.stream.index)


@dataclass(frozen=True)
class SourceRow:
    """One line of the question; ``choice`` is None for a track nothing here can read."""

    label: str
    choice: Optional[SourceChoice] = None


_CODEC_NAMES = {"subrip": "SRT", "srt": "SRT", "ass": "ASS", "ssa": "SSA", "webvtt": "VTT", "mov_text": "MP4 text",
                "text": "text", "hdmv_pgs_subtitle": "PGS", "dvd_subtitle": "VobSub", "dvb_subtitle": "DVB",
                "xsub": "XSUB"}


def language_name(code: Any) -> str:
    code = video_media.language_code(code)
    return next((row[2] for row in video_media.LANGUAGES if row[0] == code), "")


def source_rows(info: MediaInfo, sidecars: Iterable[SubtitleSource]) -> List[SourceRow]:
    rows = []
    for stream in info.subtitles:
        parts = [f"Track {stream.index}", language_name(stream.language) or "unknown language",
                 _CODEC_NAMES.get(stream.codec, stream.codec.upper() or "unknown format")]
        if stream.is_text or stream.can_ocr:
            label = " · ".join(parts + ([f'"{stream.title}"'] if stream.title else [])
                               + ([READ_WITH_OCR] if stream.can_ocr else []))
            notes = (["picture subtitles"] if stream.can_ocr else []) \
                + [flag for flag in ("default", "forced") if flag in stream.flags]
            rows.append(SourceRow(label + (f" ({', '.join(notes)})" if notes else ""),
                                  SourceChoice("ocr" if stream.can_ocr else "track", stream.index)))
        else:
            rows.append(SourceRow(" · ".join(parts) + " (picture subtitles, can't be read as text)"))
    rows += [SourceRow(f"{os.path.basename(source.path)} (file next to the video)", choice_of(source))
             for source in sidecars]
    return rows


def automatic_choice(info: MediaInfo, sidecars: Iterable[SubtitleSource], settings: VideoSettings) -> SourceChoice:
    """The choice when nobody is asked: the subtitles in the wanted language when there are any (a track without a
    language counts as that language only when no other does), text before pictures, otherwise the audio."""
    if settings.source == "transcribe":
        return TRANSCRIBE
    want = video_media.language_code(settings.source_language)
    kinds = [video_media.subtitle_sources(info, sidecars), video_media.picture_sources(info)]
    if want:
        kinds = [[s for s in sources if s.language == want] or [s for s in sources if not s.language]
                 for sources in kinds]
    picked = next(filter(None, (video_media.pick_subtitle(sources, want) for sources in kinds)), None)
    if picked is None and not info.audio:   # nothing to transcribe: forced or signs subtitles are all there is
        picked = next((source for sources in kinds for source in sources), None)
    return choice_of(picked)


@dataclass
class SourceQuestion:
    """"Subtitles found". ``others``: the run has more videos, so the language row is shown; ``other_languages`` are
    ``(code, name)``, "auto" first."""

    name: str
    rows: List[SourceRow]
    selected: SourceChoice
    others: bool = False
    other_languages: List[Tuple[str, str]] = field(default_factory=list)
    other_language: str = "auto"

    @property
    def text(self) -> str:
        return SOURCE_TEXT.format(name=self.name)


@dataclass
class SourceAnswer:
    choice: SourceChoice
    other_language: str = "auto"
    dont_ask: bool = False


def source_question(videos: Sequence[Tuple[MediaInfo, Sequence[SubtitleSource]]],
                    settings: VideoSettings) -> Tuple[int, Optional[SourceQuestion]]:
    """``(which video, the question)`` about the first video that has usable subtitles; None when none has."""
    usable = [video_media.subtitle_sources(info, sidecars) + video_media.picture_sources(info)
              for info, sidecars in videos]
    at = next((n for n, sources in enumerate(usable) if sources), None)
    if at is None:
        return -1, None
    info, sidecars = videos[at]
    codes = {s.language for sources in usable for s in sources if s.language}
    if settings.source_language != "auto":
        codes.add(settings.source_language)
    languages = sorted(((code, language_name(code)) for code in codes), key=lambda row: row[1])
    selected = automatic_choice(info, sidecars, settings)
    return at, SourceQuestion(
        name=os.path.basename(info.path), rows=source_rows(info, sidecars), selected=selected, others=len(videos) > 1,
        other_languages=[("auto", ANY_LANGUAGE)] + languages, other_language=settings.source_language)


# ---- question B: "Video translation" ------------------------------------------------------------------------------

@dataclass
class OptionsQuestion:
    """"Video translation". ``transcribe``: False hides the first part. ``api_entry``: the first enabled API entry of
    the Transcription keys. ``languages``: every one offered as ``(name, ticked)``, the ticked ones first. ``style``:
    the config keys of the style editor, ``output_format`` the format it is for."""

    transcribe: bool
    api_entry: str
    backend: str
    audio_language: str
    output_mode: str
    languages: List[Tuple[str, bool]]
    style: Dict[str, Any] = field(default_factory=dict)
    output_format: str = "same"

    @property
    def backends(self) -> List[Tuple[str, str]]:
        import transcription_core
        local = BACKEND_LOCAL.replace("KoboldCpp + ", "") if transcription_core.here("this computer") != "this computer" \
            else BACKEND_LOCAL
        return [("local", transcription_core.here(local)), ("api", f"{BACKEND_API}: {self.api_entry or NO_API_ENTRY}")]


@dataclass
class OptionsAnswer:
    backend: str
    audio_language: str
    output_mode: str
    languages: List[str]
    dont_ask: bool = False
    #: the config keys the style editor changed
    style: Dict[str, Any] = field(default_factory=dict)


def audio_languages() -> List[Tuple[str, str]]:
    return [("auto", AUTO_DETECT)] + sorted(((row[0], row[2]) for row in video_media.LANGUAGES),
                                            key=lambda row: row[1])


def first_api_entry(config: dict) -> str:
    import transcription_core
    keys = config.get(transcription_core.KEYS)
    return next((str(key.get("model") or "").strip() for key in transcription_core.entries_for(keys, "api")
                 if key.get("enabled", True)), "")


def options_question(config: dict, settings: VideoSettings, transcribe: bool) -> OptionsQuestion:
    main = str(config.get('output_language') or "").strip()
    ticked = list(settings.languages)
    if main and main not in ticked:
        ticked.insert(0, main)
    return OptionsQuestion(
        transcribe=transcribe, api_entry=first_api_entry(config),
        backend="api" if settings.backend == "api" else "local", audio_language=settings.source_language,
        output_mode=settings.output_mode,
        languages=language_choices(ticked), style=style_values(settings), output_format=settings.output_format)


# ---- the answers in the settings ----------------------------------------------------------------------------------

def answered(settings: VideoSettings, source: Optional[SourceAnswer], options: OptionsAnswer,
             transcribe: bool) -> Tuple[VideoSettings, Dict[str, Any]]:
    """The run's settings after the questions, and the config keys that keep the answers for the next run."""
    changed: Dict[str, Any] = {'video_output_mode': options.output_mode,
                               'video_output_languages': list(options.languages), **options.style}
    look = load({**style_values(settings), **options.style})
    result = VideoSettings(**{**settings.__dict__, "output_mode": options.output_mode,
                              "languages": list(options.languages), "style_mode": look.style_mode, "style": look.style,
                              "override_styles": look.override_styles, "font_file": look.font_file})
    if source is not None:
        result.source = "transcribe" if source.choice.kind == "transcribe" else "existing"
        result.source_language = source.other_language
        changed['video_subtitle_source'] = result.source
    if transcribe:
        result.backend = options.backend
        result.source_language = options.audio_language
        changed['video_transcribe_backend'] = options.backend
    if source is not None or transcribe:
        changed['video_subtitle_source_language'] = result.source_language
    if options.dont_ask or (source is not None and source.dont_ask):
        result.ask_again = changed['video_subtitle_ask_again'] = False
    return result, changed
