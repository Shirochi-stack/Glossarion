"""Video and audio inputs of a translation run: their subtitles (or their speech, transcribed) are translated into
every wanted language by normal subtitle runs, then added to a copy of the file or written beside each other.

GUI-free; shared by PySide6 and Flet. Rust has the same job in ``glossarion-translator/src/video_job.rs``.

* **The run.** ``TranslationPipelineMixin`` sends every video and audio input here, whatever the output mode says.
  :meth:`VideoSubtitleMixin._prepare_video_inputs` asks its two questions once (:mod:`subtitle_settings`), gets each
  file's source subtitle and puts it in the video's place in ``selected_files``; from there the glossary pass and the
  file loop see an ordinary subtitle. :meth:`VideoSubtitleMixin._process_video_source` runs ``_process_text_file``
  once per language and then :func:`write_output`.
* **Folders.** ``<out>/<name>/source/<name>.srt`` (what is translated), ``<out>/<name>/<lang>/`` (that language's own
  subtitle workspace, with its result before the style and the output format are applied),
  ``<out>/<name>/<name>.<lang>.srt`` (or ``.ass`` / ``.vtt``) and ``<out>/<name>/<name>.translated.mkv``.
* **Picture subtitles** (PGS, VobSub, DVB) are taken out as pictures into ``<out>/<name>/source/pictures/`` and read
  one by one (:mod:`subtitle_ocr`) into that same source subtitle.
* **video_job.json** beside them records the source, each transcription part, each picture, each language and the
  output. A run
  continues from it, and the Progress Manager shows it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import subtitle_ocr
import subtitle_settings
import subtitle_style
import transcription_core
import video_media
from app_paths import _atomic_json_write
from subtitle_processor import SUBTITLE_EXTENSIONS
from subtitle_settings import SourceChoice, VideoSettings
from verified_download import cancelled

RECORD_NAME = "video_job.json"
SOURCE_FOLDER = "source"
PICTURES_FOLDER = "pictures"
MEDIA_EXTENSIONS = video_media.VIDEO_EXTENSIONS + video_media.AUDIO_EXTENSIONS
VIDEO_FILE_PATTERNS = " ".join(f"*{extension}" for extension in video_media.VIDEO_EXTENSIONS)
AUDIO_FILE_PATTERNS = " ".join(f"*{extension}" for extension in video_media.AUDIO_EXTENSIONS)

#: ``source.state``: what was done to get the subtitles; ``pending`` and ``failed`` before that.
SOURCE_STATES = {"copied": "Copied", "extracted": "Taken from the file", "transcribed": "Transcribed",
                 "read": "Read with OCR", "pending": "Pending", "failed": "Failed"}
STATUS_LABELS = {"pending": "Pending", "in progress": "In progress", "done": "Done", "failed": "Failed",
                 "muxed": "Video written", "files written": "Files written"}

ERR_NO_SPEECH = "No speech was found in {name}."
ERR_PARTS = "{failed} of {total} audio parts could not be transcribed. Run again to send only those."
ERR_NO_TEXT = "No text was found in the subtitle pictures of {name}."
ERR_PICTURES = "{failed} of {total} subtitle pictures could not be read. Run again to read only those."
ERR_NOTHING_TO_USE = "{name} has no audio track and no subtitles that can be read as text."
ERR_NO_RECORD = "This video has not been translated yet."
ERR_NO_LANGUAGE_DONE = "No language is finished yet."
ERR_NO_FONT = "The font file of the subtitle style is not there any more: {path}"
ERR_SAME_FOLDER = "{name} would use the same output folder as another selected file ({other}); it is left out."


def is_media(path: Any) -> bool:
    return str(path or "").lower().endswith(MEDIA_EXTENSIONS)


# ---- the questions ------------------------------------------------------------------------------------------------

_question: List[Any] = [None, None]


def set_question(callback: Optional[Callable[[Any], Any]], save: Optional[Callable[[Dict[str, Any]], Any]] = None) -> None:
    """``callback(question) -> answer`` shows a ``subtitle_settings.SourceQuestion`` or ``OptionsQuestion`` and returns
    its answer, None when the user closed it; ``save(values)`` keeps the answers in the config file. Without them
    (command line, the other instances of a multi-instance run) the saved answers are used."""
    _question[:] = [callback, save]


def ask(config: dict, videos: Sequence[Tuple[Any, Sequence[Any]]]) -> Optional[Tuple[VideoSettings, List[SourceChoice],
                                                                                     Dict[str, Any]]]:
    """``(settings, what to translate of each video, the config keys that keep the answers)`` for ``videos`` as
    ``(MediaInfo, sidecars)``; None when a question was closed."""
    settings = subtitle_settings.load(config)
    callback = _question[0]
    if callback is None or not settings.ask_again:
        return settings, [subtitle_settings.automatic_choice(info, files, settings) for info, files in videos], {}
    at, question = subtitle_settings.source_question(videos, settings)
    source = None
    choices = [subtitle_settings.TRANSCRIBE] * len(videos)
    if question is not None:
        source = callback(question)
        if source is None:
            return None
        rule = VideoSettings(**{**settings.__dict__, "source": "existing", "source_language": source.other_language})
        choices = [source.choice if n == at else subtitle_settings.automatic_choice(info, files, rule)
                   for n, (info, files) in enumerate(videos)]
        settings.source_language = source.other_language
    transcribe = any(choice.kind == "transcribe" for choice in choices)
    options = callback(subtitle_settings.options_question(config, settings, transcribe))
    if options is None:
        return None
    settings, changed = subtitle_settings.answered(settings, source, options, transcribe)
    return settings, choices, changed


# ---- names --------------------------------------------------------------------------------------------------------

_VARIANTS = {"simplified": "Hans", "traditional": "Hant", "brazil": "BR", "brazilian": "BR"}


def language_tag(name: Any) -> str:
    """The language in file and folder names: ``en``, ``zh-Hans`` for "Chinese (Simplified)", ``pt-BR``."""
    text = " ".join(str(name or "").split())
    code = video_media.language_code(text)
    if re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})+", text) and code:
        return text
    if not code:
        return "-".join(re.findall(r"\w+", text.lower())) or "und"
    known = next(row for row in video_media.LANGUAGES if row[0] == code)
    plain = {known[0], known[1], known[2].lower(), *known[3]}
    if text.lower() in plain:
        return code
    extra = [word for word in re.findall(r"\w+", text.lower()) if word not in plain]
    return "-".join([code] + [_VARIANTS.get(word, word) for word in extra])


# ---- video_job.json -----------------------------------------------------------------------------------------------

_RECORD_LOCK = threading.RLock()


def record_path(folder: str) -> str:
    return os.path.join(folder, RECORD_NAME)


def load_record(folder: str) -> Optional[dict]:
    try:
        with open(record_path(folder), "r", encoding="utf-8") as source:
            record = json.load(source)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and isinstance(record.get("source"), dict) else None


def change_record(folder: str, change: Callable[[dict], Any]) -> dict:
    """Apply ``change`` to the record on disk and save it whole."""
    with _RECORD_LOCK:
        record = load_record(folder) or {}
        change(record)
        os.makedirs(folder, exist_ok=True)
        _atomic_json_write(record_path(folder), record)
        return record


def source_path(folder: str, record: dict) -> str:
    name = str((record.get("source") or {}).get("file") or "")
    return os.path.join(folder, SOURCE_FOLDER, name) if name else ""


def selected_inputs(owner: Any) -> List[str]:
    """``owner.selected_files`` as the user picked them, also while a run has the source subtitles in their place."""
    files, run = list(getattr(owner, "selected_files", None) or ()), getattr(owner, "_video_run_files", None)
    return list(owner._video_selection) if run and not run.isdisjoint(files) else files


def language_entry(record: dict, tag: str) -> Optional[dict]:
    return next((entry for entry in record.get("languages") or () if entry.get("tag") == tag), None)


def work_folder(folder: str, tag: str) -> str:
    return os.path.join(folder, tag)


def _file_identity(path: str) -> dict:
    stat = os.stat(path)
    return {"size": stat.st_size, "modified": int(stat.st_mtime)}


def begin(folder: str, video: str, choice: SourceChoice, settings: VideoSettings, source_language: str = "") -> dict:
    """The record a run starts with. The one of an earlier run is continued: its transcription and source are kept
    when the file and what to translate of it are the same, a language's status when the language is still wanted, the
    output when it would have the same tracks in the same order."""
    identity = _file_identity(video)
    reading = settings.ocr.fingerprint(settings.source_language) if choice.kind == "ocr" else ""

    def change(record: dict) -> None:
        source = record.get("source") or {}
        same = (record.get("file") == identity and source.get("choice") == choice.record()
                and (choice.kind != "transcribe" or source.get("asked_language") == settings.source_language)
                and (choice.kind != "file" or os.path.isfile(choice.path)
                     and source.get("hash") == _text_hash(choice.path)))   # it was copied as it is
        if not same:
            record["source"] = {"state": "pending", "choice": choice.record(), "language": source_language,
                                "asked_language": settings.source_language, "file": source.get("file") or "",
                                "hash": source.get("hash") or "", "ocr": reading}
            record["parts"], record["pictures"] = [], []
        elif choice.kind == "ocr" and source.get("ocr") != reading:
            _pictures_pending(record)
            source["ocr"] = reading
        known = {entry.get("tag"): entry for entry in record.get("languages") or ()}
        languages = []
        for name in settings.languages:
            tag = language_tag(name)
            if all(entry["tag"] != tag for entry in languages):
                languages.append({**known.get(tag, {"tag": tag, "status": "pending", "file": ""}), "name": name})
        record.update(version=1, video=os.path.abspath(video), file=identity, languages=languages)
        output = record.get("output") or {}
        if list(known) != [entry["tag"] for entry in languages]:
            output = {"status": "pending", "file": output.get("file") or ""}
        record["output"] = _output_now(output, settings)

    return change_record(folder, change)


def _output_now(output: dict, settings: VideoSettings) -> dict:
    """The record's output with the settings of now; pending when they differ from those it was made with."""
    wanted = settings.output()
    if any(output.get(key) != value for key, value in wanted.items()):
        output = {"status": "pending", "file": output.get("file") or ""}
    return {**output, **wanted}


# ---- the source subtitle ------------------------------------------------------------------------------------------

def _text_hash(path: str) -> str:
    with open(path, "rb") as source:
        return hashlib.sha256(source.read()).hexdigest()


def _keep_source(folder: str, path: str, state: str, language: str) -> str:
    """``path`` (in the source folder) is what gets translated now; when its text changed, every language and the
    output are pending again (the finished batches that still match are kept by the subtitle run itself)."""
    digest, name = _text_hash(path), os.path.basename(path)
    for other in os.listdir(os.path.dirname(path)):
        if other != name and other.lower().endswith(SUBTITLE_EXTENSIONS):
            os.remove(os.path.join(os.path.dirname(path), other))

    def change(record: dict) -> None:
        source = record["source"]
        if source.get("hash") != digest:
            _languages_pending(record)
        source.update(state=state, file=name, hash=digest, language=language, error="")

    change_record(folder, change)
    return path


def _languages_pending(record: dict, tags: Optional[Iterable[str]] = None) -> None:
    for entry in record.get("languages") or ():
        if tags is None or entry.get("tag") in tags:
            entry["status"] = "pending"
    if record.get("output"):
        record["output"]["status"] = "pending"


def prepare_source(folder: str, info: Any, sidecars: Sequence[Any], cancel: Any = None,
                   transcribe: Optional[Callable[[], str]] = None, read: Optional[Callable[[Any], str]] = None) -> str:
    """The subtitle file to translate for the record in ``folder``, made when it is not there yet. ``transcribe`` does
    the speech (:func:`transcribe_video`), ``read(stream)`` a picture track (:func:`read_pictures`). Raises
    ``MediaError`` with the text to show."""
    record = load_record(folder) or {}
    source, ready = record.get("source") or {}, source_path(folder, record)
    if source.get("state") in ("copied", "extracted", "transcribed", "read") and os.path.isfile(ready) \
            and _text_hash(ready) == source.get("hash"):
        return ready
    stem = os.path.splitext(os.path.basename(info.path))[0]
    target = os.path.join(folder, SOURCE_FOLDER, stem)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    choice = SourceChoice.from_record(source.get("choice"))
    try:
        if choice.kind in ("track", "ocr"):
            stream = next((s for s in info.subtitles if s.index == choice.index), None)
            if stream is None:
                raise video_media.MediaError(f"{os.path.basename(info.path)} has no track {choice.index} any more.")
            if choice.kind == "ocr" and read is not None:
                return read(stream)
            path = video_media.extract_subtitle(info, stream, target, cancel)
            return _keep_source(folder, path, "extracted", stream.language)
        if choice.kind == "file":
            sidecar = next((s for s in sidecars if os.path.normcase(s.path) == os.path.normcase(choice.path)), None)
            if sidecar is None:
                raise video_media.MediaError(f"{os.path.basename(choice.path)} is not beside the video any more.")
            path = target + os.path.splitext(sidecar.path)[1].lower()
            shutil.copyfile(sidecar.path, path)
            return _keep_source(folder, path, "copied", sidecar.language)
        if transcribe is None or not info.audio:
            raise video_media.MediaError(ERR_NOTHING_TO_USE.format(name=os.path.basename(info.path)))
        return transcribe()
    except video_media.MediaCancelled:
        raise
    except Exception as exc:
        error = str(exc)
        change_record(folder, lambda r: r["source"].update(state="failed", error=error))
        raise


# ---- transcription ------------------------------------------------------------------------------------------------

def _plan(record: dict, wav: str, max_seconds: float, cancel: Any) -> List[dict]:
    """The record's parts, planned on the first run. An unfinished part that is too long for the service used now is
    cut again; finished ones stay."""
    old = [part for part in record.get("parts") or () if part.get("end", 0) > part.get("start", 0)]
    if old and all(p.get("status") == "done" or p["end"] - p["start"] <= max_seconds + 0.001 for p in old):
        return old
    duration = video_media.wav_seconds(wav)
    silences = video_media.detect_silences(wav, cancel) if duration > max_seconds else []
    if not old:
        old = [{"start": 0.0, "end": duration, "status": "pending"}]
    parts: List[dict] = []
    for part in old:
        if part.get("status") == "done":
            parts.append(part)
            continue
        start, end = part["start"], part["end"]
        inside = [(max(a, start) - start, min(b, end) - start) for a, b in silences if b > start and a < end]
        parts += [{"start": start + cut.start, "end": start + cut.end, "status": "pending"}
                  for cut in video_media.plan_parts(end - start, inside, max_seconds)]
    return parts


def transcribe_video(folder: str, info: Any, language: str, send: Callable[[str, float], Sequence[Any]], max_bytes: int,
                     workers: int = 1, cancel: Any = None, log: Callable[[str], Any] = print) -> str:
    """Transcribe the audio in parts and write the source subtitle and the transcript. ``send(wav, start) -> cues``
    sends one part (``UnifiedClient.transcribe_audio``) that starts at ``start`` seconds; ``workers`` parts at once. Every part's answer is saved, so a later run
    sends only the parts that are missing."""
    name = os.path.basename(info.path)
    stem = os.path.splitext(name)[0]
    source_folder = os.path.join(folder, SOURCE_FOLDER)
    wav = os.path.join(source_folder, "audio.wav")
    stream = video_media.pick_audio(info, language)
    record = load_record(folder) or {}
    parts = [part for part in record.get("parts") or ()]
    if not parts or any(part.get("status") != "done" for part in parts):
        log(f"🎧 Taking the audio out of {name}...")
        video_media.extract_audio(info, wav, stream, cancel)
        parts = _plan(record, wav, video_media.seconds_that_fit(max_bytes), cancel)
        for part in parts:
            if part["status"] != "done":
                part["status"] = "pending"
        change_record(folder, lambda r: r.update(parts=parts))
        _send_parts(folder, wav, parts, send, workers, cancel, log)
        _remove(wav)
        parts = (load_record(folder) or {}).get("parts") or []
        failed = [part for part in parts if part.get("status") != "done"]
        if cancelled(cancel):
            raise video_media.MediaCancelled(video_media.ERR_STOPPED)
        if failed:
            error = next((part["error"] for part in failed if part.get("error")), "")
            raise video_media.MediaError(
                " ".join(filter(None, (ERR_PARTS.format(failed=len(failed), total=len(parts)), error))))
    cues = transcription_core.split_cues(transcription_core.merge_parts(
        (part["start"], part["end"], [transcription_core.Cue(*cue) for cue in part.get("cues") or ()])
        for part in parts))
    if not cues:
        raise video_media.MediaError(ERR_NO_SPEECH.format(name=name))
    path = os.path.join(source_folder, stem + ".srt")
    os.makedirs(source_folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as target:
        target.write(transcription_core.to_srt(cues))
    spoken = video_media.language_code(language) or (stream.language if stream else "")
    taken = {entry.get("tag") for entry in (load_record(folder) or {}).get("languages") or ()}
    transcript = f"{stem}.{spoken if spoken and spoken not in taken else 'original'}.srt"
    shutil.copyfile(path, os.path.join(folder, transcript))
    log(f"📝 Transcript: {len(cues)} subtitles in {transcript}")
    return _keep_source(folder, path, "transcribed", spoken)


def _send_parts(folder: str, wav: str, parts: List[dict], send: Callable[[str, float], Sequence[Any]], workers: int,
                cancel: Any, log: Callable[[str], Any]) -> None:
    stop = threading.Event()   # an answer that every other part would get too (no key, wrong model, declined download)
    waiting = [n for n, part in enumerate(parts) if part["status"] != "done"]
    log(f"🎙️ Transcribing {len(waiting)} of {len(parts)} audio part(s)")

    def note(number: int, **values: Any) -> None:
        change_record(folder, lambda record: record["parts"][number].update(values))

    def work(number: int) -> None:
        if stop.is_set() or cancelled(cancel):
            return
        part, path = parts[number], wav
        if len(parts) > 1:
            path = os.path.join(os.path.dirname(wav), f"part_{number + 1:03d}.wav")
            video_media.cut_wav(wav, video_media.AudioPart(number, part["start"], part["end"]), path)
        try:
            note(number, status="in progress", error="")
            cues = [[cue.start, cue.end, cue.text] for cue in send(path, part["start"])]
            note(number, status="done", cues=cues)
            log(f"🎙️ Part {number + 1}/{len(parts)} transcribed ({len(cues)} lines)")
        except Exception as exc:
            kind = getattr(exc, "error_type", "")
            if kind == "cancelled" and cancelled(cancel):
                note(number, status="pending")
                return
            if kind in ("cancelled", "validation"):
                stop.set()
            note(number, status="failed", error=str(exc))
            log(f"❌ Part {number + 1}/{len(parts)} could not be transcribed: {exc}")
        finally:
            if path != wav:
                _remove(path)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(waiting) or 1)),
                            thread_name_prefix="Transcribe") as pool:
        for future in as_completed([pool.submit(work, number) for number in waiting]):
            future.result()


# ---- picture subtitles ----------------------------------------------------------------------------------------------

def _pictures_pending(record: dict) -> None:
    for picture in record.get("pictures") or ():
        picture.update(status="pending", text="", error="")
    record["source"]["state"] = "pending"


def read_pictures(folder: str, info: Any, stream: Any,
                  open_reader: Callable[[List[str]], Tuple[Callable[[str], str], int, str]], cancel: Any = None,
                  log: Callable[[str], Any] = print) -> str:
    """Read the pictures of a subtitle track and write the source subtitle. ``open_reader(files) -> (read, workers,
    language)``: ``read(file) -> text`` reads one picture, ``workers`` of them at once. Every picture's text is saved, so
    a later run reads only those that are missing."""
    name = os.path.basename(info.path)
    source_folder = os.path.join(folder, SOURCE_FOLDER)
    place = os.path.join(source_folder, PICTURES_FOLDER)
    pictures = [dict(picture) for picture in (load_record(folder) or {}).get("pictures") or ()]
    language = (load_record(folder) or {})["source"].get("language") or stream.language
    if not pictures or any(p.get("status") != "done" and not os.path.isfile(os.path.join(place, p["file"]))
                           for p in pictures):
        log(f"🖼️ Taking the subtitle pictures out of {name}...")
        done = {(p["start"], p["end"]): p for p in pictures if p.get("status") == "done"}
        pictures = [done.get((p.start, p.end)) or {"start": p.start, "end": p.end, "file": os.path.basename(p.path),
                                                   "status": "pending", "text": "", "error": ""}
                    for p in video_media.extract_pictures(info, stream, place, cancel, log)]
        change_record(folder, lambda r: r.update(pictures=pictures))
    if any(picture["status"] != "done" for picture in pictures):
        read, workers, language = open_reader([os.path.join(place, picture["file"]) for picture in pictures])
        _read_all(folder, place, pictures, read, workers, cancel, log)
        if cancelled(cancel):
            raise video_media.MediaCancelled(video_media.ERR_STOPPED)
        failed = [picture for picture in pictures if picture["status"] != "done"]
        if failed:
            error = next((picture["error"] for picture in failed if picture["error"]), "")
            raise video_media.MediaError(
                " ".join(filter(None, (ERR_PICTURES.format(failed=len(failed), total=len(pictures)), error))))
    cues: List[transcription_core.Cue] = []
    for picture in pictures:
        if not picture["text"]:
            continue
        if cues and cues[-1].text == picture["text"] and picture["start"] - cues[-1].end <= 100:
            cues[-1] = transcription_core.Cue(cues[-1].start, picture["end"], picture["text"])   # a fade
        else:
            cues.append(transcription_core.Cue(picture["start"], picture["end"], picture["text"]))
    if not cues:
        raise video_media.MediaError(ERR_NO_TEXT.format(name=name))
    path = os.path.join(source_folder, os.path.splitext(name)[0] + ".srt")
    with open(path, "w", encoding="utf-8", newline="\n") as target:
        target.write(transcription_core.to_srt(cues))
    log(f"📝 {len(cues)} subtitles read from {len(pictures)} pictures")
    return _keep_source(folder, path, "read", language)


def _read_all(folder: str, place: str, pictures: List[dict], read: Callable[[str], str], workers: int, cancel: Any,
              log: Callable[[str], Any]) -> None:
    stop = threading.Event()   # an answer that every other picture would get too (no key, a model without vision)
    lock = threading.Lock()
    waiting = [n for n, picture in enumerate(pictures) if picture["status"] != "done"]
    saved, done = [time.monotonic()], [0]
    log(f"🔤 Reading {len(waiting)} of {len(pictures)} subtitle pictures")

    def note(number: int, **values: Any) -> None:
        """Hundreds of pictures a minute: the record is written once a second."""
        with lock:
            pictures[number].update(values)
            if values["status"] == "done":
                done[0] += 1
                if done[0] % 50 == 0:
                    log(f"🔤 {done[0]}/{len(waiting)} pictures read")
            if time.monotonic() - saved[0] >= 1:
                change_record(folder, lambda record: record.update(pictures=pictures))
                saved[0] = time.monotonic()

    def work(number: int) -> None:
        if stop.is_set() or cancelled(cancel):
            return
        try:
            note(number, status="in progress", error="")
            note(number, status="done", text=read(os.path.join(place, pictures[number]["file"])))
        except Exception as exc:
            kind = getattr(exc, "error_type", "")
            if cancelled(cancel):
                note(number, status="pending")
                return
            if kind in ("cancelled", "validation", "no_keys"):
                stop.set()
            note(number, status="failed", error=str(exc))
            log(f"❌ Subtitle picture {number + 1}/{len(pictures)} could not be read: {exc}")

    try:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(waiting))), thread_name_prefix="SubtitleOCR") as pool:
            for future in as_completed([pool.submit(work, number) for number in waiting]):
                future.result()
    finally:
        change_record(folder, lambda record: record.update(pictures=pictures))


def reread_pictures(folder: str) -> None:
    """"Read the pictures again": the next run reads every picture and translates the lines that changed."""
    if not (load_record(folder) or {}).get("pictures"):
        raise video_media.MediaError(ERR_NO_RECORD)

    def change(record: dict) -> None:
        _pictures_pending(record)
        _languages_pending(record)

    change_record(folder, change)


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


# ---- the output ---------------------------------------------------------------------------------------------------

_LRC_LINE = re.compile(r"^((?:\[\d+:\d+(?:[.:]\d+)?\])+)(.*)$")
_SBV_CUE = re.compile(r"^\s*(\d+):(\d+):(\d+)[.,](\d+)\s*,\s*(\d+):(\d+):(\d+)[.,](\d+)\s*$")


def _clock(hours: Any, minutes: Any, seconds: Any, fraction: Any = "") -> int:
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(str(fraction or "0").ljust(3, "0")[:3])


def lyrics_to_srt(text: str, extension: str) -> str:
    """An ``.lrc`` or ``.sbv`` file as SRT: the formats a video can't hold. A lyric line lasts until the next one, at
    most seven seconds."""
    cues: List[transcription_core.Cue] = []
    if extension == ".sbv":
        for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
            lines = [line for line in block.split("\n") if line.strip()]
            match = _SBV_CUE.match(lines[0]) if lines else None
            if match and len(lines) > 1:
                cues.append(transcription_core.Cue(_clock(*match.groups()[:4]), _clock(*match.groups()[4:]),
                                                   "\n".join(lines[1:])))
        return transcription_core.to_srt(cues)
    offset = re.search(r"^\[offset:\s*([+-]?\d+)\s*\]", text, re.IGNORECASE | re.MULTILINE)
    shift = int(offset.group(1)) if offset else 0
    timed = []
    for line in text.splitlines():
        match = _LRC_LINE.match(line.strip())
        for minutes, seconds, fraction in re.findall(r"\[(\d+):(\d+)(?:[.:](\d+))?\]", match.group(1)) if match else ():
            timed.append((max(0, _clock(0, minutes, seconds, fraction) - shift), match.group(2).strip()))
    timed.sort(key=lambda row: row[0])
    for number, (start, words) in enumerate(timed):
        following = timed[number + 1][0] if number + 1 < len(timed) else start + transcription_core.MAX_MS
        if words and following > start:
            cues.append(transcription_core.Cue(start, min(following, start + transcription_core.MAX_MS), words))
    return transcription_core.to_srt(cues)


def _base_file(folder: str, entry: dict) -> str:
    """A language's own result, before the style and the output format; "" when it is not there."""
    path = os.path.join(folder, entry.get("base") or entry.get("file") or "?")
    return path if os.path.isfile(path) else ""


def publish_language(folder: str, tag: str) -> str:
    """Write a finished language beside the video's others, in the output format and with the style. Returns the file.
    One that was already made from the same text and settings is left alone (it may have been edited)."""
    record = load_record(folder) or {}
    entry, output = language_entry(record, tag) or {}, record.get("output") or {}
    base = _base_file(folder, entry)
    if not base:
        raise video_media.MediaError(ERR_NO_LANGUAGE_DONE)
    fmt = output.get("format") or "same"
    stem, extension = os.path.splitext(os.path.basename(base))
    extension = extension.lower()
    override = bool(output.get("override_styles")) and extension in (".ass", ".ssa")
    style = subtitle_style.active_style(output.get("style_mode"), output.get("style"), override)
    made = hashlib.sha256(json.dumps([_text_hash(base), fmt, style, override], ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()
    path = os.path.join(folder, entry.get("file") or "?")
    if entry.get("base") and entry.get("made") == made and os.path.isfile(path):
        return path
    from subtitle_processor import _decode_subtitle
    text = before = _decode_subtitle(base)[0]
    if extension in (".lrc", ".sbv") and (style or fmt != "same"):
        text, extension = lyrics_to_srt(text, extension), ".srt"
    text, extension = subtitle_style.convert(text, extension, fmt, style, override)
    path = os.path.join(folder, stem + extension)
    if text != before:
        with open(path, "w", encoding="utf-8", newline="") as target:
            target.write(text)
    elif os.path.normcase(path) != os.path.normcase(base):
        shutil.copyfile(base, path)
    old = entry.get("file")
    if entry.get("base") and old and old != os.path.basename(path):
        _remove(os.path.join(folder, old))   # the file in the other format
    change_record(folder, lambda r: language_entry(r, tag).update(file=os.path.basename(path), made=made))
    return path


def write_output(folder: str, cancel: Any = None, log: Callable[[str], Any] = print, info: Any = None,
                 config: Optional[dict] = None) -> str:
    """The last step, from the record: the copy with the finished languages added as tracks, or only their files.
    With ``config`` ("Make the output again") the output settings of now are used. Returns what was written. Raises
    ``MediaError`` with the text to show."""
    record = load_record(folder)
    if record is None:
        raise video_media.MediaError(ERR_NO_RECORD)
    if config is not None:
        settings = subtitle_settings.load(config)
        record = change_record(folder, lambda r: r.update(output=_output_now(r.get("output") or {}, settings)))
    done = [entry for entry in record.get("languages") or ()
            if entry.get("status") == "done" and _base_file(folder, entry)]
    output = record.get("output") or {}
    converted: List[str] = []
    try:
        if not done:
            raise video_media.MediaError(ERR_NO_LANGUAGE_DONE)
        files = [publish_language(folder, entry["tag"]) for entry in done]
        if output.get("mode") == "files":
            change_record(folder, lambda r: r["output"].update(status="files written", file="", error=""))
            log(f"✅ {len(done)} subtitle file(s) in {folder}")
            return folder
        video_media.install_tools(log, cancel)
        info = info or video_media.probe(record["video"], cancel)
        style = subtitle_style.active_style(output.get("style_mode"), output.get("style"))
        tracks = []
        for entry, path in zip(done, files):
            extension = os.path.splitext(path)[1].lower()
            styled_vtt = extension == ".vtt" and style
            if styled_vtt or extension in (".lrc", ".sbv"):
                from subtitle_processor import _decode_subtitle
                text = _decode_subtitle(path)[0]
                text = subtitle_style.video_track(text, style) if styled_vtt else lyrics_to_srt(text, extension)
                extension = ".ass" if styled_vtt else ".srt"
                path = os.path.join(folder, SOURCE_FOLDER, f"{entry['tag']}.track{extension}.tmp{extension}")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8", newline="\n") as target:
                    target.write(text)
                converted.append(path)
            tracks.append(video_media.MuxTrack(path, entry["name"]))
        container = output.get("container") or "same"
        warning = video_media.style_warning(info, container)
        styled = any(track.path.lower().endswith((".ass", ".ssa")) for track in tracks)
        if warning and styled:
            log(f"⚠️ {warning}")
        font = str(output.get("font_file") or "") if styled and output.get("style_mode") == "custom" else ""
        if font and not os.path.isfile(font):
            log(f"⚠️ {ERR_NO_FONT.format(path=font)}")
            font = ""
        target = os.path.join(folder, video_media.output_name(info, container))
        log(f"🎬 Adding {len(tracks)} subtitle track(s) to {os.path.basename(target)}...")
        video_media.mux(info, tracks, target, container, fonts=[font] if font else [], cancel=cancel, log=log)
        old = output.get("file")
        change_record(folder, lambda r: r["output"].update(status="muxed", file=os.path.basename(target), error=""))
        if old and old != os.path.basename(target):
            _remove(os.path.join(folder, old))   # the copy of the other container choice
        log(f"✅ {target}")
        return target
    except video_media.MediaCancelled:
        change_record(folder, lambda r: r["output"].update(status="pending"))
        raise
    except Exception as exc:
        error = str(exc)
        change_record(folder, lambda r: r.setdefault("output", {}).update(status="failed", error=error))
        raise
    finally:
        for path in converted:
            _remove(path)


# ---- the Progress Manager -----------------------------------------------------------------------------------------

def _time_text(seconds: Any) -> str:
    seconds = int(float(seconds or 0))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}" if seconds >= 3600 \
        else f"{seconds // 60}:{seconds % 60:02d}"


def stage_rows(folder: str, record: Optional[dict]) -> List[dict]:
    """The video's page of the Progress Manager: ``{kind, key, label, status, text, detail}`` with ``kind`` source |
    pictures | part | language | output, ``status`` a key of :data:`STATUS_LABELS` or :data:`SOURCE_STATES`."""
    if record is None:
        return []
    source = record.get("source") or {}
    state = str(source.get("state") or "pending")
    spoken = subtitle_settings.language_name(source.get("language"))
    rows = [{"kind": "source", "key": "source", "label": f"Subtitles{f' ({spoken})' if spoken else ''}",
             "status": state, "text": SOURCE_STATES.get(state, state),
             "detail": source.get("error") or source.get("file") or ""}]
    choice = source.get("choice") or {}
    pictures = record.get("pictures") or () if choice.get("kind") == "ocr" else ()
    if pictures:
        count = {status: sum(picture.get("status") == status for picture in pictures) for status in STATUS_LABELS}
        status = next((status for status in ("in progress", "failed") if count[status]),
                      "done" if count["done"] == len(pictures) else "pending")
        error = next((picture["error"] for picture in pictures if picture.get("error")), "")
        rows.append({"kind": "pictures", "key": "pictures", "label": "Subtitle pictures", "status": status,
                     "text": STATUS_LABELS[status], "detail": f"{count['done']} of {len(pictures)} read"
                     + (f", {count['failed']} failed: {error}" if count["failed"] else "")})
    for number, part in enumerate(record.get("parts") or () if choice.get("kind") == "transcribe" else ()):
        status = str(part.get("status") or "pending")
        rows.append({"kind": "part", "key": number, "status": status, "text": STATUS_LABELS.get(status, status),
                     "label": f"Audio part {number + 1} · {_time_text(part.get('start'))} to "
                              f"{_time_text(part.get('end'))}",
                     "detail": part.get("error") or (f"{len(part.get('cues') or ())} lines" if status == "done" else "")})
    for entry in record.get("languages") or ():
        status = str(entry.get("status") or "pending")
        rows.append({"kind": "language", "key": entry["tag"], "label": entry.get("name") or entry["tag"],
                     "status": status, "text": STATUS_LABELS.get(status, status),
                     "detail": entry.get("error") or entry.get("file") or ""})
    output = record.get("output") or {}
    status = str(output.get("status") or "pending")
    rows.append({"kind": "output", "key": "output", "status": status, "text": STATUS_LABELS.get(status, status),
                 "label": "Output: " + dict(subtitle_settings.OUTPUT_MODES).get(output.get("mode"), "video"),
                 "detail": output.get("error") or output.get("file") or ""})
    return rows


def language_views(folder: str, record: Optional[dict]) -> List[Tuple[str, str, str]]:
    """``(language, source subtitle, work folder)`` of every language that can be opened as subtitle progress."""
    source = source_path(folder, record) if record else ""
    if not source or not os.path.isfile(source):
        return []
    return [(entry.get("name") or entry["tag"], source, work_folder(folder, entry["tag"]))
            for entry in record.get("languages") or ()]


def row_file(folder: str, record: Optional[dict], row: dict) -> str:
    """The file a row of :func:`stage_rows` is about; "" while there is none."""
    record = record or {}
    if row["kind"] == "source":
        path = source_path(folder, record)
    else:
        name = {"language": (language_entry(record, row["key"]) or {}).get("file"),
                "output": (record.get("output") or {}).get("file")}.get(row["kind"])
        path = os.path.join(folder, name) if name else ""
    return path if path and os.path.isfile(path) else ""


def result_files(folder: str) -> List[str]:
    """What a run made in ``folder``: the video first, then the subtitle file of each finished language."""
    record = load_record(folder)
    rows = stage_rows(folder, record)
    rows = [row for row in rows if row["kind"] == "output"] + [row for row in rows if row["kind"] == "language"]
    return list(filter(None, (row_file(folder, record, row) for row in rows
                              if row["status"] in ("done", "muxed", "files written"))))


def progress_folder(folder: str) -> str:
    """The workspace whose batches are being translated: the language in progress of a video, else ``folder``."""
    entry = next((entry for entry in (load_record(folder) or {}).get("languages") or ()
                  if entry.get("status") == "in progress"), None)
    return work_folder(folder, entry["tag"]) if entry else folder


def video_of(source: str) -> str:
    """The video a source subtitle was made from; "" for any other file."""
    folder, inside = os.path.split(os.path.dirname(os.path.abspath(source)))
    video = str((load_record(folder) or {}).get("video") or "") if inside == SOURCE_FOLDER else ""
    return video if video and os.path.isfile(video) else ""


def video_folder(work: str) -> str:
    """The video's folder when ``work`` is the workspace of one of its languages, else ""."""
    folder, tag = os.path.split(os.path.abspath(work))
    record = load_record(folder)
    return folder if record and language_entry(record, tag) else ""


def raw_of(folder: str) -> str:
    """What a workspace translates: the video of a video's folder, the source subtitle of a language's; else ""."""
    record, above = load_record(folder), video_folder(folder)
    path = str(record.get("video") or "") if record else source_path(above, load_record(above) or {}) if above else ""
    return path if path and os.path.isfile(path) else ""


def _batches_between(folder: str, tag: str, start: float, end: float) -> List[int]:
    """The batches of a language whose lines are shown between two times (seconds) of the transcript."""
    try:
        with open(os.path.join(work_folder(folder, tag), "subtitle_manifest.json"), "r", encoding="utf-8") as source:
            manifest = json.load(source)
        with open(source_path(folder, load_record(folder) or {}), "r", encoding="utf-8", newline="") as source:
            text = source.read()
    except (OSError, ValueError, KeyError):
        return []
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != manifest.get("source_hash"):
        return []   # the transcript is newer than this language's run: the run compares every batch itself
    times = [(match.end(), _clock(*match.groups()[:4]) / 1000, _clock(*match.groups()[4:]) / 1000) for match in
             re.finditer(r"(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)", text)]
    shown = {}
    at = 0
    for segment in sorted(manifest.get("segments") or (), key=lambda row: row["start"]):
        while at + 1 < len(times) and times[at + 1][0] <= segment["start"]:
            at += 1
        if times:
            shown[str(segment["id"])] = times[at][1:]
    return [int(batch["num"]) for batch in manifest.get("batches") or ()
            if any(shown[i][0] < end and shown[i][1] > start for i in map(str, batch["segment_ids"]) if i in shown)]


def _mark_batches(folder: str, record: dict, entry: dict, config: dict, numbers: Optional[Sequence[int]],
                  owner: Any = None) -> None:
    """Mark batches (None: all) of a language for retranslation, the way the Progress Manager does it."""
    import progress_actions
    import progress_core
    work = work_folder(folder, entry["tag"])
    source = source_path(folder, record)
    if not os.path.isfile(os.path.join(work, "translation_progress.json")) or not os.path.isfile(source):
        return
    book = progress_core.build_book_progress(source, config, owner=owner, fixed_output_dir=work)
    if book is None:
        return
    rows = []
    for row in book.rows:
        match = re.search(r"^subtitle:.*:(\d+)$", str(row.info.get("progress_key") or ""))
        if match and (numbers is None or int(match.group(1)) in numbers):
            rows.append(row)
    if rows:
        plan, _result = progress_actions.retranslate_rows(book, rows)
        if plan.refusal:
            raise video_media.MediaError(plan.refusal[2])


def retranslate_language(folder: str, tag: str, config: dict, owner: Any = None) -> None:
    """"Retranslate language": the next run translates all of it again."""
    record = load_record(folder)
    entry = language_entry(record, tag) if record else None
    if entry is None:
        raise video_media.MediaError(ERR_NO_RECORD)
    _mark_batches(folder, record, entry, config, None, owner)
    change_record(folder, lambda r: _languages_pending(r, (tag,)))


def retranscribe_parts(folder: str, numbers: Iterable[int], config: dict, owner: Any = None) -> None:
    """"Transcribe again": the next run sends these parts, rebuilds the transcript and translates the batches that
    cover them."""
    record = load_record(folder)
    parts = (record or {}).get("parts") or []
    numbers = [number for number in numbers if 0 <= number < len(parts)]
    if not numbers:
        raise video_media.MediaError(ERR_NO_RECORD)
    for entry in record.get("languages") or ():
        batches = {batch for number in numbers
                   for batch in _batches_between(folder, entry["tag"], parts[number]["start"], parts[number]["end"])}
        if batches:
            _mark_batches(folder, record, entry, config, sorted(batches), owner)

    def change(record: dict) -> None:
        for number in numbers:
            record["parts"][number] = {"start": parts[number]["start"], "end": parts[number]["end"],
                                       "status": "pending"}
        record["source"]["state"] = "pending"
        _languages_pending(record)

    change_record(folder, change)


# ---- the run ------------------------------------------------------------------------------------------------------

def _language_finished(folder: str, entry: dict) -> bool:
    """Nothing is left to do for the language: its file is there and no batch waits for a translation."""
    if entry.get("status") != "done" or not _base_file(folder, entry):
        return False
    try:
        with open(os.path.join(work_folder(folder, entry["tag"]), "translation_progress.json"), "r",
                  encoding="utf-8") as source:
            chapters = json.load(source).get("chapters") or {}
    except (OSError, ValueError, AttributeError):
        return False
    return bool(chapters) and all(
        str(row.get("status") or "").startswith("completed") for row in chapters.values() if isinstance(row, dict))


class VideoSubtitleMixin:
    """The run's half (a base of ``TranslationPipelineMixin``); ``self`` is the desktop window or a headless owner."""

    #: while a run translates video sources: ``{normcase(source path): {...}}``, see _prepare_video_inputs
    _video_sources: Optional[dict] = None
    #: the inputs the run works on; ``_video_selection`` holds them as the user selected them
    _video_run_files: Optional[frozenset] = None
    #: the language being translated: ``{name, first, first_work, source}``, ``first`` the name of the first one
    _video_language: Optional[dict] = None

    def _video_cancelled(self) -> bool:
        return bool(getattr(self, "stop_requested", False)) or os.environ.get("TRANSLATION_CANCELLED") == "1" \
            or os.environ.get("GRACEFUL_STOP") == "1"

    def _prepare_video_inputs(self) -> bool:
        """Put each video's source subtitle in its place in ``selected_files``. False: nothing is left to translate
        (the questions were closed, Stop, or no video could be prepared)."""
        inputs = list(self.selected_files or ())
        videos = [path for path in inputs if is_media(path) and os.path.isfile(path)]
        if not videos:
            return True
        self._video_selection = list(inputs)
        self._video_mode_before = getattr(self, "_translation_run_output_mode_override", None)
        self._video_sources = {}
        if len(videos) == len(inputs):   # the output mode says nothing about videos (nor should it skip their glossary)
            self._translation_run_output_mode_override = "text"
        found, folders, failed = [], {}, set()
        for path in videos:
            folder = os.path.abspath(self._resolve_translation_output_dir(path))
            try:
                other = folders.setdefault(os.path.normcase(folder), path)
                if other != path:
                    raise video_media.MediaError(ERR_SAME_FOLDER.format(name=os.path.basename(path),
                                                                        other=os.path.basename(other)))
                video_media.install_tools(self.append_log, self._video_cancelled)
                self.append_log(f"🎬 Reading {os.path.basename(path)}...")
                info = video_media.probe(path, self._video_cancelled)
                sidecars = video_media.find_sidecars(path)
                if not info.audio and not video_media.subtitle_sources(info, sidecars) \
                        and not video_media.picture_sources(info):
                    raise video_media.MediaError(ERR_NOTHING_TO_USE.format(name=os.path.basename(path)))
                found.append((path, folder, info, sidecars))
            except video_media.MediaCancelled:
                return False
            except video_media.MediaError as exc:
                self.append_log(f"❌ {exc}")
                failed.add(path)
                if isinstance(exc, video_media.MediaToolsMissing):
                    failed.update(videos)
                    found = []
                    break
        if found:
            answers = ask(self.config, [(info, sidecars) for _path, _folder, info, sidecars in found])
            if answers is None or self._video_cancelled():
                self.append_log("⏹️ Translation not started: the video questions were closed.")
                return False
            settings, choices, changed = answers
            if changed:
                self.config.update(changed)
                if _question[1] is not None:
                    _question[1](changed)
            for (path, folder, info, sidecars), choice in zip(found, choices):
                source = self._prepare_video_source(path, folder, info, sidecars, choice, settings)
                if self._video_cancelled():
                    return False
                if not source:
                    failed.add(path)
                    continue
                self._video_sources[os.path.normcase(os.path.abspath(source))] = {
                    "video": path, "folder": folder, "info": info}
                glossaries = getattr(self, "manual_glossary_map", None)
                if isinstance(glossaries, dict):
                    glossary = glossaries.get(path) or glossaries.get(os.path.normpath(os.path.abspath(path)))
                    if glossary:
                        glossaries[source] = glossary
                inputs = [source if item == path else item for item in inputs]
        self._video_inputs_failed = len(failed)
        inputs = [item for item in inputs if item not in failed]
        if inputs:
            self.selected_files, self._video_run_files = inputs, frozenset(inputs)
        return bool(inputs)

    def _prepare_video_source(self, path, folder, info, sidecars, choice, settings) -> str:
        """The source subtitle of one video; "" when it could not be made (the reason is in the log)."""
        name = os.path.basename(path)
        try:
            begin(folder, path, choice, settings)
            source = prepare_source(folder, info, sidecars, self._video_cancelled,
                                    lambda: self._transcribe_video(folder, info, settings),
                                    lambda stream: self._read_video_pictures(folder, info, stream, settings))
            record = load_record(folder) or {}
            wanted = ", ".join(entry["name"] for entry in record.get("languages") or ())
            state = SOURCE_STATES[record["source"]["state"]]
            self.append_log(f"📝 {name}: {state[0].lower()}{state[1:]}; translating into {wanted}")
            return source
        except video_media.MediaCancelled:
            self.append_log("⏹️ Stopped. The next run continues from here.")
        except Exception as exc:
            self.append_log(f"❌ {name}: {exc}")
        return ""

    def _transcribe_video(self, folder, info, settings) -> str:
        """:func:`transcribe_video` with the Transcription keys and the run's batch size and delays."""
        import koboldpull
        import large_env
        from job_runner import scoped_process_state
        from unified_api_client import UnifiedClient
        state = scoped_process_state().snapshot()
        try:
            api_key = self.api_key_entry.text()
            large_env.update_env(self._get_environment_variables(info.path, api_key))
            backend = transcription_core.configure_key_pool(self.config, settings.backend, self.append_log)
            entries = transcription_core.entries_for(self.config.get(transcription_core.KEYS), backend)
            if self.config.get(transcription_core.TOGGLE) and not any(entry.get("enabled", True) for entry in entries):
                raise video_media.MediaError(transcription_core.NO_API_KEYS if backend == "api"
                                             else transcription_core.NO_LOCAL)
            profiles = self.config.get("prompt_profiles")
            prompt = profiles.get(transcription_core.PROFILE_NAME) if isinstance(profiles, dict) else None
            client = UnifiedClient(model=self.model_var, api_key=api_key or "dummy-key-for-dedicated-endpoint",
                                   output_dir=folder)
            terms = self._video_glossary_terms(info.path)
            batch = bool(self.batch_translation_var)
            return transcribe_video(
                folder, info, settings.source_language,
                lambda wav, start: client.transcribe_audio(wav, settings.source_language, prompt, terms, start),
                transcription_core.max_part_bytes(entries), int(self.batch_size_var) if batch else 1,
                self._video_cancelled, self.append_log)
        finally:
            koboldpull.transcription_done()
            state.restore()

    def _read_video_pictures(self, folder, info, stream, settings) -> str:
        """:func:`read_pictures` with the model chosen under Settings > Subtitles."""
        ocr = settings.ocr
        spoken = stream.language or video_media.language_code(settings.source_language)

        def text_of(answer: str) -> str:
            return subtitle_ocr.clean_text(answer, ocr.skip_pinyin, ocr.skip_romanization)

        def open_local(files):
            reader, language = subtitle_ocr.open_local(ocr, spoken, files, self.append_log, self._video_cancelled)
            return lambda path: text_of(reader.read(path)), 1, language

        if not ocr.uses_keys:
            return read_pictures(folder, info, stream, open_local, self._video_cancelled, self.append_log)
        import large_env
        from job_runner import scoped_process_state
        from unified_api_client import UnifiedClient
        state = scoped_process_state().snapshot()
        try:
            api_key = self.api_key_entry.text()
            large_env.update_env(self._get_environment_variables(info.path, api_key))
            large_env.update_env({"SEND_INTERVAL_SECONDS": str(ocr.api_delay), "SEND_INTERVAL_MAX_SECONDS": ""})
            subtitle_ocr.configure_key_pool(self.config, ocr, self.append_log, self.model_var)
            client = UnifiedClient(model=self.model_var, api_key=api_key or "dummy-key-for-dedicated-endpoint",
                                   output_dir=folder)

            def read(path):
                return text_of(client.read_subtitle_picture(
                    subtitle_ocr.picture_bytes(path, ocr.flatten), ocr.system_prompt, ocr.user_prompt, ocr.key_model))

            return read_pictures(folder, info, stream, lambda _files: (read, ocr.workers, spoken),
                                 self._video_cancelled, self.append_log)
        finally:
            state.restore()

    def _video_glossary_terms(self, path) -> List[str]:
        """The names of the glossary the user loaded for this file, for the Transcription prompt."""
        glossaries = getattr(self, "manual_glossary_map", None)
        glossary = (glossaries.get(path) or glossaries.get(os.path.normpath(os.path.abspath(path)))) \
            if isinstance(glossaries, dict) else None
        glossary = glossary or (getattr(self, "manual_glossary_path", None)
                                if getattr(self, "manual_glossary_manually_loaded", False) else None)
        if not glossary or self._current_auto_glossary_mode() == "no_glossary":
            return []
        try:
            from glossary_usage import parse_glossary_file
            return [str(entry["raw_name"]) for entry in parse_glossary_file(glossary)]
        except Exception as exc:
            self.append_log(f"⚠️ The glossary could not be read for the transcription: {exc}")
            return []

    def _restore_video_inputs(self) -> None:
        """The end of the run: the videos are the selection again."""
        if self._video_sources is None:
            return
        self.selected_files = selected_inputs(self)
        self._video_run_files = None
        glossaries = getattr(self, "manual_glossary_map", None)
        groups = getattr(self, "_subtitle_zip_output_groups", None)
        for source in self._video_sources:
            for mapping in (glossaries, groups):
                if isinstance(mapping, dict):
                    for key in [key for key in mapping if os.path.normcase(os.path.abspath(str(key))) == source]:
                        del mapping[key]
        self._video_sources = self._video_language = None
        self._translation_run_output_mode_override = self._video_mode_before

    def _video_source_info(self, path) -> Optional[dict]:
        return (self._video_sources or {}).get(os.path.normcase(os.path.abspath(str(path or ""))))

    def _process_video_source(self, source) -> bool:
        """Translate one source subtitle into every wanted language, then write the output."""
        video = self._video_source_info(source)
        folder = video["folder"]
        record = load_record(folder) or {}
        stem = os.path.splitext(os.path.basename(video["video"]))[0]
        extension = os.path.splitext(source)[1]
        languages = record.get("languages") or []
        if not isinstance(getattr(self, "_subtitle_zip_output_groups", None), dict):
            self._subtitle_zip_output_groups = {}
        key = os.path.normcase(os.path.abspath(source))
        first_work, complete, translated = "", True, False
        for number, entry in enumerate(languages):
            if self._video_cancelled():
                return False
            tag, name = entry["tag"], entry["name"]
            work = work_folder(folder, tag)
            final = os.path.join(work, f"{stem}.{tag}{extension}")
            if number == 0:
                first_work = work
            if len(languages) > 1:
                self.append_log(f"\n🌐 Language {number + 1}/{len(languages)}: {name}")
            if _language_finished(folder, entry):
                self.append_log(f"⏭️ {name} is already translated: {entry.get('file')}")
                continue
            translated = True
            change_record(folder, lambda r: language_entry(r, tag).update(status="in progress", error=""))
            self._subtitle_zip_output_groups[key] = {
                "output_dir": folder, "output_path": final, "work_dir": work}
            self._video_language = {"name": name, "first": languages[0]["name"], "first_work": first_work,
                                    "source": source}
            result = False
            try:
                result = self._process_text_file(source)
            finally:
                self._video_language = None
                self._subtitle_zip_output_groups.pop(key, None)
                stopped = self._video_cancelled()
                status = "done" if result and not stopped and os.path.isfile(final) \
                    else "pending" if stopped else "failed"
                base = os.path.relpath(final, folder).replace(os.sep, "/")
                change_record(folder, lambda r: language_entry(r, tag).update(status=status, base=base))
            if stopped:
                return False
            if status == "done":
                try:
                    self.append_log(f"📝 {name}: {publish_language(folder, tag)}")
                except (OSError, video_media.MediaError) as exc:   # the file is open in a player
                    status, error = "failed", str(exc)
                    change_record(folder, lambda r: language_entry(r, tag).update(status="failed", error=error))
                    self.append_log(f"❌ {name}: {exc}")
            complete = complete and status == "done"
        record = load_record(folder) or {}
        written = record.get("output") or {}
        files = all(os.path.isfile(os.path.join(folder, entry.get("file") or "?")) for entry in record["languages"])
        if not translated and files and (written.get("status") == "files written" or written.get("status") == "muxed"
                               and os.path.isfile(os.path.join(folder, written.get("file") or "?"))):
            self.append_log(f"⏭️ The output is already there: {os.path.join(folder, written.get('file') or '')}")
            return True
        try:
            write_output(folder, self._video_cancelled, self.append_log, video["info"])
        except video_media.MediaCancelled:
            return False
        except (video_media.MediaError, OSError) as exc:
            self.append_log(f"❌ {exc}")
            return False
        return complete

    def _apply_video_run_environment(self) -> None:
        """Called by ``_process_text_file`` once the environment of the run is set: this language, plain text output,
        and from the second language on the glossary the first one made (all languages share one)."""
        language = self._video_language
        if not language:
            return
        name = language["name"]
        values = {
            "OUTPUT_LANGUAGE": name, "GLOSSARY_TARGET_LANGUAGE": language["first"],
            "OUTPUT_MODE": "text", "VISION_OCR_FIRST": "0", "ENABLE_IMAGE_TRANSLATION": "0",
            "ENABLE_IMAGE_OUTPUT_MODE": "0", "ENABLE_VIDEO_OUTPUT_MODE": "0", "ENABLE_AUDIO_OUTPUT_MODE": "0",
            "ENABLE_REFINEMENT_OUTPUT_MODE": "0",
            "SUBTITLE_PROGRESS_MIRROR_FILE": "",   # its rows are per source file: the languages would share them
        }
        try:
            qa = json.loads(os.environ.get("QA_SCANNER_SETTINGS_JSON") or "{}")
            qa["target_language"] = name.lower()
            values["QA_SCANNER_SETTINGS_JSON"] = json.dumps(qa, ensure_ascii=False)
        except (ValueError, AttributeError, TypeError):
            pass
        import large_env
        if name != language["first"]:
            glossary = os.environ.get("MANUAL_GLOSSARY") or ""
            if not glossary and os.environ.get("AUTO_GLOSSARY_MODE") != "no_glossary":
                from TransateKRtoEN import find_glossary_file
                glossary = find_glossary_file(language["first_work"], source_path=language["source"]) or ""
            values["ENABLE_UNIFIED_GLOSSARY"] = "0"   # it is kept per output language
            if glossary:
                values["MANUAL_GLOSSARY"] = glossary
                if os.environ.get("SINGLE_PASS_GLOSSARY_MODE"):   # it would extract the names once more
                    values.update(AUTO_GLOSSARY_MODE="balanced", SINGLE_PASS_GLOSSARY_MODE="")
            else:
                values["GLOSSARY_TARGET_LANGUAGE"] = name   # the first one made none: this one's own
        large_env.update_env(values)

    def _video_glossary_language(self, path) -> str:
        """The language of the names in the glossary extracted from ``path`` before the translation: a video's first
        one; "" for any other file (the setting is used)."""
        video = self._video_source_info(path)
        languages = (load_record(video["folder"]) or {}).get("languages") if video else None
        return languages[0]["name"] if languages else ""
