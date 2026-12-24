"""Speech to timed subtitles: which service transcribes, what it is sent, and its answer as an ``.srt``.

GUI-free, shared by PySide6 and Flet; Rust has the same logic in ``glossarion-translator/src/transcription.rs``, checked
by the same cases (``tests/fixtures/transcription_cases.json``). The requests themselves are
``UnifiedClient.transcribe_audio``; cutting the audio into parts is ``video_media.split_audio``.

* **Pool.** The Transcription keys (``transcription_keys`` / ``use_transcription_keys``). A keyless ``koboldpull/``
  entry runs Whisper on this computer; every other entry is an API. :func:`ensure_local_transcription_entry` puts the
  local one in, :func:`configure_key_pool` narrows the pool to one side for a run.
* **Prompt.** Whatever a model is told comes from the editable "Transcription" prompt profile. Models that follow
  instructions (Gemini) get it whole; Whisper takes no instructions, so its ``prompt`` field gets only what
  ``{glossary_terms}`` stands for, and nothing when the profile has no such placeholder.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import video_media

LOCAL_MODEL = "koboldpull/whisper-large-v3-turbo"
#: The first local entry on a phone, where the same file sizes take several times longer (:func:`local_model`).
PHONE_MODEL = "koboldpull/whisper-small"
LOCAL_PREFIX = "koboldpull/"
KEYS = "transcription_keys"
TOGGLE = "use_transcription_keys"
#: What the local engine runs on: ``ask`` (the "Speed up transcription?" question), ``gpu`` or ``cpu``.
DEVICE_KEY = "transcription_local_device"
DEVICES = (("ask", "Ask me"), ("gpu", "NVIDIA GPU"), ("cpu", "CPU"))
DEVICE_TIP = ("The NVIDIA GPU build of KoboldCpp is several times faster and a larger download.\n"
              "Ask me: asked once per run, before the GPU build is downloaded.")
#: Where to transcribe: ``ask`` (at the start of a run; on this computer when nobody can be asked), ``local`` or ``api``.
BACKEND_KEY = "video_transcribe_backend"
BACKENDS = (("ask", "Ask me"), ("local", "On this computer"), ("api", "API keys"))
BACKEND_TIP = ("Which entries of this list transcribe: the free koboldpull/ ones on this computer, or the API ones.\n"
               "Ask me: asked when a video is transcribed.")

PROFILE_NAME = "Transcription"
#: The built-in text of the "Transcription" prompt profile (editable in every GUI).
DEFAULT_PROMPT = (
    "Transcribe all speech in this audio in its original language ({source_lang}). Do not translate.\n"
    "Write one line per sentence or short phrase, in this format:\n"
    "[MM:SS.mmm --> MM:SS.mmm] text\n"
    "Times count from the start of this audio. Skip music and sounds that are not speech.\n"
    "Names and terms that may be spoken: {glossary_terms}\n"
)

GPU_TITLE = "Speed up transcription?"
GPU_TEXT = "{gpu} found. The GPU build of KoboldCpp transcribes several times faster."
GPU_ANSWERS = (("gpu", "Use GPU (download about {size})"), ("cpu", "Continue on CPU"), ("api", "Use an API key instead"))
GPU_REMEMBER = "Don't ask again (change it in Transcription Keys)"

PHONE_WHERE = "this device"
_WHERE = "this computer"

NO_API_KEYS = "Transcription Keys has no enabled API entry. Add one (for example groq/whisper-large-v3-turbo)."
NO_LOCAL = "Transcription Keys has no enabled koboldpull/ entry."
NO_TIMES = "{model} returned text without times, so it can't be made into subtitles."


class TranscriptionError(ValueError):
    """A model that can't transcribe, or an answer that can't be used; the text says what to do."""


# ---- the pool -----------------------------------------------------------------------------------------------------

def _on_device() -> bool:
    import koboldpull
    return koboldpull.on_device()


def local_model() -> str:
    """The Whisper model a new local entry gets."""
    return PHONE_MODEL if _on_device() else LOCAL_MODEL


def here(text: str) -> str:
    """A text about the local entries as it reads on a phone, where they run in the app itself."""
    return text.replace(_WHERE, PHONE_WHERE).replace(LOCAL_MODEL, PHONE_MODEL) if _on_device() else text


def is_local_entry(entry: Any) -> bool:
    """A ``koboldpull/`` entry: Whisper on this computer (or on the user's own KoboldCpp), inside the app on phones."""
    return isinstance(entry, dict) and str(entry.get("model") or "").strip().lower().startswith(LOCAL_PREFIX)


def ensure_local_transcription_entry(config: dict) -> bool:
    """Add the local Whisper entry (no key) to the end of the Transcription pool and turn the pool on, when it has no
    ``koboldpull/`` entry. The user's own entries are never removed or reordered. True when ``config`` changed; the
    caller saves it."""
    keys = config.get('transcription_keys', [])
    keys = list(keys) if isinstance(keys, list) else []
    if any(is_local_entry(key) for key in keys):
        return False
    import key_pool_service
    config[KEYS] = keys + [key_pool_service.new_key_entry("", local_model())]
    config[TOGGLE] = True
    return True


def entries_for(keys: Any, backend: str = "") -> List[dict]:
    """The entries a run uses: ``local`` keeps the ``koboldpull/`` ones, ``api`` the others, anything else all."""
    keys = [key for key in keys or () if isinstance(key, dict)]
    if backend not in ("local", "api"):
        return keys
    return [key for key in keys if is_local_entry(key) == (backend == "local")]


def saved_device(config: dict) -> str:
    device = str(config.get('transcription_local_device', 'ask') or "").strip().lower()
    return device if device in dict(DEVICES) else "ask"


def saved_backend(config: dict) -> str:
    backend = str(config.get('video_transcribe_backend', 'ask') or "").strip().lower()
    return backend if backend in dict(BACKENDS) else "ask"


def configure_key_pool(config: dict, backend: Optional[str] = None, log: Optional[Callable[[str], None]] = None) -> str:
    """Set up the Transcription pool for a run: the environment, the in-memory pool narrowed to ``backend``
    (``local`` / ``api``; None: the saved choice, else local) and what the local engine runs on. Returns the backend."""
    import koboldpull
    from unified_api_client import UnifiedClient

    ensure_local_transcription_entry(config)
    if backend not in ("local", "api"):
        backend = "api" if saved_backend(config) == "api" else "local"
    keys = config.get(KEYS) or []
    os.environ["USE_TRANSCRIPTION_KEYS"] = "1" if config.get(TOGGLE) else "0"
    os.environ["TRANSCRIPTION_API_KEYS"] = json.dumps(keys)
    koboldpull.set_stt_device(saved_device(config))
    UnifiedClient.set_transcription_backend(backend)
    if config.get(TOGGLE):
        UnifiedClient.set_in_memory_transcription_keys(
            keys, force_rotation=config.get("force_key_rotation", True),
            rotation_frequency=config.get("rotation_frequency", 1))
        if log:
            count = len([key for key in entries_for(keys, backend) if key.get("enabled", True)])
            log(here(f"🎙️ Transcription: {'on this computer' if backend == 'local' else 'API keys'} ({count} entries)"))
    else:
        UnifiedClient.clear_in_memory_transcription_keys()
    return backend


def gpu_answers(size: int) -> List[Tuple[str, str]]:
    """The GPU question's buttons as ``(answer, text)``; ``size``: the GPU build's download in bytes."""
    size_text = f"{size / 1e6:.0f} MB" if size else "size unknown"
    return [(answer, text.format(size=size_text)) for answer, text in GPU_ANSWERS]


def remember_gpu_answer(config: dict, answer: str) -> None:
    """"Don't ask again" on the GPU question: keep the answer in ``config`` (the caller saves it)."""
    if answer in ("gpu", "cpu"):
        config[DEVICE_KEY] = answer
    elif answer == "api":
        config[BACKEND_KEY] = "api"


# ---- which service ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Route:
    """``kind``: ``koboldpull`` | ``openai`` | ``mistral`` (both ``/audio/transcriptions``) | ``gemini``; ``model``: the
    name sent; ``url``: the endpoint ("" for koboldpull, known once its server runs); ``max_bytes``: one part's WAV."""

    kind: str
    model: str
    url: str = ""
    max_bytes: int = 25_000_000


OPENAI_URL = "https://api.openai.com/v1"
GROQ_URL = "https://api.groq.com/openai/v1"
MISTRAL_URL = "https://api.mistral.ai/v1"
_PATH = "/audio/transcriptions"
#: Gemini takes 20 MB per request with the audio inside it as Base64 (a third larger).
_GEMINI_BYTES = 14_000_000
#: KoboldCpp has no limit; parts of about ten minutes keep Stop, progress and resume useful.
_LOCAL_BYTES = 20_000_000


def _endpoint(base: str) -> str:
    base = base.strip().rstrip("/")
    return base if base.endswith(_PATH) else base + _PATH


def pick_route(model: Any, endpoint: str = "", groq_url: str = "") -> Route:
    """The service for a pool entry's ``model`` (``endpoint``: the entry's own server). TranscriptionError for a model
    that can't give timed text."""
    name = str(model or "").strip()
    lower = name.lower()
    if lower.startswith(LOCAL_PREFIX):
        return Route("koboldpull", name, "", _LOCAL_BYTES)
    if re.search(r"gpt-[\w.-]*transcribe", lower):
        raise TranscriptionError(f"{name} returns no times, so it can't make subtitles. "
                                 "Use groq/whisper-large-v3-turbo or whisper-1.")
    if endpoint.strip():
        return Route("openai", name, _endpoint(endpoint))
    if lower.startswith(("gemini", "models/gemini", "google/gemini")):
        return Route("gemini", name.split("/")[-1], "", _GEMINI_BYTES)
    if lower.startswith("groq/"):
        return Route("openai", name[5:], _endpoint(groq_url or GROQ_URL))
    if "voxtral" in lower:
        return Route("mistral", name.split("/")[-1], _endpoint(MISTRAL_URL))
    if re.fullmatch(r"(openai/)?whisper-1", lower):
        return Route("openai", "whisper-1", _endpoint(OPENAI_URL))
    if re.fullmatch(r"whisper-large-v3(-turbo)?", lower):   # Groq is the service with these names
        return Route("openai", name, _endpoint(groq_url or GROQ_URL))
    raise TranscriptionError(f"{name or 'This entry'} can't transcribe audio. Use " + here(f"{LOCAL_MODEL} (free, on this "
                             "computer)") + ", groq/whisper-large-v3-turbo, whisper-1, voxtral-mini-latest, a Gemini "
                             "model, or an entry with its own endpoint.")


def max_part_bytes(entries: Iterable[dict]) -> int:
    """The largest WAV part every enabled entry takes (for ``video_media.split_audio``)."""
    limits = []
    for entry in entries:
        if not entry.get("enabled", True):
            continue
        try:
            own = str(entry.get("azure_endpoint") or "") if entry.get("use_individual_endpoint") else ""
            limits.append(pick_route(entry.get("model"), own).max_bytes)
        except TranscriptionError:
            continue
    return min(limits, default=_LOCAL_BYTES)


def request_fields(route: Route, language: str = "", hint: str = "") -> List[Tuple[str, str]]:
    """The form fields beside ``file``. ``language``: a code or name, "" / ``auto`` to detect; ``hint``: Whisper's
    ``prompt`` field."""
    fields = [("model", os.path.basename(route.model) if route.kind == "koboldpull" else route.model)]
    if route.kind == "mistral":   # it refuses a language together with timestamps, and has no prompt field
        return fields + [("timestamp_granularities", "segment")]
    fields += [("response_format", "verbose_json"), ("timestamp_granularities[]", "segment")]
    code = video_media.language_code(language)
    if code:
        fields.append(("language", code))
    if hint:
        fields.append(("prompt", hint))
    if route.kind == "koboldpull":
        fields.append(("suppress_non_speech", "true"))
    return fields


# ---- the prompt ---------------------------------------------------------------------------------------------------

#: Whisper reads the last 224 tokens of its prompt; more would push the first terms out.
_HINT_CHARS = 600


def _terms(glossary_terms: Any) -> str:
    if isinstance(glossary_terms, str):
        return glossary_terms.strip()
    return ", ".join(str(term).strip() for term in glossary_terms or () if str(term).strip())


def render_prompt(template: str, source_language: str = "", glossary_terms: Any = ()) -> str:
    """The profile's text with its placeholders filled. A line that needs ``{glossary_terms}`` goes away when there are
    none. ``{source_lang}`` is the language's name, or ``auto-detect``."""
    terms = _terms(glossary_terms)
    code = video_media.language_code(source_language)
    name = next((row[2] for row in video_media.LANGUAGES if row[0] == code), "auto-detect")
    lines = [line for line in str(template or "").splitlines() if terms or "{glossary_terms}" not in line]
    return "\n".join(lines).replace("{source_lang}", name).replace("{glossary_terms}", terms).strip()


def whisper_hint(template: str, glossary_terms: Any = ()) -> str:
    """Whisper's ``prompt`` field: the glossary terms when the profile asks for them, cut between two terms."""
    terms = _terms(glossary_terms)
    if "{glossary_terms}" not in str(template or "") or len(terms) <= _HINT_CHARS:
        return terms if "{glossary_terms}" in str(template or "") else ""
    return terms[:_HINT_CHARS].rpartition(",")[0].strip()


# ---- the answer ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cue:
    """One subtitle: ``start`` / ``end`` in milliseconds."""

    start: int
    end: int
    text: str


def _ms(seconds: Any) -> int:
    return max(0, int(float(seconds) * 1000 + 0.5))


def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())


def parse_response(data: Any, model: str = "") -> List[Cue]:
    """The cues of a ``/audio/transcriptions`` answer (``segments`` with ``start`` / ``end`` in seconds). An answer
    with no speech gives []; text without times is a TranscriptionError."""
    data = data if isinstance(data, dict) else {}
    cues = []
    for segment in data.get("segments") or ():
        if not isinstance(segment, dict):
            continue
        text, start, end = _clean(segment.get("text")), segment.get("start"), segment.get("end")
        if text and isinstance(start, (int, float)) and isinstance(end, (int, float)) and _ms(end) > _ms(start):
            cues.append(Cue(_ms(start), _ms(end), text))
    if not cues and _clean(data.get("text")):
        raise TranscriptionError(NO_TIMES.format(model=model or "The model"))
    return cues


_TIME = r"(?:(\d{1,2}):)?(\d{1,3}):(\d{1,2})(?:[.,](\d{1,3}))?"
_LINE = re.compile(rf"^\W*?{_TIME}\s*(?:-->|->|-|–|—|to)\s*{_TIME}\s*\]?\s*[:|]?\s*(.*)$")


def _time_ms(hours: Any, minutes: Any, seconds: Any, fraction: Any) -> int:
    whole = (int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)
    return whole * 1000 + int((fraction or "0").ljust(3, "0"))


def parse_lines(text: Any, model: str = "") -> List[Cue]:
    """The cues of an answer written as ``[MM:SS.mmm --> MM:SS.mmm] text`` lines (the Transcription profile's format);
    a line without times continues the one before it."""
    cues: List[Cue] = []
    for line in str(text or "").splitlines():
        if line.strip().startswith("```"):
            continue
        match = _LINE.match(line)
        if match:
            start, end = _time_ms(*match.groups()[:4]), _time_ms(*match.groups()[4:8])
            cues.append(Cue(start, end, _clean(match.group(9))))
        elif cues and line.strip() and not line.strip().isdigit():
            last = cues[-1]
            cues[-1] = Cue(last.start, last.end, _clean(f"{last.text} {line}"))
    cues = [cue for cue in cues if cue.text and cue.end > cue.start]
    if not cues and _clean(text):
        raise TranscriptionError(NO_TIMES.format(model=model or "The model"))
    return cues


class LiveLines:
    """Finds the finished lines of a :func:`parse_lines` answer while it is being written."""

    def __init__(self) -> None:
        self.text, self.shown = "", 0

    def feed(self, text: str, last: bool = False) -> List[Cue]:
        """The cues that ``text`` finished; ``last``: nothing follows, so the last cue is finished too."""
        self.text += text
        if not last and "\n" not in text:
            return []
        try:
            cues = parse_lines(self.text if last else self.text.rpartition("\n")[0])
        except TranscriptionError:
            return []
        ready = cues[self.shown:len(cues) if last else -1]   # the next line may go on with the last cue
        self.shown += len(ready)
        return ready


def _drop_loops(cues: Sequence[Cue]) -> List[Cue]:
    """Whisper repeats one line over music and silence: a run of more than three equal lines keeps its first."""
    kept: List[Cue] = []
    index = 0
    while index < len(cues):
        after = index
        while after < len(cues) and cues[after].text.lower() == cues[index].text.lower():
            after += 1
        kept += cues[index:index + 1] if after - index > 3 else cues[index:after]
        index = after
    return kept


def merge_parts(parts: Iterable[Tuple[float, Optional[float], Sequence[Cue]]]) -> List[Cue]:
    """One list from ``(part start, part end or None, its cues)``: each cue moved by its part's start and kept inside
    the part, repeated lines dropped, no cue ending after the next one starts."""
    cues: List[Cue] = []
    for start, end, found in parts:
        offset, limit = _ms(start), None if end is None else _ms(end)
        for cue in found:
            first, last = cue.start + offset, cue.end + offset
            if limit is not None:
                last = min(last, limit)
            if last > first:
                cues.append(Cue(first, last, cue.text))
    cues = _drop_loops(sorted(cues, key=lambda cue: (cue.start, cue.end)))
    for index in range(len(cues) - 1):
        cue, following = cues[index], cues[index + 1]
        if cue.end > following.start > cue.start:
            cues[index] = Cue(cue.start, following.start, cue.text)
    return cues


# ---- readable subtitles -------------------------------------------------------------------------------------------

#: Two lines of 42 letters (21 Chinese, Japanese or Korean ones), shown at most this long.
MAX_WIDTH = 84
MAX_MS = 7000
_MIN_WIDTH = 24   # a line this short is not cut, however long it is shown
_WIDE = ((0x1100, 0x115F), (0x2E80, 0xA4CF), (0xAC00, 0xD7A3), (0xF900, 0xFAFF), (0xFE30, 0xFE6F), (0xFF00, 0xFF60),
         (0xFFE0, 0xFFE6), (0x20000, 0x3FFFD))
_SENTENCE = ".!?…。！？"
_COMMA = ",;:、，；："


def _wide(char: str) -> bool:
    return any(low <= ord(char) <= high for low, high in _WIDE)


def width(text: str) -> int:
    """How wide the text is on screen, in letters: Chinese, Japanese and Korean characters count twice."""
    return sum(2 if _wide(char) else 1 for char in text)


def _cut(text: str) -> int:
    """Where to cut a line in two: the sentence end, else comma, else space (or a place between two wide characters)
    nearest its middle; the first two only away from the ends. 0 when there is nowhere."""
    total, before = width(text), 0
    best: dict = {}
    for index, char in enumerate(text[:-1]):
        before += 2 if _wide(char) else 1
        following = text[index + 1]
        open_after = following == " " or _wide(char)
        if char in _SENTENCE and following not in _SENTENCE and open_after:
            rank = 0
        elif char in _COMMA and open_after:
            rank = 1
        elif following == " " or (_wide(char) and _wide(following) and following not in _SENTENCE + _COMMA):
            rank = 2 if following == " " else 3
        else:
            continue
        if rank < 2 and not total <= before * 5 <= total * 4:
            rank = 2
        distance = abs(before * 2 - total)
        if rank not in best or distance < best[rank][0]:
            best[rank] = (distance, index + 1)
    return best[min(best)][1] if best else 0


def split_cues(cues: Iterable[Cue]) -> List[Cue]:
    """Cut long cues into readable ones, their time shared out by text length."""
    result: List[Cue] = []
    for cue in cues:
        size = width(cue.text)
        too_long = size > MAX_WIDTH or (cue.end - cue.start > MAX_MS and size > _MIN_WIDTH)
        at = _cut(cue.text) if too_long else 0
        if not at:
            result.append(cue)
            continue
        left, right = cue.text[:at].strip(), cue.text[at:].strip()
        middle = cue.start + (cue.end - cue.start) * width(left) // (width(left) + width(right))
        result += split_cues([Cue(cue.start, middle, left), Cue(middle, cue.end, right)])
    return result


def spoken_line(cue: Cue, start: float = 0) -> str:
    """A line of the live log; ``start``: where its audio part starts, in seconds."""
    seconds = (cue.start + _ms(start)) // 1000
    return f"🎙️ [{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}] {cue.text}"


def _stamp(ms: int) -> str:
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def to_srt(cues: Iterable[Cue]) -> str:
    return "\n".join(f"{number}\n{_stamp(cue.start)} --> {_stamp(cue.end)}\n{cue.text}\n"
                     for number, cue in enumerate(cues, 1))
