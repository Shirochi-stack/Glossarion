"""Text to Speech Reasoning (GUI-free; no Qt / Flet / subprocess).

Before read-aloud speaks a clip, a text model reads the passage and writes a short speaking direction (emotion, tone,
pace). The direction goes to the speech request as the voice's style instructions, for the voices that take one
(``tts_core.voice_takes_directions``: KoboldCpp ``koboldpull/`` voices and OpenAI-compatible ``/audio/speech``); the
other voices are never asked for one, so the feature costs nothing there.

Two modes (``tts_reasoning_mode``):

- ``paragraph``: one text request per clip; the reply is the direction.
- ``chapter``: one request for the whole chapter; its paragraphs are sent numbered (``{paragraphs}``) and the reply
  maps paragraph numbers to directions as JSON. The result is cached per chapter text.

The request holds the user's editable prompt only, with its placeholders filled in (``{text}`` for the paragraph,
``{paragraphs}`` for the numbered chapter): no system prompt and no sentence added in code. The built-in prompt texts
are the defaults below (the settings schema reads them from here: ``settings_schema.DEFAULT_REFS``).

The settings are shared by the desktop app (Other Settings and the EPUB reader's toggle) and the Flet app (its
settings section and the reader strip's toggle): the same config keys.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading

ENABLED_KEY = 'tts_reasoning_enabled'
MODE_KEY = 'tts_reasoning_mode'
MODEL_KEY = 'tts_reasoning_model'
PARAGRAPH_PROMPT_KEY = 'tts_reasoning_paragraph_prompt'
CHAPTER_PROMPT_KEY = 'tts_reasoning_chapter_prompt'
KEYS = (ENABLED_KEY, MODE_KEY, MODEL_KEY, PARAGRAPH_PROMPT_KEY, CHAPTER_PROMPT_KEY)

MODE_PARAGRAPH = 'paragraph'
MODE_CHAPTER = 'chapter'
MODES = (MODE_CHAPTER, MODE_PARAGRAPH)
MODE_LABELS = ((MODE_CHAPTER, 'Per chapter (one request, JSON)'), (MODE_PARAGRAPH, 'Per paragraph'))

DEFAULT_ENABLED = False
DEFAULT_MODE = MODE_CHAPTER
DEFAULT_MODEL = ''

#: the built-in prompts (the owner has not approved this wording yet; change it here only)
DEFAULT_PARAGRAPH_PROMPT = (
    "Read this passage from a story and say how a narrator should voice it: the emotion, tone and pace, in one "
    "short sentence. Reply with that sentence only.\n\n{text}")
DEFAULT_CHAPTER_PROMPT = (
    "Read these numbered paragraphs from a story. For each one, say how a narrator should voice it: the emotion, "
    "tone and pace, in one short sentence. Reply with JSON only, mapping each paragraph number to its sentence, "
    "like {\"1\": \"...\", \"2\": \"...\"}.\n\n{paragraphs}")

TITLE = "Text to Speech Reasoning"
TOGGLE_TOOLTIP = ("Text to Speech Reasoning: a text model reads each passage first and tells the voice how to "
                  "speak it (emotion, tone, pace). Same switch as Other Settings › Text to Speech Reasoning.")
#: which voices use it (shown under the settings)
VOICES_NOTE = ("Used by voices that take a speaking direction: KoboldCpp voices (koboldpull/, e.g. Qwen3-TTS "
               "CustomVoice / VoiceDesign) and OpenAI-compatible speech (the instructions field, e.g. "
               "gpt-4o-mini-tts). The local Halgakos voice, Inworld, Gemini and Google Cloud take no direction, "
               "so no reasoning request is made for them.")
PLACEHOLDER_NOTE = ("{text}: the paragraph (per paragraph). {paragraphs}: the chapter's paragraphs, numbered "
                    "(per chapter); the reply must be JSON mapping each number to its direction.")
#: the current read-aloud voice takes no direction (the log line per chapter, the reader button, the settings)
SKIPPED_TEMPLATE = ("Text to Speech Reasoning: skipped, {voice} takes no speaking direction (works with koboldpull/ "
                    "Qwen3-TTS CustomVoice/VoiceDesign and OpenAI-style voices)")


def skipped_note(voice='') -> str:
    """The line saying the read-aloud voice ``voice`` takes no speaking direction, so nothing is asked."""
    return SKIPPED_TEMPLATE.format(voice=str(voice or '').strip() or 'this voice')


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------

def _truthy(value, default=False):
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def enabled(config) -> bool:
    return _truthy((config or {}).get(ENABLED_KEY), DEFAULT_ENABLED)


def mode(config) -> str:
    value = str((config or {}).get(MODE_KEY) or '').strip().lower()
    return value if value in MODES else DEFAULT_MODE


def model_for(config) -> str:
    """The reasoning model: its own setting, blank = the main translation model (``model``)."""
    config = config or {}
    return str(config.get(MODEL_KEY) or '').strip() or str(config.get('model') or '').strip()


def prompt_for(config, which=None) -> str:
    """The editable prompt of ``which`` mode (the stored text; blank = the built-in default)."""
    which = which or mode(config)
    key, default = ((CHAPTER_PROMPT_KEY, DEFAULT_CHAPTER_PROMPT) if which == MODE_CHAPTER
                    else (PARAGRAPH_PROMPT_KEY, DEFAULT_PARAGRAPH_PROMPT))
    text = str((config or {}).get(key) or '')
    return text if text.strip() else default


_LISTENERS = []
_LISTENERS_LOCK = threading.Lock()


def add_listener(callback):
    """``callback(on)`` runs when :func:`set_enabled` switches reasoning (the Other Settings toggle and the readers'
    toggles keep each other in step this way, besides the shared config key)."""
    with _LISTENERS_LOCK:
        if callback not in _LISTENERS:
            _LISTENERS.append(callback)


def remove_listener(callback):
    with _LISTENERS_LOCK:
        try:
            _LISTENERS.remove(callback)
        except ValueError:
            pass


def set_enabled(config, on, *, source=None):
    """Store the switch in ``config`` (when given) and tell every listener but ``source``."""
    on = bool(on)
    if isinstance(config, dict):
        config[ENABLED_KEY] = on
    with _LISTENERS_LOCK:
        listeners = list(_LISTENERS)
    for callback in listeners:
        if callback is source:
            continue
        try:
            callback(on)
        except Exception:
            pass
    return on


def signature(config) -> str:
    """'' when reasoning is off, else a short hash of what shapes a direction (mode, model, prompt): part of the
    read-aloud clip cache key, so clips made with and without directions (or with another prompt) never mix."""
    if not enabled(config):
        return ''
    which = mode(config)
    raw = '\x1f'.join(('tts-reasoning', which, model_for(config), prompt_for(config, which)))
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
# Requests (the prompt with its placeholders filled in, nothing else)
# ---------------------------------------------------------------------------------------------

def numbered_paragraphs(texts) -> str:
    return '\n\n'.join(f"{i}. {str(t).strip()}" for i, t in enumerate(texts or (), 1))


def paragraph_request(config, text) -> str:
    # str.replace, not str.format: a prompt may hold JSON braces ({"1": "..."})
    return prompt_for(config, MODE_PARAGRAPH).replace('{text}', str(text or ''))


def chapter_request(config, texts) -> str:
    return prompt_for(config, MODE_CHAPTER).replace('{paragraphs}', numbered_paragraphs(texts))


def messages_for(prompt) -> list:
    """The one user message sent: the filled-in prompt (no system prompt)."""
    return [{'role': 'user', 'content': prompt}]


# ---------------------------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------------------------

_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def _unfence(text) -> str:
    text = _THINK.sub('', str(text or ''))
    match = _FENCE.search(text)
    return match.group(1) if match else text


def parse_direction(reply) -> str:
    """The direction in a per-paragraph reply: the text without code fences, surrounding quotes or a thinking block,
    on one line."""
    text = _unfence(reply).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in '"\'':
        text = text[1:-1].strip()
    return re.sub(r"\s+", ' ', text).strip()


def _direction_text(value) -> str:
    if isinstance(value, str):
        return re.sub(r"\s+", ' ', value).strip()
    if isinstance(value, dict):   # {"emotion": "...", "tone": "...", "pace": "..."}
        parts = [f"{k}: {_direction_text(v)}" for k, v in value.items() if _direction_text(v)]
        return '; '.join(parts)
    if isinstance(value, (list, tuple)):
        return '; '.join(p for p in (_direction_text(v) for v in value) if p)
    if value is None:
        return ''
    return str(value).strip()


def _number(key):
    match = re.search(r"\d+", str(key))
    return int(match.group(0)) if match else None


def _from_json(data, count) -> dict:
    out = {}
    if isinstance(data, dict):
        for wrapper in ('paragraphs', 'directions', 'result'):   # {"paragraphs": {...}} / [...]
            if len(data) == 1 and isinstance(data.get(wrapper), (dict, list)):
                return _from_json(data[wrapper], count)
        for key, value in data.items():
            n = _number(key)
            if n is not None:
                out[n] = _direction_text(value)
    elif isinstance(data, list):
        for i, value in enumerate(data, 1):
            if isinstance(value, dict) and any(k in value for k in ('paragraph', 'number', 'n', 'id')):
                n = _number(value.get('paragraph', value.get('number', value.get('n', value.get('id')))))
                rest = {k: v for k, v in value.items() if k not in ('paragraph', 'number', 'n', 'id')}
                text = _direction_text(rest.get('direction', rest.get('text', rest)))
                if n is not None:
                    out[n] = text
            else:
                out[i] = _direction_text(value)
    return {n: t for n, t in out.items() if 1 <= n <= count and t}


def parse_chapter_directions(reply, count) -> dict:
    """``{paragraph number: direction}`` from a per-chapter reply (numbers 1..``count``). Takes JSON in a code fence,
    JSON with text around it, a list, or ``1: ...`` lines; a number the reply leaves out has no direction."""
    count = max(0, int(count or 0))
    text = _unfence(reply).strip()
    candidates = [text]
    start, end = text.find('{'), text.rfind('}')
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    start, end = text.find('['), text.rfind(']')
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except Exception:
            continue
        found = _from_json(data, count)
        if found:
            return found
    out = {}
    for line in text.splitlines():   # "1": "...",  /  1. ...  /  1: ...
        match = re.match(r"""^\s*["']?(\d+)["']?\s*[:.)\-]\s*(.+?)\s*,?\s*$""", line)
        if match:
            n = int(match.group(1))
            value = match.group(2).strip().strip('"\'').strip()
            if 1 <= n <= count and value:
                out[n] = value
    return out


# ---------------------------------------------------------------------------------------------
# The reasoner read-aloud asks for a clip's direction
# ---------------------------------------------------------------------------------------------

_MEMORY = {}   # (signature, kind, text hash) -> direction / {n: direction}
_MEMORY_LOCK = threading.Lock()
_MEMORY_MAX = 4000


def _remember(key, value):
    with _MEMORY_LOCK:
        if len(_MEMORY) >= _MEMORY_MAX:
            _MEMORY.clear()
        _MEMORY[key] = value


def _recall(key):
    with _MEMORY_LOCK:
        return _MEMORY.get(key)


def clear_cache():
    with _MEMORY_LOCK:
        _MEMORY.clear()


def _hash(text) -> str:
    return hashlib.sha1(str(text).encode('utf-8')).hexdigest()


def _reply_text(result) -> str:
    if isinstance(result, tuple):
        result = result[0]
    content = getattr(result, 'content', result)
    return str(content or '')


class Reasoner:
    """Directions for read-aloud clips with the settings in ``config``.

    ``send(prompt) -> reply text`` is the text request (default: :meth:`send_with_client`, a ``UnifiedClient`` of
    :func:`model_for`, the normal send path). ``direction(items, index)`` is the direction of clip ``index`` of
    ``items`` (read-aloud's clips: ``{'n': paragraph number, 'text': ...}``); '' when there is none or the request
    failed (reading goes on without one). Chapter results are kept per chapter text (memory, and ``cache_dir`` on
    disk when given)."""

    def __init__(self, config, *, send=None, log=print, cache_dir=''):
        self.config = dict(config or {})
        self.mode = mode(self.config)
        self.model = model_for(self.config)
        self.signature = signature(self.config) or signature(dict(self.config, **{ENABLED_KEY: True}))
        self.send = send or self.send_with_client
        self.log = log or (lambda *a, **k: None)
        self.cache_dir = cache_dir or ''
        self.requests = 0
        self._locks = {}
        self._locks_lock = threading.Lock()
        self._client = None

    # --- the text request
    def send_with_client(self, prompt) -> str:
        if self._client is None:
            from unified_api_client import UnifiedClient

            client = UnifiedClient(model=self.model, api_key=str(self.config.get('api_key', '') or ''),
                                   output_dir=None)
            client._text_output_only = True   # never an image / audio request, whatever the main Output mode
            self._client = client
        temperature = self.config.get('temperature')
        if temperature is None or (isinstance(temperature, str) and not temperature.strip()):
            temperature = 0.3   # only a missing value falls back (interactive_images_runner._send's rule)
        max_tokens = int(self.config.get('max_output_tokens', self.config.get('max_tokens', 8192)) or 8192)
        result = self._client.send(messages_for(prompt), temperature=float(temperature), max_tokens=max_tokens,
                                   context='tts_reasoning')
        return _reply_text(result)

    def _ask(self, prompt) -> str:
        self.requests += 1
        return _reply_text(self.send(prompt))

    def _lock_for(self, key):
        with self._locks_lock:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.Lock()
            return lock

    # --- directions
    def direction(self, items, index) -> str:
        items = list(items or ())
        if not 0 <= index < len(items):
            return ''
        try:
            if self.mode == MODE_CHAPTER:
                return self._chapter_direction(items, index)
            return self._paragraph_direction(items[index]['text'])
        except Exception as exc:   # never stops reading
            self.log(f"⚠️ TTS reasoning failed, speaking without a direction: {exc}")
            return ''

    def _paragraph_direction(self, text) -> str:
        key = (self.signature, 'p', _hash(text))
        cached = _recall(key)
        if cached is not None:
            return cached
        with self._lock_for(key):
            cached = _recall(key)
            if cached is not None:
                return cached
            self.log(f"🧠 Text to Speech Reasoning: asking {self.model or 'the main model'} (per paragraph) about a "
                     f"{len(str(text)):,}-character paragraph")
            try:
                found = parse_direction(self._ask(paragraph_request(self.config, text)))
            except Exception as exc:
                self.log(f"⚠️ TTS reasoning failed, speaking without a direction: {exc}")
                found = ''
            if found:
                self.log(f"🧠 Text to Speech Reasoning direction: {found[:200]}")
            _remember(key, found)
            return found

    @staticmethod
    def chapter_paragraphs(items):
        """The chapter's paragraphs in order (clips of one paragraph joined) and each clip's paragraph position."""
        order, texts, position = {}, [], []
        for item in items:
            n = item.get('n')
            if n not in order:
                order[n] = len(texts)
                texts.append(str(item.get('text') or ''))
            else:
                texts[order[n]] = f"{texts[order[n]]} {item.get('text') or ''}".strip()
            position.append(order[n] + 1)
        return texts, position

    def chapter_directions(self, texts) -> dict:
        key = (self.signature, 'c', _hash('\x1e'.join(texts)))
        cached = _recall(key)
        if cached is not None:
            return cached
        with self._lock_for(key):
            cached = _recall(key)
            if cached is None:
                cached = self._load_disk(key[2])
            if cached is not None:
                _remember(key, cached)
                return cached
            self.log(f"🧠 Text to Speech Reasoning: asking {self.model or 'the main model'} (per chapter) about "
                     f"{len(texts)} paragraphs")
            try:
                found = parse_chapter_directions(self._ask(chapter_request(self.config, texts)), len(texts))
            except Exception as exc:
                self.log(f"⚠️ TTS reasoning failed, speaking without directions: {exc}")
                _remember(key, {})   # not asked again for this chapter in this run
                return {}
            self.log(f"🧠 Text to Speech Reasoning: directions for {len(found)} of {len(texts)} paragraphs")
            for number in sorted(found):
                self.log(f"🧠   {number}: {found[number][:200]}")
            _remember(key, found)
            if found:
                self._save_disk(key[2], found)
            return found

    def _chapter_direction(self, items, index) -> str:
        texts, position = self.chapter_paragraphs(items)
        return self.chapter_directions(texts).get(position[index], '')

    # --- the chapter cache on disk
    def _disk_path(self, text_hash):
        if not self.cache_dir:
            return ''
        return os.path.join(self.cache_dir, 'reasoning', f"{self.signature}_{text_hash}.json")

    def _load_disk(self, text_hash):
        path = self._disk_path(text_hash)
        if not path or not os.path.isfile(path):
            return None
        try:
            with open(path, 'r', encoding='utf-8') as handle:
                data = json.load(handle)
            return {int(k): str(v) for k, v in data.items()}
        except Exception:
            return None

    def _save_disk(self, text_hash, found):
        path = self._disk_path(text_hash)
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{threading.get_ident()}.tmp"
            with open(tmp, 'w', encoding='utf-8') as handle:
                json.dump({str(k): v for k, v in found.items()}, handle, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception:
            pass


def reasoner_for(config, *, takes_directions=True, log=print, cache_dir='', send=None):
    """A :class:`Reasoner` when reasoning is on and the voice takes directions, else None (no request at all)."""
    if not enabled(config) or not takes_directions:
        return None
    return Reasoner(config, log=log, cache_dir=cache_dir, send=send)
