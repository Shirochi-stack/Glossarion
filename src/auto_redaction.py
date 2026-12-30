"""Auto Redaction: the user's own words leave the computer as ``<Context_0001>`` and come back as themselves.

Off by default (``auto_redaction_enabled``); only words the user listed (``auto_redaction_words``) are
redacted. Nothing is added to a prompt. ``UnifiedClient._get_response`` redacts the messages right before
they go to the provider and restores the reply before anything else reads it, so chapters, history and the
progress file always hold the real words. The local request log holds the placeholders, as sent.

The glossary has no part in this: the glossary's own requests and the glossary block of a prompt
(``register_glossary_text``) are sent as they are.

GUI-free and shared by the desktop and the mobile app; the Rust app has the same rules in
``rust/engine/crates/glossarion-core/src/auto_redaction.rs``.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict

__all__ = [
    "ENABLED_KEY", "WORDS_KEY", "load_enabled", "load_words", "clean_word", "add_word", "edit_word",
    "merge_word_lines", "read_word_file", "register_glossary_text", "Redaction", "redact_messages",
    "redact_with", "restore_text", "restore_saved", "button_text",
]

ENABLED_KEY = "auto_redaction_enabled"
WORDS_KEY = "auto_redaction_words"


# ---- the word list (dialog of every GUI) ----------------------------------------------------------

def clean_word(text):
    """A word or phrase as it is stored: one line, single spaces."""
    return " ".join(str(text or "").replace("\ufeff", "").split())


def load_enabled(config):
    return bool((config or {}).get(ENABLED_KEY, False))


def load_words(config):
    """The configured words: cleaned, without repeats (upper and lower case count as the same word)."""
    value = (config or {}).get(WORDS_KEY)
    words = []
    merge_word_lines(words, value if isinstance(value, (list, tuple)) else [])
    return words


def _known(words):
    return {word.casefold() for word in words}


def add_word(words, text):
    """Put a new word at the top of *words*. False when it is empty or already listed."""
    word = clean_word(text)
    if not word or word.casefold() in _known(words):
        return False
    words.insert(0, word)
    return True


def edit_word(words, old, text):
    """Replace *old* in *words*. False when the new text is empty or another listed word."""
    word = clean_word(text)
    if not word or old not in words:
        return False
    if word.casefold() in _known(w for w in words if w != old):
        return False
    words[words.index(old)] = word
    return True


def merge_word_lines(words, lines):
    """Add one word or phrase per line to *words* in place: ``(added, skipped)``. Every line that is not
    empty counts, one that starts with ``#`` too."""
    known = _known(words)
    added = skipped = 0
    for line in lines:
        word = clean_word(line)
        if not word:
            continue
        if word.casefold() in known:
            skipped += 1
            continue
        known.add(word.casefold())
        words.append(word)
        added += 1
    return added, skipped


def read_word_file(path):
    """The lines of a word list file (UTF-8, or UTF-16 as Notepad saves "Unicode")."""
    with open(path, "rb") as handle:
        data = handle.read()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return data.decode(encoding).splitlines()


def button_text(enabled):
    return f"🖍️ Auto Redaction management ({'Enabled' if enabled else 'Disabled'})"


# ---- the settings a request uses ------------------------------------------------------------------

def _config_path():
    path = os.environ.get("CONFIG_FILE")
    if path:
        return path
    import app_paths
    return app_paths.CONFIG_FILE


_settings_lock = threading.Lock()
_settings_cache = (None, None)   # (path, mtime, size), compiled pattern or None


def _active_pattern():
    """The pattern of the listed words, None while the setting is off. Read again when config.json changed,
    so a change in the dialog counts from the next request on."""
    global _settings_cache
    path = _config_path()
    try:
        stat = os.stat(path)
    except OSError:
        return _settings_cache[1] if _settings_cache[0] and _settings_cache[0][0] == path else None
    stamp = (path, stat.st_mtime_ns, stat.st_size)
    with _settings_lock:
        if _settings_cache[0] == stamp:
            return _settings_cache[1]
        config = None
        for attempt in range(5):
            try:
                with open(path, "r", encoding="utf-8-sig") as handle:
                    config = json.load(handle)
                break
            except (OSError, ValueError):
                time.sleep(0.05 * attempt)
        if not isinstance(config, dict):
            # being written right now: what was read before stays in force, and the next request looks again
            same_file = _settings_cache[0] and _settings_cache[0][0] == path
            return _settings_cache[1] if same_file else None
        pattern = compile_words(load_words(config)) if load_enabled(config) else None
        _settings_cache = (stamp, pattern)
        return pattern


# ---- matching ---------------------------------------------------------------------------------------

#: Letters and digits of scripts that put spaces between words. A listed word that starts or ends with one
#: is matched whole ("Ann" leaves "Annual" alone); Korean, Chinese and Japanese attach to the next letter.
_SPACED = "0-9A-Za-z\u00c0-\u024f\u0370-\u052f\u1e00-\u1eff"
_SPACED_CHAR = re.compile(f"[{_SPACED}]")

#: A listed word that is also an HTML tag name ("title") is left alone inside a tag
_HTML_TAGS = frozenset(
    "a abbr address article aside audio b base blockquote body br button caption center cite code col colgroup "
    "dd del details div dl dt em figcaption figure font footer form h1 h2 h3 h4 h5 h6 head header hr html i "
    "iframe image img input ins kbd label li link main map mark meta nav ol option p path picture pre q rp rt "
    "ruby s samp section select small source span strike strong style sub summary sup svg table tbody td "
    "template textarea tfoot th thead time title tr tt u ul var video wbr".split())


def compile_words(words):
    """One pattern for all words, longest first (a phrase wins over a word in it)."""
    parts = []
    for word in sorted(words, key=len, reverse=True):
        body = r"\s+".join(re.escape(piece) for piece in word.split())
        if not body:
            continue
        before = f"(?<![{_SPACED}])" if _SPACED_CHAR.match(word[0]) else ""
        after = f"(?![{_SPACED}])" if _SPACED_CHAR.match(word[-1]) else ""
        parts.append(before + body + after)
    return re.compile("|".join(parts), re.IGNORECASE) if parts else None


_OPEN, _CLOSE = r"(?:<|&lt;|\\u003c|＜)", r"(?:>|&gt;|\\u003e|＞)"
_NAME = r"context[ _-]?(\d{1,9})"
#: A placeholder as models send it back: escaped, other case, closed like a tag, or without its brackets
_PLACEHOLDER = re.compile(
    rf"{_OPEN}\s*{_NAME}\s*/?\s*{_CLOSE}(?:\s*{_OPEN}\s*/\s*context[ _-]?\1\s*{_CLOSE})?"
    r"|(?<![0-9A-Za-z_])context_(\d{4,9})(?![0-9A-Za-z_])",
    re.IGNORECASE)

# A word keeps its number while the app runs: the same word reads the same in every request.
_numbers_lock = threading.Lock()
_numbers = {}     # the word exactly as it was written -> number
_originals = {}   # number -> the word


def _number_of(original, taken):
    with _numbers_lock:
        number = _numbers.get(original)
        if number is None or number in taken:
            number = len(_originals) + 1
            while number in _originals or number in taken:
                number += 1
            _numbers[original] = number
            _originals[number] = original
        return number


# ---- the glossary stays as it is --------------------------------------------------------------------

_GLOSSARY_LIMIT = 64 * 1024 * 1024   # characters kept; past it the oldest blocks go
_glossary_lock = threading.Lock()
_glossary_blocks = OrderedDict()
_glossary_size = 0


def register_glossary_text(text):
    """Remember a glossary block that was just put into a prompt; it is sent as it is. Returns *text*."""
    global _glossary_size
    if isinstance(text, str) and text.strip():
        with _glossary_lock:
            if text in _glossary_blocks:
                _glossary_blocks.move_to_end(text)
            else:
                _glossary_blocks[text] = None
                _glossary_size += len(text)
                while _glossary_size > _GLOSSARY_LIMIT and len(_glossary_blocks) > 1:
                    _glossary_size -= len(_glossary_blocks.popitem(last=False)[0])
    return text


def _glossary_spans(text):
    with _glossary_lock:
        blocks = [block for block in _glossary_blocks if len(block) <= len(text)]
    spans = []
    for block in blocks:
        start = text.find(block)
        if start >= 0:
            spans.append((start, start + len(block)))
    return spans


# ---- one request ------------------------------------------------------------------------------------

class Redaction:
    """The placeholders of one request."""

    def __init__(self, pattern, literal_numbers=()):
        self.pattern = pattern
        self.literal = frozenset(literal_numbers)   # "<Context_0007>" the text itself had: never touched
        self.mapping = {}                            # number -> word
        self.count = 0

    def redact(self, text, *, keep_glossary=True):
        if not isinstance(text, str) or not text:
            return text
        spans = _glossary_spans(text) if keep_glossary else []

        def replace(match):
            start, end = match.span()
            if any(start < b and end > a for a, b in spans):
                return match.group(0)
            word = match.group(0)
            if word.lower() in _HTML_TAGS and text[max(0, start - 2):start].endswith(("<", "</")):
                return word
            number = _number_of(word, self.literal)
            self.mapping[number] = word
            self.count += 1
            return f"<Context_{number:04d}>"

        return self.pattern.sub(replace, text)

    def saved(self):
        """What :func:`restore_saved` needs, for a reply that arrives in a later session (async batches)."""
        return {"words": {str(n): word for n, word in self.mapping.items()}, "literal": sorted(self.literal)}

    def restore(self, text):
        """*text* with every placeholder turned back into its word."""
        return restore_text(text, self.mapping, self.literal)

    def missing_from(self, sent, reply):
        """How many different redacted words of *sent* the reply does not mention."""
        wanted = set(_placeholder_numbers(sent)) & set(self.mapping)
        return len(wanted - set(_placeholder_numbers(reply))), len(wanted)


def _placeholder_numbers(text):
    return [int(m.group(1) or m.group(2)) for m in _PLACEHOLDER.finditer(text or "")]


def restore_text(text, mapping, literal=()):
    """Placeholders back to words. A number of an earlier request (a reply kept in the history) is known
    too; one that stands for nothing stays as it is."""
    if not isinstance(text, str) or "ontext" not in text.lower():
        return text

    def replace(match):
        number = int(match.group(1) or match.group(2))
        if number in literal:
            return match.group(0)
        word = mapping.get(number)
        if word is None:
            word = _originals.get(number)
        return match.group(0) if word is None else word

    return _PLACEHOLDER.sub(replace, text)


def restore_saved(text, saved):
    """:meth:`Redaction.restore` from what :meth:`Redaction.saved` stored."""
    if not isinstance(saved, dict):
        return text
    words = {int(number): word for number, word in (saved.get("words") or {}).items()}
    return restore_text(text, words, saved.get("literal") or ())


def _texts(messages):
    for message in messages or ():
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    yield part
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    yield part["text"]


def _raw_parts(raw):
    """``(part, text, is thinking)`` of Gemini's own copy of a reply (a Content object, or its saved dict)."""
    parts = raw.get("parts") if isinstance(raw, dict) else getattr(raw, "parts", None)
    for part in parts or ():
        read = part.get if isinstance(part, dict) else lambda name, p=part: getattr(p, name, None)
        if isinstance(read("text"), str):
            yield part, read("text"), bool(read("thought"))


def restore_raw_reply(raw, redaction):
    """Put the words back in Gemini's own copy of the reply too: the history keeps it."""
    for part, text, _thinking in _raw_parts(raw):
        restored = redaction.restore(text)
        if restored == text:
            continue
        if isinstance(part, dict):
            part["text"] = restored
        else:
            part.text = restored


def redact_with(pattern, messages):
    """``(messages, redaction)``: a redacted copy, or the messages themselves and None when no word is in them."""
    literal = {number for text in _texts(messages) for number in _placeholder_numbers(text)}
    redaction = Redaction(pattern, literal)
    result = []
    for message in messages or ():
        if not isinstance(message, dict):
            result.append(message)
            continue
        message = dict(message)
        content = message.get("content")
        # Gemini's own copy of an earlier reply holds the text a second time: with a listed word in it, the
        # request goes without that copy
        raw = message.get("_raw_content_object")
        if raw is not None and any(pattern.search(text) for _part, text, _thinking in _raw_parts(raw)):
            del message["_raw_content_object"]
            if not content:
                content = "".join(text for _part, text, thinking in _raw_parts(raw) if not thinking)
        if isinstance(content, str):
            message["content"] = redaction.redact(content)
        elif isinstance(content, list):
            message["content"] = [
                {**part, "text": redaction.redact(part["text"])}
                if isinstance(part, dict) and isinstance(part.get("text"), str) else redaction.redact(part)
                for part in content]
        result.append(message)
    return result, redaction


def redact_messages(messages, context=None):
    """The messages to send: ``(messages, redaction)``. The redaction is None while Auto Redaction is off
    and for the glossary's own requests."""
    if "glossary" in str(context or "").lower():
        return messages, None
    pattern = _active_pattern()
    if pattern is None:
        return messages, None
    return redact_with(pattern, messages)


def last_user_text(messages):
    for message in reversed(messages or ()):
        if isinstance(message, dict) and message.get("role") == "user":
            return "\n".join(_texts([message]))
    return ""
