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
from bisect import bisect_right
from collections import OrderedDict

__all__ = [
    "ENABLED_KEY", "WORDS_KEY", "load_enabled", "load_words", "clean_word", "add_word", "edit_word",
    "merge_word_lines", "read_word_file", "register_glossary_text", "Redaction", "redact_messages",
    "redact_with", "restore_text", "restore_saved", "button_text", "add_lines", "added_message", "LINES_JS",
    "MENU_TEXT", "OPEN_TEXT", "marked_words", "mark_ranges", "mark_colours", "MARKS_JS", "marks_script",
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


# ---- "Add to auto redaction" in the EPUB readers ---------------------------------------------------

MENU_TEXT = "Add to auto redaction"
OPEN_TEXT = "Open auto redaction menu"


def add_lines(config, lines):
    """Put whole lines of a book at the top of the configured words, in *config* itself: ``(added, skipped)``."""
    words = load_words(config)
    fresh = list(words)
    added, skipped = merge_word_lines(fresh, lines)
    if added:
        config[WORDS_KEY] = fresh[len(words):] + words
    return added, skipped


def added_message(lines, added, enabled):
    """What a reader says after :func:`add_lines`."""
    lines = [line for line in map(clean_word, lines) if line]
    if not lines:
        return "There is no text here to add"
    line = lines[0] if len(lines[0]) <= 60 else lines[0][:59] + "\u2026"
    if not added:
        return f"Already in the redaction list: {line}" if len(lines) == 1 else "Already in the redaction list"
    text = f"Added to auto redaction: {line}" if added == 1 and len(lines) == 1 else (
        f"Added {added} line{'' if added == 1 else 's'} to auto redaction")
    return text if enabled else text + " (Auto Redaction is off in Settings)"


#: ``glLines(range)``: the whole lines of a page a DOM range touches; a collapsed range (a click) gives the one it is
#: in. A line is a paragraph, or the part of it between two <br>; furigana readings are left out.
#: ``glLinesAt(x, y)``: the line at a point, or every selected line when the point is in the selection.
LINES_JS = r"""
function glLines(range) {
  var SKIP = {RT: 1, RP: 1, SCRIPT: 1, STYLE: 1, NOSCRIPT: 1, TEMPLATE: 1};
  function tag(n) { return String(n.nodeName || '').toUpperCase(); }
  function inline(el) {
    var d = '';
    try { d = String(window.getComputedStyle(el).display || ''); } catch (e) {}
    return d === '' || d === 'contents' || d.indexOf('inline') === 0 || d.indexOf('ruby') === 0;
  }
  var root = range.commonAncestorContainer;
  if (root.nodeType !== 1) { root = root.parentNode; }
  while (root && root !== document.body && root.parentNode && root.parentNode.nodeType === 1 && inline(root)) {
    root = root.parentNode;
  }
  if (!root) { return []; }
  var out = [], text = '', hit = false;
  function touches(n) {
    if (!range.intersectsNode(n)) { return false; }
    if (range.collapsed) { return true; }
    if (n === range.endContainer && range.endOffset === 0) { return false; }
    return !(n === range.startContainer && range.startOffset >= (n.nodeValue || '').length);
  }
  function end() {
    var line = text.replace(/\s+/g, ' ').trim();
    if (hit && line) { out.push(line); }
    text = ''; hit = false;
  }
  (function walk(el) {
    for (var n = el.firstChild; n; n = n.nextSibling) {
      if (n.nodeType === 3) {
        text += n.nodeValue || '';
        if (!hit && touches(n)) { hit = true; }
      } else if (n.nodeType === 1) {
        var t = tag(n);
        if (SKIP[t]) {
          if (range.collapsed && range.intersectsNode(n)) { hit = true; }
        } else if (t === 'BR') { end(); }
        else if (inline(n)) { walk(n); }
        else { end(); walk(n); end(); }
      }
    }
  })(root);
  end();
  return out;
}
function glLinesAt(x, y) {
  var sel = window.getSelection ? window.getSelection() : null, i, b, range = null;
  if (sel && sel.rangeCount && !sel.isCollapsed) {
    var boxes = sel.getRangeAt(0).getClientRects();
    for (i = 0; i < boxes.length; i++) {
      b = boxes[i];
      if (x >= b.left && x <= b.right && y >= b.top && y <= b.bottom) { return glLines(sel.getRangeAt(0)); }
    }
  }
  var el = document.elementFromPoint(x, y);
  if (!el || el === document.body || el === document.documentElement) { return []; }
  if (document.caretRangeFromPoint) { range = document.caretRangeFromPoint(x, y); }
  if (!range || !el.contains(range.startContainer)) {
    range = document.createRange();
    range.selectNodeContents(el);
    range.collapse(true);
    if (!(el.textContent || '').trim()) { return []; }
  }
  var node = range.startContainer;
  if (node.nodeType === 1 && node.childNodes.length) {
    node = node.childNodes[Math.min(range.startOffset, node.childNodes.length - 1)];
    while (node.nodeType === 1 && node.firstChild) { node = node.firstChild; }
    if (node.nodeType === 3) { range = document.createRange(); range.setStart(node, 0); range.collapse(true); }
  }
  return glLines(range);
}
"""


# ---- the marks of the EPUB readers --------------------------------------------------------------------

def mark_colours(page):
    """``(background, text)`` of a mark on a page of the colour *page* (``#rrggbb``): the inverse of the page's colour
    under text in the page's colour. A middle grey's inverse is itself: black or white there."""
    match = re.match(r"#?([0-9a-fA-F]{6})", str(page or ""))
    rgb = [int((match.group(1) if match else "1e1e1e")[i:i + 2], 16) for i in (0, 2, 4)]
    back = [255 - part for part in rgb]
    light = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    if abs(255 - 2 * light) < 90:
        back = [0 if light > 127 else 255] * 3
    return tuple("#%02x%02x%02x" % tuple(colour) for colour in (back, rgb))


def marked_words(config):
    """The words a reader marks: the listed ones, none while Auto Redaction is off (they are sent then)."""
    return load_words(config) if load_enabled(config) else []


def mark_ranges(text, words):
    """``[(start, end)]`` of the listed words in one paragraph of plain text."""
    pattern = compile_words(words)
    return [match.span() for match in pattern.finditer(text or "")] if pattern else []


#: ``glMarkRedacted(words)``: mark the listed words of the page in the inverse of its colour (:func:`mark_colours`),
#: by the matching rules of :func:`compile_words`. The page itself is not changed (CSS Custom Highlight), so positions stay as they are.
MARKS_JS = r"""
function glMarkRedacted(words) {
  if (!window.CSS || !CSS.highlights || !window.Highlight || !document.body) { return 0; }
  CSS.highlights.delete('gl-redacted');
  var SPACED = '0-9A-Za-z\\u00c0-\\u024f\\u0370-\\u052f\\u1e00-\\u1eff', spaced = new RegExp('[' + SPACED + ']');
  var parts = (words || []).slice().sort(function (a, b) { return b.length - a.length; }).map(function (w) {
    var body = w.split(/\s+/).map(function (p) { return p.replace(/[.*+?^${}()|[\]\\\/-]/g, '\\$&'); }).join('\\s+');
    return (spaced.test(w.charAt(0)) ? '(?<![' + SPACED + '])' : '') + body
      + (spaced.test(w.charAt(w.length - 1)) ? '(?![' + SPACED + '])' : '');
  });
  if (!parts.length) { return 0; }
  var find;
  try { find = new RegExp(parts.join('|'), 'gi'); } catch (e) { return 0; }
  var page = null;   // the colour the page shows
  [document.body, document.documentElement].forEach(function (el) {
    var c = window.getComputedStyle(el).backgroundColor.match(/[\d.]+/g);
    if (!page && c && c.length >= 3 && (c.length < 4 || +c[3] > 0)) { page = c.slice(0, 3).map(Number); }
  });
  page = page || [255, 255, 255];
  var light = 0.299 * page[0] + 0.587 * page[1] + 0.114 * page[2];
  var back = page.map(function (part) {
    return Math.abs(255 - 2 * light) < 90 ? (light > 127 ? 0 : 255) : 255 - part;
  });
  var style = document.getElementById('gl-redacted-style');
  if (!style) {
    style = document.createElement('style');
    style.id = 'gl-redacted-style';
    (document.head || document.documentElement).appendChild(style);
  }
  style.textContent = '::highlight(gl-redacted){background-color:rgb(' + back + ');color:rgb(' + page + ');}';
  var SKIP = {RT: 1, RP: 1, SCRIPT: 1, STYLE: 1, NOSCRIPT: 1, TEMPLATE: 1};
  var ranges = [], text = '', nodes = [];
  function inline(el) {
    var d = '';
    try { d = String(window.getComputedStyle(el).display || ''); } catch (e) {}
    return d === '' || d === 'contents' || d.indexOf('inline') === 0 || d.indexOf('ruby') === 0;
  }
  function place(at, last) {
    for (var i = nodes.length - 1; i > 0 && (nodes[i][1] > at || (last && nodes[i][1] === at)); i--) {}
    return [nodes[i][0], at - nodes[i][1]];
  }
  function end() {
    var m;
    find.lastIndex = 0;
    while (nodes.length && (m = find.exec(text))) {
      if (!m[0]) { find.lastIndex++; continue; }
      var a = place(m.index, false), b = place(m.index + m[0].length, true), r = document.createRange();
      r.setStart(a[0], a[1]); r.setEnd(b[0], b[1]);
      ranges.push(r);
    }
    text = ''; nodes = [];
  }
  (function walk(el) {
    for (var n = el.firstChild; n; n = n.nextSibling) {
      if (n.nodeType === 3) {
        if (n.nodeValue) { nodes.push([n, text.length]); text += n.nodeValue; }
      } else if (n.nodeType === 1) {
        var t = String(n.nodeName || '').toUpperCase();
        if (SKIP[t]) { continue; }
        if (t === 'BR') { end(); }
        else if (inline(n)) { walk(n); }
        else { end(); walk(n); end(); }
      }
    }
  })(document.body);
  end();
  if (!ranges.length) { return 0; }
  var marks = new Highlight();
  marks.priority = -1;   // a search hit stays visible on top
  ranges.forEach(function (r) { marks.add(r); });
  CSS.highlights.set('gl-redacted', marks);
  return ranges.length;
}
"""


def marks_script(words):
    return f"(function(){{{MARKS_JS}\nreturn glMarkRedacted({json.dumps(list(words))});}})()"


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


# A listed line of a book can have markup in it ("...<b>...</b>...", furigana, "&amp;"). It is looked for a second
# time in the text without that markup, and what it covers is replaced as a whole when the tags in it are complete.
_INLINE_TAGS = ("a abbr acronym b bdi bdo big cite code del dfn em font i ins kbd label mark q rb ruby s samp small "
                "span strike strong sub sup time tt u var wbr")
_MARKUP = re.compile(
    r"(?P<reading><r[tp]\b[^<>]*>[^<]*</r[tp]\s*>)"
    rf"|(?P<inline></?(?:{_INLINE_TAGS.replace(' ', '|')})\b[^<>]*>)"
    r"|(?P<tag></?[A-Za-z!][^<>]*>)"
    r"|(?P<entity>&(?:amp|lt|gt|quot|apos|nbsp|#39|#160);)", re.IGNORECASE)
_ENTITIES = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'", "#39": "'", "nbsp": " ", "#160": " "}
_TAG_BEFORE = re.compile(r"<[A-Za-z][^<>]*>\Z")
_TAG_AFTER = re.compile(r"(?:<r[tp]\b[^<>]*>[^<]*</r[tp]\s*>)*</[^<>]*>", re.IGNORECASE)
_TAG = re.compile(r"<(/?)([A-Za-z][\w:-]*)[^<>]*?(/?)>")


def _unmarked(text):
    """*text* without its inline markup, and where its parts were: ``[(start in the result, start in text)]``.
    Other tags stay a break no word reaches over."""
    out, starts, size, last = [], [], 0, 0

    def put(piece, at):
        nonlocal size
        if piece:
            starts.append((size, at))
            out.append(piece)
            size += len(piece)

    for match in _MARKUP.finditer(text):
        put(text[last:match.start()], last)
        if match.lastgroup == "tag":
            put("\0", match.start())
        elif match.lastgroup == "entity":
            put(_ENTITIES[match.group(0)[1:-1].lower()], match.start())
        last = match.end()
    put(text[last:], last)
    return "".join(out), starts


def _open_tags(piece):
    """``(closing tags without their start, opening tags without their end)`` in *piece*."""
    closing, opened = 0, []
    for match in _TAG.finditer(piece):
        name = match.group(2).lower()
        if match.group(3) or name == "wbr":
            continue
        if not match.group(1):
            opened.append(name)
        elif opened and opened[-1] == name:
            opened.pop()
        elif opened:
            return None
        else:
            closing += 1
    return closing, len(opened)


def _marked_spans(pattern, text):
    """The matches that have markup in them, as spans of *text*."""
    if "<" not in text and "&" not in text:
        return []
    plain, starts = _unmarked(text)
    if plain == text:
        return []
    at = [start for start, _ in starts]

    def place(index):
        part = bisect_right(at, index) - 1
        start, origin = starts[part]
        return origin + index - start, part

    spans = []
    for match in pattern.finditer(plain):
        start, _ = place(match.start())
        last, part = place(match.end() - 1)
        entity = _MARKUP.match(text, last)
        end = entity.end() if entity and entity.lastgroup == "entity" else last + 1
        if text[start:end] == match.group(0):
            continue                       # no markup in it: found in the text itself
        tags = _open_tags(text[start:end])
        while tags and tags[0]:            # "<b>Ann</b> Lee": the <b> belongs to it
            before = _TAG_BEFORE.search(text, max(0, start - 500), start)
            if not before:
                break
            start = before.start()
            tags = _open_tags(text[start:end])
        while tags and tags[1]:
            after = _TAG_AFTER.match(text, end)
            if not after:
                break
            end = after.end()
            tags = _open_tags(text[start:end])
        if tags == (0, 0):
            spans.append((start, end))
    return spans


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

        def free(start, end, taken):
            return not any(start < b and end > a for a, b in taken)

        def placeholder(word):
            number = _number_of(word, self.literal)
            self.mapping[number] = word
            self.count += 1
            return f"<Context_{number:04d}>"

        marked = []
        for start, end in _marked_spans(self.pattern, text):
            if free(start, end, spans) and free(start, end, marked):
                marked.append((start, end))
        taken = spans + marked

        def replace(match):
            start, end = match.span()
            word = match.group(0)
            if not free(start, end, taken):
                return word
            if word.lower() in _HTML_TAGS and text[max(0, start - 2):start].endswith(("<", "</")):
                return word
            return placeholder(word)

        if not marked:
            return self.pattern.sub(replace, text)
        found = [(start, end, None) for start, end in marked]
        found += [(m.start(), m.end(), m) for m in self.pattern.finditer(text)]
        out, last = [], 0
        for start, end, match in sorted(found, key=lambda item: item[:2]):
            if start < last:
                continue
            out += [text[last:start], placeholder(text[start:end]) if match is None else replace(match)]
            last = end
        return "".join(out) + text[last:]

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
