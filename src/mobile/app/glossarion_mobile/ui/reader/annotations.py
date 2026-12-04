"""Reader bookmarks and highlights: the GUI-free logic (no Flet).

Highlights (the chapters drawer's Highlights tab, the selection's colour dots) are stored per book in Prefs
``reader_highlights`` next to ``reader_bookmarks``: ``{bid: [{id, href, chapter, mode, text, prefix, suffix,
offset, length, fraction, colour, note, created, updated}]}``.

A highlight is anchored by its text, not by a DOM path: ``text`` is what was selected, ``prefix`` / ``suffix`` up
to :data:`CONTEXT_CHARS` characters around it and ``offset`` where it started, all in the chapter's *squeezed*
text (every whitespace character removed, :func:`squeeze`). Removing whitespace makes the anchor survive what
changes between two renders of the same chapter: pagination, reflow, a theme or font change, paragraph spacing
(the page DOM and the native blocks join paragraphs differently). :func:`find_anchor` takes every occurrence of
the text and keeps the one whose context matches best (ties: the one nearest the old offset), so a repeated
phrase still lands on the right copy. ``reader_doc``-free: the page script does the same with the same rules
(``bridge.ANCHOR_JS``), and the native page uses these functions (:func:`block_ranges`, :func:`split_spans`).
"""

from __future__ import annotations

import re
import secrets
from typing import Any, Iterable, Mapping, Optional, Sequence

__all__ = [
    "CONTEXT_CHARS",
    "DEFAULT_COLOUR",
    "HIGHLIGHT_COLOURS",
    "MAX_ANCHOR_CHARS",
    "MAX_HIGHLIGHT_CHARS",
    "WS_CLASS",
    "block_ranges",
    "bookmark_at",
    "colour_hex",
    "find_anchor",
    "highlight_snippet",
    "is_space",
    "make_anchor",
    "new_highlight_id",
    "page_highlights",
    "split_spans",
    "squeeze",
    "utf16_len",
    "valid_colour",
]

CONTEXT_CHARS = 32  # squeezed characters of context kept on each side
MAX_ANCHOR_CHARS = 2000  # squeezed characters of a highlight's text searched for (its head); the rest only extends it
MAX_HIGHLIGHT_CHARS = 20000  # characters of a selection that can be highlighted (a longer one is refused, not cut)
#: colour name -> mark colour (drawn at 40 % over the page, so it works on light and dark pages)
HIGHLIGHT_COLOURS = {
    "yellow": "#fdd835",
    "green": "#66bb6a",
    "blue": "#42a5f5",
    "pink": "#ec407a",
    "orange": "#ffa726",
}
DEFAULT_COLOUR = "yellow"
#: What counts as whitespace for anchors, written once for both languages: the page script (``bridge.ANCHOR_JS``)
#: uses this same class. It is the union of Python's and JavaScript's ``\s`` (JS adds U+FEFF, Python adds
#: U+001C-U+001F and U+0085), so a squeezed text is the same string on both sides.
WS_CLASS = r"[\t\n\x0b\x0c\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]"
_WS = re.compile(WS_CLASS + "+")
_WS1 = re.compile(WS_CLASS)


def squeeze(text: Any) -> str:
    """``text`` without any whitespace (:data:`WS_CLASS`; the anchor's coordinate space)."""
    return _WS.sub("", str(text or ""))


def is_space(ch: str) -> bool:
    """Whether the character ``ch`` is anchor whitespace (:data:`WS_CLASS`)."""
    return bool(_WS1.fullmatch(ch))


def utf16_len(text: str) -> int:
    """``len`` of ``text`` in UTF-16 code units (JavaScript's ``length``: a character beyond U+FFFF counts 2)."""
    return len(text) + sum(1 for ch in text if ord(ch) > 0xFFFF)


def valid_colour(name: Any) -> str:
    """``name`` when it is one of :data:`HIGHLIGHT_COLOURS`, else :data:`DEFAULT_COLOUR`."""
    return str(name) if str(name or "") in HIGHLIGHT_COLOURS else DEFAULT_COLOUR


def colour_hex(name: Any) -> str:
    return HIGHLIGHT_COLOURS.get(str(name or ""), HIGHLIGHT_COLOURS[DEFAULT_COLOUR])


def new_highlight_id() -> str:
    return "h" + secrets.token_hex(6)


def make_anchor(canon: str, start: int, end: int) -> dict:
    """The anchor of ``canon[start:end]`` (``canon`` is a squeezed chapter text)."""
    start = max(0, min(int(start), len(canon)))
    end = max(start, min(int(end), len(canon)))
    return {
        "text": canon[start:end],
        "prefix": canon[max(0, start - CONTEXT_CHARS):start],
        "suffix": canon[end:end + CONTEXT_CHARS],
        "offset": start,
        "length": len(canon),
    }


def _common_tail(a: str, b: str) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def _common_head(a: str, b: str) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def find_anchor(canon: str, anchor: Mapping[str, Any]) -> Optional[tuple]:
    """``(start, end)`` of the anchor in the squeezed chapter text ``canon``, or None when the text is not there.

    The head of the text (:data:`MAX_ANCHOR_CHARS`) is searched for; every occurrence is scored by how much of the
    stored prefix / suffix matches around it; the old offset only breaks ties (scaled to the new text's length
    when that changed). The range covers the whole stored text (a long highlight keeps its length after a reload).
    The page script implements the same rules."""
    whole = squeeze(anchor.get("text"))
    text = whole[:MAX_ANCHOR_CHARS]
    if not text or not canon:
        return None
    prefix = squeeze(anchor.get("prefix"))
    suffix = squeeze(anchor.get("suffix"))
    try:
        offset = int(anchor.get("offset"))
    except (TypeError, ValueError):
        offset = -1
    try:
        length = int(anchor.get("length") or 0)
    except (TypeError, ValueError):
        length = 0
    if offset >= 0 and length > 0 and length != len(canon):
        offset = int(offset * len(canon) / float(length) + 0.5)
    best: Optional[tuple] = None
    at = canon.find(text)
    while at >= 0:
        score = _common_tail(prefix, canon[max(0, at - len(prefix)):at]) + \
            _common_head(suffix, canon[at + len(text):at + len(text) + len(suffix)])
        distance = abs(at - offset) if offset >= 0 else 0
        key = (score, -distance)
        if best is None or key > best[0]:
            best = (key, at)
        at = canon.find(text, at + 1)
    if best is None:
        return None
    return best[1], min(len(canon), best[1] + max(len(text), len(whole)))


def block_ranges(texts: Sequence[str]) -> list:
    """``[(start, end)]`` of each block's squeezed text in the chapter's squeezed text (the blocks joined)."""
    out, at = [], 0
    for text in texts:
        n = len(squeeze(text))
        out.append((at, at + n))
        at += n
    return out


def page_highlights(highlights: Iterable[Mapping[str, Any]], href: Optional[str] = None, *,
                    with_offset: bool = True) -> list:
    """The stored highlights of chapter ``href`` (all of them for ``None``: the caller chose them) as the page's
    config: ``[{id, t, p, s, o, n, z, c, note}]`` (``t`` the head searched for, ``z`` the whole squeezed text's
    length in UTF-16 units, ``o`` -1 when the offset is no hint, e.g. several chapters on one page)."""
    out = []
    for entry in highlights or ():
        if not isinstance(entry, Mapping) or not entry.get("id") or not entry.get("text"):
            continue
        if href is not None and str(entry.get("href") or "") != href:
            continue
        whole = squeeze(entry.get("text"))
        out.append({
            "id": str(entry["id"]),
            "t": whole[:MAX_ANCHOR_CHARS],
            "p": str(entry.get("prefix") or "")[-CONTEXT_CHARS:],
            "s": str(entry.get("suffix") or "")[:CONTEXT_CHARS],
            "o": int(entry.get("offset") or 0) if with_offset else -1,
            "n": int(entry.get("length") or 0) if with_offset else 0,
            "z": utf16_len(whole),
            "c": valid_colour(entry.get("colour")),
            "note": bool(entry.get("note")),
        })
    return out


def split_spans(spans: Sequence[tuple], ranges: Sequence[tuple]) -> list:
    """A native paragraph's ``spans`` (``[(text, styles)]``) cut at the highlight ``ranges`` (``[(start, end,
    colour, id)]`` in the paragraph's own squeezed coordinates) -> ``[(text, styles, colour or None, id or None)]``.
    Whitespace never counts, so a highlight that starts after a space starts at the next visible character."""
    marks = sorted((int(s), int(e), c, i) for s, e, c, i in ranges if e > s)
    out: list = []
    pos = 0  # squeezed characters seen so far

    def mark_at(p: int) -> tuple:
        for s, e, c, i in marks:
            if s <= p < e:
                return c, i
        return None, None

    run: tuple = (None, None)  # the state of the character before
    for text, styles in spans:
        current: Optional[list] = None
        for ch in str(text):
            if is_space(ch):
                # a space inside a highlight (the next visible character is in the same one) is highlighted too
                state = run if run[0] is not None and mark_at(pos) == run else (None, None)
            else:
                state = mark_at(pos)
                pos += 1
            run = state
            if current is not None and (current[2], current[3]) == state:
                current[0] += ch
            else:
                if current is not None:
                    out.append(tuple(current))
                current = [ch, styles, state[0], state[1]]
        if current is not None:
            out.append(tuple(current))
    return out


def highlight_snippet(entry: Mapping[str, Any], limit: int = 160) -> str:
    text = " ".join(str(entry.get("text") or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def bookmark_at(bookmarks: Sequence[Mapping[str, Any]], href: str, fraction: float, pages: int = 0) -> Optional[int]:
    """The index of a bookmark on the page at ``href`` / ``fraction`` (the page a paged chapter of ``pages`` pages
    shows: within half a page; else within 2 % of the chapter), or None."""
    tolerance = (0.5 / pages) if pages and pages > 1 else 0.02
    for index, mark in enumerate(bookmarks or ()):
        try:
            if str(mark.get("href") or "") == str(href or "") and \
                    abs(float(mark.get("fraction") or 0.0) - float(fraction or 0.0)) <= tolerance + 1e-9:
                return index
        except (TypeError, ValueError, AttributeError):
            continue
    return None
