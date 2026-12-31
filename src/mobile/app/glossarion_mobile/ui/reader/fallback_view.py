"""Native fallback page (UI_SPEC §3.11 "Native fallback").

Used where flet-webview has no platform view (Windows / Linux dev, web), for
the "Lightweight reader" switch and after a WebView failure: the chapter as a
scrolling ``ListView`` of ``Text`` / ``Image`` controls in the reader theme's
colours and typography (font size pt → px like the page, line spacing as the
text height). A ``GestureDetector`` maps taps (centre: chrome, edges: scroll a
screen, and at the end / start of the chapter :meth:`FallbackPage.page_by`
reports :data:`PAGE_EDGE` so the Reader opens the next / previous chapter, like
the page's ``edge`` event), pinch (font size steps, like the page's two-finger
events), long-press on a paragraph (the selection actions for that
paragraph) and a double tap on an image (the Reader's full-screen image viewer,
like the page's ``img`` event; a pinch here always changes the font size). The text is never OS-selectable: a ``SelectableText`` wins the
gesture arena over the tap zones and the paragraph long-press, and native
selection reports no text anyway.

Highlights (``annotations``) are found in the chapter's blocks with the page's anchor rules and drawn as span
backgrounds (headings too). With tap zones off a tap on one reports its id (``on_highlight``); with them on a tap
anywhere still turns the page, and the paragraph's long-press menu lists its highlights instead
(``paragraph_highlights``). :meth:`FallbackPage.scroll_to_highlight` brings one into view (the lazy list builds
the paragraph first: an estimated offset, then its key), and a long-pressed paragraph's place is kept
(``paragraph_anchor``) so the selection's highlight dots can mark that paragraph.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Mapping, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.reader import model as rm
from glossarion_mobile.ui.reader.annotations import (block_ranges, colour_hex, find_anchor, make_anchor,
                                                      split_spans, squeeze)
from glossarion_mobile.ui.reader.blocks import Block

__all__ = ["PAGE_EDGE", "PAGE_SCROLLED", "TEXT_COLUMN_MAX", "FallbackPage", "font_family_for"]

log = logging.getLogger("glossarion.reader")

_HEADING_SCALE = {1: 1.6, 2: 1.4, 3: 1.25, 4: 1.12, 5: 1.05, 6: 1.0}
_PINCH_STEP = 0.15
#: ``page_by`` results: the list is at the end / start (turn the chapter), or it scrolled a screen.
REDACTED = "redacted"  # the "colour" of a redacted word's range
PAGE_EDGE = "edge"
PAGE_SCROLLED = "scrolled"
PAGE_SCROLL_MS = 180  # the edge-tap scroll animation
#: Seconds after the animation for its scroll events to arrive. Flet sends ``on_scroll`` only
#: from scroll notifications, never on layout: a chapter shorter than the screen never sends one.
PAGE_SETTLE = 0.15
#: With nothing known about the list (no scroll event since the chapter was drawn) a page turn that
#: saw no event waits this much longer before it calls the chapter short: a busy phone's events late.
PAGE_LATE_GRACE = 0.2
EDGE_SLACK = 1.0  # logical pixels from the bound that count as "at the end"
#: Desktop windows (the wide classes): the text column stops growing here and stays centred, so a line
#: never runs across a 1600 dp window (the Reader sets :attr:`FallbackPage.text_max`; phones keep None).
TEXT_COLUMN_MAX = 760.0


def font_family_for(family: str) -> Optional[str]:
    text = (family or "").strip().lower()
    if text in ("", rm.EMBEDDED_CSS.lower(), "serif"):
        return "serif"
    if text == "sans":
        return None
    if text == "mono":
        return "monospace"
    return family


class FallbackPage:
    def __init__(
        self,
        *,
        on_tap_zone: Callable[[str], Any],  # "prev" | "next" | "centre"
        on_pinch: Callable[[int], Any],
        on_pinch_end: Callable[[], Any],
        on_paragraph: Callable[[str], Any],
        on_scroll: Callable[[float], Any],
        on_image: Optional[Callable[[bytes], Any]] = None,  # a double-tapped image: the full-screen viewer
        on_highlight: Optional[Callable[[str], Any]] = None,  # a tapped highlight: its id
    ) -> None:
        self.on_tap_zone = on_tap_zone
        self.on_highlight = on_highlight
        self.canon = ""  # the chapter's squeezed text (the highlights' coordinate space)
        self.block_spans: list = []  # (start, end) of each block in ``canon``
        self.highlight_keys: dict = {}  # highlight id -> the key of the first paragraph it marks
        self.highlight_blocks: dict = {}  # highlight id -> the index of that paragraph
        self.redacted_words: list = []  # what Auto Redaction hides from the AI: marked (the Reader sets it)
        self.block_marks: dict = {}  # block index -> its highlight ranges (``_highlight_ranges``)
        self.block_boxes: dict = {}  # block index -> the Container drawing it (the read-aloud mark)
        self.tts_index: Optional[int] = None  # the block being read aloud (set_tts_paragraph)
        self.paragraph_anchor: Optional[dict] = None  # the anchor of the paragraph long-pressed last
        self.paragraph_point: Optional[tuple] = None  # where it was pressed, in the window
        self.selected_index: Optional[int] = None  # the paragraph the selection menu is open for
        self.paragraph_highlights: list = []  # the ids of the highlights on that paragraph
        self.on_image = on_image
        self.on_pinch = on_pinch
        self.on_pinch_end = on_pinch_end
        self.on_paragraph = on_paragraph
        self.on_scroll = on_scroll
        self.blocks: list[Block] = []
        # the page area's size (the Reader passes the screen less the system bars / cutouts its
        # SafeArea keeps the page out of, and less the tablet chapters panel)
        self.width = 400.0
        self.height = 800.0
        self.text_max: Optional[float] = None  # the text column's cap (desktop windows), None: the margins only
        self.margins = float(rm.MOBILE_DEFAULTS["margins"])  # the reader's page margins (``render`` takes the current ones)
        self._pinch_base = 1.0
        # the list's scroll metrics from its last on_scroll event (None: none since the last render)
        self.pixels: Optional[float] = None
        self.min_extent = 0.0
        self.max_extent: Optional[float] = None
        self.viewport: Optional[float] = None  # its visible height (None: no event since the size changed)
        self.scroll_events = 0
        self.render_serial = 0  # counts render() calls (a page_by that saw a new chapter drawn says nothing)
        self.list_view = ft.ListView(controls=[], expand=True, spacing=0, on_scroll=self._on_scroll,
                                     key="reader-fallback-list")
        self.container = ft.Container(content=self.list_view, expand=True, bgcolor="#1e1e1e")
        self.control = ft.GestureDetector(
            content=self.container,
            expand=True,
            on_tap_up=self._on_tap,
            on_scale_start=self._on_scale_start,
            on_scale_update=self._on_scale_update,
            on_scale_end=lambda e: call_handler(self.on_pinch_end),
            key="reader-fallback",
        )

    def set_size(self, width: Optional[float], height: Optional[float]) -> None:
        if width:
            self.width = float(width)
        if height and float(height) != self.height:
            self.height = float(height)
            self.viewport = None  # rotated / resized: the last event's viewport is stale
        self._apply_padding()

    def side_padding(self) -> float:
        """The list's left / right padding: the reader's margins, more once a capped column leaves room."""
        margins = float(self.margins or 0)
        if not self.text_max or not self.width:
            return margins
        return max(margins, (self.width - float(self.text_max)) / 2)

    def _apply_padding(self, *, push: bool = True) -> None:
        padding = ft.Padding.symmetric(horizontal=self.side_padding(), vertical=16)
        current = self.list_view.padding
        if isinstance(current, ft.Padding) and current.left == padding.left and current.top == padding.top:
            return
        self.list_view.padding = padding
        if push:
            self._push(self.list_view)

    def page_step(self) -> float:
        """What an edge tap scrolls: 90 % of the list's visible height (its scroll events' viewport,
        else the page area's height), so a turn never skips a line the reader has not seen."""
        return 0.9 * max(1.0, min(self.viewport or self.height, self.height))

    @staticmethod
    def _block_text(block: Block) -> str:
        if block.kind in ("image", "rule"):
            return ""
        return "".join(t for t, _ in block.spans) if block.spans else str(block.text or "")

    def _highlight_ranges(self, highlights: Sequence[Mapping[str, Any]]) -> dict:
        """block index -> ``[(start, end, colour, id)]`` in the block's own squeezed coordinates."""
        out: dict = {}
        self.highlight_keys = {}
        self.highlight_blocks = {}
        for entry in highlights or ():
            found = find_anchor(self.canon, entry) if isinstance(entry, Mapping) else None
            if found is None:
                continue
            start, end = found
            for index, (bs, be) in enumerate(self.block_spans):
                if be <= start or bs >= end or be == bs:
                    continue
                out.setdefault(index, []).append((max(start, bs) - bs, min(end, be) - bs,
                                                  str(entry.get("colour") or ""), str(entry.get("id") or "")))
                self.highlight_keys.setdefault(str(entry.get("id") or ""), f"reader-fallback-b{index}")
                self.highlight_blocks.setdefault(str(entry.get("id") or ""), index)
        return out

    def paragraph_anchor_for(self, index: int) -> Optional[dict]:
        """The highlight anchor of the whole paragraph ``index`` (None for a block without text)."""
        if not 0 <= index < len(self.block_spans):
            return None
        start, end = self.block_spans[index]
        if end <= start:
            return None
        anchor = make_anchor(self.canon, start, end)
        anchor["text"] = self._block_text(self.blocks[index])
        anchor["fraction"] = start / float(len(self.canon) or 1)
        return anchor

    def mark_selected(self, index: Optional[int]) -> None:
        """Tint the paragraph the selection menu is open for (None: no longer)."""
        for i, colour in ((self.selected_index, None), (index, ft.Colors.with_opacity(0.35, ft.Colors.PRIMARY))):
            box = self.block_boxes.get(i) if i is not None else None
            if box is not None and i != self.tts_index:
                box.bgcolor = colour
                self._push(box)
        self.selected_index = index

    def _on_long_press(self, index: int, text: str, event: Any = None) -> None:
        point = getattr(event, "global_position", None)
        self.paragraph_point = (float(point.x), float(point.y)) if point is not None else None
        self.paragraph_anchor = self.paragraph_anchor_for(index)
        seen: list = []
        for _s, _e, _c, hid in self.block_marks.get(index, ()):
            if hid and hid not in seen:
                seen.append(hid)
        self.paragraph_highlights = seen
        self.mark_selected(index)
        call_handler(self.on_paragraph, text)

    def _with_redactions(self, block: Block, ranges: Sequence[tuple]) -> list:
        """A block's highlight ``ranges`` with its redacted words, which cover a highlight under them."""
        if not self.redacted_words:
            return list(ranges)
        import auto_redaction

        text = self._block_text(block)
        marked = [(len(squeeze(text[:s])), len(squeeze(text[:e])), REDACTED, "")
                 for s, e in auto_redaction.mark_ranges(text, self.redacted_words)]
        for bs, be, _c, _h in marked:
            ranges = [part for s, e, c, h in ranges
                      for part in (((s, e, c, h),) if e <= bs or s >= be else ((s, bs, c, h), (be, e, c, h)))
                      if part[1] > part[0]]
        return list(ranges) + marked

    def _spans(self, text: str, spans: Sequence[tuple], ranges: Sequence[tuple], prefix: str,
               tappable: bool) -> list:
        """A block's ``TextSpan`` list: its styled spans cut at its highlight ``ranges`` (none: as they are)."""
        from auto_redaction import mark_colours

        mark_back, mark_text = mark_colours((getattr(self, "_drawn", None) or ({},))[0].get("bg"))

        pieces = split_spans(list(spans) or [(text, ())], ranges or ())
        return [ft.TextSpan(
            prefix + t if i == 0 else t,
            style=ft.TextStyle(weight=ft.FontWeight.W_600 if "bold" in s else None,
                               italic=True if "italic" in s else None,
                               color=mark_text if c == REDACTED else None,
                               bgcolor=mark_back if c == REDACTED else (
                                   ft.Colors.with_opacity(0.4, colour_hex(c)) if hid else None)),
            on_click=(lambda e, h=hid: call_handler(self.on_highlight, h)) if hid and tappable else None)
            for i, (t, s, c, hid) in enumerate(pieces)]

    def render(self, blocks: Sequence[Block], *, theme: Mapping[str, Any], settings: rm.ReaderSettings,
               images: Optional[Mapping[str, bytes]] = None, keep_offset: bool = False,
               highlights: Sequence[Mapping[str, Any]] = ()) -> None:
        """Draw ``blocks``. A new chapter starts at the top: its scroll metrics are unknown until the
        list sends a scroll event. ``keep_offset`` (the same chapter drawn again, e.g. an Aa change):
        the list keeps its offset, so ``pixels`` is kept; the extent is not (the layout changed).
        ``highlights`` are this chapter's stored highlights (drawn where their text is found)."""
        self.blocks = list(blocks)
        self._drawn = (dict(theme), settings, images, [dict(h) for h in highlights or ()])
        texts = [self._block_text(b) for b in self.blocks]
        self.block_spans = block_ranges(texts)
        self.canon = "".join(squeeze(t) for t in texts)
        marks = self._highlight_ranges(highlights)
        self.block_marks = marks
        self.paragraph_anchor = None
        self.paragraph_highlights = []
        # with tap zones on, a highlight's span takes no tap (it would win over the page turn there)
        tappable = not getattr(settings, "tap_zones", True)
        self.render_serial += 1
        self.pixels = self.pixels if keep_offset else None
        self.min_extent, self.max_extent = 0.0, None
        fg = str(theme.get("fg") or "#d4d4d4")
        heading = str(theme.get("heading") or fg)
        border = str(theme.get("border") or "#333333")
        px = round(settings.font_size * 96 / 72)
        family = font_family_for(settings.font_family)
        controls: list[ft.Control] = []
        self.block_boxes = {}
        self.tts_index = None
        for index, block in enumerate(self.blocks):
            if block.kind == "heading":
                ranges = self._with_redactions(block, marks.get(index) or ())
                controls.append(self.block_boxes.setdefault(index, ft.Container(
                    padding=ft.Padding.only(top=14, bottom=6),
                    content=ft.Text(value="" if ranges else block.text,
                                    spans=self._spans(block.text, (), ranges, "", tappable) if ranges else None,
                                    size=round(px * _HEADING_SCALE.get(block.level or 2, 1.2)),
                                    weight=ft.FontWeight.W_600, color=heading, font_family=family, selectable=False),
                    key=f"reader-fallback-b{index}" if ranges else None,
                )))
            elif block.kind == "rule":
                controls.append(ft.Divider(color=border, height=24))
            elif block.kind == "image":
                data = (images or {}).get(block.src)
                if data:
                    # a double tap opens the full-screen viewer; a single tap waits out the double tap
                    # (Flutter's gesture arena) and then reaches the tap zones like a tap on text
                    controls.append(ft.GestureDetector(
                        content=ft.Container(padding=ft.Padding.symmetric(vertical=8),
                                             content=ft.Image(src=data, fit=ft.BoxFit.CONTAIN)),
                        on_double_tap=lambda e, d=data: call_handler(self.on_image, d),
                        key=f"reader-fallback-image-{len(controls)}",
                    ))
                elif block.alt:
                    controls.append(ft.Text(f"🖼 {block.alt}", color=fg, italic=True, size=px - 2))
            else:
                prefix = "• " if block.kind == "item" else ""
                ranges = self._with_redactions(block, marks.get(index) or ())
                spans = self._spans(block.text, block.spans, ranges, prefix, tappable) \
                    if ranges or block.spans else None
                text = ft.Text(
                    spans=spans,
                    value="" if spans else prefix + block.text,
                    size=px,
                    color=fg,
                    font_family=family,
                    style=ft.TextStyle(height=rm.clamp_line_spacing(settings.line_spacing)),
                    italic=block.kind == "quote",
                    selectable=False,  # taps and the long-press below must reach their detectors
                )
                box = self.block_boxes[index] = ft.Container(content=text, padding=ft.Padding.symmetric(vertical=4))
                controls.append(ft.GestureDetector(
                    content=box,
                    on_long_press_start=lambda e, t=block.text, i=index: self._on_long_press(i, t, e),
                    on_secondary_tap_up=lambda e, t=block.text, i=index: self._on_long_press(i, t, e),
                    key=f"reader-fallback-b{index}" if ranges else None,
                ))
        if not controls:
            controls.append(ft.Text("No readable content found for this chapter.", color=fg))
        self.list_view.controls = controls
        self.margins = float(settings.margins)
        self._apply_padding(push=False)
        self.container.bgcolor = str(theme.get("bg") or "#1e1e1e")
        self._push(self.container)

    async def scroll_to_fraction(self, fraction: float) -> None:
        """The end of the chapter (``fraction`` >= 0.999) or its top (<= 0); other fractions keep
        the list where it is (the native page restores no in-chapter position)."""
        try:
            if fraction >= 0.999:
                await self.list_view.scroll_to(offset=-1)
            elif fraction <= 0.0:
                await self.list_view.scroll_to(offset=0)
        except Exception:
            pass

    def set_highlights(self, highlights: Sequence[Mapping[str, Any]]) -> None:
        """Draw the chapter on screen again with ``highlights`` (it keeps its scroll offset)."""
        drawn = getattr(self, "_drawn", None)
        if drawn is None:
            return
        theme, settings, images, _ = drawn
        self.render(self.blocks, theme=theme, settings=settings, images=images, keep_offset=True,
                    highlights=highlights)

    def redraw(self) -> None:
        """Draw the chapter on screen again (the redacted words changed)."""
        if getattr(self, "_drawn", None) is not None:
            self.set_highlights(self._drawn[3])

    def tts_block_for(self, text: str, after: int = -1) -> Optional[int]:
        """The block whose text starts like ``text`` (the paragraph being read), searched from ``after`` on first."""
        key = squeeze(str(text or ""))[:60]
        if not key:
            return None
        order = list(range(max(0, after + 1), len(self.blocks))) + list(range(0, max(0, after + 1)))
        for index in order:
            if squeeze(self._block_text(self.blocks[index])).startswith(key):
                return index
        return None

    async def set_tts_paragraph(self, text: Optional[str]) -> Optional[int]:
        """Mark the paragraph being read aloud (None clears it) and bring it into view; returns its block index.
        The list is lazy: the paragraph's estimated offset (its share of the chapter's text) is scrolled to when it
        is not near the part on screen."""
        old = self.block_boxes.get(self.tts_index) if self.tts_index is not None else None
        if old is not None:
            old.bgcolor = None
            self._push(old)
        self.tts_index = None
        if not text:
            return None
        index = self.tts_block_for(text)
        box = self.block_boxes.get(index) if index is not None else None
        if box is None:
            return None
        self.tts_index = index
        box.bgcolor = ft.Colors.with_opacity(0.3, "#ffc83c")
        self._push(box)
        try:
            if self.max_extent and self.pixels is not None and index < len(self.block_spans):
                start = self.block_spans[index][0]
                target = (start / float(len(self.canon) or 1)) * self.max_extent
                view = float(self.viewport or self.height)
                if not self.pixels - view * 0.1 <= target <= self.pixels + view * 0.7:
                    await self.list_view.scroll_to(offset=max(0.0, target - self.page_step() / 3), duration=0)
        except Exception as exc:
            log.debug("scrolling to the paragraph read aloud failed: %s", exc)
        return index

    async def scroll_to_highlight(self, hid: str) -> bool:
        """Bring the paragraph highlight ``hid`` starts in into view (False: not on this page, or the list could
        not be moved there).

        The list is lazy: a paragraph that was never on screen is not built, so it has no key to scroll to yet.
        The list first goes to the paragraph's estimated offset (its share of the chapter's text times the list's
        extent, learnt from a scroll event: a nudge makes the list send one when none came yet), which builds the
        paragraphs there, and then scrolls to the key."""
        key = self.highlight_keys.get(str(hid))
        index = self.highlight_blocks.get(str(hid))
        if not key or index is None:
            return False
        try:
            if self.max_extent is None:  # nothing known about the list yet: a nudge makes it report its extent
                await self.list_view.scroll_to(delta=1, duration=0)
                await asyncio.sleep(PAGE_SETTLE)
            if not self.max_extent:  # no extent (a chapter that fits the screen): every paragraph is built
                await self.list_view.scroll_to(scroll_key=key, duration=0)
                return self.max_extent is not None
            start = self.block_spans[index][0] if index < len(self.block_spans) else 0
            share = start / float(len(self.canon) or 1)
            await self.list_view.scroll_to(offset=max(0.0, share * self.max_extent - self.page_step() / 3),
                                           duration=0)
            await asyncio.sleep(PAGE_SETTLE)
            await self.list_view.scroll_to(scroll_key=key, duration=0)
            return True
        except Exception as exc:
            log.debug("scrolling to a highlight failed: %s", exc)
            return False

    def at_edge(self, direction: int) -> Optional[bool]:
        """Whether the list is at its end (``direction`` > 0) / start; None while the metrics are
        unknown (no scroll event since the chapter was drawn)."""
        if self.pixels is None or self.max_extent is None:
            return None
        if direction > 0:
            return self.pixels >= self.max_extent - EDGE_SLACK
        return self.pixels <= self.min_extent + EDGE_SLACK

    async def page_by(self, direction: int) -> str:
        """Scroll a screen (:meth:`page_step`) towards ``direction``: :data:`PAGE_EDGE` when the list is
        already at that end (known metrics), or when it does not move (one at a bound only overscrolls; with nothing
        known about the list, a chapter shorter than the screen sends no scroll event at all, waited
        for ``PAGE_LATE_GRACE`` longer); else :data:`PAGE_SCROLLED` (also when the list is known to
        be able to move but its events are late: a late turn would skip the rest of the chapter)."""
        step = 1 if direction > 0 else -1
        if self.at_edge(step):
            return PAGE_EDGE
        known = self.pixels is not None and self.max_extent is not None  # (and not at this edge)
        # unknown pixels: nothing scrolled since the chapter was drawn, so the list is at the top
        before = self.pixels if self.pixels is not None else self.min_extent
        events, serial = self.scroll_events, self.render_serial
        try:
            await self.list_view.scroll_to(delta=step * self.page_step(), duration=PAGE_SCROLL_MS)
        except Exception as exc:  # not on screen (yet): neither scrolled nor at an edge
            log.debug("fallback scroll failed: %s", exc)
            return PAGE_SCROLLED
        await asyncio.sleep(PAGE_SCROLL_MS / 1000 + PAGE_SETTLE)
        if self.render_serial != serial:
            return PAGE_SCROLLED  # another chapter was drawn meanwhile: never turn past it
        if self.scroll_events == events:
            if known:
                return PAGE_SCROLLED  # the list said it can still move: its events are only late
            await asyncio.sleep(PAGE_LATE_GRACE)
            if self.render_serial != serial:
                return PAGE_SCROLLED
            if self.scroll_events == events:
                return PAGE_EDGE  # a chapter shorter than the screen never sends one
        if self.pixels is not None and abs(self.pixels - before) < EDGE_SLACK:
            return PAGE_EDGE
        return PAGE_SCROLLED

    # ---- gestures ---------------------------------------------------------------------------

    def _on_tap(self, e: Any) -> None:
        x = None
        position = getattr(e, "local_position", None)
        if position is not None:
            x = getattr(position, "x", None)
        if x is None:
            x = getattr(e, "local_x", None)
        width = self.width or 1.0
        if x is None:
            zone = "centre"
        elif x < width / 3:
            zone = "prev"
        elif x > 2 * width / 3:
            zone = "next"
        else:
            zone = "centre"
        call_handler(self.on_tap_zone, zone)

    def _on_scale_start(self, e: Any) -> None:
        self._pinch_base = 1.0

    def _on_scale_update(self, e: Any) -> None:
        if int(getattr(e, "pointer_count", 2) or 0) < 2:
            return
        scale = getattr(e, "scale", None)
        if scale is None:
            scale = getattr(e, "horizontal_scale", 1.0)
        try:
            scale = float(scale)
        except (TypeError, ValueError):
            return
        ratio = scale / max(0.01, self._pinch_base)
        if ratio > 1 + _PINCH_STEP or ratio < 1 - _PINCH_STEP:
            self._pinch_base = scale
            call_handler(self.on_pinch, 1 if ratio > 1 else -1)

    def _on_scroll(self, e: Any) -> None:
        try:
            pixels = float(getattr(e, "pixels", 0.0) or 0.0)
            extent = float(getattr(e, "max_scroll_extent", 0.0) or 0.0)
            low = float(getattr(e, "min_scroll_extent", 0.0) or 0.0)
        except (TypeError, ValueError):
            return
        self.pixels, self.min_extent, self.max_extent = pixels, low, extent
        try:
            viewport = float(getattr(e, "viewport_dimension", 0.0) or 0.0)
        except (TypeError, ValueError):
            viewport = 0.0
        if viewport > 0:
            self.viewport = viewport
        self.scroll_events += 1
        fraction = max(0.0, min(1.0, pixels / extent)) if extent > 0 else 0.0
        call_handler(self.on_scroll, fraction)

    @staticmethod
    def _push(*controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass
