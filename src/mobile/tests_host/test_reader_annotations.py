"""Reader bookmarks and highlights, the compact chapters drawer and the theme row (owner request, v9.15.x).

1. The theme row of the reader settings card shows as many circles as fit (no sideways scrolling).
2. "Native TOC" and "Show special files" are one dense row of small toggle chips in the drawer.
3. The drawer has Lithium-style tabs, Contents · Bookmarks · Highlights; bookmarks reuse ``reader_bookmarks``
   (the list is shared: ``sheets.BookmarkList``), highlights are new (Prefs ``reader_highlights``, anchored by
   text + context in ``annotations``, drawn by the page script and the lightweight reader).
4. The first theme circle (the book's own style) is called "Default", not "Book".

Run from src/mobile (mobile venv):
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_reader_annotations.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from glossarion_mobile.state.prefs import Prefs  # noqa: E402
from glossarion_mobile.ui.reader import annotations as an  # noqa: E402
from glossarion_mobile.ui.reader import bridge  # noqa: E402
from glossarion_mobile.ui.reader import model as rm  # noqa: E402
from test_reader import DESKTOP_THEMES, cores, novel  # noqa: E402,F401  (the Reader's own fixtures)

needs_flet = pytest.mark.skipif(importlib.util.find_spec("flet") is None, reason="flet not installed")

CHAPTER = ("The rain fell on the old city. The sword sang in the dark. Nobody heard it. "
           "Later, the sword sang again, louder, and the whole city woke.")


# ---- 1 + 4: the theme row ------------------------------------------------------------------------------


def _panel(settings=None, **kw):
    from glossarion_mobile.ui.reader.aa_sheet import AaSheet

    changes = []
    sheet = AaSheet(settings or rm.ReaderSettings(), DESKTOP_THEMES, presets=rm.style_preset_choices({}),
                    on_change=lambda c, scope: changes.append((c, scope)), **kw)
    return sheet, changes


@needs_flet
def test_the_theme_row_never_scrolls():
    """The card shows as many theme circles as fit (⋯ opens the Themes page for the rest): no sideways scrolling,
    so no scrollbar workaround."""
    from glossarion_mobile.ui import theme

    sheet, _ = _panel()
    assert sheet.swatch_row.scroll is None and len(sheet.swatch_row.controls) > 1
    assert not hasattr(theme, "hidden_scrollbar")


@needs_flet
def test_the_first_theme_circle_is_called_default_and_old_values_still_map_to_it():
    import flet as ft
    from glossarion_mobile.ui.reader.aa_sheet import DEFAULT_STYLE_LABEL

    sheet, changes = _panel(has_book_style=True, book_colours=("#1f1418", "#f6e7ea"))
    first = sheet.swatch_row.controls[0]
    assert DEFAULT_STYLE_LABEL == "Default" and first.tooltip == "Default" and first.key == "aa-theme-book"
    assert sheet.selected_index() == 0
    assert "Book" not in [c.tooltip for c in sheet.swatch_row.controls]
    first.on_click(None)
    assert changes == [({"style_preset": ""}, "all")]  # the stored value is still '' (backward compatible)
    for stored in ("", "Book", "Default"):  # '' and a stray old label both show Default checked
        sheet.apply_settings(rm.ReaderSettings(style_preset=stored))
        assert sheet.active_preset == "" and sheet.selected_index() == 0


# ---- 2 + 3: the drawer ------------------------------------------------------------------------------------


def _drawer(**kw):
    from glossarion_mobile.ui.reader.toc_drawer import ChaptersDrawer

    return ChaptersDrawer(on_open=lambda row: None, **kw)


@needs_flet
def test_native_toc_and_special_files_are_one_compact_row_of_toggle_chips():
    import flet as ft
    from glossarion_mobile.ui.reader.toc_drawer import ChipToggle, TocRow

    seen = []
    drawer = _drawer(on_native_toc=lambda v: seen.append(("native", v)), on_special_files=lambda v: seen.append(("sp", v)))
    row = drawer.toggle_row
    assert isinstance(drawer.native_switch, ChipToggle) and isinstance(drawer.special_switch, ChipToggle)
    assert drawer.native_switch.control in row.controls and drawer.special_switch.control in row.controls
    for chip in (drawer.native_switch.control, drawer.special_switch.control):
        assert isinstance(chip, ft.Chip) and chip.visual_density == ft.VisualDensity.COMPACT
        assert chip.label.size <= 12 and chip.leading.size <= 16 and not chip.show_checkmark

    def switches(control):
        found = [control] if isinstance(control, ft.Switch) else []
        for name in ("content", "controls"):
            child = getattr(control, name, None)
            for c in (child if isinstance(child, list) else [child] if child is not None else []):
                found += switches(c)
        return found

    assert not switches(drawer.box)  # no full-width switch rows any more
    drawer.set_rows([TocRow(0, "One", 1, "")], 0, native_available=True, native_on=False, show_special=True)
    assert not drawer.native_switch.value and drawer.special_switch.value and not drawer.native_reason.visible
    assert drawer.count.value == "1 chapter"
    drawer.native_switch.control.selected = True
    drawer.native_switch._on_select(types.SimpleNamespace(control=drawer.native_switch.control))
    drawer.special_switch._on_select(types.SimpleNamespace(control=types.SimpleNamespace(selected=False)))
    assert seen == [("native", True), ("sp", False)]
    # the event's data (the new state, as the client sends it) wins over a control that still has the old value
    seen.clear()
    drawer.native_switch._on_select(types.SimpleNamespace(data="false", control=types.SimpleNamespace(selected=True)))
    drawer.special_switch._on_select(types.SimpleNamespace(data=True, control=types.SimpleNamespace(selected=False)))
    assert seen == [("native", False), ("sp", True)]
    assert not drawer.native_switch.value and drawer.special_switch.value
    drawer.native_switch._on_select(None)  # nothing known: a tap flips it
    assert seen[-1] == ("native", True)
    drawer.set_rows([], 0, native_available=False, native_on=True, show_special=False)
    assert drawer.native_switch.disabled and not drawer.native_switch.value and drawer.native_reason.visible


@needs_flet
def test_the_drawer_has_contents_bookmarks_and_highlights_tabs():
    import flet as ft
    from glossarion_mobile.ui.reader.sheets import BookmarkList, HighlightList
    from glossarion_mobile.ui.reader.toc_drawer import DRAWER_TABS

    drawer = _drawer()
    assert DRAWER_TABS == ("contents", "bookmarks", "highlights")
    assert [t.label for t in drawer.tab_bar.tabs] == ["Contents", "Bookmarks", "Highlights"]
    assert isinstance(drawer.tabs, ft.Tabs) and drawer.tabs.length == 3 and drawer.tab == "contents"
    assert drawer.list_view in drawer.tab_bodies["contents"].controls
    assert isinstance(drawer.bookmarks, BookmarkList) and isinstance(drawer.highlights, HighlightList)
    drawer.select_tab("highlights")
    assert drawer.tabs.selected_index == 2 and drawer.tab == "highlights"
    assert drawer.tab_body.content is drawer.tab_bodies["highlights"]
    drawer.tabs.selected_index = 1
    drawer._on_tab(types.SimpleNamespace(control=drawer.tabs))
    assert drawer.tab == "bookmarks" and drawer.tab_body.content is drawer.tab_bodies["bookmarks"]
    drawer._on_tab(types.SimpleNamespace(data="0", control=types.SimpleNamespace(selected_index=1)))
    assert drawer.tab == "contents" and drawer.tab_body.content is drawer.tab_bodies["contents"]

    def find(control, kind):  # no TabBarView: its swipe fought the drawer's swipe-to-close
        found = [control] if isinstance(control, kind) else []
        for name in ("content", "controls"):
            child = getattr(control, name, None)
            for c in (child if isinstance(child, list) else [child] if child is not None else []):
                if isinstance(c, ft.Control):
                    found += find(c, kind)
        return found

    assert not find(drawer.box, ft.TabBarView)
    drawer.set_bookmarks([{"href": "c1.xhtml", "fraction": 0.5, "label": "Ch 1 · 50%", "created": 0}], here=True)
    assert [t.title.value for t in drawer.bookmarks.list_view.controls] == ["Ch 1 · 50%"]
    assert drawer.bookmark_button.content == "Remove bookmark" and not drawer.bookmarks.empty.visible
    drawer.set_colours("#223344", "#ddeeff")
    assert drawer.drawer.bgcolor == "#223344" and drawer.box.bgcolor == "#223344"


# ---- anchoring ---------------------------------------------------------------------------------------------


def test_a_highlight_anchor_is_found_again_after_reflow_and_picks_the_right_copy():
    canon = an.squeeze(CHAPTER)
    second = canon.index("thesword", canon.index("Later"))  # the second "the sword sang"
    anchor = an.make_anchor(canon, second, second + len(an.squeeze("the sword sang")))
    assert anchor["text"] == "theswordsang" and anchor["prefix"].endswith("Later,") and anchor["suffix"].startswith("again")
    assert an.find_anchor(canon, anchor) == (second, second + 12)
    # reflow: other line breaks, paragraph spacing and wrapping give the same squeezed text
    reflowed = CHAPTER.replace(". ", ".\n\n   ").replace(" the ", "\tthe\n")
    assert an.find_anchor(an.squeeze(reflowed), anchor) == (second, second + 12)
    # text inserted before it: the context still finds the second copy, not the first
    longer = an.squeeze("Prologue. A long night began. " + CHAPTER)
    start, end = an.find_anchor(longer, anchor)
    assert longer[start - 6:start] == "Later," and longer[start:end] == "theswordsang"
    # without context the old offset breaks the tie
    bare = dict(anchor, prefix="", suffix="")
    assert an.find_anchor(canon, bare) == (second, second + 12)
    assert an.find_anchor(canon, dict(anchor, text="dragon")) is None
    assert an.find_anchor("", anchor) is None


def test_split_spans_marks_only_the_highlighted_characters_and_keeps_styles():
    spans = [("The sword ", ("bold",)), ("sang in the dark.", ())]
    start = an.squeeze("The sword ").index("sword")
    pieces = an.split_spans(spans, [(start, start + len("swordsang"), "green", "h1")])
    assert "".join(p[0] for p in pieces) == "The sword sang in the dark."
    marked = [(t, s, c) for t, s, c, i in pieces if i == "h1"]
    assert "".join(t for t, _, _ in marked) == "sword sang"  # the space inside the highlight is marked too
    assert {c for _, _, c in marked} == {"green"} and marked[0][1] == ("bold",) and marked[-1][1] == ()
    assert pieces[0][0] == "The " and pieces[0][3] is None


def test_bookmark_at_matches_the_page_on_screen():
    marks = [{"href": "a.xhtml", "fraction": 0.5}, {"href": "b.xhtml", "fraction": 0.0}]
    assert an.bookmark_at(marks, "a.xhtml", 0.55, pages=10) == 0  # within half a page
    assert an.bookmark_at(marks, "a.xhtml", 0.7, pages=10) is None
    assert an.bookmark_at(marks, "b.xhtml", 0.01) == 1 and an.bookmark_at(marks, "c.xhtml", 0.0) is None


def test_the_page_script_finds_anchors_like_python():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    canon = an.squeeze(CHAPTER)
    cases = []
    for word in ("thesword", "city", "sang"):
        at = canon.rfind(word)
        cases.append(an.make_anchor(canon, at, at + len(word)))
    texts = [canon, an.squeeze("Prologue. " + CHAPTER), canon[: len(canon) // 2]]
    configs = [{"t": a["text"], "p": a["prefix"], "s": a["suffix"], "o": a["offset"], "n": a["length"]} for a in cases]
    script = (bridge.ANCHOR_JS + "\nvar T=" + json.dumps(texts) + ",A=" + json.dumps(configs) +
              ";var out=[];T.forEach(function(t){A.forEach(function(a){out.push(window.GLANCHOR.find(t,a));});});"
              "console.log(JSON.stringify(out));")
    result = subprocess.run([node, "-e", "var window={};" + script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    expected = []
    for text in texts:
        for anchor in cases:
            found = an.find_anchor(text, anchor)
            expected.append(list(found) if found else None)
    assert json.loads(result.stdout) == expected


def test_highlights_go_to_the_page_config_and_their_style_survives_a_theme_change():
    stored = [{"id": "h1", "href": "c1.xhtml", "text": "the sword sang", "prefix": "Later,", "suffix": "again",
               "offset": 70, "length": 120, "colour": "pink", "note": "x"},
              {"id": "h2", "href": "c2.xhtml", "text": "other", "colour": "blue"}]
    page = an.page_highlights(stored, "c1.xhtml")
    assert page == [{"id": "h1", "t": "theswordsang", "p": "Later,", "s": "again", "o": 70, "n": 120, "z": 12,
                     "c": "pink", "note": True}]
    assert [h["o"] for h in an.page_highlights(stored, None, with_offset=False)] == [-1, -1]  # Scroll all
    cfg = bridge.bridge_config(doc="d1", layout=rm.LAYOUT_SINGLE, highlights=page, reveal_highlight="h1")
    assert cfg["hl"] == page and cfg["hlGo"] == "h1"
    assert "hl" not in bridge.bridge_config(doc="d1", layout=rm.LAYOUT_SINGLE)
    for theme in DESKTOP_THEMES[:3]:  # every live style (applyStyle on a theme change) keeps the mark colours
        css = rm.override_css(theme, rm.ReaderSettings())
        assert 'mark.glrdr-hl[data-c="pink"]' in css and "mark.glrdr-hl[data-note]" in css
    js = bridge.READER_EXTRAS_JS
    for name in ("G.hlApply", "G.hlSelect", "G.hlSet", "G.hlRemove", "G.hlReveal", "'hltap'"):
        assert name in js, name
    event = bridge.normalize_event({"type": "hl", "id": "h9", "ok": True, "text": "sang", "pre": "sword",
                                    "suf": "in", "off": 12, "len": 99, "c": "green", "doc": "d1"})
    assert event.type == "hl" and event.ok and event.text == "sang" and event.raw["c"] == "green"
    assert bridge.normalize_event({"type": "hltap", "id": "h9"}).type == "hltap"


# ---- storage ------------------------------------------------------------------------------------------------


def test_highlights_are_stored_edited_and_deleted_per_book(tmp_path):
    prefs = Prefs(tmp_path / "mobile_state.json", debounce=0.01)
    prefs.load()
    entry = {"id": "h1", "href": "c1.xhtml", "chapter": 1, "text": "sang", "prefix": "sword", "suffix": "in",
             "offset": 12, "length": 99, "fraction": 0.1, "colour": "yellow", "junk": "dropped"}
    stored = prefs.add_highlight("book-a", entry)
    assert stored["id"] == "h1" and "junk" not in stored and stored["note"] == "" and stored["created"]
    prefs.add_highlight("book-a", dict(entry, id="h2", text="rain"))
    prefs.add_highlight("book-b", dict(entry, id="h3"))
    assert [h["id"] for h in prefs.highlights("book-a")] == ["h1", "h2"]
    assert prefs.update_highlight("book-a", "h1", colour="pink", note="  remember  ")["colour"] == "pink"
    assert prefs.highlights("book-a")[0]["note"] == "  remember  "
    assert prefs.update_highlight("book-a", "missing", note="x") is None
    assert prefs.remove_highlight("book-a", "h2") and not prefs.remove_highlight("book-a", "h2")
    prefs.flush() if hasattr(prefs, "flush") else None
    again = Prefs(tmp_path / "mobile_state.json")
    again.load()
    assert [(h["id"], h["colour"]) for h in again.highlights("book-a")] == [("h1", "pink")]
    assert [h["id"] for h in again.highlights("book-b")] == ["h3"]
    assert again.remove_highlight("book-b", "h3") and again.highlights("book-b") == []


def test_bookmarks_and_highlights_stay_out_of_cloud_sync_alike():
    """Bookmarks are not part of cloud sync (it syncs book files): highlights follow them, so neither is."""
    root = APP_DIR / "glossarion_mobile"
    for module in ("services/cloud_sync.py", "services/drive_sync.py", "state/cloud_records.py"):
        text = (root / module).read_text(encoding="utf-8")
        assert "reader_bookmarks" not in text and "reader_highlights" not in text, module


# ---- the Reader screen ----------------------------------------------------------------------------------------


@needs_flet
def test_the_reader_bookmarks_the_page_from_the_drawer_and_shows_the_state(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        screen._refresh_toc()
        assert not screen.chrome.bookmarked and screen.toc.bookmark_button.content == "Bookmark this page"
        screen.toc.bookmark_button.on_click(None)  # the tab's button bookmarks the page on screen
        marks = screen.deps.prefs.bookmarks("ab12cd34ef56")
        assert len(marks) == 1 and screen.chrome.bookmarked and screen.bookmark_here() == 0
        assert screen.toc.bookmark_button.content == "Remove bookmark"
        assert screen.toc.bookmarks.items == marks  # the tab lists Prefs reader_bookmarks (the shared list)
        assert screen.chrome.bookmark_item.content == "Remove bookmark"  # ⋮ says so too
        screen.toc.select_tab("contents")
        assert screen.open_bookmarks()  # the drawer's Bookmarks tab (no separate bookmarks sheet any more)
        await asyncio.sleep(0.01)
        assert screen.toc.tab == "bookmarks"
        screen.toggle_bookmark()  # again: removes it
        assert screen.deps.prefs.bookmarks("ab12cd34ef56") == [] and not screen.chrome.bookmarked
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_lightweight_reader_highlights_a_paragraph_lists_it_and_jumps_to_it(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        assert screen.renderer == "native"
        page = screen.fallback
        index = next(i for i, b in enumerate(page.blocks) if b.kind not in ("image", "rule", "heading") and b.text)
        chapter, text = screen.index, page.blocks[index].text
        page._on_long_press(index, page.blocks[index].text)  # long-press: the paragraph is the selection
        shown = []
        screen.page.show_dialog = shown.append
        hid = screen.highlight_selection("green", note=True)
        stored = screen.deps.prefs.highlights("ab12cd34ef56")
        assert hid and [h["id"] for h in stored] == [hid] and stored[0]["colour"] == "green"
        assert stored[0]["href"] == screen.session.filenames[chapter] and stored[0]["text"] == text
        assert shown, "Note opens the highlight's sheet"
        # drawn as a span background, tappable
        control = next(c for c in page.list_view.controls if getattr(c, "key", None) == f"reader-fallback-b{index}")
        spans = control.content.content.spans
        marked = [s for s in spans if s.style is not None and s.style.bgcolor]
        assert marked and an.squeeze("".join(s.text for s in marked)) == an.squeeze(text)
        tapped = []
        screen.edit_highlight = lambda h, **kw: tapped.append(h)
        marked[0].on_click(None)
        assert tapped == [hid]
        # the Highlights tab lists it with its chapter; tap jumps there and pages to the mark
        row = screen.toc.highlights.list_view.controls[0]
        assert row.key == f"highlight-{hid}" and screen.session.chapter_title(chapter) in row.subtitle.controls[-1].value
        calls = []

        async def go(index, **kwargs):
            calls.append((index, kwargs))

        screen.go_chapter = go
        row.on_click(None)
        await asyncio.sleep(0.2)
        assert calls and calls[0][0] == chapter and calls[0][1]["highlight"] == hid
        # edit + delete
        assert screen.update_highlight(hid, "blue", "a note")["note"] == "a note"
        assert screen.toc.highlights.items[0]["colour"] == "blue"
        assert screen.remove_highlight(hid) and screen.toc.highlights.items == []
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_page_views_highlight_round_trip(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        scripts = []

        async def js(script):
            scripts.append(script)
            return True

        screen._js = js
        screen.renderer = "webview"
        screen.layout = rm.LAYOUT_SINGLE
        screen.deduper.set_document("d1", 1)
        screen.handle_payload({"type": "selection", "seq": 1, "text": "sword sang", "doc": "d1"})
        assert screen.selection.visible and [d.key for d in screen.selection.dots][0] == "sel-hl-yellow"
        screen.selection.dots[3].on_click(None)  # pink
        await asyncio.sleep(0)
        assert not screen.selection.visible and scripts and "hlSelect" in scripts[-1] and '"pink"' in scripts[-1]
        hid = next(iter(screen._pending_highlights))
        screen.handle_payload({"type": "hl", "seq": 2, "doc": "d1", "id": hid, "ok": True, "text": "sword sang",
                               "pre": "Thesword", "suf": ".rain", "off": 9, "len": 30, "fraction": 0.3, "c": "pink"})
        stored = screen.deps.prefs.highlights("ab12cd34ef56")
        assert [(h["id"], h["colour"], h["offset"], h["chapter"]) for h in stored] == [(hid, "pink", 9, 1)]
        assert screen.handle_payload({"type": "hl", "seq": 3, "doc": "d1", "id": "unknown", "ok": True,
                                      "text": "x"}) is not None
        assert len(screen.deps.prefs.highlights("ab12cd34ef56")) == 1  # only what the Reader asked for
        shown = []
        screen.page.show_dialog = shown.append
        screen.handle_payload({"type": "hltap", "seq": 4, "doc": "d1", "id": hid})  # a tap on the mark
        assert shown and shown[0].content is not None
        sheet = screen.edit_highlight(hid)
        sheet.pick("orange")
        sheet.note.value = "check this"
        sheet._save()
        await asyncio.sleep(0)
        assert screen.deps.prefs.highlights("ab12cd34ef56")[0]["note"] == "check this"
        assert "hlSet" in scripts[-1] and '"orange"' in scripts[-1]
        screen.edit_highlight(hid)._delete()
        await asyncio.sleep(0)
        assert "hlRemove" in scripts[-1] and screen.deps.prefs.highlights("ab12cd34ef56") == []
        screen.dispose()

    asyncio.run(scenario())


def test_the_built_page_carries_the_chapters_highlights(novel):
    from test_reader_interactive_content import _chat_book, _session
    from glossarion_mobile.ui.reader.document import DocumentBuilder

    session = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    builder = DocumentBuilder(session, lambda key, source=None: "/t/img/x")
    href = session.filenames[0]
    stored = [{"id": "h1", "href": href, "text": "sang", "colour": "green", "offset": 3, "length": 40}]
    pages = []  # the Reader picks the chapter's highlights (ReaderScreen.chapter_highlights); the page draws them
    for theme in (DESKTOP_THEMES[0], DESKTOP_THEMES[2]):  # a theme change builds the page again: the marks stay
        built = builder.build(0, settings=rm.ReaderSettings(), layout=rm.LAYOUT_SCROLL, theme=theme, doc_id="d1",
                              event_url="/t/__ev", hint={"fraction": 0.0}, highlights=stored, reveal_highlight="h1")
        cfg = json.loads(built.html.split("window.__GLRDR_CFG=")[1].split(";</script>")[0])
        pages.append(cfg)
        assert [h["id"] for h in cfg["hl"]] == ["h1"] and cfg["hlGo"] == "h1"
        assert 'mark.glrdr-hl[data-c="green"]' in built.html
    assert pages[0]["hl"] == pages[1]["hl"]


# ---- review fixes: anchors on both sides, the page script in a browser, the lightweight jump ---------------------


def _node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    return node


def test_python_and_the_page_script_agree_on_whitespace_and_long_highlights():
    """One whitespace class (``annotations.WS_CLASS``) on both sides: U+FEFF (JS ``\\s`` only), U+001C-U+001F and
    U+0085 (Python ``\\s`` only) squeeze away alike, so an anchor made in the page is found in the lightweight reader.
    A highlight longer than the searched head keeps its whole length (``z``) after a reload."""
    node = _node()
    odd = "The\ufeffsword\x1csang\x85in the\u3000dark,\u200aand\u2028the \U0001F600 city woke."
    long_text = " ".join(f"word{i}" for i in range(1500))  # ~10000 squeezed characters
    texts = [odd, long_text]
    assert an.squeeze(odd) == "Theswordsangin thedark,andthe\U0001F600citywoke.".replace(" ", "")
    canon_long = an.squeeze(long_text)
    start = canon_long.index("word100")
    end = canon_long.index("word1400") + len("word1400")
    entry = dict(an.make_anchor(canon_long, start, end), id="h1", colour="blue")
    assert len(an.squeeze(entry["text"])) > an.MAX_ANCHOR_CHARS
    assert an.find_anchor(canon_long, entry) == (start, end)  # the whole range, not the 2000-character head
    page = an.page_highlights([entry], None)[0]
    assert len(page["t"]) == an.MAX_ANCHOR_CHARS and page["z"] == end - start
    canon_odd = an.squeeze(odd)
    at = canon_odd.index("\U0001F600")
    emoji = dict(an.make_anchor(canon_odd, at, at + 5), id="h2")  # the emoji and "city"
    emoji_page = an.page_highlights([emoji], None)[0]
    assert emoji_page["z"] == 6  # UTF-16 units: the emoji counts 2 in the page
    script = (bridge.ANCHOR_JS + "\nvar T=" + json.dumps(texts) + ",H=" + json.dumps([page, emoji_page]) + ";"
              "var out={sq:T.map(window.GLANCHOR.squeeze)};var c=out.sq[1];var r=window.GLANCHOR.find(c,H[0]);"
              "out.long=[r[0],r[1]];var e=window.GLANCHOR.find(out.sq[0],H[1]);out.emoji=out.sq[0].slice(e[0],e[1]);"
              "console.log(JSON.stringify(out));")
    result = subprocess.run([node, "-e", "var window={};" + script], capture_output=True, text=True, timeout=60,
                            encoding="utf-8")
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["sq"] == [an.squeeze(t) for t in texts]
    assert out["long"] == [start, end]
    assert out["emoji"] == "\U0001F600city"


def _browser():
    candidates = [os.environ.get("CHROME_PATH"), shutil.which("google-chrome"), shutil.which("google-chrome-stable"),
                  shutil.which("chromium"), shutil.which("chromium-browser"),
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


_PAGE_BODY = """
<div id="columns">
<h2 data-glrdr-ch="0">One</h2>
<p id="p1">The <span id="up" style="text-transform:uppercase">rain</span> fell on the old city.</p>
<p id="p2">The sword <b>sang</b> in the dark. Later the sword sang again.</p>
<div style="height:3000px"></div>
<h2 data-glrdr-ch="1">Two</h2>
<p id="p3">Morning came over the hills.</p>
<p id="p4">Evening fell softly on the town.</p>
<div style="height:3000px"></div>
</div>
"""

#: the shared shell's GLRDR, reduced to what the extras call (posts are recorded)
_FAKE_SHELL = r"""
window.onerror = function (msg, src, line, col) {
  document.getElementById('out').textContent = JSON.stringify({error: msg + ' @' + line + ':' + col});
};
window.GLRDR = {posts: [], post: function (o) { this.posts.push(JSON.parse(JSON.stringify(o))); },
  goTo: function (p) { this.went = p; }, goToFraction: function () {}, setTransport: function () {},
  prev: function () { this.posts.push({type: 'turn', dir: -1}); }, next: function () { this.posts.push({type: 'turn', dir: 1}); },
  count: function () { return 1; }, page: function () { return 0; }, measure: function () { return 1; }};
"""

_SCENARIO = r"""
var G = window.GLRDR, out = {}, cols = document.getElementById('columns');
function sel(node, a, b) {
  var r = document.createRange(); r.setStart(node, a); r.setEnd(node, b);
  var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
}
function last(type) {
  for (var i = G.posts.length - 1; i >= 0; i--) { if (G.posts[i].type === type) { return G.posts[i]; } }
  return null;
}
function texts(q) { return [].map.call(document.querySelectorAll(q), function (m) { return m.textContent; }); }
// 1. text-transform: the anchor is the page's own text, not the rendered capitals
sel(document.getElementById('up').firstChild, 0, 4);
G.hlSelect('h1', 'pink');
out.tt = last('hl');
out.canon = window.GLANCHOR.squeeze(cols.textContent);
// 2. search where a highlight mark splits the text nodes; occurrences counted over the joined text
G.hlApply([{id: 'h2', t: 'swordsa', p: '', s: '', o: -1, n: 0, z: 7, c: 'green'}]);
G.find('sword sang', 0); out.find1 = last('found'); out.hits1 = texts('mark.glrdr-hit');
G.find('sword sang', 1); out.find2 = last('found'); out.hits2 = texts('mark.glrdr-hit');
G.find('sword sang', 2); out.find3 = last('found');
// 3. many highlights in one pass; an overlap is cut where the later one starts
out.drawn = G.hlApply([{id: 'a', t: 'Thesword', c: 'blue', o: -1, z: 8}, {id: 'b', t: 'swordsang', c: 'pink', o: -1, z: 9},
                       {id: 'c', t: 'Morningcame', c: 'yellow', o: -1, z: 11}, {id: 'd', t: 'nothere', o: -1, z: 7}]);
out.marks = [].map.call(document.querySelectorAll('mark.glrdr-hl'), function (m) {
  return [m.getAttribute('data-hl'), m.textContent];
});
// 4. paging to a highlight that is not on the page says so
G.hlReveal('zzz'); out.miss = last('hlmiss');
// 5. taps on a mark with tap zones on: a side third turns the page (the shell's tap), the middle opens it
var m = document.querySelector('mark.glrdr-hl[data-hl="c"]'), w = window.innerWidth;
G.posts.length = 0;
m.dispatchEvent(new MouseEvent('click', {bubbles: true, clientX: 5, clientY: 5}));
out.edge = G.posts.slice();
m.dispatchEvent(new MouseEvent('click', {bubbles: true, clientX: w / 2, clientY: 5}));
out.middle = G.posts.slice();
// 6. Scroll all: the chapter the selection is in, not the one at the top of the screen
G.hlApply([]);
window.__GLRDR_CFG.all = true;
var two = document.querySelector('[data-glrdr-ch="1"]');
window.scrollTo(0, two.getBoundingClientRect().top + window.scrollY - 200);
sel(document.getElementById('p3').firstChild, 0, 7);
G.hlSelect('h6', 'blue');
out.all = last('hl');
window.__GLRDR_CFG.all = false;
// 7. a selection too long to keep is refused, not cut
var big = document.createElement('p');
big.textContent = new Array(10500).join('ab ');
cols.appendChild(big);
sel(big.firstChild, 0, big.firstChild.length);
G.hlSelect('h7', 'blue');
out.long = last('hl');
cols.removeChild(big);
// 8. a dismissed selection: a chip tap right after still marks it, a later hlSelect never marks the old range
sel(document.getElementById('p1').lastChild, 1, 5);
setTimeout(function () {
  window.getSelection().removeAllRanges();
  setTimeout(function () {
    G.hlSelect('h8', 'yellow'); out.soon = last('hl');
    sel(document.getElementById('p4').firstChild, 8, 12);
    setTimeout(function () {
      window.getSelection().removeAllRanges();
      setTimeout(function () {
        G.hlSelect('h9', 'yellow'); out.late = last('hl');
        document.getElementById('out').textContent = JSON.stringify(out);
      }, 3000);
    }, 800);
  }, 600);
}, 800);
"""


def test_the_page_script_highlights_in_a_real_browser(tmp_path):
    """The page side of highlights in headless Chrome (skipped without one): the real ``READER_EXTRAS_JS`` on a page
    with markup, a fake shell recording what it posts."""
    import html as html_lib

    chrome = _browser()
    if chrome is None or os.environ.get("GLOSSARION_TEST_NO_BROWSER") == "1":
        pytest.skip("no Chrome / Chromium / Edge for the page script")
    cfg = {"doc": "d1", "zones": True}
    doc = ("<!doctype html><html><head><meta charset='utf-8'></head><body>" + _PAGE_BODY + "<pre id='out'></pre>"
           + "<script>" + _FAKE_SHELL + "</script><script>window.__GLRDR_CFG=" + json.dumps(cfg) + ";</script>"
           + "<script>" + bridge.READER_EXTRAS_JS + "</script><script>" + _SCENARIO + "</script></body></html>")
    page = tmp_path / "page.html"
    page.write_text(doc, encoding="utf-8")
    result = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-sandbox",
                             f"--user-data-dir={tmp_path / 'profile'}", "--virtual-time-budget=20000",
                             "--window-size=800,600", "--dump-dom", page.as_uri()],
                            capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace")
    if '<pre id="out">' not in result.stdout:
        pytest.skip(f"the browser did not run the page: {result.stderr[-300:]}")
    out = json.loads(html_lib.unescape(result.stdout.split('<pre id="out">', 1)[1].split("</pre>", 1)[0]))
    assert "error" not in out, out
    # 1: the stored text is the page's own ("rain"), so Python finds it again in the same text
    tt = out["tt"]
    assert tt["ok"] and tt["text"] == "rain"
    found = an.find_anchor(out["canon"], {"text": tt["text"], "prefix": tt["pre"], "suffix": tt["suf"],
                                          "offset": tt["off"], "length": tt["len"]})
    assert found is not None and out["canon"][found[0]:found[1]] == "rain"
    # 2: both "sword sang"s are found although a mark splits the first one; there is no third
    assert out["find1"]["ok"] and "".join(out["hits1"]) == "sword sang"
    assert out["find2"]["ok"] and "".join(out["hits2"]) == "sword sang"
    assert out["find3"] == {"type": "found", "ok": False, "matches": 2, "doc": "d1"}
    # 3: three of four drawn; "Thesword" stops where "swordsang" starts
    assert out["drawn"] == 3
    assert out["marks"] == [["a", "The"], ["b", "sword "], ["b", "sang"], ["c", "Morning came"]]
    # 4 + 5
    assert out["miss"] == {"type": "hlmiss", "id": "zzz", "doc": "d1"}
    assert not [p for p in out["edge"] if p["type"] == "hltap"]
    assert [p["type"] for p in out["middle"]] == ["hltap"] and out["middle"][0]["id"] == "c"
    # 6: Scroll all stores the selection's chapter (1), although chapter 0 is at the top of the screen
    assert out["all"]["ok"] and out["all"]["ch"] == 1 and out["all"]["text"] == "Morning"
    assert 0 <= out["all"]["chf"] < 0.1
    # 7 + 8
    assert out["long"]["ok"] is False and out["long"]["reason"] == "long"
    assert out["soon"]["ok"] and out["soon"]["text"] == "fell"
    assert out["late"]["ok"] is False


def test_the_whole_lines_of_a_selection_in_a_real_browser(tmp_path):
    """``auto_redaction.LINES_JS`` (the desktop and Flet readers): the line at a point, and the lines of a selection."""
    import html as html_lib

    from auto_redaction import LINES_JS

    chrome = _browser()
    if chrome is None or os.environ.get("GLOSSARION_TEST_NO_BROWSER") == "1":
        pytest.skip("no Chrome / Chromium / Edge for the page script")
    body = ("<div id='columns'><h2 id='h'>제1장</h2><p id='a'>나는 <b>문을</b> 열었다.</p>\n"
            "<p id='r'><ruby id='k'>漢字<rt id='rt'>かんじ</rt></ruby>を読む</p>"
            "<p>첫째<br><span id='s'>둘째 줄</span><br>셋째</p><div>바깥 <p id='in'>안쪽</p> 뒤</div></div>")
    script = """
      var out = {}, $ = function (id) { return document.getElementById(id); };
      function at(el) { var b = el.getBoundingClientRect(); return glLinesAt(b.left + 4, b.top + b.height / 2); }
      ['h', 'a', 'r', 'rt', 's', 'in'].forEach(function (id) { out[id] = at($(id)); });
      out.empty = glLinesAt(5, 590);
      var r = document.createRange(); r.setStart($('a').firstChild, 1); r.setEnd($('s').firstChild, 1);
      out.range = glLines(r);
      var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
      out.selected = at($('r')); out.outside = at($('in'));
      $('out').textContent = JSON.stringify(out);"""
    page = tmp_path / "page.html"
    page.write_text("<!doctype html><html><head><meta charset='utf-8'></head><body>" + body + "<pre id='out'></pre><script>"
                    + LINES_JS + "</script><script>" + script + "</script></body></html>", encoding="utf-8")
    result = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-sandbox",
                             f"--user-data-dir={tmp_path / 'profile'}", "--virtual-time-budget=5000",
                             "--window-size=800,600", "--dump-dom", page.as_uri()],
                            capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace")
    if '<pre id="out">' not in result.stdout:
        pytest.skip(f"the browser did not run the page: {result.stderr[-300:]}")
    out = json.loads(html_lib.unescape(result.stdout.split('<pre id="out">', 1)[1].split("</pre>", 1)[0]))
    assert out["h"] == ["제1장"] and out["a"] == ["나는 문을 열었다."] and out["s"] == ["둘째 줄"] and out["in"] == ["안쪽"]
    assert out["r"] == out["rt"] == ["漢字を読む"] and out["empty"] == []
    assert out["range"] == out["selected"] == ["나는 문을 열었다.", "漢字を読む", "첫째", "둘째 줄"]
    assert out["outside"] == ["안쪽"]


def test_add_to_auto_redaction_takes_the_whole_line():
    from glossarion_mobile.ui.reader.chrome import SelectionChipRow
    from glossarion_mobile.ui.reader.reader_view import ReaderScreen

    stored, notes, marked = {}, [], []
    reader = types.SimpleNamespace(
        deps=types.SimpleNamespace(config=types.SimpleNamespace(set=stored.__setitem__)), _config_get=stored.get,
        selection=types.SimpleNamespace(hide=lambda: None), notify=notes.append, _selection_lines=["나는 문을 열었다."],
        _mark_redacted=lambda redraw=False: marked.append(redraw))
    ReaderScreen._add_to_redaction(reader, "문을")
    assert stored == {"auto_redaction_words": ["나는 문을 열었다."]} and notes[-1].startswith("Added to auto redaction")
    assert marked == [True]  # the page on screen shows it at once
    ReaderScreen._add_to_redaction(reader, "문을")
    assert notes[-1].startswith("Already in the redaction list")

    chips = SelectionChipRow(on_copy=print, on_translate=print, on_define=print, on_glossary=print, on_chat=print,
                             on_redact=notes.append, on_redact_list=lambda text: notes.append("list"))
    chips.show("x", original_mode=False, target_language="English", rect=None, height=800)
    at = chips.actions.index(chips.redact_item)
    assert chips.actions[at + 1] is chips.redact_list_item and chips.redact_list_item.text == "Open auto redaction menu"
    chips.expand()
    next(c for c in chips.container.content.controls if c.key == "sel-redact-list").on_click(None)
    assert notes[-1] == "list"
    for original in (False, True):  # in the translated view too
        chips.show("x", original_mode=original, target_language="English", rect=None, height=800)
        assert not chips.redact_item.disabled and chips.redact_item.text == "Add to auto redaction"


@needs_flet
def test_the_lightweight_reader_marks_redacted_words():
    from glossarion_mobile.ui.reader import model as rm
    from glossarion_mobile.ui.reader.blocks import Block
    from glossarion_mobile.ui.reader.fallback_view import FallbackPage

    page = FallbackPage(on_tap_zone=print, on_pinch=print, on_pinch_end=print, on_paragraph=print, on_scroll=print)
    settings = rm.ReaderSettings()
    block = Block(kind="para", text="Then Ann Lee met Annual.")
    page.redacted_words = ["Ann Lee", "Ann"]
    page.render([block], theme={"bg": "#faf9f6"}, settings=settings)

    def marked():
        spans = page.block_boxes[0].content.spans or []
        return [s.text for s in spans if s.style is not None and s.style.bgcolor == "#050609"]

    assert marked() == ["Ann Lee"]
    assert "".join(s.text for s in page.block_boxes[0].content.spans) == block.text
    page.redacted_words = []
    page.redraw()
    assert marked() == [] and page.block_boxes[0].content.value == block.text


def test_redacted_words_are_marked_in_a_real_browser(tmp_path):
    """``auto_redaction.MARKS_JS`` finds what the Python rules find, over inline tags and furigana, and leaves the page
    as it is."""
    import html as html_lib

    from auto_redaction import MARKS_JS

    chrome = _browser()
    if chrome is None or os.environ.get("GLOSSARION_TEST_NO_BROWSER") == "1":
        pytest.skip("no Chrome / Chromium / Edge for the page script")
    body = ("<div id='columns'><p>Then ann  <b>Lee</b> met Annual Ann.</p><p>이서<i>연</i>은 A+B (x)</p>"
            "<p><ruby>漢字<rt>かんじ</rt></ruby>を読む</p><p>Ann<br>Lee</p></div>")
    script = """
      var before = document.getElementById('columns').innerHTML, out = {};
      out.count = glMarkRedacted(["Ann", "Ann Lee", "이서연", "A+B (x)", "漢字を読む"]);
      out.found = []; CSS.highlights.get('gl-redacted').forEach(function (r) { out.found.push(r.toString()); });
      var css = document.getElementById('gl-redacted-style');
      out.white = css.textContent; document.body.style.backgroundColor = '#1e1e1e'; glMarkRedacted(["Ann"]);
      out.dark = css.textContent;
      out.same = before === document.getElementById('columns').innerHTML;
      out.off = [glMarkRedacted([]), CSS.highlights.has('gl-redacted')];
      document.getElementById('out').textContent = JSON.stringify(out);"""
    page = tmp_path / "page.html"
    page.write_text("<!doctype html><html><head><meta charset='utf-8'></head><body>" + body + "<pre id='out'></pre><script>"
                    + MARKS_JS + "</script><script>" + script + "</script></body></html>", encoding="utf-8")
    result = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-sandbox",
                             f"--user-data-dir={tmp_path / 'profile'}", "--virtual-time-budget=5000",
                             "--window-size=800,600", "--dump-dom", page.as_uri()],
                            capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace")
    if '<pre id="out">' not in result.stdout:
        pytest.skip(f"the browser did not run the page: {result.stderr[-300:]}")
    out = json.loads(html_lib.unescape(result.stdout.split('<pre id="out">', 1)[1].split("</pre>", 1)[0]))
    assert out["found"] == ["ann  Lee", "Ann", "이서연", "A+B (x)", "漢字かんじを読む", "Ann"] and out["count"] == 6
    assert "background-color:rgb(0,0,0);color:rgb(255,255,255)" in out["white"]
    assert "background-color:rgb(225,225,225);color:rgb(30,30,30)" in out["dark"]
    assert out["same"] and out["off"] == [0, False]


def test_a_right_click_on_the_page_selects_its_line_in_a_real_browser(tmp_path):
    """The desktop page view: the mouse's right button selects the line under it, which opens the selection menu."""
    import html as html_lib

    from auto_redaction import LINES_JS

    chrome = _browser()
    if chrome is None or os.environ.get("GLOSSARION_TEST_NO_BROWSER") == "1":
        pytest.skip("no Chrome / Chromium / Edge for the page script")
    script = """
      var b = document.getElementById('b').getBoundingClientRect();
      var e = new MouseEvent('contextmenu', {bubbles: true, cancelable: true, button: 2, clientX: b.left + 4,
                                             clientY: b.top + b.height / 2});
      document.getElementById('b').dispatchEvent(e);
      setTimeout(function () {
        document.getElementById('out').textContent = JSON.stringify({prevented: e.defaultPrevented, posts: posts,
          text: String(window.getSelection()).trim()});
      }, 900);"""
    page = tmp_path / "page.html"
    page.write_text("<!doctype html><html><head><meta charset='utf-8'></head><body><div id='columns'><p>앞 줄</p>"
                    "<p>나는 <b id='b'>문을</b> 열었다.</p><p>뒤 줄</p></div><pre id='out'></pre>"
                    "<script>var posts = []; window.GLRDR = {post: function (o) { posts.push(o); }};"
                    'window.__GLRDR_CFG = {"doc": "d1"};</script><script>' + LINES_JS + bridge.READER_EXTRAS_JS
                    + "</script><script>" + script + "</script></body></html>", encoding="utf-8")
    result = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-sandbox",
                             f"--user-data-dir={tmp_path / 'profile'}", "--virtual-time-budget=5000",
                             "--window-size=800,600", "--dump-dom", page.as_uri()],
                            capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace")
    if '<pre id="out">' not in result.stdout:
        pytest.skip(f"the browser did not run the page: {result.stderr[-300:]}")
    out = json.loads(html_lib.unescape(result.stdout.split('<pre id="out">', 1)[1].split("</pre>", 1)[0]))
    assert out["prevented"] and out["text"] == "나는 문을 열었다."
    kinds = {p["type"]: p for p in out["posts"]}
    assert kinds["selrect"]["lines"] == ["나는 문을 열었다."]


@needs_flet
def test_the_selection_menu_fits_a_phone_and_a_desktop_window():
    """A pill at the selection on both; what does not fit is behind ⋮, and nothing leaves the window."""
    from glossarion_mobile.ui.reader.chrome import SEL_ROW_HEIGHT, SelectionChipRow

    chosen = []
    menu = SelectionChipRow(on_copy=chosen.append, on_translate=print, on_define=print, on_glossary=print, on_chat=print,
                            on_redact=print, on_highlight=print, on_note=print)
    seen = {}
    for name, width, height in (("phone", 360, 780), ("desktop", 1280, 800)):
        for x in (0.02, 0.5, 0.98):
            for y in (0.12, 0.5, 0.97):
                rect = (x, y, 0.0, 0.03)
                menu.show("line", original_mode=True, target_language="English", rect=rect, height=height, width=width,
                          above=True)
                assert menu.container.left >= 8 and menu.container.top >= 8
                assert menu.container.top + SEL_ROW_HEIGHT <= height
                assert [*menu.pill, *menu.more] == menu.actions and menu.pill[0] is menu.copy_item
                menu.expand()
                assert menu.container.left + menu.container.width <= width
                assert menu.container.top + menu.container.height <= height
        seen[name] = len(menu.pill)
    assert 2 <= seen["phone"] < seen["desktop"]
    menu.show("line", original_mode=True, target_language="English", rect=(0.5, 0.5, 0, 0.03), height=800, above=True)
    assert menu.container.top + SEL_ROW_HEIGHT <= 0.5 * 800  # over the text, as on a phone
    menu.container.content.controls[0].on_click(None)
    assert chosen == ["line"]
    menu.hide()
    assert not menu.visible and menu.text == ""


class _ListRecorder:
    """``ListView.scroll_to`` of a lazy list: it records the calls; a scroll reports the list's extent."""

    def __init__(self, page, extent):
        self.page, self.extent, self.calls = page, extent, []

    async def scroll_to(self, **kwargs):
        self.calls.append(kwargs)
        if self.extent is not None and "scroll_key" not in kwargs:
            self.page._on_scroll(types.SimpleNamespace(pixels=float(kwargs.get("offset") or 1.0),
                                                       max_scroll_extent=self.extent, min_scroll_extent=0.0,
                                                       viewport_dimension=800.0))


@needs_flet
def test_the_lightweight_reader_builds_a_far_paragraph_before_it_jumps_to_its_highlight(monkeypatch):
    from glossarion_mobile.ui.reader import fallback_view
    from glossarion_mobile.ui.reader.blocks import Block

    monkeypatch.setattr(fallback_view, "PAGE_SETTLE", 0)
    blocks = [Block("heading", "A heading to mark", level=2)]
    blocks += [Block("para", f"Paragraph {i} " * 20) for i in range(100)]
    page = fallback_view.FallbackPage(on_tap_zone=print, on_pinch=print, on_pinch_end=print, on_paragraph=print,
                                      on_scroll=lambda f: None)
    canon = page.canon = "".join(an.squeeze(b.text) for b in blocks)
    page.block_spans = an.block_ranges([b.text for b in blocks])
    far = page.block_spans[80]
    heading = dict(an.make_anchor(canon, 0, len("Aheading")), id="hh", colour="pink")
    deep = dict(an.make_anchor(canon, far[0], far[0] + 20), id="hd", colour="green")
    page.render(blocks, theme={}, settings=rm.ReaderSettings(), highlights=[heading, deep])
    assert page.highlight_keys == {"hh": "reader-fallback-b0", "hd": "reader-fallback-b80"}
    assert page.list_view.controls[0].key == "reader-fallback-b0"  # a highlighted heading gets a key too
    assert page.list_view.controls[0].content.spans  # ... and its mark
    recorder = _ListRecorder(page, extent=20000.0)
    page.list_view = recorder

    assert asyncio.run(page.scroll_to_highlight("hd"))
    nudge, estimate, key = recorder.calls
    assert nudge == {"delta": 1, "duration": 0}  # nothing known yet: the list reports its extent
    share = far[0] / len(canon)
    assert abs(estimate["offset"] - (share * 20000.0 - page.page_step() / 3)) < 1e-6  # the paragraph gets built
    assert key == {"scroll_key": "reader-fallback-b80", "duration": 0}
    assert not asyncio.run(page.scroll_to_highlight("missing"))
    # a list that never reports an extent (it fits the screen): the key alone, and no claim it moved
    page.max_extent = None
    page.list_view = _ListRecorder(page, extent=None)
    assert not asyncio.run(page.scroll_to_highlight("hh"))
    assert page.list_view.calls[-1] == {"scroll_key": "reader-fallback-b0", "duration": 0}


@needs_flet
def test_with_tap_zones_on_a_native_highlight_takes_no_tap_and_the_paragraph_menu_edits_it(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        page = screen.fallback
        index = next(i for i, b in enumerate(page.blocks) if b.kind not in ("image", "rule", "heading") and b.text)
        page._on_long_press(index, page.blocks[index].text)
        hid = screen.highlight_selection("evil-colour")  # an unknown colour is stored as the default
        assert screen.deps.prefs.highlights("ab12cd34ef56")[0]["colour"] == an.DEFAULT_COLOUR
        screen._apply_settings({"tap_zones": True}, "all", save=False)
        assert screen.settings.tap_zones
        for _ in range(100):  # the settings change draws the page again (with tap zones on)
            if page._drawn[1].tap_zones:
                break
            await asyncio.sleep(0.02)
        assert page._drawn[1].tap_zones
        control = next(c for c in page.list_view.controls if getattr(c, "key", None) == f"reader-fallback-b{index}")
        marked = [s for s in control.content.content.spans if s.style is not None and s.style.bgcolor]
        assert marked and all(s.on_click is None for s in marked)  # a tap there turns the page
        point = types.SimpleNamespace(global_position=types.SimpleNamespace(x=120, y=400))
        page._on_long_press(index, page.blocks[index].text, point)
        menu = screen.selection
        assert menu.visible and menu.text == page.blocks[index].text and menu.container.top < 400  # at the finger
        assert page.block_boxes[index].bgcolor
        screen._on_fallback_tap("next")  # a tap beside it closes it and turns no page
        assert not menu.visible and page.block_boxes[index].bgcolor is None
        page._on_long_press(index, page.blocks[index].text, point)
        items = menu.actions
        assert page.paragraph_highlights == [hid]
        edit = [i for i in items if i.text.startswith("Edit highlight")]
        assert len(edit) == 1
        opened = []
        screen.edit_highlight = lambda h, **kw: opened.append(h)
        edit[0].run()
        assert not menu.visible
        assert opened == [hid]
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_highlights_resolve_like_bookmarks_and_belong_to_their_text(novel):
    """Chapters resolve through ``session.position_from_pref`` (basename, any case), a highlight made on the other
    text is not drawn here, is labelled with that text and opening it switches there; the page's ``hlmiss`` and a
    refused long selection are said; the page's colour is checked."""
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        session = screen.session
        prefs = screen.deps.prefs
        href = session.filenames[1]
        other = rm.ORIGINAL if session.flavor != rm.ORIGINAL else rm.TRANSLATED
        base = {"chapter": 1, "text": "x", "colour": "blue", "offset": 0, "length": 1}
        prefs.add_highlight("ab12cd34ef56", dict(base, id="h1", href="OEBPS/" + href.upper(), mode=session.flavor))
        prefs.add_highlight("ab12cd34ef56", dict(base, id="h2", href=href, mode=other))
        prefs.add_highlight("ab12cd34ef56", dict(base, id="h3", href=href))  # no mode stored: shown everywhere
        assert [h["id"] for h in screen.chapter_highlights(1)] == ["h1", "h3"]
        assert [h["id"] for h in screen.mode_highlights()] == ["h1", "h3"]
        title = session.chapter_title(1)
        assert title in screen._highlight_chapter(prefs.highlights("ab12cd34ef56")[0])
        assert screen._highlight_chapter(prefs.highlights("ab12cd34ef56")[1]).endswith(rm.MODE_LABELS[other])
        switched, went = [], []

        async def set_mode(mode):
            switched.append(mode)
            session.flavor = mode

        async def go(index, **kwargs):
            went.append((index, kwargs.get("highlight")))

        screen.set_mode, screen.go_chapter = set_mode, go
        session.available_modes = lambda index: {rm.ORIGINAL: True, rm.TRANSLATED: True, rm.BILINGUAL: False}
        screen.open_highlight(prefs.highlights("ab12cd34ef56")[1])
        await asyncio.sleep(0.2)
        assert switched == [other] and went == [(1, "h2")]
        # the page could not find a mark it was asked to page to
        screen.notes.clear()
        screen.deduper.set_document("d1", 1)
        screen.handle_payload({"type": "hlmiss", "seq": 1, "doc": "d1", "id": "h2"})
        assert screen.notes and "not found" in screen.notes[-1][0]
        # a selection the page refused as too long; a colour the page made up is not stored
        screen.renderer = "webview"

        async def js(script):
            return True

        screen._js = js
        hid = screen.highlight_selection("pink")
        screen.handle_payload({"type": "hl", "seq": 2, "doc": "d1", "id": hid, "ok": False, "reason": "long"})
        assert "too long" in screen.notes[-1][0]
        hid = screen.highlight_selection("pink")
        long_text = "word " * 1500  # longer than an event's text: the whole of it is stored
        screen.handle_payload({"type": "hl", "seq": 3, "doc": "d1", "id": hid, "ok": True, "text": long_text,
                               "pre": "", "suf": "", "off": 0, "len": 9000, "c": "<script>"})
        stored = next(h for h in prefs.highlights("ab12cd34ef56") if h["id"] == hid)
        assert stored["colour"] == an.DEFAULT_COLOUR and stored["text"] == long_text
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_reader_sheets_take_the_page_colours_and_dots_have_a_full_tap_area():
    import flet as ft
    from glossarion_mobile.ui.reader.aa_sheet import preset_label
    from glossarion_mobile.ui.reader import sheets
    from glossarion_mobile.ui.reader.sheets import DOT, DOT_TAP, HighlightEditSheet, colour_dot

    palette = ft.Theme(color_scheme_seed="#335577")
    edit = HighlightEditSheet({"id": "h1", "text": "sang", "colour": "pink"}, on_save=print, on_delete=print,
                              bg="#223344", theme=palette, dark=True)
    assert edit.sheet.bgcolor == "#223344" and edit.sheet.content.theme is palette
    assert edit.sheet.content.theme_mode == ft.ThemeMode.DARK
    light = HighlightEditSheet({"id": "h2", "text": "sang"}, on_save=print, on_delete=print, bg="#f4ecd8",
                               theme=palette)
    assert light.sheet.bgcolor == "#f4ecd8" and light.sheet.content.theme_mode == ft.ThemeMode.LIGHT
    assert not hasattr(sheets, "BookmarksSheet")  # the drawer's Bookmarks tab replaced it
    plain = HighlightEditSheet({"id": "h1", "text": "sang"}, on_save=print, on_delete=print)
    assert plain.sheet.bgcolor == ft.Colors.SURFACE_CONTAINER_HIGH  # before any page is painted
    dot = colour_dot("green", on_click=print, key="k")
    assert dot.width == DOT_TAP >= 40 and dot.on_click is print and dot.key == "k"
    assert dot.content.width == DOT and dot.content.bgcolor == an.HIGHLIGHT_COLOURS["green"]
    swatch = colour_dot("green", size=18)
    assert swatch.width == 18 and swatch.on_click is None
    # a user's own preset called "Default" never looks like the built-in first circle
    assert preset_label("Default") == "Default (custom)" and preset_label("default") == "default (custom)"
    assert preset_label("Classic Book") == "Classic Book"


@needs_flet
def test_selection_chips_take_the_page_colours_and_clear_the_system_text_toolbar():
    """Seen on the emulator: Android's own Copy · Share · Select all toolbar floats right above the selection and hid
    the highlight dots of a row placed there; the row goes under the selection's drag handles instead, and above
    the selection only when there is no room below, clear of that toolbar. It is painted like the bars."""
    import flet as ft
    from glossarion_mobile.ui.reader.chrome import (SEL_HANDLE_CLEARANCE, SEL_ROW_HEIGHT,
                                                    SEL_SYSTEM_TOOLBAR_CLEARANCE, SelectionChipRow)

    height, min_top = 900.0, 140.0
    y, h = 400.0, 30.0
    top = SelectionChipRow._top_for((0.1, y / height, 0.3, h / height), height, min_top)
    assert top == pytest.approx(y + h + SEL_HANDLE_CLEARANCE) and top >= y + h + 24  # under the handles
    low = 720.0  # no room below: above, with the system toolbar (48 dp + gap) between the row and the selection
    top = SelectionChipRow._top_for((0.1, low / height, 0.3, h / height), height, min_top)
    assert top == pytest.approx(low - SEL_SYSTEM_TOOLBAR_CLEARANCE - SEL_ROW_HEIGHT)
    assert top + SEL_ROW_HEIGHT + 48 <= low
    chips = SelectionChipRow(on_copy=print, on_translate=print, on_define=print, on_glossary=print, on_chat=print,
                             on_highlight=print)
    palette = ft.Theme(color_scheme_seed="#335577")
    chips.set_colours("#2a2026", palette, dark=True)
    assert chips.container.bgcolor == "#2a2026" and chips.container.theme is palette
    assert chips.container.theme_mode == ft.ThemeMode.DARK


@needs_flet
def test_a_users_preset_named_default_is_marked_on_the_card(monkeypatch):
    from glossarion_mobile.ui.reader.aa_sheet import AaSheet

    presets = rm.style_preset_choices({}) + [{"name": "Default", "bg": "#000000", "fg": "#ffffff"}]
    sheet = AaSheet(rm.ReaderSettings(), DESKTOP_THEMES, presets=presets, on_change=lambda c, s: None,
                    recent=[rm.style_token("p", "Default")])
    tips = [c.tooltip for c in sheet.swatch_row.controls]
    assert tips[0] == "Default" and tips.count("Default") == 1 and "Default (custom)" in tips[1:3]
