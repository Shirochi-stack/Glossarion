"""Reader bookmarks and highlights, the compact chapters drawer and the theme row (owner request, v9.15.x).

1. The theme row of the reader settings card scrolls sideways with no scrollbar drawn.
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
def test_the_theme_row_scrolls_with_a_transparent_scrollbar():
    import flet as ft

    sheet, _ = _panel()
    scroll = sheet.swatch_row.scroll
    assert isinstance(scroll, ft.Scrollbar)  # still scrollable ...
    assert scroll.thickness == 0 and scroll.thumb_visibility is False and scroll.track_visibility is False  # ... unseen
    assert len(sheet.swatch_row.controls) > 1


@needs_flet
def test_the_first_theme_circle_is_called_default_and_old_values_still_map_to_it():
    import flet as ft
    from glossarion_mobile.ui.reader.aa_sheet import DEFAULT_STYLE_LABEL

    sheet, changes = _panel(has_book_style=True, book_colours=("#1f1418", "#f6e7ea"))
    first = sheet.swatch_row.controls[0]
    assert DEFAULT_STYLE_LABEL == "Default" and first.tooltip == "Default" and first.key == "aa-theme-book"
    assert sheet.selected_index() == 0
    tiles = [t for t in sheet.theme_list.controls if isinstance(t, ft.ListTile)]
    assert tiles[0].title.value == "Default"
    assert "Book" not in [getattr(t.title, "value", "") for t in tiles]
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
    drawer.tabs.selected_index = 1
    drawer._on_tab(types.SimpleNamespace(control=drawer.tabs))
    assert drawer.tab == "bookmarks"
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
    assert page == [{"id": "h1", "t": "theswordsang", "p": "Later,", "s": "again", "o": 70, "n": 120, "c": "pink",
                     "note": True}]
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
        labels = [i.label for i in _more_items(screen)]
        assert "Remove bookmark here" in labels and "Bookmarks" in labels
        sheet = screen.open_bookmarks()  # ⋯ › Bookmarks: the same shared list in a sheet
        from glossarion_mobile.ui.reader.sheets import BookmarkList

        assert isinstance(sheet.list, BookmarkList) and type(sheet.list) is type(screen.toc.bookmarks)
        assert sheet.list.items == marks and sheet.button.content == "Remove bookmark"
        screen.toggle_bookmark()  # again: removes it
        assert screen.deps.prefs.bookmarks("ab12cd34ef56") == [] and not screen.chrome.bookmarked
        screen.dispose()

    asyncio.run(scenario())


def _more_items(screen):
    from glossarion_mobile.ui.components import action_sheet

    captured = []
    real = action_sheet.ActionSheet

    class Spy(real):
        def show(self, page):
            captured.append(self)

    import glossarion_mobile.ui.reader.reader_view as rv

    rv.ActionSheet, old = Spy, rv.ActionSheet
    try:
        screen.open_more()
    finally:
        rv.ActionSheet = old
    return captured[0].items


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
    stored = [{"id": "h1", "href": href, "text": "sang", "colour": "green", "offset": 3, "length": 40},
              {"id": "h2", "href": "elsewhere.xhtml", "text": "x", "colour": "blue"}]
    pages = []
    for theme in (DESKTOP_THEMES[0], DESKTOP_THEMES[2]):  # a theme change builds the page again: the marks stay
        built = builder.build(0, settings=rm.ReaderSettings(), layout=rm.LAYOUT_SCROLL, theme=theme, doc_id="d1",
                              event_url="/t/__ev", hint={"fraction": 0.0}, highlights=stored, reveal_highlight="h1")
        cfg = json.loads(built.html.split("window.__GLRDR_CFG=")[1].split(";</script>")[0])
        pages.append(cfg)
        assert [h["id"] for h in cfg["hl"]] == ["h1"] and cfg["hlGo"] == "h1"
        assert 'mark.glrdr-hl[data-c="green"]' in built.html
    assert pages[0]["hl"] == pages[1]["hl"]
