"""Tools › Glossary diff history (``ui/tools/glossary_history``) over the shared ``glossary_history`` core.

* the hub tile, the route and the Tools feature's screen;
* auto-load like the SDLXLIFF reviewer: the glossary shown / edited last, a glossary written since, the newest
  book's glossary;
* the tracking switch writes ``glossary_diff_tracking`` to the store the Glossary Manager reads, and a glossary
  document opened before the switch records its next save;
* a selected version shows its changes; the kind / type / field / search filters narrow the entry rows;
* Restore asks first, then calls ``glossary_history.restore``.

Real glossary files in pytest tmp dirs only. Run from src/mobile with the mobile venv:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_glossary_history_tool.py -q
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import time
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

import glossary_history as gh  # noqa: E402


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


needs_flet = pytest.mark.skipif(not (_has("flet") and _has("msgpack")), reason="flet / msgpack not installed")

HEADER = "type,raw_name,translated_name,gender,description\n"
FIRST = HEADER + "character,김철수,Kim Cheolsu,male,\ncharacter,이영희,Lee Younghee,female,\n"
SECOND = HEADER + "character,김철수,Kim Chulsoo,male,\nterm,마나,Mana,,\n"


def _tb():
    name = "_glossarion_gh_tb_helpers"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("test_bootstrap.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakePrefs:
    def __init__(self) -> None:
        self.data: dict = {}
        self.refs: dict = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value

    def file_ref(self, path, *, kind=None):
        from glossarion_mobile.state.prefs import file_ref_id

        fid = file_ref_id(os.fspath(path))
        self.refs[fid] = os.path.abspath(os.fspath(path))
        return fid

    def resolve_file_ref(self, fid, *, touch=True):
        return self.refs.get(fid)


def _row(path, mtime, kind="book"):
    return types.SimpleNamespace(path=str(path), name=os.path.basename(str(path)), kind=kind, mtime=mtime,
                                 book=os.path.basename(os.path.dirname(str(path))))


class FakeGlossaries:
    """The GlossaryService surface the tool uses (the Glossaries list, book glossaries, the config store)."""

    def __init__(self, rows=(), by_book=None, config=None) -> None:
        self.rows = list(rows)
        self.by_book = dict(by_book or {})
        self.config = config if config is not None else {}

    def list_glossaries(self):
        return list(self.rows)

    def glossaries_for_book(self, book):
        return list(self.by_book.get(book.get("name"), []))

    def config_snapshot(self):
        return dict(self.config)

    def set_cfg(self, key, value):
        self.config[key] = value


def _glossary(tmp_path, name="Book", text=FIRST) -> Path:
    path = tmp_path / "Output" / name / "glossary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _with_history(tmp_path) -> Path:
    """A glossary with two versions: the baseline (2 characters), then a save (1 modified, 1 removed, 1 added)."""
    path = _glossary(tmp_path)
    config = {gh.SETTING: True}
    assert gh.catch_up(str(path), config)["operation"] == "baseline"
    path.write_text(SECOND, encoding="utf-8")
    assert gh.record(str(path), "editor_save", config)["operation"] == "editor_save"
    return path


def _ctx(page, *, prefs=None, store=None, **kwargs):
    from glossarion_mobile.ui.tools.common import ToolsContext

    navigated: list = []
    notes: list = []
    copied: list = []
    ctx = ToolsContext(service=None, page=page,
                       navigate=lambda name, params=None, query=None: navigated.append((name, params, query)),
                       notify=lambda message, action=None, on_action=None: notes.append(message),
                       prefs=prefs or FakePrefs(), platform="android", copy_text=copied.append,
                       store=store if store is not None else {}, **kwargs)
    ctx.navigated, ctx.notes, ctx.copied = navigated, notes, copied
    ctx.extras["answers"] = []
    return ctx


async def _settle(times=10):
    for _ in range(times):
        await asyncio.sleep(0.01)


def test_tile_route_and_screen_are_registered():
    from glossarion_mobile.ui.router import ROUTES_BY_NAME, parse_route
    from glossarion_mobile.ui.tools.feature import IMPLEMENTED_ROUTES, SCREEN_ROUTES, ToolsFeature
    from glossarion_mobile.ui.tools.glossary_history import ROUTE, GlossaryHistoryScreen
    from glossarion_mobile.ui.tools.hub import HUB_GROUPS, tile_available

    groups = dict(HUB_GROUPS)
    tile = next(t for t in groups["Check"] if t.key == ROUTE)
    keys = [t.key for t in groups["Check"]]
    assert keys.index(ROUTE) == keys.index("tools.progress.glossary") + 1  # next to Glossary progress
    assert tile.name == "Glossary diff history" and tile.route == ROUTE and tile.icon == "HISTORY"
    assert parse_route("/tools/glossary-history").name == ROUTE and ROUTES_BY_NAME[ROUTE].parent == "tools"
    assert ROUTE in SCREEN_ROUTES and ROUTE in IMPLEMENTED_ROUTES and tile_available(tile, IMPLEMENTED_ROUTES) is None
    service = FakeGlossaries()
    app = types.SimpleNamespace(page=None, dispatcher=None, shell=None, state=None, paths=None, settings=None,
                                library=None, files=None, jobs=None, prefs=FakePrefs(), haptics=None, intents=None,
                                config_store=None, library_feature=None, glossary=service)
    screen = ToolsFeature(app).make_screen(parse_route("/tools/glossary-history"))
    assert isinstance(screen, GlossaryHistoryScreen) and screen.glossaries is service and screen.path == ""


def test_last_glossary_recalls_the_last_one_and_follows_a_newer_one(tmp_path):
    from glossarion_mobile.ui.tools import glossary_history as tool

    first, second = _glossary(tmp_path, "First"), _glossary(tmp_path, "Second")
    prefs = FakePrefs()
    assert tool.remember_glossary(prefs, str(first)) and prefs.data[tool.LAST_PREF]["folder"] == str(first)
    at = prefs.data[tool.LAST_PREF]["at"]
    service = FakeGlossaries([_row(first, at - 50), _row(second, at - 10)])
    assert tool.last_glossary(prefs, service) == str(first)  # nothing written since it was shown
    service.rows[1].mtime = at + 30  # a translation wrote the other book's glossary since
    assert tool.last_glossary(prefs, service) == str(second)
    service.rows[1].mtime = at - 10
    first.unlink()  # gone: the newest listed one
    assert tool.last_glossary(prefs, FakeGlossaries([_row(second, 5)])) == str(second)
    assert tool.last_glossary(FakePrefs(), None) is None and tool.remember_glossary(prefs, str(first)) is False


def test_last_glossary_without_a_remembered_one_takes_the_newest_books(tmp_path, monkeypatch):
    from glossarion_mobile.ui.tools import glossary_history as tool
    from glossarion_mobile.ui.tools import targets as tg

    older, newer = _glossary(tmp_path, "Older"), _glossary(tmp_path, "Newer")
    library = object()
    recent = [tg.ToolTarget(title="Newer", folder=str(newer.parent), extra={"book": {"name": "Newer"}}),
              tg.ToolTarget(title="Older", folder=str(older.parent), extra={"book": {"name": "Older"}})]
    monkeypatch.setattr(tg, "recent_output_targets", lambda service, *a, **k: recent if service is library else [])
    service = FakeGlossaries([_row(older, 100), _row(newer, 50)],
                             by_book={"Newer": [_row(newer, 50)], "Older": [_row(older, 100)]})
    # the most recently translated book's glossary, though another glossary file is newer
    assert tool.last_glossary(FakePrefs(), service, library) == str(newer)
    service.by_book = {}
    assert tool.last_glossary(FakePrefs(), service, library) == str(older)  # no book glossary: the newest file


@needs_flet
def test_the_hub_tile_opens_the_last_glossary_and_a_version_shows_its_changes(tmp_path):
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import glossary_history as tool

    path = _with_history(tmp_path)

    async def scenario():
        _conn, session = _tb()._fake_session("android")
        page = session.page
        prefs = FakePrefs()
        tool.remember_glossary(prefs, str(path))
        ctx = _ctx(page, prefs=prefs)
        screen = tool.GlossaryHistoryScreen(parse_route("/tools/glossary-history"), ctx, glossaries=FakeGlossaries())
        page.views[0].controls.append(screen.get_body())
        page.update()
        assert screen.path == "" and screen.panes.visible is False
        screen.did_show()
        for _ in range(100):
            await _settle(2)
            if screen.result["changes"]:
                break
        assert screen.path == str(path) and screen.panes.visible is True
        assert prefs.data["tools_last_sources"][tool.ROUTE] == "glossary.csv"
        assert [r["operation"] for r in screen.rows] == ["editor_save", "baseline"]
        assert screen.selected == [screen.rows[0]["id"]]  # the newest version, against the one before it
        assert {c["kind"] for c in screen.result["changes"]} == {"added", "removed", "modified"}
        assert screen.restore_button.disabled is False
        assert [c.key for c in screen.diff_body.controls] == ["gh-e-0", "gh-e-1", "gh-e-2"]
        # the baseline: two characters added to an empty glossary
        baseline = screen.rows[1]["id"]
        await screen.select(baseline)
        assert screen.selected == [baseline] and len(screen.diff_body.controls) == 2
        assert gh.change_counts(screen.result["changes"]) == {"added": 2, "removed": 0, "modified": 0}
        # a long press compares two versions; Restore needs one
        await screen.select(screen.rows[0]["id"], add=True)
        assert len(screen.selected) == 2 and screen.restore_button.disabled is True
        assert screen.what.startswith("Comparing")
        # compare with the glossary now (no change since the newest version)
        await screen.select(screen.rows[0]["id"])
        screen.base.value = "current"
        await screen.show_selected()
        assert screen.result["changes"] == [] and "the glossary now" in screen.what
        # the file diff view: hunk and coloured lines
        screen.base.value = "before"
        await screen.show_selected()
        screen.set_view("file")
        assert screen.context.visible is True and [c.key for c in screen.diff_body.controls] == ["gh-lines"]
        lines = screen.diff_body.controls[0].content.controls
        assert lines[0].bgcolor == tool.HUNK_BG and {c.bgcolor for c in lines[1:]} >= {"#12361f", "#4a1d1f"}
        # Copy diff
        text = screen.copy_diff()
        assert ctx.copied[-1] == text and "~ [character] 김철수: Kim Cheolsu -> Kim Chulsoo" in text

    asyncio.run(scenario())


@needs_flet
def test_the_filters_narrow_the_entry_rows(tmp_path):
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import glossary_history as tool

    path = _with_history(tmp_path)

    async def scenario():
        _conn, session = _tb()._fake_session("android")
        ctx = _ctx(session.page)
        fid = tool.open_history(ctx, str(path))
        assert ctx.navigated[-1] == (tool.ROUTE, None, {"out": fid})
        screen = tool.GlossaryHistoryScreen(parse_route(f"/tools/glossary-history?out={fid}"), ctx)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()
        await screen.open()
        assert len(screen.filtered()) == 3
        assert [c.label.value for c in screen.kind_chips.values()] == ["+ Added (1)", "− Removed (1)", "~ Modified (1)"]
        screen.toggle_kind("added")
        assert {c["kind"] for c in screen.filtered()} == {"removed", "modified"} and len(screen.diff_body.controls) == 2
        screen.toggle_kind("added")
        assert [o.key for o in screen.type_filter.options] == ["", "character", "term"]
        screen.type_filter.value = "term"
        assert [c["raw"] for c in screen.apply_filters()] == ["마나"]
        screen.type_filter.value = ""
        screen.field_filter.value = "gender"
        assert [c["raw"] for c in screen.apply_filters()] == ["이영희"]
        screen.field_filter.value = ""
        screen.search.value = "chulsoo"
        assert [c["raw"] for c in screen.apply_filters()] == ["김철수"]
        assert screen.shown_label.value == "Showing 1 of 3 changed entries"
        screen.search.value = ""
        # the version list: hide versions without entry changes / operation / "versions that changed a name"
        screen.operation.value = "Editor saves"
        await screen.fill_versions()
        assert screen.shown_ids == [screen.rows[0]["id"]]
        screen.operation.value = "All changes"
        screen.version_search.value = "Younghee"
        await screen.search_versions()
        assert screen.shown_ids == [r["id"] for r in screen.rows]  # added in one, removed in the other
        screen.version_search.value = "Mana"
        await screen.search_versions()
        assert screen.shown_ids == [screen.rows[0]["id"]]

    asyncio.run(scenario())


@needs_flet
def test_a_dedup_pass_shows_its_context_and_its_own_diff(tmp_path):
    """A deduplication pass (glossary_history.record_dedup) lists with its context, compares before -> after
    of that pass, and cannot be restored (it is not a saved file)."""
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import glossary_history as tool

    path = _with_history(tmp_path)
    before = [{"type": "character", "raw_name": "김철수", "translated_name": "Kim Chulsoo"},
              {"type": "character", "raw_name": "김철수", "translated_name": "Kim Cheolsu"}]
    assert gh.record_dedup(str(path), before, before[:1], {gh.SETTING: True}, operation="dedup_refinement",
                           context="Glossary refinement – character entries dedup (2/2 chunks)")

    async def scenario():
        _conn, session = _tb()._fake_session("android")
        ctx = _ctx(session.page)
        fid = tool.open_history(ctx, str(path))
        screen = tool.GlossaryHistoryScreen(parse_route(f"/tools/glossary-history?out={fid}"), ctx)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()
        await screen.open()
        newest = screen.rows[0]
        assert newest["label"] == "Dedup · Refinement character entries (2/2 chunks)"  # every fact once
        assert screen.selected == [newest["id"]] and screen.restore_button.disabled is True
        assert screen.what.startswith("Before → after the deduplication pass")
        assert "Glossary refinement – character entries dedup (2/2 chunks)" in screen.what  # the full context
        assert [(c["kind"], c["translated"]) for c in screen.result["changes"]] == [("removed", "Kim Cheolsu")]
        assert await screen.restore() is None
        screen.operation.value = "Dedup: Refinement"
        await screen.fill_versions()
        assert screen.shown_ids == [newest["id"]]

    asyncio.run(scenario())


@needs_flet
def test_the_what_filter_and_a_stop_version(tmp_path):
    """Filter What… keeps the versions whose title or full context has every typed word, live, together
    with the kind dropdown; a stop (glossary_history.record_stop) shows run start -> stop, not restorable."""
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import glossary_history as tool

    path = _with_history(tmp_path)
    on = {gh.SETTING: True}
    first = [{"type": "character", "raw_name": "김철수", "translated_name": "Kim Cheolsu"}]
    gh.record_dedup(str(path), first, first, on, operation="dedup_auto_glossary",
                    context="Translation auto-glossary (Minimal) – chunk 2/3 (1 entries, parallel)", chunk="2/3")
    gh.record_stop(str(path), first, first + [{"type": "term", "raw_name": "마나", "translated_name": "Mana"}], on,
                   operation="stop_extraction", source="Glossary extraction", where="after batch 3/10",
                   reason="graceful stop")

    async def scenario():
        _conn, session = _tb()._fake_session("android")
        ctx = _ctx(session.page)
        fid = tool.open_history(ctx, str(path))
        screen = tool.GlossaryHistoryScreen(parse_route(f"/tools/glossary-history?out={fid}"), ctx)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()
        await screen.open()
        labels = {row["id"]: row["label"] for row in screen.rows}
        stop = screen.rows[0]
        assert stop["label"] == "Stop · Extraction after batch 3/10 (graceful)"
        assert screen.restore_button.disabled is True and screen.what.startswith("The glossary when the run started")
        assert [c["kind"] for c in screen.result["changes"]] == ["added"]
        screen.what_filter.value = "chunk 2/3"
        await screen.fill_versions()
        assert [labels[i] for i in screen.shown_ids] == ["Dedup · Auto-glossary chunk 2/3 (1 entries, parallel)"]
        screen.what_filter.value = "graceful STOP"
        await screen.fill_versions()
        assert screen.shown_ids == [stop["id"]]
        screen.what_filter.value = ""
        screen.operation.value = "Hide chunk versions"
        await screen.fill_versions()
        assert len(screen.shown_ids) == 3 and all("chunk" not in labels[i] for i in screen.shown_ids)
        screen.operation.value = "Stops: all"
        screen.what_filter.value = "extraction"
        await screen.fill_versions()
        assert screen.shown_ids == [stop["id"]]

    asyncio.run(scenario())


@needs_flet
def test_tracking_switch_saves_the_setting_the_glossary_editor_reads(tmp_path):
    """The switch writes ``glossary_diff_tracking`` to the config store GlossaryService reads, records the
    baseline, and a document the editor opened before the switch records its next save."""
    from glossarion_mobile.services.glossary import GlossaryService
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import glossary_history as tool

    path = _glossary(tmp_path)
    store: dict = {}
    service = GlossaryService(config=store)

    async def scenario():
        _conn, session = _tb()._fake_session("android")
        ctx = _ctx(session.page, store=store)
        doc = service.open_document(str(path))  # open in the editor before tracking is on
        assert gh.SETTING not in doc.config
        fid = ctx.prefs.file_ref(str(path))
        screen = tool.GlossaryHistoryScreen(parse_route(f"/tools/glossary-history?out={fid}"), ctx, glossaries=service)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()
        await screen.open()
        assert screen.rows == [] and screen.tracking.value is False
        screen.tracking.value = True
        await screen._on_tracking_async(True)
        assert store[gh.SETTING] is True and service.config_snapshot()[gh.SETTING] is True
        assert [r["operation"] for r in screen.rows] == ["baseline"]
        assert ctx.notes[-1].startswith("Glossary diff tracking on") and "baseline: glossary.csv" in ctx.notes[-1]
        # the open document's next save is recorded
        service.edit_field(doc, service.row_specs(doc)[0].ref, "translated_name", "Kim Chulsoo")
        assert service.save_document(doc) is True and doc.config[gh.SETTING] is True
        assert [r["operation"] for r in gh.versions(str(path))] == ["editor_save", "baseline"]
        # Versions to keep
        screen.keep_field.value = "25"
        assert screen.save_keep() == 25 and store[gh.MAX_SETTING] == 25
        screen.keep_field.value = "many"
        assert screen.save_keep() is None and store[gh.MAX_SETTING] == 25
        screen.tracking.value = False
        await screen._on_tracking_async(False)
        assert store[gh.SETTING] is False and ctx.notes[-1].startswith("Glossary diff tracking off")

    asyncio.run(scenario())


@needs_flet
def test_restore_asks_then_calls_the_core_and_rereads_an_open_editor(tmp_path, monkeypatch):
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import glossary_history as tool

    path = _with_history(tmp_path)
    calls: list = []
    real_restore = gh.restore

    def restore(glossary_path, version_id, config):
        calls.append((glossary_path, version_id, dict(config)))
        return real_restore(glossary_path, version_id, config)

    monkeypatch.setattr(gh, "restore", restore)
    checked: list = []

    class Editor:
        def __init__(self, path_):
            self.path = path_

        async def check_disk(self):
            checked.append(self.path)
            return "reloaded"

    shell = types.SimpleNamespace(stack=[types.SimpleNamespace(screen=types.SimpleNamespace(editor=Editor(str(path)))),
                                         types.SimpleNamespace(screen=types.SimpleNamespace(editor=Editor("other.csv")))])

    async def scenario():
        _conn, session = _tb()._fake_session("android")
        ctx = _ctx(session.page, store={gh.SETTING: True}, shell=shell)
        fid = ctx.prefs.file_ref(str(path))
        screen = tool.GlossaryHistoryScreen(parse_route(f"/tools/glossary-history?out={fid}"), ctx)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()
        await screen.open()
        baseline = screen.rows[-1]["id"]
        await screen.select(baseline)
        ctx.extras["answers"] = ["cancel"]
        assert await screen.restore() is None and calls == []
        assert ctx.extras["asked"][-1][0] == "Restore this version?"
        ctx.extras["answers"] = ["restore"]
        result = await screen.restore()
        assert calls[-1][:2] == (str(path), baseline) and calls[-1][2][gh.SETTING] is True
        assert result["operation"] == "restore_version" and path.read_text(encoding="utf-8") == FIRST
        assert checked == [str(path)]  # only the editor open on this glossary
        assert screen.rows[0]["operation"] == "restore_version"
        # Clear history asks first, then keeps the glossary as the new baseline
        ctx.extras["answers"] = ["cancel"]
        assert await screen.clear() is False and len(screen.rows) > 1
        ctx.extras["answers"] = ["clear"]
        assert await screen.clear() is True
        assert [r["operation"] for r in screen.rows] == ["baseline"] and path.read_text(encoding="utf-8") == FIRST

    asyncio.run(scenario())
