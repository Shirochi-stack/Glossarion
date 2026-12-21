"""An RPG Maker game in the Progress manager (the Book page's Chapters tab on ``<game>/GTool_Translation``).

The records are written by the shared runner's ``rpgmaker_job.GameProgress`` (its run is covered by
tests/test_rpgmaker_progress.py); this checks the app side: the RPG Maker screen opens the game, the rows
are the game's data files with their chunks nested, and Run translation continues the game.

Run from src/mobile:
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_rpgmaker_progress.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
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


def _helpers(name):
    spec = importlib.util.spec_from_file_location(f"_glossarion_{name}_rpg_progress", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TLU = _helpers("test_library_ui")

from glossarion_mobile.services.library import LibraryService, game_folder_of  # noqa: E402
from glossarion_mobile.ui.library import progress_model as pm  # noqa: E402

needs_flet = TLU.needs_flet
MAP_LINES = [f"第{i}の話。" for i in range(1, 5)]


def _game(root: Path) -> Path:
    game = root / "My Game"
    data = {
        "Actors.json": [None, {"id": 1, "name": "留奈"}],
        "Items.json": [None],
        "Map001.json": {"displayName": "", "events": [None, {"id": 1, "name": "", "pages": [{"list": [
            *(cmd for line in MAP_LINES for cmd in ({"code": 101, "parameters": ["", 0, 0, 2]},
                                                    {"code": 401, "parameters": [line]})),
            {"code": 0, "parameters": []}]}]}]},
        "System.json": {"gameTitle": "勇者の冒険"},
    }
    (game / "data").mkdir(parents=True)
    (game / "js").mkdir()
    (game / "js" / "rmmz_core.js").write_text("//\n", encoding="utf-8")
    for name, value in data.items():
        (game / "data" / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return game


def _record_a_run(game: Path) -> None:
    """Actors and Map001's first chunk translated, its second chunk's request failed, System not sent."""
    import rpgmaker_handler
    from rpgmaker_job import GameProgress

    strings = rpgmaker_handler.extract_all(str(game), lambda *_a, **_k: None)[2]
    rpgmaker_handler.create_translation_file(str(game), strings, lambda *_a, **_k: None)
    keys = {name: [f"{name}::{key}" for key in entries] for name, entries in strings.items() if entries}
    lines = keys["data/Map001.json"]
    chunks = [{"keys": keys["data/Actors.json"] + lines[:2]}, {"keys": lines[2:]}, {"keys": keys["data/System.json"]}]
    done: dict = {}
    progress = GameProgress(str(game), strings, chunks, done, "gpt-test")
    progress.begin([0, 1, 2])
    progress.chunk_started(0)
    done.update({key: f"EN {key}" for key in chunks[0]["keys"]})
    progress.chunk_done(0)
    progress.chunk_started(1)
    progress.chunk_done(1, "rate limited")
    progress.finish()


@pytest.fixture
def env(tmp_path, monkeypatch):
    if TLU._core("progress_core", "build_book_progress") is None or TLU._core("rpgmaker_job", "GameProgress") is None:
        pytest.skip("the shared cores are not importable")
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("GLOSSARION_HTTP_LOG", "0")
    monkeypatch.setenv("GLOSSARION_LIBRARY_DIR", str(tmp_path / "Library"))
    monkeypatch.setenv("OUTPUT_DIRECTORY", str(tmp_path / "Output"))
    paths = types.SimpleNamespace(library=tmp_path / "Library", output=tmp_path / "Output", cache=tmp_path / "cache")
    service = LibraryService(paths=paths, config={}, prefs=TLU.FakePrefs())
    service.ensure_env()
    lc = service.core.module("library_core")
    try:
        yield types.SimpleNamespace(service=service, game=_game(tmp_path), tmp=tmp_path)
    finally:
        try:
            lc.uninstall_library_env()
        except Exception:
            pass


def _row(service, game: Path) -> dict:
    row = LibraryService._synthesise(str(game / "GTool_Translation"))
    return service.book_for_bid(service.remember(row))


def test_the_rows_are_the_games_files_with_their_chunks(env):
    _record_a_run(env.game)
    book = _row(env.service, env.game)
    assert book["name"] == "My Game" and env.service.game_folder(book) == str(env.game)
    view = pm.load_progress_view(env.service, book)
    assert not view.error and view.output_dir == str(env.game / "GTool_Translation")
    assert [(row.filename, row.status, len(row.children)) for row in view.rows] == [
        ("Actors.json", "completed", 0), ("System.json", "not_translated", 0), ("Map001.json", "failed", 2)]
    from glossarion_mobile.ui.library.overview_tab import progress_strip_text
    assert view.rows[0].title == "001 · Actors.json" and view.rows[2].title == "003 · Map001.json"
    assert progress_strip_text(book) is None  # the chips count the files, the strip counts output pages
    chunks = view.rows[2].children
    assert [c.status for c in chunks] == ["completed", "failed"]
    assert chunks[0].title == "↳ Map001.json · Chunk 1/2" and "Ch." not in view.rows[2].title
    # the poll of the open page follows the run
    env.service.config_snapshot()
    assert pm.load_progress_view(env.service, book, previous=view).rows[0].status == "completed"
    assert not (env.tmp / "Output" / "GTool_Translation").exists()


def test_a_books_workspace_is_not_a_game(env):
    assert game_folder_of(str(env.tmp / "Output" / "Book")) == "" and game_folder_of("") == ""
    book = {"name": "Book", "output_folder": str(env.tmp / "Output" / "Book")}
    with pytest.raises(ValueError):
        env.service.translate_game_spec(book)


def test_run_translation_continues_the_game(env):
    book = _row(env.service, env.game) if (env.game / "GTool_Translation").is_dir() else None
    assert book is None
    _record_a_run(env.game)
    book = _row(env.service, env.game)
    spec = env.service.translate_game_spec(book)
    assert (spec.kind, spec.inputs) == ("rpgmaker", (str(env.game),))
    assert spec.origin["bid"] == env.service.bid_for(book)


@needs_flet
def test_the_rpgmaker_screen_opens_the_progress_manager(env):
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import rpgmaker as rm

    u7 = _helpers("test_tools_u7")

    async def scenario():
        _conn, session = u7._tb()._fake_session("android")
        page = session.page
        went = []
        ctx = u7._tools_ctx(page, jobs=u7.U7Jobs(), files=u7._tools().FakeFiles(), output_root=str(env.tmp / "Output"),
                            data_dir=str(env.tmp / "data"), service=env.service)
        ctx.go = lambda name, params=None, query=None, **_kw: went.append((name, query))
        screen = rm.RpgMakerScreen(parse_route("/tools/rpgmaker"), ctx)
        u7._tools()._mount(page, screen.get_body())
        assert screen.manager_button.disabled and await screen.open_progress() is None and went == []
        screen.set_source(str(env.game))
        assert not screen.manager_button.disabled
        bid = await screen.open_progress()  # scans the game first
        assert screen.scan.game_dir == str(env.game) and went == [("tools.progress", {"out": bid})]
        book = env.service.book_for_bid(bid)
        assert os.path.normcase(book["output_folder"]) == os.path.normcase(str(env.game / "GTool_Translation"))
        view = pm.load_progress_view(env.service, book)
        assert [(r.filename, r.status) for r in view.rows] == [
            ("Actors.json", "not_translated"), ("System.json", "not_translated"), ("Map001.json", "not_translated")]
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_progress_manager_opens_the_game_that_is_picked(env):
    """After a run of game A the button opens A; once B is picked it scans and opens B."""
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import rpgmaker as rm

    u7 = _helpers("test_tools_u7")
    second = _game(env.tmp / "other")
    broken = env.tmp / "No Game"
    broken.mkdir()

    def folder_of(bid):
        return os.path.normcase(env.service.book_for_bid(bid)["output_folder"])

    def workspace(game):
        return os.path.normcase(str(game / "GTool_Translation"))

    async def scenario():
        _conn, session = u7._tb()._fake_session("android")
        page = session.page
        jobs = u7.U7Jobs()
        ctx = u7._tools_ctx(page, jobs=jobs, files=u7._tools().FakeFiles(), output_root=str(env.tmp / "Output"),
                            data_dir=str(env.tmp / "data"), service=env.service)
        ctx.go = lambda *_a, **_k: None
        screen = rm.RpgMakerScreen(parse_route("/tools/rpgmaker"), ctx)
        u7._tools()._mount(page, screen.get_body())
        screen.set_source(str(env.game))
        jobs.finish(await screen.start(), result={"rpgmaker_game_dir": str(env.game)})
        await u7._tools()._settle()
        assert screen.scan is None and folder_of(await screen.open_progress()) == workspace(env.game)
        screen.set_source(str(second))
        assert screen.game_dir() == "" and not screen.manager_button.disabled
        assert folder_of(await screen.open_progress()) == workspace(second)
        screen.set_source(str(broken))  # its scan finds no game: nothing is opened, A neither
        assert await screen.open_progress() is None and screen.scan.error
        again = rm.RpgMakerScreen(parse_route("/tools/rpgmaker"), ctx)  # the screen opened anew
        again.get_body()
        assert again.game_dir() == ""
        again.set_source(str(env.game))
        assert again.game_dir() == str(env.game)
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_book_page_runs_the_game_job(env):
    from glossarion_mobile.ui.library.book_page import BookPageScreen
    from glossarion_mobile.ui.router import parse_route

    _record_a_run(env.game)
    bid = env.service.bid_for(_row(env.service, env.game))

    class Jobs:
        def __init__(self):
            self.submitted = []

        def has_kind(self, kind):
            return kind in ("translate", "rpgmaker", "retranslate")

        def submit(self, spec):
            self.submitted.append(spec)
            return "job1"

    async def scenario():
        _conn, session = TLU._TB._fake_session("android")
        page = session.page
        jobs = Jobs()
        env.service.jobs = jobs
        ctx = TLU._ctx(page, env.service)
        screen = BookPageScreen(parse_route(f"/library/book/{bid}?tab=chapters"), ctx)
        screen.actions()
        TLU._mount(page, screen.get_body())
        await screen.load()
        assert await screen.chapters.run_translation() == "job1"
        assert [(s.kind, s.inputs) for s in jobs.submitted] == [("rpgmaker", (str(env.game),))]

    asyncio.run(scenario())
