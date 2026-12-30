"""Interactive Images on a book whose EPUB already has pictures besides the cover (mobile): the Continue / Cancel
question of the Tools screen's "Run after each translation" switch and Build pending, the Book page Images tab's
Build, and the chat Plan card's ON / OFF button. The count is the shared ``interactive_images_core`` one.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_existing_images_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MOBILE_DIR = HERE.parent
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

ft = pytest.importorskip("flet")
pytest.importorskip("interactive_images_core")

import interactive_images_core as core  # noqa: E402

AUTO = "interactive_images_auto_after_translation"


def _mobile_tests():
    name = "_glossarion_existing_images_ix_mobile"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _epub(path: Path, images) -> str:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        for name in images:
            zf.writestr(f"OEBPS/{name}", b"\x89PNG\r\n\x1a\n")
    return str(path)


@pytest.fixture(autouse=True)
def fresh_answers():
    core._EXISTING_IMAGES_CONFIRMED.clear()
    core._EXISTING_IMAGE_COUNTS.clear()
    yield
    core._EXISTING_IMAGES_CONFIRMED.clear()
    core._EXISTING_IMAGE_COUNTS.clear()


def _asked(ctx) -> list:
    return [entry for entry in ctx.extras.get("asked", []) if entry[0] == "ask"]


def test_shared_question_cancel_then_continue_is_not_asked_again(tmp_path):
    from glossarion_mobile.ui.tools.interactive_images import confirm_existing_images

    book = _epub(tmp_path / "Lantern.epub", ["images/cover.png", "images/p1.png", "images/p2.png"])
    plain = _epub(tmp_path / "Plain.epub", ["images/cover.png"])

    async def scenario():
        screen, ctx, _store, _jobs = _mobile_tests()._screen(tmp_path)
        try:
            assert await confirm_existing_images(ctx, [plain]) is True and _asked(ctx) == []
            ctx.extras["answers"] = [False]
            assert await confirm_existing_images(ctx, [book]) is False
            kind, title, body = _asked(ctx)[0]
            assert title == core.EXISTING_IMAGES_TITLE and "Lantern: 2 images besides the cover" in body
            ctx.extras["answers"] = [True]
            assert await confirm_existing_images(ctx, [book]) is True
            assert await confirm_existing_images(ctx, [book]) is True and len(_asked(ctx)) == 2
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_tools_screen_run_after_switch_cancel_flips_it_back(tmp_path):
    book = _epub(tmp_path / "Lantern.epub", ["images/cover.png", "images/p1.png"])

    async def scenario():
        screen, ctx, store, _jobs = _mobile_tests()._screen(tmp_path)
        try:
            screen.target = types.SimpleNamespace(source=book, title="Lantern", bid="", folder="")
            switch = screen.run_switches[AUTO]
            switch.value = True                         # the user flicked it on
            ctx.extras["answers"] = [False]
            assert await screen.set_auto(True) is False
            assert not store.get(AUTO) and switch.value is False
            ctx.extras["answers"] = [True]
            assert await screen.set_auto(True) is True and store.get(AUTO) is True
            assert await screen.set_auto(False) is False and store.get(AUTO) is False
            assert await screen.set_auto(True) is True and len(_asked(ctx)) == 2   # confirmed once per book
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_tools_screen_build_pending_asks_for_the_chosen_book(tmp_path):
    book = _epub(tmp_path / "Lantern.epub", ["images/cover.png", "images/p1.png"])

    async def scenario():
        screen, ctx, _store, jobs = _mobile_tests()._screen(tmp_path)
        try:
            screen.target = types.SimpleNamespace(source=book, title="Lantern", bid="", folder=str(tmp_path))
            screen.build_reason = lambda: None
            ctx.extras["answers"] = [False]
            assert await screen.build_pending() is None
            assert _asked(ctx) and jobs.specs == []
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_images_tab_build_asks_and_cancel_submits_nothing(tmp_path):
    m = _mobile_tests()
    folder = m._book(tmp_path, chapters=2)
    book = _epub(tmp_path / "Lantern.epub", ["images/cover.png", "images/p1.png"])

    async def scenario():
        from glossarion_mobile.ui.library.images_tab import ImagesTab

        u7 = m._u7()
        _conn, session = u7._tb()._fake_session("android")
        service = m.FakeService(folder)
        ctx = u7._tools_ctx(session.page, service=service)
        page = m.FakeBookPage(ctx, service, folder)
        page.book["raw_source_path"] = book
        tab = ImagesTab(page)
        page.images_tab = tab
        u7._tools()._mount(session.page, tab.build())
        await page.reload_images()
        ctx.extras["answers"] = [False]
        assert await tab.build_pending() is None and service.specs == []
        ctx.extras["answers"] = [True]
        await tab.build_pending()
        assert len(service.specs) == 1 and len(_asked(ctx)) == 2   # one question per click
        ctx.extras["answers"] = [True]
        await tab.build_pending()                   # already confirmed: the usual question
        assert _asked(ctx)[2][1:] == (core.BUILD_PENDING_TITLE, core.build_pending_question(2))
        assert len(_asked(ctx)) == 3 and len(service.specs) == 2

    asyncio.run(scenario())


def test_plan_card_button_asks_for_its_file(tmp_path):
    from glossarion_mobile.ui.chat.plan_images import PlanImagesControls

    book = _epub(tmp_path / "Lantern.epub", ["images/cover.png", "images/p1.png"])

    async def scenario():
        screen, ctx, store, _jobs = _mobile_tests()._screen(tmp_path)
        try:
            controls = PlanImagesControls(ctx, navigate=lambda *a, **k: None)
            controls.source_path = book
            ctx.extras["answers"] = [False]
            assert await controls.flip_checked() is False and not store.get(AUTO)
            assert controls.toggle.data.endswith("OFF")
            ctx.extras["answers"] = [True]
            assert await controls.flip_checked() is True and store.get(AUTO) is True
            assert controls.toggle.data.endswith("ON")
            assert await controls.flip_checked() is False      # off: never asks
            assert len(_asked(ctx)) == 2
        finally:
            screen.dispose()

    asyncio.run(scenario())
